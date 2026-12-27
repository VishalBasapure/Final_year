"""
export_drifty_esp32.py - Stage 2 Part 4A: Export DRIFTY Assets for ESP32-S3
============================================================================
Reads cnn_baseline/har_cnn_full.keras + har_cnn_embedding_extractor.keras
(NEVER overwrites existing models or har_infer.ino).

Writes into tinyml_har_esp32_package/firmware/har_drifty_bench/:
  - har_extractor_int8.tflite      (INT8 Conv1D -> 64-d embedding extractor)
  - extractor_model_data.h / .cpp  (C byte array for TFLite Micro)
  - drifty_params.h                (head W0/b0, 6 centroids, thresh, ref_g,
                                    300x64 uint8 replay buffer, 30x64 drift
                                    benchmark batch + Python verification target)
"""

import os
from pathlib import Path
import numpy as np
import pandas as pd

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import tensorflow as tf
from tensorflow import keras

tf.get_logger().setLevel("ERROR")

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "UCI HAR Dataset"
CNN_DIR = ROOT / "cnn_baseline"
OUT_DIR = ROOT / "tinyml_har_esp32_package" / "firmware" / "har_drifty_bench"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SIGNALS = [
    "body_acc_x", "body_acc_y", "body_acc_z",
    "body_gyro_x", "body_gyro_y", "body_gyro_z",
    "total_acc_x", "total_acc_y", "total_acc_z",
]
NUM_CLASSES = 6
EMBED_DIM = 64
BUFFER_CAP = 50      # 50 * 6 = 300 embeddings -> 19,200 B = 18.75 KiB
NEW_BATCH = 30       # 5 per class for on-device retrain benchmark


def load_uci(split):
    d = DATA_DIR / split
    ch = [pd.read_csv(d / "Inertial Signals" / f"{n}_{split}.txt",
                      sep=r"\s+", header=None).to_numpy(dtype=np.float32) for n in SIGNALS]
    X = np.stack(ch, axis=-1)
    y = pd.read_csv(d / f"y_{split}.txt", sep=r"\s+", header=None)[0].to_numpy() - 1
    return X, y


def run_int8_extractor(interp, Xn):
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]
    in_s, in_zp = inp["quantization"]
    out_s, out_zp = out["quantization"]
    embs = np.empty((len(Xn), EMBED_DIM), dtype=np.float32)
    for i, w in enumerate(Xn):
        q = np.clip(np.round(w / in_s + in_zp), -128, 127).astype(np.int8)
        interp.set_tensor(inp["index"], q[None])
        interp.invoke()
        qo = interp.get_tensor(out["index"])[0].astype(np.float32)
        embs[i] = (qo - out_zp) * out_s
    return embs


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def adam_retrain_deterministic(W0, b0, X_buf, y_buf, X_new, y_new,
                               new_repeat=3, epochs=25, lr=3e-3, bs=32):
    """Deterministic (no-shuffle) Adam so C++ on ESP32 can match Python bit-for-bit."""
    X = np.concatenate([X_buf] + [X_new] * new_repeat, axis=0).astype(np.float32)
    y = np.concatenate([y_buf] + [y_new] * new_repeat, axis=0)
    W, b = W0.copy().astype(np.float32), b0.copy().astype(np.float32)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    Y = np.eye(NUM_CLASSES, dtype=np.float32)[y]
    t, n = 0, len(y)
    for _ in range(epochs):
        for s in range(0, n, bs):
            e = min(s + bs, n)
            xb, yb = X[s:e], Y[s:e]
            g = (softmax(xb @ W + b) - yb) / len(xb)
            gW = xb.T @ g
            gb = g.sum(axis=0)
            t += 1
            bc1 = 1.0 - (0.9 ** t)
            bc2 = 1.0 - (0.999 ** t)
            mW = 0.9 * mW + 0.1 * gW
            vW = 0.999 * vW + 0.001 * (gW * gW)
            W -= lr * (mW / bc1) / (np.sqrt(vW / bc2) + 1e-8)
            mb = 0.9 * mb + 0.1 * gb
            vb = 0.999 * vb + 0.001 * (gb * gb)
            b -= lr * (mb / bc1) / (np.sqrt(vb / bc2) + 1e-8)
    probs = softmax(X @ W + b)
    loss = float(-np.mean(np.log(np.clip(probs[np.arange(n), y], 1e-7, 1.0))))
    acc = float(np.mean(probs.argmax(axis=1) == y))
    return W, b, loss, acc


def fmt_c_bytes(data, name):
    lines = []
    for i in range(0, len(data), 12):
        lines.append("  " + ", ".join(f"0x{b:02x}" for b in data[i:i + 12]) + ",")
    return (f"alignas(16) const unsigned char {name}[] = {{\n" + "\n".join(lines) +
            f"\n}};\nconst unsigned int {name}_len = {len(data)};\n")


def fmt_2d_float(arr, name):
    rows = ["  {" + ", ".join(f"{v:.6e}f" for v in r) + "}" for r in arr]
    return f"static const float {name}[{arr.shape[0]}][{arr.shape[1]}] = {{\n" + ",\n".join(rows) + "\n};\n"


def fmt_2d_uint8(arr, name):
    rows = ["  {" + ",".join(str(int(v)) for v in r) + "}" for r in arr]
    return f"static const uint8_t {name}[{arr.shape[0]}][{arr.shape[1]}] = {{\n" + ",\n".join(rows) + "\n};\n"


def main():
    print("1. Loading reference models and UCI HAR data...")
    full_model = keras.models.load_model(CNN_DIR / "har_cnn_full.keras", compile=False)
    extractor = keras.models.load_model(CNN_DIR / "har_cnn_embedding_extractor.keras", compile=False)
    mean = np.load(CNN_DIR / "norm_mean.npy").astype(np.float32)
    std = np.load(CNN_DIR / "norm_std.npy").astype(np.float32)
    W0, b0 = full_model.layers[-1].get_weights()
    W0, b0 = W0.astype(np.float32), b0.astype(np.float32)

    X_tr, y_tr = load_uci("train")
    X_te, y_te = load_uci("test")
    Xn_tr = (X_tr - mean) / std
    Xn_te = (X_te - mean) / std

    print("2. Converting 64-d embedding extractor to full INT8 TFLite...")
    rng = np.random.default_rng(42)
    calib = Xn_tr[rng.choice(len(Xn_tr), 800, replace=False)]

    def rep():
        for w in calib:
            yield [w[None]]

    conv = tf.lite.TFLiteConverter.from_keras_model(extractor)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    tfl = conv.convert()

    (OUT_DIR / "har_extractor_int8.tflite").write_bytes(tfl)
    interp = tf.lite.Interpreter(model_content=tfl)
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]
    in_s, in_zp = inp["quantization"]
    out_s, out_zp = out["quantization"]
    ops = sorted({d["op_name"] for d in interp._get_ops_details()})
    print(f"   INT8 extractor size: {len(tfl)} bytes ({len(tfl)/1024:.2f} KB)")
    print(f"   Ops used ({len(ops)}): {ops}")

    print("3. Verifying INT8 extractor + float32 head on UCI HAR test (n=2947)...")
    emb_te_q = run_int8_extractor(interp, Xn_te)
    acc_split = float(np.mean((emb_te_q @ W0 + b0).argmax(axis=1) == y_te))
    print(f"   Split INT8-extractor + float32-head test accuracy: {acc_split*100:.2f}%")

    print("4. Calibrating centroids, threshold, qmax, and uint8 buffer on INT8 train embeddings...")
    # Sample 1800 train windows (300/class) for fast, balanced INT8 calibration
    cal_idx = np.concatenate([
        rng.choice(np.where(y_tr == c)[0], 300, replace=False) for c in range(NUM_CLASSES)
    ])
    emb_tr_q = run_int8_extractor(interp, Xn_tr[cal_idx])
    y_tr_q = y_tr[cal_idx]

    qmax = float(max(emb_tr_q.max(), 1e-3))
    centroids = np.stack([emb_tr_q[y_tr_q == c].mean(axis=0) for c in range(NUM_CLASSES)], axis=0)
    dists = np.linalg.norm(emb_tr_q[:, None, :] - centroids[None, :, :], axis=2).min(axis=1)
    win30 = pd.Series(dists).rolling(30).mean().dropna().to_numpy()
    dist_thresh = float(np.quantile(win30, 0.99))

    ref_g = X_tr[y_tr == 4, :, 6:9].mean(axis=(0, 1))
    ref_g = (ref_g / np.linalg.norm(ref_g)).astype(np.float32)

    # Pre-seed 300x64 uint8 buffer (50/class) + 30x64 test batch (5/class)
    buf_q, buf_y = [], []
    new_q, new_y = [], []
    for c in range(NUM_CLASSES):
        ci = np.where(y_tr_q == c)[0][:BUFFER_CAP]
        buf_q.append((np.clip(emb_tr_q[ci] / qmax, 0.0, 1.0) * 255.0).astype(np.uint8))
        buf_y.append(np.full(len(ci), c, dtype=np.uint8))

        ti = np.where(y_te == c)[0][:5]
        new_q.append((np.clip(emb_te_q[ti] / qmax, 0.0, 1.0) * 255.0).astype(np.uint8))
        new_y.append(np.full(len(ti), c, dtype=np.uint8))

    buf_q = np.concatenate(buf_q, axis=0)
    buf_y = np.concatenate(buf_y, axis=0)
    new_q = np.concatenate(new_q, axis=0)
    new_y = np.concatenate(new_y, axis=0)

    # Run deterministic Python Adam once so ESP32 C++ can verify exact match!
    X_buf_f = buf_q.astype(np.float32) / 255.0 * qmax
    X_new_f = new_q.astype(np.float32) / 255.0 * qmax
    W_ref, b_ref, ref_loss, ref_acc = adam_retrain_deterministic(W0, b0, X_buf_f, buf_y, X_new_f, new_y)
    ref_wsum = float(W_ref.sum() + b_ref.sum())
    print(f"   INT8-calibrated dist_thresh={dist_thresh:.3f}, qmax={qmax:.3f}")
    print(f"   Python Adam parity target: loss={ref_loss:.5f}, train_acc={ref_acc*100:.2f}%, weight_sum={ref_wsum:.5f}")

    print("5. Writing C++ files for Arduino sketch har_drifty_bench...")
    (OUT_DIR / "extractor_model_data.h").write_text(
        "#pragma once\n"
        "extern const unsigned char g_extractor_model[];\n"
        "extern const unsigned int g_extractor_model_len;\n"
    )
    (OUT_DIR / "extractor_model_data.cpp").write_text(
        '#include "extractor_model_data.h"\n\n' + fmt_c_bytes(tfl, "g_extractor_model")
    )

    f1 = lambda a: ", ".join(f"{v:.7e}f" for v in a.reshape(-1))
    u1 = lambda a: ", ".join(str(int(v)) for v in a.reshape(-1))
    header = (
        "#pragma once\n"
        "#include <stdint.h>\n"
        "// Generated by export_drifty_esp32.py - do not edit by hand.\n"
        f"#define DRIFTY_WIN 128\n"
        f"#define DRIFTY_CH 9\n"
        f"#define DRIFTY_EMBED_DIM {EMBED_DIM}\n"
        f"#define DRIFTY_CLASSES {NUM_CLASSES}\n"
        f"#define DRIFTY_BUF_N {len(buf_q)}\n"
        f"#define DRIFTY_NEW_N {len(new_q)}\n"
        f"static const float EXT_IN_SCALE  = {in_s:.9e}f;\n"
        f"static const int   EXT_IN_ZP     = {int(in_zp)};\n"
        f"static const float EXT_OUT_SCALE = {out_s:.9e}f;\n"
        f"static const int   EXT_OUT_ZP    = {int(out_zp)};\n"
        f"static const float DRIFTY_QMAX        = {qmax:.6e}f;\n"
        f"static const float DRIFTY_DIST_THRESH = {dist_thresh:.6e}f;\n"
        f"static const float DRIFTY_REF_G[3]    = {{ {f1(ref_g)} }};\n"
        f"static const float DRIFTY_MEAN[9]     = {{ {f1(mean)} }};\n"
        f"static const float DRIFTY_STD[9]      = {{ {f1(std)} }};\n"
        f"static const float DRIFTY_REF_LOSS    = {ref_loss:.6f}f;\n"
        f"static const float DRIFTY_REF_WSUM    = {ref_wsum:.6f}f;\n\n"
        + fmt_2d_float(W0, "DRIFTY_W0") + "\n"
        + f"static const float DRIFTY_B0[{NUM_CLASSES}] = {{ {f1(b0)} }};\n\n"
        + fmt_2d_float(centroids, "DRIFTY_CENTROIDS") + "\n"
        + fmt_2d_uint8(buf_q, "DRIFTY_BUF_Q") + "\n"
        + f"static const uint8_t DRIFTY_BUF_Y[{len(buf_y)}] = {{ {u1(buf_y)} }};\n\n"
        + fmt_2d_uint8(new_q, "DRIFTY_NEW_Q") + "\n"
        + f"static const uint8_t DRIFTY_NEW_Y[{len(new_y)}] = {{ {u1(new_y)} }};\n"
    )
    (OUT_DIR / "drifty_params.h").write_text(header)
    print(f"\nDONE! Wrote files to: {OUT_DIR}")
    print("  - har_extractor_int8.tflite")
    print("  - extractor_model_data.h / .cpp")
    print("  - drifty_params.h")


if __name__ == "__main__":
    main()