"""
export_drifty_esp32_v2.py - Block A1: Strict ESP32-S3 Export (Review Fixes)
===========================================================================
Writes into a brand-new folder:
  tinyml_har_esp32_package/firmware/har_drifty_bench_v2/

Fixes applied from technical review:
  1. Deterministic shuffled batch order (DRIFTY_SHUF_IDX[390]) exported to C++.
  2. Full reference weights (DRIFTY_W_REF, DRIFTY_B_REF) exported for exact
     max_abs_diff parity check (not just weight sum).
  3. Real UCI test window (DRIFTY_SAMPLE_RAW[128][9]) exported so ESP32 does
     not benchmark all-zero inputs and can time the FULL gravity correction path.
  4. Subject-ordered 30-window rolling calibration for INT8 dist_thresh.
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
OUT_DIR = ROOT / "tinyml_har_esp32_package" / "firmware" / "har_drifty_bench_v2"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SIGNALS = [
    "body_acc_x", "body_acc_y", "body_acc_z",
    "body_gyro_x", "body_gyro_y", "body_gyro_z",
    "total_acc_x", "total_acc_y", "total_acc_z",
]
NUM_CLASSES = 6
EMBED_DIM = 64
BUFFER_CAP = 50
NEW_REPEAT = 3


def load_uci(split):
    d = DATA_DIR / split
    ch = [pd.read_csv(d / "Inertial Signals" / f"{n}_{split}.txt",
                      sep=r"\s+", header=None).to_numpy(dtype=np.float32) for n in SIGNALS]
    X = np.stack(ch, axis=-1)
    y = pd.read_csv(d / f"y_{split}.txt", sep=r"\s+", header=None)[0].to_numpy() - 1
    subj = pd.read_csv(d / f"subject_{split}.txt", sep=r"\s+", header=None)[0].to_numpy()
    return X, y, subj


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


def adam_retrain_shuffled(W0, b0, X_all, y_all, shuf_idx, epochs=25, lr=3e-3, bs=32):
    """Exact shuffled Adam using fixed shuf_idx so ESP32 C++ matches every weight."""
    W, b = W0.copy().astype(np.float32), b0.copy().astype(np.float32)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    Y = np.eye(NUM_CLASSES, dtype=np.float32)[y_all]
    t, n = 0, len(shuf_idx)
    for _ in range(epochs):
        for s in range(0, n, bs):
            idx = shuf_idx[s:min(s + bs, n)]
            xb, yb = X_all[idx], Y[idx]
            g = (softmax(xb @ W + b) - yb) / len(idx)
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
    probs = softmax(X_all @ W + b)
    loss = float(-np.mean(np.log(np.clip(probs[np.arange(n), y_all], 1e-7, 1.0))))
    return W, b, loss


def fmt_c_bytes(data, name):
    lines = ["  " + ", ".join(f"0x{b:02x}" for b in data[i:i + 12]) + ","
             for i in range(0, len(data), 12)]
    return (f"alignas(16) const unsigned char {name}[] = {{\n" + "\n".join(lines) +
            f"\n}};\nconst unsigned int {name}_len = {len(data)};\n")


def fmt_2d_float(arr, name):
    rows = ["  {" + ", ".join(f"{v:.6e}f" for v in r) + "}" for r in arr]
    return f"static const float {name}[{arr.shape[0]}][{arr.shape[1]}] = {{\n" + ",\n".join(rows) + "\n};\n"


def fmt_2d_uint8(arr, name):
    rows = ["  {" + ",".join(str(int(v)) for v in r) + "}" for r in arr]
    return f"static const uint8_t {name}[{arr.shape[0]}][{arr.shape[1]}] = {{\n" + ",\n".join(rows) + "\n};\n"


def main():
    print("1. Loading reference CNN + UCI HAR...")
    full_model = keras.models.load_model(CNN_DIR / "har_cnn_full.keras", compile=False)
    extractor = keras.models.load_model(CNN_DIR / "har_cnn_embedding_extractor.keras", compile=False)
    mean = np.load(CNN_DIR / "norm_mean.npy").astype(np.float32)
    std = np.load(CNN_DIR / "norm_std.npy").astype(np.float32)
    W0, b0 = full_model.layers[-1].get_weights()
    W0, b0 = W0.astype(np.float32), b0.astype(np.float32)

    X_tr, y_tr, subj_tr = load_uci("train")
    X_te, y_te, _ = load_uci("test")
    Xn_tr = (X_tr - mean) / std
    Xn_te = (X_te - mean) / std

    print("2. Converting 64-d extractor to INT8 TFLite...")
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
    inp, out = interp.get_input_details()[0], interp.get_output_details()[0]
    in_s, in_zp = inp["quantization"]
    out_s, out_zp = out["quantization"]

    print("3. Computing INT8 embeddings on ALL UCI train (subject-ordered) & test...")
    emb_tr_q = run_int8_extractor(interp, Xn_tr)
    emb_te_q = run_int8_extractor(interp, Xn_te)
    acc_split = float(np.mean((emb_te_q @ W0 + b0).argmax(axis=1) == y_te))
    print(f"   Split INT8-extractor + float32-head UCI test acc: {acc_split*100:.2f}% (n={len(y_te)})")

    # Proper subject-ordered 30-window rolling calibration (no shuffling across subjects!)
    qmax = float(max(emb_tr_q.max(), 1e-3))
    centroids = np.stack([emb_tr_q[y_tr == c].mean(axis=0) for c in range(NUM_CLASSES)], axis=0)
    win30_list = []
    for s in sorted(np.unique(subj_tr)):
        es = emb_tr_q[subj_tr == s]
        ds = np.linalg.norm(es[:, None, :] - centroids[None, :, :], axis=2).min(axis=1)
        w30 = pd.Series(ds).rolling(30).mean().dropna().to_numpy()
        win30_list.append(w30)
    dist_thresh = float(np.quantile(np.concatenate(win30_list), 0.99))

    ref_g = X_tr[y_tr == 4, :, 6:9].mean(axis=(0, 1))
    ref_g = (ref_g / np.linalg.norm(ref_g)).astype(np.float32)

    # Pre-seed 300x64 uint8 buffer + 30x64 new batch (5/class)
    buf_q, buf_y, new_q, new_y = [], [], [], []
    for c in range(NUM_CLASSES):
        ci = rng.choice(np.where(y_tr == c)[0], BUFFER_CAP, replace=False)
        buf_q.append((np.clip(emb_tr_q[ci] / qmax, 0.0, 1.0) * 255.0).astype(np.uint8))
        buf_y.append(np.full(BUFFER_CAP, c, dtype=np.uint8))

        ti = np.where(y_te == c)[0][:5]
        new_q.append((np.clip(emb_te_q[ti] / qmax, 0.0, 1.0) * 255.0).astype(np.uint8))
        new_y.append(np.full(5, c, dtype=np.uint8))

    buf_q = np.concatenate(buf_q, axis=0)
    buf_y = np.concatenate(buf_y, axis=0)
    new_q = np.concatenate(new_q, axis=0)
    new_y = np.concatenate(new_y, axis=0)

    # Deterministic shuffled batch order (fixes unshuffled batch-order bias)
    X_buf_f = buf_q.astype(np.float32) / 255.0 * qmax
    X_new_f = new_q.astype(np.float32) / 255.0 * qmax
    X_all = np.concatenate([X_buf_f] + [X_new_f] * NEW_REPEAT, axis=0)
    y_all = np.concatenate([buf_y] + [new_y] * NEW_REPEAT, axis=0)
    shuf_idx = rng.permutation(len(y_all)).astype(np.uint16)

    W_ref, b_ref, ref_loss = adam_retrain_shuffled(W0, b0, X_all, y_all, shuf_idx)
    print(f"   Subject-ordered INT8 dist_thresh={dist_thresh:.3f}, qmax={qmax:.3f}")
    print(f"   Shuffled Python Adam reference train_loss={ref_loss:.6f}")

    # Pick 1 real WALKING test window (raw unnormalized) for realistic on-device inference + full untilt benchmark
    walk_idx = int(np.where(y_te == 0)[0][0])
    sample_raw = X_te[walk_idx]  # (128, 9)

    print("4. Writing C++ assets to har_drifty_bench_v2/...")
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
        "// Generated by export_drifty_esp32_v2.py\n"
        f"#define DRIFTY_WIN 128\n"
        f"#define DRIFTY_CH 9\n"
        f"#define DRIFTY_EMBED_DIM {EMBED_DIM}\n"
        f"#define DRIFTY_CLASSES {NUM_CLASSES}\n"
        f"#define DRIFTY_BUF_N {len(buf_q)}\n"
        f"#define DRIFTY_NEW_N {len(new_q)}\n"
        f"#define DRIFTY_TRAIN_N {len(y_all)}\n"
        f"static const float EXT_IN_SCALE  = {in_s:.9e}f;\n"
        f"static const int   EXT_IN_ZP     = {int(in_zp)};\n"
        f"static const float EXT_OUT_SCALE = {out_s:.9e}f;\n"
        f"static const int   EXT_OUT_ZP    = {int(out_zp)};\n"
        f"static const float DRIFTY_QMAX        = {qmax:.6e}f;\n"
        f"static const float DRIFTY_DIST_THRESH = {dist_thresh:.6e}f;\n"
        f"static const float DRIFTY_REF_G[3]    = {{ {f1(ref_g)} }};\n"
        f"static const float DRIFTY_MEAN[9]     = {{ {f1(mean)} }};\n"
        f"static const float DRIFTY_STD[9]      = {{ {f1(std)} }};\n"
        f"static const float DRIFTY_REF_LOSS    = {ref_loss:.6f}f;\n\n"
        + fmt_2d_float(W0, "DRIFTY_W0") + "\n"
        + f"static const float DRIFTY_B0[{NUM_CLASSES}] = {{ {f1(b0)} }};\n\n"
        + fmt_2d_float(W_ref, "DRIFTY_W_REF") + "\n"
        + f"static const float DRIFTY_B_REF[{NUM_CLASSES}] = {{ {f1(b_ref)} }};\n\n"
        + fmt_2d_float(centroids, "DRIFTY_CENTROIDS") + "\n"
        + fmt_2d_uint8(buf_q, "DRIFTY_BUF_Q") + "\n"
        + f"static const uint8_t DRIFTY_BUF_Y[{len(buf_y)}] = {{ {u1(buf_y)} }};\n\n"
        + fmt_2d_uint8(new_q, "DRIFTY_NEW_Q") + "\n"
        + f"static const uint8_t DRIFTY_NEW_Y[{len(new_y)}] = {{ {u1(new_y)} }};\n\n"
        + f"static const uint16_t DRIFTY_SHUF_IDX[{len(shuf_idx)}] = {{ {u1(shuf_idx)} }};\n\n"
        + fmt_2d_float(sample_raw, "DRIFTY_SAMPLE_RAW") + "\n"
    )
    (OUT_DIR / "drifty_params.h").write_text(header)
    print(f"DONE! Wrote v2 assets to {OUT_DIR}")


if __name__ == "__main__":
    main()