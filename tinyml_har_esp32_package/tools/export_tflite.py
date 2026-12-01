"""
export_tflite.py - turn the trained Keras HAR CNN into an INT8 TensorFlow Lite
Micro model for the ESP32-S3, and check that quantizing did not break it.

What it does
  1. loads har_cnn_full.keras + norm_mean.npy + norm_std.npy (from --cnn)
  2. converts to a full-integer (INT8 in, INT8 out) .tflite using real UCI HAR
     training windows as the calibration set
  3. compares FLOAT vs INT8 accuracy on
        - the official UCI HAR test split
        - every windows file you pass with --hw (your own sensor data)
  4. writes   model_data.h / model_data.cpp   (the model as a C array)
              model_config.h                  (norm constants + quantization params)
              har_int8.tflite                 (the same model as a file)

Run from the repo root with the same venv you trained in:
    python export_tflite.py --cnn cnn_baseline --uci "UCI HAR Dataset" \
        --hw hardware/hw_windows.npz hardware/hw_windows_s2.npz --out firmware/har_infer
"""
import argparse
import os
from pathlib import Path

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras

SIGNALS = ["body_acc_x", "body_acc_y", "body_acc_z",
           "body_gyro_x", "body_gyro_y", "body_gyro_z",
           "total_acc_x", "total_acc_y", "total_acc_z"]
CLASSES = ["WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS",
           "SITTING", "STANDING", "LAYING"]


def load_uci(uci_dir, split):
    d = Path(uci_dir) / split
    chans = [pd.read_csv(d / "Inertial Signals" / f"{n}_{split}.txt",
                         sep=r"\s+", header=None).to_numpy() for n in SIGNALS]
    X = np.stack(chans, axis=-1).astype("float32")
    y = pd.read_csv(d / f"y_{split}.txt", sep=r"\s+", header=None)[0].to_numpy() - 1
    return X, y


def tflite_predict(interp, Xn):
    inp, out = interp.get_input_details()[0], interp.get_output_details()[0]
    s, zp = inp["quantization"]
    preds = np.empty(len(Xn), dtype=int)
    for i, w in enumerate(Xn):
        q = np.clip(np.round(w / s + zp), -128, 127).astype(np.int8)
        interp.set_tensor(inp["index"], q[None])
        interp.invoke()
        preds[i] = int(interp.get_tensor(out["index"]).argmax())
    return preds


def c_array(data, name):
    lines = []
    for i in range(0, len(data), 12):
        lines.append("  " + ", ".join(f"0x{b:02x}" for b in data[i:i + 12]) + ",")
    return (f"alignas(16) const unsigned char {name}[] = {{\n" + "\n".join(lines) +
            f"\n}};\nconst unsigned int {name}_len = {len(data)};\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cnn", default="cnn_baseline")
    ap.add_argument("--uci", default="UCI HAR Dataset")
    ap.add_argument("--hw", nargs="*", default=[])
    ap.add_argument("--out", default="firmware/har_infer")
    ap.add_argument("--calib", type=int, default=800)
    args = ap.parse_args()

    cnn = Path(args.cnn)
    model = keras.models.load_model(cnn / "har_cnn_full.keras", compile=False)
    mean, std = np.load(cnn / "norm_mean.npy"), np.load(cnn / "norm_std.npy")
    print("model params:", model.count_params())

    Xtr, _ = load_uci(args.uci, "train")
    Xte, yte = load_uci(args.uci, "test")
    rng = np.random.default_rng(42)
    calib = ((Xtr[rng.choice(len(Xtr), args.calib, replace=False)] - mean) / std).astype("float32")

    def rep():
        for w in calib:
            yield [w[None]]

    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    tfl = conv.convert()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "har_int8.tflite").write_bytes(tfl)
    print(f"INT8 .tflite size: {len(tfl)/1024:.1f} KB")

    interp = tf.lite.Interpreter(model_content=tfl)
    interp.allocate_tensors()
    inp, outd = interp.get_input_details()[0], interp.get_output_details()[0]
    in_s, in_zp = inp["quantization"]
    out_s, out_zp = outd["quantization"]
    ops = sorted({d["op_name"] for d in interp._get_ops_details()})
    print("ops used:", ops)

    def report(name, X, y):
        Xn = ((X - mean) / std).astype("float32")
        pf = model.predict(Xn, verbose=0).argmax(axis=1)
        pq = tflite_predict(interp, Xn)
        print(f"\n[{name}]  windows={len(y)}  float acc={np.mean(pf==y):.3f}  "
              f"INT8 acc={np.mean(pq==y):.3f}  float/INT8 agreement={np.mean(pf==pq):.3f}")
        for k in sorted(set(y.tolist())):
            m = y == k
            print(f"   {CLASSES[k]:20s} n={m.sum():4d}  float={np.mean(pf[m]==k):.3f}  INT8={np.mean(pq[m]==k):.3f}")
        return pf, pq

    report("UCI HAR official test", Xte, yte)
    for p in args.hw:
        d = np.load(p, allow_pickle=True)
        report(f"your sensor: {Path(p).name}", d["X"].astype("float32"), d["y"])

    (out / "model_data.cpp").write_text(
        '#include "model_data.h"\n\n' + c_array(tfl, "g_har_model"))
    (out / "model_data.h").write_text(
        "#pragma once\nextern const unsigned char g_har_model[];\nextern const unsigned int g_har_model_len;\n")
    f = lambda a: ", ".join(f"{v:.8e}f" for v in a.reshape(-1))
    (out / "model_config.h").write_text(f"""#pragma once
// Generated by export_tflite.py - do not edit by hand.
#define HAR_WIN 128
#define HAR_CH 9
#define HAR_CLASSES 6
static const float HAR_MEAN[HAR_CH] = {{ {f(mean)} }};
static const float HAR_STD[HAR_CH]  = {{ {f(std)} }};
static const float HAR_IN_SCALE = {in_s:.9e}f;
static const int   HAR_IN_ZP = {int(in_zp)};
static const float HAR_OUT_SCALE = {out_s:.9e}f;
static const int   HAR_OUT_ZP = {int(out_zp)};
static const char* const HAR_LABELS[HAR_CLASSES] = {{
  "WALKING", "UPSTAIRS", "DOWNSTAIRS", "SITTING", "STANDING", "LAYING" }};
""")
    print(f"\nwrote model_data.cpp/.h, model_config.h, har_int8.tflite to {out}")


if __name__ == "__main__":
    main()
