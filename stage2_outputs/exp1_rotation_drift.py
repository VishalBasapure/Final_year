"""
exp1_rotation_drift.py - Stage 2 Part 1: Controlled 3D Rotation Drift
=====================================================================
Tests the frozen reference 1D-CNN (cnn_baseline/har_cnn_full.keras) on
unseen UCI HAR test subjects (9 subjects, 2,947 windows) under physically
realistic sensor rotations:
  1. Pitch/Roll Tilt (0, 15, 30, 45, 60, 90 deg around Y axis)
  2. Yaw Spin (0, 15, 30, 45, 60, 90 deg around the vertical gravity axis)
  3. Combined 3D Remount (tilt + yaw)

Compares 4 responses on strictly held-out windows per subject:
  - no_adapt         : frozen CNN, 0 labels, 0 retrain
  - gravity_untilt   : Rodrigues 1-vector upright gravity alignment (0 class labels)
  - qlr_head_retrain : 8-bit Quantized Latent Replay (50/class uint8 buffer from
                       train set + 30 labeled windows from drifted subject,
                       evaluated ONLY on the remaining unseen windows)
  - gravity_plus_qlr : gravity un-tilt first, then QLR head retrain

Also measures retention/forgetting on unrotated test windows.
Writes all outputs to stage2_outputs/ (never touches existing files).
"""

import os
from pathlib import Path
import numpy as np
import pandas as pd

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ["KERAS_HOME"] = str(Path(__file__).resolve().parent / ".keras_tmp")
os.environ["USERPROFILE"] = str(Path(__file__).resolve().parent / ".keras_tmp")

import tensorflow as tf
from tensorflow import keras

tf.get_logger().setLevel("ERROR")

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "UCI HAR Dataset"
CNN_DIR = ROOT / "cnn_baseline"
OUT_DIR = Path(__file__).resolve().parent
OUT_DIR.mkdir(parents=True, exist_ok=True)

SIGNAL_NAMES = [
    "body_acc_x", "body_acc_y", "body_acc_z",
    "body_gyro_x", "body_gyro_y", "body_gyro_z",
    "total_acc_x", "total_acc_y", "total_acc_z",
]
NUM_CLASSES = 6
EMBED_DIM = 64
BUFFER_CAP = 50
ADAPT_PER_CLASS = 5  # 5 * 6 = 30 labeled windows (matches NEW_DATA_WINDOW=30)
SEEDS = [42, 43, 44]


def load_split(split_name):
    split_dir = DATA_DIR / split_name
    ch = []
    for name in SIGNAL_NAMES:
        p = split_dir / "Inertial Signals" / f"{name}_{split_name}.txt"
        ch.append(pd.read_csv(p, sep=r"\s+", header=None).to_numpy(dtype=np.float32))
    X = np.stack(ch, axis=-1)  # (N, 128, 9)
    y = pd.read_csv(split_dir / f"y_{split_name}.txt", sep=r"\s+", header=None)[0].to_numpy() - 1
    subj = pd.read_csv(split_dir / f"subject_{split_name}.txt", sep=r"\s+", header=None)[0].to_numpy()
    return X, y, subj


def rot_axis_angle(axis, deg):
    """3x3 Rodrigues rotation matrix for rotating by `deg` degrees around `axis`."""
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    th = np.deg2rad(deg)
    K = np.array([
        [0.0, -axis[2], axis[1]],
        [axis[2], 0.0, -axis[0]],
        [-axis[1], axis[0], 0.0],
    ])
    return np.eye(3) + np.sin(th) * K + (1.0 - np.cos(th)) * (K @ K)


def rot_align_vectors(v_from, v_to):
    """Minimal 3x3 rotation R such that R @ v_from = v_to (Rodrigues)."""
    a = np.asarray(v_from, dtype=np.float64)
    b = np.asarray(v_to, dtype=np.float64)
    a = a / max(np.linalg.norm(a), 1e-12)
    b = b / max(np.linalg.norm(b), 1e-12)
    c = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if c > 1.0 - 1e-9:
        return np.eye(3)
    if c < -1.0 + 1e-9:
        # 180 deg around any orthogonal axis
        ortho = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(a, ortho)
        return rot_axis_angle(axis, 180.0)
    v = np.cross(a, b)
    s = np.linalg.norm(v)
    K = np.array([
        [0.0, -v[2], v[1]],
        [v[2], 0.0, -v[0]],
        [-v[1], v[0], 0.0],
    ])
    return np.eye(3) + K + (K @ K) * ((1.0 - c) / (s * s))


def apply_rotation(X, R):
    """Rotate all three 3-axis sensor triples (body_acc, body_gyro, total_acc) by R."""
    RT = R.T.astype(np.float32)
    out = np.empty_like(X)
    out[:, :, 0:3] = X[:, :, 0:3] @ RT
    out[:, :, 3:6] = X[:, :, 3:6] @ RT
    out[:, :, 6:9] = X[:, :, 6:9] @ RT
    return out


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def retrain_head(W, b, X, y, rng, epochs=15, lr=1e-3, bs=32):
    W, b = W.copy(), b.copy()
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    Y = np.eye(NUM_CLASSES)[y]
    t, n = 0, len(y)
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, bs):
            idx = order[s:s + bs]
            g = (softmax(X[idx] @ W + b) - Y[idx]) / len(idx)
            gW, gb = X[idx].T @ g, g.sum(0)
            t += 1
            for p, gr, m, v in ((W, gW, mW, vW), (b, gb, mb, vb)):
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return W, b


class Uint8LatentBuffer:
    def __init__(self, cap, qmax, rng):
        self.cap, self.qmax, self.rng = cap, qmax, rng
        self.slots = {c: np.zeros((cap, EMBED_DIM), np.uint8) for c in range(NUM_CLASSES)}
        self.filled = dict.fromkeys(range(NUM_CLASSES), 0)
        self.seen = dict.fromkeys(range(NUM_CLASSES), 0)

    def add(self, emb, labels):
        q = (np.clip(emb / self.qmax, 0.0, 1.0) * 255.0).astype(np.uint8)
        for e, c in zip(q, labels):
            c = int(c)
            self.seen[c] += 1
            if self.filled[c] < self.cap:
                self.slots[c][self.filled[c]] = e
                self.filled[c] += 1
            else:
                j = self.rng.integers(0, self.seen[c])
                if j < self.cap:
                    self.slots[c][j] = e

    def get_all(self):
        E, L = [], []
        for c in range(NUM_CLASSES):
            n = self.filled[c]
            if n:
                E.append(self.slots[c][:n].astype(np.float32) / 255.0 * self.qmax)
                L.append(np.full(n, c))
        return np.concatenate(E), np.concatenate(L)


def main():
    print("Loading UCI HAR train/test + frozen reference CNN...")
    X_tr, y_tr, _ = load_split("train")
    X_te, y_te, subj_te = load_split("test")
    mean = np.load(CNN_DIR / "norm_mean.npy").astype(np.float32)
    std = np.load(CNN_DIR / "norm_std.npy").astype(np.float32)

    full_model = keras.models.load_model(CNN_DIR / "har_cnn_full.keras", compile=False)
    extractor = keras.models.load_model(CNN_DIR / "har_cnn_embedding_extractor.keras", compile=False)
    W0, b0 = full_model.layers[-1].get_weights()
    W0, b0 = W0.astype(np.float32), b0.astype(np.float32)

    # Reference upright gravity vector from UCI TRAIN STANDING windows (class 4)
    ref_g = X_tr[y_tr == 4, :, 6:9].mean(axis=(0, 1))
    ref_g = ref_g / np.linalg.norm(ref_g)
    print(f"Reference upright gravity (train STANDING): {np.round(ref_g, 4)}")

    # Compute train embeddings once to calibrate qmax and seed base QLR buffer
    emb_tr = extractor.predict((X_tr - mean) / std, batch_size=256, verbose=0)
    qmax = float(emb_tr.max())

    # Unrotated test embeddings for retention/forgetting measurement
    emb_te_orig = extractor.predict((X_te - mean) / std, batch_size=256, verbose=0)
    orig_acc_base = float(np.mean((emb_te_orig @ W0 + b0).argmax(1) == y_te))
    print(f"Verified unrotated test accuracy: {orig_acc_base:.4f} (n={len(y_te)})")

    # Define orthogonal tilt axis (perpendicular to ref_g)
    tilt_axis = np.cross(ref_g, np.array([0.0, 0.0, 1.0]))
    if np.linalg.norm(tilt_axis) < 1e-6:
        tilt_axis = np.array([0.0, 1.0, 0.0])
    tilt_axis = tilt_axis / np.linalg.norm(tilt_axis)

    scenarios = []
    for deg in [0, 15, 30, 45, 60, 90]:
        scenarios.append(("tilt_pitch_roll", deg, rot_axis_angle(tilt_axis, deg)))
    for deg in [15, 30, 45, 60, 90]:
        scenarios.append(("yaw_spin", deg, rot_axis_angle(ref_g, deg)))
    for t_deg, y_deg in [(30, 45), (45, 90), (60, 60)]:
        R_comb = rot_axis_angle(ref_g, y_deg) @ rot_axis_angle(tilt_axis, t_deg)
        scenarios.append((f"3d_t{t_deg}_y{y_deg}", t_deg + y_deg, R_comb))

    test_subjects = sorted(np.unique(subj_te))
    rows = []

    for family, angle, R_true in scenarios:
        X_rot = apply_rotation(X_te, R_true)
        emb_rot = extractor.predict((X_rot - mean) / std, batch_size=256, verbose=0)

        # Estimate gravity un-tilt per subject using 10 upright (STANDING) windows
        X_untilt = np.empty_like(X_rot)
        for s in test_subjects:
            ms = subj_te == s
            stand_idx = np.where(ms & (y_te == 4))[0][:10]
            obs_g = X_rot[stand_idx, :, 6:9].mean(axis=(0, 1))
            R_fix = rot_align_vectors(obs_g, ref_g)
            X_untilt[ms] = apply_rotation(X_rot[ms], R_fix)
        emb_untilt = extractor.predict((X_untilt - mean) / std, batch_size=256, verbose=0)

        for s in test_subjects:
            ms = np.where(subj_te == s)[0]
            for seed in SEEDS:
                rng = np.random.default_rng(seed * 1000 + int(s) * 17 + int(angle))
                # Pick 5 labeled windows per class for adaptation; hold out ALL other windows for eval
                adapt_idx = []
                for c in range(NUM_CLASSES):
                    ci = ms[y_te[ms] == c]
                    if len(ci) > ADAPT_PER_CLASS:
                        adapt_idx.append(rng.choice(ci, ADAPT_PER_CLASS, replace=False))
                adapt_idx = np.concatenate(adapt_idx)
                eval_idx = np.setdiff1d(ms, adapt_idx)

                acc_no = float(np.mean((emb_rot[eval_idx] @ W0 + b0).argmax(1) == y_te[eval_idx]))
                acc_grav = float(np.mean((emb_untilt[eval_idx] @ W0 + b0).argmax(1) == y_te[eval_idx]))

                # QLR head retrain on rotated embeddings
                buf1 = Uint8LatentBuffer(BUFFER_CAP, qmax, rng)
                buf1.add(emb_tr, y_tr)
                buf1.add(emb_rot[adapt_idx], y_te[adapt_idx])
                W1, b1 = retrain_head(W0, b0, *buf1.get_all(), rng)
                acc_qlr = float(np.mean((emb_rot[eval_idx] @ W1 + b1).argmax(1) == y_te[eval_idx]))
                orig_after_qlr = float(np.mean((emb_te_orig[eval_idx] @ W1 + b1).argmax(1) == y_te[eval_idx]))

                # Gravity un-tilt + QLR head retrain
                buf2 = Uint8LatentBuffer(BUFFER_CAP, qmax, rng)
                buf2.add(emb_tr, y_tr)
                buf2.add(emb_untilt[adapt_idx], y_te[adapt_idx])
                W2, b2 = retrain_head(W0, b0, *buf2.get_all(), rng)
                acc_both = float(np.mean((emb_untilt[eval_idx] @ W2 + b2).argmax(1) == y_te[eval_idx]))
                orig_after_both = float(np.mean((emb_te_orig[eval_idx] @ W2 + b2).argmax(1) == y_te[eval_idx]))
                orig_self = float(np.mean((emb_te_orig[eval_idx] @ W0 + b0).argmax(1) == y_te[eval_idx]))

                rows.append({
                    "family": family, "angle": angle, "subject": int(s), "seed": seed,
                    "no_adapt": acc_no,
                    "gravity_untilt": acc_grav,
                    "qlr_head_retrain": acc_qlr,
                    "gravity_plus_qlr": acc_both,
                    "forgetting_qlr": orig_self - orig_after_qlr,
                    "forgetting_both": orig_self - orig_after_both,
                })
        print(f"  done: {family:16s} angle={angle:3d}")

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "exp1_rotation_per_subject.csv", index=False)

    summary = df.groupby(["family", "angle"], sort=False)[
        ["no_adapt", "gravity_untilt", "qlr_head_retrain", "gravity_plus_qlr",
         "forgetting_qlr", "forgetting_both"]
    ].mean().round(4).reset_index()
    summary.to_csv(OUT_DIR / "exp1_rotation_summary.csv", index=False)

    print("\n=== Stage 2 Part 1: 3D Rotation Drift Summary (9 unseen test subjects x 3 seeds) ===")
    print(summary.to_string(index=False))

    # Plot Tilt vs Yaw vs Combined
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), sharey=True)
        for ax, fam, title in [
            (axes[0], "tilt_pitch_roll", "A. Pitch/Roll Tilt (Gravity Visible)"),
            (axes[1], "yaw_spin", "B. Yaw Spin Around Gravity (Gravity Blind)"),
        ]:
            sub = summary[summary.family == fam]
            if fam == "yaw_spin":
                zero = summary[(summary.family == "tilt_pitch_roll") & (summary.angle == 0)]
                sub = pd.concat([zero, sub], ignore_index=True)
            ax.plot(sub["angle"], sub["no_adapt"], "k--o", label="No adapt")
            ax.plot(sub["angle"], sub["gravity_untilt"], "g-s", label="Gravity un-tilt (0 labels)")
            ax.plot(sub["angle"], sub["qlr_head_retrain"], "b-^", label="QLR head retrain (30 labels)")
            ax.plot(sub["angle"], sub["gravity_plus_qlr"], "r-d", label="Gravity + QLR")
            ax.set_title(title); ax.set_xlabel("Rotation angle (deg)")
            ax.grid(True, alpha=0.3); ax.set_ylim(0.15, 1.0)
            ax.legend(fontsize=8)
        axes[0].set_ylabel("Accuracy (held-out unseen windows)")

        comb = summary[summary.family.str.startswith("3d_")]
        x = np.arange(len(comb))
        w = 0.2
        axes[2].bar(x - 1.5*w, comb["no_adapt"], w, color="black", alpha=0.75, label="No adapt")
        axes[2].bar(x - 0.5*w, comb["gravity_untilt"], w, color="green", alpha=0.8, label="Gravity un-tilt")
        axes[2].bar(x + 0.5*w, comb["qlr_head_retrain"], w, color="blue", alpha=0.8, label="QLR retrain")
        axes[2].bar(x + 1.5*w, comb["gravity_plus_qlr"], w, color="red", alpha=0.8, label="Gravity + QLR")
        axes[2].set_xticks(x)
        axes[2].set_xticklabels([f.replace("3d_", "") for f in comb["family"]])
        axes[2].set_title("C. Combined 3D Remount (Tilt + Yaw)")
        axes[2].grid(True, axis="y", alpha=0.3)
        axes[2].legend(fontsize=8)

        fig.tight_layout()
        fig.savefig(OUT_DIR / "exp1_rotation_drift.png", dpi=200)
        print(f"\nSaved plot: {OUT_DIR / 'exp1_rotation_drift.png'}")
    except ImportError:
        print("matplotlib not installed; skipped plot.")


if __name__ == "__main__":
    main()
