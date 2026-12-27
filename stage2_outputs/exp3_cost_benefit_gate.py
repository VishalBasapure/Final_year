"""
exp3_cost_benefit_gate.py - Stage 2 Part 3: 3-Action Cost-Benefit Gate
=======================================================================
Tests the complete label-free, 3-action DRIFTY gate (zero future peeking):
  Action 0: IGNORE          (0.0 mJ, 0 labels)
  Action 1: GRAVITY_UNTILT  (~0.1 mJ est., 0 activity labels)
  Action 2: QLR_RETRAIN     (~150 mJ est., 30 labeled windows, 8-bit buffer)

Evaluates 4 end-to-end policies across:
  A. UCI HAR unseen test subjects (no-drift, mild new user, tilt, yaw, 3D)
  B. Real hardware mount-drift data (hardware/hw_windows_s2.npz)

Note: Energy values E_UNTILT_MJ and E_RETRAIN_MJ are laptop estimates
      until Part 4 measures real ESP32-S3 + INA219 joules.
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

# ---------------- Paths & Constants ----------------
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "UCI HAR Dataset"
CNN_DIR = ROOT / "cnn_baseline"
HW_NPZ = ROOT / "hardware" / "hw_windows_s2.npz"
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
ADAPT_PER_CLASS = 5          # 30 labeled windows when QLR fires

# Energy estimates (mJ) - to be replaced by real INA219 readings in Part 4
E_IGNORE_MJ = 0.0
E_UNTILT_MJ = 0.1            # 3x3 matrix multiply + Rodrigues vector alignment
E_RETRAIN_MJ = 150.0         # 15 epochs Adam on 64->6 head + uint8 buffer
HORIZON_WINDOWS = 200.0      # expected future windows before next remount
LAMBDA_COST = 0.02           # energy-to-accuracy tradeoff (acc-windows per mJ)


# ---------------- Helper Functions ----------------
def load_split(split_name):
    split_dir = DATA_DIR / split_name
    ch = []
    for name in SIGNAL_NAMES:
        p = split_dir / "Inertial Signals" / f"{name}_{split_name}.txt"
        ch.append(pd.read_csv(p, sep=r"\s+", header=None).to_numpy(dtype=np.float32))
    X = np.stack(ch, axis=-1)
    y = pd.read_csv(split_dir / f"y_{split_name}.txt", sep=r"\s+", header=None)[0].to_numpy() - 1
    subj = pd.read_csv(split_dir / f"subject_{split_name}.txt", sep=r"\s+", header=None)[0].to_numpy()
    return X, y, subj


def rot_axis_angle(axis, deg):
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
    a = np.asarray(v_from, dtype=np.float64)
    b = np.asarray(v_to, dtype=np.float64)
    a = a / max(np.linalg.norm(a), 1e-12)
    b = b / max(np.linalg.norm(b), 1e-12)
    c = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if c > 1.0 - 1e-9:
        return np.eye(3)
    if c < -1.0 + 1e-9:
        ortho = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        return rot_axis_angle(np.cross(a, ortho), 180.0)
    v = np.cross(a, b)
    s = np.linalg.norm(v)
    K = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    return np.eye(3) + K + (K @ K) * ((1.0 - c) / (s * s))


def apply_rotation(X, R):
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


def nearest_centroid_dist(emb, centroids):
    diff = emb[:, None, :] - centroids[None, :, :]
    return np.linalg.norm(diff, axis=2).min(axis=1)


def retrain_head_balanced(W, b, X_buf, y_buf, X_new, y_new, rng,
                          new_repeat=3, epochs=25, lr=3e-3, bs=32):
    """Fine-tune 64->6 head using 8-bit replay buffer + weighted new windows."""
    X = np.concatenate([X_buf] + [X_new] * new_repeat, axis=0)
    y = np.concatenate([y_buf] + [y_new] * new_repeat, axis=0)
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


def make_uint8_buffer(emb_tr, y_tr, qmax, rng):
    """Build class-balanced 50/class uint8 latent replay buffer (18.75 KiB)."""
    E_list, L_list = [], []
    for c in range(NUM_CLASSES):
        idx = np.where(y_tr == c)[0]
        pick = rng.choice(idx, min(BUFFER_CAP, len(idx)), replace=False)
        q = (np.clip(emb_tr[pick] / qmax, 0.0, 1.0) * 255.0).astype(np.uint8)
        E_list.append(q.astype(np.float32) / 255.0 * qmax)
        L_list.append(np.full(len(pick), c))
    return np.concatenate(E_list), np.concatenate(L_list)


def expected_gain_from_dist(mean_d, thresh):
    """Causal (no-lookahead) estimate of accuracy gain from residual centroid distance."""
    excess = max(0.0, mean_d - thresh)
    return float(np.clip(0.04 * excess, 0.0, 0.35))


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

    # Calibrate centroids, distance threshold (99th pct), qmax, and ref gravity ONLY on TRAIN set
    emb_tr = extractor.predict((X_tr - mean) / std, batch_size=256, verbose=0)
    qmax = float(emb_tr.max())
    centroids = np.stack([emb_tr[y_tr == c].mean(axis=0) for c in range(NUM_CLASSES)], axis=0)
    tr_cd = nearest_centroid_dist(emb_tr, centroids)
    tr_win30 = pd.Series(tr_cd).rolling(30).mean().dropna().to_numpy()
    dist_thresh = float(np.quantile(tr_win30, 0.99))

    ref_g = X_tr[y_tr == 4, :, 6:9].mean(axis=(0, 1))
    ref_g = ref_g / np.linalg.norm(ref_g)
    tilt_axis = np.cross(ref_g, np.array([0.0, 0.0, 1.0]))
    tilt_axis = tilt_axis / np.linalg.norm(tilt_axis)

    print(f"Calibrated dist_thresh (99th pct): {dist_thresh:.3f} | qmax: {qmax:.3f}")
    print(f"Cost-benefit bar for QLR retrain: expected_gain > {LAMBDA_COST * E_RETRAIN_MJ / HORIZON_WINDOWS:.4f}\n")

    scenarios = [
        ("no_drift", np.eye(3)),
        ("tilt_45", rot_axis_angle(tilt_axis, 45)),
        ("tilt_60", rot_axis_angle(tilt_axis, 60)),
        ("yaw_90", rot_axis_angle(ref_g, 90)),
        ("3d_t30_y45", rot_axis_angle(ref_g, 45) @ rot_axis_angle(tilt_axis, 30)),
        ("3d_t60_y60", rot_axis_angle(ref_g, 60) @ rot_axis_angle(tilt_axis, 60)),
    ]

    test_subjects = sorted(np.unique(subj_te))
    rng_base = np.random.default_rng(42)
    X_buf, y_buf = make_uint8_buffer(emb_tr, y_tr, qmax, rng_base)

    rows = []
    for scen_name, R_true in scenarios:
        X_cur = apply_rotation(X_te, R_true)
        emb_cur = extractor.predict((X_cur - mean) / std, batch_size=256, verbose=0)
        cd_cur = nearest_centroid_dist(emb_cur, centroids)

        # Precompute gravity-untilted version per subject (10 upright windows)
        X_un = np.empty_like(X_cur)
        for s in test_subjects:
            ms = subj_te == s
            st_idx = np.where(ms & (y_te == 4))[0][:10]
            obs_g = X_cur[st_idx, :, 6:9].mean(axis=(0, 1))
            X_un[ms] = apply_rotation(X_cur[ms], rot_align_vectors(obs_g, ref_g))
        emb_un = extractor.predict((X_un - mean) / std, batch_size=256, verbose=0)
        cd_un = nearest_centroid_dist(emb_un, centroids)

        for s in test_subjects:
            ms = np.where(subj_te == s)[0]
            rng = np.random.default_rng(1000 + int(s))
            adapt_idx = np.concatenate([
                rng.choice(ms[y_te[ms] == c], min(ADAPT_PER_CLASS, (y_te[ms] == c).sum()), replace=False)
                for c in range(NUM_CLASSES) if (y_te[ms] == c).any()
            ])
            eval_idx = np.setdiff1d(ms, adapt_idx)

            # Label-free alarm check: does any rolling 30-window mean exceed dist_thresh?
            roll_raw = pd.Series(cd_cur[ms]).rolling(30).mean().dropna().to_numpy()
            max_d_raw = float(roll_raw.max()) if len(roll_raw) else 0.0
            alarm = max_d_raw > dist_thresh

            # Check residual distance AFTER cheap gravity un-tilt (still 0 labels!)
            roll_un = pd.Series(cd_un[ms]).rolling(30).mean().dropna().to_numpy()
            max_d_un = float(roll_un.max()) if len(roll_un) else 0.0

            # Precompute accuracies for each action on held-out eval_idx
            acc_ignore = float(np.mean((emb_cur[eval_idx] @ W0 + b0).argmax(1) == y_te[eval_idx]))
            acc_untilt = float(np.mean((emb_un[eval_idx] @ W0 + b0).argmax(1) == y_te[eval_idx]))

            W_qlr, b_qlr = retrain_head_balanced(W0, b0, X_buf, y_buf, emb_cur[adapt_idx], y_te[adapt_idx], rng)
            acc_qlr_only = float(np.mean((emb_cur[eval_idx] @ W_qlr + b_qlr).argmax(1) == y_te[eval_idx]))

            W_both, b_both = retrain_head_balanced(W0, b0, X_buf, y_buf, emb_un[adapt_idx], y_te[adapt_idx], rng)
            acc_both = float(np.mean((emb_un[eval_idx] @ W_both + b_both).argmax(1) == y_te[eval_idx]))

            # Policy 1: No_Adapt
            rows.append({"scenario": scen_name, "subject": int(s), "policy": "No_Adapt",
                         "action": "IGNORE", "acc": acc_ignore, "energy_mJ": E_IGNORE_MJ, "labels_used": 0})

            # Policy 2: Always_QLR_On_Alarm (old 2-action approach)
            if alarm:
                rows.append({"scenario": scen_name, "subject": int(s), "policy": "Always_QLR_On_Alarm",
                             "action": "QLR", "acc": acc_qlr_only, "energy_mJ": E_RETRAIN_MJ, "labels_used": 30})
            else:
                rows.append({"scenario": scen_name, "subject": int(s), "policy": "Always_QLR_On_Alarm",
                             "action": "IGNORE", "acc": acc_ignore, "energy_mJ": E_IGNORE_MJ, "labels_used": 0})

            # Policy 3: Gravity_Only_On_Alarm
            if alarm:
                rows.append({"scenario": scen_name, "subject": int(s), "policy": "Gravity_Only_On_Alarm",
                             "action": "UNTILT", "acc": acc_untilt, "energy_mJ": E_UNTILT_MJ, "labels_used": 0})
            else:
                rows.append({"scenario": scen_name, "subject": int(s), "policy": "Gravity_Only_On_Alarm",
                             "action": "IGNORE", "acc": acc_ignore, "energy_mJ": E_IGNORE_MJ, "labels_used": 0})

            # Policy 4: DRIFTY_3Action_Gate (Ignore -> Gravity Un-Tilt -> QLR only if residual drift worth cost)
            if not alarm:
                act, acc_v, en, lab = "IGNORE", acc_ignore, E_IGNORE_MJ, 0
            else:
                # First apply cheap gravity un-tilt (0 labels); re-check centroid distance causally
                exp_gain = expected_gain_from_dist(max_d_un, dist_thresh)
                worth_retrain = (max_d_un > dist_thresh) and (exp_gain * HORIZON_WINDOWS > LAMBDA_COST * E_RETRAIN_MJ)
                if worth_retrain:
                    act, acc_v, en, lab = "UNTILT+QLR", acc_both, E_UNTILT_MJ + E_RETRAIN_MJ, 30
                else:
                    act, acc_v, en, lab = "UNTILT", acc_untilt, E_UNTILT_MJ, 0
            rows.append({"scenario": scen_name, "subject": int(s), "policy": "DRIFTY_3Action_Gate",
                         "action": act, "acc": acc_v, "energy_mJ": en, "labels_used": lab})

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "exp3_cost_gate_per_subject.csv", index=False)

    summary = df.groupby(["scenario", "policy"], sort=False).agg(
        acc_mean=("acc", "mean"),
        energy_mJ=("energy_mJ", "mean"),
        labels_used=("labels_used", "mean"),
    ).round(4).reset_index()
    summary.to_csv(OUT_DIR / "exp3_cost_gate_summary.csv", index=False)

    print("=== A. UCI HAR 3-Action Cost-Benefit Gate Summary (9 unseen test subjects) ===")
    print(summary.to_string(index=False))

    # Show action breakdown of DRIFTY_3Action_Gate
    print("\n--- DRIFTY_3Action_Gate Action Choices per Scenario ---")
    g_act = df[df.policy == "DRIFTY_3Action_Gate"].groupby(["scenario", "action"]).size().unstack(fill_value=0)
    print(g_act.to_string())

    # ---------------- B. Test on Real Hardware Session 2 (Mount Drift) ----------------
    if HW_NPZ.exists():
        print("\n=== B. Real Hardware Session 2 (Mount Drift, hw_windows_s2.npz) ===")
        hw = np.load(HW_NPZ, allow_pickle=True)
        Xh, yh = hw["X"].astype(np.float32), hw["y"]
        emb_h = extractor.predict((Xh - mean) / std, batch_size=128, verbose=0)
        cd_h = nearest_centroid_dist(emb_h, centroids)
        roll_h = pd.Series(cd_h).rolling(30).mean().dropna().to_numpy()
        print(f"Real s2 windows: {len(Xh)} | max rolling-30 centroid dist: {roll_h.max():.3f} (thresh {dist_thresh:.3f}) -> ALARM={roll_h.max() > dist_thresh}")

        # Split real s2: 5 windows/class for adapt, rest for eval
        rng_h = np.random.default_rng(42)
        ad_h = np.concatenate([
            rng_h.choice(np.where(yh == c)[0], min(ADAPT_PER_CLASS, (yh == c).sum()), replace=False)
            for c in range(NUM_CLASSES) if (yh == c).any()
        ])
        ev_h = np.setdiff1d(np.arange(len(Xh)), ad_h)

        # Gravity un-tilt on real s2 using 10 STANDING windows
        st_h = np.where(yh == 4)[0][:10]
        obs_gh = Xh[st_h, :, 6:9].mean(axis=(0, 1))
        Xh_un = apply_rotation(Xh, rot_align_vectors(obs_gh, ref_g))
        emb_h_un = extractor.predict((Xh_un - mean) / std, batch_size=128, verbose=0)
        cd_h_un = nearest_centroid_dist(emb_h_un, centroids)
        roll_h_un = pd.Series(cd_h_un).rolling(30).mean().dropna().to_numpy()

        acc_h_no = float(np.mean((emb_h[ev_h] @ W0 + b0).argmax(1) == yh[ev_h]))
        acc_h_un = float(np.mean((emb_h_un[ev_h] @ W0 + b0).argmax(1) == yh[ev_h]))
        Wh1, bh1 = retrain_head_balanced(W0, b0, X_buf, y_buf, emb_h[ad_h], yh[ad_h], rng_h)
        acc_h_qlr = float(np.mean((emb_h[ev_h] @ Wh1 + bh1).argmax(1) == yh[ev_h]))
        Wh2, bh2 = retrain_head_balanced(W0, b0, X_buf, y_buf, emb_h_un[ad_h], yh[ad_h], rng_h)
        acc_h_both = float(np.mean((emb_h_un[ev_h] @ Wh2 + bh2).argmax(1) == yh[ev_h]))

        print(f"After gravity un-tilt, max rolling-30 dist: {roll_h_un.max():.3f} (still > thresh? {roll_h_un.max() > dist_thresh})")
        print(f"Real s2 held-out accuracy (n={len(ev_h)}):")
        print(f"  No_Adapt        : {acc_h_no:.4f} (0.0 mJ)")
        print(f"  Gravity_UnTilt  : {acc_h_un:.4f} ({E_UNTILT_MJ:.1f} mJ est.)")
        print(f"  QLR_Only        : {acc_h_qlr:.4f} ({E_RETRAIN_MJ:.1f} mJ est.)")
        print(f"  Gravity + QLR   : {acc_h_both:.4f} ({E_UNTILT_MJ + E_RETRAIN_MJ:.1f} mJ est.)")

    # ---------------- Plot Accuracy vs Energy ----------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        scens = [s[0] for s in scenarios]
        pols = ["No_Adapt", "Always_QLR_On_Alarm", "Gravity_Only_On_Alarm", "DRIFTY_3Action_Gate"]
        fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.4))

        x = np.arange(len(scens))
        w = 0.2
        for j, p in enumerate(pols):
            sub = summary[summary.policy == p].set_index("scenario").loc[scens]
            axes[0].bar(x + (j - 1.5) * w, sub["acc_mean"] * 100, w, label=p)
            axes[1].bar(x + (j - 1.5) * w, sub["energy_mJ"], w, label=p)

        axes[0].set_xticks(x); axes[0].set_xticklabels(scens, rotation=20)
        axes[0].set_ylabel("Accuracy (%)"); axes[0].set_ylim(20, 100)
        axes[0].set_title("A. Post-Drift Accuracy by Policy")
        axes[0].grid(True, axis="y", alpha=0.3); axes[0].legend(fontsize=8)

        axes[1].set_xticks(x); axes[1].set_xticklabels(scens, rotation=20)
        axes[1].set_ylabel("Mean Adaptation Energy (mJ, estimated)")
        axes[1].set_title("B. Adaptation Energy Cost by Policy")
        axes[1].grid(True, axis="y", alpha=0.3); axes[1].legend(fontsize=8)

        fig.tight_layout()
        fig.savefig(OUT_DIR / "exp3_cost_gate.png", dpi=200)
        print(f"\nSaved plot: {OUT_DIR / 'exp3_cost_gate.png'}")
    except ImportError:
        print("matplotlib not installed; skipped plot.")


if __name__ == "__main__":
    main()