"""
exp2_labelfree_triggers.py - Stage 2 Part 2: Label-Free Drift Detection
=======================================================================
Compares label-free drift detectors against oracle-label DDM on realistic
streams from the 9 unseen UCI HAR test subjects:
  - Control (no drift): normal subject stream with all activity transitions
    (including WALKING -> LAYING -> SITTING -> STANDING) to measure FALSE ALARMS.
  - Real drift streams:
      * Tilt 30 deg, Tilt 45 deg, Tilt 60 deg
      * Yaw 45 deg, Yaw 90 deg
      * Combined 3D (Tilt 30 + Yaw 45)
      * Mild cross-subject switch (A -> B, unrotated)

Detectors compared (all causal, online, zero future peeking):
  1. Oracle_DDM          : cheats by reading true error (0/1) every window
  2. Entropy_ADWIN       : label-free! ADWIN on normalized softmax entropy
  3. CentroidDist_ADWIN  : label-free! ADWIN on L2 distance to NEAREST training
                           class centroid in 64-d embedding space (1.5 KiB RAM)
  4. CentroidDist_Z      : label-free! Rolling window (W=30) mean nearest-centroid
                           distance exceeding train-calibrated threshold
  5. Hybrid_LabelFree    : label-free! Fires if CentroidDist_ADWIN OR Entropy_ADWIN

Writes all outputs to stage2_outputs/ (never touches existing files).
"""

import os
from pathlib import Path
import numpy as np
import pandas as pd
from river import drift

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
DETECTION_WINDOW = 100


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


def norm_entropy(probs):
    p = np.clip(probs, 1e-9, 1.0)
    return -np.sum(p * np.log(p), axis=1) / np.log(NUM_CLASSES)


def nearest_centroid_dist(emb, centroids):
    # emb: (N, 64), centroids: (6, 64)
    diff = emb[:, None, :] - centroids[None, :, :]
    dists = np.linalg.norm(diff, axis=2)  # (N, 6)
    return dists.min(axis=1)


def make_ddm():
    return drift.DDM() if hasattr(drift, "DDM") else drift.binary.DDM()


def run_detectors_on_stream(errors, ent, cdist, cdist_thresh):
    """Returns dict: detector_name -> list of flag indices."""
    ddm = make_ddm()
    adw_ent = drift.ADWIN(delta=0.002)
    adw_cd = drift.ADWIN(delta=0.002)

    flags = {
        "Oracle_DDM": [],
        "Entropy_ADWIN": [],
        "CentroidDist_ADWIN": [],
        "CentroidDist_Win30": [],
        "Hybrid_LabelFree": [],
    }
    win = []
    cooldown = 0
    for i in range(len(errors)):
        ddm.update(int(errors[i]))
        if getattr(ddm, "drift_detected", False):
            flags["Oracle_DDM"].append(i)

        adw_ent.update(float(ent[i]))
        ent_hit = bool(getattr(adw_ent, "drift_detected", False))
        if ent_hit:
            flags["Entropy_ADWIN"].append(i)

        adw_cd.update(float(cdist[i]))
        cd_hit = bool(getattr(adw_cd, "drift_detected", False))
        if cd_hit:
            flags["CentroidDist_ADWIN"].append(i)

        if ent_hit or cd_hit:
            flags["Hybrid_LabelFree"].append(i)

        win.append(float(cdist[i]))
        if len(win) > 30:
            win.pop(0)
        if cooldown > 0:
            cooldown -= 1
        elif len(win) == 30 and float(np.mean(win)) > cdist_thresh:
            flags["CentroidDist_Win30"].append(i)
            cooldown = 30  # refractory period so it doesn't fire every single sample
    return flags


def main():
    print("Loading UCI HAR train/test + frozen reference CNN...")
    X_tr, y_tr, _ = load_split("train")
    X_te, y_te, subj_te = load_split("test")
    mean = np.load(CNN_DIR / "norm_mean.npy").astype(np.float32)
    std = np.load(CNN_DIR / "norm_std.npy").astype(np.float32)

    full_model = keras.models.load_model(CNN_DIR / "har_cnn_full.keras", compile=False)
    extractor = keras.models.load_model(CNN_DIR / "har_cnn_embedding_extractor.keras", compile=False)
    W0, b0 = full_model.layers[-1].get_weights()

    # Calibrate 6 class centroids + distance threshold strictly on UCI TRAIN set
    emb_tr = extractor.predict((X_tr - mean) / std, batch_size=256, verbose=0)
    centroids = np.stack([emb_tr[y_tr == c].mean(axis=0) for c in range(NUM_CLASSES)], axis=0)
    tr_cdist = nearest_centroid_dist(emb_tr, centroids)
    # Threshold for 30-window mean distance: 99th percentile of rolling 30-window means on train
    tr_win_means = pd.Series(tr_cdist).rolling(30).mean().dropna().to_numpy()
    cdist_thresh = float(np.quantile(tr_win_means, 0.99))
    print(f"Train-calibrated CentroidDist_Win30 threshold (99th pct): {cdist_thresh:.3f}")

    # Reference gravity + tilt axis from train STANDING
    ref_g = X_tr[y_tr == 4, :, 6:9].mean(axis=(0, 1))
    ref_g = ref_g / np.linalg.norm(ref_g)
    tilt_axis = np.cross(ref_g, np.array([0.0, 0.0, 1.0]))
    tilt_axis = tilt_axis / np.linalg.norm(tilt_axis)

    def infer_features(X):
        emb = extractor.predict((X - mean) / std, batch_size=256, verbose=0)
        probs = softmax(emb @ W0 + b0)
        preds = probs.argmax(axis=1)
        ent = norm_entropy(probs)
        cd = nearest_centroid_dist(emb, centroids)
        return preds, ent, cd

    # Precompute unrotated test features
    preds_0, ent_0, cd_0 = infer_features(X_te)
    test_subjects = sorted(np.unique(subj_te))

    drift_configs = [
        ("no_drift_control", None),
        ("tilt_30", rot_axis_angle(tilt_axis, 30)),
        ("tilt_45", rot_axis_angle(tilt_axis, 45)),
        ("tilt_60", rot_axis_angle(tilt_axis, 60)),
        ("yaw_45", rot_axis_angle(ref_g, 45)),
        ("yaw_90", rot_axis_angle(ref_g, 90)),
        ("3d_t30_y45", rot_axis_angle(ref_g, 45) @ rot_axis_angle(tilt_axis, 30)),
    ]

    # Precompute rotated features for each drift config
    rot_cache = {}
    for name, R in drift_configs:
        if R is not None:
            Xr = apply_rotation(X_te, R)
            rot_cache[name] = infer_features(Xr)

    rows = []
    for name, R in drift_configs:
        for s in test_subjects:
            idx = np.where(subj_te == s)[0]
            dp = len(idx)  # stream = full unrotated subject -> full drifted (or repeated) subject
            err_a = (preds_0[idx] != y_te[idx]).astype(int)
            ent_a, cd_a = ent_0[idx], cd_0[idx]

            if R is None:
                # No-drift control: single normal subject stream (tests false alarms across activity changes)
                err_s, ent_s, cd_s = err_a, ent_a, cd_a
                is_drift = False
            else:
                p_b, ent_b, cd_b = rot_cache[name]
                err_b = (p_b[idx] != y_te[idx]).astype(int)
                err_s = np.concatenate([err_a, err_b])
                ent_s = np.concatenate([ent_a, ent_b[idx]])
                cd_s = np.concatenate([cd_a, cd_b[idx]])
                is_drift = True

            flags_map = run_detectors_on_stream(err_s, ent_s, cd_s, cdist_thresh)
            for det, fl in flags_map.items():
                if not is_drift:
                    rows.append({
                        "scenario": name, "subject": int(s), "detector": det,
                        "is_drift": False, "detected": False, "delay": np.nan,
                        "false_alarms": len(fl), "acc_drop": 0.0,
                    })
                else:
                    pre_fa = sum(1 for f in fl if f < dp)
                    post_hits = [f - dp for f in fl if dp <= f < dp + DETECTION_WINDOW]
                    rows.append({
                        "scenario": name, "subject": int(s), "detector": det,
                        "is_drift": True,
                        "detected": len(post_hits) > 0,
                        "delay": float(post_hits[0]) if post_hits else np.nan,
                        "false_alarms": pre_fa,
                        "acc_drop": float(err_b.mean() - err_a.mean()),
                    })

    # Also add mild cross-subject drift (all ordered pairs of unseen test subjects, 72 streams)
    for a in test_subjects:
        ia = np.where(subj_te == a)[0]
        err_a = (preds_0[ia] != y_te[ia]).astype(int)
        for b in test_subjects:
            if a == b:
                continue
            ib = np.where(subj_te == b)[0]
            err_b = (preds_0[ib] != y_te[ib]).astype(int)
            dp = len(ia)
            err_s = np.concatenate([err_a, err_b])
            ent_s = np.concatenate([ent_0[ia], ent_0[ib]])
            cd_s = np.concatenate([cd_0[ia], cd_0[ib]])
            flags_map = run_detectors_on_stream(err_s, ent_s, cd_s, cdist_thresh)
            for det, fl in flags_map.items():
                pre_fa = sum(1 for f in fl if f < dp)
                post_hits = [f - dp for f in fl if dp <= f < dp + DETECTION_WINDOW]
                rows.append({
                    "scenario": "mild_new_user", "subject": int(a * 100 + b), "detector": det,
                    "is_drift": True,
                    "detected": len(post_hits) > 0,
                    "delay": float(post_hits[0]) if post_hits else np.nan,
                    "false_alarms": pre_fa,
                    "acc_drop": float(err_b.mean() - err_a.mean()),
                })

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "exp2_labelfree_per_stream.csv", index=False)

    summary = df.groupby(["scenario", "detector"], sort=False).agg(
        streams=("detected", "count"),
        mean_acc_drop=("acc_drop", "mean"),
        detect_rate=("detected", "mean"),
        mean_delay=("delay", "mean"),
        mean_false_alarms=("false_alarms", "mean"),
    ).round(3).reset_index()
    summary.to_csv(OUT_DIR / "exp2_labelfree_summary.csv", index=False)

    print("\n=== Stage 2 Part 2: Label-Free Triggers vs Oracle DDM ===")
    print(summary.to_string(index=False))

    # Plot detection rate & false alarms across rotation scenarios
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        rot_scens = ["tilt_30", "tilt_45", "tilt_60", "yaw_45", "yaw_90", "3d_t30_y45"]
        dets = ["Oracle_DDM", "CentroidDist_Win30", "CentroidDist_ADWIN", "Entropy_ADWIN", "Hybrid_LabelFree"]
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))

        x = np.arange(len(rot_scens))
        w = 0.16
        for j, dname in enumerate(dets):
            sub = summary[(summary.scenario.isin(rot_scens)) & (summary.detector == dname)]
            sub = sub.set_index("scenario").loc[rot_scens]
            axes[0].bar(x + (j - 2) * w, sub["detect_rate"] * 100, w, label=dname)
        axes[0].set_xticks(x); axes[0].set_xticklabels(rot_scens, rotation=20)
        axes[0].set_ylabel("Detection rate (%) within 100 windows")
        axes[0].set_title("A. Drift Detection Rate (Rotation Scenarios)")
        axes[0].set_ylim(0, 112); axes[0].grid(True, axis="y", alpha=0.3)
        axes[0].legend(fontsize=8)

        ctrl = summary[summary.scenario == "no_drift_control"].set_index("detector").loc[dets]
        axes[1].bar(np.arange(len(dets)), ctrl["mean_false_alarms"], color="steelblue", alpha=0.85)
        axes[1].set_xticks(np.arange(len(dets)))
        axes[1].set_xticklabels(dets, rotation=20, ha="right")
        axes[1].set_ylabel("Mean false alarms / stream")
        axes[1].set_title("B. False Alarms on No-Drift Control Streams")
        axes[1].grid(True, axis="y", alpha=0.3)

        fig.tight_layout()
        fig.savefig(OUT_DIR / "exp2_labelfree_triggers.png", dpi=200)
        print(f"\nSaved plot: {OUT_DIR / 'exp2_labelfree_triggers.png'}")
    except ImportError:
        print("matplotlib not installed; skipped plot.")


if __name__ == "__main__":
    main()
