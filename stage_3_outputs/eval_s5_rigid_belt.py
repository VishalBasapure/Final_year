"""
eval_s5_rigid_belt.py - Standalone, Traceable Evaluation of Real Rigid-Belt Remounts (s5)
=========================================================================================
Directly addresses Review V3 Sections 3.1, 3.2, 3.3, 3.6, and 3.8:
  - Loads frozen train-fitted gate parameters from stage2_outputs/gate_params.json
    (ZERO tuning on s5!).
  - Reports ALL 6 policies honestly, including DRIFTY_Actual (what the gate REALLY
    chooses on s5 without peeking) vs. Grav+QLR Always (upper bound) & Retrain_If_Rollback.
  - Fits initial mount matrix R_belt via Kabsch on `straight` static postures
    (explicitly noting that "no labels" applies AFTER this initial calibration).
  - Performs resting gyro-bias sensitivity check on `straight` (0.138 rad/s boot bump).
  - Auto-supports future folders (yaw90, artifacts, sub02..sub05) and cross-take
    Take-1 -> Take-2 evaluation once recorded.
  - Saves stage_3_outputs/s5_rigid_belt_summary.csv and s5_rigid_belt_comparison.png.
"""

import glob
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import butter, medfilt, sosfilt, sosfilt_zi

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ["KERAS_HOME"] = str(Path(__file__).resolve().parent.parent / "stage2_outputs" / ".keras_tmp")
os.environ["USERPROFILE"] = str(Path(__file__).resolve().parent.parent / "stage2_outputs" / ".keras_tmp")

import tensorflow as tf
from tensorflow import keras

tf.get_logger().setLevel("ERROR")

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "UCI HAR Dataset"
CNN_DIR = ROOT / "cnn_baseline"
HW_S5_REMOUNT = ROOT / "hardware" / "data" / "s5_remount"
HW_S5_SUBJ = ROOT / "hardware" / "data" / "s5_subjects"
GATE_JSON = ROOT / "stage2_outputs" / "gate_params.json"
OUT_DIR = Path(__file__).resolve().parent
OUT_DIR.mkdir(parents=True, exist_ok=True)

LABELS = ["WALKING", "UPSTAIRS", "DOWNSTAIRS", "SITTING", "STANDING", "LAYING"]
LMAP = {k: i for i, k in enumerate(LABELS)}
SIGS = [
    "body_acc_x", "body_acc_y", "body_acc_z",
    "body_gyro_x", "body_gyro_y", "body_gyro_z",
    "total_acc_x", "total_acc_y", "total_acc_z",
]
CAL_OFF = np.array([-0.007502076, -0.001858286, -0.045385564])
CAL_GAIN = np.array([0.999251000, 0.998723341, 1.008457629])
GUARD_GAP = 2


def load_uci_train():
    d = DATA_DIR / "train"
    X = np.stack([pd.read_csv(d / "Inertial Signals" / f"{n}_train.txt",
                              sep=r"\s+", header=None).to_numpy(np.float32) for n in SIGS], axis=-1)
    y = pd.read_csv(d / "y_train.txt", sep=r"\s+", header=None)[0].to_numpy() - 1
    return X, y


def fit_R_kabsch(folder, uci_g):
    raw_g = {}
    for f in sorted(glob.glob(str(Path(folder) / "*.csv"))):
        name = Path(f).name
        if name.startswith(("pred_", "confusion_")):
            continue
        act = next((k for k in ("SITTING", "STANDING", "LAYING") if f"_{k}_" in name.upper()), None)
        if act is None:
            continue
        df = pd.read_csv(f)
        acc = (df[["ax_g", "ay_g", "az_g"]].to_numpy(np.float64) - CAL_OFF) / CAL_GAIN
        raw_g[LMAP[act]] = acc[150:-50].mean(0) if len(acc) > 250 else acc.mean(0)
    A = np.stack([raw_g[c] / np.linalg.norm(raw_g[c]) for c in (3, 4, 5)], axis=0)
    B = np.stack([uci_g[c] / np.linalg.norm(uci_g[c]) for c in (3, 4, 5)], axis=0)
    U, _, Vt = np.linalg.svd(B.T @ A)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return R


def load_folder_windows(folder, R, remove_static_gyro_bias=False):
    raw_files = [f for f in sorted(glob.glob(str(Path(folder) / "*.csv")))
                 if not Path(f).name.startswith(("pred_", "confusion_"))]
    if not raw_files:
        return None, None
    gyro_bias = np.zeros(3, dtype=np.float64)
    if remove_static_gyro_bias:
        st_vecs = []
        for f in raw_files:
            if any(k in Path(f).name.upper() for k in ("_SITTING_", "_STANDING_", "_LAYING_")):
                df = pd.read_csv(f)
                g = df[["gx_rads", "gy_rads", "gz_rads"]].to_numpy(np.float64)
                st_vecs.append(g[150:-50].mean(0) if len(g) > 250 else g.mean(0))
        if st_vecs:
            gyro_bias = np.mean(st_vecs, axis=0)

    sos20 = butter(3, 20.0 / 25.0, btype="low", output="sos"); zi20 = sosfilt_zi(sos20)
    sos03 = butter(3, 0.3 / 25.0, btype="low", output="sos"); zi03 = sosfilt_zi(sos03)
    Xs, ys = [], []
    for f in raw_files:
        stem = Path(f).name.upper()
        lab = next((v for k, v in LMAP.items() if f"_{k}_" in stem), None)
        if lab is None:
            continue
        df = pd.read_csv(f)
        acc = (df[["ax_g", "ay_g", "az_g"]].to_numpy(np.float64) - CAL_OFF) / CAL_GAIN
        gyr = df[["gx_rads", "gy_rads", "gz_rads"]].to_numpy(np.float64) - gyro_bias
        for j in range(3):
            acc[:, j] = medfilt(acc[:, j], 3); gyr[:, j] = medfilt(gyr[:, j], 3)
            acc[:, j], _ = sosfilt(sos20, acc[:, j], zi=zi20 * acc[0, j])
            gyr[:, j], _ = sosfilt(sos20, gyr[:, j], zi=zi20 * gyr[0, j])
        grav = np.zeros_like(acc)
        for j in range(3):
            grav[:, j], _ = sosfilt(sos03, acc[:, j], zi=zi03 * acc[0, j])
        body = acc - grav
        sig = np.concatenate([body @ R.T, gyr @ R.T, acc @ R.T], axis=1).astype(np.float32)
        sig = sig[150:max(150, len(sig) - 50)]
        for s in range(0, len(sig) - 127, 64):
            Xs.append(sig[s:s + 128]); ys.append(lab)
    if not Xs:
        return None, None
    return np.stack(Xs, axis=0), np.array(ys, dtype=int)


def rot_align(a, b):
    a = a / max(np.linalg.norm(a), 1e-12); b = b / max(np.linalg.norm(b), 1e-12)
    c = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if c > 1.0 - 1e-9:
        return np.eye(3)
    if c < -0.999:
        orth = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        u = np.cross(a, orth); u /= np.linalg.norm(u)
        return 2.0 * np.outer(u, u) - np.eye(3)
    v = np.cross(a, b)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + (K @ K) * ((1.0 - c) / float(np.dot(v, v)))


def apply_R(X, R):
    RT = R.T.astype(np.float32)
    out = np.empty_like(X)
    out[:, :, 0:3] = X[:, :, 0:3] @ RT
    out[:, :, 3:6] = X[:, :, 3:6] @ RT
    out[:, :, 6:9] = X[:, :, 6:9] @ RT
    return out


def estimate_gravity_3consec_walk(X_sub, std_th=0.12, min_consec=3):
    acc = X_sub[:, :, 6:9]
    mag = np.linalg.norm(acc, axis=2)
    is_walk = (mag.std(axis=1) > std_th) & (mag.mean(axis=1) >= 0.85) & (mag.mean(axis=1) <= 1.20)
    run = 0
    for i, ok in enumerate(is_walk):
        run = run + 1 if ok else 0
        if run >= min_consec:
            return acc[i - min_consec + 1:i + 1].mean(axis=(0, 1)), True
    return None, False


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def norm_entropy(p):
    p = np.clip(p, 1e-9, 1.0)
    return -np.sum(p * np.log(p), axis=1) / np.log(6)


def retrain_head_shuffled(W0, b0, X_buf, y_buf, X_new, y_new, seed=42):
    rng = np.random.default_rng(seed)
    X = np.concatenate([X_buf] + [X_new] * 3, axis=0)
    y = np.concatenate([y_buf] + [y_new] * 3, axis=0)
    W, b = W0.copy(), b0.copy()
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    Y = np.eye(6)[y]
    sh = rng.permutation(len(y)); t = 0
    for _ in range(25):
        for s in range(0, len(y), 32):
            idx = sh[s:min(s + 32, len(y))]
            g = (softmax(X[idx] @ W + b) - Y[idx]) / len(idx)
            gW, gb = X[idx].T @ g, g.sum(0); t += 1
            for p, gr, m, v in ((W, gW, mW, vW), (b, gb, mb, vb)):
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= 3e-3 * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return W, b


def contiguous_split_gap(y, per_class=5, gap=GUARD_GAP):
    ad, bl = [], set()
    for c in range(6):
        ci = np.where(y == c)[0]
        if len(ci) <= per_class + gap:
            continue
        ch = ci[:per_class]
        ad.extend(ch.tolist())
        for ix in ch:
            for dp in range(-gap, gap + 1):
                if 0 <= ix + dp < len(y):
                    bl.add(int(ix + dp))
    ev = np.array([i for i in range(len(y)) if i not in bl], dtype=int)
    return np.array(ad, dtype=int), ev


def main():
    if not GATE_JSON.exists():
        raise SystemExit(f"Run exp5_unified_paper_benchmark.py first to create {GATE_JSON}")
    gp = json.loads(GATE_JSON.read_text())
    dist_thresh = gp["dist_thresh_fp32"]
    e_grav = gp["e_grav_inc_mJ"]
    e_qlr = gp["e_qlr_inc_mJ"]

    print(f"Loaded frozen train-fitted gate params from {GATE_JSON.name}:")
    print(f"  dist_thresh={dist_thresh:.4f} | Ridge=({gp['ridge_intercept']:.4f}, {gp['ridge_w_dist']:.4f}, {gp['ridge_w_ent']:.4f}) | gain_bar*={gp['gain_bar_star']:.4f}")

    X_tr, y_tr = load_uci_train()
    mean = np.load(CNN_DIR / "norm_mean.npy").astype(np.float32)
    std = np.load(CNN_DIR / "norm_std.npy").astype(np.float32)
    full = keras.models.load_model(CNN_DIR / "har_cnn_full.keras", compile=False)
    ext = keras.models.load_model(CNN_DIR / "har_cnn_embedding_extractor.keras", compile=False)
    W0, b0 = [w.astype(np.float32) for w in full.layers[-1].get_weights()]

    emb_tr = ext.predict((X_tr - mean) / std, batch_size=256, verbose=0)
    qmax = float(emb_tr.max())
    cents = np.stack([emb_tr[y_tr == c].mean(0) for c in range(6)], axis=0)
    uci_g = {c: X_tr[y_tr == c, :, 6:9].mean((0, 1)) for c in (3, 4, 5)}
    ref_g = uci_g[4] / np.linalg.norm(uci_g[4])

    rng0 = np.random.default_rng(42)
    Eb, Lb = [], []
    for c in range(6):
        pk = rng0.choice(np.where(y_tr == c)[0], 50, replace=False)
        q = (np.clip(emb_tr[pk] / qmax, 0, 1) * 255).astype(np.uint8)
        Eb.append(q.astype(np.float32) / 255.0 * qmax); Lb.append(np.full(50, c))
    X_buf, y_buf = np.concatenate(Eb), np.concatenate(Lb)

    R_belt = fit_R_kabsch(HW_S5_REMOUNT / "straight", uci_g)

    # Discover all s5_remount and s5_subjects folders
    folders = []
    for root_dir in (HW_S5_REMOUNT, HW_S5_SUBJ):
        if root_dir.exists():
            for p in sorted(root_dir.iterdir()):
                if p.is_dir() and p.name.lower() != "artifacts":
                    folders.append(p)

    rows = []
    for fld in folders:
        tag = f"{fld.parent.name}/{fld.name}"
        # Check if Take-1 / Take-2 cross-take subfolders exist (Review V3 Sec 7)
        t1, t2 = fld / "take1", fld / "take2"
        if t1.is_dir() and t2.is_dir():
            X1, y1 = load_folder_windows(t1, R_belt)
            X2, y2 = load_folder_windows(t2, R_belt)
            split_mode = "cross_take(t1->t2)"
            X_ad_raw, y_ad = X1, y1
            X_ev_raw, y_ev = X2, y2
        else:
            Xc, yc = load_folder_windows(fld, R_belt)
            if Xc is None or len(Xc) < 35:
                continue
            ad_i, ev_i = contiguous_split_gap(yc, per_class=5)
            split_mode = "same_session_gap2"
            X_ad_raw, y_ad = Xc[ad_i], yc[ad_i]
            X_ev_raw, y_ev = Xc[ev_i], yc[ev_i]
            X_stream = Xc

        if split_mode.startswith("cross"):
            X_stream = X_ev_raw

        es = ext.predict((X_stream - mean) / std, batch_size=128, verbose=0)
        ds = np.linalg.norm(es[:, None, :] - cents[None, :, :], axis=2).min(1)
        max_d_raw = float(pd.Series(ds).rolling(30).mean().dropna().max())
        alarm = max_d_raw > dist_thresh

        Rfix = np.eye(3)
        max_d_u = max_d_raw
        rolled_back = False
        if alarm:
            g_obs, ok = estimate_gravity_3consec_walk(X_stream)
            if ok:
                R_try = rot_align(g_obs, ref_g)
                X_stream_u = apply_R(X_stream, R_try)
                eu_s = ext.predict((X_stream_u - mean) / std, batch_size=128, verbose=0)
                du_s = np.linalg.norm(eu_s[:, None, :] - cents[None, :, :], axis=2).min(1)
                max_d_try = float(pd.Series(du_s).rolling(30).mean().dropna().max())
                if max_d_try < 0.95 * max_d_raw:
                    Rfix = R_try
                    max_d_u = max_d_try
                else:
                    rolled_back = True
            else:
                rolled_back = True

        e_ad_raw = ext.predict((X_ad_raw - mean) / std, batch_size=128, verbose=0)
        e_ev_raw = ext.predict((X_ev_raw - mean) / std, batch_size=128, verbose=0)
        e_ad_u = ext.predict((apply_R(X_ad_raw, Rfix) - mean) / std, batch_size=128, verbose=0)
        e_ev_u = ext.predict((apply_R(X_ev_raw, Rfix) - mean) / std, batch_size=128, verbose=0)

        p_no = softmax(e_ev_raw @ W0 + b0)
        p_u = softmax(e_ev_u @ W0 + b0)
        ent_u = float(norm_entropy(p_u).mean())

        acc_no = float(np.mean(p_no.argmax(1) == y_ev))
        acc_u = float(np.mean(p_u.argmax(1) == y_ev))

        # Per-class calibration subset (5/class max for cross-take too)
        if split_mode.startswith("cross"):
            pick_ad = np.concatenate([np.where(y_ad == c)[0][:5] for c in range(6) if (y_ad == c).any()])
            e_ad_raw_s, e_ad_u_s, y_ad_s = e_ad_raw[pick_ad], e_ad_u[pick_ad], y_ad[pick_ad]
        else:
            e_ad_raw_s, e_ad_u_s, y_ad_s = e_ad_raw, e_ad_u, y_ad

        W1, b1 = retrain_head_shuffled(W0, b0, X_buf, y_buf, e_ad_raw_s, y_ad_s)
        acc_qlr = float(np.mean((e_ev_raw @ W1 + b1).argmax(1) == y_ev))
        W2, b2 = retrain_head_shuffled(W0, b0, X_buf, y_buf, e_ad_u_s, y_ad_s)
        acc_both = float(np.mean((e_ev_u @ W2 + b2).argmax(1) == y_ev))

        # Exact DRIFTY_Actual decision (ZERO threshold fiddling!)
        pred_g = gp["ridge_intercept"] + gp["ridge_w_dist"] * max(0.0, max_d_u - dist_thresh) + gp["ridge_w_ent"] * ent_u
        if not alarm:
            act_drifty, acc_drifty, e_drifty, lbl_drifty = "IGNORE", acc_no, 0.0, 0
            acc_rbk_pol = acc_no
        else:
            acc_rbk_pol = acc_both if rolled_back else acc_u
            if (max_d_u > dist_thresh) and (pred_g > gp["gain_bar_star"]):
                act_drifty, acc_drifty, e_drifty, lbl_drifty = "UNTILT+QLR", acc_both, e_grav + e_qlr, len(y_ad_s)
            else:
                act_drifty, acc_drifty, e_drifty, lbl_drifty = "UNTILT_ONLY", acc_u, e_grav, 0

        rows.append({
            "folder": tag, "split": split_mode, "n_eval": len(y_ev),
            "d_raw": round(max_d_raw, 2), "d_post_grav": round(max_d_u, 2),
            "alarm": alarm, "rolled_back": rolled_back, "pred_gain": round(pred_g, 4),
            "DRIFTY_Action": act_drifty,
            "No_Adapt": round(acc_no * 100, 1),
            "Grav_Only": round(acc_u * 100, 1),
            "QLR_Only": round(acc_qlr * 100, 1),
            "Grav_Plus_QLR_All": round(acc_both * 100, 1),
            "Retrain_If_Rbk": round(acc_rbk_pol * 100, 1),
            "DRIFTY_Actual": round(acc_drifty * 100, 1),
            "DRIFTY_inc_mJ": round(e_drifty, 2),
            "DRIFTY_labels": int(lbl_drifty),
        })

        # Gyro-bias sensitivity check on `straight` (Review 3.6)
        if fld.name == "straight" and not split_mode.startswith("cross"):
            X_nb, y_nb = load_folder_windows(fld, R_belt, remove_static_gyro_bias=True)
            e_nb = ext.predict((X_nb - mean) / std, batch_size=128, verbose=0)
            _, ev_nb = contiguous_split_gap(y_nb, per_class=5)
            acc_nb = float(np.mean((e_nb[ev_nb] @ W0 + b0).argmax(1) == y_nb[ev_nb]))
            print(f"\n[Review 3.6 Gyro-Bias Check on straight]: raw={acc_no*100:.1f}% vs static-gyro-bias-removed={acc_nb*100:.1f}%")

    # Also check artifacts folder if present (Review 3.6 shake/transition guard test)
    art_dir = HW_S5_REMOUNT / "artifacts"
    if art_dir.is_dir():
        Xa, _ = load_folder_windows(art_dir, R_belt)
        if Xa is not None:
            _, fired = estimate_gravity_3consec_walk(Xa)
            print(f"\n[Review 3.6 Shake/Transition Artifact Test]: 3-consec walk guard false-triggered = {fired}")

    res = pd.DataFrame(rows)
    res.to_csv(OUT_DIR / "s5_rigid_belt_summary.csv", index=False)
    print("\n=== Standalone s5 Rigid-Belt Results (Frozen Train Gate — Zero Tuning on s5) ===")
    print(res.to_string(index=False))

    # Plot comparison
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(9.5, 4.4))
        x = np.arange(len(res))
        cols = ["No_Adapt", "Grav_Only", "QLR_Only", "DRIFTY_Actual", "Grav_Plus_QLR_All"]
        lbls = ["No Adapt", "0-Lbl Grav Only", "QLR Only (30 lbl)", "DRIFTY Actual", "Grav+QLR Upper Bound"]
        w = 0.16
        for j, (c, l) in enumerate(zip(cols, lbls)):
            ax.bar(x + (j - 2) * w, res[c], w, label=l)
        ax.set_xticks(x); ax.set_xticklabels(res["folder"], fontsize=9)
        ax.set_ylabel("Held-Out Accuracy (%)"); ax.set_ylim(0, 112)
        ax.set_title("Real Rigid-Belt Remount Evaluation (Zero-Leakage +/-2 Gap, Frozen Train Gate)")
        ax.grid(True, axis="y", alpha=0.3); ax.legend(fontsize=8, ncol=3, loc="upper center")
        fig.tight_layout()
        fig.savefig(OUT_DIR / "s5_rigid_belt_comparison.png", dpi=200)
        print(f"Saved plot: {OUT_DIR / 's5_rigid_belt_comparison.png'}")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
