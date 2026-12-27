"""
prep_and_eval_c2.py - Block C2: Diagnose s4 Stair Confusion & Evaluate s5 Remounts/Subjects
===========================================================================================
1. Runs immediately on existing hardware/data/s4/ to diagnose WHY walking &
   downstairs were confused with upstairs, and checks if zero-leakage QLR head
   adaptation fixes stair recognition on the rigid soldered board.
2. Automatically scans and evaluates new Stage 3 recordings once added:
     - hardware/data/s5_remount/{normal, tilt45, yaw90}/
     - hardware/data/s5_subjects/{sub02, sub03, sub04, sub05}/
"""

import glob
import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import butter, medfilt, sosfilt, sosfilt_zi
from sklearn.metrics import confusion_matrix, roc_auc_score

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import tensorflow as tf
from tensorflow import keras

tf.get_logger().setLevel("ERROR")

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "UCI HAR Dataset"
CNN_DIR = ROOT / "cnn_baseline"
HW_DATA = ROOT / "hardware" / "data"
OUT_DIR = Path(__file__).resolve().parent
OUT_DIR.mkdir(parents=True, exist_ok=True)

LABELS = ["WALKING", "UPSTAIRS", "DOWNSTAIRS", "SITTING", "STANDING", "LAYING"]
LABEL_MAP = {k: i for i, k in enumerate(LABELS)}
SIGNAL_NAMES = [
    "body_acc_x", "body_acc_y", "body_acc_z",
    "body_gyro_x", "body_gyro_y", "body_gyro_z",
    "total_acc_x", "total_acc_y", "total_acc_z",
]

HAR_CAL_OFFSET = np.array([-0.007502076, -0.001858286, -0.045385564])
HAR_CAL_GAIN = np.array([0.999251000, 0.998723341, 1.008457629])
HAR_R_S3 = np.array([
    [0.954352352, -0.041483631, 0.295788264],
    [-0.200551544, 0.644865231, 0.737514686],
    [-0.221338354, -0.763169668, 0.607109044],
])

E_GRAV_FULL_MJ = 17.69
E_QLR_RETRAIN_MJ = 183.81
HORIZON_WINDOWS = 200.0
LAMBDA_COST = 0.05
GUARD_GAP = 2


def load_uci(split_name):
    d = DATA_DIR / split_name
    ch = [pd.read_csv(d / "Inertial Signals" / f"{n}_{split_name}.txt",
                      sep=r"\s+", header=None).to_numpy(dtype=np.float32) for n in SIGNAL_NAMES]
    X = np.stack(ch, axis=-1)
    y = pd.read_csv(d / f"y_{split_name}.txt", sep=r"\s+", header=None)[0].to_numpy() - 1
    subj = pd.read_csv(d / f"subject_{split_name}.txt", sep=r"\s+", header=None)[0].to_numpy()
    return X, y, subj


def load_folder_windows(folder_path):
    files = sorted(glob.glob(str(Path(folder_path) / "*.csv")))
    raw_files = [f for f in files if not Path(f).name.startswith(("pred_", "confusion_"))]
    if not raw_files:
        return None, None
    sos20 = butter(3, 20.0 / 25.0, btype="low", output="sos")
    sos03 = butter(3, 0.3 / 25.0, btype="low", output="sos")
    zi20, zi03 = sosfilt_zi(sos20), sosfilt_zi(sos03)
    X_list, y_list = [], []
    for f in raw_files:
        stem = Path(f).name.upper()
        lab = next((v for k, v in LABEL_MAP.items() if f"_{k}_" in stem or stem.startswith(k)), None)
        if lab is None:
            continue
        df = pd.read_csv(f)
        if not {"ax_g", "ay_g", "az_g", "gx_rads", "gy_rads", "gz_rads"}.issubset(df.columns):
            continue
        acc = (df[["ax_g", "ay_g", "az_g"]].to_numpy(dtype=np.float64) - HAR_CAL_OFFSET) / HAR_CAL_GAIN
        gyr = df[["gx_rads", "gy_rads", "gz_rads"]].to_numpy(dtype=np.float64)
        for j in range(3):
            acc[:, j] = medfilt(acc[:, j], kernel_size=3)
            gyr[:, j] = medfilt(gyr[:, j], kernel_size=3)
            acc[:, j], _ = sosfilt(sos20, acc[:, j], zi=zi20 * acc[0, j])
            gyr[:, j], _ = sosfilt(sos20, gyr[:, j], zi=zi20 * gyr[0, j])
        grav = np.zeros_like(acc)
        for j in range(3):
            grav[:, j], _ = sosfilt(sos03, acc[:, j], zi=zi03 * acc[0, j])
        body = acc - grav
        sig = np.concatenate([body @ HAR_R_S3.T, gyr @ HAR_R_S3.T, acc @ HAR_R_S3.T], axis=1).astype(np.float32)
        sig = sig[150:max(150, len(sig) - 50)]
        for s in range(0, len(sig) - 127, 64):
            X_list.append(sig[s:s + 128])
            y_list.append(lab)
    if not X_list:
        return None, None
    return np.stack(X_list, axis=0), np.array(y_list, dtype=int)


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def rot_align_vectors(v_from, v_to):
    a = np.asarray(v_from, dtype=np.float64)
    b = np.asarray(v_to, dtype=np.float64)
    a /= max(np.linalg.norm(a), 1e-12)
    b /= max(np.linalg.norm(b), 1e-12)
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


def apply_rotation(X, R):
    RT = R.T.astype(np.float32)
    out = np.empty_like(X)
    out[:, :, 0:3] = X[:, :, 0:3] @ RT
    out[:, :, 3:6] = X[:, :, 3:6] @ RT
    out[:, :, 6:9] = X[:, :, 6:9] @ RT
    return out


def estimate_upright_gravity_labelfree(X_sub, mag_std_thresh=0.12):
    acc = X_sub[:, :, 6:9]
    mag_std = np.linalg.norm(acc, axis=2).std(axis=1)
    dyn = np.where(mag_std > mag_std_thresh)[0]
    if len(dyn) >= 3:
        return acc[dyn[:15]].mean(axis=(0, 1)), True
    return None, False


def contiguous_split_with_gap(n_total, y_all, per_class=5, gap=GUARD_GAP):
    adapt, blocked = [], set()
    for c in range(6):
        ci = np.where(y_all == c)[0]
        if len(ci) <= per_class + gap:
            continue
        chosen = ci[:per_class]
        adapt.extend(chosen.tolist())
        for idx in chosen:
            for d in range(-gap, gap + 1):
                if 0 <= idx + d < n_total:
                    blocked.add(int(idx + d))
    eval_idx = np.array([i for i in range(n_total) if i not in blocked], dtype=int)
    return np.array(adapt, dtype=int), eval_idx


def retrain_head_shuffled(W0, b0, X_buf, y_buf, X_new, y_new, seed=42):
    rng = np.random.default_rng(seed)
    X = np.concatenate([X_buf] + [X_new] * 3, axis=0)
    y = np.concatenate([y_buf] + [y_new] * 3, axis=0)
    W, b = W0.copy(), b0.copy()
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    Y = np.eye(6)[y]
    t, n = 0, len(y)
    shuf = rng.permutation(n)
    for _ in range(25):
        for s in range(0, n, 32):
            idx = shuf[s:min(s + 32, n)]
            g = (softmax(X[idx] @ W + b) - Y[idx]) / len(idx)
            gW, gb = X[idx].T @ g, g.sum(0)
            t += 1
            for p, gr, m, v in ((W, gW, mW, vW), (b, gb, mb, vb)):
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= 3e-3 * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return W, b


def main():
    print("Loading UCI HAR + frozen reference CNN...")
    X_tr, y_tr, subj_tr = load_uci("train")
    mean = np.load(CNN_DIR / "norm_mean.npy").astype(np.float32)
    std = np.load(CNN_DIR / "norm_std.npy").astype(np.float32)
    full_model = keras.models.load_model(CNN_DIR / "har_cnn_full.keras", compile=False)
    extractor = keras.models.load_model(CNN_DIR / "har_cnn_embedding_extractor.keras", compile=False)
    W0, b0 = [w.astype(np.float32) for w in full_model.layers[-1].get_weights()]

    emb_tr = extractor.predict((X_tr - mean) / std, batch_size=256, verbose=0)
    qmax = float(emb_tr.max())
    centroids = np.stack([emb_tr[y_tr == c].mean(axis=0) for c in range(6)], axis=0)
    win30 = []
    for s in sorted(np.unique(subj_tr)):
        es = emb_tr[subj_tr == s]
        ds = np.linalg.norm(es[:, None, :] - centroids[None, :, :], axis=2).min(axis=1)
        win30.append(pd.Series(ds).rolling(30).mean().dropna().to_numpy())
    dist_thresh = float(np.quantile(np.concatenate(win30), 0.99))
    ref_g = X_tr[y_tr == 4, :, 6:9].mean(axis=(0, 1)); ref_g /= np.linalg.norm(ref_g)

    rng = np.random.default_rng(42)
    E_list, L_list = [], []
    for c in range(6):
        pick = rng.choice(np.where(y_tr == c)[0], 50, replace=False)
        q = (np.clip(emb_tr[pick] / qmax, 0, 1) * 255).astype(np.uint8)
        E_list.append(q.astype(np.float32) / 255.0 * qmax)
        L_list.append(np.full(50, c))
    X_buf, y_buf = np.concatenate(E_list), np.concatenate(L_list)

    # ---------------- 1. Diagnose s4 Walking / Downstairs / Upstairs ----------------
    print("\n=== 1. Diagnosing Session s4 Dynamic Classes (UCI Train vs Real s4) ===")
    Xs4, ys4 = load_folder_windows(HW_DATA / "s4")
    if Xs4 is not None:
        print(f"{'Class':11s} | {'UCI body_acc RMS':>16s} | {'s4 body_acc RMS':>15s} | {'UCI gyro RMS':>12s} | {'s4 gyro RMS':>11s} | {'s4 mean grav_x':>14s}")
        for c in [0, 1, 2]:
            u_ba = np.sqrt((X_tr[y_tr == c, :, 0:3] ** 2).mean())
            s_ba = np.sqrt((Xs4[ys4 == c, :, 0:3] ** 2).mean())
            u_gy = np.sqrt((X_tr[y_tr == c, :, 3:6] ** 2).mean())
            s_gy = np.sqrt((Xs4[ys4 == c, :, 3:6] ** 2).mean())
            s_gx = Xs4[ys4 == c, :, 6].mean()
            print(f"{LABELS[c]:11s} | {u_ba:16.4f} | {s_ba:15.4f} | {u_gy:12.4f} | {s_gy:11.4f} | {s_gx:14.4f}")

        emb_s4 = extractor.predict((Xs4 - mean) / std, batch_size=128, verbose=0)
        ad, ev = contiguous_split_with_gap(len(Xs4), ys4, per_class=5, gap=GUARD_GAP)
        p_frozen = (emb_s4[ev] @ W0 + b0).argmax(1)
        Wq, bq = retrain_head_shuffled(W0, b0, X_buf, y_buf, emb_s4[ad], ys4[ad])
        p_qlr = (emb_s4[ev] @ Wq + bq).argmax(1)
        print(f"\ns4 Zero-Leakage Held-Out Accuracy (n={len(ev)}, +/-{GUARD_GAP} gap):")
        print(f"  Frozen CNN : {np.mean(p_frozen == ys4[ev])*100:.1f}%")
        print(f"  After QLR  : {np.mean(p_qlr == ys4[ev])*100:.1f}%  (using 30 labels + 8-bit replay buffer)")
        for c in range(6):
            mc = ys4[ev] == c
            if mc.any():
                print(f"    {LABELS[c]:11s} (n={mc.sum():2d}): Frozen={np.mean(p_frozen[mc]==c)*100:5.1f}% -> QLR={np.mean(p_qlr[mc]==c)*100:5.1f}%")

    # ---------------- 2. Auto-Evaluate Any Stage 3 Folders Present ----------------
    candidates = (
        sorted(glob.glob(str(HW_DATA / "s5_remount" / "*"))) +
        sorted(glob.glob(str(HW_DATA / "s5_subjects" / "*")))
    )
    folders = [Path(p) for p in candidates if Path(p).is_dir()]
    if not folders:
        print("\n=== 2. Stage 3 Folders (s5_remount / s5_subjects) ===")
        print("  No s5 folders recorded yet. Create & record into:")
        print("    hardware/data/s5_remount/normal/")
        print("    hardware/data/s5_remount/tilt45/")
        print("    hardware/data/s5_remount/yaw90/")
        print("    hardware/data/s5_subjects/sub02/ .. sub05/")
        return

    print("\n=== 2. Stage 3 Hardware Evaluation (Zero-Leakage DRIFTY v2) ===")
    rows = []
    for fld in folders:
        Xf, yf = load_folder_windows(fld)
        if Xf is None or len(Xf) < 35:
            continue
        ef = extractor.predict((Xf - mean) / std, batch_size=128, verbose=0)
        df_cd = np.linalg.norm(ef[:, None, :] - centroids[None, :, :], axis=2).min(axis=1)
        max_d = float(pd.Series(df_cd).rolling(30).mean().dropna().max())
        alarm = max_d > dist_thresh

        gf, ok = estimate_upright_gravity_labelfree(Xf)
        Xf_un = apply_rotation(Xf, rot_align_vectors(gf, ref_g)) if ok else Xf
        ef_un = extractor.predict((Xf_un - mean) / std, batch_size=128, verbose=0)
        df_un = np.linalg.norm(ef_un[:, None, :] - centroids[None, :, :], axis=2).min(axis=1)
        max_d_un = float(pd.Series(df_un).rolling(30).mean().dropna().max())

        ad, ev = contiguous_split_with_gap(len(Xf), yf, per_class=5, gap=GUARD_GAP)
        acc_no = float(np.mean((ef[ev] @ W0 + b0).argmax(1) == yf[ev]))
        acc_un = float(np.mean((ef_un[ev] @ W0 + b0).argmax(1) == yf[ev]))
        W1, b1 = retrain_head_shuffled(W0, b0, X_buf, y_buf, ef[ad], yf[ad])
        acc_qlr = float(np.mean((ef[ev] @ W1 + b1).argmax(1) == yf[ev]))
        W2, b2 = retrain_head_shuffled(W0, b0, X_buf, y_buf, ef_un[ad], yf[ad])
        acc_both = float(np.mean((ef_un[ev] @ W2 + b2).argmax(1) == yf[ev]))

        if not alarm:
            act, acc_g, mj = "IGNORE", acc_no, 0.0
        else:
            eg = float(np.clip(0.04 * max(0.0, max_d_un - dist_thresh), 0.0, 0.35))
            if (max_d_un > dist_thresh) and (eg * HORIZON_WINDOWS > LAMBDA_COST * E_QLR_RETRAIN_MJ):
                act, acc_g, mj = "UNTILT+QLR", acc_both, E_GRAV_FULL_MJ + E_QLR_RETRAIN_MJ
            else:
                act, acc_g, mj = "UNTILT", acc_un, E_GRAV_FULL_MJ

        rows.append({
            "folder": f"{fld.parent.name}/{fld.name}", "n_eval": len(ev),
            "max_d": round(max_d, 2), "alarm": alarm, "gate_action": act,
            "No_Adapt": round(acc_no, 3), "Grav_0Lbl": round(acc_un, 3),
            "QLR_Only": round(acc_qlr, 3), "DRIFTY_Gate": round(acc_g, 3),
            "energy_mJ": round(mj, 2),
        })
    res = pd.DataFrame(rows)
    res.to_csv(OUT_DIR / "stage3_hardware_summary.csv", index=False)
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()