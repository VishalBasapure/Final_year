"""
exp5_unified_paper_benchmark.py - Unified, Reviewer-Proof DRIFTY Benchmark
==========================================================================
Closes ALL laptop/statistical items from Review V3 with strict file traceability:
  1. Single unified per-subject training threshold (dist_thresh = 9.003 FP32)
     used consistently across BOTH trigger detection (exp2 re-run) AND gating.
  2. Explicit physical cost-benefit equation inside the gate (Review 3.4):
       pred_gain(d_post, ent_post) > gain_bar(lambda, E_QLR_inc, N_labels)
     where gain_bar = lambda * (E_QLR_inc + gamma_L * N_labels) / H_horizon.
     Changing E_QLR_inc (e.g., 68.31 mJ) or N_labels (e.g., 12 vs 30) directly
     changes gate decisions. Both the Ridge gain model and lambda* are fitted
     STRICTLY on the 21 UCI TRAIN subjects (ZERO test-set peeking).
  3. Compares ALL 6 policies fairly side-by-side (Review 3.3):
       - No_Adapt
       - Always_QLR_On_Alarm
       - Gravity_Only_On_Alarm
       - Gravity_Plus_QLR_Always   (new baseline #1)
       - Retrain_If_Rollback       (new baseline #2)
       - DRIFTY_Cost_Gate          (full 3-action cost-benefit gate)
  4. Strict per-subject statistics (n = 9 independent subjects, NOT 54 repeated
     measures) + exact changed-run counts + train-calibrated Pareto sweep (Review 3.7).
  5. Exports frozen train-fitted gate parameters to stage2_outputs/gate_params.json
     so eval_s5_rigid_belt.py and har_drifty_live_v2.ino use the EXACT same rule.
"""

import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
from river import drift
from scipy.stats import wilcoxon
from sklearn.linear_model import Ridge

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
GUARD_GAP = 2
DETECTION_WINDOW = 100

# Measured untethered ESP32-S3 ABOVE-IDLE energy (mJ) from har_drifty_bench_v2.ino
E_GRAV_INC_MJ = 7.66
E_QLR_INC_MJ = 68.31
N_LABELS_RETRAIN = 30
HORIZON_WINDOWS = 200.0
# Relative weight converting 1 user label into equivalent mJ units (1 label = 2.0 mJ equiv -> 30 labels = 60 mJ equiv)
GAMMA_LABEL_MJ_EQ = 2.0


def load_uci(split_name):
    d = DATA_DIR / split_name
    ch = [pd.read_csv(d / "Inertial Signals" / f"{n}_{split_name}.txt",
                      sep=r"\s+", header=None).to_numpy(dtype=np.float32) for n in SIGNAL_NAMES]
    X = np.stack(ch, axis=-1)
    y = pd.read_csv(d / f"y_{split_name}.txt", sep=r"\s+", header=None)[0].to_numpy() - 1
    subj = pd.read_csv(d / f"subject_{split_name}.txt", sep=r"\s+", header=None)[0].to_numpy()
    return X, y, subj


def rot_axis_angle(axis, deg):
    axis = np.asarray(axis, dtype=np.float64)
    axis /= np.linalg.norm(axis)
    th = np.deg2rad(deg)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1.0 - np.cos(th)) * (K @ K)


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


def norm_entropy(probs):
    p = np.clip(probs, 1e-9, 1.0)
    return -np.sum(p * np.log(p), axis=1) / np.log(NUM_CLASSES)


def nearest_centroid_dist(emb, centroids):
    return np.linalg.norm(emb[:, None, :] - centroids[None, :, :], axis=2).min(axis=1)


def contiguous_split_with_gap(indices, y_all, per_class=5, gap=GUARD_GAP):
    adapt, blocked = [], set()
    pos_map = {int(idx): pos for pos, idx in enumerate(indices)}
    for c in range(NUM_CLASSES):
        ci = indices[y_all[indices] == c]
        if len(ci) <= per_class + gap:
            continue
        chosen = ci[:per_class]
        adapt.extend(chosen.tolist())
        for idx in chosen:
            p = pos_map[int(idx)]
            for dp in range(-gap, gap + 1):
                if 0 <= p + dp < len(indices):
                    blocked.add(int(indices[p + dp]))
    eval_idx = np.array([int(i) for i in indices if int(i) not in blocked], dtype=int)
    return np.array(adapt, dtype=int), eval_idx


def retrain_head_shuffled(W0, b0, X_buf, y_buf, X_new, y_new, rng):
    X = np.concatenate([X_buf] + [X_new] * 3, axis=0)
    y = np.concatenate([y_buf] + [y_new] * 3, axis=0)
    W, b = W0.copy(), b0.copy()
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    Y = np.eye(NUM_CLASSES)[y]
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


def gain_bar_from_cost(lam, e_qlr_inc=E_QLR_INC_MJ, n_labels=N_LABELS_RETRAIN,
                       gamma_lbl=GAMMA_LABEL_MJ_EQ, horizon=HORIZON_WINDOWS):
    """Explicit physical cost price of retraining (energy + labeling effort)."""
    total_cost_eq = e_qlr_inc + gamma_lbl * n_labels
    return float(lam * total_cost_eq / horizon)


def make_ddm():
    return drift.DDM() if hasattr(drift, "DDM") else drift.binary.DDM()


def run_trigger_benchmark_unified(X_te, y_te, subj_te, extractor, mean, std, W0, b0,
                                  centroids, dist_thresh, tilt_axis, ref_g):
    """Re-runs exp2 trigger detection using the EXACT unified per-subject dist_thresh (9.003)."""
    def infer_feat(X):
        e = extractor.predict((X - mean) / std, batch_size=256, verbose=0)
        p = softmax(e @ W0 + b0)
        return p.argmax(1), norm_entropy(p), nearest_centroid_dist(e, centroids)

    p0, ent0, cd0 = infer_feat(X_te)
    test_subjects = sorted(np.unique(subj_te))
    cfgs = [
        ("no_drift_control", None),
        ("tilt_30", rot_axis_angle(tilt_axis, 30)),
        ("tilt_45", rot_axis_angle(tilt_axis, 45)),
        ("tilt_60", rot_axis_angle(tilt_axis, 60)),
        ("yaw_45", rot_axis_angle(ref_g, 45)),
        ("yaw_90", rot_axis_angle(ref_g, 90)),
        ("3d_t30_y45", rot_axis_angle(ref_g, 45) @ rot_axis_angle(tilt_axis, 30)),
    ]
    rows = []
    for name, R in cfgs:
        if R is not None:
            pb, entb, cdb = infer_feat(apply_rotation(X_te, R))
        for s in test_subjects:
            idx = np.where(subj_te == s)[0]
            dp = len(idx)
            ea = (p0[idx] != y_te[idx]).astype(int)
            if R is None:
                err_s, ent_s, cd_s, is_d = ea, ent0[idx], cd0[idx], False
            else:
                eb = (pb[idx] != y_te[idx]).astype(int)
                err_s = np.concatenate([ea, eb])
                ent_s = np.concatenate([ent0[idx], entb[idx]])
                cd_s = np.concatenate([cd0[idx], cdb[idx]])
                is_d = True

            ddm = make_ddm()
            adw_e = drift.ADWIN(delta=0.002)
            fl = {"Oracle_DDM": [], "Entropy_ADWIN": [], "CentroidDist_Win30": []}
            win, cd_cool = [], 0
            for i in range(len(err_s)):
                ddm.update(int(err_s[i]))
                if getattr(ddm, "drift_detected", False):
                    fl["Oracle_DDM"].append(i)
                adw_e.update(float(ent_s[i]))
                if getattr(adw_e, "drift_detected", False):
                    fl["Entropy_ADWIN"].append(i)
                win.append(float(cd_s[i]))
                if len(win) > 30:
                    win.pop(0)
                if cd_cool > 0:
                    cd_cool -= 1
                elif len(win) == 30 and float(np.mean(win)) > dist_thresh:
                    fl["CentroidDist_Win30"].append(i)
                    cd_cool = 30

            for det, hits in fl.items():
                if not is_d:
                    rows.append({"scenario": name, "subject": int(s), "detector": det,
                                 "detected": False, "delay": np.nan, "false_alarms": len(hits)})
                else:
                    pre = sum(1 for f in hits if f < dp)
                    post = [f - dp for f in hits if dp <= f < dp + DETECTION_WINDOW]
                    rows.append({"scenario": name, "subject": int(s), "detector": det,
                                 "detected": len(post) > 0,
                                 "delay": float(post[0]) if post else np.nan,
                                 "false_alarms": pre})
    tdf = pd.DataFrame(rows)
    tsum = tdf.groupby(["scenario", "detector"], sort=False).agg(
        streams=("detected", "count"),
        detect_rate=("detected", "mean"),
        mean_delay=("delay", "mean"),
        total_fa=("false_alarms", "sum"),
        mean_fa=("false_alarms", "mean"),
    ).round(3).reset_index()
    tsum.to_csv(OUT_DIR / "exp5_trigger_unified.csv", index=False)
    return tsum


def main():
    print("Loading UCI HAR + frozen reference CNN...")
    X_tr, y_tr, subj_tr = load_uci("train")
    X_te, y_te, subj_te = load_uci("test")
    mean = np.load(CNN_DIR / "norm_mean.npy").astype(np.float32)
    std = np.load(CNN_DIR / "norm_std.npy").astype(np.float32)

    full_model = keras.models.load_model(CNN_DIR / "har_cnn_full.keras", compile=False)
    extractor = keras.models.load_model(CNN_DIR / "har_cnn_embedding_extractor.keras", compile=False)
    W0, b0 = [w.astype(np.float32) for w in full_model.layers[-1].get_weights()]

    # Single unified per-subject calibration strictly on 21 TRAIN subjects
    emb_tr = extractor.predict((X_tr - mean) / std, batch_size=256, verbose=0)
    qmax = float(emb_tr.max())
    centroids = np.stack([emb_tr[y_tr == c].mean(axis=0) for c in range(NUM_CLASSES)], axis=0)
    win30_tr = []
    for s in sorted(np.unique(subj_tr)):
        ds = nearest_centroid_dist(emb_tr[subj_tr == s], centroids)
        win30_tr.append(pd.Series(ds).rolling(30).mean().dropna().to_numpy())
    dist_thresh = float(np.quantile(np.concatenate(win30_tr), 0.99))

    ref_g = X_tr[y_tr == 4, :, 6:9].mean(axis=(0, 1))
    ref_g /= np.linalg.norm(ref_g)
    tilt_axis = np.cross(ref_g, np.array([0.0, 0.0, 1.0]))
    tilt_axis /= np.linalg.norm(tilt_axis)
    print(f"Unified per-subject FP32 dist_thresh (99th pct, 21 train subjects): {dist_thresh:.4f}")

    # ---------------- PART 1: Unified Trigger Benchmark (Review Sec 5) ----------------
    print("\n=== PART 1: Unified Trigger Benchmark (exact same thresh = %.3f) ===" % dist_thresh)
    tsum = run_trigger_benchmark_unified(X_te, y_te, subj_te, extractor, mean, std, W0, b0,
                                         centroids, dist_thresh, tilt_axis, ref_g)
    print(tsum.to_string(index=False))

    # Build uint8 replay buffer strictly from UCI TRAIN
    rng0 = np.random.default_rng(42)
    Eb, Lb = [], []
    for c in range(NUM_CLASSES):
        pick = rng0.choice(np.where(y_tr == c)[0], BUFFER_CAP, replace=False)
        q = (np.clip(emb_tr[pick] / qmax, 0, 1) * 255).astype(np.uint8)
        Eb.append(q.astype(np.float32) / 255.0 * qmax)
        Lb.append(np.full(BUFFER_CAP, c))
    X_buf, y_buf = np.concatenate(Eb), np.concatenate(Lb)

    # ---------------- PART 2: Train-Only Fit of Gain Model & Cost Weight lambda* ----------------
    print("\n=== PART 2: Fitting 2-Feature Gain Model + Physical Cost lambda* on 21 TRAIN Subjects ===")
    train_rots = [
        ("tr_0", np.eye(3)),
        ("tr_t45", rot_axis_angle(tilt_axis, 45)),
        ("tr_y90", rot_axis_angle(ref_g, 90)),
        ("tr_3d", rot_axis_angle(ref_g, 45) @ rot_axis_angle(tilt_axis, 30)),
    ]
    tr_subjects = sorted(np.unique(subj_tr))
    feat_X, target_gain, tr_meta = [], [], []
    for _, R in train_rots:
        Xr = apply_rotation(X_tr, R)
        er = extractor.predict((Xr - mean) / std, batch_size=256, verbose=0)
        for s in tr_subjects:
            ms = np.where(subj_tr == s)[0]
            dr = nearest_centroid_dist(er[ms], centroids)
            max_dr = float(pd.Series(dr).rolling(30).mean().dropna().max())
            g_obs, ok = estimate_gravity_3consec_walk(Xr[ms])
            rolled_back = False
            if ok:
                Xu = apply_rotation(Xr[ms], rot_align_vectors(g_obs, ref_g))
                eu = extractor.predict((Xu - mean) / std, batch_size=256, verbose=0)
                du = nearest_centroid_dist(eu, centroids)
                max_du = float(pd.Series(du).rolling(30).mean().dropna().max())
                if max_du >= 0.95 * max_dr:
                    eu, max_du, rolled_back = er[ms], max_dr, True
            else:
                eu, max_du, rolled_back = er[ms], max_dr, True

            ad, ev = contiguous_split_with_gap(np.arange(len(ms)), y_tr[ms], per_class=5)
            p_bef = softmax(eu[ev] @ W0 + b0)
            ent_m = float(norm_entropy(p_bef).mean())
            acc_bef = float(np.mean(p_bef.argmax(1) == y_tr[ms][ev]))
            Wq, bq = retrain_head_shuffled(W0, b0, X_buf, y_buf, eu[ad], y_tr[ms][ad], np.random.default_rng(42 + int(s)))
            acc_aft = float(np.mean((eu[ev] @ Wq + bq).argmax(1) == y_tr[ms][ev]))
            feat_X.append([max(0.0, max_du - dist_thresh), ent_m])
            target_gain.append(max(0.0, acc_aft - acc_bef))
            tr_meta.append({
                "alarm": max_dr > dist_thresh,
                "resid": max_du > dist_thresh,
                "rolled_back": rolled_back,
                "acc_bef": acc_bef, "acc_aft": acc_aft,
            })

    feat_X = np.array(feat_X)
    target_gain = np.array(target_gain)
    gain_model = Ridge(alpha=1.0).fit(feat_X, target_gain)
    pred_tr = np.clip(gain_model.predict(feat_X), 0.0, 0.5)
    print(f"  Train-fitted Ridge: pred_gain = {gain_model.intercept_:.4f} + {gain_model.coef_[0]:.4f}*excess_d + {gain_model.coef_[1]:.4f}*entropy")

    # Sweep explicit physical cost multiplier lambda STRICTLY on 21 TRAIN subjects
    lam_grid = [0.00, 0.02, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.30]
    tr_pareto = []
    max_tr_acc = np.mean([m["acc_aft"] if (m["alarm"] and m["resid"]) else m["acc_bef"] for m in tr_meta])
    lam_star = 0.0
    for lam in lam_grid:
        bar = gain_bar_from_cost(lam)
        accs, ens, lbls = [], [], []
        for m, pg in zip(tr_meta, pred_tr):
            if not m["alarm"]:
                accs.append(m["acc_bef"]); ens.append(0.0); lbls.append(0)
            elif m["resid"] and pg > bar:
                accs.append(m["acc_aft"]); ens.append(E_GRAV_INC_MJ + E_QLR_INC_MJ); lbls.append(N_LABELS_RETRAIN)
            else:
                accs.append(m["acc_bef"]); ens.append(E_GRAV_INC_MJ); lbls.append(0)
        ma = float(np.mean(accs))
        tr_pareto.append({"lambda": lam, "gain_bar": round(bar, 4),
                          "train_acc": round(ma, 4),
                          "train_inc_mJ": round(float(np.mean(ens)), 2),
                          "train_labels": round(float(np.mean(lbls)), 2)})
        if ma >= max_tr_acc - 0.005:
            lam_star = lam
    bar_star = gain_bar_from_cost(lam_star)
    pd.DataFrame(tr_pareto).to_csv(OUT_DIR / "exp5_train_pareto.csv", index=False)
    print(f"  Train-calibrated Pareto sweep (E_QLR_inc={E_QLR_INC_MJ} mJ, N_lbl={N_LABELS_RETRAIN}, gamma={GAMMA_LABEL_MJ_EQ}, H={HORIZON_WINDOWS}):")
    print(pd.DataFrame(tr_pareto).to_string(index=False))
    print(f"  Selected strictly on train (within 0.5 pp of max train acc): lambda* = {lam_star:.2f} -> gain_bar* = {bar_star:.4f}")

    # Sensitivity proof: what happens if MCU energy or label budget changes?
    print(f"  Cost-sensitivity proof at lambda*={lam_star:.2f}:")
    print(f"    ESP32-S3 (68.31 mJ, 30 lbl) -> gain_bar = {gain_bar_from_cost(lam_star, 68.31, 30):.4f}")
    print(f"    Low-label mode (68.31 mJ, 12 lbl) -> gain_bar = {gain_bar_from_cost(lam_star, 68.31, 12):.4f}")
    print(f"    Slower MCU (200.0 mJ, 30 lbl) -> gain_bar = {gain_bar_from_cost(lam_star, 200.0, 30):.4f}")

    # Save frozen train-fitted gate parameters for eval_s5_rigid_belt.py and firmware sync!
    gate_params = {
        "dist_thresh_fp32": round(dist_thresh, 6),
        "qmax_fp32": round(qmax, 6),
        "ridge_intercept": round(float(gain_model.intercept_), 6),
        "ridge_w_dist": round(float(gain_model.coef_[0]), 6),
        "ridge_w_ent": round(float(gain_model.coef_[1]), 6),
        "lambda_star": lam_star,
        "gain_bar_star": round(bar_star, 6),
        "e_grav_inc_mJ": E_GRAV_INC_MJ,
        "e_qlr_inc_mJ": E_QLR_INC_MJ,
        "gamma_label_mJ_eq": GAMMA_LABEL_MJ_EQ,
        "horizon_windows": HORIZON_WINDOWS,
        "n_labels": N_LABELS_RETRAIN,
    }
    (OUT_DIR / "gate_params.json").write_text(json.dumps(gate_params, indent=2))

    # ---------------- PART 3: Cold Evaluation of ALL 6 Policies on 9 Unseen Test Subjects ----------------
    print("\n=== PART 3: Cold Evaluation of ALL 6 Policies (9 Unseen Test Subjects, Zero Leakage) ===")
    test_subjects = sorted(np.unique(subj_te))
    scenarios = [
        ("no_drift", np.eye(3)),
        ("tilt_45", rot_axis_angle(tilt_axis, 45)),
        ("tilt_60", rot_axis_angle(tilt_axis, 60)),
        ("yaw_90", rot_axis_angle(ref_g, 90)),
        ("3d_t30_y45", rot_axis_angle(ref_g, 45) @ rot_axis_angle(tilt_axis, 30)),
        ("3d_t60_y60", rot_axis_angle(ref_g, 60) @ rot_axis_angle(tilt_axis, 60)),
    ]

    rows = []
    # Also store test Pareto curve across lam_grid (for visual reference; selection was train-only!)
    raw_test_cache = []
    for sname, R in scenarios:
        Xr = apply_rotation(X_te, R)
        er = extractor.predict((Xr - mean) / std, batch_size=256, verbose=0)
        for s in test_subjects:
            ms = np.where(subj_te == s)[0]
            dr = nearest_centroid_dist(er[ms], centroids)
            max_dr = float(pd.Series(dr).rolling(30).mean().dropna().max())
            alarm = max_dr > dist_thresh

            g_obs, ok = estimate_gravity_3consec_walk(Xr[ms])
            rolled_back = False
            if ok:
                Xu = apply_rotation(Xr[ms], rot_align_vectors(g_obs, ref_g))
                eu = extractor.predict((Xu - mean) / std, batch_size=256, verbose=0)
                du = nearest_centroid_dist(eu, centroids)
                max_du = float(pd.Series(du).rolling(30).mean().dropna().max())
                if max_du >= 0.95 * max_dr:
                    eu, max_du, rolled_back = er[ms], max_dr, True
            else:
                eu, max_du, rolled_back = er[ms], max_dr, True

            ad, ev = contiguous_split_with_gap(np.arange(len(ms)), y_te[ms], per_class=5)
            ye = y_te[ms][ev]
            acc_no = float(np.mean((er[ms][ev] @ W0 + b0).argmax(1) == ye))
            p_un = softmax(eu[ev] @ W0 + b0)
            acc_un = float(np.mean(p_un.argmax(1) == ye))
            ent_un = float(norm_entropy(p_un).mean())

            Wq1, bq1 = retrain_head_shuffled(W0, b0, X_buf, y_buf, er[ms][ad], y_te[ms][ad], np.random.default_rng(42 + int(s)))
            acc_qlr_raw = float(np.mean((er[ms][ev] @ Wq1 + bq1).argmax(1) == ye))
            Wq2, bq2 = retrain_head_shuffled(W0, b0, X_buf, y_buf, eu[ad], y_te[ms][ad], np.random.default_rng(42 + int(s)))
            acc_both = float(np.mean((eu[ev] @ Wq2 + bq2).argmax(1) == ye))

            pred_g = float(np.clip(gain_model.predict([[max(0.0, max_du - dist_thresh), ent_un]])[0], 0.0, 0.5))
            raw_test_cache.append((alarm, max_du > dist_thresh, pred_g, acc_no, acc_un, acc_both))

            # Policy outcomes
            def emit(pol, acc, en, lbl, did_q):
                rows.append({"scenario": sname, "subject": int(s), "policy": pol,
                             "acc": acc, "inc_mJ": en, "labels": lbl, "retrained": int(did_q),
                             "alarm": int(alarm), "rolled_back": int(rolled_back)})

            emit("No_Adapt", acc_no, 0.0, 0, False)
            if not alarm:
                for p in ("Always_QLR", "Gravity_Only", "Gravity_Plus_QLR_Always", "Retrain_If_Rollback", "DRIFTY_Cost_Gate"):
                    emit(p, acc_no, 0.0, 0, False)
            else:
                emit("Always_QLR", acc_qlr_raw, E_QLR_INC_MJ, N_LABELS_RETRAIN, True)
                emit("Gravity_Only", acc_un, E_GRAV_INC_MJ, 0, False)
                emit("Gravity_Plus_QLR_Always", acc_both, E_GRAV_INC_MJ + E_QLR_INC_MJ, N_LABELS_RETRAIN, True)
                if rolled_back:
                    emit("Retrain_If_Rollback", acc_both, E_GRAV_INC_MJ + E_QLR_INC_MJ, N_LABELS_RETRAIN, True)
                else:
                    emit("Retrain_If_Rollback", acc_un, E_GRAV_INC_MJ, 0, False)
                if (max_du > dist_thresh) and (pred_g > bar_star):
                    emit("DRIFTY_Cost_Gate", acc_both, E_GRAV_INC_MJ + E_QLR_INC_MJ, N_LABELS_RETRAIN, True)
                else:
                    emit("DRIFTY_Cost_Gate", acc_un, E_GRAV_INC_MJ, 0, False)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "exp5_all6_policies_per_subject.csv", index=False)

    pol_order = ["No_Adapt", "Always_QLR", "Gravity_Only", "Gravity_Plus_QLR_Always",
                 "Retrain_If_Rollback", "DRIFTY_Cost_Gate"]
    scen_order = [s[0] for s in scenarios]

    print("\n--- Per-Scenario Accuracy (Mean +/- Subject Std across 9 unseen subjects) ---")
    hdr = f"{'Scenario':11s} | " + " | ".join(f"{p[:13]:>13s}" for p in pol_order)
    print(hdr)
    for sc in scen_order:
        vals = []
        for p in pol_order:
            sub = df[(df.scenario == sc) & (df.policy == p)]["acc"]
            vals.append(f"{sub.mean()*100:5.1f}+/-{sub.std()*100:4.1f}%")
        print(f"{sc:11s} | " + " | ".join(vals))

    # ---------------- PART 4: Strict Per-Subject (n = 9) Statistics (Review 3.7) ----------------
    print("\n=== PART 4: Strict Per-Subject Summary & Wilcoxon Tests (n = 9 Independent Subjects!) ===")
    per_subj = df.groupby(["policy", "subject"], sort=False)[["acc", "inc_mJ", "labels", "retrained"]].mean().reset_index()
    sum_rows = []
    for p in pol_order:
        ps = per_subj[per_subj.policy == p]
        raw_p = df[df.policy == p]
        sum_rows.append({
            "policy": p,
            "subj_acc_mean": round(float(ps["acc"].mean()) * 100, 2),
            "subj_acc_std": round(float(ps["acc"].std()) * 100, 2),
            "inc_mJ_mean": round(float(ps["inc_mJ"].mean()), 2),
            "labels_mean": round(float(ps["labels"].mean()), 2),
            "retrains_of_54": int(raw_p["retrained"].sum()),
        })
    sum_df = pd.DataFrame(sum_rows)
    sum_df.to_csv(OUT_DIR / "exp5_all6_summary.csv", index=False)
    print(sum_df.to_string(index=False))

    piv_subj = per_subj.pivot(index="subject", columns="policy", values="acc")
    piv_run = df.pivot(index=["scenario", "subject"], columns="policy", values="acc")
    print("\nPaired Wilcoxon Signed-Rank Tests STRICTLY on n = 9 Independent Subjects:")
    for a, b in [
        ("DRIFTY_Cost_Gate", "No_Adapt"),
        ("DRIFTY_Cost_Gate", "Always_QLR"),
        ("DRIFTY_Cost_Gate", "Gravity_Only"),
        ("DRIFTY_Cost_Gate", "Retrain_If_Rollback"),
        ("DRIFTY_Cost_Gate", "Gravity_Plus_QLR_Always"),
        ("Retrain_If_Rollback", "Always_QLR"),
        ("Retrain_If_Rollback", "Gravity_Only"),
        ("Retrain_If_Rollback", "Gravity_Plus_QLR_Always"),
    ]:
        d9 = piv_subj[a] - piv_subj[b]
        nz9 = d9[np.abs(d9) > 1e-12]
        p9 = float(wilcoxon(nz9).pvalue) if len(nz9) > 0 else 1.0
        d54 = piv_run[a] - piv_run[b]
        n_chg = int((np.abs(d54) > 1e-12).sum())
        n_pos = int((d54 > 1e-12).sum())
        print(f"  {a:23s} vs {b:23s}: diff={d9.mean()*100:+5.2f} pp | n=9 p={p9:.4f} | changed runs: {n_chg}/54 ({n_pos} improved)")

    # ---------------- PART 5: Clean Camera-Ready 3-Panel Plot ----------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.6))
        plot_pols = ["No_Adapt", "Always_QLR", "Gravity_Only", "Retrain_If_Rollback", "DRIFTY_Cost_Gate", "Gravity_Plus_QLR_Always"]
        short_lbls = ["No Adapt", "Always QLR", "Gravity Only", "Retrain-if-Rbk", "DRIFTY Gate", "Grav+QLR All"]
        x, w = np.arange(len(scen_order)), 0.13

        for j, (p, sl) in enumerate(zip(plot_pols, short_lbls)):
            means = [df[(df.scenario == sc) & (df.policy == p)]["acc"].mean() * 100 for sc in scen_order]
            axes[0].bar(x + (j - 2.5) * w, means, w, label=sl)
        axes[0].set_xticks(x); axes[0].set_xticklabels(scen_order, rotation=20, fontsize=8.5)
        axes[0].set_ylabel("Accuracy (%)"); axes[0].set_ylim(25, 98)
        axes[0].set_title("A. Cold Accuracy (9 Unseen Subjects, +/-2 Gap)")
        axes[0].grid(True, axis="y", alpha=0.3); axes[0].legend(fontsize=7, ncol=2)

        # Panel B: Overall Above-Idle Energy vs Labels (Subject Means)
        bp_x = np.arange(len(plot_pols))
        e_vals = [sum_df.set_index("policy").loc[p, "inc_mJ_mean"] for p in plot_pols]
        l_vals = [sum_df.set_index("policy").loc[p, "labels_mean"] for p in plot_pols]
        axes[1].bar(bp_x - 0.18, e_vals, 0.35, color="#1f77b4", label="Above-Idle Energy (mJ)")
        axes[1].bar(bp_x + 0.18, l_vals, 0.35, color="#ff7f0e", label="User Labels Required")
        axes[1].set_xticks(bp_x); axes[1].set_xticklabels(short_lbls, rotation=25, ha="right", fontsize=8)
        axes[1].set_ylabel("Mean Cost per Stream")
        axes[1].set_title("B. Compute Energy (mJ) & Labeling Burden")
        axes[1].grid(True, axis="y", alpha=0.3); axes[1].legend(fontsize=8)

        # Panel C: Pareto Frontier (Cold Test Acc vs Above-Idle mJ across train-defined lambda grid)
        pts = []
        for lam in lam_grid:
            bar = gain_bar_from_cost(lam)
            accs, ens = [], []
            for al, res, pg, a_no, a_un, a_bo in raw_test_cache:
                if not al:
                    accs.append(a_no); ens.append(0.0)
                elif res and pg > bar:
                    accs.append(a_bo); ens.append(E_GRAV_INC_MJ + E_QLR_INC_MJ)
                else:
                    accs.append(a_un); ens.append(E_GRAV_INC_MJ)
            pts.append((lam, float(np.mean(ens)), float(np.mean(accs)) * 100))
        # Deduplicate identical points so labels never overlap!
        seen_xy = set()
        px, py = [], []
        for lam, ex, ay in pts:
            key = (round(ex, 1), round(ay, 2))
            if key not in seen_xy:
                seen_xy.add(key); px.append(ex); py.append(ay)
                axes[2].annotate(f"λ={lam:.2f}", (ex, ay), textcoords="offset points", xytext=(5, -10 if lam == lam_star else 4), fontsize=7.5)
        axes[2].plot(px, py, "r-o", linewidth=2, label="DRIFTY λ Pareto")
        for p, mk, col, sl in [
            ("Gravity_Only", "s", "green", "Gravity Only"),
            ("Retrain_If_Rollback", "D", "purple", "Retrain-if-Rbk"),
            ("Always_QLR", "^", "orange", "Always QLR"),
            ("Gravity_Plus_QLR_Always", "*", "black", "Grav+QLR All"),
        ]:
            r_ = sum_df.set_index("policy").loc[p]
            axes[2].scatter([r_["inc_mJ_mean"]], [r_["subj_acc_mean"]], marker=mk, s=70, color=col, zorder=5, label=sl)
        axes[2].set_xlabel("Mean Above-Idle Energy (mJ, ESP32-S3 INA219)")
        axes[2].set_ylabel("Mean Accuracy across 9 Subjects (%)")
        axes[2].set_title("C. Pareto Tradeoff (λ* Fitted on Train Only)")
        axes[2].set_ylim(78.0, 84.1)
        axes[2].grid(True, alpha=0.3); axes[2].legend(fontsize=7.5, loc="center right")

        fig.tight_layout()
        fig.savefig(OUT_DIR / "exp5_unified_benchmark.png", dpi=200)
        print(f"\nSaved plot: {OUT_DIR / 'exp5_unified_benchmark.png'}")
    except ImportError:
        print("matplotlib not installed; skipped plot.")


if __name__ == "__main__":
    main()
