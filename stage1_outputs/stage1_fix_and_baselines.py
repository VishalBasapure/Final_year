"""
stage1_fix_and_baselines.py - Stage 1 cleanup experiments (non-destructive)
===========================================================================
Reads existing cv_cache/fold1..5.npz (does NOT overwrite any prior CSVs).
Writes all outputs into stage1_outputs/.

What this fixes & adds:
  1. Fixes the cv5drift.py pick_tau() bug: when retraining yields no gain on
     the 4 tuning folds (gain <= 0.005 and no tau beats no_adapt), it now
     selects tau = inf ("never retrain") instead of falling through to tau=0.
  2. Runs ADWIN and Page-Hinkley as FULL gating policies (every_flag,
     tau=0.10, tau=0.15) on the exact same 5-fold streams as DDM.
  3. Runs a sensitivity sweep over severity window W in {15, 30, 45, 60}
     and tau in [0.00 .. 0.60] for DDM, saving CSVs + a summary figure.
"""

from pathlib import Path
import time
import numpy as np
import pandas as pd
from river import drift

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "cv_cache"
OUT_DIR = Path(__file__).resolve().parent
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_FOLDS = 5
EMBED_DIM, NUM_CLASSES = 64, 6
REFERENCE_WINDOW = 100
NEW_DATA_WINDOW = 30
BUFFER_CAP = 50
FIXED_INTERVAL = 100
HOLDOUT_FRAC = 0.2
SEEDS = [42, 43, 44]
TAU_GRID = np.round(np.arange(0.0, 0.61, 0.05), 2)
CAPTURE_TARGET = 0.90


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


class LatentBuffer:
    def __init__(self, cap, qmax, rng, quantize=True):
        self.cap, self.qmax, self.rng, self.quantize = cap, qmax, rng, quantize
        dt = np.uint8 if quantize else np.float32
        self.slots = {c: np.zeros((cap, EMBED_DIM), dt) for c in range(NUM_CLASSES)}
        self.filled = dict.fromkeys(range(NUM_CLASSES), 0)
        self.seen = dict.fromkeys(range(NUM_CLASSES), 0)

    def _enc(self, e):
        return (np.clip(e / self.qmax, 0, 1) * 255).astype(np.uint8) if self.quantize else e.astype(np.float32)

    def _dec(self, q):
        return q.astype(np.float32) / 255.0 * self.qmax if self.quantize else q

    def add(self, emb, labels):
        for e, c in zip(self._enc(emb), labels):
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
                E.append(self._dec(self.slots[c][:n]))
                L.append(np.full(n, c))
        return np.concatenate(E), np.concatenate(L)


def make_detector(det_name):
    if det_name == "DDM":
        return drift.DDM() if hasattr(drift, "DDM") else drift.binary.DDM()
    if det_name == "ADWIN":
        return drift.ADWIN()
    if det_name == "PH":
        return drift.PageHinkley(threshold=10, delta=0.001)
    raise ValueError(f"Unknown detector: {det_name}")


def severity_now(errors, i, sev_win=30):
    r0 = max(0, i - sev_win + 1)
    ref = errors[max(0, r0 - REFERENCE_WINDOW):r0]
    if len(ref) < 10:
        return 0.0
    recent = float(np.mean(errors[r0:i + 1]))
    base = float(np.mean(ref))
    return float(np.clip((recent - base) / max(1e-6, 1.0 - base), 0.0, 1.0))


def acc(W, b, X, y):
    return float(np.mean((X @ W + b).argmax(1) == y))


def run_stream(data, a, b_subj, policy, det_name="DDM", tau=0.15,
               sev_win=30, quantize=True, seed=42):
    emb, y, subj, W0, b0, qmax = (data[k] for k in ("emb", "y", "subj", "W0", "b0", "qmax"))
    rng = np.random.default_rng(seed * 1000 + a * 31 + b_subj)
    ia, ib = np.where(subj == a)[0], np.where(subj == b_subj)[0]
    hold = np.concatenate([
        rng.choice(ia[y[ia] == c], max(1, int(HOLDOUT_FRAC * (y[ia] == c).sum())), replace=False)
        for c in range(NUM_CLASSES) if (y[ia] == c).any()
    ])
    ia = np.setdiff1d(ia, hold)
    Es, ys = np.concatenate([emb[ia], emb[ib]]), np.concatenate([y[ia], y[ib]])
    dp = len(ia)

    W, b = W0.copy(), b0.copy()
    buf = LatentBuffer(BUFFER_CAP, qmax, rng, quantize)
    buf.add(Es[:dp], ys[:dp])
    det = make_detector(det_name) if policy in ("every_flag", "cost_gate") else None
    errors = np.empty(len(ys), dtype=np.int32)
    retrains = early = flags = 0
    for i in range(len(ys)):
        err = int((Es[i] @ W + b).argmax() != ys[i])
        errors[i] = err
        go = False
        if policy == "fixed_schedule":
            go = (i + 1) % FIXED_INTERVAL == 0
        elif det is not None:
            det.update(err)
            if getattr(det, "drift_detected", False):
                flags += 1
                if policy == "every_flag":
                    go = True
                elif np.isfinite(tau):
                    go = severity_now(errors, i, sev_win=sev_win) >= tau
        if go:
            s = max(0, i - NEW_DATA_WINDOW + 1)
            buf.add(Es[s:i + 1], ys[s:i + 1])
            W, b = retrain_head(W, b, *buf.get_all(), rng)
            retrains += 1
            early += int(i < dp)
    return {
        "flags": flags,
        "retrains": retrains,
        "retrains_before_drift": early,
        "post_drift_acc": float(1.0 - errors[dp:].mean()),
        "forgetting": acc(W0, b0, emb[hold], y[hold]) - acc(W, b, emb[hold], y[hold]),
    }


def load_fold(k):
    z = np.load(CACHE_DIR / f"fold{k}.npz")
    d = {n: z[n] for n in z.files}
    d["qmax"] = float(d["emb"][d["is_train"]].max())
    ts = sorted(int(s) for s in d["test_subjects"])
    d["streams"] = [(a, b) for a in ts for b in ts if a != b]
    return d


def pick_tau_fixed(tables):
    """Fixed selection rule:
    If every_flag does not beat no_adapt by > 0.005 AND no tau beats no_adapt,
    return tau = inf (do not retrain) instead of falling through to tau = 0.0.
    """
    t = pd.concat(tables).groupby("tau").mean().reset_index()
    base_acc = float(t["base_acc"].iloc[0])
    every_acc = float(t["every_acc"].iloc[0])
    gain = every_acc - base_acc
    if gain > 0.005:
        t["capture"] = (t["post_acc"] - base_acc) / gain
        ok = t[t["capture"] >= CAPTURE_TARGET]
        if len(ok):
            best = ok.sort_values(["retrains", "tau"], ascending=[True, False]).iloc[0]
            return float(best["tau"]), "reached_90pct"
        best = t.sort_values("post_acc", ascending=False).iloc[0]
        if float(best["post_acc"]) > base_acc:
            return float(best["tau"]), "best_positive"
        return float("inf"), "no_gain_skip"
    # When every_flag does not meaningfully beat no_adapt, only retrain if a tau beats no_adapt
    better = t[t["post_acc"] > base_acc + 1e-4]
    if len(better):
        best = better.sort_values(["post_acc", "retrains"], ascending=[False, True]).iloc[0]
        return float(best["tau"]), "tau_beat_base"
    return float("inf"), "no_gain_skip"


def main():
    t0 = time.time()
    folds = {k: load_fold(k) for k in range(1, N_FOLDS + 1)}

    # ------------------------------------------------------------------
    # Part 1: Fixed tau-selection check using existing fold sweep tables
    # ------------------------------------------------------------------
    print("=== Part 1: Fixed pick_tau() on existing 5-fold sweeps ===")
    sweep_tables = {}
    for k in range(1, N_FOLDS + 1):
        csv_path = ROOT / "all_csv_outputs" / f"cv5_tau_sweep_fold{k}.csv"
        if not csv_path.exists():
            csv_path = ROOT / "cv5_fold" / f"cv5_tau_sweep_fold{k}.csv"
        if csv_path.exists():
            sweep_tables[k] = pd.read_csv(csv_path)

    tuned_taus = {}
    if len(sweep_tables) == N_FOLDS:
        for k in range(1, N_FOLDS + 1):
            tau, reason = pick_tau_fixed([sweep_tables[j] for j in range(1, N_FOLDS + 1) if j != k])
            tuned_taus[k] = (tau, reason)
            print(f"  fold {k}: fixed pick_tau -> {tau} ({reason})")
    else:
        print("  (sweep CSVs not found, computing DDM tau=inf fallback directly)")
        for k in range(1, N_FOLDS + 1):
            tuned_taus[k] = (float("inf"), "computed_no_gain")

    # ------------------------------------------------------------------
    # Part 2: Full detector policy comparison (DDM vs ADWIN vs PH)
    # ------------------------------------------------------------------
    print("\n=== Part 2: Full Detector Policy Baselines (5-fold, 150 streams x 3 seeds) ===")
    policies = [
        ("no_adapt", "no_adapt", "DDM", np.inf),
        ("fixed_schedule", "fixed_schedule", "DDM", np.inf),
        ("DDM_every_flag", "every_flag", "DDM", 0.0),
        ("DDM_gate_tau0.10", "cost_gate", "DDM", 0.10),
        ("DDM_gate_tau0.15", "cost_gate", "DDM", 0.15),
        ("DDM_gate_tuned_fixed", "cost_gate", "DDM", None),  # uses tuned_taus[k]
        ("ADWIN_every_flag", "every_flag", "ADWIN", 0.0),
        ("ADWIN_gate_tau0.10", "cost_gate", "ADWIN", 0.10),
        ("ADWIN_gate_tau0.15", "cost_gate", "ADWIN", 0.15),
        ("PH_every_flag", "every_flag", "PH", 0.0),
        ("PH_gate_tau0.10", "cost_gate", "PH", 0.10),
        ("PH_gate_tau0.15", "cost_gate", "PH", 0.15),
    ]

    recs = []
    for k, d in folds.items():
        for a, b in d["streams"]:
            for s in SEEDS:
                for name, pol, det_name, tau_val in policies:
                    t_use = tuned_taus[k][0] if tau_val is None else tau_val
                    recs.append({
                        "fold": k, "A": a, "B": b, "seed": s,
                        "policy": name, "detector": det_name, "tau": t_use,
                        **run_stream(d, a, b, pol, det_name=det_name, tau=t_use, sev_win=30, seed=s),
                    })
        print(f"  fold {k} done ({time.time() - t0:.1f}s)")

    df = pd.DataFrame(recs)
    df.to_csv(OUT_DIR / "stage1_detector_policies_per_stream.csv", index=False)

    cols = ["flags", "retrains", "retrains_before_drift", "post_drift_acc", "forgetting"]
    per_fold = df.groupby(["policy", "fold"])[cols].mean().reset_index()
    order = [p[0] for p in policies]
    summary_rows = []
    for p in order:
        sub = per_fold[per_fold.policy == p]
        row = {"policy": p}
        for c in cols:
            row[f"{c}_mean"] = round(float(sub[c].mean()), 4)
            row[f"{c}_std"] = round(float(sub[c].std()), 4)
        summary_rows.append(row)
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(OUT_DIR / "stage1_detector_policies_summary.csv", index=False)

    print("\nSummary (mean +/- std across 5 folds):")
    for _, r in summary_df.iterrows():
        print(
            f"  {r['policy']:<22s} | flags={r['flags_mean']:5.2f} | "
            f"retrains={r['retrains_mean']:5.2f} +/- {r['retrains_std']:.2f} | "
            f"early={r['retrains_before_drift_mean']:4.2f} | "
            f"post_acc={r['post_drift_acc_mean']:.4f} +/- {r['post_drift_acc_std']:.4f} | "
            f"forget={r['forgetting_mean']:+.4f}"
        )

    # ------------------------------------------------------------------
    # Part 3: Sensitivity sweep (DDM: severity window W x tau, seed=42)
    # ------------------------------------------------------------------
    print("\n=== Part 3: Sensitivity Sweep (W in {15,30,45,60} x tau, seed=42) ===")
    sens_taus = [0.00, 0.05, 0.10, 0.15, 0.20, 0.30, 0.45]
    sens_wins = [15, 30, 45, 60]
    sens_rows = []
    for w in sens_wins:
        for tau in sens_taus:
            vals = []
            for k, d in folds.items():
                for a, b in d["streams"]:
                    vals.append(run_stream(d, a, b, "cost_gate", det_name="DDM",
                                           tau=tau, sev_win=w, seed=42))
            vdf = pd.DataFrame(vals)
            sens_rows.append({
                "sev_window": w,
                "tau": tau,
                "retrains_mean": round(float(vdf["retrains"].mean()), 4),
                "early_retrains_mean": round(float(vdf["retrains_before_drift"].mean()), 4),
                "post_drift_acc_mean": round(float(vdf["post_drift_acc"].mean()), 4),
                "forgetting_mean": round(float(vdf["forgetting"].mean()), 4),
            })
        print(f"  window W={w} done ({time.time() - t0:.1f}s)")

    sens_df = pd.DataFrame(sens_rows)
    sens_df.to_csv(OUT_DIR / "stage1_tau_window_sensitivity.csv", index=False)

    # Plot sensitivity curve
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
        for w in sens_wins:
            sub = sens_df[sens_df.sev_window == w]
            axes[0].plot(sub["tau"], sub["retrains_mean"], marker="o", label=f"W={w}")
            axes[1].plot(sub["tau"], sub["post_drift_acc_mean"], marker="o", label=f"W={w}")
        no_adapt_acc = float(summary_df.loc[summary_df.policy == "no_adapt", "post_drift_acc_mean"].iloc[0])
        axes[1].axhline(no_adapt_acc, color="black", linestyle="--", linewidth=1.2, label=f"no_adapt ({no_adapt_acc:.3f})")

        axes[0].set_title("DDM Retrains vs. Severity Threshold (tau)")
        axes[0].set_xlabel("tau"); axes[0].set_ylabel("Mean retrains / stream")
        axes[0].grid(True, alpha=0.3); axes[0].legend()

        axes[1].set_title("Post-Drift Accuracy vs. tau (5-Fold Strict CV)")
        axes[1].set_xlabel("tau"); axes[1].set_ylabel("Post-drift accuracy")
        axes[1].grid(True, alpha=0.3); axes[1].legend()

        fig.tight_layout()
        fig.savefig(OUT_DIR / "stage1_tau_window_sensitivity.png", dpi=200)
        print(f"Saved plot: {OUT_DIR / 'stage1_tau_window_sensitivity.png'}")
    except ImportError:
        print("matplotlib not installed; skipped PNG plot.")

    print(f"\nAll Stage 1 outputs saved in {OUT_DIR} ({time.time() - t0:.1f}s total).")


if __name__ == "__main__":
    main()
