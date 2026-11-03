"""
roc_auc.py  -  ROC curves and AUC for the HAR models (the metric your guide asked for).

Put this file in:  F_project/hardware/   (next to prep.py)
It only READS existing files and writes new ones into  roc_outputs/ .
Nothing existing is modified.

Run:
    python roc_auc.py                                   # UCI test set + hw_windows_s2_refit.npz
    python roc_auc.py --npz hw_windows_s3_refit.npz     # tomorrow's new session

What it does
  Part A  UCI HAR test set (2947 windows, 9 unseen subjects) -> frozen CNN
  Part B  Your own sensor windows (.npz from prep.py windows) -> 3 models
          1 Frozen CNN (no adaptation)
          2 CNN embedding + retrained head (Logistic Regression)  = your latent-replay idea
          3 Random Forest on simple window features
  For each: one-vs-rest ROC curve per activity + macro-average curve, AUC per class,
  macro AUC, accuracy and macro-F1 (accuracy/F1 printed only as a sanity check).

How to read AUC
  AUC = probability that the model gives a random "true X" window a higher X-score than a
  random "not X" window. 1.0 = perfect ranking, 0.5 = coin toss.
  AUC can be high while accuracy is low: the model ranks windows correctly but its
  decision threshold is wrong (typical for a sensor/mounting shift). Say that if asked.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import label_binarize, StandardScaler
from sklearn.metrics import roc_curve, auc, accuracy_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline

NAMES = ["WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS", "SITTING", "STANDING", "LAYING"]
SHORT = ["Walk", "Upstairs", "Downstairs", "Sit", "Stand", "Lay"]
# Same channel order the CNN was trained on (and that prep.py produces)
UCI_CH = ["body_acc_x", "body_acc_y", "body_acc_z",
          "body_gyro_x", "body_gyro_y", "body_gyro_z",
          "total_acc_x", "total_acc_y", "total_acc_z"]
GAP = 2  # windows skipped between train and test inside one recording (50% overlap leakage)


# ----------------------------------------------------------------- data
def load_uci_test(uci_dir):
    d = Path(uci_dir) / "test"
    X = np.stack([np.loadtxt(d / "Inertial Signals" / f"{c}_test.txt") for c in UCI_CH], axis=-1)
    y = np.loadtxt(d / "y_test.txt").astype(int) - 1
    return X.astype("float32"), y


def split_real(y, sess):
    """Same split as real_eval.py: by recording when a class has >=2 recordings,
    otherwise first 60% of the recording for training, last 40% (after a gap) for test."""
    tr, te = [], []
    for k in range(6):
        sessions = sorted(set(sess[y == k]))
        if not sessions:
            continue
        if len(sessions) >= 2:
            for s in sessions[:-1]:
                tr += list(np.where((y == k) & (sess == s))[0])
            te += list(np.where((y == k) & (sess == sessions[-1]))[0])
        else:
            idx = np.where((y == k) & (sess == sessions[0]))[0]
            cut = int(0.6 * len(idx))
            tr += list(idx[:cut])
            te += list(idx[cut + GAP:])
    return np.array(tr), np.array(te)


def window_feats(W):
    return np.concatenate([W.mean(1), W.std(1), W.min(1), W.max(1), (W ** 2).mean(1)], axis=1)


# ----------------------------------------------------------------- ROC
def full_proba(model_classes, proba):
    """Expand predict_proba output to all 6 columns (a class missing from training gets 0)."""
    P = np.zeros((proba.shape[0], 6))
    P[:, np.asarray(model_classes, dtype=int)] = proba
    return P


def roc_block(y_true, P, title, out_png):
    """One-vs-rest ROC per class + macro average. Returns dict of AUCs."""
    present = [k for k in range(6) if (y_true == k).any() and (y_true != k).any()]
    Y = label_binarize(y_true, classes=range(6))
    grid = np.linspace(0, 1, 501)
    res, tprs = {}, []

    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    colors = plt.cm.tab10(np.arange(6))
    for k in present:
        fpr, tpr, _ = roc_curve(Y[:, k], P[:, k])
        a = auc(fpr, tpr)
        res[NAMES[k]] = a
        tprs.append(np.interp(grid, fpr, tpr))
        ax.plot(fpr, tpr, color=colors[k], lw=1.6, label=f"{SHORT[k]}  AUC={a:.3f}")
    macro = float(np.mean([res[NAMES[k]] for k in present]))
    res["macro_AUC"] = macro
    ax.plot(grid, np.mean(tprs, axis=0), color="black", lw=2.6, ls="--",
            label=f"Macro average  AUC={macro:.3f}")
    ax.plot([0, 1], [0, 1], color="grey", lw=1, ls=":", label="Chance (0.5)")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title(title, fontsize=11)
    ax.legend(loc="lower right", fontsize=8.5, frameon=True)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_png, dpi=170)
    plt.close(fig)
    missing = [NAMES[k] for k in range(6) if k not in present]
    if missing:
        print("   (no ROC for classes absent from this test set:", ", ".join(missing), ")")
    return res


def report(rows, name, dataset, y, P, out_png, title):
    pred = P.argmax(1)
    r = roc_block(y, P, title, out_png)
    row = {"dataset": dataset, "model": name, "n_test": len(y),
           "macro_AUC": round(r["macro_AUC"], 3),
           "accuracy": round(accuracy_score(y, pred), 3),
           "macro_F1": round(f1_score(y, pred, average="macro", labels=range(6), zero_division=0), 3)}
    row.update({f"AUC_{s}": round(r.get(n, np.nan), 3) for s, n in zip(SHORT, NAMES)})
    rows.append(row)
    print(f"-- {dataset} | {name}: macro AUC {row['macro_AUC']:.3f}  "
          f"(acc {row['accuracy']:.3f}, macro-F1 {row['macro_F1']:.3f})  -> {out_png}")


def combined_figure(rows, curves, out_png):
    """Macro-average ROC of every model on one plot (the single slide image)."""
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    for (label, fpr, tpr), c in zip(curves, plt.cm.tab10(np.arange(len(curves)))):
        ax.plot(fpr, tpr, lw=2.2, color=c, label=label)
    ax.plot([0, 1], [0, 1], color="grey", lw=1, ls=":", label="Chance (0.5)")
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("Macro-average ROC, all models", fontsize=11)
    ax.legend(loc="lower right", fontsize=8.5); ax.grid(alpha=0.25)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    fig.tight_layout(); fig.savefig(out_png, dpi=170); plt.close(fig)


def macro_curve(y, P):
    present = [k for k in range(6) if (y == k).any() and (y != k).any()]
    Y = label_binarize(y, classes=range(6))
    grid = np.linspace(0, 1, 501)
    tprs, aucs = [], []
    for k in present:
        f, t, _ = roc_curve(Y[:, k], P[:, k])
        tprs.append(np.interp(grid, f, t)); aucs.append(auc(f, t))
    return grid, np.mean(tprs, axis=0), float(np.mean(aucs))


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--uci", default=str(Path("..") / "UCI HAR Dataset"))
    ap.add_argument("--cnn", default=str(Path("..") / "cnn_baseline"))
    ap.add_argument("--npz", default="hw_windows_s2_refit.npz")
    ap.add_argument("--out", default="roc_outputs")
    ap.add_argument("--skip-uci", action="store_true")
    args = ap.parse_args()

    from tensorflow import keras
    out = Path(args.out); out.mkdir(exist_ok=True)
    cnn = Path(args.cnn)
    model = keras.models.load_model(cnn / "har_cnn_full.keras", compile=False)
    mean, std = np.load(cnn / "norm_mean.npy"), np.load(cnn / "norm_std.npy")
    rows, curves = [], []

    # ---------- Part A: UCI HAR test set ----------
    if not args.skip_uci:
        Xu, yu = load_uci_test(args.uci)
        Pu = model.predict((Xu - mean) / std, verbose=0)
        acc = accuracy_score(yu, Pu.argmax(1))
        print(f"\nUCI test accuracy of the loaded CNN: {acc:.3f}  (should be about 0.925)")
        if acc < 0.85:
            print("   WARNING: much lower than 0.925 -> channel order or normalisation differs "
                  "from cnn_baseline.py. Check before trusting the AUC.")
        report(rows, "Frozen CNN", "UCI HAR test (9 unseen subjects)", yu, Pu,
               out / "roc_uci_cnn.png", "ROC - CNN on UCI HAR test set")
        g, t, a = macro_curve(yu, Pu); curves.append((f"CNN on UCI test  AUC={a:.3f}", g, t))

    # ---------- Part B: your own sensor data ----------
    if Path(args.npz).exists():
        d = np.load(args.npz, allow_pickle=True)
        X, y, sess = d["X"].astype("float32"), d["y"].astype(int), d["session"]
        tr, te = split_real(y, sess)
        print(f"\nReal data {args.npz}: train {len(tr)} / test {len(te)} windows")
        print("   test windows per class:", np.bincount(y[te], minlength=6))
        Xn = (X - mean) / std
        tag = Path(args.npz).stem

        P1 = model.predict(Xn[te], verbose=0)
        report(rows, "1 Frozen CNN", tag, y[te], P1, out / f"roc_{tag}_1_frozen_cnn.png",
               "ROC - frozen CNN on own sensor data")

        emb = keras.Model(model.input, model.layers[-2].output)
        E = emb.predict(Xn, verbose=0)
        head = make_pipeline(StandardScaler(),
                             LogisticRegression(max_iter=3000, class_weight="balanced"))
        head.fit(E[tr], y[tr])
        P2 = full_proba(head.classes_, head.predict_proba(E[te]))
        report(rows, "2 CNN embedding + retrained head", tag, y[te], P2,
               out / f"roc_{tag}_2_cnn_head.png", "ROC - CNN embedding + retrained head")

        rf = RandomForestClassifier(n_estimators=300, random_state=42, class_weight="balanced")
        rf.fit(window_feats(X[tr]), y[tr])
        P3 = full_proba(rf.classes_, rf.predict_proba(window_feats(X[te])))
        report(rows, "3 Random Forest", tag, y[te], P3,
               out / f"roc_{tag}_3_random_forest.png", "ROC - Random Forest (hand features)")

        for lbl, P in [("Frozen CNN, own data", P1), ("CNN + new head, own data", P2),
                       ("Random Forest, own data", P3)]:
            g, t, a = macro_curve(y[te], P); curves.append((f"{lbl}  AUC={a:.3f}", g, t))
    else:
        print(f"\n{args.npz} not found - skipping the real-data part.")

    if curves:
        combined_figure(rows, curves, out / "roc_all_models_macro.png")
    res = pd.DataFrame(rows)
    res.to_csv(out / "auc_summary.csv", index=False)
    print("\n" + res[["dataset", "model", "n_test", "macro_AUC", "accuracy", "macro_F1"]]
          .to_string(index=False))
    print(f"\nsaved {out/'auc_summary.csv'} and the ROC images in {out}/")
    print("Slide images: roc_uci_cnn.png and roc_all_models_macro.png")


if __name__ == "__main__":
    main()