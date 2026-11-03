"""
train_compare_auc.py - train 4 different methods on UCI HAR and compare them with ROC-AUC only.

Put this file in:  F_project/hardware/   (next to roc_auc.py). It writes only into roc_outputs/.
Your existing CNN (../cnn_baseline/har_cnn_full.keras) is LOADED, never overwritten.

    python train_compare_auc.py                 # train on UCI train, test on UCI test + own data (~10-15 min CPU)
    python train_compare_auc.py --cv            # also subject-wise 5-fold CV (slow: ~45-90 min, run it overnight)

Methods (same training data: UCI HAR train subjects)
  1 1D-CNN         raw 128x9 windows   (your chosen model, already trained)
  2 LSTM           raw 128x9 windows   (recurrent deep model)
  3 Random Forest  45 window statistics (mean, std, min, max, energy of each channel)
  4 SVM (RBF)      the 561 hand-made UCI features (the method of the original UCI HAR paper)

Metric: one-vs-rest ROC curves and macro ROC-AUC (no accuracy, as your guide asked).
Also reported because they explain WHY the CNN is chosen: model size and inference time.
"Own data" = the frozen UCI-trained model applied to ALL windows of your sensor .npz
(no training on your data). The SVM cannot be applied there: your sensor has no 561 features.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import label_binarize, StandardScaler
from sklearn.metrics import roc_curve, auc
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedGroupKFold

NAMES = ["Walk", "Upstairs", "Downstairs", "Sit", "Stand", "Lay"]
CH = ["body_acc_x", "body_acc_y", "body_acc_z", "body_gyro_x", "body_gyro_y", "body_gyro_z",
      "total_acc_x", "total_acc_y", "total_acc_z"]
MODELS = ["1D-CNN (chosen)", "LSTM", "Random Forest", "SVM (561 features)"]


# ------------------------------------------------------------------ data
def load_split(uci, split):
    d = Path(uci) / split
    X = np.stack([np.loadtxt(d / "Inertial Signals" / f"{c}_{split}.txt") for c in CH], -1).astype("float32")
    F = np.loadtxt(d / f"X_{split}.txt").astype("float32")
    y = np.loadtxt(d / f"y_{split}.txt").astype(int) - 1
    s = np.loadtxt(d / f"subject_{split}.txt").astype(int)
    return X, F, y, s


def wfeats(W):
    return np.concatenate([W.mean(1), W.std(1), W.min(1), W.max(1), (W ** 2).mean(1)], axis=1)


# ------------------------------------------------------------------ AUC helpers
def macro_auc(y, P):
    present = [k for k in range(6) if (y == k).any() and (y != k).any()]
    Y = label_binarize(y, classes=range(6))
    grid = np.linspace(0, 1, 501)
    per, tprs = {}, []
    for k in present:
        f, t, _ = roc_curve(Y[:, k], P[:, k])
        per[k] = (f, t, auc(f, t))
        tprs.append(np.interp(grid, f, t))
    return float(np.mean([per[k][2] for k in present])), per, grid, np.mean(tprs, axis=0)


def full_proba(classes, P):
    out = np.zeros((P.shape[0], 6)); out[:, np.asarray(classes, int)] = P
    return out


# ------------------------------------------------------------------ models
def make_trainers(keras, base_cnn, epochs, seed):
    last = base_cnn.layers[-1]
    act = getattr(getattr(last, "activation", None), "__name__", "")
    from_logits = act != "softmax"

    def softmax(P):
        if not from_logits:
            return P
        e = np.exp(P - P.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)

    def fit_keras(m, X, y, fl):
        keras.utils.set_random_seed(seed)
        m.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss=keras.losses.SparseCategoricalCrossentropy(from_logits=fl))
        cb = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)]
        m.fit(X, y, epochs=epochs, batch_size=64, validation_split=0.1, shuffle=True, callbacks=cb, verbose=0)
        return m

    def new_cnn(X, y):            # same architecture as your CNN, fresh weights (used in CV only)
        return fit_keras(keras.models.clone_model(base_cnn), X, y, from_logits)

    def new_lstm(X, y):
        keras.utils.set_random_seed(seed)
        m = keras.Sequential([keras.layers.Input((128, 9)),
                              keras.layers.LSTM(64),
                              keras.layers.Dropout(0.3),
                              keras.layers.Dense(64, activation="relu"),
                              keras.layers.Dense(6, activation="softmax")])
        return fit_keras(m, X, y, False)

    def new_rf(X, y):
        return RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1).fit(wfeats(X), y)

    def new_svm(F, y):
        return make_pipeline(StandardScaler(), SVC(C=10, gamma="scale", probability=True,
                                                   random_state=seed)).fit(F, y)

    def p_keras(m, X, cnn=False):
        P = m.predict(X, verbose=0, batch_size=256)
        return softmax(P) if cnn else P

    return new_cnn, new_lstm, new_rf, new_svm, p_keras


def size_of(name, m):
    """(parameters, approx size in KB as float32)"""
    if name in ("1D-CNN (chosen)", "LSTM"):
        n = int(m.count_params()); return n, n * 4 / 1024
    if name == "Random Forest":
        nodes = int(sum(e.tree_.node_count for e in m.estimators_))
        return nodes, nodes * 16 / 1024          # ~16 B per tree node
    svc = m[-1]
    n = int(svc.support_vectors_.size); return n, n * 4 / 1024


def ms_per_window(fn, n):
    t = time.perf_counter(); fn(); return (time.perf_counter() - t) * 1000 / n


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--uci", default=str(Path("..") / "UCI HAR Dataset"))
    ap.add_argument("--cnn", default=str(Path("..") / "cnn_baseline"))
    ap.add_argument("--npz", default="hw_windows_s2_refit.npz")
    ap.add_argument("--out", default="roc_outputs")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cv", action="store_true", help="also run subject-wise 5-fold CV (slow)")
    args = ap.parse_args()

    from tensorflow import keras
    out = Path(args.out); out.mkdir(exist_ok=True)
    cnn_dir = Path(args.cnn)
    base = keras.models.load_model(cnn_dir / "har_cnn_full.keras", compile=False)
    mean, std = np.load(cnn_dir / "norm_mean.npy"), np.load(cnn_dir / "norm_std.npy")
    new_cnn, new_lstm, new_rf, new_svm, p_keras = make_trainers(keras, base, args.epochs, args.seed)

    Xtr, Ftr, ytr, str_ = load_split(args.uci, "train")
    Xte, Fte, yte, ste = load_split(args.uci, "test")
    Xtr, Xte = (Xtr - mean) / std, (Xte - mean) / std
    print(f"UCI train {Xtr.shape}, test {Xte.shape}")

    own = None
    if Path(args.npz).exists():
        d = np.load(args.npz, allow_pickle=True)
        own = ((d["X"].astype("float32") - mean) / std, d["y"].astype(int))
        print(f"own data {args.npz}: {own[0].shape[0]} windows")

    # ---- train on UCI train, evaluate on UCI test
    t0 = time.time()
    models = {"1D-CNN (chosen)": base}
    print("training LSTM ...");          models["LSTM"] = new_lstm(Xtr, ytr)
    print("training Random Forest ..."); models["Random Forest"] = new_rf(Xtr, ytr)
    print("training SVM ...");           models["SVM (561 features)"] = new_svm(Ftr, ytr)
    print(f"training done in {time.time() - t0:.0f} s")
    models["LSTM"].save(out / "lstm_uci.keras")

    def proba(name, X=None, F=None):
        m = models[name]
        if name == "1D-CNN (chosen)": return p_keras(m, X, cnn=True)
        if name == "LSTM": return p_keras(m, X)
        if name == "Random Forest": return full_proba(m.classes_, m.predict_proba(wfeats(X)))
        return full_proba(m.classes_, m.predict_proba(F))

    rows, curves_uci, curves_own = [], {}, {}
    fig, axes = plt.subplots(2, 2, figsize=(11, 9.5))
    for ax, name in zip(axes.ravel(), MODELS):
        P = proba(name, Xte, Fte)
        a, per, g, t = macro_auc(yte, P)
        curves_uci[name] = (g, t, a)
        for k, (f, tp, ak) in per.items():
            ax.plot(f, tp, lw=1.4, label=f"{NAMES[k]} {ak:.3f}")
        ax.plot(g, t, "k--", lw=2.2, label=f"Macro {a:.3f}")
        ax.plot([0, 1], [0, 1], ":", color="grey", lw=1)
        ax.set_title(name, fontsize=11); ax.grid(alpha=.25)
        ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
        ax.legend(loc="lower right", fontsize=8)

        n_par, kb = size_of(name, models[name])
        sample = (Xte[:512], Fte[:512])
        ms = ms_per_window(lambda: proba(name, *sample), 512)
        row = {"model": name, "auc_uci_test": round(a, 4), "params_or_nodes": n_par,
               "size_kb_float32": round(kb, 1), "ms_per_window_laptop": round(ms, 3)}
        row.update({f"auc_{NAMES[k]}": round(per[k][2], 4) for k in per})
        if own is not None and name != "SVM (561 features)":
            ao, _, go, to = macro_auc(own[1], proba(name, own[0]))
            row["auc_own_data_frozen"] = round(ao, 4); curves_own[name] = (go, to, ao)
        rows.append(row)
        print(f"-- {name:20s} UCI test macro AUC {a:.4f}"
              + (f" | own data {row['auc_own_data_frozen']:.4f}" if "auc_own_data_frozen" in row else ""))
    fig.suptitle("ROC per activity, trained on UCI HAR train, tested on 9 unseen subjects", fontsize=12)
    fig.tight_layout(); fig.savefig(out / "roc_model_compare_per_class.png", dpi=150); plt.close(fig)

    for curves, title, fn in [(curves_uci, "Macro ROC on UCI HAR test (9 unseen subjects)", "roc_model_compare_uci.png"),
                              (curves_own, "Macro ROC on own sensor data (no retraining)", "roc_model_compare_own.png")]:
        if not curves: continue
        fig, ax = plt.subplots(figsize=(6.4, 5.6))
        for name, (g, t, a) in curves.items():
            ax.plot(g, t, lw=2.2, label=f"{name}  AUC={a:.3f}")
        ax.plot([0, 1], [0, 1], ":", color="grey", lw=1, label="Chance (0.5)")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.02); ax.grid(alpha=.25)
        ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
        ax.set_title(title, fontsize=11); ax.legend(loc="lower right", fontsize=9)
        fig.tight_layout(); fig.savefig(out / fn, dpi=170); plt.close(fig)

    # ---- optional: subject-wise 5-fold CV on all 30 subjects
    if args.cv:
        X = np.concatenate([Xtr, Xte]); F = np.concatenate([Ftr, Fte])
        y = np.concatenate([ytr, yte]); s = np.concatenate([str_, ste])
        cv = {m: [] for m in MODELS}
        for i, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=args.seed).split(X, y, s)):
            print(f"CV fold {i+1}/5: test subjects {sorted(int(v) for v in set(s[te]))}")
            m = new_cnn(X[tr], y[tr]);  cv["1D-CNN (chosen)"].append(macro_auc(y[te], p_keras(m, X[te], cnn=True))[0])
            m = new_lstm(X[tr], y[tr]); cv["LSTM"].append(macro_auc(y[te], p_keras(m, X[te]))[0])
            m = new_rf(X[tr], y[tr])
            cv["Random Forest"].append(macro_auc(y[te], full_proba(m.classes_, m.predict_proba(wfeats(X[te]))))[0])
            m = new_svm(F[tr], y[tr])
            cv["SVM (561 features)"].append(macro_auc(y[te], full_proba(m.classes_, m.predict_proba(F[te])))[0])
            print("   " + ", ".join(f"{k}: {v[-1]:.4f}" for k, v in cv.items()))
        for r in rows:
            r["cv5_auc_mean"] = round(float(np.mean(cv[r["model"]])), 4)
            r["cv5_auc_std"] = round(float(np.std(cv[r["model"]])), 4)
        pd.DataFrame(cv).to_csv(out / "cv5_auc_per_fold.csv", index_label="fold")

    res = pd.DataFrame(rows)
    res.to_csv(out / "uci_model_comparison.csv", index=False)
    cols = [c for c in ["model", "auc_uci_test", "auc_own_data_frozen", "cv5_auc_mean", "cv5_auc_std",
                        "params_or_nodes", "size_kb_float32", "ms_per_window_laptop"] if c in res]
    print("\n" + res[cols].to_string(index=False))
    print(f"\nsaved {out/'uci_model_comparison.csv'}, roc_model_compare_uci.png, "
          f"roc_model_compare_own.png, roc_model_compare_per_class.png")


if __name__ == "__main__":
    main()