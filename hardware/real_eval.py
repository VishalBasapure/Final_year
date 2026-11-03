# real_eval.py - compares 3 models on YOUR sensor data. Creates new files only.
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from tensorflow import keras
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
import prep

NPZ = sys.argv[1] if len(sys.argv) > 1 else "hw_windows_s2_refit.npz"
CNN = Path("..") / "cnn_baseline"
OUT = Path("real_eval_outputs"); OUT.mkdir(exist_ok=True)
names = prep.ACTIVITIES
GAP = 2  # windows dropped between train and test inside one recording (overlap leakage)

d = np.load(NPZ, allow_pickle=True)
X, y, sess = d["X"].astype("float32"), d["y"], d["session"]

# ---- split: by recording where a class has >=2 recordings, else by time (60/40) ----
tr, te = [], []
for k in range(6):
    sessions = sorted(set(sess[y == k]))
    if len(sessions) >= 2:
        for s in sessions[:-1]:
            tr += list(np.where((y == k) & (sess == s))[0])
        te += list(np.where((y == k) & (sess == sessions[-1]))[0])
    else:
        idx = np.where((y == k) & (sess == sessions[0]))[0]
        cut = int(0.6 * len(idx))
        tr += list(idx[:cut]); te += list(idx[cut + GAP:])
tr, te = np.array(tr), np.array(te)
print("train windows per class:", np.bincount(y[tr], minlength=6))
print("test  windows per class:", np.bincount(y[te], minlength=6))

# ---- model 1: frozen UCI-HAR CNN (no training on your data) ----
model = keras.models.load_model(CNN / "har_cnn_full.keras", compile=False)
mean, std = np.load(CNN / "norm_mean.npy"), np.load(CNN / "norm_std.npy")
Xn = (X - mean) / std
p1 = model.predict(Xn[te], verbose=0).argmax(axis=1)

# ---- model 2: same CNN as frozen feature extractor + new classifier head trained on your train split ----
emb = keras.Model(model.input, model.layers[-2].output)
E = emb.predict(Xn, verbose=0)
print("embedding shape:", E.shape, "(expected 64 features)")
head = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
head.fit(E[tr], y[tr])
p2 = head.predict(E[te])

# ---- model 3: Random Forest on simple window features, same train split ----
def feats(W):
    return np.concatenate([W.mean(1), W.std(1), W.min(1), W.max(1), (W ** 2).mean(1)], axis=1)
rf = RandomForestClassifier(n_estimators=300, random_state=42)
rf.fit(feats(X[tr]), y[tr])
p3 = rf.predict(feats(X[te]))

# ---- metrics ----
results, preds = [], {
    "1 Frozen CNN (no adaptation)": p1,
    "2 CNN embedding + retrained head": p2,
    "3 Random Forest (hand features)": p3,
}
for name, p in preds.items():
    results.append({"model": name,
                    "accuracy": accuracy_score(y[te], p),
                    "macro_F1": f1_score(y[te], p, average="macro", labels=range(6), zero_division=0)})
    print("\n==", name)
    print(classification_report(y[te], p, labels=range(6), target_names=names, zero_division=0))
res = pd.DataFrame(results).round(3)
print("\n", res.to_string(index=False))
res.to_csv(OUT / "model_comparison.csv", index=False)

# ---- confusion matrices ----
fig, ax = plt.subplots(1, 3, figsize=(18, 5.5))
for a, (name, p) in zip(ax, preds.items()):
    cm = confusion_matrix(y[te], p, labels=range(6))
    a.imshow(cm, cmap="Blues")
    a.set_title(name, fontsize=10)
    a.set_xticks(range(6)); a.set_yticks(range(6))
    a.set_xticklabels([n.replace("WALKING_", "W_") for n in names], rotation=45, ha="right", fontsize=8)
    a.set_yticklabels([n.replace("WALKING_", "W_") for n in names], fontsize=8)
    for i in range(6):
        for j in range(6):
            a.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                   color="white" if cm[i, j] > cm.max() / 2 else "black")
    a.set_xlabel("predicted"); a.set_ylabel("true")
plt.tight_layout()
plt.savefig(OUT / "confusion_matrices.png", dpi=150)
print("\nsaved", OUT / "model_comparison.csv", "and", OUT / "confusion_matrices.png")