"""
report_s4.py - turn the board's own live predictions into report numbers.

  python report_s4.py data/s4              # reads data/s4/pred_*.csv  (written by fetch_takes.py)
  python report_s4.py data/s4 --skip 0     # keep the first windows of every take too

Prints accuracy, per-class precision / recall / F1 and the confusion matrix.
Saves confusion_matrix_s4.csv and confusion_matrix_s4.png in the same folder.
--skip N drops the first N windows of every take (the window still contains the previous activity).
"""
import argparse, glob, os
import numpy as np
import pandas as pd

LABELS = ["WALKING", "UPSTAIRS", "DOWNSTAIRS", "SITTING", "STANDING", "LAYING"]
ap = argparse.ArgumentParser()
ap.add_argument("folder", nargs="?", default="data/s4")
ap.add_argument("--skip", type=int, default=2)
a = ap.parse_args()

files = sorted(glob.glob(os.path.join(a.folder, "pred_*.csv")))
if not files:
    raise SystemExit(f"no pred_*.csv in {a.folder}")
frames = []
for f in files:
    df = pd.read_csv(f)
    frames.append(df.iloc[a.skip:] if a.skip else df)
d = pd.concat(frames, ignore_index=True)

idx = {l: i for i, l in enumerate(LABELS)}
cm = np.zeros((6, 6), dtype=int)
for t, p in zip(d["true"], d["pred"]):
    if t in idx and p in idx:
        cm[idx[t], idx[p]] += 1

n = cm.sum()
acc = np.trace(cm) / n
tp = np.diag(cm).astype(float)
rec = tp / np.maximum(cm.sum(axis=1), 1)
prec = tp / np.maximum(cm.sum(axis=0), 1)
f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)

print(f"windows: {n}   (skipped first {a.skip} per take)   from {len(files)} take file(s)")
print(f"overall accuracy: {acc*100:.1f}%    macro-F1: {f1.mean()*100:.1f}%\n")
print(f"{'class':11s} {'n':>4s} {'precision':>10s} {'recall':>8s} {'F1':>7s}")
for i, l in enumerate(LABELS):
    print(f"{l:11s} {cm[i].sum():4d} {prec[i]*100:9.1f}% {rec[i]*100:7.1f}% {f1[i]*100:6.1f}%")
print("\nconfusion matrix (rows = true, columns = predicted)")
print(pd.DataFrame(cm, index=LABELS, columns=[l[:5] for l in LABELS]).to_string())

out_csv = os.path.join(a.folder, "confusion_matrix_s4.csv")
pd.DataFrame(cm, index=LABELS, columns=LABELS).to_csv(out_csv)
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(6)); ax.set_yticks(range(6))
    ax.set_xticklabels(LABELS, rotation=40, ha="right"); ax.set_yticklabels(LABELS)
    ax.set_xlabel("Predicted (on-device INT8 model)"); ax.set_ylabel("True activity")
    ax.set_title(f"On-device confusion matrix  (accuracy {acc*100:.1f}%, n={n})")
    for i in range(6):
        for j in range(6):
            if cm[i, j]:
                ax.text(j, i, f"{cm[i, j]}\n{norm[i, j]*100:.0f}%", ha="center", va="center",
                        color="white" if norm[i, j] > 0.55 else "black", fontsize=8)
    fig.colorbar(im, fraction=0.046, pad=0.04, label="row-normalised")
    fig.tight_layout()
    png = os.path.join(a.folder, "confusion_matrix_s4.png")
    fig.savefig(png, dpi=200)
    print(f"\nsaved {png}\nsaved {out_csv}")
except ImportError:
    print(f"\nsaved {out_csv}  (matplotlib not installed, no png)")