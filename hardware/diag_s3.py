"""
diag_s3.py - quick health check of a recording session (default data/s3).  Run from hardware\\ :

    python diag_s3.py data/s3

Prints 3 things:
  1. gravity direction per activity (sensor frame). STANDING / SITTING / LAYING must point to DIFFERENT axes.
  2. motion per 10 s block of every stairs take, so you can see where the person stood still / turned.
  3. what the BOARD predicted per true activity (from pred_*.csv written by fetch_takes.py / serial_log.py).
"""
import glob, os, sys
import numpy as np
import pandas as pd

d = sys.argv[1] if len(sys.argv) > 1 else "data/s3"


def label_of(path):
    p = os.path.basename(path).split("_")
    return p[1] if path.endswith(".csv") and os.path.basename(path).startswith("s01_") else p[1]


raw_files = sorted(glob.glob(os.path.join(d, "s0*_*_waist_*.csv")))
if not raw_files:
    sys.exit(f"no raw csv in {d}")

# ---- 1. gravity direction per activity
print("== 1. mean acceleration per activity, sensor frame (g)  [ax ay az]  |a|")
by = {}
for f in raw_files:
    df = pd.read_csv(f)
    by.setdefault(label_of(f), []).append(df[["ax_g", "ay_g", "az_g"]].mean().values)
for lab, ms in by.items():
    m = np.mean(ms, axis=0)
    spread = np.std(ms, axis=0).max() if len(ms) > 1 else 0.0
    print(f"  {lab:11s} takes={len(ms)}  [{m[0]:+.2f} {m[1]:+.2f} {m[2]:+.2f}]  |a|={np.linalg.norm(m):.2f}  take-to-take spread={spread:.2f}")

# ---- 2. motion per 10 s block
def blocks(df):
    mag = np.sqrt((df[["ax_g", "ay_g", "az_g"]] ** 2).sum(axis=1)).values
    return np.array([mag[i:i + 500].std() for i in range(0, len(mag) - 250, 500)])

walk = [blocks(pd.read_csv(f)) for f in raw_files if label_of(f) == "WALKING"]
ref = np.median(np.concatenate(walk)) if walk else None
print("\n== 2. motion (std of |a|) per 10 s block" + (f"   walking reference = {ref:.2f}" if ref else ""))
for f in raw_files:
    lab = label_of(f)
    if lab not in ("UPSTAIRS", "DOWNSTAIRS"):
        continue
    b = blocks(pd.read_csv(f))
    flag = ["" if (ref is None or x >= 0.4 * ref) else "*" for x in b]
    print(f"  {os.path.basename(f)[:34]:34s} " + " ".join(f"{x:.2f}{fl}" for x, fl in zip(b, flag)))
print("  (* = much calmer than walking: standing / turning, probably NOT stairs)")

# ---- 3. what the board predicted
print("\n== 3. board predictions per true activity")
tot = {}
for f in sorted(glob.glob(os.path.join(d, "pred_*.csv"))):
    df = pd.read_csv(f)
    if df.empty:
        continue
    for t, p in zip(df["true"], df["pred"]):
        tot.setdefault(t, {}).setdefault(p, 0)
        tot[t][p] += 1
for t, c in tot.items():
    n = sum(c.values())
    print(f"  {t:11s} n={n:4d}  " + ", ".join(f"{k} {100*v/n:.0f}%" for k, v in sorted(c.items(), key=lambda x: -x[1])))