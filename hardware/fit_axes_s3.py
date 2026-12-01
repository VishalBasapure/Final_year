"""
fit_axes_s3.py - refit the sensor -> UCI-HAR axis rotation (HAR_R) from a new recording session
and write a new har_dsp_config.h with it.  Only HAR_R changes. Calibration and filters stay.

Why: the board is now mounted differently from when HAR_R was fitted, so gravity lands on the wrong
axis and the model sees nonsense (everything = LAYING).

Run from hardware\\ :
  python fit_axes_s3.py data/s3 --header "<path>\\har_dsp_config.h" --uci "..\\UCI HAR Dataset"

Output: har_dsp_config_new.h  (copy it over har_dsp_config.h in the sketch folder, then upload).
If har_dsp.h multiplies like  out[i] = HAR_R[0][i]*a0 + HAR_R[1][i]*a1 + ...  use --transpose.
"""
import argparse, glob, os, re, sys
import numpy as np
import pandas as pd

LAB = {"WALKING": 1, "UPSTAIRS": 2, "DOWNSTAIRS": 3, "SITTING": 4, "STANDING": 5, "LAYING": 6}
STATIC = ("SITTING", "STANDING", "LAYING")

ap = argparse.ArgumentParser()
ap.add_argument("raw", nargs="?", default="data/s3")
ap.add_argument("--uci", default="../UCI HAR Dataset")
ap.add_argument("--header", required=True, help="current har_dsp_config.h")
ap.add_argument("--out", default="har_dsp_config_new.h")
ap.add_argument("--transpose", action="store_true", help="write R transposed (other multiply convention)")
ap.add_argument("--static-only", action="store_true", help="fit on SITTING/STANDING/LAYING only")
a = ap.parse_args()

# ---------- read current header: calibration + current R
txt = open(a.header, encoding="utf-8").read()
FLOAT = r"[-+]?\d*\.\d+(?:[eE][-+]?\d+)?"


def vec(name):
    m = re.search(name + r"\[3\]\s*=\s*\{([^}]*)\}", txt)
    if not m:
        sys.exit(f"{name} not found in {a.header}")
    return np.array([float(x) for x in m.group(1).split(",")])


off, gain = vec("HAR_CAL_OFFSET"), vec("HAR_CAL_GAIN")
mR = re.search(r"HAR_R\[3\]\[3\]\s*=\s*\{(.*?)\}\s*\};", txt, re.S)
if not mR:
    sys.exit("HAR_R block not found")
R_old = np.array([float(x) for x in re.findall(FLOAT, mR.group(1))]).reshape(3, 3)

# ---------- UCI reference: mean total acceleration per class (g)
def find(name):
    hits = glob.glob(os.path.join(a.uci, "**", name), recursive=True)
    if not hits:
        sys.exit(f"cannot find {name} under {a.uci}  (use --uci)")
    return hits[0]


acc_uci = np.stack([np.loadtxt(find(f"total_acc_{ax}_train.txt")).mean(axis=1) for ax in "xyz"], axis=1)
y = np.loadtxt(find("y_train.txt")).astype(int)
uci = {k: acc_uci[y == v].mean(axis=0) for k, v in LAB.items()}

# ---------- your session: mean gravity per activity in the sensor frame (calibrated like the board does)
per = {}
for f in sorted(glob.glob(os.path.join(a.raw, "s0*_*_waist_*.csv"))):
    lab = os.path.basename(f).split("_")[1]
    if lab not in LAB:
        continue
    acc = pd.read_csv(f)[["ax_g", "ay_g", "az_g"]].values
    acc = (acc - off) * gain
    if len(acc) > 800:
        acc = acc[150:-150]                      # skip settling at both ends
    per.setdefault(lab, []).append((acc.mean(axis=0), os.path.basename(f)))

sens = {}
for lab, items in per.items():
    ms = np.array([m for m, _ in items])
    med = np.median(ms, axis=0)
    ok = np.linalg.norm(ms - med, axis=1) < 0.15      # throw out takes where the mount obviously moved
    for (m, fn), good in zip(items, ok):
        if not good:
            print(f"  ignoring odd take {fn}  mean={np.round(m, 2)}")
    sens[lab] = ms[ok].mean(axis=0)

labs = [l for l in LAB if l in sens and (not a.static_only or l in STATIC)]
if len(labs) < 3:
    sys.exit(f"need at least 3 activities with data, found {labs}")

# ---------- Kabsch: best proper rotation R with  u = R s
S = np.array([sens[l] for l in labs])
U = np.array([uci[l] for l in labs])
Uu, _, Vt = np.linalg.svd(S.T @ U)
d = np.sign(np.linalg.det(Vt.T @ Uu.T))
R = Vt.T @ np.diag([1, 1, d]) @ Uu.T


def ang(p, q):
    c = np.dot(p, q) / (np.linalg.norm(p) * np.linalg.norm(q))
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


print(f"\nused activities: {labs}")
print("class        sensor mean (cal)        UCI mean                err OLD R   err NEW R")
e_old, e_new = [], []
for l in labs:
    eo, en = ang(R_old @ sens[l], uci[l]), ang(R @ sens[l], uci[l])
    e_old.append(eo); e_new.append(en)
    print(f"{l:11s} {np.round(sens[l], 2)!s:24s} {np.round(uci[l], 2)!s:23s} {eo:8.1f}   {en:8.1f}")
print(f"mean angle error: old {np.mean(e_old):.1f} deg  ->  new {np.mean(e_new):.1f} deg")
print("\nstanding after rotation (should be about +1 on x):", np.round(R @ sens.get("STANDING", S[0]), 2))
print("new R =\n", np.round(R, 3))

# ---------- write new header
R_out = R.T if a.transpose else R
rows = ",\n".join("  { " + ", ".join(f"{v:.9f}" for v in r) + " }" for r in R_out)
new_block = "static const double HAR_R[3][3] = {\n" + rows + " };"
txt2 = re.sub(r"static const double HAR_R\[3\]\[3\]\s*=\s*\{.*?\}\s*\};", lambda m: new_block, txt, count=1, flags=re.S)
txt2 = txt2.replace("#pragma once\n", "#pragma once\n// HAR_R refitted on " + os.path.basename(os.path.normpath(a.raw)) + " by fit_axes_s3.py\n", 1)
open(a.out, "w", encoding="utf-8", newline="\n").write(txt2)
print(f"\nwrote {a.out}" + ("  (transposed convention)" if a.transpose else ""))