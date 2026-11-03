# diag_gravity.py - read-only diagnostic, does not modify any existing file
import os
import numpy as np
import pandas as pd
import prep

ACT = prep.ACTIVITIES
STATIC = ["SITTING", "STANDING", "LAYING"]
off, gain = prep.load_cal("accel_cal.json")
R = prep.load_axes("axis_map.json")


def hw_means(raw_dir):
    raw, mapped = {}, {}
    for path, subj, act, place in prep.list_sessions(raw_dir, "waist"):
        df = pd.read_csv(path)
        acc, gyr = prep.clean_session(df, off, gain)
        ch = prep.to_channels(acc, gyr, R)
        raw.setdefault(act, []).append(np.asarray(acc).mean(axis=0))
        mapped.setdefault(act, []).append(np.asarray(ch)[:, 6:9].mean(axis=0))
    avg = lambda d: {a: np.mean(v, axis=0) for a, v in d.items()}
    return avg(raw), avg(mapped)


def ang(a, b):
    c = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


# UCI reference: mean total_acc (gravity) per activity
d = os.path.join("..", "UCI HAR Dataset", "train")
tot = np.stack([np.loadtxt(os.path.join(d, "Inertial Signals", f"total_acc_{a}_train.txt"))
                for a in "xyz"], axis=-1)
y = np.loadtxt(os.path.join(d, "y_train.txt")).astype(int) - 1
uci = {ACT[k]: tot[y == k].mean(axis=(0, 1)) for k in range(6)}

raw20, map20 = hw_means("data/raw")
raw2, map2 = hw_means("data/s2")

np.set_printoptions(precision=2, suppress=True)
print("\n=== Gravity vector (g) in the frame the CNN sees ===")
print(f"{'activity':10s} {'UCI':>20s} {'Oct20 mapped':>20s} {'S2 mapped':>20s}   angle to UCI: Oct20 / S2")
for a in STATIC:
    print(f"{a:10s} {str(uci[a]):>20s} {str(map20[a]):>20s} {str(map2[a]):>20s}   {ang(map20[a], uci[a]):5.1f} / {ang(map2[a], uci[a]):5.1f}")

print("\n=== Did the sensor move between sessions? (raw sensor frame, Oct20 vs S2) ===")
for a in STATIC:
    print(f"{a:10s} Oct20 {raw20[a]}  S2 {raw2[a]}  angle between sessions: {ang(raw20[a], raw2[a]):5.1f} deg")