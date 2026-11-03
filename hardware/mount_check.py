"""
mount_check.py  -  Is my sensor mounted so the data looks like UCI HAR?

Put this file in:  F_project/hardware/   (next to prep.py). Read-only: it changes no file.

Run it on the STATIC recordings of a session (STANDING, SITTING, LAYING):
    python mount_check.py --raw data/s3
    python mount_check.py --raw data/s2       # to see why session 2 failed

Idea (simple version)
  When you stand, sit or lie still, the accelerometer only feels gravity.
  So each posture gives one arrow (the gravity direction in the sensor's own frame).
  A fixed rotation (axis_map.json) can turn the whole sensor frame - so WHERE the arrows
  point does not matter much. What a rotation can NOT fix is the ANGLE BETWEEN the arrows.
  If those angles differ from UCI HAR, the sensor tilted against your body between
  postures (loose strap, folding waistband, pillow) and no calibration can rescue it.

UCI HAR reference angles between posture gravity arrows (computed from the dataset):
  SITTING  - STANDING : ~20 deg
  STANDING - LAYING   : ~93 deg
  SITTING  - LAYING   : ~73 deg
Your Oct 20 session: 22 / 97 / 81 deg  (good)     Session 2: 33 / 62 / 36 deg  (bad)
"""
import argparse
import itertools
import os

import numpy as np
import pandas as pd

import prep

STATIC = ["SITTING", "STANDING", "LAYING"]
UCI_ANGLE = {("SITTING", "STANDING"): 20.4, ("STANDING", "LAYING"): 93.3, ("SITTING", "LAYING"): 73.2}
TOL_PAIR = 15.0   # deg allowed vs UCI
TOL_FILE = 10.0   # deg allowed between two takes of the same posture


def ang(a, b):
    c = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/s3")
    ap.add_argument("--cal", default="accel_cal.json")
    ap.add_argument("--placement", default="waist")
    args = ap.parse_args()

    off, gain = prep.load_cal(args.cal)
    per_file = {a: [] for a in STATIC}
    print(f"\nGravity arrow per recording (sensor's own frame, unit g)  [{args.raw}]")
    for path, subj, act, place in prep.list_sessions(args.raw, args.placement):
        if act not in STATIC:
            continue
        acc, _ = prep.clean_session(pd.read_csv(path), off, gain)
        g = np.asarray(acc).mean(axis=0)
        wobble = np.degrees(np.arccos(np.clip(
            (np.asarray(acc) @ g) / (np.linalg.norm(acc, axis=1) * np.linalg.norm(g)), -1, 1))).std()
        per_file[act].append(g)
        print(f"  {act:9s} {np.round(g, 2)}  |g|={np.linalg.norm(g):.3f}  "
              f"tilt wobble={wobble:4.1f} deg  {os.path.basename(path)}")

    missing = [a for a in STATIC if not per_file[a]]
    if missing:
        raise SystemExit(f"\nNeed all three static postures. Missing: {missing}")

    ok = True
    print("\n1) Same posture, different takes (strap stayed put?)")
    for a in STATIC:
        gs = per_file[a]
        worst = max([ang(p, q) for p, q in itertools.combinations(gs, 2)] or [0.0])
        flag = "PASS" if worst <= TOL_FILE else "WARN"
        ok &= flag == "PASS"
        print(f"  {flag}  {a:9s} {len(gs)} take(s), max angle between takes {worst:5.1f} deg")

    mean = {a: np.mean(per_file[a], axis=0) for a in STATIC}
    print("\n2) Angle between postures vs UCI HAR (this is what a rotation cannot fix)")
    for (a, b), ref in UCI_ANGLE.items():
        mine = ang(mean[a], mean[b])
        flag = "PASS" if abs(mine - ref) <= TOL_PAIR else "FAIL"
        ok &= flag == "PASS"
        print(f"  {flag}  {a:8s}-{b:8s}  yours {mine:5.1f}  UCI {ref:5.1f}  diff {mine-ref:+5.1f} deg")

    print("\n3) Which sensor axis points up when you STAND (helps you remount the same way next time)")
    g = mean["STANDING"]
    k = int(np.argmax(np.abs(g)))
    print(f"  {'+-'[int(g[k] < 0)]}{'XYZ'[k]} axis carries {abs(g[k]):.2f} g  -> "
          f"the {'XYZ'[k]} arrow on the board points {'UP to the head' if g[k] > 0 else 'DOWN to the feet'}")

    print("\nVERDICT:", "MOUNT OK - record dynamic activities with this mount, do not touch the strap."
          if ok else "REMOUNT - make the sensor rigid and re-record the static postures before anything else.")


if __name__ == "__main__":
    main()