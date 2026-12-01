"""Accuracy + confusion matrix from the pred_*.csv files written by serial_log.py --mode pred.
usage: python score_pred.py data/live   [--skip 2]  (skip the first N predictions of each file = warm-up/transition)"""
import sys, glob, argparse
import pandas as pd
ap = argparse.ArgumentParser(); ap.add_argument("folder"); ap.add_argument("--skip", type=int, default=2); a = ap.parse_args()
d = pd.concat([pd.read_csv(f).iloc[a.skip:] for f in sorted(glob.glob(f"{a.folder}/pred_*.csv"))])
print(f"on-device accuracy: {(d.true == d.pred).mean():.3f}  ({len(d)} predictions)")
print(pd.crosstab(d.true, d.pred, rownames=["true"], colnames=["predicted"]))
print("\nper activity:"); print((d.true == d.pred).groupby(d.true).mean().round(3).to_string())
print(f"\nmean inference time: {d.infer_us.mean() / 1000:.1f} ms   mean current: {d.mA.mean():.0f} mA   mean voltage: {d.V.mean():.2f} V")
