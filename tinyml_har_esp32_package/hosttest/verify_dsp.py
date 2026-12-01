"""Check that the C++ streaming DSP (what the ESP32 runs) matches hardware/prep.py,
and that the INT8 model gives the same answers on its windows."""
import sys, glob, os, subprocess, json
import numpy as np, pandas as pd
sys.path.insert(0, "/home/claude/vishalbasapure/final_year/hardware")
import prep
from ai_edge_litert.interpreter import Interpreter
H = "/home/claude/vishalbasapure/final_year/hardware"
off, gain = prep.load_cal(f"{H}/accel_cal.json"); R = prep.load_axes(f"{H}/axis_map.json")
mean, std = np.load("/home/claude/work/cnn_baseline/norm_mean.npy"), np.load("/home/claude/work/cnn_baseline/norm_std.npy")
it = Interpreter(model_path="../har_infer/har_int8.tflite"); it.allocate_tensors()
i, o = it.get_input_details()[0], it.get_output_details()[0]
def pred_int8(Wq):
    out = []
    for w in Wq:
        it.set_tensor(i["index"], w[None]); it.invoke(); out.append(int(it.get_tensor(o["index"]).argmax()))
    return np.array(out)
def pred_float_pipeline(W):                       # prep.py windows -> normalise -> quantise -> int8 model
    s, zp = i["quantization"]
    q = np.clip(np.round(((W - mean) / std) / s + zp), -128, 127).astype(np.int8)
    return pred_int8(q)
rows = []
for sub in sys.argv[1:]:
    for path in sorted(glob.glob(f"{H}/data/{sub}/*.csv")):
        m = prep.FNAME.fullmatch(os.path.basename(path))
        if not m or m.group(2) not in prep.ACTIVITIES or m.group(3) != "waist": continue
        act = prep.ACTIVITIES.index(m.group(2))
        df = pd.read_csv(path)
        # device-like input: uniform 50 Hz grid of the raw (uncalibrated) values
        t = df.t_ms.to_numpy() / 1000.0; grid = np.arange(t[0], t[-1], 1 / prep.FS)
        cols = ["ax_g", "ay_g", "az_g", "gx_rads", "gy_rads", "gz_rads"]
        g = pd.DataFrame({"t_ms": grid * 1000, **{c: np.interp(grid, t, df[c]) for c in cols}})
        g.to_csv("grid.csv", index=False, float_format="%.9g")
        subprocess.run(["./host_test", "grid.csv", "ch.csv", "win.bin"], check=True, stderr=subprocess.DEVNULL)
        # python reference on exactly the same samples (skip its own resampling by feeding the grid)
        acc, gyr = prep.clean_session(g, off, gain)
        ref = prep.to_channels(acc, gyr, R)
        ch = np.loadtxt("ch.csv", delimiter=",", ndmin=2)
        n = min(len(ch), len(ref) - 1)
        err = np.abs(ch[:n][200:] - ref[1:n + 1][200:]).max(axis=0)       # after filter settling; C++ lags 1 sample
        Wq = np.fromfile("win.bin", dtype=np.int8).reshape(-1, 128, 9)
        pc = pred_int8(Wq)
        Wp = prep.make_windows(ref[1:])                                   # same alignment as the device
        pp = pred_float_pipeline(Wp)
        k = min(len(pc), len(pp))
        rows.append(dict(file=os.path.basename(path)[:34], true=prep.ACTIVITIES[act], n_win=len(pc), py_win=len(pp),
                         max_ch_err=float(err.max()), same_pred=float(np.mean(pc[:k] == pp[:k])) if k else np.nan,
                         acc_cpp=float(np.mean(pc == act)) if len(pc) else np.nan))
d = pd.DataFrame(rows); pd.set_option("display.width", 200); print(d.to_string(index=False))
print("\nmax channel error (C++ vs Python):", d.max_ch_err.max())
print("C++ == Python predictions:", round(float((d.same_pred * d.n_win).sum() / d.n_win.sum()), 4))
print("accuracy of the C++ pipeline over these files:", round(float((d.acc_cpp * d.n_win).sum() / d.n_win.sum()), 3), "on", int(d.n_win.sum()), "windows")
