"""Record from the har_infer firmware over USB serial (pip install pyserial).

RAW stream  -> same CSV format as logger.py, so prep.py / check.py work unchanged:
    python serial_log.py COM8 STANDING --seconds 120 --out data/s3
LIVE test   -> records the model's own predictions for one activity (for the demo / confusion matrix):
    python serial_log.py COM8 WALKING --mode pred --seconds 90 --out data/live
Then:  python score_pred.py data/live
"""
import argparse, csv, os, time
from datetime import datetime
import serial

ACT = ["WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS", "SITTING", "STANDING", "LAYING"]
ap = argparse.ArgumentParser()
ap.add_argument("port"); ap.add_argument("activity", choices=ACT)
ap.add_argument("--mode", choices=["raw", "pred"], default="raw")
ap.add_argument("--seconds", type=float, default=120)
ap.add_argument("--subject", type=int, default=1)
ap.add_argument("--placement", default="waist")
ap.add_argument("--out", default="data/raw")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
ser = serial.Serial(); ser.port = a.port; ser.baudrate = 115200; ser.timeout = 1
ser.dtr = False; ser.rts = False          # set before open so the board is not reset by us
for _ in range(15):                        # ESP32-S3 USB port can vanish for a second or two
    try:
        ser.open(); break
    except serial.SerialException:
        time.sleep(1)
else:
    raise SystemExit(f"cannot open {a.port} - check the port name (python -m serial.tools.list_ports)")
time.sleep(4.0); ser.reset_input_buffer()   # let the board finish booting + gyro calibration
stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

def readline():
    return ser.readline().decode(errors="ignore").strip()

if a.mode == "raw":
    # already streaming? (7 numeric fields per line)
    def is_row(l):
        p = l.split(",")
        if len(p) != 7: return False
        try: [float(x) for x in p]; return True
        except ValueError: return False
    ser.reset_input_buffer(); t0 = time.time(); streaming = False
    while time.time() - t0 < 1.5:
        if is_row(readline()): streaming = True; break
    ok = streaming
    for _ in range(0 if streaming else 2):
        ser.write(b"S"); t0 = time.time()
        while time.time() - t0 < 6:
            if readline().startswith("t_ms,"):
                ok = True; break
        if ok: break
    if not ok: raise SystemExit("board did not start streaming - is har_infer flashed and running?")
    path = os.path.join(a.out, f"s{a.subject:02d}_{a.activity}_{a.placement}_{stamp}.csv")
    n = 0; asum = 0.0
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["t_ms", "ax_g", "ay_g", "az_g", "gx_rads", "gy_rads", "gz_rads"])
        print(f"recording {a.activity} for {a.seconds:.0f} s -> {path}")
        while True:
            p = readline().split(",")
            if len(p) != 7: continue
            try: row = [float(x) for x in p]
            except ValueError: continue
            w.writerow(row); n += 1; asum += (row[1] ** 2 + row[2] ** 2 + row[3] ** 2) ** 0.5
            if row[0] / 1000.0 >= a.seconds: break
    ser.write(b"S")
    print(f"done: {n} rows ({n / max(a.seconds, 1):.1f} Hz), mean |acc| = {asum / max(n, 1):.3f} g (should be ~1.0)")
else:
    path = os.path.join(a.out, f"pred_{a.activity}_{stamp}.csv")
    t0 = time.time(); n = 0
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["true", "pred", "conf", "infer_us", "mA", "V"])
        print(f"listening to predictions for {a.activity} ({a.seconds:.0f} s)  - do the activity now")
        while time.time() - t0 < a.seconds:
            p = readline().split(",")
            if p[0] != "PRED" or len(p) < 13: continue
            w.writerow([a.activity, p[2], p[3], p[10].split()[0], p[11].split()[0], p[12].split()[0]]); n += 1
    print(f"done: {n} predictions -> {path}")