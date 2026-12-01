"""
fetch_takes.py - download takes recorded on the board (flash) and save them as CSV
in the SAME format as serial_log.py, so prep.py / real_eval.py work unchanged.

  python fetch_takes.py COM5 --out data/s3            # download all takes
  python fetch_takes.py COM5 --out data/s3 --wipe     # download, then delete them from the board

Close Arduino Serial Monitor first (only one program can hold the port).
Outputs per take:
  <subject>_<LABEL>_waist_<date>_<time>.csv   raw samples  (t_ms,ax_g,ay_g,az_g,gx_rads,gy_rads,gz_rads)
  pred_<LABEL>_<date>_<time>.csv              the board's own live predictions (true,pred,conf,...)
"""
import argparse, csv, datetime, os, struct, sys, time
import numpy as np
import serial

LABELS = ["WALKING", "UPSTAIRS", "DOWNSTAIRS", "SITTING", "STANDING", "LAYING"]
HDR = struct.Struct("<4sB3xI3fH2x")          # 28 bytes, matches TakeHdr in har_infer.ino
assert HDR.size == 28
ACC_LSB, GYR_LSB, DEG2RAD = 8192.0, 65.5, 0.017453292519943295


def open_port(name):
    s = serial.Serial()
    s.port, s.baudrate, s.timeout = name, 115200, 2
    s.dtr = False                            # try not to reset the board when opening
    s.rts = False
    s.open()
    time.sleep(0.3)
    return s


def read_line(s):
    return s.readline().decode("ascii", "ignore").strip()


def list_files(s):
    s.reset_input_buffer()
    s.write(b"L")
    files, t0 = [], time.time()
    while time.time() - t0 < 10:
        line = read_line(s)
        if line.startswith("FILE,"):
            p = line.split(",")
            files.append((p[1], int(p[2]), p[3], int(p[4])))
        elif line.startswith("FS,"):
            print("  flash:", line)
        elif line == "END":
            return files
    sys.exit("no answer from board. Is the new sketch flashed? Serial Monitor closed?")


def download(s, name, size):
    s.reset_input_buffer()
    s.write(f"D{name}\n".encode())
    t0 = time.time()
    while time.time() - t0 < 10:
        line = read_line(s)
        if line.startswith("BEGIN,"):
            break
    else:
        sys.exit(f"no BEGIN for {name}")
    data = b""
    s.timeout = 5
    while len(data) < size:
        chunk = s.read(size - len(data))
        if not chunk:
            sys.exit(f"{name}: stopped at {len(data)}/{size} bytes")
        data += chunk
    s.timeout = 2
    return data


def convert(data, name, out, subject, stamp, trim_stairs=0.0):
    magic, label, nrows, b0, b1, b2, npred = HDR.unpack(data[:HDR.size])
    if magic != b"HAR1" or label >= len(LABELS):
        print(f"  {name}: not a take file, skipped")
        return
    lab = LABELS[label]
    raw = np.frombuffer(data, dtype="<i2", count=nrows * 6, offset=HDR.size).reshape(nrows, 6)
    acc = raw[:, :3] / ACC_LSB
    gyr = raw[:, 3:] / GYR_LSB * DEG2RAD - np.array([b0, b1, b2])
    trim = int(trim_stairs * 50) if lab in ("UPSTAIRS", "DOWNSTAIRS") else 0   # cut start/end: turning, pressing BOOT
    if trim and nrows > 4 * trim:
        acc, gyr = acc[trim:-trim], gyr[trim:-trim]
    else:
        trim = 0
    fn = os.path.join(out, f"{subject}_{lab}_waist_{stamp}.csv")
    with open(fn, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_ms", "ax_g", "ay_g", "az_g", "gx_rads", "gy_rads", "gz_rads"])
        for i in range(len(acc)):
            w.writerow([i * 20] + [f"{x:.5f}" for x in (*acc[i], *gyr[i])])
    pr = np.frombuffer(data, dtype=np.uint8, count=npred * 2, offset=HDR.size + nrows * 12).reshape(-1, 2)
    k = int(np.ceil(trim_stairs / 1.28)) if trim else 0
    if k and len(pr) > 2 * k + 2:
        pr = pr[k:-k]
    pn = os.path.join(out, f"pred_{lab}_{stamp}.csv")
    with open(pn, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["true", "pred", "conf", "infer_us", "mA", "V"])
        for p, c in pr:
            w.writerow([lab, LABELS[p] if p < len(LABELS) else "?", int(c), "", "", ""])
    mean_acc = float(np.linalg.norm(acc, axis=1).mean()) if len(acc) else 0.0
    hit = float(np.mean([LABELS[p] == lab for p, _ in pr[2:]])) if len(pr) > 2 else float("nan")
    print(f"  {name}: {lab:10s} {len(acc)} rows ({len(acc)/50:.0f} s), mean|acc|={mean_acc:.3f} g, "
          f"board preds {len(pr)}, live accuracy {hit*100:.0f}%  -> {os.path.basename(fn)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("port")
    ap.add_argument("--out", default="data/s3")
    ap.add_argument("--subject", default="s01")
    ap.add_argument("--wipe", action="store_true", help="delete takes from the board after download")
    ap.add_argument("--trim-stairs", type=float, default=3.0,
                    help="seconds cut from start and end of UPSTAIRS/DOWNSTAIRS takes (default 3, 0 = keep all)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    s = open_port(a.port)
    files = list_files(s)
    if not files:
        print("no takes on the board")
        return
    print(f"{len(files)} take(s) on board")
    base = datetime.datetime.now()
    for i, (name, size, lab, rows) in enumerate(files):
        data = download(s, name, size)
        stamp = (base + datetime.timedelta(seconds=i)).strftime("%Y%m%d_%H%M%S")
        convert(data, name, a.out, a.subject, stamp, a.trim_stairs)
    if a.wipe:
        s.write(b"X")
        print("board takes wiped")
    s.close()


if __name__ == "__main__":
    main()