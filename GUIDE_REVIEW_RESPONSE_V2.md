# DRIFTY — Complete Technical Review Response & Verification Report (V2)

## 1. Design Evolution: From Severity Threshold (`tau`) to 3-Action Cost-Benefit Gate

Originally, DRIFTY used a 2-action policy (`Ignore` vs. `QLR Retrain`) triggered by oracle-label DDM and a severity threshold `tau`. Two empirical findings forced a stronger design:
1. **Stage 1 strict 5-fold CV (150 unseen-subject streams x 3 seeds):** Across DDM, ADWIN, and Page-Hinkley, gating cut retrains by 36%-89%, yet `no_adapt` (92.60%) still beat all adaptation policies (92.01%-92.35%) because mild cross-user drift in UCI HAR does not warrant retraining.
2. **Real hardware & 3D rotation tests:** Severe sensor tilt collapses accuracy to 23.5%-40.2%, where naive head-only retraining is expensive and weak, while a physics-based rotation fix restores accuracy cheaply without activity labels.

Therefore, DRIFTY now implements a **label-free, 3-action causal hierarchy** matching every part of the project title:
- **Action 0 (`IGNORE`, 0 mJ, 0 labels):** Stay quiet when rolling nearest-centroid embedding distance `d_roll <= thresh`.
- **Action 1 (`GRAVITY_UNTILT`, 17.69 mJ measured, 0 activity labels):** When `d_roll > thresh`, wait for walking motion (`std(||total_acc||) > 0.12 g`, preventing lying-down corruption), estimate upright gravity `g_obs`, apply Rodrigues rotation `R_fix`, and re-check `d_roll` causally. If drift clears, stop and save `183.81 mJ`.
- **Action 2 (`UNTILT + QLR_HEAD_RETRAIN`, 183.81 mJ measured, 12-30 guided labels):** Only if `d_roll` remains above `thresh` after un-tilting AND expected accuracy gain beats battery cost (`expected_gain * H > lambda * E_QLR`), fine-tune the `64 -> 6` `float32` head using the `uint8` latent replay buffer (300 embeddings, 50/class) plus guided live samples.

---

## 2. Exact Resolution of All Review "Must Fix" Items (Section 4)

### 4.1 Closed-Loop On-Device Execution (`firmware/har_drifty_live/har_drifty_live.ino`) — FIXED
- **Previous gap:** `har_drifty_bench.ino` only timed isolated components on zero inputs and header arrays.
- **Tech & Logic Implemented:** Built a separate live closed-loop firmware sketch on the soldered ESP32-S3 (`SDA=GPIO11, SCL=GPIO12`, MPU6050 `0x68`, INA219 `0x40`, SSD1306 `0x3C`):
  - **Sensing & Dynamic DSP:** MPU6050 50 Hz hardware FIFO -> accel calibration -> median(3) -> 3rd-order causal Butterworth LP 20 Hz -> gravity LP 0.3 Hz -> rotated at runtime by mutable `R_cur[3][3]` (initialized from `HAR_R`).
  - **Dual-Core Split Inference:** INT8 TFLite Micro 64-d embedding extractor (`25,584 B` Flash, `14 KiB` arena, `10,364 B` used) runs on Core 0 (`45.2-45.7 ms/window`) -> dequantizes `64-d` embedding -> `float32` trainable head (`64 -> 6`).
  - **Live Gate & On-Chip Buffer Update:** Maintains rolling `CentroidDist` (`W=30` paper mode; `F` toggles `W=10` fast demo), enforces `std(||total_acc||) > 0.12 g` before left-multiplying `R_cur = R_fix * R_cur`, runs causal cost check using measured `183.81 mJ`, captures live labeled embeddings via guided prompt (`C0..C5`), **updates `g_bufQ` on-chip via class-balanced reservoir sampling**, and executes on-chip C++ Adam (`T`).
- **Hardware Verification:** Live desk/tilt test confirmed `DRIFT:WALK` trigger while stationary, `GRAVITY_UNTILT` once motion exceeded `0.12 g` (pulling distance to `2.69-2.79 < 8.963`), and live on-chip QLR retrain + reservoir update (`Untilt: 1, Retrn: 1` on OLED).

### 4.2 Untethered Battery-Only INA219 Measurements (`firmware/har_drifty_bench_v2/har_drifty_bench_v2.ino`) — FIXED
- **Root cause of earlier 98.2 vs. 174.9 mJ mismatch:** Dual-rail current sharing when USB and battery were connected simultaneously (`24.08 mA` shared idle vs. `42.09 mA` true battery idle).
- **Fix:** Autonomous battery-boot benchmark (USB completely unplugged, `V = 5.080 V`, `idle = 42.09 mA / 213.81 mW`), saving all **5 trials** + Mean +/- Std to LittleFS (`/bench_v2.txt`) for later USB dump (`D`). Fixed INA219 config register to `0x3E67` (32V, PGA/8, verified **16-sample averaging = 8.51 ms**), and sampled INA219 **during every epoch** of QLR (24 readings/retrain instead of 1 at the end).

| Measured Path (Untethered Battery, 5 Trials) | Latency (Mean +/- Std) | Active mA | Total Energy (Mean +/- Std) | Above-Idle Energy (Mean +/- Std) | Method |
|---|---:|---:|---:|---:|---|
| `Extractor + Head` (real UCI window) | `45.853 +/- 0.006 ms` | `74.6 mA` | `17.39 +/- 0.02 mJ` | `7.59 +/- 0.02 mJ` | INA219 measured |
| `CentroidDist` (6 centroids, 64-d) | `0.019 +/- 0.000 ms` | `61.0 mA` | `5.85 +/- 0.07 uJ` | `1.81 +/- 0.07 uJ` | `power x time` est. |
| `Full_Gravity_Fix` (full 1-window path) | `46.897 +/- 0.002 ms` | `74.3 mA` | **`17.69 +/- 0.02 mJ`** | **`7.66 +/- 0.02 mJ`** | INA219 full path |
| `QLR_Head_Retrain` (25 ep, shuffled) | `540.18 +/- 0.03 ms`* | `67.0 mA` | **`183.81 +/- 0.34 mJ`** | **`68.31 +/- 0.34 mJ`** | INA219 per-epoch |

*\*Pure QLR compute without the 24 in-loop I2C reads takes `521.75 ms` (~3.4% telemetry overhead -> `~177.5 mJ` total). Independent cross-check: `Extractor+Head` above-idle `7.59 mJ` matches our earlier 1 Dec `har_infer.ino` reading (`7.51-7.60 mJ`).*

### 4.3 Removed ">200,000x" Claim & Measured Full Correction Path — FIXED
- Removed the Rodrigues-only comparison. `Full_Gravity_Fix` measures the **entire correction verification step** (`g_obs` over 128 samples + Rodrigues `R_fix` + rotating all 128 x 9 channels + normalization/quantization + re-running `Extractor+Head` + re-checking `CentroidDist`).
- **Honest measured ratio:** `QLR_Head_Retrain` costs **10.39x** the total energy (**8.91x** above-idle) of `Full_Gravity_Fix`. Microsecond `CentroidDist` (`5.85 uJ` = 0.034% total / 0.024% above-idle of inference) is explicitly labeled as `power x time`.

### 4.4 True Zero-Label Upright Gravity Estimator & Lying-Down Stress Test (`exp3_v2_rigorous.py`) — FIXED
- **Previous bug:** Earlier Python code indexed `y == 4` (`STANDING`) to estimate `g_obs`.
- **Physics Fix:** Vector magnitude `||a|| = sqrt(ax^2 + ay^2 + az^2)` is **mathematically invariant under any 3D rotation `R in SO(3)`** (even 180 deg upside-down). Static postures (`LAYING`, `SITTING`, `STANDING`) have `std(||total_acc||) ~ 0.01 g`, while upright walking has `std(||total_acc||) > 0.12 g`. Averaging `total_acc` strictly over windows with `std(||total_acc||) > 0.12 g` recovers upright gravity with **zero labels**.
- **Adversarial Lying-Down Test (45-deg tilt, 9 unseen UCI test subjects):**
  - Naive static gravity during `LAYING`: **10.6%** accuracy (corrupted, confirming the review risk).
  - Walking-magnitude guard on `LAYING`-only streams: **refused un-tilt on 9/9 subjects (100% safe)**.
  - True 0-label walking-magnitude un-tilt: **88.7%** accuracy.

### 4.5 Proved the Energy Cost Term (`lambda`) Actively Changes Decisions — FIXED
- **Causal formula (zero test labels, zero future lookahead):**
  `expected_gain = clip(0.04 * max(0, max_d_un - thresh), 0, 0.35)`, retrain iff `expected_gain * H > lambda * E_QLR` (`H = 200`, `E_QLR = 183.81 mJ`).
- **`lambda` Ablation Across All 6 Scenarios (9 unseen subjects x 3 seeds, real battery mJ):**
  - `lambda = 0.00` (energy ignored): `37.0%` retrain rate, `82.74%` acc, `82.82 mJ`
  - `lambda = 0.02`: `33.3%` retrain rate, `82.69%` acc, `76.01 mJ`
  - **`lambda = 0.05` (operating point):** `31.5%` retrain rate, **`82.76%` acc**, **`72.61 mJ` (-12.3% energy vs `lambda=0`)**
  - `lambda = 0.10`: `20.4%` retrain rate, `81.86%` acc, `52.18 mJ` (-37.0% energy)
  - `lambda = 0.15`: `14.8%` retrain rate, `81.39%` acc, `41.97 mJ` (-49.3% energy)
  - `lambda = 0.25`: `0.0%` retrain rate (`Gravity_Only`), `80.41%` acc, `14.74 mJ` (-82.2% energy)

### 4.6 Eliminated Overlapping-Window Leakage (`+/-2` Guard Gap, 3 Seeds, ROC-AUC) — FIXED
- Replaced random sampling with **contiguous calibration blocks** (first `k` windows/class) separated from test windows by a **`+/-2` window guard gap** on both UCI HAR and real IMU data.
- **Honest impact:** Removing overlap leakage dropped `Always_QLR` by ~8-12 pp on 3D rotations (confirming earlier leakage), while `DRIFTY_3Action_Gate` beat `Always_QLR` by an even larger margin on tilt and 3D remounts:

| Scenario (Zero-Leakage, 3 Seeds, Real mJ) | `No_Adapt` (Acc / AUC) | `Always_QLR` (Acc / AUC / mJ) | `Gravity_Only` (Acc / AUC / mJ) | `DRIFTY_3Action_Gate` (Acc +/- Std / AUC / mJ) |
|---|---|---|---|---|
| `no_drift` | `87.4% / 0.985` | `88.6% / 0.985 / 20.4` | `87.4% / 0.986 / 2.0` | `88.3% +/- 0.5% / 0.986 / 22.4 mJ` |
| `tilt_45` | `54.8% / 0.938` | `83.9% / 0.963 / 183.8` | `87.5% / 0.986 / 17.7` | **`88.4% +/- 0.5% / 0.986 / 38.1 mJ` (-79% E)** |
| `tilt_60` | `40.2% / 0.903` | `79.4% / 0.957 / 183.8` | `87.6% / 0.986 / 17.7` | **`88.5% +/- 0.6% / 0.986 / 38.1 mJ` (-79% E)** |
| `yaw_90` | `66.6% / 0.905` | **`76.4% / 0.944 / 183.8`** | `67.5% / 0.908 / 17.7` | `74.9% +/- 0.2% / 0.943 / 181.1 mJ` (-1.5 pp) |
| `3d_t30_y45` | `54.2% / 0.924` | `75.1% / 0.955 / 163.4` | `75.8% / 0.969 / 15.7` | **`77.3% +/- 0.6% / 0.969 / 56.6 mJ` (-65% E)** |
| `3d_t60_y60` | `34.7% / 0.862` | `70.1% / 0.939 / 183.8` | `76.8% / 0.962 / 17.7` | **`79.3% +/- 0.1% / 0.966 / 99.4 mJ` (-46% E)** |

---

## 3. Resolution of Section 5 (Code, Controls, Diagnostics & Honest Limits)

- **Code fixes verified on ESP32-S3 (`har_drifty_bench_v2.ino`):**
  1. **180-deg upside-down Rodrigues fix (`c < -0.999 -> R = 2uu^T - I`):** Boot self-test `max_vec_err = 3.73e-09` (**PASS**).
  2. **Shuffled mini-batch parity & weight-by-weight check:** Exported fixed `DRIFTY_SHUF_IDX[390]` + full `DRIFTY_W_REF`/`DRIFTY_B_REF`. ESP32-S3 achieved `train_loss = 0.123937` (Python `0.123937`, explicitly reported as training loss) and **`max_abs_weight_diff = 3.34e-06`** across all 390 weights (**PASS**).
  3. **RAM footprint (both used and reserved):** Shrunk `g_arena` from `40 KiB -> 14 KiB`. Total DRIFTY RAM is **36.76 KiB used / 40.64 KiB reserved** (7.9% of 512 KiB SRAM).
- **Real-Hardware Controls & Diagnostics (`prep_and_eval_c2.py`):**
  1. **Correct-mount negative control (`s4`, n=322, frozen acc 80.7%):** Median centroid distance `4.809`, max rolling-30 distance **`6.676 < 9.003` -> `ALARM = False`** (stays quiet when properly mounted). Loose-mount `s2` hit `14.454 > 9.003 -> ALARM = True`.
  2. **Loose-mount `s2` zero-leakage (`+/-2` gap, n=503):** `No_Adapt = 26.8%`, `0-Label Grav = 41.0%`, `QLR_Only = 72.2%`, `Grav+QLR = 65.8%`. *Honest explanation:* `s2` used a loose elastic waistband that tilted differently per posture (non-rigid slip), so a single walking rotation matrix could not fix posture-dependent tilt — motivating our rigid-board remount protocol.
  3. **`s4` Walking/Downstairs Confusion Root Cause:** Comparing RMS against UCI HAR revealed a smartphone-to-MPU6050 gyro inversion: in UCI, `DOWNSTAIRS` gyro RMS (`0.572`) > `UPSTAIRS` (`0.532`) > `WALKING` (`0.476`), whereas on our board `WALKING` (`0.528`) > `UPSTAIRS` (`0.486`) > `DOWNSTAIRS` (`0.477`) despite clean gravity alignment (`grav_x = 0.95-1.00 g`). Zero-leakage 30-label QLR lifted `s4` (n=270) from **79.6% -> 96.7%** (`DOWNSTAIRS`: `42.6% -> 98.5%`, `WALKING`: `65.7% -> 94.3%`). *Caveat:* `s4` has 1 take per class, so `96.7%` is a same-session personalization upper bound, not cross-day generalization.
- **Label Acquisition & Budget Sweep:** Guided 5-15 s user prompts (`C0..C5`); zero-leakage sweep for `12 / 18 / 30` labels gave `3d_t60_y60: 80.2% / 80.9% / 80.0%` and `yaw_90: 73.1% / 73.5% / 75.2%`.
- **Openly Reported Limits:** Threshold (`9.003` FP32 / `8.963` INT8, calibrated on subject-ordered 30-window rolling means) catches `88.9%` of 45-60 deg tilts with **1 false alarm vs. 10 for Oracle DDM across 9 streams**, but only `22.2%` at 30-deg tilt and `11.1%` at 45-deg yaw; on `yaw_90`, `Always_QLR` (`76.4%`) edges out DRIFTY (`74.9%`) by 1.5 pp.

---

## 4. Remaining Work (Stage 3 Hardware Data & Stage 4 Paper)

All simulation, firmware, energy, parity, and closed-loop review items are now closed. Only two Stage 3 data-collection tasks remain before writing the full IEEE manuscript:
1. **Controlled physical remounts on the rigid soldered board** (`normal 0 deg`, `measured 45 deg tilt`, `measured 90 deg side-hip yaw`, with setup photos).
2. **Multi-subject evaluation (3-5 human subjects with consent)** on the rigid soldered board (auto-evaluated by `stage_3_outputs/prep_and_eval_c2.py`).

**Quick questions**
1. Are all technical review concerns from Sections 4 & 5 now satisfactorily resolved to proceed with Stage 3 multi-subject / physical remount recording?
2. After Stage 3 data is added, should we target **IEEE Embedded Systems Letters (ESL)** (4-page hardware-centric journal) or an **IEEE embedded/wearables conference** first for PES internal review resubmission?
