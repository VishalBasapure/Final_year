# DRIFTY: Complete Project Knowledge Transfer

Prepared 26 December 2026. Owner: Vishal, MCA final year, PES University, Bengaluru. Guide: Niteesh K R (Assistant Professor, MCA).

## 0. What this document is based on

### Accessed

| Source | What it gave |
|---|---|
| GitHub `VishalBasapure/Final_year` (public), head `8e99eef`, 1 Dec 2026 09:23, plus commit history from 30 Aug | Python code, result CSVs, figures, hardware recordings, int8 model |
| `hardware/Vishal_Basapure_Capstone_P3_with_roc.pptx` (25 slides, text read) | Presentation-3 claims, literature list, hardware summary |
| Two screenshots in `project journey/` (23 Aug) | Earliest smoke test |
| Saved notes: five from the Project (index, board-2 design, hardware data, report and presentation, research review) and account notes on the capstone, guide, projects, coursework and recent work | Decisions, feedback, hardware events |
| Vishal's request for this document | Latest panel outcome |

### NOT accessed when originally drafted (verified locally in Antigravity on 26 Dec 2026 — see Addendum)

- **No past conversation transcripts**, older or pinned.
- **Now verified locally on disk:** `tinyml_har_esp32_package/` (including `har_infer.ino`, `har_dsp.h`, `har_dsp_config.h`, `model_data.cpp`), `hardware/data/s3/` & `s4/` (committed locally in `bebf8a1` and `f2b4427`, 2 commits ahead of `origin/main`), `cnn_baseline/har_cnn_full.keras` & `har_cnn_embedding_extractor.keras` (present on disk, git-ignored), `Capstone_Phase1_Report_Vishal_updated.docx`, and `Vishal_Basapure_DRIFTY_Phase3_Updated_fixed.pptx`.
- Still external / not in workspace: original synopsis DOCX, the guide's full 13 refinement requests, PES review report no. 17, the 2-page manuscript, and KiCad files.

---

## 1. Executive summary

**Title:** Drift-Triggered, Cost-Gated Quantized Latent Replay for Continual Learning on Memory-Constrained Microcontrollers (DRIFTY).

**Problem.** A tiny wearable that recognises activities loses accuracy when a new person wears it or the sensor sits differently (**drift**: live data stops looking like training data). Retraining on a battery device costs energy and can even make accuracy worse.

**Idea.** Do not retrain on every alarm. A drift detector (DDM) raises a flag, a **severity score** measures how bad it is, and only above a threshold is the **last layer** retrained, using a small memory of old **embeddings** (the 64 numbers the network computes before its final answer) stored in 8 bits.

Analogy: a smoke alarm (DDM), then someone checking how big the fire is (severity), before calling the fire brigade (retraining).

**Proposed contribution.** A severity- and cost-aware gate on quantized latent replay. A feasibility review scored it 62/100, "go with modifications", and called the novelty a new **combination**, not a new algorithm.

**Objectives:** keep accuracy close to always-retraining; use far fewer retrains; keep memory small enough for an ESP32-S3; prove it on real sensor data and measured energy.

### The five things to know first

1. **The laptop pipeline works.** Headline: gate 0.867 vs every-flag 0.864 post-drift accuracy, with 67% fewer retrains (18 subject pairs, 3 seeds).
2. **The stricter 5-fold test does not show an adaptation benefit.** No adaptation scored 0.926, every-flag 0.922, gate (tau 0.15) 0.923. The retrain saving holds; "retraining helps" does not, on average.
3. **The model in use scores 89.21% on UCI HAR test (89.04% INT8), not the 92.5% quoted on slides.**
4. **Hardware is further ahead locally than on GitHub.** `bebf8a1` and `f2b4427` are committed locally (ahead of `origin/main`) with `har_infer.ino`, `HAR_R` refit on `s3`, and `s4` live on-device evaluations (276/336 = 82.1% overall accuracy after `--skip 2`).
5. **Never done on the ESP32:** drift detection, the gate, the replay buffer, head retraining, and adaptation-energy measurement.

**Panel outcome:** the latest panel appreciated the project and encouraged publication.

---

## 2. Local Workspace Verification Addendum (26 Dec 2026)

Verified directly in `c:\Users\VISHAL\OneDrive\Desktop\F_project`:

- **Git state:** `main` is **2 commits ahead** of `origin/main`:
  - `bebf8a1` — `new_board config` (commits `tinyml_har_esp32_package/`, `s3`, `fit_axes_s3.py`, `fetch_takes.py`, `serial_log.py`, etc.)
  - `f2b4427` — `Add report_s4.py for generating performance metrics and confusion matrix` (commits `s4` and `report_s4.py`)
  - Untracked in root: `Capstone_Phase1_Report_Vishal_updated.docx`, `Vishal_Basapure_DRIFTY_Phase3_Updated_fixed.pptx`.
- **Saved Keras models exist locally** (git-ignored via `*.keras`):
  - `cnn_baseline/har_cnn_full.keras` (235 KB, 29 Aug 2026)
  - `cnn_baseline/har_cnn_embedding_extractor.keras` (89.9 KB, 29 Aug 2026)
- **Firmware verified (`tinyml_har_esp32_package/firmware/har_infer/har_infer.ino`):**
  - Soldered board I2C pins: `PIN_SDA = 11`, `PIN_SCL = 12` at 400 kHz.
  - Addresses: MPU6050 `0x68` (50 Hz FIFO, +-4 g, +-500 dps, 21 Hz DLPF), INA219 `0x40` (`R100` = 0.1 ohm shunt, 32 V, PGA /8, 16-sample avg), SSD1306 128x64 OLED `0x3C`.
  - TFLite Micro (`Chirale_TensorFlowLite`): `g_arena` allocated as 40 KiB (`40 * 1024`), dual-core inference task pinned to Core 0.
  - Energy benchmark (`runBenchmark()`): confirms `benchUJ = (benchActMA - benchIdleMA) * inaV * benchInfMs` — i.e., **incremental energy above idle**, not total energy (`benchActMA * inaV * benchInfMs`).
  - Untethered flash take recorder (`LittleFS`, `HAR1` 28-byte header + raw int16 samples + on-device predictions).
- **Refitted `HAR_R` on s3 (`har_dsp_config.h`):**
  - Row 0: `[0.954352352, -0.041483631, 0.295788264]`
  - Row 1: `[-0.200551544, 0.644865231, 0.737514686]`
  - Row 2: `[-0.221338354, -0.763169668, 0.607109044]`
- **Exact Session s4 Confusion Matrix (`hardware/data/s4/confusion_matrix_s4.csv`, `--skip 2`, n = 336 windows across 6 takes):**
  - `WALKING` (n=45): 30 walk, 14 up, 1 down (66.7% recall)
  - `UPSTAIRS` (n=78): 74 up, 4 down (94.9% recall)
  - `DOWNSTAIRS` (n=78): 1 walk, 38 up, 39 down (50.0% recall)
  - `SITTING` (n=45): 45 sit (100.0% recall)
  - `STANDING` (n=45): 1 walk, 1 up, 43 stand (95.6% recall)
  - `LAYING` (n=45): 45 lay (100.0% recall)
  - Overall accuracy (with `--skip 2`): **276 / 336 = 82.1%**. (Note: the 47/80 counts in earlier notes correspond to `--skip 0` before dropping the first 2 transition windows per take.)

---

## 3. Core Rules & Priorities Going Forward

### Operating Rules
1. **Do not rebuild working parts**: CNN, simulation scripts, logger, preprocessing, INT8 model, `har_infer.ino` on-device inference, soldered boards.
2. **Do not casually run `cnn_baseline.py`**: it overwrites `har_cnn_full.keras`, `norm_mean.npy`, and `norm_std.npy`.
3. **`prep.py` safety**: always pass explicit output filenames so `hw_windows.npz` and `axis_map.json` are not overwritten.
4. **Preserve signal contract**: `body_acc_x,y,z, body_gyro_x,y,z, total_acc_x,y,z`, g and rad/s, 50 Hz, window 128, step 64, classes 0..5 (`WALKING, UPSTAIRS, DOWNSTAIRS, SITTING, STANDING, LAYING`).
5. **Separate claim levels strictly**: laptop simulation vs. laptop on real IMU data vs. live on-device ESP32-S3 execution.
6. **Communication style**: plain English, define technical terms clearly with everyday analogies, keep negative results, and give honest, critical scientific feedback rather than reassurance.

### Research Roadmap for Publication
1. **P0 — Protect & Audit:** Back up `.keras` weights + record SHA-256 hashes; check git-tracked files for any Wi-Fi credentials before `git push` to the public repo; inspect the Phase-1 report and Phase-3 updated deck so all numbers align.
2. **P1 — Reconcile Evidence:** Standardize on the verified reference numbers (89.21% FP32 / 89.04% INT8 on official split; 92.7% strict 5-fold); fix the `cv5drift.py` tau-tuning fallback when gain <= 0 (default to no-retrain instead of `tau = 0`); run ADWIN and Page-Hinkley as full gating policies + tau/window sensitivity.
3. **P2 — Core Paper Contributions:**
   - **Controlled orientation / remounting drift** (3D rotations on UCI + planned physical remount angles on the rigid board), comparing: do nothing vs. cheap gravity-based axis recalibration vs. head retraining vs. both.
   - **Label-free drift trigger** (confidence/entropy, class-centroid embedding distance, resting gravity shift) vs. oracle-label DDM, plus a realistic label-acquisition story (e.g., brief guided calibration).
   - **Genuine cost-benefit gate** without lookahead, choosing among `{ignore, recalibrate, retrain}` using measured joules.
   - **On-device adaptation & measured adaptation energy** on ESP32-S3 (porting the `uint8` 64x6 head buffer + Adam/SGD head update + embedding tap in TFLite Micro, and benchmarking total vs. incremental joules via INA219).
4. **P3 — Breadth & Manuscript:** Multi-subject / second placement dataset, walking-vs-stairs improvement, end-to-end live hardware demo, and structured paper rewrite addressing every point of PES review report no. 17.
