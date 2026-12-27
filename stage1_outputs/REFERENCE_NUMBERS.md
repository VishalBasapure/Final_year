# DRIFTY — Verified Reference Numbers & Stage 1 Audit Manifest

Generated: 26 December 2026.  
Every number below traces directly to a verified script and file in this workspace. Do not use superseded numbers (`92.5%`, `33.83`, `0.167/0.783`, `94.25%`) in future papers or slides.

---

## 1. Reference Model Checksums & Local Backup

Backed up safely to `backups/reference_model_20261226/`:

| File | Size (bytes) | SHA-256 |
|---|---:|---|
| `cnn_baseline/har_cnn_full.keras` | 234,282 | `B90656C236902B9C34430B45449D7C1917D6A12B407D4ADD3AC2DA26E6EF6DBE` |
| `cnn_baseline/har_cnn_embedding_extractor.keras` | 89,876 | `6FD9A93BA293DA54D0A3C2A489BBD78E7F1927E062E315CA4BDE088679EFB12E` |
| `cnn_baseline/har_cnn_int8.tflite` | 26,736 | `057C65AFCD113D0BF6C4CA8D9C3DB15DEDC28D732652B763638D30BF83BE60A7` |
| `cnn_baseline/norm_mean.npy` | 200 | `D833E1BA5181235FB92C669E16EF90897C7AE7EB8131F78F4A9373D0ADA8D27D` |
| `cnn_baseline/norm_std.npy` | 200 | `93E119EA36D3F8692B91B55226FE2C556150610964CB05C4B8C98606C53AB462` |

**Git safety scan (`8e99eef..HEAD`, commits `bebf8a1` and `f2b4427`):** 0 Wi-Fi SSIDs, passwords, tokens, or secrets found. Safe to `git push origin main` whenever ready.

---

## 2. Official Verified Numbers (Separated by Evidence Level)

### A. Offline / Laptop Model Baselines (UCI HAR)
| Metric | Value | Source |
|---|---|---|
| FP32 1D-CNN (16,326 params), official test split (n=2,947) | **89.21%** | `cnn_baseline/har_cnn_full.keras` (`recheck.py`, `convert_int8.py`) |
| INT8 TFLite model (26,736 B), official test split (n=2,947) | **89.04%** (−0.17 pp, macro-F1 0.890) | `cnn_baseline/har_cnn_int8.tflite` |
| Strict subject-wise 5-fold CV (same 16k CNN) | **92.7% ± 5.5%** (macro-F1 0.929) | `cv5_fold/cv5cnn.py` |
| 1D-CNN ROC-AUC (UCI test / 5-fold) | **0.990 / 0.991 ± 0.008** | `uci_model_comparison.csv` |
| Quantized latent buffer (50/class × 64 × uint8) | **19,200 bytes = 18.75 KiB** | `cv5drift.py` |
| Detector delay on 6 clean pairs (DDM / PH / ADWIN) | **22.2 / 69.3 / 89.3 samples** | `week2_drift_detector_comparison.csv` |

### B. Laptop Drift Simulation — Strict 5-Fold Protocol (150 unseen-subject streams × 3 seeds = 450 runs)
Source: `stage1_outputs/stage1_detector_policies_summary.csv` (rolling baseline, no oracle drift timestamp; still uses oracle labels at update time).

| Policy | Flags | Retrains (mean ± std) | Early Retrains | Post-Drift Acc (mean ± std) | Forgetting |
|---|---:|---:|---:|---:|---:|
| `no_adapt` | 0.00 | 0.00 ± 0.00 | 0.00 | **0.9260 ± 0.0556** | +0.0000 |
| `fixed_schedule` | 0.00 | 5.68 ± 0.22 | 2.27 | 0.9112 ± 0.0607 | −0.0543 |
| `DDM_every_flag` | 2.25 | 2.25 ± 0.81 | 0.84 | 0.9224 ± 0.0549 | −0.0447 |
| `DDM_gate_tau0.10` | 2.15 | 0.84 ± 0.59 | 0.23 | 0.9235 ± 0.0554 | −0.0336 |
| `DDM_gate_tau0.15` | 2.14 | 0.64 ± 0.49 | 0.15 | 0.9232 ± 0.0547 | −0.0284 |
| `DDM_gate_tuned_fixed` | 2.06 | **0.24 ± 0.39** | 0.09 | 0.9201 ± 0.0567 | −0.0095 |
| `ADWIN_every_flag` | 0.86 | 0.86 ± 0.61 | 0.20 | 0.9212 ± 0.0614 | −0.0387 |
| `ADWIN_gate_tau0.10` | 0.86 | 0.56 ± 0.47 | 0.08 | 0.9219 ± 0.0607 | −0.0272 |
| `ADWIN_gate_tau0.15` | 0.86 | 0.55 ± 0.47 | 0.08 | 0.9219 ± 0.0607 | −0.0273 |
| `PH_every_flag` | 2.41 | 2.41 ± 1.61 | 0.73 | 0.9211 ± 0.0620 | −0.0483 |
| `PH_gate_tau0.10` | 2.45 | 1.61 ± 1.20 | 0.46 | 0.9209 ± 0.0642 | −0.0440 |
| `PH_gate_tau0.15` | 2.45 | 1.55 ± 1.17 | 0.46 | 0.9202 ± 0.0648 | −0.0441 |

*Key finding:* Fixing `pick_tau()` stops the broken fallback to `tau=0.0` (folds 2, 3, 5 now select `tau=inf` / skip retraining). Across all three detectors (DDM, ADWIN, Page-Hinkley), gating reduces retrains by 36%–72% vs. `every_flag`, while `no_adapt` still achieves the highest mean accuracy on mild UCI user-to-user drift.

*Earlier optimistic protocol (Week 7, 18 pairs × 3 seeds, oracle pre-drift baseline):* `never` 0.845, `every_flag` 0.864 (2.56 retrains), `gate 0.10` 0.867 (0.85 retrains, −67%). Keep clearly labeled as the earlier simulation.

### C. Laptop Evaluation on Real IMU Data (1 Subject, Session `s2`)
| Model | Accuracy | Macro-F1 | Macro AUC |
|---|---:|---:|---:|
| Frozen UCI CNN (204-window split) | 0.456 | 0.355 | 0.913 |
| Frozen CNN embedding + new LR head | 0.667 | 0.592 | 0.889 |
| RandomForest on own data | 0.667 | 0.592 | 0.946 |

### D. Live On-Device ESP32-S3 Execution (Session `s4`, `har_infer.ino`)
| Metric | Value | Source |
|---|---|---|
| Overall on-device accuracy (`--skip 2`, n=336) | **82.1%** (276/336) | `hardware/data/s4/confusion_matrix_s4.csv` |
| Per-class recall (`--skip 2`) | Lay 100%, Sit 100%, Stand 95.6%, Up 94.9%, Walk 66.7%, Down 50.0% | `confusion_matrix_s4.csv` |
| TFLite Micro tensor arena allocated | 40 KiB (`40,960 B`) | `har_infer.ino` |
| Inference latency (preliminary INA219 bench) | ~44.9 ms | `har_infer.ino` (`runBenchmark()`) |
| Energy per inference (preliminary) | **~7.51–7.60 mJ incremental above idle** (~17.6 mJ total) | `har_infer.ino` line 279 |
| On-device adaptation / retraining energy | **Not yet implemented or measured** | — |

---

## 3. Document Audit Findings (Fix Before Next Submission)

- `Capstone_Phase1_Report_Vishal_updated.docx`:
  - Still contains **`92.5`** (unreproduced accuracy — replace with `89.21%` FP32 / `89.04%` INT8 or `92.7%` 5-fold CV).
  - Still contains **`33.83`** (old DDM delay — replace with `22.2`).
  - Mentions **`7.5`** mJ — clarify that it is *incremental energy above idle*, not total energy.
- `Vishal_Basapure_DRIFTY_Phase3_Updated_fixed.pptx`:
  - Already removed `92.5` and `33.83` and uses `82.1%`.
  - `slide10.xml` says `19.2` KB — clarify `19,200 bytes (18.75 KiB)`.
