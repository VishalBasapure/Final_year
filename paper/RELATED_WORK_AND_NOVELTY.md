# DRIFTY — Verified Related Work, Novelty Comparison & Literature Matrix

Prepared: 1 January 2027.  
All **29 references** below were verified against their published titles, authors, venues, and core findings (including all 4 papers flagged in Review V2). BibTeX entries are in `paper/references.bib`.

---

## 1. Side-by-Side Novelty Comparison Table (Closest Competing Works)

This table directly answers Review V2 Section 3.7 (*"defend novelty with a related-work table showing what each paper lacks"*):

| Work | Label-Free Drift Trigger | Cheap Physics Orientation Fix | On-Device Neural Continual Learning | Cost / Label-Effort Gate (Ignore vs. Fix vs. Retrain) | Commodity MCU Deployment | Measured Adaptation Energy (mJ) | Real Physical Remount Eval |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Yurtman & Barshan (2017)** [Sensors] | No | Yes (transform) | No | No | No (offline) | No | Yes |
| **Pellegrini et al. (2020)** [IROS, Latent Replay] | No | No | Yes (FP32 LR) | No | No (smartphone) | No | No |
| **Ravaglia et al. (2021)** [IEEE JETCAS, QLR] | No | No | Yes (7/8-bit LR) | No | PULP RISC-V | Yes (simulated/VEGA) | No |
| **Ren et al. (2021)** [IJCNN, TinyOL] | No | No | Yes (online head) | No | Yes (MCU) | No | No |
| **Lin et al. (2022)** [NeurIPS, <256KB] | No | No | Yes (sparse update) | No | Yes (STM32) | Latency/RAM | No |
| **Wang et al. (2021)** [ICLR, Tent] | Unsupervised | No | Yes (BN entropy) | No | No (GPU) | No | No |
| **Kang et al. (2025)** [arXiv:2508.15413] | No (manual few-shot) | No | Yes (head update) | No | Yes (GAP9 MCU) | Yes | No (user shift) |
| **Azghan et al. (2026)** [arXiv:2603.10046] | No | No | Yes (channel gating) | No* | No (IoT sim) | No | No (user shift) |
| **Li et al. (2026)** [arXiv:2604.25435, PI-TTA] | Unsupervised | Yes (gravity loss) | Yes (TTA backprop) | No | Mobile (not MCU) | No | Sim/mobile |
| **DRIFTY (Ours, 2027)** | **Yes (1.5 KiB centroid dist)** | **Yes (3-win walking Rodrigues + rollback)** | **Yes (19 KiB uint8 QLR + C++ Adam)** | **Yes (train-fitted 2-feature gate, Ignore / Un-Tilt / QLR)** | **Yes (ESP32-S3, 40.6 KiB RAM)** | **Yes (INA219 untethered battery)** | **Yes (rigid belt 0 deg vs 83 deg tilt)** |

*\*Note: Azghan et al. (2026) use "gating" to mean channel-wise feature modulation inside the network to curb forgetting, whereas DRIFTY uses gating to decide **whether** adaptation is worth its compute energy and user labeling cost.*

### Defensible Novelty Statement (Honest & Reviewer-Proof)
DRIFTY does not claim to invent Rodrigues rotation, reservoir replay, or nearest-centroid OOD scoring in isolation. Its **novel contribution** is:
1. **An empirical finding on adaptation utility:** Under strict subject-wise cross-validation on UCI HAR, mild cross-user drift does not benefit from retraining (`no_adapt` 92.6% beats DDM/ADWIN/PH), whereas physical orientation shift collapses accuracy (`84.4% -> 30.2%` on real rigid-belt hardware) — showing *when* adaptation is actually worth its cost.
2. **A unified, label-free 3-action hierarchy on a commodity MCU:** Combining a `1.5 KiB` nearest-centroid trigger (avoiding softmax entropy's OOD overconfidence), a walking-magnitude-guarded `0`-label Rodrigues orientation fix with automatic rollback, and a train-fitted cost-benefit escalation to `uint8` Quantized Latent Replay (`19.04 KiB` buffer, C++ Adam matching Python to `3.34e-6`).
3. **Untethered silicon characterization:** Measuring full-path adaptation energy on battery-powered ESP32-S3 hardware via INA219 (`7.66 mJ` above-idle full gravity check vs. `68.31 mJ` above-idle QLR retrain, `40.64 KiB` reserved DRIFTY RAM) alongside real rigid-belt physical remount validation.

---

## 2. Draft Related Work Section (Ready for IEEE Conference Paper)

### A. TinyML Human Activity Recognition & On-Device Continual Learning
Wearable HAR using inertial measurement units (IMUs) is classically benchmarked on waist-mounted smartphone datasets such as UCI HAR [Anguita et al., 2013], multi-sensor benchmarks like PAMAP2 [Reiss & Stricker, 2012], and multi-placement corpora like REALWORLD [Sztyler & Stuckenschmidt, 2016]. Deploying deep models onto microcontroller-class hardware relies on integer-only quantization [Jacob et al., 2018], static-arena runtimes such as TensorFlow Lite Micro [David et al., 2021], and standardized efficiency benchmarks [Banbury et al., 2021].

Because static models degrade after deployment, recent work pushes continual and incremental learning directly onto MCUs. Disabato & Roveri [2020], TinyOL [Ren et al., 2021], and Train++ [Sudharsan et al., 2021] update lightweight classifiers incrementally on commodity MCUs, while Lin et al. [2022] and PULP-TrainLib [Nadalini et al., 2022] enable sparse or parallelized backpropagation under 256 KB SRAM. To prevent catastrophic forgetting without storing raw inputs, Pellegrini et al. [2020] introduced Latent Replay (rehearsing intermediate activations with frozen lower layers), which Ravaglia et al. [2021] quantized to 7/8-bit activations on PULP RISC-V platforms, and Jha et al. [2021] benchmarked continual learning systematically for sensor-based HAR. Most recently, Kang et al. [2025] demonstrated few-shot head personalization on the GAP9 MCU for user-induced drift, and Azghan et al. [2026] proposed channel-wise gated modulation of frozen HAR features to bound forgetting. However, **all of these methods assume adaptation should run whenever new labeled data arrive** — none include a label-free trigger or an explicit cost-benefit gate deciding whether adaptation is worth its compute energy and user labeling burden.

### B. Sensor Orientation Drift & Test-Time Adaptation (TTA)
Kunze & Lukowicz [2014] showed that real-world wearable accuracy suffers heavily from placement displacement and arbitrary rotation. Classical remedies derive orientation-invariant geometric features or coordinate transforms [Yurtman & Barshan, 2017]. More recently, source-free Test-Time Adaptation methods such as Tent [Wang et al., 2021] update normalization statistics by minimizing prediction entropy, yet neural networks are notoriously overconfident on out-of-distribution inputs [Guo et al., 2017], causing entropy-driven adaptation to collapse on temporally correlated IMU streams. PI-TTA [2026] addresses this on mobile devices by adding gravity-consistency, temporal-continuity, and spectral-stability constraints to online TTA updates. Unlike PI-TTA—which performs continuous mobile-class backpropagation—DRIFTY separates **physical axis recovery** (a deterministic, walking-guarded 3x3 Rodrigues alignment with automatic rollback, requiring zero labels and `7.66 mJ` above idle on ESP32-S3) from **neural head retraining**, escalating to QLR only when geometric realignment fails to restore embedding alignment.

### C. Concept Drift Detection (Supervised vs. Label-Free)
Classical data-stream drift detectors such as CUSUM / Page-Hinkley [Page, 1954], DDM [Gama et al., 2004], EDDM [Baena-Garcia et al., 2006], and ADWIN [Bifet & Gavalda, 2007]—reviewed in Lu et al. [2019] and implemented in River [Montiel et al., 2021]—assume immediate ground-truth labels to monitor online error rates. In wearable HAR, continuous ground-truth labels are unavailable post-deployment. Unsupervised drift detection surveys [Gemaque et al., 2020] and deep out-of-distribution detection methods [Lee et al., 2018] instead monitor latent feature distances to class prototypes. Building on this principle, DRIFTY stores 6 class centroids (`1.5 KiB` RAM) and monitors a 30-window rolling nearest-centroid distance, avoiding false alarms on normal posture transitions (e.g., walking to lying) while catching severe physical remounts without labels—and updating centroids in RAM after adaptation to prevent alarm loops.

---

## 3. Verified Reference Inventory (29 Papers)

| # | Citation Key | Authors & Year | Venue | Role in Paper |
|---:|---|---|---|---|
| 1 | `anguita2013uci` | Anguita et al., 2013 | ESANN | Primary public benchmark (UCI HAR, 30 subjects) |
| 2 | `reiss2012pamap2` | Reiss & Stricker, 2012 | IEEE ISWC | Multi-IMU HAR benchmark context |
| 3 | `sztyler2016realworld` | Sztyler & Stuckenschmidt, 2016 | IEEE PerCom | Multi-placement HAR benchmark context |
| 4 | `jacob2018quantization` | Jacob et al., 2018 | IEEE/CVF CVPR | Full INT8 integer-only quantization |
| 5 | `david2021tflm` | David et al., 2021 | MLSys | TensorFlow Lite Micro runtime used on ESP32-S3 |
| 6 | `banbury2021mlperftiny` | Banbury et al., 2021 | NeurIPS D&B | TinyML accuracy/latency/energy benchmark standard |
| 7 | `pellegrini2020latent` | Pellegrini et al., 2020 | IEEE/RSJ IROS | Original Latent Replay algorithm |
| 8 | `ravaglia2021qlr` | Ravaglia et al., 2021 | IEEE JETCAS | Quantized Latent Replay on TinyML/PULP |
| 9 | `ren2021tinyol` | Ren, Anicic & Runkler, 2021 | IEEE IJCNN | Online last-layer learning on MCUs (TinyOL) |
| 10 | `disabato2020incremental` | Disabato & Roveri, 2020 | ACM AIChallengeIoT | Incremental on-device TinyML adaptation |
| 11 | `sudharsan2021trainpp` | Sudharsan et al., 2021 | arXiv / IoT | Train++ on commodity MCUs (ESP32/STM32) |
| 12 | `lin2022ondevice` | Lin et al., 2022 | NeurIPS | On-device MCU training under 256 KB SRAM |
| 13 | `nadalini2022pulptrainlib` | Nadalini et al., 2022 | IEEE/PULP | PULP-TrainLib optimized MCU backpropagation |
| 14 | `jha2021continual` | Jha et al., 2021 | Information Sciences | Continual learning empirical benchmark for HAR |
| 15 | `kang2025fewshot` | Kang et al., 2025 | arXiv:2508.15413 | Few-shot on-device HAR on GAP9 MCU (Review V2) |
| 16 | `azghan2026gated` | Azghan et al., 2026 | arXiv:2603.10046 | Channel-wise gated continual HAR (Review V2) |
| 17 | `kunze2014placement` | Kunze & Lukowicz, 2014 | IEEE Pervasive Comput. | Taxonomy of sensor placement & orientation shifts |
| 18 | `yurtman2017orientation` | Yurtman & Barshan, 2017 | Sensors (MDPI) | Orientation-invariant wearable HAR (Review V2) |
| 19 | `wang2021tent` | Wang et al., 2021 | ICLR | Entropy-minimization TTA baseline (Tent) |
| 20 | `pitta2026` | Li et al., 2026 | arXiv:2604.25435 | Physics-informed mobile HAR TTA (Review V2) |
| 21 | `page1954cusum` | Page, 1954 | Biometrika | CUSUM / Page-Hinkley sequential change detection |
| 22 | `vitter1985reservoir` | Vitter, 1985 | ACM TOMS | Reservoir sampling used in uint8 replay buffer |
| 23 | `gama2004ddm` | Gama et al., 2004 | SBIA (Springer) | Drift Detection Method (DDM) baseline |
| 24 | `baenagarcia2006eddm` | Baena-Garcia et al., 2006 | KDDS Workshop | Early Drift Detection Method (EDDM) |
| 25 | `bifet2007adwin` | Bifet & Gavalda, 2007 | SIAM SDM | ADWIN adaptive-window drift detector baseline |
| 26 | `kingma2015adam` | Kingma & Ba, 2015 | ICLR | Adam optimizer implemented in C++ on ESP32-S3 |
| 27 | `guo2017calibration` | Guo et al., 2017 | ICML | Explains why softmax entropy fails on OOD tilt |
| 28 | `lee2018ood` | Lee et al., 2018 | NeurIPS | Embedding-space class-centroid OOD detection |
| 29 | `lu2019drift` / `gemaque2020unsupervised` / `montiel2021river` | Lu et al. (2019), Gemaque et al. (2020), Montiel et al. (2021) | IEEE TKDE / WIREs DMKD / JMLR | Drift review, unsupervised drift taxonomy, River library |
