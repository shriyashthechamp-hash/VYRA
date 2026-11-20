# VYRA — Project Progress Log & System Status

**Last Updated:** 2026-11-20  
**Project Lead / Engineering:** Senior ML Research Engineer (Antigravity)  
**System Architecture:** Apple Silicon M4 (16 GB Unified Memory), macOS 27.0.1  
**Storage State:** 7.2 GiB free space on `/System/Volumes/Data`  

---

## 1. What We Are Building
**VYRA** is an Acoustic Paralinguistic Intelligence Engine designed to detect and continuously estimate vocal affective states directly from speech audio signals, completely decoupled from lexical transcripts.
The objective is to discern *how* an utterance is spoken (acoustic delivery, prosody, perturbation, spectral dynamics) rather than *what* words are spoken (lexical semantics).

Key Target Outputs:
- Continuous Arousal: [-1.0, +1.0]
- Continuous Valence: [-1.0, +1.0]
- Vocal Affective States: Calm, Stressed, Angry, Evasive, Distressed, Resigned, Cooperative
- Stretch Objective: Commitment credibility estimation (probabilistic uncertainty modeling)
- Deterministic Safety Layer: Automated human-handoff recommendation on acute distress; coercive action suppression

---

## 2. Current Project Architecture
```
VYRA/
├── research/
│   ├── dataset_audits/
│   │   ├── ravdess_audit.md              <- Verified 1,440 WAVs (100% complete)
│   │   ├── crema_d_audit.md              <- Incomplete Git-LFS stubs documented
│   │   ├── msp_podcast_audit.md          <- CLAPv2 spectrogram image schema documented
│   │   ├── dataset_comparison.md         <- 17-point comparative feasibility matrix
│   │   └── continuous_affect_research.md <- Deep audit of MSP-Podcast continuous affect
│   ├── dataset_sources/
│   ├── papers/
│   └── visualizations/                   <- Inspection plots (waveform, mel-spec, F0 contour)
├── datasets/
│   ├── raw/
│   │   ├── ravdess/Audio_Speech_Actors_01-24/ (1,440 files, 566 MB)
│   │   ├── crema_d/ (LFS pointers only, 29 MB)
│   │   └── msp_podcast/hf_cache/ (Arrow shards, 4.8 GB)
│   ├── processed/
│   │   └── ravdess_features.csv          <- 1,440 x 98 acoustic feature matrix
│   └── metadata/
│       ├── dataset_registry.csv
│       ├── ravdess_manifest.csv
│       └── ravdess_manifest.jsonl
├── docs/
│   ├── PROJECT_STATUS.md                 <- (This document)
│   └── NEXT_EXPERIMENT_PLAN.md           <- Resource audit & EXP-03 SSL plan
├── experiments/
│   ├── EXPERIMENT_LOG.md                 <- Master experiment tracker
│   ├── EXP01_VALIDATION.md               <- Full audit and error analysis of EXP-01
│   ├── EXP02_VALIDATION.md               <- Methodological critique & retraction of preliminary metric
│   ├── EXP02_SPEAKER_DISJOINT.md         <- EXP-02-V2 2x2 Factorial Matrix & Findings
│   ├── exp01_predictions.csv             <- Row-level out-of-fold sample predictions
│   ├── exp01_audit_data.json             <- Full confusion matrix & feature importances
│   ├── results_exp01.json                <- Baseline EXP-01 metrics
│   ├── results_exp02_content_invariance.json <- Superseded EXP-02 metrics
│   └── EXP02_V2_RESULTS.json             <- Validated EXP-02-V2 metrics
├── src/
│   ├── data/
│   │   └── build_manifest.py             <- Manifest builder with speaker partitioning
│   ├── audio/
│   │   └── processor.py                  <- Safe audio I/O, resampling, validation, pYIN F0
│   ├── features/
│   │   ├── acoustic_features.py          <- 77 acoustic descriptors (prosody, spectral, MFCCs)
│   │   └── extract_dataset_features.py   <- Parallel feature extraction engine
│   ├── models/
│   │   ├── baseline_experiment.py        <- EXP-01: Speaker-independent classical ML
│   │   ├── audit_and_inspect_exp01.py    <- Audit runner & model behavior inspection
│   │   ├── matched_text_experiment.py    <- EXP-02 preliminary runner
│   │   └── exp02_speaker_disjoint.py     <- EXP-02-V2 strict speaker-disjoint experiment
│   ├── evaluation/
│   │   └── metrics.py                    <- UAR, Macro F1, CCC, Confusion Matrices
│   └── safety/
│       └── rules.py                      <- Deterministic distress interception & safety policies
└── scripts/
    └── inspect_audio.py                  <- End-to-end audio sanity & inspection script
```

---

## 3. Validated Experimental Benchmarks

### EXP-01: Classical Speaker-Independent Baseline (8 Classes, RAVDESS)
- **Methodology:** 5-fold GroupKFold by Actor ID (Zero speaker overlap across folds, scaling strictly within-fold).
- **Random Guess:** 12.5% (0.1250)
- **SVM (RBF Kernel, C=2.0, balanced):**
  - **Accuracy:** **0.4812 ± 0.0408**
  - **Macro F1:** **0.4621 ± 0.0376**
  - **UAR:** **0.4698 ± 0.0392**
- **Acoustic Attribution:** Timbral dynamics (MFCCs + deltas) = 66.2% importance; Pitch (F0) = 12.2%; Spectral slope = 14.7%; RMS Energy = 7.0%.
- **Demographic Breakdown:** Female accuracy = 55.28% | Male accuracy = 40.97%.

### EXP-02-V2: Strict Speaker-Disjoint & Lexically-Disjoint Content Invariance
- **Methodology:** 2×2 Factorial Matrix partitioning 24 actors into Group A (1-12) and Group B (13-24) across Statement 1 ("Kids...") and Statement 2 ("Dogs...").
- **Condition 1 (Within-Speaker, Within-Statement Ceiling):** Acc = **0.6111** | UAR = **0.6042**
- **Condition 2 (Within-Speaker, Cross-Statement - Old EXP-02):** Acc = **0.6417** | UAR = **0.6458**
- **Condition 3 (Cross-Speaker, Within-Statement):** Acc = **0.4417** | UAR = **0.4375**
- **Condition 4 (Cross-Speaker, Cross-Statement - TRUE Content Invariance):** **Acc = 0.4111 ± 0.0257 | UAR = 0.3998 ± 0.0242**
- **True Lexical Retention Ratio:** **93.07%** ($41.11\% / 44.17\%$).
- **Core Finding:** Acoustic features are strongly content-invariant (only 3.06% drop when words change under novel speakers). Speaker variance accounts for over 85% of degradation.

---

## 4. Continuous Affect Audit Summary
- **MSP-Podcast (`CLAPv2`):** Continuous arousal and valence labels are genuinely present (mean ~4.0, range 1-7, normalized versions present).
- **Limitation:** Cached data contains 2D mel-spectrogram PNG images, not 1D raw waveform audio.
- **Integrity Rule:** Ground-truth continuous labels will **NOT** be synthesized from categorical emotion coordinates.

---

## 5. Storage State & Resource Budget
- Current Available Storage: **7.2 GiB**.
- Proposed EXP-03 (`microsoft/wavlm-base-plus` frozen feature extraction) requires **~555 MB** disk draw and **~1.8 GB** RAM.
- Checkpoint downloads are queued pending user approval.
