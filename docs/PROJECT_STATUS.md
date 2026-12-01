# VYRA — Project Progress Log & System Status

**Last Updated:** 2026-11-21  
**Project Lead / Engineering:** Senior ML Research Engineer (Antigravity)  
**System Architecture:** Apple Silicon M4 (16 GB Unified Memory), macOS 27.0.1  
**Storage State:** ~15.6 GiB free space on `/System/Volumes/Data`  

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
│   │   ├── ravdess_audit.md                  <- Verified 1,440 WAVs (100% complete)
│   │   ├── crema_d_audit.md                  <- Incomplete Git-LFS stubs documented
│   │   ├── msp_podcast_audit.md              <- CLAPv2 spectrogram image schema documented
│   │   ├── dataset_comparison.md             <- 17-point comparative feasibility matrix
│   │   └── continuous_affect_research.md     <- Deep audit of MSP-Podcast continuous affect
│   ├── dataset_sources/
│   ├── papers/
│   └── visualizations/                       <- Inspection plots (waveform, mel-spec, F0 contour)
├── datasets/
│   ├── raw/
│   │   ├── ravdess/Audio_Speech_Actors_01-24/ (1,440 files, 566 MB)
│   │   ├── crema_d/ (LFS pointers only, 29 MB)
│   │   └── msp_podcast/hf_cache/ (Arrow shards, 4.8 GB)
│   ├── processed/
│   │   ├── ravdess_features.csv              <- 1,440 x 98 acoustic feature matrix
│   │   └── wavlm_embeddings/                 <- WavLM Base Plus frozen embeddings
│   │       ├── mean_embeddings.npy           <- (1,440, 768) float32 (4.4 MB)
│   │       ├── std_embeddings.npy            <- (1,440, 768) float32 (4.4 MB)
│   │       ├── concat_embeddings.npy         <- (1,440, 1536) float32 (8.8 MB)
│   │       └── embedding_manifest.csv        <- Manifest mapping 1,440 clips
│   └── metadata/
│       ├── dataset_registry.csv
│       ├── ravdess_manifest.csv
│       └── ravdess_manifest.jsonl
├── docs/
│   ├── PROJECT_STATUS.md                     <- (This document)
│   └── NEXT_EXPERIMENT_PLAN.md               <- Resource audit & EXP-03/EXP-04 plan
├── experiments/
│   ├── EXPERIMENT_LOG.md                     <- Master experiment tracker
│   ├── EXP01_VALIDATION.md                   <- Full audit and error analysis of EXP-01
│   ├── EXP02_VALIDATION.md                   <- Methodological critique & metric retraction
│   ├── EXP02_SPEAKER_DISJOINT.md             <- EXP-02-V2 2x2 Factorial Matrix & Findings
│   ├── EXP03_WAVLM_REPORT.md                 <- EXP-03 comprehensive benchmark report
│   ├── EXP03_WAVLM_LOG.md                    <- Execution and latency logs for EXP-03
│   ├── EXP03_WAVLM_RESULTS.json              <- Full machine-readable metrics for EXP-03
│   ├── EXP03_WAVLM_CONFUSION_MATRIX.png      <- Confusion matrix visualization
│   ├── exp01_predictions.csv                 <- Row-level out-of-fold sample predictions
│   ├── exp01_audit_data.json                 <- Full confusion matrix & feature importances
│   ├── results_exp01.json                    <- Baseline EXP-01 metrics
│   └── EXP02_V2_RESULTS.json                 <- Validated EXP-02-V2 metrics
├── src/
│   ├── data/
│   │   └── build_manifest.py                 <- Manifest builder with speaker partitioning
│   ├── audio/
│   │   └── processor.py                      <- Safe audio I/O, resampling, validation, pYIN F0
│   ├── features/
│   │   ├── acoustic_features.py              <- 77 acoustic descriptors (prosody, spectral, MFCCs)
│   │   ├── extract_dataset_features.py       <- Parallel feature extraction engine
│   │   └── wavlm_extractor.py                <- Frozen WavLM unpadded embedding extractor
│   ├── models/
│   │   ├── baseline_experiment.py            <- EXP-01: Speaker-independent classical ML
│   │   ├── audit_and_inspect_exp01.py        <- Audit runner & model behavior inspection
│   │   ├── exp02_speaker_disjoint.py         <- EXP-02-V2 strict speaker-disjoint experiment
│   │   └── exp03_wavlm.py                    <- EXP-03 WavLM benchmark runner
│   ├── evaluation/
│   │   └── metrics.py                        <- UAR, Macro F1, CCC, Confusion Matrices
│   └── safety/
│       └── rules.py                          <- Deterministic distress interception & safety policies
├── tests/
│   └── test_wavlm_extractor.py               <- Unit test suite for WavLM extractor
└── scripts/
    └── inspect_audio.py                      <- End-to-end audio sanity & inspection script
```

---

## 3. Validated Experimental Benchmarks

| Milestone / Model | Test Accuracy | Macro F1 | UAR | Content Invariance (C4 Acc) | Gender Disparity |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Random Guess Baseline** | 12.5% | 12.5% | 12.5% | 12.5% | 0.0% |
| **EXP-01: Handcrafted SVM Baseline (77d)** | 48.12 ± 4.08% | 46.21 ± 3.76% | 46.98 ± 3.92% | 41.11 ± 2.57% | 14.31% (55.3% vs 41.0%) |
| **EXP-03: WavLM Base Plus SVM (RBF, 1536d)** | 57.77 ± 2.85% | 56.21 ± 2.73% | 57.48 ± 2.87% | **43.06 ± 1.90%** | 8.75% (62.1% vs 53.3%) |
| **EXP-03: WavLM Base Plus LogReg (1536d)** | **65.60 ± 3.01%** | **64.80 ± 3.14%** | **65.74 ± 3.71%** | — | — |
| **EXP-04: Hybrid Concat + Prosody (1540d, LogReg)** | **66.03 ± 3.53%** | **65.26 ± 3.32%** | **66.06 ± 4.38%** | **46.73 ± 1.98%** | — |
| **EXP-05: WavLM Layer 5 (Peak Intermediate, Concat)**| **77.20 ± 3.93%** | **76.60 ± 4.12%** | **76.84 ± 4.42%** | — | — |
| **EXP-05: Unbiased Nested CV Layer Selection** | **76.32%** | **75.78%** | **76.43%** | — | — |
| **EXP-05: Layer 6 with 4 Temporal Segments (3072d)** | **77.05%** | **76.27%** | **76.89%** | — | — |
| **EXP-06D: Independent OOD Validation Audit** | — | — | — | **Proto A: 92.22% Acc | Proto B: 95.62%** (Historical 92.92% downgraded) | — |
| **EXP-06E: Robust Acoustic Input & OOD Intelligence** | **76.96% (at 93.1% cov)** | **76.78% UAR** | **76.78%** | **Cosine In-Domain: 93.13% | Noise FA: 0.00% | FRR: 1.32%** | No gender gap (93.2% vs 93.1%) |

**Core Scientific Findings:**
1. **Pretrained Speech SSL Leap:** Frozen WavLM Base Plus embeddings with a simple regularized linear probe achieve **65.60% accuracy (65.74% UAR)** on unseen speakers, an absolute gain of **+18.76 percentage points UAR** over the handcrafted acoustic baseline.
2. **Intermediate Layer Paralinguistic Dominance (EXP-05):** In systematic probing across all 13 WavLM layers, intermediate layers (Layers 4–7) radically outperform the final task-agnostic layer (Layer 12). Peak Layer 5 reaches **76.84% UAR** (+11.10% over Layer 12), and unbiased nested cross-validation yields **76.43% UAR** (+10.69% over Layer 12). The upper layers discard acoustic and paralinguistic nuance in favor of invariant phonetic representations.
3. **Targeted Boundary Separation:** Layer 5 reduces low-arousal Sad vs. Calm confusions by 18.5% (from 54 to 44 errors) and reduces high-arousal Angry vs. Disgust confusions by 47.4% (from 19 to 10 errors).
4. **Temporal Trajectory Dynamics:** Segmented pooling ($K=4$) increases Layer 6 UAR to **76.89%**, demonstrating that temporal affect trajectories (attack, peak vocal exertion, decay) carry discriminative paralinguistic cues lost during global time averaging.
5. **Telephony Robustness Across 5 Folds:** Layer 6 maintains **75.14% UAR** under 8 kHz narrow-band downsampling (zero degradation vs. clean 75.16%) and **71.27% UAR** under 300–3,400 Hz telephone bandpass filtering, vastly exceeding Layer 12 (60.66% UAR).
6. **Deployment Pipeline Operational:** Created offline inference script `scripts/predict_audio.py` capable of analyzing arbitrary audio recordings with full latency tracking, distribution checks, and uncertainty estimation.
