# VYRA — Project Progress Log & System Status

**Last Updated:** 2026-11-20  
**Project Lead / Engineering:** Senior ML Research Engineer (Antigravity)  
**System Architecture:** Apple Silicon M4 (16 GB Unified Memory), macOS 27.0.1  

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
│   │   ├── ravdess_audit.md       <- Verified 1,440 WAVs (100% complete)
│   │   ├── crema_d_audit.md       <- Incomplete Git-LFS stubs documented
│   │   ├── msp_podcast_audit.md   <- CLAPv2 spectrogram image schema documented
│   │   └── dataset_comparison.md  <- 17-point comparative feasibility matrix
│   ├── dataset_sources/
│   ├── papers/
│   └── visualizations/            <- Inspection plots (waveform, mel-spec, F0 contour)
├── datasets/
│   ├── raw/
│   │   ├── ravdess/Audio_Speech_Actors_01-24/ (1,440 files, 566 MB)
│   │   ├── crema_d/ (LFS pointers only, 29 MB)
│   │   └── msp_podcast/hf_cache/ (Arrow shards, 4.8 GB)
│   ├── processed/
│   │   └── ravdess_features.csv   <- 1,440 x 98 acoustic feature matrix
│   └── metadata/
│       ├── dataset_registry.csv
│       ├── ravdess_manifest.csv
│       └── ravdess_manifest.jsonl
├── docs/
│   └── PROJECT_STATUS.md          <- (This document)
├── experiments/
│   ├── EXPERIMENT_LOG.md          <- Detailed log of all runs
│   ├── results_exp01.json         <- Speaker-Independent 5-fold CV metrics
│   └── results_exp02_content_invariance.json <- Matched-text cross-statement results
├── src/
│   ├── data/
│   │   └── build_manifest.py      <- Manifest builder with speaker partitioning
│   ├── audio/
│   │   └── processor.py           <- Safe audio I/O, resampling, validation, pYIN F0
│   ├── features/
│   │   ├── acoustic_features.py   <- 77 acoustic descriptors (prosody, spectral, MFCCs)
│   │   └── extract_dataset_features.py <- Parallel feature extraction engine
│   ├── models/
│   │   ├── baseline_experiment.py <- EXP-01: Speaker-independent classical ML
│   │   └── matched_text_experiment.py <- EXP-02: Content-invariance cross-statement test
│   ├── evaluation/
│   │   └── metrics.py             <- UAR, Macro F1, CCC, Confusion Matrices
│   └── safety/
│       └── rules.py               <- Deterministic distress interception & safety policies
└── scripts/
    └── inspect_audio.py           <- End-to-end audio sanity & inspection script
```

---

## 3. Dataset Audit Status

| Dataset | Files Present | Audio Format | Completeness Status | Action / Decision |
| :--- | :--- | :--- | :--- | :--- |
| **RAVDESS** | 1,440 / 1,440 | 16-bit PCM WAV (48 kHz mono) | **100% COMPLETE & VERIFIED** | **Foundational baseline dataset.** |
| **CREMA-D** | 0 / 7,442 (audio) | Git LFS pointer stubs | **INCOMPLETE (LFS UNPULLED)** | **Halted.** Missing `git-lfs`, requires ~750 MB disk space. |
| **MSP-Podcast** | 108,007 records | PNG Mel-Spectrogram Images | **AUXILIARY (NO RAW AUDIO)** | **Isolated.** Kept for dimensional distribution reference only. |

---

## 4. Environment & Dependencies

- **Hardware:** Apple M4, 16 GB Unified RAM
- **Storage:** ~7.8 GiB free space on `/System/Volumes/Data` (Strict disk budgeting enforced)
- **Virtual Environment:** Dedicated isolated `.venv` at project root using Python 3.12.14
- **Core Libraries Installed:**
  - `numpy==2.5.5`
  - `scipy==1.18.1`
  - `soundfile==0.14.0`
  - `librosa==1.0.1`
  - `pandas==3.1.1`
  - `scikit-learn==1.9.1`
  - `matplotlib==3.11.2`
  - `numba==0.68.1`
  - `pillow==13.0.0`
- **External Binaries:** FFmpeg 9.0.2 (`/opt/homebrew/bin/ffmpeg`)

---

## 5. Completed Milestones & Experimental Evidence

- [x] **Phase 0:** Complete system, hardware, toolchain, and storage audit.
- [x] **Phase 1:** Comprehensive 17-point audit across RAVDESS, CREMA-D, and MSP-Podcast.
- [x] **Phase 2:** Established `dataset_registry.csv`, `.gitignore`, and detailed markdown audit reports.
- [x] **Phase 3:** Built standardized audio processing pipeline (`src/audio/processor.py`) & validation script (`scripts/inspect_audio.py`).
- [x] **Phase 4:** Implemented 77-dimensional acoustic feature extraction pipeline (`src/features/acoustic_features.py`) and processed all 1,440 RAVDESS files (0 failures).
- [x] **Phase 5 & 6 (EXP-01):** Executed 5-Fold Speaker-Independent Cross-Validation on RAVDESS 8-class emotion classification:
  - **SVM (RBF): Accuracy = 0.4812 ± 0.0408 | Macro F1 = 0.4621 ± 0.0376 | UAR = 0.4698 ± 0.0392** (Nearly 4x random guess baseline of 0.1250).
- [x] **Phase 7 (EXP-02):** Executed Matched-Text Content-Invariance validation:
  - Cross-Statement Generalization Accuracy = **0.6077** (UAR = 0.6016)
  - Lexical Retention Ratio = **131.48%**
  - Confirmed: Acoustic feature representations preserve affective discrimination without relying on lexical tokens.
- [x] **Phase 12:** Implemented deterministic safety policy engine (`src/safety/rules.py`) with hard distress overrides and uncertainty gating.

---

## 6. Current Limitations & Known Constraints

1. **Host Disk Space:** Available storage is 7.8 GiB. Avoid multi-gigabyte checkpoints or uncompressed audio duplicates.
2. **Raw Audio Availability:** Only RAVDESS is currently ready for raw audio time-domain feature extraction. CREMA-D requires `git-lfs pull` (blocked by storage/tooling). MSP-Podcast in `CLAPv2` lacks 1D waveforms.
3. **Acted Affect:** RAVDESS features professional actors reading two fixed sentences; while ideal for testing content-invariance, it represents posed rather than spontaneous affect.

---

## 7. Next Recommended Actions

1. **Phase 8:** Dimensional Affect Mapping & Calibration (examine whether pseudo-continuous arousal/valence anchors derived from discrete affect quadrants can benchmark regression heads).
2. **Phase 9:** Pretrained Self-Supervised Speech Representation (Wav2Vec 2.0 / HuBERT / WavLM) comparative evaluation:
   - Profile memory and latency on Apple Silicon M4.
   - Extract embeddings from a lightweight frozen checkpoint (e.g. `wav2vec2-base` or `wavlm-base`).
   - Compare linear probe classification against our handcrafted acoustic baseline.
