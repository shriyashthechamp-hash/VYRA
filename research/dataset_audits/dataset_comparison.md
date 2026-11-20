# Dataset Comparison & Research Feasibility Matrix

**Audit Date:** November 2026  
**Project:** VYRA (Acoustic Paralinguistic Intelligence)  

---

## 1. Comprehensive 17-Point Audit Matrix

| Audit Criterion | Dataset A: RAVDESS | Dataset B: CREMA-D | Dataset C: MSP-Podcast (`CLAPv2`) |
| :--- | :--- | :--- | :--- |
| **1. Local Directory Exists** | Yes (`datasets/raw/ravdess/Audio_Speech_Actors_01-24`) | Yes (`datasets/raw/crema_d/`) | Yes (`datasets/raw/msp_podcast/hf_cache`) |
| **2. Original Files Present** | Yes (1,440 WAV files) | No (Git LFS text pointers only) | Yes (Parquet/Arrow cache shards) |
| **3. Dataset Completeness** | **100% Complete** | **0% Audio Loaded** (LFS unpulled) | Complete for CLAP schema (Images) |
| **4. Number of Audio Files** | 1,440 actual WAV files | 7,442 expected / 0 actual audio | 0 raw audio (108,007 PNG spectrograms) |
| **5. Total Local Disk Size** | 566 MB | 29 MB (metadata & stubs) | 4.8 GB (Arrow cache) |
| **6. Audio Formats** | WAV (16-bit PCM, mono) | Target: WAV (Currently ASCII text) | PNG Images (Mel-spectrograms) |
| **7. Sampling Rates** | 48,000 Hz | Target: 16,000 Hz (per spec) | Pre-rendered to 2D image |
| **8. Number of Speakers** | 24 (12 Male, 12 Female) | 91 (48 Male, 43 Female) in metadata | Unspecified in CLAP schema |
| **9. Speaker Identifiers** | Yes (`Actor_01` to `Actor_24`) | Yes (in `VideoDemographics.csv`) | None in schema |
| **10. Emotion Labels** | 8 categories (Neutral, Calm, Happy, Sad, Angry, Fearful, Disgust, Surprised) | 6 categories (Anger, Disgust, Fear, Happy, Neutral, Sad) | Integer `label` index (0..N) |
| **11. Continuous Arousal/Valence** | Categorical mapping only | Intensity levels (LO, MD, HI) | Continuous `arousal`, `valence`, and norm values |
| **12. Annotation Format** | Structured 7-part filename code | CSV ratings & crowdsourced votes | Hugging Face Arrow table columns |
| **13. Transcript Availability** | 2 fixed matched statements | 12 fixed sentences in metadata | None in schema |
| **14. Recording Conditions** | Studio sound booth (pristine) | Studio / laboratory with noise control | Real naturalistic podcast audio |
| **15. Licence & Access Limitations** | CC BY-NC-SA 4.0 (Open academic) | Open Access (Cheyney Univ) via LFS | UTD-MSP Lab license for raw audio |
| **16. Potential Data Leakage Risks** | Speaker leakage if randomly split; recording room uniformity | Speaker/actor overlap across clips | Unknown speaker partitions in CLAP cache |
| **17. Immediate Pipeline Suitability** | **IMMEDIATELY READY** (Foundational) | **HALTED** (Requires Git-LFS & storage) | **AUXILIARY ONLY** (Spectrogram images only) |

---

## 2. Experimental Implications for VYRA

### 1. Foundational Audio Pipeline Focus: RAVDESS
- **Immediate action:** RAVDESS is the only verified, complete, raw-audio dataset immediately present on the filesystem.
- It is ideally suited for:
  - Acoustic feature extraction testing (F0, RMS, spectral roll-off, MFCCs, formants).
  - Speaker-independent 5-fold cross-validation (grouping by Actor ID, ensuring no speaker appears in both train and validation folds).
  - The core **Matched-Text / Content-Invariance** experiment: comparing acoustic feature distributions and classifier behavior when statement 01 ("Kids are talking by the door") vs statement 02 ("Dogs are sitting by the door") are delivered across Calm, Neutral, Angry, Fearful, and Sad affective states.

### 2. CREMA-D Status & Path Forward
- CREMA-D would offer 91 speakers and 12 sentences, providing higher acoustic diversity.
- **However:** Git-LFS is missing, and downloading the full repository would strain the remaining 7.9 GiB disk capacity.
- **Decision:** Halt CREMA-D modeling until Phase 1 baseline on RAVDESS is established and disk allocation is reviewed.

### 3. MSP-Podcast Status & Path Forward
- MSP-Podcast contains real naturalistic emotional speech and continuous arousal/valence, but the cached `CLAPv2` version contains precomputed spectrogram images instead of raw 1D waveforms.
- **Decision:** Use this dataset solely for distribution benchmarking and continuous affect calibration studies, while avoiding raw audio processing pipelines on it.
