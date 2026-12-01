# VYRA EXP-07B.1 — Forensic Data Architecture Audit: Validation Summary

**Audit Identifier:** VYRA-EXP-07B.1-FORENSIC-AUDIT  
**Date:** 2026-11-30  
**Auditor Role:** Senior ML Research Engineer, Dataset Forensics Auditor & Reproducibility Reviewer  
**Audit Scope:** Repository baseline, CREMA-D recovery integrity, unified data schema, MSP adapter assumptions, historical leakage, safety validity, storage planning.  
**Gate Verdict:** **BLOCKED** (Critical schema bugs, storage discrepancies, and label contradictions must be resolved before proceeding to EXP-07C).

---

## 1. What Was Verified (Confirmed & Passing)

1. **CREMA-D Physical File Integrity:**
   - All **7,442 WAV files** are present in `datasets/raw/crema_d/AudioWAV/` (592.1 MB).
   - All 7,442 original Git LFS text pointer stubs are safely preserved in `datasets/raw/crema_d/AudioWAV_lfs_stubs_backup/`.
   - Zero Git LFS pointer stubs remain in the active audio directory.
   - Independent cryptographic audit of 50 randomly sampled active WAV files confirmed **50/50 exact bit-level matches** against the Git LFS OIDs stored in the backup stubs.
   - 100.0% of active WAV files are valid RIFF/WAVE PCM 16-bit Mono at 16,000 Hz with non-zero duration ($1.268\text{s} - 5.005\text{s}$).

2. **EXP-06F Production Baseline Preservation:**
   - `models/ood_metadata.json` is **100% byte-identical** to `experiments/EXP06F/integration_config.json`.
   - `src/server/app.py`, `src/features/ood_detector.py`, and `models/` were completely untouched during EXP-07A, EXP-07B, and this audit.
   - The full repository regression test suite (`python -m unittest discover tests`) passed with **24/24 tests passing (100.0%)** and 0 regressions.

3. **EXP-07B Schema Unit Tests:**
   - All 6 unit tests in `experiments/EXP07/EXP07B/tests/test_dataset_adapters.py` passed cleanly (100.0% pass rate in 0.006s).

---

## 2. What Failed & What Was Not Verified

1. **MSP Adapter Scale Crash (Finding F-07):**
   - In `src/data/adapters/msp_conversation.py` (lines 29–33), `validate_vad_range` enforces a strict range of $[-1.0, 1.0]$.
   - Official UT Dallas MSP affective corpora (MSP-Podcast and MSP-Conversation) employ a **7-point Likert scale ($[1.0, 7.0]$)** for raw human ratings.
   - **Result:** Ingesting raw MSP-Conversation data will fail with a `ValueError` on 100% of rows.

2. **Unreconciled Storage Sizing Discrepancy (Finding F-12):**
   - EXP-07A reported MSP-Conversation as **77.5 hours / ~4.6 GB**.
   - EXP-07B reported MSP-Conversation as **~15.2 hours / 23–35 GB**.
   - Neither estimate cited an authoritative distribution manifest from UT Dallas. With local available disk at ~4.5 GiB, downloading an unverified 23–35 GB archive would immediately trigger an out-of-disk kernel panic (`ENOSPC`).

3. **CREMA-D Official Duplicate Conflict (Finding F-02):**
   - Independent SHA-256 analysis revealed **3 exact duplicate audio pairs** in the official CREMA-D corpus sharing identical audio but assigned conflicting emotion labels:
     - `1006_TIE_HAP_XX.wav` and `1006_TIE_NEU_XX.wav` (SHA: `776a8c973fd0...`)
     - `1013_WSI_DIS_XX.wav` and `1013_WSI_SAD_XX.wav` (SHA: `c9b6d56f9775...`)
     - `1017_IWW_ANG_XX.wav` and `1017_IWW_FEA_XX.wav` (SHA: `0de0a7bfcfa6...`)
   - The official backup stubs confirm this is an upstream artifact of CREMA-D. Training or evaluating models on these duplicates without filtering creates severe label noise.

4. **CREMA-D Perceptual Crowd Consensus Ignored (Finding F-03):**
   - `CremaDAdapter` extracts the intended actor prompt code from filenames (`meta["emotion_code"]`), ignoring the rich human crowd perception ratings in `datasets/raw/crema_d/processedResults/summaryTable.csv`.
   - E.g., for `1001_IEO_HAP_LO`, the actor intended Happy, but listeners heard Neutral with 71.7% consensus.

5. **MSP Adapter Real-Corpus Invalidation (Finding F-08):**
   - The MSP adapter has **NEVER been tested on real corpus files**; its test coverage is derived strictly from a synthetic 2.0-second 440 Hz sine-wave fixture.

---

## 3. Critical Safety & Target Validity Boundaries

1. **Deception & Honesty Prohibited:**
   - Under NO circumstances can acoustic paralinguistics establish honesty, deceit, or the truthfulness of a payment commitment.
   - Attempting to infer customer creditworthiness or dishonesty from vocal stress or pitch is scientifically invalid, ethically unacceptable, and introduces severe algorithmic bias against neurodivergent individuals and non-native speakers.
2. **Acted Emotion $\neq$ Human Distress:**
   - Studio acted sadness/fear in RAVDESS/CREMA-D is theatrical vocal mimicry, not clinical or personal distress.

---

## 4. Final Decision Gate: BLOCKED

EXP-07C (Cross-Corpus Experimentation & Model Training) **CANNOT PROCEED** until the following conditions are formally resolved:

1. **Condition 1 (MSP Adapter Fix):** Parameterize `validate_vad_range` in `src/data/adapters/msp_conversation.py` to support Likert $[1.0, 7.0]$ with verified linear scaling to $[-1.0, +1.0]$.
2. **Condition 2 (Storage Sizing Verification):** Obtain the authoritative distribution package manifest from UT Dallas MSP Lab before committing to any local or external storage allocation.
3. **Condition 3 (CREMA-D Duplicate & Perception Handling):** Update `CremaDAdapter` to explicitly flag/exclude the 3 conflicting duplicate pairs and expose perceived emotion from `summaryTable.csv`.
4. **Condition 4 (Speaker-Disjoint Splitter):** Implement a verified `SpeakerDisjointSplitter` in `src/data/` for CREMA-D's 91 actors before running any training folds.
5. **Condition 5 (Git Baseline Commit):** Create a dedicated Git checkpoint commit on `feature/ralph-test` tracking all clean codebase assets from EXP-03 to EXP-07B.
