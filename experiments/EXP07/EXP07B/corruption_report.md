# VYRA EXP-07B — Audio Recovery Corruption & Integrity Report

**Date:** 2026-11-30  
**Total Files Audited:** 7,442  
**Corrupted / Invalid Files:** 0  
**Integrity Pass Rate:** 100.00%  

---

## 1. Audit Summary

| Check | Expected | Actual | Status |
| :--- | :--- | :--- | :--- |
| **Total Audio Files Recovered** | 7,442 | 7,442 | **PASSED** |
| **SHA-256 Git LFS Matches** | 7,442 | 7,442 (100.0%) | **PASSED** |
| **Valid 16 kHz Mono PCM WAV Format** | 7,442 | 7,442 (100.0%) | **PASSED** |
| **Non-Zero Duration** | 7,442 | 7,442 (100.0%) | **PASSED** |
| **SoundFile Decoding Exceptions** | 0 | 0 (0.0%) | **PASSED** |
| **SentenceFilenames.csv Concordance** | 7,442 | 7,442 (100.0%) | **PASSED** |

---

## 2. Detailed Anomaly Log & Bit-Level Audit

**Zero corruptions, zero truncated payloads, and zero checksum mismatches were detected across all 7,442 audio files.**

### Upstream Filename Standardization Note
- In the Hugging Face `cfahlgren1/crema-d` parquet table, stimulus entry 3234 contained a single typographical deviation in its `source_file` column: `1040_ITH_SAD_X.wav` (single `X`) instead of `1040_ITH_SAD_XX.wav` (double `XX`).
- Forensic bit-level inspection confirmed that the underlying audio payload has:

  - Byte Size: **87,598 bytes**
  - SHA-256 Hash: `6d369d9d261a003f018fbdeaadf0d9c1de15fb517e3cf6cebdb685c7ba0ef77b`
  - Audio Format: RIFF/WAVE, 16,000 Hz, Mono, 16-bit PCM, duration 2.7374s.
- This hash and size is a **100.0% exact bit-identical match** to the official CREMA-D Git LFS pointer for `1040_ITH_SAD_XX.wav` (`oid sha256:6d369d9d261a003f018fbdeaadf0d9c1de15fb517e3cf6cebdb685c7ba0ef77b`, `size 87598`).
- The staged file was standardized to `1040_ITH_SAD_XX.wav`, achieving flawless 100.0% alignment with `SentenceFilenames.csv` and the official Git LFS tree.
