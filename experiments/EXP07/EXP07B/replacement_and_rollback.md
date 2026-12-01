# VYRA EXP-07B — Replacement & Rollback Procedure Documentation

**Date:** 2026-11-30  
**Target:** `datasets/raw/crema_d/AudioWAV/`  
**Operation:** In-place replacement of 7,442 Git LFS pointer stubs with verified 16 kHz mono WAV audio files.  
**Safety Gate:** Preflight $\ge 6.0\text{ GB}$, Staged Bit-Level Verification, Atomic Promotion.

---

## 1. Replacement Protocol & Execution Record

1. **Pre-Replacement State:**
   - Location: `datasets/raw/crema_d/AudioWAV/`
   - Content: 7,442 text files containing Git LFS v1 pointers (`version https://git-lfs...`, `oid sha256:...`, `size ...`).
   - Disk Footprint: ~1.2 MB.

2. **Staged Recovery & Verification:**
   - Target Buffer: `datasets/raw/CREMA-D_staging/AudioWAV/`
   - Partitions Processed: 4 Hugging Face Parquet streams (`cfahlgren1/crema-d`).
   - Bit-Level Validation: Every audio file was verified for 16 kHz Mono PCM decode and bit-exact SHA-256 matching against Git LFS pointer OIDs.
   - Anomaly Correction: Upstream typographical error `1040_ITH_SAD_X.wav` matched SHA-256 for `1040_ITH_SAD_XX.wav` and was normalized.
   - Verification Result: **7,442 / 7,442 (100.0%) verified passing**.

3. **Backup Execution:**
   - Backup Path: `datasets/raw/crema_d/AudioWAV_lfs_stubs_backup/`
   - Preserves all 7,442 original pointer stubs byte-for-byte.

4. **Atomic Promotion:**
   - Previous `datasets/raw/crema_d/AudioWAV/` (stubs) removed.
   - Verified `datasets/raw/CREMA-D_staging/AudioWAV/` promoted to `datasets/raw/crema_d/AudioWAV/`.
   - Temporary staging buffer removed.

---

## 2. Rollback Instructions

In the event of an unexpected regression or need to revert to repository baseline pointer state:

```bash
# 1. Ensure working directory is repository root
cd /Users/shriyasdeshmukh/VYRA

# 2. Remove audio files
rm -rf datasets/raw/crema_d/AudioWAV

# 3. Restore original pointer stubs from backup
cp -r datasets/raw/crema_d/AudioWAV_lfs_stubs_backup datasets/raw/crema_d/AudioWAV

# 4. Verify pointer stubs restored
head -n 3 datasets/raw/crema_d/AudioWAV/1001_DFA_ANG_XX.wav
# Output should be: version https://git-lfs.github.com/spec/v1
```

---

## 3. Post-Promotion Verification Checklist

- [x] All 7,442 WAV files present in `datasets/raw/crema_d/AudioWAV/`.
- [x] Every file is valid RIFF/WAVE PCM 16-bit mono 16 kHz.
- [x] SHA-256 hashes match Git LFS pointers for all 7,442 files.
- [x] Backup directory `AudioWAV_lfs_stubs_backup` intact.
- [x] Staging buffer cleaned up; disk space remains strictly nominal.
