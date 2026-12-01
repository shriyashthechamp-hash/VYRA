# VYRA EXP-07B — Preflight & Storage Safety Report

**Date:** 2026-11-30  
**Phase:** Phase 0 — Preflight & Storage Safety  
**Status:** PASSED (All safety conditions verified)

---

## 1. Environment & Storage Preflight Audit

| Parameter | Measurement / Value | Requirement / Boundary | Status |
| :--- | :--- | :--- | :--- |
| **Filesystem Mount** | `/System/Volumes/Data` (`/dev/disk3s5`) | Local APFS Volume | Verified |
| **Total Disk Capacity** | 460 GiB | Standard Local SSD | Nominal |
| **Used Disk Space** | 416 GiB | Baseline | Nominal |
| **Available Disk Space** | **8.7 GiB** | **$\ge 6.0\text{ GiB}$ required before download** | **PASSED** |
| **Safety Reserve Floor** | **5.5 GiB** | **Strict Hard Stop Gate** | **CONFIRMED** |
| **Existing CREMA-D Footprint** | 173 MB | LFS Metadata & Stubs | Verified |
| **Existing WAV Stub Count** | 7,442 files | `datasets/raw/crema_d/AudioWAV` | Verified |
| **Stub File Format** | Git LFS Text Pointer (`version https://git-lfs...`) | Pointer Stubs (Non-audio) | Verified |

---

## 2. Risk Assessment & Mitigation Strategy

1. **Host `git-lfs` Tooling Gap:**
   - The macOS host environment does not have `git-lfs` binary in system PATH.
   - Even if `git-lfs` were available, issuing `git lfs pull` on the CheyClar/CREMA-D repository would download ~7.0 GB of `VideoFlash/` FLV files, which would immediately breach the 5.5 GiB safety threshold and exhaust disk space.
   - **Mitigation:** Strict isolation of audio-only stream. We explicitly acquire ONLY the ~578 MB `AudioWAV` directory using authenticated/direct API streaming from trusted open-source mirrors (Kaggle / Hugging Face), into an isolated staging buffer `datasets/raw/CREMA-D_staging/AudioWAV/`.

2. **Storage Budget Allocation:**
   - Starting Available Space: **8.7 GiB**
   - AudioWAV Payload Footprint: **~578 MB**
   - Staging Buffer Headroom: **~600 MB**
   - Projected Post-Acquisition Free Space: **$\sim 8.1\text{ GiB}$**
   - Margin Above 5.5 GiB Safety Floor: **$+2.6\text{ GiB}$**

3. **Staging & Promotion Gate:**
   - Raw data will NOT overwrite `datasets/raw/crema_d/AudioWAV/` in place.
   - All 7,442 files must be completely downloaded into `datasets/raw/CREMA-D_staging/AudioWAV/` first.
   - Full acoustic decoding validation (RIFF header, 16-bit mono 16 kHz PCM, non-zero duration, SHA-256) must complete with 0% failure before replacing stubs.
   - Stubs will be archived to a lightweight backup before final pointer replacement.

---

## 3. Preflight Certification

All preflight checks have passed. Acquisition of the 578 MB audio partition is authorized under strictly enforced disk safety bounds.
