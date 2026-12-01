# MSP-Conversation Storage & Acquisition Architecture Plan

**Date:** 2026-11-30  
**Phase:** EXP-07B / Future EXP-07C Storage Preparation  
**Status:** Architecture Blueprint (Acquisition Pending Formal Academic Approval)

---

## 1. Corpus Storage Metrics & Resource Planning

| Metric | Estimated Value | Notes |
| :--- | :--- | :--- |
| **Total Audio Duration** | ~15.2 hours | Spontaneous dyadic conversations |
| **Sampling Rate / Format** | 44.1 kHz / 48 kHz FLAC/WAV | High fidelity conversational audio |
| **Raw Archive Size (Compressed)**| ~22.5 GB | Download archive size |
| **Uncompressed Audio Size** | ~35.0 GB | Full decoded PCM representation |
| **Standardized 16kHz Mono** | ~1.75 GB | Resampled partition for WavLM feature extraction |
| **Annotation Size** | ~250 MB | Continuous dimensional VAD time-series (frame-level) |

---

## 2. Local MacBook Storage Constraints vs. External Volume Strategy

- **Local Machine Status:** Internal SSD (`/dev/disk3s5`) maintains ~6.3 GiB free space with a hard floor of 5.5 GiB.
- **Rule:** Under NO circumstances can MSP-Conversation (23–35 GB) be downloaded directly to the local internal SSD.
- **Mandatory Storage Strategy for Future EXP-07C:**
  1. **External High-Speed NVMe Storage:** Attach an external USB-C / Thunderbolt 3+ SSD with at least 100 GB dedicated space.
  2. **Alternative: Remote Cloud Compute Storage:** Provision an isolated cloud instance (e.g. AWS EC2, GCP, or institutional HPC scratch volume) with encrypted block storage (EBS / Persistent Disk).
  3. **Streaming Feature Extraction Pipeline:** Preprocess and extract 16 kHz mono WavLM representations directly onto high-capacity storage, emitting compact feature arrays (~1.5–3 GB) rather than storing multiple copies of uncompressed 48 kHz PCM audio.

---

## 3. Security, Encryption & Access Governance

1. **At-Rest Encryption:** External drive or cloud volume must be formatted with APFS Encrypted / LUKS / dm-crypt (AES-256).
2. **Access Control:** POSIX file permissions `chmod 700` restricted exclusively to authorized researcher UID.
3. **Automated Verification:** All downloaded tar/zip chunks must be verified against SHA-256 checksum manifests prior to decompression.
4. **No Public S3/GitHub Mirroring:** Explicit automated pre-commit hook preventing accidental git tracking of large media files (`.gitignore` rule: `datasets/raw/msp_conversation/`).
