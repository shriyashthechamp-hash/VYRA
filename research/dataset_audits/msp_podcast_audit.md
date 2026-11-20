# Dataset Audit: MSP-Podcast (Hugging Face `CLAPv2/MSP_podcast`)

**Audit Date:** November 2026  
**Auditor:** VYRA Research & Engineering Team  
**Dataset Location:** `datasets/raw/msp_podcast/hf_cache/`  
**Dataset Reference:** Lotfian R, Busso C (2019) *Building Naturalistic Speech Emotion Databases by Retrieving Emotional Speech from Podcasts*. IEEE Transactions on Affective Computing. Hugging Face: https://huggingface.co/datasets/CLAPv2/MSP_podcast  

---

## 1. Physical Verification & Cache Inspection

| Audit Criterion | Finding | Status |
| :--- | :--- | :--- |
| **Directory Exists** | `datasets/raw/msp_podcast/` | **VERIFIED** |
| **Cache Location** | `datasets/raw/msp_podcast/hf_cache/CLAPv2___msp_podcast/default/0.0.0/93b9f681c8bbb9fe6de29373d660f0276e623779/` | **VERIFIED** |
| **Cache Size on Disk** | 4.8 GB (Arrow IPC file shards) | **VERIFIED** |
| **Split Counts** | **Train:** 73,432 examples (7 shards)<br>**Validation:** 16,786 examples (2 shards)<br>**Test:** 17,789 examples (2 shards)<br>**Total:** 108,007 records | **VERIFIED** |

---

## 2. Schema & Feature Reality Check

Inspection of `dataset_info.json` and direct PyArrow schema inspection yielded the following concrete fields:

```json
{
  "image": {"_type": "Image"},
  "arousal": {"dtype": "float64", "_type": "Value"},
  "valence": {"dtype": "float64", "_type": "Value"},
  "label": {"dtype": "int64", "_type": "Value"},
  "arousal_norm": {"dtype": "float64", "_type": "Value"},
  "valence_norm": {"dtype": "float64", "_type": "Value"}
}
```

### Critical Findings:
1. **NO Time-Domain Waveform Audio:**
   The dataset in this Hugging Face cache does **NOT** contain raw PCM waveform audio (`audio` column or `.wav` files).
2. **`image` Feature:**
   The `image` column contains encoded PNG images (average size ~52 KB per sample, PNG header `\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR`). In CLAPv2 benchmark pipelines, raw audio is pre-rendered into 2D mel-spectrogram image representations for dual-encoder vision/audio-contrastive learning.
3. **No Speaker Identifiers:**
   Speaker metadata, demographics, and speaker partitions are not included in this schema.
4. **No Lexical Transcripts:**
   Text transcripts are absent from this configuration.
5. **Continuous Affect Annotations:**
   Continuous annotations **are present**:
   - `arousal` (raw scalar, range ~1.0 to 7.0)
   - `valence` (raw scalar, range ~1.0 to 7.0)
   - `arousal_norm` (normalized z-score / mean-centered)
   - `valence_norm` (normalized z-score / mean-centered)
   - `label` (integer classification index)

---

## 3. Storage & Resource Implications

- The cached Arrow table occupies **4.8 GB** on the local drive.
- With total host disk space at **7.9 GiB**, this cache consumes over 60% of current free disk capacity.
- Decoding 108,000 images in memory would exceed the 16 GB unified RAM limit without batch-wise streaming.

---

## 4. Suitability for VYRA Missions

| Research Objective | Suitability | Notes |
| :--- | :--- | :--- |
| **Raw Audio Feature Extraction (F0, RMS, eGeMAPS)** | **INCOMPATIBLE** | Requires time-domain raw PCM audio; pitch tracking and acoustic prosody cannot be accurately computed from compressed PNG spectrograms. |
| **Self-Supervised Speech Models (Wav2Vec2, HuBERT, WavLM)** | **INCOMPATIBLE** | Pretrained speech encoders require 16 kHz raw 1D audio waveforms, not 2D PNG images. |
| **Continuous Arousal/Valence Statistical Modeling** | **HIGH (Metadata/Distributions)** | Provides empirical distributions of naturalistic arousal/valence values, useful for calibration and range benchmarking. |
| **Matched-Text Content Invariance** | **INCOMPATIBLE** | No transcript or sentence grouping available in this release. |

---

## 5. Audit Verdict & Recommendation

**STATUS: SPECIALIZED / AUXILIARY USE ONLY — NOT FOR ACOUSTIC TIME-DOMAIN PIPELINE.**

1. **Do not use this cache for the Phase 3 audio processing pipeline** or Phase 4 acoustic feature extraction.
2. The actual raw audio release of MSP-Podcast requires an academic license agreement with the University of Texas at Dallas (UTD-MSP Lab) and is distributed directly as FLAC/WAV archives, not through the public CLAPv2 Hugging Face cache.
3. Keep the cache isolated; do not attempt further downloads or cache unpacking to prevent exhausting the remaining 7.9 GiB disk space.
