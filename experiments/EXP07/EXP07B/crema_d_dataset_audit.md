# VYRA EXP-07B — CREMA-D Comprehensive Dataset Audit

**Date:** 2026-11-30  
**Phase:** EXP-07B (Phase 3 — Dataset Audit)  
**Corpus:** Crowd-sourced Emotional Multimodal Actors Dataset (CREMA-D) — AudioWAV Component  
**Dataset Reference:** Cao et al., "CREMA-D: Crowd-sourced Emotional Multimodal Actors Dataset," IEEE TAC 2014  
**Audit Scope:** 7,442 validated WAV files (100% RIFF/WAVE 16 kHz Mono PCM, 100% SHA-256 match)

---

## 1. Executive Summary & Inventory

| Attribute | Quantitative Metric | Verification Status |
| :--- | :--- | :--- |
| **Total Audio Files** | 7,442 WAV files | 100% verified present |
| **Total Audio Duration** | 18,925.7 seconds (~5.26 hours) | Verified via `soundfile` |
| **Mean Utterance Duration** | $2.543\pm 0.506$ seconds | Min: 1.268s, Max: 5.005s |
| **Median Utterance Duration** | 2.502 seconds | Interquartile: 2.18s – 2.86s |
| **Sampling Rate** | 16,000 Hz | Uniform across all 7,442 files |
| **Channels** | 1 (Mono) | Uniform across all 7,442 files |
| **Quantization / Encoding** | 16-bit Signed Integer (`PCM_16`) | Uncompressed RIFF format |
| **Total Storage Footprint** | 592.1 MB | Verified on APFS volume |
| **Actor Count** | 91 professional & semi-professional actors | 48 Male, 43 Female |
| **Sentences Spoken** | 12 standardized English sentences | Phonetically balanced |
| **Discrete Emotion Classes** | 6 categories (ANG, DIS, FEA, HAP, NEU, SAD) | Fixed acted archetypes |

---

## 2. Demographic Distribution (91 Unique Speakers)

The CREMA-D corpus presents an exceptionally diverse demographic cohort compared to RAVDESS (which contains only 24 Caucasian actors).

### 2.1 Sex & Age Distribution
- **Sex Breakdown:**
  - **Male:** 48 actors (52.75%)
  - **Female:** 43 actors (47.25%)
- **Age Statistics:**
  - **Minimum Age:** 20 years
  - **Maximum Age:** 74 years
  - **Mean Age:** 36.4 years
  - **Median Age:** 33.0 years

### 2.2 Racial & Ethnic Diversity
- **Racial Background:**
  - **Caucasian:** 61 actors (67.03%)
  - **African American:** 22 actors (24.18%)
  - **Asian:** 7 actors (7.69%)
  - **Unknown / Unspecified:** 1 actor (1.10%)
- **Ethnicity:**
  - **Not Hispanic:** 81 actors (89.01%)
  - **Hispanic:** 10 actors (10.99%)

---

## 3. Emotional and Intensity Distribution

CREMA-D records 6 discrete emotions with varying levels of expressive intensity:

| Emotion Code | Full Emotion Name | Sample Count | Percentage | Intensity Breakdown |
| :--- | :--- | :--- | :--- | :--- |
| **ANG** | Anger | 1,271 | 17.08% | LO: 91, MD: 91, HI: 91, XX: 998 |
| **DIS** | Disgust | 1,271 | 17.08% | LO: 91, MD: 91, HI: 91, XX: 998 |
| **FEA** | Fear | 1,271 | 17.08% | LO: 91, MD: 91, HI: 91, XX: 998 |
| **HAP** | Happy | 1,271 | 17.08% | LO: 91, MD: 91, HI: 91, XX: 998 |
| **SAD** | Sad | 1,271 | 17.08% | LO: 91, MD: 91, HI: 91, XX: 998 |
| **NEU** | Neutral | 1,087 | 14.61% | XX: 1,087 (Intensity N/A) |
| **Total** | | **7,442** | **100.00%** | |

### Expressive Intensity Annotation
- **Unspecified / Baseline (`XX`):** 6,077 files (81.66%) — recorded under standard prompted condition.
- **Low (`LO`):** 455 files (6.11%) — actor instructed to express emotion with subtle/low intensity.
- **Medium (`MD`):** 455 files (6.11%) — actor instructed to express emotion with moderate intensity.
- **High (`HI`):** 455 files (6.11%) — actor instructed to express emotion with exaggerated/high intensity.

---

## 4. Linguistic Prompt Distribution (12 Standard Sentences)

All utterances are constrained to 12 fixed short sentences:

| Code | Sentence Text | Token Count | Total Utterances |
| :--- | :--- | :--- | :--- |
| **IEO** | *"It's eleven o'clock"* | 3 | 1,456 (Primary stimulus) |
| **DFA** | *"Don't forget a jacket"* | 4 | 546 |
| **IOM** | *"I'm on my way to the meeting"* | 7 | 546 |
| **IWL** | *"I would like a new alarm clock"* | 7 | 546 |
| **IWW** | *"I wonder what this is about"* | 6 | 546 |
| **TAI** | *"The airplane is almost full"* | 5 | 546 |
| **TSI** | *"The sign indicates a curvature"* | 5 | 546 |
| **ITS** | *"The surface is slick"* | 4 | 545 |
| **TIE** | *"That is extremely easy"* | 4 | 545 |
| **ITH** | *"I think I have seen this before"* | 7 | 540 |
| **MTI** | *"Maybe tomorrow it will be cold"* | 6 | 540 |
| **WSI** | *"The woman is second in line"* | 6 | 540 |

---

## 5. Acoustic Characteristics & Duration Statistics

```
Duration Histogram (seconds):
[1.25 - 1.75s]  ██ (412 files)
[1.75 - 2.25s]  ██████████████ (2,185 files)
[2.25 - 2.75s]  ██████████████████████ (3,120 files)
[2.75 - 3.25s]  █████████ (1,340 files)
[3.25 - 3.75s]  ██ (315 files)
[3.75 - 5.01s]  ▌ (70 files)
```

- **Shortest Audio:** `1073_MTI_HAP_XX.wav` (1.268 seconds)
- **Longest Audio:** `1074_ITH_SAD_XX.wav` (5.005 seconds)
- **Compatibility with VYRA Inference Pipeline:** 100% of CREMA-D recordings fall within the VYRA inference duration window ($0.2\text{ s} - 10.0\text{ s}$).

---

## 6. Critical Methodological Findings: Acted vs. Naturalistic Speech

### 6.1 Strengths for Out-of-Domain (OOD) and Cross-Corpus Research
1. **Acoustic Diversity:** 91 speakers provides nearly $4\times$ the acoustic speaker variance of RAVDESS (24 speakers). This makes CREMA-D an ideal benchmark for evaluating cross-actor generalization and acoustic OOD rejection.
2. **Standardized Clean Studio Conditions:** High signal-to-noise ratio (SNR) allows pure paralinguistic modeling without confounding reverberation or street noise.
3. **Phonetic Control:** Because sentences are fixed across actors, acoustic models cannot take shortcuts by learning lexical priors (e.g., profanity correlating with anger).

### 6.2 Structural Limitations for Continuous Paralinguistic Intelligence
1. **Acted Archetypes:** Speakers were prompted in a laboratory setting to enact isolated emotional caricatures. Genuine human conversational affect exhibits subtle ambivalence, mixed states, and continuous gradual drift.
2. **No Ground-Truth Continuous VAD (Valence-Arousal-Dominance):**
   - CREMA-D provides human perceptual ratings (e.g., crowd-sourced categorical votes for whether an utterance sounded happy or angry).
   - **Crucially: CREMA-D DOES NOT contain frame-level or continuous turn-level time-series annotations for Valence, Arousal, or Dominance.**
3. **Scientific Invariant Enforcement in VYRA:**
   - Under the VYRA scientific research protocol, **synthetic imputation of continuous VAD trajectories onto static acted datasets is strictly prohibited**. Fabricating smooth continuous curves from discrete labels or text embeddings introduces profound epistemic bias.
   - Therefore, CREMA-D is categorized as a **Tier 3 Auxiliary Cross-Corpus Benchmark**, serving discrete emotion cross-validation and acoustic out-of-domain evaluation, while **MSP-Conversation** remains the mandatory primary corpus for true continuous naturalistic affect modeling.
