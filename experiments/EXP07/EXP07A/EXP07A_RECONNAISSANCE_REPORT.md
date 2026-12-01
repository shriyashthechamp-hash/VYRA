# VYRA EXP-07A — Dataset Reconnaissance & Acquisition Feasibility Audit

**Milestone:** EXP-07A (Dataset Reconnaissance)  
**Date:** 2026-11-29  
**Status:** Completed & Validated  
**Mode:** Read-Only Reconnaissance & Feasibility Audit (Zero Mutations to Production or Models)  
**Production Baseline:** EXP-06F (Frozen WavLM Base Plus Layer 5 with Cosine OOD Guardrail)  

---

## 1. Executive Summary

EXP-06F established an engineering milestone for VYRA: an audio-only inference engine operating at sub-60ms latency ($>50\times$ faster than real-time), protected by a multi-stage acoustic integrity gate and a unit-normalized cosine out-of-distribution (OOD) detector on the 8-class RAVDESS taxonomy.

However, RAVDESS consists exclusively of **acted laboratory utterances** (24 actors reciting 2 fixed declarative sentences under isolated basic emotions). Real-world speech intelligence requires transitioning from discrete acted categories to **naturalistic conversational vocal affect**, characterized by:
- Continuous dimensional trajectories (**Valence, Arousal, Dominance**).
- Dynamic conversational context (multi-speaker dialogues, overlapping turns, backchannels).
- Speaker-independent and conversation-independent generalization.
- Robust raw PCM audio extraction suitable for frozen WavLM self-attention embeddings.

This audit evaluates candidate corpora to power the next phase of VYRA research (EXP-07), establishing exact licensing, accessibility, storage footprints, and annotation granularity.

---

## 2. Current Project State & Environment Audit

Before exploring external sources, a forensic inspection of the local environment was conducted:

1. **Available Disk Space:**
   - Filesystem `/dev/disk3s5` is currently at **99% capacity**: **416 GB used, only 7.1 GB available**.
   - *Operating Implication:* Any download exceeding 2.5 GB will jeopardize system stability. Full Git repository clones containing raw video archives (e.g. CREMA-D 7.55 GB) are strictly prohibited.
2. **Existing Local Datasets:**
   - `datasets/raw/ravdess/`: Verified complete (1,440 WAV files, 24 actors, 48 kHz PCM, 593 MB).
   - `datasets/raw/crema_d/`: **Incomplete.** Contains 7,442 text pointer stubs (30.4 MB) because Git LFS was not installed during initial checkout.
   - `datasets/raw/msp_podcast/`: **Unusable for primary inference.** Contains a cached Arrow release (`CLAPv2/MSP_podcast`, 5.15 GB) containing only Mel-spectrogram PNG images without raw audio waveforms or speaker IDs.
3. **Toolchain Status:**
   - `git-lfs` is **not installed** on the host environment (`git: 'lfs' is not a git command`).

---

## 3. Systematic Candidate Dataset Investigations

### 3.1 MSP-Conversation (Highest Priority Target)

Developed by the Multimodal Signal Processing (MSP) Laboratory at the University of Texas at Dallas under Prof. Carlos Busso, **MSP-Conversation** is the premier corpus for naturalistic conversational affect.

- **Audio Sourcing & Domain:** Sourced from publicly available natural conversational podcasts. Conversations are unscripted, spontaneous discussions between multiple speakers spanning varied topics, acoustics, and speaking styles.
- **Scale:** Release 2.0 encompasses **over 77 hours** of conversational audio across 310 full interactions (each interaction typically 10 to 20 minutes long).
- **Annotation Paradigm:** Provides **time-continuous emotional traces** rather than static sentence-level averages. Human raters continuously track affective trajectories using a computerized interface.
- **Dimensions:** Continuous **Valence** (negative to positive), **Arousal** (calm to active), and **Dominance** (weak to strong), evaluated by $5 - 6$ crowdsourced raters per interaction.
- **Diarization & Alignment:** Includes high-fidelity speaker diarization, turn timestamps, and speaker ID tags. Source recordings partially overlap with sentence-level MSP-Podcast items, enabling direct in-context vs. out-of-context comparative modeling.
- **Accessibility & Licensing:**
  - **Academic Use:** Available free of charge under an official Academic License Agreement. Requires signing by an institutional authority (Sponsored Research / Tech Transfer Office) and submission to `busso@utdallas.edu`.
  - **Commercial Use:** Does *not* automatically permit commercial deployment. Commercial licensing must be negotiated directly through UT Dallas Office of Technology Commercialization.
- **Suitability for VYRA:** **TIER 1 (Optimal).** Directly fulfills VYRA's mandate for natural conversational continuous affect.

### 3.2 CREMA-D (Crowd-sourced Emotional Multimodal Actors Dataset)

Developed by Cheyney University and the University of Rochester (Cao et al., 2014).

- **Audio Sourcing & Domain:** Acted laboratory speech. 91 professional actors (48 male, 43 female) spanning Caucasian, African American, Asian, and Hispanic backgrounds, speaking 12 fixed sentences across 6 discrete emotions (Anger, Disgust, Fear, Happy, Neutral, Sad) at 4 intensity levels (Low, Medium, High, Unspecified).
- **Scale:** 7,442 audio-visual clips, total speech duration $\approx 5.5\text{ hours}$.
- **Storage Profile:**
  - Full Git repository: **7.55 GB** (contains 7.0 GB of `VideoFlash/` FLV files).
  - AudioWAV only: **577.83 MB** (7,442 standard 16 kHz 16-bit PCM WAV files).
- **Local Defect & Recovery:**
  - The local repository (`datasets/raw/crema_d/`) holds LFS pointer stubs. Because `git-lfs` is missing on the host, running `git checkout` or `git pull` cannot resolve them.
  - **Recovery Solution:** The 577.83 MB `AudioWAV` archive is hosted on Kaggle (`ejlok1/crema-d`) and Hugging Face (`cfahlgren1/crema-d`). It can be downloaded directly in under 2 minutes without pulling video files.
- **Licensing:** Open Database License (ODbL) v1.0. Allows open academic and commercial use with attribution.
- **Suitability for VYRA:** **TIER 3 (Auxiliary).** Acted speech cannot train conversational dynamics, but the 91-speaker ethnic diversity makes it a valuable out-of-domain cross-dataset benchmark for discrete classification.

### 3.3 IEMOCAP (Interactive Emotional Dyadic Motion Capture)

Developed by the USC SAIL laboratory (Busso et al., 2008).

- **Audio Sourcing & Domain:** 12 hours of multimodal data recorded across 5 dyadic sessions. In each session, 2 professional actors (1 male, 1 female; 10 actors total) perform scripted theatrical dialogues and improvised scenarios designed to elicit specific emotional states.
- **Scale:** 10,039 dialogue turns / utterances.
- **Annotations:**
  - Categorical: 9 classes (Anger, Happiness, Sadness, Neutral, Frustration, Excited, Fearful, Surprised, Disgust).
  - Dimensional: **Valence, Arousal, Dominance** on a 1–5 discrete Likert scale.
  - *Limitation:* Annotations are **turn-level static scalars** (mean of 2–3 evaluators per turn), not time-continuous trajectory traces.
- **Diarization:** Recorded with separate synchronized lavalier microphones; pristine speaker turn isolation.
- **Accessibility & Licensing:** Gated academic license. Requires submitting the USC SAIL online release form with an academic email address. Strictly non-commercial; redistribution on public repositories is prohibited.
- **Storage Profile:** Audio-only archive is $\approx 1.38\text{ GB}$.
- **Suitability for VYRA:** **TIER 2 (Secondary).** Excellent for dyadic turn interaction and speaker-disjoint cross-validation (5-fold leave-one-session-out), but lacks fine-grained continuous time traces.

### 3.4 IITKGP-SEHSC (IIT Kharagpur Simulated Emotion Hindi Speech Corpus)

Developed by Koolagudi and Rao (IIT Kharagpur).

- **Audio Sourcing & Domain:** Simulated emotional speech in standard Hindi. Recorded by 10 professional radio artists (5 male, 5 female, ages 20–50) from Gyanavani FM station.
- **Scale:** 12,000 utterances, $\approx 9.0\text{ hours}$.
- **Annotations:** 8 discrete categories (Anger, Disgust, Fear, Happy, Neutral, Sad, Sarcastic, Surprise) spoken on 15 neutral prompt sentences.
- **Continuous Affect:** None.
- **Accessibility:** Not available on public data portals (no public GitHub, Kaggle, or Zenodo release). Requires direct departmental request to Prof. K. Sreenivasa Rao at IIT Kharagpur.
- **Suitability for VYRA:** **TIER 4 (Auxiliary/Conditional).** Acted and discrete. Useful exclusively for investigating cross-lingual phonetic transfer to Indic vocal tracts, but deprioritized for EXP-07.

### 3.5 RECOLA / MuSe (French Dyadic Collaboration)

Developed by University of Passau and University of Fribourg (Ringeval et al., 2013).

- **Audio Sourcing & Domain:** 9.5 hours of naturalistic dyadic video-conference interaction across 46 French speakers performing a collaborative survival task.
- **Annotation Paradigm:** **Gold-standard continuous time-resolved ratings.** 6 native raters continuously annotated Valence and Arousal. Traces are resampled to $40\text{ ms}$ ($25\text{ Hz}$) and compensated for human physiological reaction lag ($\approx 4.0\text{s}$).
- **Accessibility:** Academic EULA via the DIVA group (University of Fribourg). Non-commercial.
- **Storage Profile:** Audio archive is $\approx 1.1\text{ GB}$.
- **Suitability for VYRA:** **TIER 2 (Algorithmic Continuous Validator).** High scientific rigor for validating continuous time-series regression algorithms, though non-English.

---

## 4. Comprehensive Dataset Inventory

| Dataset | Speech Style | Language | Total Hours | Speakers | Affect Representation | Time Resolution | Diarization | Raw Audio Size | Commercial License |
|:---|:---|:---:|:---:|:---:|:---|:---:|:---:|:---:|:---:|
| **MSP-Conversation** | Naturalistic Conversational | English | 77.5h | Hundreds | Continuous Valence, Arousal, Dominance | Time-continuous frame traces | Yes | $\approx 4.6\text{ GB}$ | Negotiable (UT Dallas) |
| **CREMA-D** | Acted Laboratory | English | 5.5h | 91 | 6 Discrete Categories + Intensity | Utterance static | No | 578 MB (AudioWAV) | Open (ODbL v1.0) |
| **IEMOCAP** | Dyadic Roleplay & Scripted | English | 12.0h | 10 | 9 Discrete Classes + Dimensional VAD | Utterance turn average (1-5) | Yes | $\approx 1.38\text{ GB}$ | Non-Commercial Only |
| **RECOLA** | Naturalistic Dyadic Collaboration | French | 9.5h | 46 | Continuous Valence, Arousal | 40ms ($25\text{ Hz}$) lag-compensated | Yes | $\approx 1.1\text{ GB}$ | Non-Commercial Only |
| **IITKGP-SEHSC** | Acted Simulated | Hindi | 9.0h | 10 | 8 Discrete Categories | Utterance static | No | $\approx 1.2\text{ GB}$ | Restricted Institutional |
| **RAVDESS (Current)**| Acted Laboratory | English | 1.5h | 24 | 8 Discrete Categories | Utterance static | No | 593 MB | CC-BY-NC-SA 4.0 |

---

## 5. Critical Scientific & Commercial Guardrails

In accordance with VYRA's scientific mandate, the following operational invariants are enforced:

1. **Acoustic Measurement vs. Psychological Intent:**
   Paralinguistic models extract physical vocal tract modulations (pitch variability, spectral tilt, harmonic dispersion). They **do not measure cognitive intent, moral character, or payment honesty**. Under no circumstances will valence or arousal be presented as "creditworthiness" or "deception detection."
2. **Acted Emotion Non-Equivalence:**
   Acted emotional displays feature distinct acoustic exaggerations (extreme pitch contours, theatrical intensity) absent from real-world speech. Acted models must be treated as acoustic sanity checks, never as conversational production engines.
3. **Audio-Only Principle:**
   Spectrogram images or text transcripts must never substitute for raw PCM audio in VYRA. The frozen WavLM Base Plus transformer requires raw waveform inputs to preserve phase and micro-temporal harmonic structure.
4. **Data Partitioning Rigor:**
   All conversational evaluations must use **Strict Speaker-Disjoint and Conversation-Disjoint cross-validation**. Random utterance shuffling is classified as academic misconduct due to acoustic context leakage.

---

## 6. Storage Risk Analysis & Mitigation

With only **7.1 GB of free disk space**, uncontrolled downloading presents an immediate risk of system failure (`ENOSPC`).

```
Available Disk Capacity: 7.10 GB
───────────────────────────────────────────────────────────
Planned Allocations:
  ├── CREMA-D AudioWAV (Kaggle/HF):         0.58 GB
  ├── IEMOCAP Audio Archive:                1.38 GB
  ├── Working feature caches / models:      1.50 GB
  └── Preserved OS Headroom & Swap:         3.64 GB
───────────────────────────────────────────────────────────
Total Consumption: 3.46 GB | Preserved Headroom: 3.64 GB
```

**Enforced Protocol:**
- `git lfs pull` on the full CREMA-D repository is **strictly banned** (would consume 7.55 GB).
- MSP-Conversation (4.6 GB) will only be downloaded after securing external volume storage or after archiving intermediate feature caches.

---

## 7. Ranked Recommendations & Go / No-Go Decisions

1. **MSP-Conversation:** **GO (Priority 1).**  
   *Action:* Submit academic license agreement to Prof. Carlos Busso (UT Dallas).
2. **CREMA-D:** **GO (Priority 2, Controlled Audio-Only).**  
   *Action:* In EXP-07B, ingest the 577.83 MB `AudioWAV` package from Kaggle/HF to resolve existing LFS pointer stubs.
3. **IEMOCAP:** **GO (Priority 3).**  
   *Action:* Submit electronic EULA form to USC SAIL for dyadic turn evaluation.
4. **RECOLA / MuSe:** **GO (Secondary Validator).**  
   *Action:* Acquire for benchmarking continuous time-series regression algorithms.
5. **IITKGP-SEHSC:** **CONDITIONAL NO-GO.**  
   *Action:* Defer acquisition until Indic language expansion phase.

---

## 8. Exact Transition Plan to EXP-07B

1. **Stage 1:** Execute selective ingestion of CREMA-D `AudioWAV` (578 MB) to restore `datasets/raw/crema_d/` to full operational status without consuming excess disk space.
2. **Stage 2:** Formalize institutional EULA requests for MSP-Conversation (UT Dallas) and IEMOCAP (USC SAIL).
3. **Stage 3:** Develop a unified continuous affect data loader supporting WavLM feature extraction on time-aligned Valence, Arousal, and Dominance curves.

*Reconnaissance complete. All artifacts generated in `experiments/EXP07/EXP07A/`. Execution frozen.*
