# Dataset Audit: RAVDESS (Ryerson Audio-Visual Database of Emotional Speech and Song)

**Audit Date:** November 2026  
**Auditor:** VYRA Research & Engineering Team  
**Dataset Location:** `datasets/raw/ravdess/Audio_Speech_Actors_01-24`  
**Dataset Reference:** Livingstone SR, Russo FA (2018) *The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS)*. PLoS ONE 13(5): e0196391. Zenodo: https://zenodo.org/records/1188976  

---

## 1. Physical Verification & Completeness

| Audit Criterion | Finding | Status |
| :--- | :--- | :--- |
| **Directory Exists** | `datasets/raw/ravdess/Audio_Speech_Actors_01-24` | **VERIFIED** |
| **Subdirectory Structure** | 24 folders: `Actor_01` through `Actor_24` | **VERIFIED** |
| **Total Audio Files** | 1,440 WAV files (exactly 60 files per actor) | **VERIFIED** |
| **Total Directory Size** | 566 MB (uncompressed PCM WAV) | **VERIFIED** |
| **File Integrity** | Non-empty, valid RIFF WAVE headers, 0 corrupted files | **VERIFIED** |
| **Archive Status** | Pre-extracted into `Audio_Speech_Actors_01-24` | **VERIFIED** |

---

## 2. Audio Technical Characteristics

- **Container & Codec:** RIFF (little-endian) WAVE, Microsoft PCM.
- **Bit Depth:** 16-bit integer linear PCM.
- **Channel Count:** 1 (Mono).
- **Sampling Rate:** 48,000 Hz (48 kHz).
- **Typical Duration:** ~3.5 to 5.0 seconds per utterance.
- **Recording Environment:** Acoustically treated sound booth, high signal-to-noise ratio (SNR), professional recording setup.

---

## 3. Speaker Population & Demographics

- **Total Speakers:** 24 professional Canadian actors.
- **Gender Balance:** Exactly balanced:
  - **12 Male Actors:** Odd IDs (`Actor_01`, `Actor_03`, ..., `Actor_23`).
  - **12 Female Actors:** Even IDs (`Actor_02`, `Actor_04`, ..., `Actor_24`).
- **Accent/Language:** North American English (neutral Canadian English accent).
- **Speaker Identifiers:** Clean integer identifiers (01–24) embedded directly in folder and file naming.

---

## 4. Filename Schema & Metadata Extraction

RAVDESS uses a strict, deterministic 7-part hyphen-separated identifier:  
`[Modality]-[VocalChannel]-[Emotion]-[Intensity]-[Statement]-[Repetition]-[Actor].wav`

Example: `03-01-05-02-01-01-16.wav`

1. **Modality (Part 1):**
   - `01` = Full AV
   - `02` = Video-only
   - `03` = Audio-only (All speech files here are `03`)
2. **Vocal Channel (Part 2):**
   - `01` = Speech (All files in this release are `01`)
   - `02` = Song (Not included in speech release)
3. **Emotion Category (Part 3):**
   - `01` = Neutral (96 utterances: 24 actors × 2 statements × 2 reps × 1 intensity)
   - `02` = Calm (192 utterances: 24 actors × 2 statements × 2 reps × 2 intensities)
   - `03` = Happy (192 utterances)
   - `04` = Sad (192 utterances)
   - `05` = Angry (192 utterances)
   - `06` = Fearful (192 utterances)
   - `07` = Disgust (192 utterances)
   - `08` = Surprised (192 utterances)
4. **Emotional Intensity (Part 4):**
   - `01` = Normal intensity
   - `02` = Strong intensity (Note: `01-Neutral` only has normal intensity)
5. **Lexical Statement (Part 5):**
   - `01` = "Kids are talking by the door"
   - `02` = "Dogs are sitting by the door"
6. **Repetition (Part 6):**
   - `01` = 1st take/repetition
   - `02` = 2nd take/repetition
7. **Actor ID (Part 7):**
   - `01` to `24`

---

## 5. Lexical & Affective Analysis

- **Transcripts:** Exactly two phonetically balanced statements. This makes RAVDESS the **gold standard for matched-text content-invariance experiments**.
- **Continuous Affect (Arousal / Valence):** RAVDESS does NOT provide native continuous dimensional ratings (no continuous arousal/valence traces in the speech release). However, discrete categories map systematically to circumplex quadrants (e.g., Angry = high arousal / negative valence; Calm = low arousal / positive valence).
- **Vocal Affective Mapping to VYRA Target States:**
  - `Calm` -> **Calm**
  - `Neutral` -> **Cooperative / Neutral**
  - `Angry` -> **Angry**
  - `Fearful` -> **Distressed / Stressed**
  - `Sad` -> **Resigned**
  - `Disgust` -> Negative valence state
  - `Happy` -> Positive affective state

---

## 6. Experimental Suitability & Methodological Risks

### Strengths
1. **Perfect Content-Invariance Testbed:** Because the lexical content is constrained to two fixed sentences, any classifier that discriminates emotion on this dataset MUST rely on acoustic delivery, eliminating lexical leakage.
2. **Balanced Speaker & Gender Distribution:** 12 male / 12 female actors enable clean, unbiased 5-fold cross-validation or GroupKFold speaker-independent splits.
3. **High Acoustic Quality:** Pristine 48 kHz studio recordings provide an uncontaminated baseline for acoustic feature extraction (F0, formants, spectral rolloff, jitter/shimmer).

### Limitations & Potential Confounders
1. **Acted / Posed Emotion:** Professional actors produce exaggerated, prototypical vocal affect which may not mirror subtle real-world conversational or debt-collection stress.
2. **Channel Uniformity:** Identical studio acoustic environment across all actors; models could theoretically overfit to studio acoustic properties if mixed with lower-quality real-world audio.
3. **Small Sample Count:** 1,440 utterances is small for deep end-to-end architectures, necessitating handcrafted features (eGeMAPS) or frozen pretrained SSL backbones (WavLM/Wav2Vec2) with lightweight classification heads.

---

## 7. Audit Verdict

**STATUS: READY FOR EXPERIMENTATION.**  
RAVDESS is 100% verified, complete, undamaged, and selected as the foundational dataset for:
- Phase 3: Audio Processing Pipeline validation.
- Phase 4: Acoustic Feature Extraction.
- Phase 5: Classical ML baseline models.
- Phase 6: Speaker-independent evaluation.
- Phase 7: Matched-text content-invariance validation.
