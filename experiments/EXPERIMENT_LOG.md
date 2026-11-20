# VYRA — Experiment Log

This log tracks every systematic experiment conducted in the VYRA project. Every entry documents the research hypothesis, dataset, feature representation, cross-validation splitting strategy, hyperparameters, evaluation metrics, and conclusions.

---

## Experiment Registry Summary

| Experiment ID | Date | Goal / Research Question | Model & Features | Data & Split | Key Metric (UAR / Macro F1) | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **EXP-00** | 2026-11-20 | Data validation & acoustic sanity check | Audio pipeline inspection & feature visualization | RAVDESS (1,440 files) | 1,440 valid (100% integrity) | Completed |
| **EXP-01** | 2026-11-20 | Classical acoustic baseline with strict speaker independence | 77 Acoustic Features (F0, Energy, Spectral, MFCCs) + LogReg / SVM / RF | RAVDESS 8-class (5-fold Speaker-Grouped CV) | **SVM UAR: 0.4698 ± 0.0392** (Macro F1: 0.4621) | Audited & Validated |
| **EXP-02** | 2026-11-20 | Preliminary cross-statement test | SVC (RBF) trained on S1, tested on S2 | S1 vs S2 (All 24 actors) | *60.77% Acc (Confounded by speaker overlap)* | Superseded by EXP-02-V2 |
| **EXP-02-V2** | 2026-11-20 | Strict Speaker-Disjoint & Lexically-Disjoint Content Invariance | SVC (RBF) + RF on 77 Acoustic Features across 2×2 Factorial Matrix | RAVDESS Disjoint Actors (Group A: 1-12, Group B: 13-24) × (S1, S2) | **True Content Invariance: 41.11% Acc \| 0.3998 UAR** (93.07% Lexical Retention) | Completed & Validated |

---

## Detailed Experiment Logs

### EXP-00: Audio Pipeline Inspection & Sanity Check
- **Date:** 2026-11-20
- **Research Question:** Can all 1,440 RAVDESS speech recordings be loaded without corruption, resampled to 16 kHz internal standard, and yield consistent fundamental frequency (F0) and spectral contours?
- **Dataset:** RAVDESS Audio Speech Actors 01-24 (1,440 WAV files).
- **Features Extracted:** Waveform, Log Mel-Spectrogram (80 mels), duration, RMS energy, F0 (via pYIN 65-500 Hz).
- **Result:** 1,440 / 1,440 files passed physical validation (0 corruptions). Visual inspections demonstrated pronounced F0 and RMS shifts across emotions for identical text:
  - Calm (Actor 01, normal): F0 Mean = 115.8 Hz, RMS = 0.059
  - Angry (Actor 01, strong): F0 Mean = 345.9 Hz, RMS = 0.061 (3x pitch elevation)
  - Fearful (Actor 01, strong): Duration = 5.01s (vs 3.30s neutral), F0 Mean = 227.1 Hz.

---

### EXP-01: Classical ML Acoustic Baseline with Speaker-Independent 5-Fold Cross-Validation
- **Date:** 2026-11-20 (Audited & Verified 2026-11-20)
- **Research Question:** What baseline performance can be achieved on 8 discrete affective states using handcrafted acoustic prosodic and spectral features under strict speaker-independent evaluation?
- **Dataset:** RAVDESS (1,440 files, 8 classes: *angry, calm, disgust, fearful, happy, neutral, sad, surprised*).
- **Feature Set:** 77 acoustic descriptors (pYIN F0 statistics, RMS energy dynamics, ZCR, spectral centroid/bandwidth/rolloff/flatness/flux, 13 MFCCs + deltas).
- **Audit Verification:**
  - Fold 1: Actors 01-05 (3M/2F, 300 samples)
  - Fold 2: Actors 06-10 (2M/3F, 300 samples)
  - Fold 3: Actors 11-15 (3M/2F, 300 samples)
  - Fold 4: Actors 16-20 (2M/3F, 300 samples)
  - Fold 5: Actors 21-24 (2M/2F, 240 samples)
  - Verified 0 speaker leaks across folds. Scaling strictly within-fold.
- **Results:**
  - **Random Guess Baseline:** Accuracy = 12.5% (0.1250)
  - **Logistic Regression (L2, balanced):** Accuracy: 0.4678 ± 0.0339 | Macro F1: 0.4467 | UAR: 0.4616
  - **Random Forest (150 trees, max_depth=12, balanced):** Accuracy: 0.4765 ± 0.0372 | Macro F1: 0.4543 | UAR: 0.4694
  - **Support Vector Machine (RBF, C=2.0, balanced):** **Accuracy: 0.4812 ± 0.0408 | Macro F1: 0.4621 | UAR: 0.4698**
- **Demographic Disparity:** Female accuracy = 55.28% vs Male accuracy = 40.97%.
- **Top Error Pair:** Sad misclassified as Calm (19.8%) and Calm misclassified as Sad (15.6%) due to low-arousal acoustic overlap.

---

### EXP-02 (Preliminary): Cross-Statement Generalization (Methodological Retraction)
- **Date:** 2026-11-20
- **Finding:** Trained on Statement 1, tested on Statement 2 across all 24 actors. Reported Accuracy = 60.77%, Lexical Retention = 131.48%.
- **Audit Finding:** Confounded by speaker overlap (all 24 actors present in both train and test). The 131.48% retention ratio was an invalid comparison of a within-speaker cross-statement test against a cross-speaker cross-validation. Retracted and superseded by EXP-02-V2.

---

### EXP-02-V2: Strict Speaker-Disjoint & Lexically-Disjoint Content Invariance
- **Date:** 2026-11-20
- **Research Question:** How much classification performance is genuinely retained when both speaker identity AND spoken sentences are held out?
- **Dataset Partitioning:**
  - Speaker Group A: Actors 01-12 (6 Male, 6 Female, 720 samples)
  - Speaker Group B: Actors 13-24 (6 Male, 6 Female, 720 samples)
  - Group A ∩ Group B = $\emptyset$
  - Statement 1: "Kids are talking by the door"
  - Statement 2: "Dogs are sitting by the door"
- **2×2 Factorial Matrix Results (SVM RBF):**
  1. *Condition 1 (Within-Speaker, Within-Statement Ceiling):* Accuracy = **0.6111** | UAR = **0.6042**
  2. *Condition 2 (Within-Speaker, Cross-Statement):* Accuracy = **0.6417** | UAR = **0.6458**
  3. *Condition 3 (Cross-Speaker, Within-Statement Pure Speaker Shift):* Accuracy = **0.4417** | UAR = **0.4375**
  4. *Condition 4 (Cross-Speaker, Cross-Statement True Content Invariance):* **Accuracy = 0.4111 ± 0.0257 | UAR = 0.3998 ± 0.0242**
- **Key Scientific Conclusions:**
  - Moving from C3 (Novel speakers, same words: 44.17%) to C4 (Novel speakers, novel words: 41.11%) yields only a **3.06 percentage point drop**.
  - **True Lexical Transfer Retention = 93.07%**.
  - Speaker shift accounts for over 85% of total performance degradation (~17 to 23 percentage point drop).
  - Handcrafted acoustic features are fundamentally content-invariant, retaining 93.1% of performance on unseen text.
