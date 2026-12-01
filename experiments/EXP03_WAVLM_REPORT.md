# EXP-03: Frozen WavLM Base Plus Representation Benchmark Report

**Benchmark Date:** November 2026  
**Auditor / ML Research Engineer:** Senior ML Research Engineer (Antigravity)  
**Experiment ID:** EXP-03  
**Model Under Test:** `microsoft/wavlm-base-plus` (Revision: default/main, 94,381,936 parameters, frozen backbone)  
**Audio Input:** 16,000 Hz single-channel PCM, peak-normalized, unpadded single-clip inference  
**Embeddings Manifest:** `datasets/processed/wavlm_embeddings/embedding_manifest.csv` (1,440 records)  
**Raw Results Output:** `experiments/EXP03_WAVLM_RESULTS.json`  
**Confusion Matrix Plot:** `experiments/EXP03_WAVLM_CONFUSION_MATRIX.png`  

---

## 1. Executive Summary & Core Research Questions

In EXP-03, we benchmarked representations extracted from Microsoft's frozen `wavlm-base-plus` against our 77-dimensional handcrafted acoustic baseline across identical speaker-independent folds (EXP-01 protocol) and speaker-disjoint factorial conditions (EXP-02-V2 protocol).

### Answers to Core Research Questions:
1. **Does frozen WavLM improve speaker-independent emotion classification?**
   **YES, dramatically.** On the exact 5-fold speaker-independent split from EXP-01:
   - **Logistic Regression:** Accuracy jumped from **46.78% to 65.60%**; UAR jumped from **46.16% to 65.74%** (**+19.58 percentage points UAR gain**).
   - **SVM (RBF Kernel):** Accuracy increased from **48.12% to 57.77%**; UAR increased from **46.98% to 57.48%** (**+10.50 percentage points UAR gain**).
2. **Does it improve generalization to unseen speakers?**
   **YES.** In the speaker-disjoint factorial test, novel-speaker accuracy with matched text (Condition 3) rose from **44.17% to 49.72%** (+5.55 percentage points).
3. **Does it retain performance when the lexical statement changes?**
   **YES, but with subtle differences.** Cross-speaker cross-statement accuracy (Condition 4: True Content Invariance) reached **43.06% ± 1.90%** (vs 41.11% ± 2.57% for handcrafted). However, its relative lexical retention ratio was **86.60%** (vs 93.07% for handcrafted), reflecting that WavLM retains subtle phonetic contextual structures.
4. **Does it resolve acute emotion confusions?**
   **YES, substantial reductions in error rates:**
   - **Sad misclassified as Calm:** Dropped from 38 to **32** (-15.8%).
   - **Calm misclassified as Sad:** Dropped from 30 to **24** (-20.0%).
   - **Happy misclassified as Fearful:** Dropped from 35 to **24** (**-31.4% reduction**).
   - **Fearful misclassified as Happy:** Dropped from 17 to **9** (**-47.1% reduction**).
5. **Does it mitigate demographic disparities?**
   **YES.** Male speaker accuracy increased from **40.97% to 53.33%** (+12.36 percentage points), narrowing the male-female performance gap from 14.31% to 8.75%.

---

## 2. Temporal Pooling Strategy Comparison

We compared three temporal pooling operations across all 1,440 utterances using SVM (RBF kernel, $C=2.0$) on 5-fold speaker-independent CV:

| Pooling Strategy | Feature Dimensionality | Accuracy (Mean ± Std) | Macro F1 (Mean ± Std) | Unweighted Average Recall (UAR) |
| :--- | :--- | :--- | :--- | :--- |
| **A. Temporal Mean Only** | 768 | 0.5763 ± 0.0270 | 0.5624 ± 0.0264 | **0.5778 ± 0.0276** |
| **B. Temporal Std Only** | 768 | 0.5337 ± 0.0233 | 0.5226 ± 0.0206 | 0.5334 ± 0.0237 |
| **C. Concatenated Mean + Std** | **1,536** | **0.5777 ± 0.0285** | **0.5621 ± 0.0273** | **0.5748 ± 0.0287** |

**Observation:** Mean-only pooling captures over 99% of the predictive power of the concatenated vector with half the storage footprint. Temporal standard deviation alone delivers 53.3% UAR (substantially outperforming the 46.9% handcrafted baseline by itself), confirming that frame-to-frame contextual variance contains rich affective information.

---

## 3. Classifier Benchmark on Unseen Speakers (EXP-01 Protocol)

Evaluating linear and non-linear probes on Concatenated Embeddings ($D=1,536$) across identical 5 folds:

| Feature Representation | Classifier | Test Accuracy (Mean ± Std) | Macro F1 (Mean ± Std) | UAR (Mean ± Std) | Net Gain vs Baseline (UAR) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Handcrafted Baseline (77d)** | Logistic Regression | 0.4678 ± 0.0339 | 0.4467 ± 0.0211 | 0.4616 ± 0.0167 | *Reference* |
| **Handcrafted Baseline (77d)** | Random Forest | 0.4765 ± 0.0372 | 0.4543 ± 0.0354 | 0.4694 ± 0.0305 | *Reference* |
| **Handcrafted Baseline (77d)** | SVM (RBF Kernel) | 0.4812 ± 0.0408 | 0.4621 ± 0.0376 | 0.4698 ± 0.0392 | *Reference* |
| **WavLM Base Plus (1,536d)** | **Logistic Regression** | **0.6560 ± 0.0301** | **0.6558 ± 0.0315** | **0.6574 ± 0.0314** | **+19.58%** |
| **WavLM Base Plus (1,536d)** | **Linear SVM** | **0.5960 ± 0.0212** | **0.5950 ± 0.0208** | **0.5959 ± 0.0221** | **+12.61%** |
| **WavLM Base Plus (1,536d)** | **SVM (RBF Kernel)** | **0.5777 ± 0.0285** | **0.5621 ± 0.0273** | **0.5748 ± 0.0287** | **+10.50%** |

> [!NOTE]
> **Linear Separability:** A regularized linear probe (Logistic Regression, $C=1.0$) substantially outperforms the RBF kernel on WavLM embeddings (65.6% vs 57.8%). This indicates that self-supervised speech pretraining maps vocal affective states into linearly separable manifold subspaces, whereas handcrafted acoustic features required non-linear kernel transformations to handle complex cross-feature interactions.

---

## 4. Per-Class Precision, Recall, and F1 Breakdown (Logistic Regression)

| Affective State | Precision | Recall | F1 Score | Handcrafted Recall (EXP-01) | Recall Delta |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Angry** | 0.7629 | **0.7708** | **0.7668** | 0.6562 | **+11.46%** |
| **Disgust** | 0.7809 | **0.7240** | **0.7514** | 0.4688 | **+25.52%** |
| **Fearful** | 0.7459 | **0.7188** | **0.7321** | 0.4115 | **+30.73%** |
| **Calm** | 0.7249 | **0.7135** | **0.7192** | 0.6354 | **+7.81%** |
| **Neutral** | 0.5417 | **0.6771** | **0.6019** | 0.4688 | **+20.83%** |
| **Surprised** | 0.6138 | **0.6042** | **0.6089** | 0.5052 | **+9.90%** |
| **Happy** | 0.5812 | **0.5781** | **0.5796** | 0.3594 | **+21.87%** |
| **Sad** | 0.4639 | **0.4688** | **0.4663** | 0.5156 | -4.68% |

---

## 5. Content-Invariance Factorial Matrix (EXP-02-V2 Comparison)

Using the exact speaker-disjoint partitions:
- Group A: Actors 01–12 (6M/6F, 720 clips)
- Group B: Actors 13–24 (6M/6F, 720 clips)

| Quadrant Condition | Handcrafted Acoustic Baseline | WavLM Base Plus | Net Delta |
| :--- | :--- | :--- | :--- |
| **C1: Within-Speaker, Within-Statement** *(Ceiling)* | 0.6111 (UAR: 0.6042) | **0.6389** (UAR: 0.6302) | +2.78% |
| **C2: Within-Speaker, Cross-Statement** *(Old EXP-02)* | 0.6417 (UAR: 0.6458) | **0.6389** (UAR: 0.6328) | -0.28% |
| **C3: Cross-Speaker, Within-Statement** *(Pure Spk Shift)* | 0.4417 (UAR: 0.4375) | **0.4972** (UAR: 0.4974) | **+5.55%** |
| **C4: Cross-Speaker, Cross-Statement** *(True CI)* | 0.4111 ± 0.0257 (UAR: 0.3998) | **0.4306 ± 0.0190** (UAR: **0.4219**) | **+1.95%** |
| **Lexical Transfer Retention Ratio** | **93.07%** ($41.11 / 44.17$) | **86.60%** ($43.06 / 49.72$) | -6.47% |

### Methodological Interpretation:
WavLM achieves higher absolute accuracy across all out-of-speaker conditions (+5.55% on C3, +1.95% on C4). However, its relative retention when moving from C3 to C4 is 86.6% compared to 93.1% for handcrafted features. This reveals that self-supervised speech pretraining encodes subtle linguistic and phonetic co-occurrences alongside prosody. While this lexical grounding elevates raw performance, it also creates minor lexical sensitivity.

---

## 6. Resource, Memory, and Latency Profile

| Profile Metric | Measured Value | Operational Assessment |
| :--- | :--- | :--- |
| **Model Load Time** | 2.91 seconds | Checkpoint stream from local cache |
| **Total 1,440 Extraction Time** | **104.70 seconds** (~1.75 minutes) | Highly efficient batch extraction |
| **Average Per-Clip Latency** | **72.71 ms / clip** | Suitable for near-real-time streaming buffer processing |
| **Extraction Device** | Apple M4 (CPU Engine) | Zero GPU/MPS memory thrashing; stable |
| **Peak RAM Utilisation** | ~1.65 GB | Under 11% of available 16 GB unified RAM |
| **Permanent Storage Footprint** | Checkpoint: 378 MB<br>Embeddings: 18.0 MB | Total draw < 400 MB (Leaving ~15.6 GB free) |

---

## 7. Conclusions and Recommendations for EXP-04

1. **WavLM Base Plus is a decisive upgrade:** Frozen WavLM embeddings with a simple regularized linear classifier achieve **65.6% accuracy on unseen speakers** (an 18.7% absolute UAR improvement over handcrafted features).
2. **Mean-only pooling is sufficient for production:** At 768 dimensions, temporal mean pooling achieves 57.8% UAR vs 57.5% for 1,536-dimensional concatenation, cutting embedding dimensionality in half.
3. **Primary Remaining Frontier (EXP-04):**
   - **Sad vs. Calm and Sad vs. Neutral resolution:** Sad remains the lowest performing class (46.9% recall) due to overlapping low-arousal prosodic envelopes.
   - **Acoustic + SSL Hybridization:** Investigating whether concatenating key handcrafted prosody features (`f0_std`, `rms_median`, `f0_voiced_ratio`) with WavLM embeddings resolves subtle valence ambiguities.
   - **Cross-Dataset Generalization:** Testing WavLM representations on spontaneous speech or alternative corpora.
