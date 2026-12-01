# EXP-04: Hybrid Acoustic Intelligence Research Report
**Frozen WavLM Base Plus Representations Combined with Handcrafted Prosodic Descriptors**

- **Date:** 2026-11-23
- **Author:** Senior Speech ML Researcher & ML Systems Engineer
- **Experiment ID:** EXP-04
- **Corpus:** RAVDESS Speech (1,440 recordings, 24 professional actors, 8 affective states)
- **Primary Model:** `microsoft/wavlm-base-plus` (94.4M parameters, frozen) + Handcrafted Prosody
- **Hardware Platform:** Apple MacBook Pro M4 (16 GB unified memory, macOS)
- **Reference Baselines:** EXP-01 Audited Handcrafted Baseline (46.98% UAR) & EXP-03 Frozen WavLM (65.74% UAR)

---

## Executive Summary

EXP-04 investigated the core scientific hypothesis: **Does explicitly augmenting self-supervised speech representations (WavLM Base Plus) with domain-specific prosodic features improve speaker-independent affective state classification?**

We evaluated four explicit prosodic descriptors inspired by clinical paralinguistic research (`f0_std`, `rms_median`, `f0_voiced_ratio`, `spec_flux_mean`) combined with frozen 768-dimensional WavLM Mean embeddings and 1,536-dimensional WavLM Concat (Mean + Std) embeddings across the identical, audited 5-fold speaker-independent partitions from EXP-01/EXP-03.

### Headline Findings:
1. **Marginal, Statistically Non-Significant Global Gain:**  
   Hybridization with Logistic Regression increased unweighted average recall from **65.74% ± 3.71% (WavLM Concat alone)** to **66.06% ± 4.38% (Hybrid Concat)** — an absolute gain of **+0.32 percentage points**. However, a 1,000-iteration grouped actor bootstrap revealed that this difference is **not statistically significant** ($p = 0.5400$, 95% CI: $[-0.65\%, +1.11\%]$).
2. **Failure to Resolve Low-Arousal Confusions (Sad vs. Calm):**  
   Contrary to the initial hypothesis, explicit pitch and energy summary statistics did **not** resolve the Sad vs. Calm confusion boundary (54 mutual confusions in WavLM alone vs. 55 in Hybrid). In scripted speech, actors deliver both states with low acoustic energy and flat pitch contours; WavLM's contextual frame attention already models this dynamic.
3. **Feature Redundancy Revealed by Ablation:**  
   Leave-one-out feature ablation demonstrated that `f0_std` and `f0_voiced_ratio` contribute zero or slightly negative marginal value (+0.07% and +0.16% UAR when dropped). Only `spec_flux_mean` and `rms_median` preserved marginal utility (-0.12% and -0.08% when removed).
4. **Telephony Resilience vs. Noise Vulnerability:**  
   Under a controlled 300–3,400 Hz telephone bandpass simulation, WavLM degraded by only **-3.75% UAR** (68.44% vs. 72.19% clean Fold 1), and 8 kHz resampling yielded **70.00% UAR**, proving strong telephone-band spectral robustness. However, additive noise caused catastrophic degradation (42.50% at +20 dB SNR, 20.62% at +10 dB SNR).

---

## 1. Feature Representations & Alignment Integrity

All representations were strictly indexed by `original_filename` to resolve directory traversal order discrepancies between `ravdess_features.csv` and `embedding_manifest.csv`. All 1,440 recordings, actor IDs, statements, and 5-fold CV splits matched with zero actor leakage.

| Representation | Source | Dimension | Finite & Null Checks |
| :--- | :--- | :---: | :---: |
| **Handcrafted Baseline** | 77 eGeMAPS-style acoustic features | 77 | 100% Finite, 0 Nulls |
| **WavLM Mean** | Frozen WavLM temporal mean | 768 | 100% Finite, 0 Nulls |
| **WavLM Concat** | Frozen WavLM temporal mean + temporal std | 1536 | 100% Finite, 0 Nulls |
| **Prosody Only** | `f0_std`, `rms_median`, `f0_voiced_ratio`, `spec_flux_mean` | 4 | 100% Finite, 0 Nulls |
| **Hybrid Mean** | WavLM Mean (768) + Prosody (4) | 772 | 100% Finite, 0 Nulls |
| **Hybrid Concat** | WavLM Concat (1536) + Prosody (4) | 1540 | 100% Finite, 0 Nulls |

---

## 2. Phase 2: Controlled Classification Benchmark (5-Fold CV)

All learned preprocessing (`StandardScaler`) was strictly fitted only on training folds. Classifiers utilized `class_weight='balanced'` to account for neutral class sample proportions (96 samples vs. 192 for other emotions).

| Representation | Classifier | Accuracy | Macro F1 | Unweighted Average Recall (UAR) | $\Delta$ vs. Handcrafted Baseline |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Handcrafted Baseline (77d)** | Logistic Regression | 46.72 ± 3.35% | 44.61% | 46.09 ± 1.66% | -0.89% |
| **Handcrafted Baseline (77d)** | Linear SVM | 47.18 ± 3.94% | 44.91% | 46.27 ± 2.86% | -0.71% |
| **Handcrafted Baseline (77d)** | SVM (RBF) | 48.12 ± 4.08% | 46.21% | 46.98 ± 3.92% | Baseline (0.00%) |
| **Prosody Only (4d)** | Logistic Regression | 29.18 ± 4.31% | 25.89% | 30.84 ± 5.04% | -16.14% (Chance=12.5%) |
| **Prosody Only (4d)** | SVM (RBF) | 29.45 ± 3.20% | 28.08% | 30.41 ± 3.17% | -16.57% |
| **WavLM Mean (768d)** | Logistic Regression | 64.42 ± 2.95% | 63.50% | 64.41 ± 2.99% | +17.43% |
| **WavLM Mean (768d)** | SVM (RBF) | 57.63 ± 3.44% | 56.24% | 57.78 ± 3.66% | +10.80% |
| **Hybrid Mean (772d)** | Logistic Regression | 64.67 ± 2.70% | 63.71% | 64.70 ± 2.82% | +17.72% (+0.29% over Mean) |
| **Hybrid Mean (772d)** | SVM (RBF) | 58.10 ± 3.34% | 56.59% | 58.16 ± 3.81% | +11.18% (+0.38% over Mean) |
| **WavLM Concat (1536d)** | Linear SVM | 59.60 ± 2.10% | 58.64% | 59.59 ± 2.63% | +12.61% |
| **WavLM Concat (1536d)** | SVM (RBF) | 57.77 ± 2.85% | 56.21% | 57.48 ± 2.40% | +10.50% |
| **WavLM Concat (1536d)** | **Logistic Regression** | **65.60 ± 3.01%** | **64.80%** | **65.74 ± 3.71%** | **+18.76% (Best SSL)** |
| **Hybrid Concat (1540d)** | Linear SVM | 60.38 ± 2.37% | 59.19% | 60.21 ± 3.24% | +13.23% |
| **Hybrid Concat (1540d)** | SVM (RBF) | 58.38 ± 3.17% | 56.91% | 58.19 ± 2.83% | +11.21% |
| **Hybrid Concat (1540d)** | **Logistic Regression** | **66.03 ± 3.53%** | **65.26%** | **66.06 ± 4.38%** | **+19.08% (+0.32% over SSL)** |

---

## 3. Phase 3: Targeted Emotion Analysis & Feature Ablations

### Analysis of Confusable Emotion Pairs (Out-of-Fold Logistic Regression)
We analyzed the four critical boundary pairs:

| Representation | Sad $\leftrightarrow$ Calm (Low Arousal) | Sad $\leftrightarrow$ Neutral (Depressive separation) | Happy $\leftrightarrow$ Fearful (Arousal-Valence crossover) | Angry $\leftrightarrow$ Disgust (High Arousal Negative) |
| :--- | :---: | :---: | :---: | :---: |
| **Handcrafted 77d** | 60 | 37 | 60 | 49 |
| **WavLM Mean 768d** | 53 | 31 | 21 | 23 |
| **WavLM Concat 1536d** | **54** | **30** | **13** | **19** |
| **Hybrid Mean 772d** | 51 | 33 | 21 | 23 |
| **Hybrid Concat 1540d** | **55** | **31** | **14** | **20** |

*Scientific Takeaway:* Concatenating summary prosodic features does **not** alleviate the Sad vs. Calm bottleneck (55 confusions vs. 54). WavLM alone reduced the Happy vs. Fearful confusion by 78.3% relative to the acoustic baseline (13 vs. 60 errors), and the addition of prosody provides no further separation.

### Leave-One-Out Feature Ablation
Ablation on `Hybrid_Concat_Prosody_1540d` with Logistic Regression across the 5 speaker-independent folds:

| Configuration | Features Retained | Mean UAR | $\Delta$ vs. Full Hybrid (66.06%) | Interpretation |
| :--- | :--- | :---: | :---: | :--- |
| **Full Hybrid (1540d)** | All 4 prosody features | 66.06% | 0.00% | Reference hybrid |
| **Drop `f0_std`** | `rms_median`, `f0_voiced_ratio`, `spec_flux_mean` | **66.13%** | **+0.07%** | Redundant/Noisy; removing improves UAR |
| **Drop `f0_voiced_ratio`**| `f0_std`, `rms_median`, `spec_flux_mean` | **66.22%** | **+0.16%** | Redundant; removing improves UAR |
| **Drop `rms_median`** | `f0_std`, `f0_voiced_ratio`, `spec_flux_mean` | 65.98% | -0.08% | Slight positive contribution |
| **Drop `spec_flux_mean`** | `f0_std`, `rms_median`, `f0_voiced_ratio` | 65.94% | -0.12% | Strongest individual prosodic contributor |

---

## 4. Phase 4: EXP-02-V2 2x2 Factorial Content-Invariance Matrix

Evaluated using Actor Group A (01–12) and Actor Group B (13–24) across Statement 1 ("Kids are talking by the door") and Statement 2 ("Dogs are sitting by the door"):

| Condition | Description | WavLM Concat (1536d) | Hybrid Concat (1540d) |
| :--- | :--- | :---: | :---: |
| **C1** | Within-Speaker, Within-Statement (Ceiling) | 71.70% | 71.70% |
| **C2** | Within-Speaker, Cross-Statement | 58.90% | 59.40% |
| **C3** | Cross-Speaker, Within-Statement | 55.60% | 55.80% |
| **C4 (True CI)** | **Cross-Speaker, Cross-Statement (4 Permutations)** | **46.32 ± 2.14%** (UAR: 46.29%) | **46.73 ± 1.98%** (UAR: 46.88%) |
| **Lexical Retention** | $C4 / C3$ | **83.37%** | **83.70%** |

*Takeaway:* The hybrid representation achieved +0.41% higher true cross-speaker cross-statement accuracy (46.73% vs. 46.32%), indicating that adding prosody slightly stabilizes lexical transfer under novel speakers, but the effect is modest.

---

## 5. Phase 5: Statistical Reliability & Grouped Actor Bootstrap

To avoid treating the 5 cross-validation folds as 5 independent data points, we implemented a cluster bootstrap resampling procedure at the speaker level ($N = 24$ actors, 1,000 iterations):

- **WavLM Concat Mean UAR:** 65.58% (95% Bootstrap CI: **[61.26%, 70.31%]**)
- **Hybrid Concat Mean UAR:** 65.88% (95% Bootstrap CI: **[61.13%, 70.51%]**)
- **Paired Difference ($\text{UAR}_{\text{Hybrid}} - \text{UAR}_{\text{WavLM}}$):** **+0.30%** (95% Bootstrap CI: **[-0.65%, +1.11%]**)
- **Bootstrap Hypothesis Test ($P(\text{Hybrid} > \text{WavLM})$):** **0.7300**
- **Two-Tailed p-value:** **$p = 0.5400$**

*Scientific Conclusion:* Because the 95% confidence interval of the paired difference $[-0.65\%, +1.11\%]$ brackets zero and $p = 0.5400 > 0.05$, **we fail to reject the null hypothesis**. Combining simple summary prosodic features with frozen WavLM does not yield a statistically significant improvement over WavLM alone on RAVDESS.

---

## 6. Phase 6: Telephony & Acoustic Degradation Track

We evaluated controlled acoustic degradation on Fold 1 (300 test utterances, Actors 01–05) trained on clean Folds 2–5 (1,140 utterances):

| Degradation Condition | Acoustic Filter Specification | WavLM Concat UAR | Hybrid Concat UAR | $\Delta$ (Hybrid vs. WavLM) | Performance Drop vs. Clean |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Clean 16 kHz** | Uncompressed studio reference | 72.19% | 73.44% | +1.25% | Baseline |
| **Telephone Bandpass** | 300–3,400 Hz 4th-order Butterworth | 68.44% | 67.81% | -0.63% | -3.75% (WavLM) / -5.63% (Hybrid) |
| **Resampled 8 kHz** | Anti-aliased downsampling to 8 kHz, upsampled to 16 kHz | 70.00% | 70.31% | +0.31% | -2.19% (WavLM) / -3.13% (Hybrid) |
| **Noise (+20 dB SNR)** | Additive Gaussian white noise | 42.50% | 42.50% | 0.00% | -29.69% |
| **Noise (+10 dB SNR)** | Additive Gaussian white noise | 20.62% | 21.88% | +1.26% | -51.57% (Catastrophic) |

*Key Findings on Robustness:*
1. **Narrowband Telephone Resilience:** Filtering out audio below 300 Hz and above 3,400 Hz resulted in only a minor 3.75% degradation for WavLM. WavLM Base Plus utilizes multi-layer convolutional feature extraction that retains fundamental affective cues in the 300–3,400 Hz band.
2. **Noise Brittleness:** Pretrained SSL representations without noise augmentation are highly sensitive to additive broadband noise, losing over half their discriminative power at +10 dB SNR.

---

## 7. Answers to Final Research Questions

1. **Does hybridization outperform WavLM alone?**  
   Numerically yes (+0.32% UAR in 5-fold CV), but **statistically no** ($p = 0.54$, 95% CI: $[-0.65\%, +1.11\%]$).
2. **Does it improve Sad versus Calm discrimination?**  
   **No.** Total misclassifications between Sad and Calm were 54 in WavLM alone and 55 in the hybrid model.
3. **Which prosodic features contribute useful information?**  
   `spec_flux_mean` (spectral dynamism) and `rms_median` (energy) provide minor positive value, while `f0_std` and `f0_voiced_ratio` are redundant with WavLM's internal representations.
4. **Does the improvement persist on unseen speakers?**  
   The hybrid model achieved 46.73% cross-speaker cross-statement accuracy (vs. 46.32% for WavLM), showing consistent but marginal stability under unseen actors.
5. **Does cross-statement performance improve?**  
   Yes, slightly (+0.41% C4 accuracy, lexical retention ratio increased from 83.37% to 83.70%).
6. **How does telephony degradation affect performance?**  
   Telephone bandpass filtering (300–3,400 Hz) causes modest degradation (-3.75% UAR), whereas additive noise causes severe degradation (-29.69% at +20 dB SNR).
7. **What are the resource and latency costs?**  
   Computing the 4 prosodic features via pYIN and librosa adds ~180 ms per clip, whereas WavLM forward pass takes ~70 ms on Apple Silicon. The prosodic pipeline increases latency by 2.5x without providing statistically significant gains.
8. **What should EXP-05 investigate?**  
   Rather than global scalar feature fusion, EXP-05 should investigate **WavLM Layer-Wise Probing and Weighted Sum Pooling** or lightweight **Adapter / LoRA Fine-Tuning** to extract optimal paralinguistic representations directly from intermediate Transformer layers (layers 4–8) where affective information is maximally concentrated.
