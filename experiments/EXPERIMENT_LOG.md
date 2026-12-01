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
| **EXP-03** | 2026-11-21 | Pretrained Speech SSL Benchmark vs Handcrafted Baseline | Frozen WavLM Base Plus Embeddings (1536d / 768d) + Linear Probe / SVM | RAVDESS (Identical 5-Fold Folds & 2×2 Matrix) | **LogReg UAR: 0.6574 ± 0.0314** (Acc: 0.6560) \| **True CI: 43.06% Acc** | Completed & Validated |
| **EXP-04** | 2026-11-23 | Hybrid Acoustic Intelligence: Frozen WavLM + Handcrafted Prosody | WavLM (768d/1536d) + 4 Prosodic Descriptors (f0_std, rms_median, f0_voiced_ratio, spec_flux_mean) | RAVDESS 5-Fold CV + Telephony Track | **LogReg UAR: 0.6606 ± 0.0438** (+0.32% vs SSL, $p=0.5400$, not sig) | Completed & Validated |
| **EXP-05** | 2026-11-24 | Layer-Wise WavLM Paralinguistic Probing & Temporal Modeling | Frozen WavLM Layers 0–12 (Mean, Std, Concat) + Temporal Slices (K=1..4) | RAVDESS 5-Fold CV + Nested CV + Telephony Track | **Nested CV UAR: 0.7643** (Acc: 0.7632) \| **Peak Layer 5 UAR: 0.7684 ± 0.0442** | Completed & Validated |
| **EXP-06D**| 2026-11-29 | Independent OOD Validation & Threshold Forensics | Layer 5 Concat + OOD Centroid & Silence Gate Audit | RAVDESS 5-Fold CV + Reconstructed Protocol | **Proto A: 92.22% Acc Rate \| Proto B: 95.62%** (Historical 92.92% downgraded to exploratory) | Completed & Audited |
| **EXP-06E**| 2026-11-29 | Robust Acoustic Input & OOD Intelligence | Acoustic Integrity Gate + Safe Bounded Norm + 4 OOD Geometries (Cosine/Euc/PCA/Maha) | Reconciled 5-Fold CV + 12-Sample Challenge Set | **Cosine In-Domain: 93.13% ± 4.02% \| Noise FA: 0.00% \| FRR: 1.32%** | Completed & Validated |

---

## Detailed Experiment Logs

### EXP-05: Layer-Wise WavLM Paralinguistic Probing & Temporal Modeling
- **Date:** 2026-11-24
- **Research Question:** Does paralinguistic affect reside predominantly in intermediate Transformer layers rather than the final task-agnostic layer, and does temporal segmentation pooling capture non-stationary emotional trajectories?
- **Architecture Probed:** `microsoft/wavlm-base-plus` (Layer 0 Post-CNN + Layers 1–12 Transformer Encoder Blocks, 94.4M parameters, frozen).
- **Embeddings:** Extracted all 13 layers unpadded (Mean, Std, Concat, and Segments $K=2, 3, 4$) in a single forward pass (84.3 ms/clip). Storage: 230 MB total.
- **Key Results (5-Fold Speaker-Independent CV):**
  - **Layer 0 (Post-CNN, Concat):** Accuracy = 60.03% | UAR = 59.61%
  - **Layer 1 (Transformer 1, Concat):** Accuracy = 71.40% | UAR = 70.47%
  - **Layer 5 (Peak Intermediate, Concat):** **Accuracy = 77.20 ± 3.93% | Macro F1 = 76.60% | UAR = 76.84 ± 4.42%** (+11.10% absolute UAR over Layer 12)
  - **Layer 6 (Peak Intermediate, Mean):** Accuracy = 75.90 ± 1.87% | UAR = 75.73 ± 2.39%
  - **Layer 12 (Final Layer, EXP-03 Reference):** Accuracy = 65.60 ± 3.01% | Macro F1 = 64.80% | UAR = 65.74 ± 3.71%
- **Nested Grouped Cross-Validation (Unbiased Layer Selection):**
  - Inner 4-fold CV selected Layer 5 or Layer 6 across all 5 outer folds.
  - Held-out generalization: **Accuracy = 76.32% | Macro F1 = 75.78% | UAR = 76.43%** (+10.69% UAR over Layer 12).
- **Targeted Affective Boundary Breakthrough:**
  - Sad vs. Calm: Confusions dropped from 54 (Layer 12) to **44 in Layer 5** (18.5% reduction).
  - Angry vs. Disgust: Confusions plummeted from 49 (handcrafted) / 19 (Layer 12) down to **10–11 in Layers 5–7** (47.4% reduction).
  - Happy vs. Fearful: Confusions dropped from 60 (handcrafted) to **10 in Layer 6** (83.3% reduction).
- **Temporal Segmentation:**
  - Layer 6 $K=4$ segments (3072d) achieved **77.05% Accuracy | 76.89% UAR** (+1.16% over global mean), confirming emotional trajectory dynamics.
- **Full 5-Fold Telephony & Acoustic Robustness:**
  - Resampled 8 kHz: Layer 6 UAR = **75.14%** (-0.02% vs clean, zero degradation) vs Layer 12 UAR = 62.75% (-2.99%).
  - Telephone Bandpass (300–3400 Hz): Layer 6 UAR = **71.27%** (-3.89%) vs Layer 12 UAR = 60.66% (-5.08%).
  - Additive Noise (+20 dB SNR): Layer 6 UAR = **54.34%** vs Layer 12 UAR = 41.76% (+12.58% higher).
- **Conclusion:** Intermediate layers (Layers 4–7) contain the primary locus of paralinguistic intelligence in WavLM Base Plus. The final layer discards acoustic nuance to predict invariant phonetic tokens. Probing Layer 5/6 achieves >76.8% UAR without fine-tuning.

---

## Detailed Experiment Logs

### EXP-04: Hybrid Acoustic Intelligence Benchmark
- **Date:** 2026-11-23
- **Research Question:** Does augmenting frozen WavLM Base Plus representations with explicit handcrafted prosodic features improve speaker-independent emotion recognition, resolve Sad vs Calm confusions, or improve telephony robustness?
- **Features Evaluated:**
  - `Handcrafted_77d`: 77 eGeMAPS-style acoustic features
  - `WavLM_Mean_768d`: 768-dim temporal mean pooling
  - `WavLM_Concat_1536d`: 1,536-dim mean + standard deviation pooling
  - `Prosody_4d`: `f0_std`, `rms_median`, `f0_voiced_ratio`, `spec_flux_mean`
  - `Hybrid_Mean_Prosody_772d`: 768d + 4d
  - `Hybrid_Concat_Prosody_1540d`: 1536d + 4d
- **Key Results (5-Fold Speaker-Independent CV):**
  - **Handcrafted Baseline (SVM RBF):** UAR = 46.98 ± 3.92% (Accuracy = 48.12%)
  - **Prosody Only (LogReg):** UAR = 30.84 ± 5.04% (Accuracy = 29.18%, Chance = 12.5%)
  - **WavLM Mean (LogReg):** UAR = 64.41 ± 2.99% (Accuracy = 64.42%)
  - **Hybrid Mean (LogReg):** UAR = 64.70 ± 2.82% (Accuracy = 64.67%, +0.29% over Mean)
  - **WavLM Concat (LogReg):** UAR = 65.74 ± 3.71% (Accuracy = 65.60%)
  - **Hybrid Concat (LogReg):** **UAR = 66.06 ± 4.38% (Accuracy = 66.03%, +0.32% over SSL)**
- **Statistical Significance (Grouped Actor Bootstrap, 1,000 resamples):**
  - Paired $\Delta$ (Hybrid - WavLM): +0.30% with 95% CI [-0.65%, +1.11%]
  - Two-tailed $p = 0.5400$ ($P(\text{Hybrid} > \text{WavLM}) = 0.7300$). Not statistically significant.
- **Targeted Affective Boundaries:**
  - Sad vs. Calm: 54 confusions in WavLM alone vs. 55 in Hybrid. Prosody failed to resolve low-arousal boundary.
  - Happy vs. Fearful: 13 confusions in WavLM alone vs. 14 in Hybrid.
- **Leave-One-Out Feature Ablation:**
  - Dropping `f0_std`: UAR = 66.13% (+0.07% vs full hybrid)
  - Dropping `f0_voiced_ratio`: UAR = 66.22% (+0.16% vs full hybrid)
  - Dropping `rms_median`: UAR = 65.98% (-0.08% vs full hybrid)
  - Dropping `spec_flux_mean`: UAR = 65.94% (-0.12% vs full hybrid)
- **Factorial Content Invariance (EXP-02-V2 Matrix):**
  - C4 True CI Accuracy: 46.73 ± 1.98% (UAR: 46.88%) vs 46.32% for WavLM alone (Retention: 83.70%).
- **Telephony Robustness Track:**
  - Clean 16 kHz: 72.19% UAR (WavLM) / 73.44% UAR (Hybrid)
  - Telephone Bandpass (300-3400 Hz): 68.44% UAR (-3.75% drop)
  - Resampled 8 kHz: 70.00% UAR (-2.19% drop)
  - Noise (+20 dB SNR): 42.50% UAR (-29.69% drop)
  - Noise (+10 dB SNR): 20.62% UAR (-51.57% catastrophic drop)
- **Conclusion:** Concatenating global scalar prosodic descriptors with frozen WavLM yields a minor +0.32% UAR gain that fails statistical significance ($p = 0.54$). WavLM already internally represents pitch and harmonic structure; future efforts should focus on intermediate layer probing or adapter fine-tuning rather than static scalar feature concatenation.

---

## Detailed Experiment Logs

### EXP-03: Frozen WavLM Base Plus Representation Benchmark
- **Date:** 2026-11-21
- **Research Question:** Does a pretrained self-supervised speech representation (`microsoft/wavlm-base-plus`) outperform handcrafted acoustic features on unseen speakers and retain content invariance?
- **Model Checkpoint:** `microsoft/wavlm-base-plus` (94.4M parameters, frozen backbone, zero fine-tuning).
- **Embeddings:** Extracted unpadded single-clip contextual embeddings: Mean (768d), Std (768d), and Concat (1536d).
- **Latency & Resource Cost:** Extraction completed in 104.70 seconds (72.71 ms / clip) on Apple M4 CPU. Storage draw: 378 MB model + 18.0 MB embeddings.
- **Results (Speaker-Independent 5-Fold Cross-Validation, EXP-01 Protocol):**
  - **Logistic Regression ($C=1.0$):** **Accuracy = 0.6560 ± 0.0301 | Macro F1 = 0.6558 | UAR = 0.6574** (+18.76 percentage points UAR over handcrafted baseline).
  - **Linear SVM ($C=1.0$):** Accuracy = 0.5960 ± 0.0212 | Macro F1 = 0.5950 | UAR = 0.5959 (+12.61 percentage points UAR over handcrafted).
  - **SVM (RBF Kernel, $C=2.0$):** Accuracy = 0.5777 ± 0.0285 | Macro F1 = 0.5621 | UAR = 0.5748 (+10.50 percentage points UAR over handcrafted SVM).
- **Content-Invariance (2×2 Factorial Matrix, EXP-02-V2 Protocol):**
  - C1 (Within-Spk, Within-Stmt): 0.6389
  - C2 (Within-Spk, Cross-Stmt): 0.6389
  - C3 (Cross-Spk, Within-Stmt): 0.4972 (+5.55% over handcrafted)
  - C4 (Cross-Spk, Cross-Stmt True CI): **0.4306 ± 0.0190 (UAR = 0.4219)** (+1.95% over handcrafted)
  - Lexical Retention Ratio: **86.60%** ($43.06 / 49.72$).
- **Demographic Disparity:**
  - Female Accuracy: **62.08%** (vs 55.28% handcrafted)
  - Male Accuracy: **53.33%** (vs 40.97% handcrafted)
  - Gender gap compressed from 14.31% to 8.75%.
- **Conclusion:** WavLM Base Plus representations are linearly separable and provide an unambiguous paralinguistic leap (+18.8% UAR) over handcrafted features on unseen speakers, while retaining solid content invariance across novel sentences.

---

### EXP-06E: Robust Acoustic Input & OOD Intelligence
- **Date:** 2026-11-29
- **Research Question:** Can we design an acoustic integrity and out-of-distribution detection system that mathematically prevents isotropic noise false acceptances, eliminates noise-amplifying blind peak normalization, and reliably rejects non-speech and out-of-domain audio without discarding genuine speech?
- **Key Vulnerabilities Addressed:**
  1. *Threshold Contamination:* Historical $45.0/54.0$ thresholds fit on all 24 actors simultaneously.
  2. *Isotropic Noise Trap:* In 1536D, isotropic noise norm $\approx \sqrt{1536} \approx 39.2 < 44.58$ produces a 100% false acceptance rate under Euclidean distance.
  3. *Blind Peak Normalization:* $y = y / \text{max\_abs}$ amplified ambient room tone by $111.6\times - 831\times$.
- **Methodology & Key Results:**
  - **Acoustic Integrity Gate:** Enforces DC removal, minimum energy floor (Peak $\ge 0.005$, RMS $\ge 0.0005$), clipping limit ($\le 2\%$), adaptive energy VAD (duration $\ge 0.4$s, fraction $\ge 15\%$), and spectral centroid variance ($> 50,000$). Valid speech receives bounded digital gain capped at $+18\text{ dB}$ ($8.0\times$).
  - **OOD Algorithm Comparison (5-Fold Reconciled CV):**
    - **Cosine Distance:** **93.13% $\pm$ 4.02% In-Domain Acceptance | 1.32% FRR | 0.00% Noise False Acceptance** (Noise dist $0.998 \gg \tau_{\text{out}} = 0.042$). Mathematically recommended.
    - **Euclidean Centroid:** 92.33% Acceptance | 1.47% FRR | 100.00% Noise False Acceptance (Vulnerable).
    - **PCA Subspace Residual ($k=16$):** 81.22% Acceptance | 8.63% FRR (Penalizes speaker individuality).
    - **Shrinkage Mahalanobis (Ledoit-Wolf):** 0.00% Acceptance | 100.00% FRR (Curse of dimensionality $N=1140 < D=1536$ overfits training subspace).
  - **Curated 12-Audio Challenge Evaluation:**
    - Digital silence & low-volume speech: Rejected before WavLM as `INVALID_AUDIO`.
    - Room rumble & synthetic music: Rejected before WavLM as `NO_SPEECH_DETECTED`.
    - 15s long narration: Rejected by physical duration gate as `INVALID_AUDIO`.
    - Mathematics narration: Cleanly rejected by Cosine distance as `OUT_OF_DISTRIBUTION` ($d = 0.2957 \gg 0.042$), directly resolving the 99.9% SAD error.
    - Telephony-band speech: Flagged as `UNCERTAIN` ($d = 0.0357$).
    - In-domain held-out Actor 24: Accepted as `IN_DISTRIBUTION` ($d = 0.0095$).
- **Conclusion:** Cosine distance on unit-normalized representations solves the isotropic high-dimensional noise vulnerability while preserving $\ge 93\%$ speaker-independent speech coverage. A front-end acoustic integrity gate safely blocks physical corruption, stationary noise, and music before neural network feature extraction.

