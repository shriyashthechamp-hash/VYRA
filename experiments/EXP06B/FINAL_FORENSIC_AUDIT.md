# FINAL FORENSIC REPRODUCIBILITY AUDIT: EXP-06B (TEMPORAL MODELLING)

**Auditor:** Senior ML Research Engineer & Independent Forensic Auditor  
**Date:** November 2026  
**Audited Target:** VYRA EXP-06B (`experiments/EXP06B/`)  
**Audited Code:** `experiments/EXP06B/run_exp06b_temporal.py`, `src/features/extract_frame_sequences.py`  
**Audited Artifacts:**
- `experiments/EXP06B/results.json`
- `experiments/EXP06B/paired_predictions.csv`
- `experiments/EXP06B/fold_metrics.csv`
- `experiments/EXP06B/architecture_details.md`
- `experiments/EXP06B/EXP06B_TEMPORAL_REPORT.md`
- `experiments/EXP06B/plots/`
- `experiments/EXP06B/tests/test_temporal_models.py`

---

## 1. AUDIT VERDICT: PASS WITH QUALIFICATIONS

The EXP-06B experiment successfully achieves forensic reproducibility. All reported performance metrics, fold-wise breakdowns, confusion matrices, and bootstrap statistics replicate to the exact decimal place directly from the saved prediction tables and feature representations. Outer test partitions were strictly held out, and zero actor leakage occurred.

The audit awards a verdict of **PASS WITH QUALIFICATIONS** based on three specific methodological considerations that must be formally documented:
1. **Pre-Experimental Layer Space Pruning:** The candidate layer pool was restricted to Layer 5 and Layer 6 based on findings from EXP-05 evaluated on the identical outer folds.
2. **Bootstrap Conditioning:** The paired cluster bootstrap estimates uncertainty conditional on the fixed, already-fitted outer-fold models and does not capture neural training variance.
3. **Head Latency Benchmark Asymmetry:** Head latency benchmarks compared batched matrix operations (divided by sample size) against single-sample sequential PyTorch forward passes near the timer noise floor.

---

## 2. SECTION-BY-SECTION FORENSIC AUDIT

### 2.1 Nested Cross-Validation Integrity
**Status: VERIFIED & CONFIRMED**

| Forensic Check | Audit Finding | Code Evidence |
| :--- | :--- | :--- |
| **Outer Partition Disjointness** | **Zero leakage.** Outer test actors never appear in the outer training partition. All 24 actors are partitioned strictly: Fold 1={1..5}, Fold 2={6..10}, Fold 3={11..15}, Fold 4={16..20}, Fold 5={21..24}. | Lines 346–355 of `run_exp06b_temporal.py` |
| **Inner Partition Disjointness** | **Zero leakage.** Inner validation folds are formed strictly by leaving out one outer training fold at a time. Inner train and inner validation actor sets are strictly disjoint. | Lines 360–374 of `run_exp06b_temporal.py` |
| **Feature Scaling Isolation** | `StandardScaler` is instantiated and fitted strictly on `X_tr` (`scaler.fit_transform(X_tr)`) and applied via `scaler.transform()` to validation and test folds in both inner and outer loops. | Lines 376–378 (inner) & Lines 427–429 (outer) |
| **Neural Class Weight Isolation** | Balanced cross-entropy weights for `TemporalCNN` and `TemporalAttentionPooling` are computed strictly from `train_labels`. | Lines 197–199 of `run_exp06b_temporal.py` |
| **Decision Rule Isolation** | Model architecture, layer selection, and temporal $K$ are selected strictly via inner-CV UAR ($M^*_k = \arg\max \text{UAR}_{\text{inner}}$). | Lines 409–417 of `run_exp06b_temporal.py` |
| **Outer Test Isolation** | Each outer test fold is evaluated **exactly once** by the selected configuration $M^*_k$. | Lines 471–482 of `run_exp06b_temporal.py` |
| **Reproduction of Nested Headline** | From `paired_predictions.csv`, `pred_Nested_Temporal_Selection` produces: Accuracy = **76.46%**, UAR = **76.11%**, Macro F1 = **75.72%**. Exactly matches `results.json` and report. | Independent audit script recomputation |

#### Qualification Regarding Selection Decisions Made from Earlier Experiments
> [!NOTE]
> **Audit Finding (Qualification 1):**  
> While the selection *between* Layer 5 and Layer 6 was executed dynamically within the inner CV, the decision to restrict candidate representations exclusively to Layers 5 and 6 (and prune Layers 0–4 and 7–12) was motivated by the outer-fold results of EXP-05 on the exact same dataset and split assignments. While computationally necessary, this represents a meta-level architectural prior derived from the test set.

---

### 2.2 Paired Statistical Analysis & Bootstrap Implementation
**Status: VERIFIED WITH QUALIFICATION**

| Check | Audit Finding | Code Evidence |
| :--- | :--- | :--- |
| **Resampling Unit** | **Actor / Speaker Cluster.** Resampling is performed with replacement over the 24 actor IDs (`np.random.choice(actors, size=n_actors, replace=True)`). Utterances from the same speaker are kept together. | Line 611 of `run_exp06b_temporal.py` |
| **Paired Evaluation** | Both candidate model $M$ and baseline $B$ are indexed by the identical resampled actor vector `boot_actors` in every iteration. | Line 612 of `run_exp06b_temporal.py` |
| **Estimand Definition** | The estimand is the expected difference in speaker-level macro-average recall: $\theta = \mathbb{E}_A [\text{UAR}_M(A) - \text{UAR}_B(A)]$. | Lines 580–589 of `run_exp06b_temporal.py` |
| **Repetition Count** | Exactly $B = 2,000$ iterations. | Line 575 of `run_exp06b_temporal.py` |
| **Comparison Baseline** | Baseline is correctly identified as `L5_Global_Concat` (76.89% UAR). | Line 593 of `run_exp06b_temporal.py` |
| **Paired Test Statistics** | `L5_Temporal_CNN` vs `L5_Global_Concat`: Mean Delta = $+0.65\%$, Wilcoxon $p = 0.4148$, $t$-test $p = 0.6137$, 95% CI $[-1.82\%, +3.00\%]$. Exactly verified. | Recomputed via `scipy.stats` |

#### Qualification Regarding Bootstrap Uncertainty Scope
> [!NOTE]
> **Audit Finding (Qualification 2):**  
> The bootstrap algorithm resamples the out-of-fold predictions produced by the *already-fitted* outer-fold models. Therefore, it estimates **sample/speaker uncertainty conditional on the fixed model parameters**. It does not refit models or re-run inner cross-validation on each resample. Consequently, it does not capture stochastic model-training variability (e.g. PyTorch random seed initialization, gradient descent trajectory, or training partition resampling variance). This is standard for inference-phase comparison but must be clearly documented.

---

### 2.3 Architecture Verification
**Status: VERIFIED & CONFIRMED**

| Component | Code Inspection | Verification Detail |
| :--- | :--- | :--- |
| **Frame Extraction** | `src/features/extract_frame_sequences.py` | Loads `microsoft/wavlm-base-plus`. Truncates model to 7 layers (`model.encoder.layers[:7]`). Extracts `hidden_states[5][0]` and `hidden_states[6][0]` as float16. Receptive field of backbone CNN is 25 ms with a stride of 20 ms (50 Hz). |
| **Segment Pooling** | `compute_segment_pooling` (lines 242–267) | Uses `np.array_split(np.arange(T), K)` on unpadded sequences. Slices are non-overlapping and contiguous. Correctly handles variable utterance lengths without zero-padding or frame truncation. |
| **Temporal 1D CNN Architecture** | `TemporalCNN` (lines 99–139) | Input: $[B, T, 768]$ $\to$ Linear(768, 128) $\to$ ReLU $\to$ Permute $[B, 128, T]$ $\to$ Conv1d(128, 64, kernel=3, padding=1) $\to$ BatchNorm1d(64) $\to$ ReLU $\to$ Masked Mean+Std Pooling $[B, 128]$ $\to$ Linear(128, 64) $\to$ ReLU $\to$ Dropout(0.25) $\to$ Linear(64, 8). |
| **True CNN Receptive Field** | Lines 111–124 | **Strictly 3 frames ($60\text{ ms}$ stride window / $65\text{ ms}$ audio support).** Preceded by frame-wise linear projection (RF=1) and followed by global statistical pooling. |
| **Temporal Attention Architecture** | `TemporalAttentionPooling` (lines 141–177) | Input: $[B, T, 768]$ $\to$ Scoring MLP: Linear(768, 64) $\to$ Tanh $\to$ Linear(64, 1) $\to$ Masked Softmax $\to$ Attention-weighted Mean (768d) + Weighted Std (768d) $\to$ Concat (1536d) $\to$ Linear(1536, 64) $\to$ ReLU $\to$ Dropout(0.25) $\to$ Linear(64, 8). |
| **Trainable Parameter Counts** | Exact Calculation | - `TemporalCNN`: $98,432 (\text{proj}) + 24,640 (\text{conv}) + 128 (\text{bn}) + 8,256 (\text{fc1}) + 520 (\text{fc2}) = \mathbf{131,976}$.<br>- `TemporalAttention`: $49,216 (\text{att1}) + 65 (\text{att2}) + 98,368 (\text{fc1}) + 520 (\text{fc2}) = \mathbf{148,169}$.<br>- Matches `results.json` and report exactly. |

---

### 2.4 Performance and Latency Verification
**Status: VERIFIED WITH QUALIFICATION**

#### Metric Recomputation
Independent recomputation of all 21 models from `paired_predictions.csv` and `fold_metrics.csv` yielded:
- **Accuracy:** 21 / 21 exact matches (0 discrepancies).
- **Macro F1:** 21 / 21 exact matches (0 discrepancies).
- **UAR:** 21 / 21 exact matches (0 discrepancies).
- **Per-Class Recall:** 168 / 168 exact matches (0 discrepancies).
- **Confusion Matrices:** 21 / 21 exact matches (0 discrepancies).
- **Outer Fold Metrics:** 105 / 105 exact matches across all outer folds (0 discrepancies).

#### Latency Benchmark Audit
Lines 495–526 of `run_exp06b_temporal.py` were audited for benchmark rigor:
```python
# Tabular Models: Batched prediction over 100 samples, repeated 50 times
X_sample = feature_dict[m][:100]
...
for _ in range(50):
    _ = clf.predict(X_scaled)
lat_ms = ((time.time() - t0) / (50 * 100)) * 1000

# Neural Models: Single-sample loop over 100 iterations
sample_fr = [l5_frames[0].float().unsqueeze(0)]
...
for _ in range(100):
    _ = mod(sample_fr[0])
lat_ms = ((time.time() - t0) / 100) * 1000
```

> [!WARNING]
> **Audit Finding (Qualification 3):**  
> 1. **Methodological Asymmetry:** Tabular models were benchmarked by computing a batched matrix multiplication over 100 samples simultaneously and dividing total elapsed time by 5,000. Neural models were benchmarked using a sequential single-sample loop over 100 iterations. Batched execution amortizes function-call overhead and memory dispatch.
> 2. **Timer Granularity Floor:** Measuring 0.001 ms (1 microsecond) using Python's `time.time()` approaches the operating system timer resolution (~1–2 microseconds on macOS).
> 3. **Head vs. Full Pipeline Latency:** Head latency (0.001–0.171 ms) represents less than 0.35% of the total audio-to-prediction inference pipeline, which is dominated by WavLM backbone feature extraction (~48.5 ms).
> 
> **Recommendation:** Future benchmarks should utilize `time.perf_counter_ns()` with single-utterance inputs (`X[i:i+1]`) over a minimum of 1,000 warm iterations, and report end-to-end latency (Audio Loading + WavLM Inference + Head Prediction) alongside head-only latency.

---

## 3. AUDIT SUMMARY TABLE

| Audit Area | Claimed in EXP-06B | Forensic Verification Result | Status |
| :--- | :--- | :--- | :---: |
| **Nested Outer Test Isolation** | Outer test partition evaluated once with zero leakage | 5/5 outer folds strictly isolated; zero actor overlap | **PASS** |
| **Nested CV Headline Score** | 76.11% UAR / 76.46% Accuracy | Reproduced to 4 decimal places from raw predictions | **PASS** |
| **Insignificance of Temporal Heads** | Delta vs L5 Concat is not statistically significant | 95% Bootstrap CI $[-1.82\%, +3.00\%]$ crosses zero ($p=0.4148$) | **PASS** |
| **Collapse of Attention Pooling** | Temporal attention drops to 54.56% UAR | Verified 54.56% (L5) and 61.00% (L6) | **PASS** |
| **Parameter Counts** | 131,976 (CNN) and 148,169 (Attention) | Exact mathematical derivation matches code | **PASS** |
| **Conv1D Receptive Field** | 3 frames ($60\text{ ms}$) | Verified in `TemporalCNN` module | **PASS** |
| **Segment Pooling Boundaries** | Unequal lengths handled cleanly | Verified via `np.array_split` | **PASS** |
| **Actor Cluster Bootstrap** | Resampling unit = actor, B=2,000 | Verified in resampling code | **PASS (QUALIFIED)** |
| **Candidate Space Definition** | Layer 5 and Layer 6 candidates | Layers 0-4 and 7-12 pruned based on EXP-05 results | **PASS (QUALIFIED)** |
| **Inference Latency Measurements** | 0.001 ms (Tabular) vs 0.171 ms (Neural) | Benchmark asymmetry and timer resolution limit noted | **PASS (QUALIFIED)** |

---

## 4. FINAL VERDICT & RECOMMENDATIONS

### Final Verdict: **PASS WITH QUALIFICATIONS**

The scientific conclusions of EXP-06B are solid, methodologically sound, and completely reproducible from source. Specifically:
- **Temporal modelling does not provide a statistically significant improvement over static Layer 5 global concatenation ($[\mu, \sigma]$).**
- **The exploratory 76.89% UAR from EXP-05 is definitively put to rest:** under strict nested CV, the unbiased temporal selection performance is **76.11% UAR**.
- **Fixed Layer 5 Global Concatenation (76.89% UAR / 77.22% Accuracy)** remains the official, defensible baseline for VYRA.

### Actionable Next Steps
1. Document the three qualifications in the master experimental changelog.
2. Freeze `experiments/EXP06B/` as a certified research milestone.
3. Advance to cross-corpus validation on external datasets (e.g. IEMOCAP, CREMA-D) using the frozen Layer 5 Global Concatenation architecture.
