# EXP-03: Frozen WavLM Base Plus Representation Benchmark — Execution Log

**Date:** 2026-11-21  
**Model:** `microsoft/wavlm-base-plus` (Revision: default/main)  
**Architecture:** 12 Transformer encoder layers, hidden size 768, 12 attention heads, 94,381,936 parameters  
**Audio Input:** 16,000 Hz, single-channel (mono), amplitude peak-normalized  
**Evaluation Mode:** Strict frozen inference (`torch.inference_mode()`, `requires_grad = False`)  
**Pooling Configurations:**
1. Temporal Mean Pooling (768 dimensions)
2. Temporal Standard Deviation Pooling (768 dimensions)
3. Concatenated Mean + Standard Deviation Pooling (1,536 dimensions)

---

## 1. Resource Preflight & Execution Verification

- **Host Architecture:** Apple Silicon M4, 16 GB Unified RAM
- **Disk Space Available:** ~15.6 GiB available on `/System/Volumes/Data`
- **PyTorch Version:** 2.15.0
- **Transformers Version:** 5.23.0
- **Model Load Time:** 2.91s
- **Total Extraction Duration (1,440 clips):** 104.70s (72.71 ms / clip)
- **Extracted Datasets:**
  - `datasets/processed/wavlm_embeddings/mean_embeddings.npy` (1,440 × 768 float32, 4.42 MB)
  - `datasets/processed/wavlm_embeddings/std_embeddings.npy` (1,440 × 768 float32, 4.42 MB)
  - `datasets/processed/wavlm_embeddings/concat_embeddings.npy` (1,440 × 1,536 float32, 8.85 MB)
  - `datasets/processed/wavlm_embeddings/embedding_manifest.csv` (1,440 records)

---

## 2. Experimental Benchmark Results

### 2.1 5-Fold Speaker-Independent CV (EXP-01 Protocol)

| Feature Representation | Classifier | Accuracy (Mean ± Std) | Macro F1 (Mean ± Std) | UAR (Mean ± Std) |
| :--- | :--- | :--- | :--- | :--- |
| **Handcrafted Baseline (77d)** | Logistic Regression | 0.4678 ± 0.0339 | 0.4467 ± 0.0211 | 0.4616 ± 0.0167 |
| **Handcrafted Baseline (77d)** | SVM (RBF Kernel) | 0.4812 ± 0.0408 | 0.4621 ± 0.0376 | 0.4698 ± 0.0392 |
| **WavLM Base Plus (1,536d)** | **Logistic Regression** | **0.6560 ± 0.0301** | **0.6558 ± 0.0315** | **0.6574 ± 0.0314** |
| **WavLM Base Plus (1,536d)** | **Linear SVM** | **0.5960 ± 0.0212** | **0.5950 ± 0.0208** | **0.5959 ± 0.0221** |
| **WavLM Base Plus (1,536d)** | **SVM (RBF Kernel)** | **0.5777 ± 0.0285** | **0.5621 ± 0.0273** | **0.5748 ± 0.0287** |

### 2.2 Factorial Content-Invariance Matrix (EXP-02-V2 Protocol)

- **Condition 1 (Within-Speaker, Within-Statement Ceiling):** Acc = **0.6389** | UAR = **0.6302**
- **Condition 2 (Within-Speaker, Cross-Statement):** Acc = **0.6389** | UAR = **0.6328**
- **Condition 3 (Cross-Speaker, Within-Statement Pure Speaker Shift):** Acc = **0.4972** | UAR = **0.4974**
- **Condition 4 (Cross-Speaker, Cross-Statement True Content Invariance):** Acc = **0.4306 ± 0.0190** | UAR = **0.4219 ± 0.0182**
- **WavLM Lexical Transfer Retention Ratio:** **86.60%** ($43.06\% / 49.72\%$)

### 2.3 Key Error Reductions vs Handcrafted Baseline
- Sad misclassified as Calm: 38 (handcrafted) → **32 (WavLM)**
- Calm misclassified as Sad: 30 (handcrafted) → **24 (WavLM)**
- Happy misclassified as Fearful: 35 (handcrafted) → **24 (WavLM)**
- Fearful misclassified as Happy: 17 (handcrafted) → **9 (WavLM)**
