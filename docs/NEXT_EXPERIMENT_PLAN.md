# Resource Audit & Next Experiment Plan: EXP-03 (Speech SSL Representation)

**Planning Date:** November 2026  
**Author:** Senior ML Research Engineer (Antigravity)  
**Host Architecture:** Apple Silicon M4 (16 GB Unified Memory, macOS 27.0.1)  

---

## 1. Physical Storage & Memory Audit

| Resource | Current Measured State | Critical Safety Limit | Risk Assessment |
| :--- | :--- | :--- | :--- |
| **Available Disk Storage** | **7.2 GiB** (`/dev/disk3s5`) | Minimum 4.0 GiB buffer required | **HIGH CONSTRAINT.** Any unmonitored dataset download or multi-checkpoint training run risks filling the disk. |
| **Unified System Memory** | **16 GB RAM** | Maximum 8.0 GB safe allocation for ML workloads | **STABLE.** Classical ML operates under 1.5 GB; SSL feature extraction must use batch size $\le 16$. |
| **Existing Dataset Footprint** | RAVDESS: 566 MB<br>CREMA-D: 29 MB<br>MSP-Podcast Cache: 4.8 GB | MSP-Podcast consumes ~67% of project storage | Cannot expand without pruning cache or external mounting. |

---

## 2. Resource-Conscious Evaluation of Pretrained Speech Models

To determine whether Self-Supervised Speech Models (SSL) improve paralinguistic intelligence over our 77-dimensional classical acoustic baseline without violating our resource limits, we profile candidate base checkpoints:

| Model Candidate | Parameter Count | PyTorch Checkpoint Size | Estimated MPS RAM Usage (Inference) | Paralinguistic Suitability | Selection Decision |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`microsoft/wavlm-base-plus`** | 94.7M | **~370 MB** | ~1.2 GB | **HIGHEST.** Explicitly trained on masked speech denoising; state-of-the-art on SUPERB emotion benchmark. | **RECOMMENDED (Primary)** |
| **`facebook/wav2vec2-base`** | 95.0M | **~380 MB** | ~1.2 GB | High for ASR, but weaker on paralinguistics than WavLM. | Alternative / Baseline |
| **`facebook/hubert-base-ls960`** | 95.0M | **~380 MB** | ~1.2 GB | Strong on acoustic clustering, intermediate affective sensitivity. | Secondary Alternative |
| **`wavlm-large` / `wav2vec2-large`** | 317M | > 1.25 GB each | > 3.5 GB | Exceeds safe disk headroom. | **PROHIBITED AT THIS STAGE** |

---

## 3. Plan for Experiment EXP-03: Frozen SSL Embedding Extraction & Linear Probe

### Research Hypothesis
*Does a self-supervised speech representation (`wavlm-base-plus`) provide superior speaker-invariant affective representations compared to handcrafted acoustic features under identical speaker-disjoint conditions?*

### Execution Blueprint
1. **Zero Fine-Tuning / Frozen Backbone Strategy:**
   - We will **NOT** perform full end-to-end backpropagation through the 95M parameter backbone.
   - We will load `microsoft/wavlm-base-plus` in `torch.inference_mode()` on Apple Silicon MPS (`torch.device("mps")` or CPU).
   - Pass all 1,440 RAVDESS WAV files through the frozen encoder.
   - Compute mean-pooling across the temporal dimension to extract a single 768-dimensional embedding vector per utterance.
   - Persist the compact embedding matrix:
     $$1440 \times 768 \times 4 \text{ bytes} \approx 4.43 \text{ MB}$$
   - Immediately unload the neural network from memory.
2. **Identical Experimental Splitting:**
   - Evaluate the 768-dimensional embeddings using the exact same 5-fold speaker-independent partitions from EXP-01.
   - Evaluate on the exact same 2x2 speaker-disjoint matrix from EXP-02-V2.
3. **Direct Scientific Comparison:**
   - Classical Handcrafted Acoustic Features (77 dims) vs. Self-Supervised WavLM Features (768 dims).
   - Compare UAR on unseen speakers.
   - Compare True Content-Invariance (Cross-Speaker, Cross-Statement).

### Disk & Memory Budget for EXP-03
- PyTorch + Transformers install: ~180 MB
- Single WavLM-base checkpoint: ~370 MB
- Extracted features CSV/Parquet: ~5 MB
- **Total Estimated Disk Draw:** **~555 MB** (leaving ~6.6 GiB safe margin).
- **Peak RAM:** ~1.8 GB.

---

## 4. Decision Gate

Before installing PyTorch and downloading `wavlm-base-plus`, user confirmation is formally requested in accordance with execution guidelines.
