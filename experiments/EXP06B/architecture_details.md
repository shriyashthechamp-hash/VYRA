# EXP-06B: TEMPORAL ARCHITECTURAL SPECIFICATIONS & PROFILES

**Project:** VYRA — Acoustic Paralinguistic Intelligence  
**Experiment:** EXP-06B (Leakage-Free Temporal Modelling)  
**Author:** ML Research Engineer  
**Date:** November 2026  

---

## 1. ARCHITECTURAL OVERVIEW

EXP-06B investigates whether capturing temporal dynamics across frame-level representations of intermediate WavLM representations (Layers 5 and 6) yields statistically defensible improvements over static global pooling.

All models operate on frozen frame-level representations:
$$H^{(l)} = [h_1, h_2, \dots, h_{T_i}] \in \mathbb{R}^{T_i \times 768}$$
where $T_i$ is the number of 20 ms frames for utterance $i$, and $l \in \{5, 6\}$.

---

## 2. DETAILED ARCHITECTURE SPECIFICATIONS

### Strategy A: Segment Pooling (Uniform Temporal Partitioning)
1. **Partitioning:** Given $T_i$ frames and segment count $K \in \{1, 2, 3, 4\}$, the frame indices $\{0, \dots, T_i - 1\}$ are partitioned into $K$ contiguous, non-overlapping slices $\{S_1, \dots, S_K\}$ such that $|S_k| \approx \lfloor T_i / K \rfloor$.
2. **Pooling Modes:**
   - **Segment Mean:**
     $$\mu_k = \frac{1}{|S_k|} \sum_{t \in S_k} h_t \in \mathbb{R}^{768}$$
     Concatenated representation: $x_{\text{seg\_mean}} = [\mu_1, \dots, \mu_K] \in \mathbb{R}^{K \cdot 768}$.
   - **Segment Mean + Std (Concat):**
     $$\sigma_k = \sqrt{\frac{1}{|S_k|} \sum_{t \in S_k} (h_t - \mu_k)^2 + \epsilon} \in \mathbb{R}^{768}$$
     Concatenated representation: $x_{\text{seg\_concat}} = [\mu_1, \sigma_1, \dots, \mu_K, \sigma_K] \in \mathbb{R}^{K \cdot 1536}$.
3. **Classification Head:** Linear classifier (Multinomial Logistic Regression with $L_2$ regularization, $C=1.0$, balanced class weighting).

---

### Strategy B: Temporal 1D Convolution (TemporalCNN)
Designed to extract local temporal acoustic contours (e.g., pitch inflections, energy bursts) across adjacent frames.

```
Input: [B, T, 768] Frame Sequences
  │
  ▼
Linear Projection: 768 -> 128  (ReLU)
  │
  ▼
Permute: [B, 128, T]
  │
  ▼
Conv1D: in_channels=128, out_channels=64, kernel_size=3, padding=1, stride=1
  │
  ▼
BatchNorm1D(64) + ReLU
  │
  ▼
Masked Global Statistics Pooling:
  - Temporal Mean: [B, 64]
  - Temporal Std:  [B, 64]
  - Concatenation: [B, 128]
  │
  ▼
Classifier MLP:
  - Linear(128, 64) -> ReLU -> Dropout(p=0.25)
  - Linear(64, 8) -> Logits
```

- **Receptive Field:** 3 frames ($3 \times 20\text{ ms} = 60\text{ ms}$ context window per kernel).
- **Total Parameters:** 131,976.
- **Optimization:** AdamW ($\text{lr}=10^{-3}$, weight decay $=10^{-4}$), Cross-Entropy loss with balanced class weights, batch size 48, 12 epochs.

---

### Strategy C: Temporal Attention Pooling (TemporalAttention)
Learns an utterance-level affective saliency distribution over frames, allowing emotionally informative phonetic/prosodic frames to receive higher weight.

```
Input: [B, T, 768] Frame Sequences
  │
  ▼
Attention Scoring MLP:
  - e_t = w^T tanh(W h_t + b)
    where W: 768 -> 64, b: 64, w: 64 -> 1
  │
  ▼
Masked Softmax Normalization:
  - alpha_t = exp(e_t) / sum_{t'} exp(e_{t'})
  │
  ▼
Attention-Weighted Context Pooling:
  - Weighted Mean:  mu_att = sum_t (alpha_t * h_t)  [B, 768]
  - Weighted Std:   sigma_att = sqrt(sum_t alpha_t * (h_t - mu_att)^2 + eps)  [B, 768]
  - Concatenation:  feat_att = [mu_att, sigma_att]  [B, 1536]
  │
  ▼
Classifier MLP:
  - Linear(1536, 64) -> ReLU -> Dropout(p=0.25)
  - Linear(64, 8) -> Logits
```

- **Total Parameters:** 148,169.
- **Optimization:** AdamW ($\text{lr}=10^{-3}$, weight decay $=10^{-4}$), Cross-Entropy loss with balanced class weights, batch size 48, 12 epochs.

---

## 3. PARAMETER AND LATENCY PROFILE COMPARISON

All benchmarks measured on Apple M4 CPU for single-utterance inference (excluding WavLM backbone feature extraction, which takes ~50 ms):

| Architecture / Model | Feature Dim | Head Parameters | Latency (CPU) | Storage Footprint |
| :--- | :---: | :---: | :---: | :---: |
| **L5 Global Mean (Baseline)** | 768 | 6,152 | 0.001 ms | 24 KB |
| **L5 Global Concat (Baseline)** | 1,536 | 12,296 | 0.001 ms | 48 KB |
| **L6 Global Mean (Baseline)** | 768 | 6,152 | 0.001 ms | 24 KB |
| **L5 Seg K=2 Concat** | 3,072 | 24,584 | 0.001 ms | 96 KB |
| **L5 Seg K=3 Concat** | 4,608 | 36,872 | 0.001 ms | 144 KB |
| **L5 Seg K=4 Concat** | 6,144 | 49,160 | 0.002 ms | 192 KB |
| **L6 Seg K=4 Mean** | 3,072 | 24,584 | 0.001 ms | 96 KB |
| **Temporal 1D CNN (L5/L6)** | Sequence | 131,976 | 0.171 ms | 516 KB |
| **Temporal Attention (L5/L6)**| Sequence | 148,169 | 0.158 ms | 579 KB |
| **Nested Temporal Selection** | Dynamic | Dynamic | 0.001–0.171 ms | ~500 KB |

---

## 4. ARCHITECTURAL COMPARISON & FINDINGS

1. **Efficiency of Global Concatenation:** Global mean + standard deviation pooling requires only **12,296 parameters** and evaluates in **0.001 ms**. It achieves 76.89% UAR.
2. **Computational Overhead of Neural Temporal Heads:** Temporal CNN requires **10.7x more parameters** (131,976) and **170x more inference latency** (0.171 ms vs 0.001 ms) while yielding a statistically insignificant UAR gain of $+0.65\%$ ($p = 0.4148$).
3. **Failure Mode of Temporal Attention:** Temporal Attention Pooling achieved only 54.56% UAR (Layer 5) and 61.00% UAR (Layer 6). With only 24 training actors, unconstrained attention weights over-fit to actor-specific lexical phonemes and pitch peaks rather than learning universal paralinguistic affective weights. Global and uniform segment pooling provide strong implicit regularization that attention lacks.
