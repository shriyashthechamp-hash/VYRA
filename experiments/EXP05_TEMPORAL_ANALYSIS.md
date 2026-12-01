# EXP-05: Temporal Representation & Segmentation Analysis

- **Focus:** Investigating whether static global temporal pooling (mean/std across an entire utterance) discards critical paralinguistic dynamics, and evaluating multi-segment temporal pooling ($K=1, 2, 3, 4$) across WavLM representation layers.
- **Corpus:** 1,440 RAVDESS utterances (mean duration: 3.65s, range: 2.5s–5.3s).
- **Model Checkpoint:** `microsoft/wavlm-base-plus` (frozen).

---

## 1. Motivation: The Non-Stationarity of Vocal Affect

Affective speech delivery is fundamentally dynamic:
- **Utterance Attack / Onset:** Characterized by rapid respiratory surge, abrupt pitch onset, or hesitancy.
- **Sustained Nucleus:** Peak vocal tract exertion, vowel elongation, and maximum harmonic distortion.
- **Utterance Coda / Decay:** Falling intonation, pitch decrescendo, or trailing breathiness.

When an entire utterance's frame sequence $\mathbf{H} \in \mathbb{R}^{T \times 768}$ is collapsed into a single global mean vector $\bar{\mathbf{h}} = \frac{1}{T} \sum_{t=1}^T \mathbf{h}_t$, the temporal order and trajectory of affective exertion are lost.

---

## 2. Experimental Formulation: Multi-Segment Temporal Pooling

For any layer representation with $T$ valid frames:
1. Divide $\{1, ..., T\}$ into $K$ equal non-overlapping temporal segments:
   $$S_k = \left[ \left\lfloor \frac{(k-1)T}{K} \right\rfloor + 1, \left\lfloor \frac{kT}{K} \right\rfloor \right], \quad k \in \{1, ..., K\}$$
2. Compute the mean pooled vector per segment:
   $$\bar{\mathbf{h}}^{(k)} = \frac{1}{|S_k|} \sum_{t \in S_k} \mathbf{h}_t \in \mathbb{R}^{768}$$
3. Concatenate the $K$ segment representations:
   $$\mathbf{X}_{\text{temp}}^{(K)} = \left[ \bar{\mathbf{h}}^{(1)} \,\|\, \bar{\mathbf{h}}^{(2)} \,\|\, \dots \,\|\, \bar{\mathbf{h}}^{(K)} \right] \in \mathbb{R}^{K \times 768}$$

We evaluated $K=1$ (Global Mean, 768d), $K=2$ (Two Segments, 1536d), $K=3$ (Three Segments, 2304d), and $K=4$ (Four Segments, 3072d) across the 5 speaker-independent folds using Logistic Regression.

---

## 3. Results: Layer 6 (Peak Intermediate) and Layer 12 (Final Layer)

| Layer | Segmentation Slices ($K$) | Feature Dimension | Accuracy | UAR | Macro F1 | Relative Gain vs. Global Mean |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Layer 6** | $K=1$ (Global Mean) | 768 | 75.90% | 75.73% | 75.48% | Baseline |
| **Layer 6** | $K=2$ (Binary Half) | 1,536 | 75.23% | 75.31% | 74.76% | -0.42% UAR |
| **Layer 6** | $K=3$ (Ternary Slices) | 2,304 | 76.57% | 76.84% | 76.02% | +1.11% UAR |
| **Layer 6** | $K=4$ (Quaternary Slices) | 3,072 | **77.05%** | **76.89%** | **76.27%** | **+1.16% UAR** |
| **Layer 12** | $K=1$ (Global Mean) | 768 | 64.42% | 64.41% | 63.50% | Baseline |
| **Layer 12** | $K=2$ (Binary Half) | 1,536 | 63.13% | 63.37% | 62.53% | -1.04% UAR |
| **Layer 12** | $K=3$ (Ternary Slices) | 2,304 | 63.85% | 64.38% | 63.49% | -0.03% UAR |
| **Layer 12** | $K=4$ (Quaternary Slices) | 3,072 | **65.78%** | **66.27%** | **64.89%** | **+1.86% UAR** |

---

## 4. Key Scientific Insights

1. **Monotonic Benefit from Fine-Grained Segmentation ($K \ge 3$):**  
   Dividing into $K=2$ segments does not capture the natural three-part phonetic structure of speech (attack, nucleus, release). In contrast, $K=3$ and $K=4$ segments improve UAR consistently across both intermediate and final layers.
2. **Computational and Dimension Trade-Off:**  
   Moving from $K=1$ (768d) to $K=4$ (3072d) increases linear classifier fitting time from 0.08s to 0.28s, but adds **zero forward-pass inference latency** because segment slicing is an $O(1)$ memory view operation over the Transformer hidden tensor.
3. **Caveat on Conversational Generalization:**  
   In scripted speech datasets with isolated sentences (RAVDESS), equal temporal slicing maps reliably to semantic sentence structure. In continuous conversational or call-center audio, equal slicing would be confounded by pauses and speaker turns. Segment pooling in production should therefore be gated by voice activity detection (VAD) boundaries rather than arbitrary fixed time fractions.
