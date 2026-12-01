# EXP-05: Layer-Wise WavLM Probing Execution Log

- **Experiment Identifier:** EXP-05
- **Execution Date:** 2026-11-24 23:00 to 23:20 UTC+05:30
- **Runner Script:** `src/models/exp05_layerwise.py`
- **Feature Extraction Script:** `src/features/layerwise_wavlm.py`
- **Primary Deliverables:**
  - Full Report: `experiments/EXP05_LAYERWISE_REPORT.md`
  - Metrics JSON: `experiments/EXP05_LAYERWISE_RESULTS.json`
  - Temporal Analysis: `experiments/EXP05_TEMPORAL_ANALYSIS.md`
  - Visual Plots: `experiments/EXP05_LAYERWISE_CONFUSION_MATRICES.png`

---

## 1. Execution Trace

### Phase 0: Architectural Audit & Verification
- Confirmed `microsoft/wavlm-base-plus` exposes 13 hidden states:
  - `hidden_states[0]`: Post-CNN convolutional feature projection + positional embedding + LayerNorm (`[1, T, 768]`).
  - `hidden_states[1..12]`: Transformer encoder blocks 1 through 12 (`[1, T, 768]`).
  - Verified max absolute error between `hidden_states[12]` and `outputs.last_hidden_state` = 0.0000.
- Confirmed reproduction of EXP-03 final layer baseline on 5-fold CV: Accuracy = 0.6560 ± 0.0301, UAR = 0.6574 ± 0.0371.

### Phase 1: Layer-Wise Embedding Extraction
- Executed unpadded extraction across all 13 layers for all 1,440 RAVDESS recordings in a single forward pass.
- Throughput: 11.9 clips/s (84.3 ms/clip) on Apple M4 CPU.
- Storage occupied: 230 MB for all 13 layers across Mean, Std, Concat, and Seg2–Seg4 arrays.

### Phase 2: Systematic Layer Profiling & Nested Cross-Validation
- Evaluated all 13 layers under Mean (768d), Std (768d), and Concat (1536d) across 5 folds (39 CV evaluations).
- Peak Layer: Layer 5 Concat reached 77.20% Accuracy, 76.84% UAR, 76.60% Macro F1.
- Nested Cross-Validation: Inner 4-fold CV selected Layer 5 (Folds 1, 4) and Layer 6 (Folds 2, 3, 5).
- Unbiased Nested CV Estimate: 76.32% Accuracy, 76.43% UAR, 75.78% Macro F1 (+10.69% UAR over Layer 12).

### Phase 3: Targeted Emotion Boundary Dynamics
- Analyzed Sad vs Calm, Sad vs Neutral, Happy vs Fearful, Angry vs Disgust across all 13 layers.
- Layer 5 reduced Sad vs Calm errors from 54 down to 44.
- Layers 5–7 reduced Angry vs Disgust errors from 49 (handcrafted) / 19 (Layer 12) down to 10–11.

### Phase 4: Layer Fusion Strategies
- Uniform average of Layers 4–8 achieved 76.12% Accuracy, 76.03% UAR.
- Learned weighted sum across all 13 layers achieved 74.28% Accuracy, 74.05% UAR.

### Phase 5: Temporal Modeling
- Evaluated temporal segmentation ($K=1, 2, 3, 4$) on Layer 6 and Layer 12.
- Layer 6 $K=4$ segments (3072d) achieved 77.05% Accuracy, 76.89% UAR (+1.16% over global mean).

### Phase 6: Telephony and Acoustic Degradation Track
- Evaluated full 1,440 clips across all 5 folds under Clean, Telephone Bandpass (300–3400 Hz), 8 kHz Resampling, Noise +20 dB SNR, and Noise +10 dB SNR.
- Layer 6 under 8 kHz Resampling achieved 75.14% UAR (-0.02% drop vs clean).
- Layer 6 under Telephone Bandpass achieved 71.27% UAR (vs 60.66% for Layer 12).

### Phase 7: Audit Discrepancies Resolved
- Documented UAR standard deviation formulation, sub-component latency breakdown, and expanded telephony scope to all 5 folds.
