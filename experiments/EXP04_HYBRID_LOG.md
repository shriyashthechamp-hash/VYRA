# EXP-04: Hybrid Acoustic Intelligence Execution Log

- **Experiment Identifier:** EXP-04
- **Execution Date:** 2026-11-23 20:25 to 20:51 UTC+05:30
- **Runner Script:** `src/models/exp04_hybrid.py`
- **Feature Pipeline:** `src/features/hybrid_features.py`
- **Output Artifacts:**
  - Metrics JSON: `experiments/EXP04_HYBRID_RESULTS.json`
  - Research Report: `experiments/EXP04_HYBRID_REPORT.md`
  - Feature Ablation: `experiments/EXP04_FEATURE_ABLATION.md`
  - Telephony Report: `experiments/EXP04_TELEPHONY_REPORT.md`
  - Confusion Matrix Visual: `experiments/EXP04_CONFUSION_MATRICES.png`

---

## 1. Execution Trace

### Phase 0: Baseline & Manifest Integrity
- Audited `ravdess_features.csv`, `embedding_manifest.csv`, and `ravdess_manifest.csv`.
- Discovered ordering mismatch between `ravdess_features.csv` (directory traversal order) and `embedding_manifest.csv`.
- Enforced strict join on `original_filename` to guarantee 100% actor, emotion, and fold alignment.
- Reproduced EXP-03 baseline metrics on WavLM Concat (1536d) with Logistic Regression:
  - Reproduced Accuracy: 0.6560 ± 0.0301 (Saved: 0.6560 ± 0.0301)
  - Reproduced Macro F1: 0.6480 ± 0.0314 (Saved: 0.6480 ± 0.0314)
  - Reproduced UAR: 0.6574 ± 0.0371 (Saved: 0.6574 ± 0.0371)

### Phase 1: Feature Construction
- Built `src/features/hybrid_features.py` with 6 representations:
  - `Handcrafted_77d`: (1440, 77)
  - `WavLM_Mean_768d`: (1440, 768)
  - `WavLM_Concat_1536d`: (1440, 1536)
  - `Prosody_4d`: (1440, 4)
  - `Hybrid_Mean_Prosody_772d`: (1440, 772)
  - `Hybrid_Concat_Prosody_1540d`: (1440, 1540)
- Passed unit tests in `tests/test_hybrid_features.py` (3/3 passing).

### Phase 2: Controlled 5-Fold CV Experiment
- Classifiers evaluated: Logistic Regression (`C=1.0`), Linear SVM (`C=1.0, dual=False`), RBF SVM (`C=2.0`).
- Best WavLM-only configuration: `WavLM_Concat_1536d` + Logistic Regression (UAR: 65.74%).
- Best Hybrid configuration: `Hybrid_Concat_Prosody_1540d` + Logistic Regression (UAR: 66.06%).
- Net gain: +0.32 percentage points UAR.

### Phase 3: Targeted Affective Boundary & Feature Ablation
- Evaluated confusions across Sad vs Calm, Sad vs Neutral, Happy vs Fearful, Angry vs Disgust.
- Sad vs Calm confusions: 54 in WavLM alone vs 55 in Hybrid.
- Feature ablation: Dropping `f0_std` (+0.07%), dropping `f0_voiced_ratio` (+0.16%), dropping `rms_median` (-0.08%), dropping `spec_flux_mean` (-0.12%).

### Phase 4: Factorial Content-Invariance (EXP-02-V2 Matrix)
- Evaluated C1, C2, C3, and C4 across 4 permutations of Groups A/B and Statements 1/2.
- WavLM Concat C4: 46.32% (Lexical retention: 83.37%).
- Hybrid Concat C4: 46.73% (Lexical retention: 83.70%).

### Phase 5: Grouped Actor Bootstrap Resampling
- 1,000 bootstrap iterations clustered by `actor_id` (24 clusters).
- WavLM Concat UAR 95% CI: [61.26%, 70.31%].
- Hybrid Concat UAR 95% CI: [61.13%, 70.51%].
- Paired difference 95% CI: [-0.65%, +1.11%].
- $P(\text{Hybrid} > \text{WavLM}) = 0.7300$, two-tailed $p = 0.5400$.

### Phase 6: Telephony and Acoustic Degradation Track
- Evaluated on Fold 1 (300 test utterances):
  - Clean 16 kHz: WavLM 72.19% | Hybrid 73.44%
  - Telephone Bandpass (300-3400 Hz): WavLM 68.44% | Hybrid 67.81%
  - Resampled 8 kHz: WavLM 70.00% | Hybrid 70.31%
  - Additive Noise (+20 dB SNR): WavLM 42.50% | Hybrid 42.50%
  - Additive Noise (+10 dB SNR): WavLM 20.62% | Hybrid 21.88%

### Phase 7: Visualization Generation
- Multi-panel confusion matrices generated and saved to `experiments/EXP04_CONFUSION_MATRICES.png`.
