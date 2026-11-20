# Continuous Affect Research & Annotation Audit: MSP-Podcast & Dimensional Affect Modeling

**Audit Date:** November 2026  
**Auditor:** Senior ML Research Engineer (Antigravity)  
**Target:** Continuous Affect (Arousal & Valence) Evaluation Feasibility  
**Dataset Reference:** `datasets/raw/msp_podcast/hf_cache/` (`CLAPv2/MSP_podcast`)  

---

## 1. Concrete Inspection of MSP-Podcast Arrow Schema

We performed a deep inspection of the local cached Arrow table for `CLAPv2/MSP_podcast` across its 108,007 instances (73,432 train, 16,786 validation, 17,789 test).

### Schema Definition
```json
{
  "image": {"_type": "Image"},
  "arousal": {"dtype": "float64", "_type": "Value"},
  "valence": {"dtype": "float64", "_type": "Value"},
  "label": {"dtype": "int64", "_type": "Value"},
  "arousal_norm": {"dtype": "float64", "_type": "Value"},
  "valence_norm": {"dtype": "float64", "_type": "Value"}
}
```

### Empirical Distribution Analysis (Train Split, $N=73,432$)

| Feature | Min | 25% | Median (50%) | Mean ± Std | 75% | Max |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`arousal`** | 1.0000 | 3.6000 | 4.2000 | 4.2519 ± 0.9997 | 5.0000 | 7.0000 |
| **`valence`** | 1.0000 | 3.4000 | 4.0000 | 4.0048 ± 0.9894 | 4.7000 | 7.0000 |
| **`arousal_norm`** | 0.0000 | 4.3333 | 5.3333 | 5.4198 ± 1.6662 | 6.6667 | 10.0000 |
| **`valence_norm`** | -5.0000 | -1.0000 | 0.0000 | 0.0080 ± 1.6490 | 1.1667 | 5.0000 |

### Mathematical Form of Normalization
Analysis reveals exact linear affine transformations applied by the CLAPv2 authors:

$$\text{arousal\_norm} = \frac{\text{arousal} - 1}{6} \times 10 \in [0, 10]$$

$$\text{valence\_norm} = \frac{\text{valence} - 4}{3} \times 5 \in [-5, +5]$$

---

## 2. Are Continuous Annotations Genuinely Present?

**YES.** The `arousal` and `valence` columns are genuine continuous perceptual annotations derived from multiple human crowd-workers on a 7-point Likert scale (1 = extremely low, 7 = extremely high) as collected by the University of Texas at Dallas (UTD-MSP Lab). The mean and standard deviations demonstrate typical Gaussian-like consensus clustering around neutral ($4.0$), with a low inter-dimension correlation ($r = 0.1498$), confirming that arousal and valence represent largely orthogonal psychological axes.

---

## 3. The Critical Disconnect: Audio Representation Linkage

While continuous affective labels are genuinely present:
1. **NO 1D Time-Domain Waveforms:** The `CLAPv2` release contains precomputed 2D mel-spectrogram PNG images (encoded via Pillow, 52 KB each). Raw `.wav` audio signals are absent.
2. **Missing Paralinguistic Metadata:**
   - No speaker IDs.
   - No acoustic sampling rate or channel information.
   - No lexical transcripts or sentence timestamps.
3. **Incompatibility with Audio Pipeline:** Our acoustic feature extraction pipeline (extracting pitch perturbation, openSMILE/eGeMAPS descriptors, formant bandwidths, and spectral flux) requires 1D continuous waveform audio arrays. These cannot be reliably reconstructed from lossy, pre-quantized 2D PNG images without severe spectral distortion and total loss of phase.

---

## 4. Policy Regarding Categorical-to-Continuous Ground Truth Manufacturing

> [!CAUTION]
> **Strict Research Integrity Rule:**  
> We will **NOT** manufacture continuous ground-truth labels for RAVDESS or CREMA-D by assigning arbitrary numerical coordinates (e.g. Calm = [A: -0.8, V: +0.6], Angry = [A: +0.9, V: -0.7]) to categorical labels.

### Why Synthesized Dimensional Labels Are Invalid:
1. Discrete emotion categories have non-linear, multi-modal distributions in valence-arousal space (e.g. "surprise" can have positive or negative valence).
2. Synthesizing continuous targets from discrete categories produces a trivial piecewise-constant proxy where a regression head merely mimics a classifier.
3. Reporting regression metrics (such as Lin's Concordance Correlation Coefficient, CCC) on manufactured labels produces fraudulent evaluation metrics.

### Valid Paths Forward for Continuous Affect Modeling:
1. **Official MSP-Podcast Raw Audio Release:** Acquire the academic research license for the official UTD-MSP Lab raw audio release (contains genuine FLAC/WAV audio matched to continuous time-continuous dimensional ratings).
2. **IEMOCAP Dataset (Future Phase):** IEMOCAP provides dyadic conversations with four synchronized evaluations per utterance in continuous valence, arousal, and dominance space.
3. **Exploratory Visual-Domain Baseline (Using existing CLAPv2 Cache):** If desired, a 2D convolutional baseline (e.g., MobileNetV3 or ResNet-18) can be trained directly on the existing mel-spectrogram PNG images to predict genuine arousal and valence without requiring raw audio.
