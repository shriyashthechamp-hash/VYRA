# EXP-04: Feature Ablation Analysis

- **Focus:** Isolating the marginal paralinguistic utility of four explicit handcrafted prosodic descriptors when fused with frozen `microsoft/wavlm-base-plus` embeddings.
- **Reference Model:** Logistic Regression (`C=1.0, class_weight='balanced', max_iter=1000`) on 5-fold speaker-independent CV.
- **Target Feature Matrix:** `Hybrid_Concat_Prosody_1540d` (1,536 WavLM features + 4 prosodic features).

---

## 1. Feature Descriptions and Paralinguistic Hypotheses

| Feature | Extraction Formulation | Intended Affective Function |
| :--- | :--- | :--- |
| **`f0_std`** | Standard deviation of voiced fundamental frequency (pYIN, 65–500 Hz) | Distinguish flat affect (sadness, calm) from dynamic expressive affect (happy, angry). |
| **`rms_median`** | Median root-mean-square energy across 25ms windows | Baseline vocal exertion level; separate low energy (sad, neutral) from loud vocalizations. |
| **`f0_voiced_ratio`** | Proportion of audio frames identified as voiced | Pauses, breathiness, and hesitation characteristics typical of anxious or calm speech. |
| **`spec_flux_mean`** | Euclidean distance between consecutive STFT spectral frames | Timbral dynamism and rate of acoustic transition across phonetic segments. |

---

## 2. Leave-One-Out Feature Ablation Results

We systematically removed each prosodic feature one at a time from the 1,540-dimensional hybrid representation while preserving the exact 5-fold cross-validation protocol:

| Configuration | Features Dropped | Features Retained | Mean UAR | $\Delta$ vs. Full Hybrid | Interpretation |
| :--- | :---: | :--- | :---: | :---: | :--- |
| **Full Hybrid (1540d)** | None | All 4 prosodic descriptors | 66.06% | 0.00% | Reference hybrid (+0.32% over WavLM) |
| **Ablation 1** | `f0_std` | `rms_median`, `f0_voiced_ratio`, `spec_flux_mean` | **66.13%** | **+0.07%** | Dropping pitch variance improves UAR. |
| **Ablation 2** | `f0_voiced_ratio` | `f0_std`, `rms_median`, `spec_flux_mean` | **66.22%** | **+0.16%** | Dropping voiced ratio improves UAR. |
| **Ablation 3** | `rms_median` | `f0_std`, `f0_voiced_ratio`, `spec_flux_mean` | 65.98% | -0.08% | Removing energy drops UAR slightly. |
| **Ablation 4** | `spec_flux_mean` | `f0_std`, `rms_median`, `f0_voiced_ratio` | 65.94% | -0.12% | Strongest positive contributor. |

---

## 3. Key Scientific Insights

1. **Information Redundancy in SSL Embeddings:**  
   WavLM's convolutional waveform encoder and subsequent self-attention layers operate directly on raw audio waveforms at 50 Hz frame resolution. Pitch periodicity, harmonic structure, and voicing are already explicitly encoded in the Transformer attention patterns. Adding a single scalar summary of pitch standard deviation (`f0_std`) or voiced frame ratio (`f0_voiced_ratio`) collapses temporal pitch trajectory into a static scalar that introduces slight noise into the linear classifier.

2. **Spectral Flux and Energy Retain Marginal Utility:**  
   `spec_flux_mean` (-0.12% drop when removed) and `rms_median` (-0.08% drop when removed) were the only two features whose removal decreased performance. These metrics summarize global speech rate and overall dynamic range, which temporal pooling (mean and std) of WavLM hidden states may slightly smooth over.

3. **Recommendation for Downstream Modeling:**  
   Do not append scalar pitch statistics (`f0_std`, `f0_voiced_ratio`) to large pre-trained SSL representations. If handcrafted features are to be included, focus strictly on spectral transition rate (`spec_flux_mean`) and calibrated energy dynamics (`rms_median`), or utilize pitch contour time-series rather than single global summary statistics.
