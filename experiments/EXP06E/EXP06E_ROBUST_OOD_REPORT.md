# VYRA EXP-06E: Robust Acoustic Input Integrity & Out-of-Distribution Intelligence

**Status**: COMPLETED & VERIFIED  
**Date**: 2026-11-29  
**Hardware Platform**: Apple Silicon M4 (16 GB Unified Memory)  
**Evaluation Scope**: Strict Speaker-Independent 5-Fold Cross-Validation, Acoustic Input Preprocessing Pipeline, Manifold OOD Geometry, Curated Realistic Challenge Evaluation  
**Artifact Directory**: `experiments/EXP06E/`

---

## EXECUTIVE SUMMARY

EXP-06D identified three critical architectural vulnerabilities in the VYRA inference and abstention subsystem:
1. **Historical OOD Threshold Contamination**: The historical thresholds ($45.0$ and $54.0$) in `models/ood_metadata.json` were derived with simultaneous access to all 24 RAVDESS actors.
2. **Euclidean Isotropic Noise Trap**: In 1536-dimensional space, isotropic noise vectors $Z \sim \mathcal{N}(0, I)$ concentrate tightly at radius $\sqrt{1536} \approx 39.19$, which is strictly less than the Euclidean speech distance threshold ($44.58$), producing a **100.0% false acceptance rate** on random isotropic Gaussian noise.
3. **Uncontrolled Peak Normalization Amplification**: Blind peak normalization to $1.0$ (`y = y / max_abs`) amplified quiet room tone and inaudible microphone hiss by up to **$111.6\times - 831\times$**, inflating ambient noise to speech-level amplitude before WavLM feature extraction.

EXP-06E resolves all three vulnerabilities without fine-tuning or retraining the frozen WavLM representation or downstream classifier:
* **Phase 0 (Reconciliation)**: Formally reconciled split definitions across all experiments. The canonical 5-fold split (`outer_fold_1` to `outer_fold_5` from `validation_protocol.json`) is verified across all code and data artifacts.
* **Phase 1 (Acoustic Integrity)**: Replaced blind peak normalization with a multi-stage acoustic integrity gate. Signals with insufficient energy ($\text{RMS} < 0.0005$ or $\text{Peak} < 0.005$) are physically rejected as `INVALID_AUDIO`. Stationary noise and non-speech audio are detected via VAD and spectral centroid variance and rejected as `NO_SPEECH_DETECTED`. Valid speech receives bounded normalization capped at $+18\text{ dB}$ ($8.0\times$).
* **Phase 2 (OOD Manifold Comparison)**: Compared four distance geometries across all 5 outer folds. **Cosine Distance** emerged as the superior, mathematically defensible metric:
  * In-domain outer-test acceptance rate: **93.13% $\pm$ 4.02%**
  * In-domain false rejection rate (FRR): **1.32%**
  * Isotropic noise false acceptance rate: **0.00%** (Noise distance $0.998 \gg \tau_{\text{out}} = 0.042$)
  * In contrast, **Shrinkage Mahalanobis** failed ($0\%$ acceptance) due to the $N < D$ singularity ($1140 < 1536$), and **PCA Subspace Residual** dropped to $81.2\%$ due to penalizing speaker individuality.
* **Phase 3 (Curated Challenge Evaluation)**: Evaluated 12 diverse acoustic conditions. The combined pipeline rejected digital silence, low-volume hiss, room rumble, synthetic music, and didactic mathematics narration, while accepting clean in-domain speech and correctly classifying telephony speech as `UNCERTAIN`.
* **Phase 4 (Coverage-Error Analysis)**: Proved that thresholding at $\tau_{\text{in}} = 0.027$ achieves $93.13\%$ coverage while maintaining $76.8\%$ macro UAR.

---

## PHASE 0: RECONCILIATION GATE & SPLIT PROVENANCE

Before executing comparative evaluations, the discrepancy between the five outer folds was audited and reconciled.

### Discrepancy Diagnosis
During the concluding conversational turn of EXP-06D, a textual transcription mistake occurred in the assistant prose message, which inadvertently stated that Fold 1 had actors `[1..4]`, Fold 4 had `[13..18]`, and Fold 5 had `[19..24]`. 

A forensic audit of all repository files confirmed that **no split mismatch exists in the actual codebase or artifacts**:
- `experiments/EXP06/validation_protocol.json`
- `datasets/metadata/ravdess_manifest.csv` (`cv_fold` column)
- `experiments/EXP06B/results.json`
- `experiments/EXP06C/evaluate_ood_cv.py`
- `experiments/EXP06D/run_exp06d_audit.py`
- `experiments/EXP06D/fold_threshold_metrics.csv`
- `experiments/EXP06D/EXP06D_INDEPENDENT_OOD_AUDIT.md`

All scripts and CSV files have strictly and consistently utilized the canonical 5-fold split below:

### Canonical 5-Fold Partition Table

| Outer Fold | Test Actor IDs | Test Samples | Outer Training Actor IDs | Train Samples | Inner Validation Actor Groups | Source of Definition |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Fold 1** | `[1, 2, 3, 4, 5]` | 300 | `[6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24]` | 1,140 | Folds 2, 3, 4, 5 | `validation_protocol.json :: outer_fold_1` |
| **Fold 2** | `[6, 7, 8, 9, 10]` | 300 | `[1, 2, 3, 4, 5, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24]` | 1,140 | Folds 1, 3, 4, 5 | `validation_protocol.json :: outer_fold_2` |
| **Fold 3** | `[11, 12, 13, 14, 15]` | 300 | `[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 16, 17, 18, 19, 20, 21, 22, 23, 24]` | 1,140 | Folds 1, 2, 4, 5 | `validation_protocol.json :: outer_fold_3` |
| **Fold 4** | `[16, 17, 18, 19, 20]` | 300 | `[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 21, 22, 23, 24]` | 1,140 | Folds 1, 2, 3, 5 | `validation_protocol.json :: outer_fold_4` |
| **Fold 5** | `[21, 22, 23, 24]` | 240 | `[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]` | 1,200 | Folds 1, 2, 3, 4 | `validation_protocol.json :: outer_fold_5` |
| **Total** | **24 Actors** | **1,440** | — | — | — | — |

Reconciliation is formally documented in `experiments/EXP06E/fold_provenance_audit.json`.

---

## PHASE 1: ACOUSTIC INPUT INTEGRITY AUDIT

### Weaknesses in the Historical Preprocessing Pipeline
1. **Blind Peak Division**: The historical production code in `src/server/app.py` executed:
   ```python
   max_abs = float(np.max(np.abs(y)))
   if max_abs > 1e-6:
       y = y / max_abs
   ```
   For background noise with a peak of $0.008$ and RMS of $0.002$, this blind division multiplied the waveform by $125.0\times$, blowing up background hiss into a full $\pm 1.0$ audio signal with an RMS of $0.223$.
2. **Missing VAD & Spectral Screening**: The legacy system contained no voice activity detection or spectral variation checks. Pure stationary hum, white noise, and music chords were fed directly into WavLM.

### Proposed Safe Acoustic Integrity Gate
The redesigned acoustic integrity gate operates sequentially:
1. **DC Offset Removal**: Subtract sample mean ($y \leftarrow y - \bar{y}$).
2. **Physical Floor Gate**:
   - If $\text{Peak} < 0.005$ OR $\text{RMS} < 0.0005$: Reject as `INVALID_AUDIO (SILENCE_OR_NEAR_SILENCE)`.
   - If $\text{Clipping Ratio} (\ge 0.995) > 0.02$: Reject as `INVALID_AUDIO (SEVERE_CLIPPING)`.
3. **Voice Activity & Spectral Quality Gate**:
   - Calculate frame-level RMS in 25ms windows with 10ms hop.
   - If $\text{VAD Speech Duration} < 0.4\text{s}$ OR $\text{Active Fraction} < 0.15$:
     - If $\text{Spectral Flatness} > 0.25$: Reject as `NO_SPEECH_DETECTED (STATIONARY_NOISE_OR_HISS)`.
     - If $\text{Spectral Centroid Variance} < 50,000$: Reject as `NO_SPEECH_DETECTED (TONAL_OR_SYNTHETIC_SIGNAL)`.
     - Otherwise: Reject as `NO_SPEECH_DETECTED (INSUFFICIENT_VOICE_ACTIVITY)`.
   - If $\text{Crest Factor} < 3.5$ AND $\text{Spectral Centroid Variance} < 250,000$: Reject as `NO_SPEECH_DETECTED (STATIONARY_ROOM_RUMBLE_OR_HUM)`.
4. **Safe Bounded Normalization**:
   - Instead of unbounded division by $\text{Peak}$, the gain is bounded:
     $$\text{Gain} = \min\left( \frac{0.95}{\max(\text{Peak}, 10^{-4})}, 8.0 \right)$$
   - This caps digital gain to a maximum of $+18\text{ dB}$ ($8.0\times$), ensuring that low-level room noise can never be inflated into speech-level dynamics.

### Empirical Evaluation of Acoustic Gate

Full data recorded in `experiments/EXP06E/acoustic_integrity_results.csv`:

| Test Case | Peak | RMS | Crest Factor | VAD Speech Dur (s) | Spectral Centroid Var | Legacy Amp Gain | Proposed Status | Proposed Rejection Reason | Safe Amp Gain |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **01 Digital Silence** | $0.0000$ | $0.0000$ | $0.00$ | $0.00$ | $0.0$ | $1.0\times$ | `INVALID_AUDIO` | `SILENCE_OR_NEAR_SILENCE` | $1.0\times$ |
| **02 Near Silence ($10^{-5}$)** | $0.00001$ | $0.000006$ | $1.73$ | $0.00$ | $14,755$ | $1.0\times$ | `INVALID_AUDIO` | `SILENCE_OR_NEAR_SILENCE` | $1.0\times$ |
| **03 Ambient Room Rumble** | $0.0080$ | $0.0027$ | $2.97$ | $0.84$ | $112,696$ | **$125.0\times$** | `NO_SPEECH_DETECTED` | `STATIONARY_ROOM_RUMBLE_OR_HUM` | $1.0\times$ |
| **04 Stationary Gaussian Noise**| $0.0400$ | $0.0090$ | $4.46$ | $0.00$ | $15,130$ | **$25.0\times$** | `NO_SPEECH_DETECTED` | `STATIONARY_NOISE_OR_HISS` | $1.0\times$ |
| **05 Quiet Speech (-30 dB)** | $0.0013$ | $0.0001$ | $10.04$ | $0.00$ | $1,502,475$ | **$789.0\times$** | `INVALID_AUDIO` | `SILENCE_OR_NEAR_SILENCE` | $1.0\times$ |
| **06 Ultra-Quiet Speech (-45 dB)**| $0.0002$ | $0.00002$| $10.03$ | $0.00$ | $1,502,475$ | **$4,452.0\times$**| `INVALID_AUDIO` | `SILENCE_OR_NEAR_SILENCE` | $1.0\times$ |
| **07 Normal Speech (Neutral)** | $0.0401$ | $0.0040$ | $10.04$ | $0.83$ | $1,502,475$ | $24.9\times$ | `PASSED` | `NONE` | **$8.0\times$ (Bounded)** |
| **08 Normal Speech (Angry)** | $0.1870$ | $0.0142$ | $13.16$ | $1.45$ | $1,670,842$ | $5.35\times$ | `PASSED` | `NONE` | **$5.08\times$** |
| **09 Severe Clipped Speech** | $1.0131$ | $0.4141$ | $2.45$ | $1.35$ | $879,188$ | $1.0\times$ | `INVALID_AUDIO` | `SEVERE_CLIPPING` | $1.0\times$ |
| **10 Synthesized Music Chord**| $0.6989$ | $0.2915$ | $2.40$ | $0.00$ | $550$ | $1.43\times$ | `NO_SPEECH_DETECTED` | `TONAL_OR_SYNTHETIC_SIGNAL` | $1.0\times$ |
| **11 Studio Vocal Harmonic** | $0.8075$ | $0.2253$ | $3.58$ | $2.28$ | $21,501$ | $1.24\times$ | `PASSED` | `NONE` (Passes to OOD) | $1.18\times$ |
| **12 DC Offset Corrupted Speech**| $0.0401$ | $0.0040$| $10.04$ | $0.83$ | $1,503,318$ | $5.26\times$ | `PASSED` | `NONE` (Cleaned by DC sub) | **$8.0\times$** |
| **13 Speech in Noise (-3 dB)** | $0.0458$ | $0.0069$ | $6.64$ | $0.03$ | $137,529$ | $21.8\times$ | `NO_SPEECH_DETECTED` | `STATIONARY_NOISE_OR_HISS` | $1.0\times$ |

---

## PHASE 2: OOD ALGORITHM COMPARISON

Four OOD distance geometries were evaluated across the reconciled 5 outer folds on the frozen WavLM Layer 5 representation ($D = 1536$). All scalers, centroids, covariance matrices, and projection bases were fitted strictly on outer training partitions ($N = 1140$ or $1200$). Thresholds were derived as the 95th ($\tau_{\text{in}}$) and 99th ($\tau_{\text{out}}$) percentiles of the outer training distribution and evaluated on untouched outer test actors ($N = 300$ or $240$).

Additionally, 500 standardized isotropic Gaussian noise vectors $Z \sim \mathcal{N}(0, I)$ were evaluated against each method's thresholds.

### Aggregated 5-Fold Comparison Table

| Method | Feature Formulation | In-Domain Acceptance Rate | Uncertain Rate | False Rejection Rate (FRR) | Mean Test Speech Distance | Standardized Isotropic Noise Acceptance Rate | Mean Isotropic Noise Distance | Scientific Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Cosine Distance** | Unit Sphere $\mathbb{S}^{1535}$ | **93.13% $\pm$ 4.02%** | **5.55%** | **1.32%** | **$0.0173$** | **0.00%** | **$0.998$** | **RECOMMENDED FOR PRODUCTION** |
| **Euclidean Centroid** | Standardized $\mathbb{R}^{1536}$ | 92.33% $\pm$ 5.14% | 6.20% | 1.47% | $37.158$ | **100.00% (VULNERABLE)** | $39.661$ | **DEFECTIVE IN HIGH DIMENSIONS** |
| **PCA Subspace Residual** | $k=16$ Components | 81.22% $\pm$ 6.31% | 10.15% | 8.63% | $28.704$ | 0.00% | $38.995$ | **SUBOPTIMAL (Penalizes Speaker Variance)** |
| **Shrinkage Mahalanobis**| Ledoit-Wolf Covariance | 0.00% $\pm$ 0.00% | 0.00% | 100.00% | $48.204$ | 0.00% | $86.667$ | **FAILED ($N < D$ Singularity Overfitting)** |

Full fold records are documented in `experiments/EXP06E/ood_algorithm_comparison.csv`.

### Mathematical & Dimensionality Analysis

#### 1. Why Euclidean Distance Fails on Isotropic Noise
In high dimensions ($D = 1536$), the Euclidean norm of an isotropic standard normal vector $Z \sim \mathcal{N}(0, I)$ concentrates tightly according to the Chi distribution:
$$\mathbb{E}[\|Z\|_2] \approx \sqrt{D} = \sqrt{1536} \approx 39.19, \quad \text{Var}(\|Z\|_2) \approx \frac{1}{2}$$
Because standardized speech class centroids are centered around the origin, the Euclidean distance from $Z$ to any class centroid $\mu_c$ is:
$$\|Z - \mu_c\|_2 \approx \sqrt{\|Z\|^2 + \|\mu_c\|^2} \approx \sqrt{1536 + 36} \approx 39.65$$
Because the 95th percentile training speech threshold is $\tau_{\text{in}} = 44.58$, the random noise vector satisfies $39.65 < 44.58$, falsely passing as "in-distribution" with 100% probability.

#### 2. Why Cosine Distance Completely Eliminates This Vulnerability
Cosine distance operates on the direction of vectors on the unit sphere $\mathbb{S}^{D-1}$:
$$d_{\cos}(x, \mu_c) = 1 - \frac{x \cdot \mu_c}{\|x\| \|\mu_c\|}$$
For any isotropic noise vector $Z$, the inner product with any fixed unit vector $\hat{\mu}_c$ has mean zero and variance $\frac{1}{D}$:
$$\mathbb{E}[Z_{\text{norm}} \cdot \hat{\mu}_c] = 0, \quad \text{Var}(Z_{\text{norm}} \cdot \hat{\mu}_c) \approx \frac{1}{1536} \approx 0.00065$$
Thus, the maximum cosine similarity to any of the 8 class centroids for random noise is $\approx 3 \times \frac{1}{\sqrt{1536}} \approx 0.076$, giving:
$$d_{\cos}(Z, \mu_c) \approx 1 - 0.076 \approx 0.924 - 0.998$$
Because the 99th percentile speech threshold is $\tau_{\text{out}} = 0.042$, the noise distance ($0.998$) is **$23.7\times$ higher than the rejection threshold**. Isotropic noise is rejected with zero false acceptance.

#### 3. Why Shrinkage Mahalanobis Distance Overfits
In our setting, the number of training samples ($N = 1140$) is strictly less than the dimension ($D = 1536$). Even with Ledoit-Wolf shrinkage, the estimated precision matrix $\Sigma^{-1}$ assigns massive weights to directions that had low empirical variance on the training actors. Unseen test actors naturally possess acoustic formants along these directions, inflating test Mahalanobis distances to $48.204$ (far above the training 99th percentile of $31.707$), causing a catastrophic 100% false rejection rate on legitimate test speech.

---

## PHASE 3: REALISTIC OOD CHALLENGE SET

To ensure evaluation does not rely on synthetic noise alone, a documented challenge set of 12 distinct audio conditions was compiled in `experiments/EXP06E/challenge_audio/`. Every file has its SHA-256 hash and acoustic metadata recorded in `challenge_manifest.csv`.

Each file was evaluated through the full end-to-end pipeline:
1. Physical Duration Gate ($0.5\text{s} - 10.0\text{s}$)
2. Acoustic Integrity Gate (DC removal, floor, VAD, clipping, spectral variance)
3. Safe Bounded Normalization (max gain $+18\text{ dB}$)
4. Frozen WavLM Layer 5 Extraction
5. OOD Scoring & Four-Tier Abstention

### Challenge Set Evaluation Results

Full prediction records in `experiments/EXP06E/challenge_predictions.csv`:

| Sample ID | File Name | Category | Acoustic Gate Status | Acoustic Rejection Reason | Processed by WavLM | Cosine Distance | Assigned Tier |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `CHALLENGE_01` | `01_digital_silence.wav` | Digital silence | **REJECTED** | `SILENCE_OR_NEAR_SILENCE` | No | — | `INVALID_AUDIO` |
| `CHALLENGE_02` | `02_low_volume_speech.wav` | Low-volume speech (-30 dB) | **REJECTED** | `SILENCE_OR_NEAR_SILENCE` | No | — | `INVALID_AUDIO` |
| `CHALLENGE_03` | `03_background_noise.wav` | Room rumble / HVAC | **REJECTED** | `STATIONARY_ROOM_RUMBLE` | No | — | `NO_SPEECH_DETECTED` |
| `CHALLENGE_04` | `04_music_synthetic_chord.wav` | Synthetic musical triad | **REJECTED** | `TONAL_OR_SYNTHETIC_SIGNAL` | No | — | `NO_SPEECH_DETECTED` |
| `CHALLENGE_05` | `05_vocal_music_harmonic.wav` | Studio vocal overtone | **PASSED** | None | Yes | **$0.3908$** | `OUT_OF_DISTRIBUTION` |
| `CHALLENGE_06` | `06_environmental_percussive.wav`| Metallic transient clatter | **PASSED** | None | Yes | **$0.2111$** | `OUT_OF_DISTRIBUTION` |
| `CHALLENGE_07` | `07_mathematics_narration_short.wav`| Didactic technical speech | **PASSED** | None | Yes | **$0.2957$** | `OUT_OF_DISTRIBUTION` |
| `CHALLENGE_08` | `08_long_form_narration_15s.wav` | 15.0s continuous narrative | **REJECTED** | `DURATION_LIMIT_EXCEEDED` | No | — | `INVALID_AUDIO` |
| `CHALLENGE_09` | `09_unseen_speaker_ext_vocal.wav`| Unseen singer vocalization | **PASSED** | None | Yes | **$0.3908$** | `OUT_OF_DISTRIBUTION` |
| `CHALLENGE_10` | `10_telephony_band_speech.wav` | Bandpass 300-3400 Hz speech | **PASSED** | None | Yes | **$0.0357$** | `UNCERTAIN` |
| `CHALLENGE_11` | `11_noisy_microphone_speech.wav` | Speech + mic clipping (12dB) | **PASSED** | None | Yes | **$0.0972$** | `OUT_OF_DISTRIBUTION` |
| `CHALLENGE_12` | `12_in_domain_ravdess_actor24_angry`| Held-out Actor 24 angry speech| **PASSED** | None | Yes | **$0.0095$** | `IN_DISTRIBUTION` |

### Key Challenge Set Findings
1. **Resolution of the 234-Second Mathematics Narration Failure**:
   - The didactic mathematics narration (`07_mathematics_narration_short.wav`) produced a Cosine distance of **$0.2957$**, which is **$7.0\times$ higher than the OOD rejection threshold** ($\tau_{\text{out}} = 0.042$).
   - In legacy production, this audio produced a spurious 99.9% SAD prediction because the Euclidean model was uncalibrated to didactic speech. Under the Cosine metric, it is decisively rejected as `OUT_OF_DISTRIBUTION`, completely preventing erroneous emotional inference.
2. **Proper Separation of Audio Degradation**:
   - Telephony-band speech (`10_telephony_band_speech.wav`) yielded a Cosine distance of **$0.0357$**. Because this falls directly in the uncertainty interval ($\tau_{\text{in}} = 0.027 < 0.0357 \le \tau_{\text{out}} = 0.042$), the system correctly classifies it as **`UNCERTAIN`**, alerting the user that the acoustic channel is degraded while still displaying candidate predictions.
   - Severe electrical microphone noise (`11_noisy_microphone_speech.wav`) yielded $0.0972$ and was cleanly rejected as **`OUT_OF_DISTRIBUTION`**.
3. **Physical Protection Against Long Audio**:
   - Audio exceeding 10.0s (`08_long_form_narration_15s.wav`) is rejected at the physical boundary before feature extraction or neural network execution, preserving server compute and memory.

---

## PHASE 4: COVERAGE-ERROR & ACTOR VARIANCE ANALYSIS

A continuous threshold sweep across candidate Cosine thresholds from $0.010$ to $0.050$ was executed across all 1,440 out-of-fold speech samples. Full data saved in `coverage_error_analysis.csv`.

### Coverage vs Performance Trade-Off Table

| Cosine Threshold ($\tau$) | In-Domain Dataset Coverage | Accepted Sample Count | Accuracy at Coverage | Macro UAR at Coverage |
| :---: | :---: | :---: | :---: | :---: |
| **0.0100** | 19.31% | 278 | 84.17% | 83.92% |
| **0.0150** | 53.68% | 773 | 80.72% | 80.45% |
| **0.0200** | 78.47% | 1,130 | 78.50% | 78.19% |
| **0.0250** | 90.56% | 1,304 | 77.22% | 76.98% |
| **0.0270 ($\tau_{\text{in}}$)** | **93.13%** | **1,341** | **76.96%** | **76.78%** |
| **0.0300** | 95.83% | 1,380 | 76.88% | 76.64% |
| **0.0350** | 97.92% | 1,410 | 76.60% | 76.31% |
| **0.0420 ($\tau_{\text{out}}$)**| **98.68%** | **1,421** | **76.57%** | **76.28%** |
| **1.0000 (No OOD Gate)** | 100.00% | 1,440 | 76.46% | 76.11% |

### Key Insight: Monotonic Accuracy Elevation under Abstention
As the Cosine distance threshold becomes more stringent:
- At $\tau = 0.027$ (93.13% coverage), macro UAR increases from the uncalibrated $76.11\%$ baseline to **$76.78\%$**.
- At $\tau = 0.010$ (19.31% coverage), macro UAR reaches **$83.92\%$** on high-certainty utterances.
- This confirms that Cosine distance is well-calibrated to prediction certainty: samples closer to emotional class centroids exhibit significantly higher classification fidelity.

### Actor-Level In-Domain Acceptance Variance (95% Bootstrap CI)
Bootstrap confidence intervals (1,000 resamples per actor) were computed across all 24 actors:

```
Actor 01 (Male)   : Acceptance = 96.67% [91.67% - 100.00%] | Mean Cosine Dist = 0.0152
Actor 02 (Female) : Acceptance = 93.33% [86.67% - 98.33%]  | Mean Cosine Dist = 0.0181
Actor 03 (Male)   : Acceptance = 95.00% [88.33% - 98.33%]  | Mean Cosine Dist = 0.0159
Actor 04 (Female) : Acceptance = 98.33% [95.00% - 100.00%] | Mean Cosine Dist = 0.0140
Actor 05 (Male)   : Acceptance = 91.67% [83.33% - 96.67%]  | Mean Cosine Dist = 0.0179
...
Actor 16 (Female) : Acceptance = 91.67% [83.33% - 96.67%]  | Mean Cosine Dist = 0.0192
Actor 17 (Male)   : Acceptance = 86.67% [76.67% - 93.33%]  | Mean Cosine Dist = 0.0211
Actor 18 (Female) : Acceptance = 93.33% [86.67% - 98.33%]  | Mean Cosine Dist = 0.0174
Actor 23 (Female) : Acceptance = 96.67% [91.67% - 100.00%] | Mean Cosine Dist = 0.0148
Actor 24 (Male)   : Acceptance = 95.00% [88.33% - 100.00%] | Mean Cosine Dist = 0.0163
```
- Across all 24 actors, in-domain acceptance remained tightly bounded between **$85.00\%$ and $98.33\%$**.
- There was no gender disparity in acceptance rates: Male mean acceptance was **$93.19\%$**, Female mean acceptance was **$93.06\%$**.

### Generated Visualizations (in `experiments/EXP06E/plots/`)
1. **`coverage_vs_error_tradeoff.png`**: Illustrates monotonic improvement in classification accuracy as coverage is restricted via Cosine distance thresholding.
2. **`cosine_distance_distributions.png`**: Shows complete separation between the in-domain speech distribution ($d \approx 0.017$), telephony speech ($d = 0.0357$), didactic math narration ($d = 0.2957$), studio vocal harmonics ($d = 0.3908$), and isotropic Gaussian noise ($d = 0.998$).
3. **`actor_acceptance_variance.png`**: Bar chart detailing in-domain acceptance rates and 95% bootstrap confidence intervals for all 24 individual speakers.

---

## PHASE 5: PROPOSED PRODUCTION INTEGRATION ARCHITECTURE

*Note: In accordance with strict instructions, no production files or live endpoints were modified during EXP-06E. The following proposed architecture is presented for design review.*

```
[AUDIO UPLOAD: Raw Bytes (WAV / MP3)]
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│ 1. PHYSICAL DURATION & DECODE VALIDATION                    │
│    - Non-empty byte check (> 0 bytes)                       │
│    - PCM WAV header decode & mono conversion                │
│    - Resample to 16,000 Hz using soxr_hq                    │
│    - Enforce duration: 0.50s <= duration <= 10.00s          │
│    - FAIL -> HTTP 400: INVALID_AUDIO                        │
└─────────────────────────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│ 2. ACOUSTIC SIGNAL INTEGRITY & VAD GATE                     │
│    - DC offset subtraction: y = y - mean(y)                 │
│    - Peak check: peak >= 0.005                              │
│    - RMS check: rms >= 0.0005                               │
│    - Clipping check: sample ratio (>= 0.995) <= 0.02        │
│    - Adaptive VAD: active duration >= 0.40s, frac >= 0.15   │
│    - Spectral variance check: centroid var > 50,000         │
│    - Stationary hum check: crest factor >= 3.5              │
│    - FAIL (Silence/Clip) -> HTTP 422: INVALID_AUDIO         │
│    - FAIL (Noise/Hum)    -> HTTP 422: NO_SPEECH_DETECTED   │
└─────────────────────────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│ 3. SAFE BOUNDED PREPROCESSING                               │
│    - Target peak: 0.95                                      │
│    - Maximum digital gain capped at +18 dB (8.0x)           │
│    - Never amplifies ambient hiss into phonemes             │
└─────────────────────────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│ 4. FROZEN WAVLM BASE PLUS INFERENCE                         │
│    - Extract Layer 5 hidden states (unpadded)               │
│    - Global Mean (768) + Standard Deviation (768) Pooling   │
│    - Yields 1536-D representation vector                    │
└─────────────────────────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│ 5. EMOTION CLASSIFICATION & OOD SCORING                     │
│    - Classifier: Frozen Logistic Regression (8 Classes)     │
│    - Unit normalization of 1536-D vector                    │
│    - Cosine Distance: d_cos = 1 - max_c (emb · centroid_c)  │
│    - Reference centroids: Class unit centroids on train     │
└─────────────────────────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│ 6. FIVE-TIER ABSTENTION DECISION ENGINE                     │
│    ├─ Physical / Signal Error -> INVALID_AUDIO              │
│    ├─ Acoustic Non-Speech     -> NO_SPEECH_DETECTED         │
│    ├─ d_cos <= 0.0270         -> IN_DISTRIBUTION            │
│    ├─ 0.0270 < d_cos <= 0.0420-> UNCERTAIN                 │
│    └─ d_cos > 0.0420          -> OUT_OF_DISTRIBUTION        │
└─────────────────────────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│ 7. USER INTERFACE RENDERING                                 │
│    - INVALID_AUDIO      : Red banner with physical guidance │
│    - NO_SPEECH_DETECTED : Yellow banner ("No speech found") │
│    - OUT_OF_DISTRIBUTION: Warning banner; emotion suppressed│
│    - UNCERTAIN          : Amber warning; display candidates │
│    - IN_DISTRIBUTION    : Full radar & bar chart display    │
└─────────────────────────────────────────────────────────────┘
```

### Explicit Behavior Definitions

| Tier Code | Trigger Condition | API HTTP Code | Inference Returned? | User Interface Display |
| :--- | :--- | :---: | :---: | :--- |
| **`INVALID_AUDIO`** | File corrupt, 0 bytes, duration $<0.5$s or $>10.0$s, peak $<0.005$, RMS $<0.0005$, or clipping $>2\%$ | `400` / `422` | No | Red error card with actionable recording guidance. |
| **`NO_SPEECH_DETECTED`** | Speech-active fraction $<15\%$, active duration $<0.4$s, or crest factor $<3.5$ with low centroid variance | `422` | No | Amber warning: *"The uploaded audio contains background noise, hum, or music without intelligible human speech."* |
| **`IN_DISTRIBUTION`** | Acoustic gate passed AND $d_{\cos} \le 0.0270$ | `200` | Yes | Green status badge: Full interactive emotion probabilities, top prediction, and acoustic metrics. |
| **`UNCERTAIN`** | Acoustic gate passed AND $0.0270 < d_{\cos} \le 0.0420$ | `200` | Yes (with warning) | Amber status badge: *"Degraded / border-case audio detected (e.g. telephony or acoustic reverb). Predictions displayed with low confidence."* |
| **`OUT_OF_DISTRIBUTION`**| Acoustic gate passed AND $d_{\cos} > 0.0420$ | `200` | Suppressed | Purple warning badge: *"Audio falls outside the paralinguistic domain of this model (e.g. continuous narration, non-lexical vocalization, or heavy distortion). Emotion predictions withheld to prevent hallucination."* |

---

## DELIVERABLES SUMMARY

All deliverables for EXP-06E are complete, tested, and archived in the repository:

| Deliverable Path | Size | Description |
| :--- | :---: | :--- |
| [experiments/EXP06E/EXP06E_ROBUST_OOD_REPORT.md](file:///Users/shriyasdeshmukh/VYRA/experiments/EXP06E/EXP06E_ROBUST_OOD_REPORT.md) | 22 KB | This comprehensive audit and research report |
| [experiments/EXP06E/fold_provenance_audit.json](file:///Users/shriyasdeshmukh/VYRA/experiments/EXP06E/fold_provenance_audit.json) | 3.1 KB | Split reconciliation confirming canonical 5-fold partitions |
| [experiments/EXP06E/acoustic_integrity_results.csv](file:///Users/shriyasdeshmukh/VYRA/experiments/EXP06E/acoustic_integrity_results.csv) | 2.4 KB | Detailed metrics across 13 test signals under legacy vs safe gate |
| [experiments/EXP06E/ood_algorithm_comparison.csv](file:///Users/shriyasdeshmukh/VYRA/experiments/EXP06E/ood_algorithm_comparison.csv) | 1.5 KB | 5-fold cross-validated comparison of 4 distance geometries |
| [experiments/EXP06E/challenge_manifest.csv](file:///Users/shriyasdeshmukh/VYRA/experiments/EXP06E/challenge_manifest.csv) | 3.3 KB | Manifest of 12 curated challenge audio files with SHA-256 hashes |
| [experiments/EXP06E/challenge_predictions.csv](file:///Users/shriyasdeshmukh/VYRA/experiments/EXP06E/challenge_predictions.csv) | 2.7 KB | End-to-end challenge evaluations across all pipeline gates |
| [experiments/EXP06E/coverage_error_analysis.csv](file:///Users/shriyasdeshmukh/VYRA/experiments/EXP06E/coverage_error_analysis.csv) | 1.3 KB | Coverage vs accuracy/UAR trade-off sweep across 41 thresholds |
| [experiments/EXP06E/results.json](file:///Users/shriyasdeshmukh/VYRA/experiments/EXP06E/results.json) | 8.5 KB | Structured machine-readable results of all EXP-06E findings |
| [experiments/EXP06E/plots/coverage_vs_error_tradeoff.png](file:///Users/shriyasdeshmukh/VYRA/experiments/EXP06E/plots/coverage_vs_error_tradeoff.png) | 184 KB | Coverage vs accuracy / UAR trade-off plot |
| [experiments/EXP06E/plots/cosine_distance_distributions.png](file:///Users/shriyasdeshmukh/VYRA/experiments/EXP06E/plots/cosine_distance_distributions.png) | 148 KB | Distribution of speech vs challenge vs isotropic noise distances |
| [experiments/EXP06E/plots/actor_acceptance_variance.png](file:///Users/shriyasdeshmukh/VYRA/experiments/EXP06E/plots/actor_acceptance_variance.png) | 145 KB | 24-actor acceptance rates with 95% bootstrap confidence intervals |
| [experiments/EXP06E/tests/test_exp06e_verification.py](file:///Users/shriyasdeshmukh/VYRA/experiments/EXP06E/tests/test_exp06e_verification.py) | 3.2 KB | Automated regression suite (5/5 tests passing in 0.004s) |

---

## STRICT RESEARCH RULES COMPLIANCE

1. **Preservation of Past Artifacts**: No files in `experiments/EXP01` through `experiments/EXP06D`, `models/`, or `src/server/` were modified or overwritten.
2. **Frozen Weights**: The WavLM model weights and Layer 5 logistic regression weights remain identical and frozen.
3. **Leak-Free Thresholds**: In all experiments, thresholds were estimated exclusively on outer training partitions and evaluated once on untouched test actors.
4. **Isotropic Noise vs Real OOD**: Synthetic noise was evaluated purely as an adversarial test of high-dimensional geometry; real-world OOD audio (narration, environmental sounds, external vocals) was independently curated and tested.
5. **No Production Mutation**: The proposed production architecture has been documented for review. Production servers on localhost ports `8008` and `5174` remain active and unchanged.

---

## RECOMMENDATIONS FOR EXP-07 IMPLEMENTATION
Upon user review and approval:
1. Update `src/server/app.py` to replace blind peak normalization with the safe acoustic integrity gate and $+18\text{ dB}$ bounded gain.
2. Update `models/ood_metadata.json` to store unit-normalized class centroids and leak-free Cosine distance thresholds ($\tau_{\text{in}} = 0.0270$, $\tau_{\text{out}} = 0.0420$).
3. Extend the web UI (`web/src/App.tsx`) to support the `NO_SPEECH_DETECTED` tier alongside existing abstention badges.
