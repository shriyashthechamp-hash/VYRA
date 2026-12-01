# EXP-04: Telephony and Acoustic Degradation Evaluation Report

- **Evaluation Goal:** Quantify the robustness of frozen WavLM Base Plus representations and hybrid prosodic features under controlled telephony, bandwidth truncation, and environmental noise conditions.
- **Evaluation Subset:** Fold 1 (300 test utterances, Actors 01–05, speaker-disjoint from training).
- **Training Set:** Clean 16 kHz audio from Folds 2–5 (1,140 utterances).
- **Classifier:** Regularized Logistic Regression (`C=1.0, class_weight='balanced'`).

---

## 1. Experimental Conditions and Simulation Fidelity

| Condition | Mathematical Formulation | Acoustic / Channel Simulation Target |
| :--- | :--- | :--- |
| **1. Clean 16 kHz** | Raw studio audio resampled to 16 kHz | Baseline studio quality reference (uncompressed). |
| **2. Telephone Bandpass (300–3,400 Hz)** | 4th-order Butterworth bandpass filter ($f_{low}=300$ Hz, $f_{high}=3400$ Hz) | Classical narrow-band POTS / PSTN telephone channel frequency response. |
| **3. Resampled 8 kHz Telephone** | Downsampled to 8 kHz using `soxr_hq` (anti-aliased), then upsampled to 16 kHz | Legacy G.711 narrow-band telephony sampling rate simulation. |
| **4. Additive Noise (+20 dB SNR)** | $y_{noisy} = y + \mathcal{N}(0, \sigma^2)$ where $\text{SNR} = 10 \log_{10}(P_{signal}/P_{noise}) = 20\text{ dB}$ | Moderate background noise (ambient contact center / office environment). |
| **5. Additive Noise (+10 dB SNR)** | Additive Gaussian white noise at +10 dB SNR | High background noise (street, mobile, speakerphone environment). |

*Scientific Disclaimer:* These simulations evaluate controlled linear bandpass filtering and additive Gaussian noise. They do **not** simulate nonlinear non-stationary lossy speech codecs (e.g., AMR-NB, AMR-WB, Opus) or packet loss / jitter.

---

## 2. Experimental Results

| Condition | WavLM Concat Accuracy | WavLM Concat UAR | Hybrid Concat Accuracy | Hybrid Concat UAR | $\Delta$ UAR (Hybrid vs. WavLM) | Performance Drop vs. Clean |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Clean 16 kHz Baseline** | 72.00% | 72.19% | 73.00% | 73.44% | +1.25% | Baseline |
| **Telephone Bandpass (300–3400 Hz)** | 68.33% | 68.44% | 67.67% | 67.81% | -0.63% | -3.75% (WavLM) / -5.63% (Hybrid) |
| **Resampled 8 kHz Telephone** | 70.00% | 70.00% | 70.00% | 70.31% | +0.31% | -2.19% (WavLM) / -3.13% (Hybrid) |
| **Additive Noise (+20 dB SNR)** | 42.67% | 42.50% | 42.67% | 42.50% | 0.00% | -29.69% (Severe) |
| **Additive Noise (+10 dB SNR)** | 21.67% | 20.62% | 22.67% | 21.88% | +1.26% | -51.57% (Catastrophic) |

---

## 3. Analysis & Production Recommendations

### Finding 1: Narrow-band Telephony Resilience
WavLM Base Plus exhibits remarkable resilience to spectral truncation:
- Restricting audio to the telephone frequency range (300–3,400 Hz) resulted in only a **3.75 percentage point drop** in UAR (from 72.19% to 68.44%).
- 8 kHz downsampling with anti-aliasing resulted in only a **2.19 percentage point drop** (70.00% UAR).
- **Explanation:** In speech, the primary acoustic cues for vocal arousal (vocal tract resonance, F1/F2 formant positions, harmonic density) reside predominantly between 300 Hz and 3,000 Hz. WavLM’s self-attention captures these mid-frequency patterns even when low-frequency glottal fundamental pulses ($< 300$ Hz) and high-frequency frication cues ($> 3,400$ Hz) are filtered out.

### Finding 2: Vulnerability to Additive Noise
In stark contrast to bandpass filtering, additive broadband noise causes immediate, catastrophic failure:
- At +20 dB SNR (common in busy rooms or hands-free environments), UAR plunges to **42.50%**.
- At +10 dB SNR, UAR collapses to **20.62%** (near random guess level of 12.5%).
- **Explanation:** Pretrained WavLM Base Plus was trained with masked speech modeling on clean/moderately noisy speech, but its convolutional feature extractor lacks denoising inductive biases. High-frequency noise corrupts the raw waveform convolutions, distorting the frame-level representations before they reach the Transformer layers.

### Architectural Takeaways for VYRA Telephony Pipelines:
1. **Frontend Speech Enhancement is Mandatory:** In collection telephony or contact-center environments, an upstream speech enhancement / noise suppression frontend (e.g., DeepFilterNet, DTLN) or multi-condition noise-augmented training is non-negotiable.
2. **Bandwidth Resampling is Viable:** Resampling 8 kHz telephone audio to 16 kHz using high-quality anti-aliased interpolation (`soxr_hq`) is sufficient for WavLM to operate at ~70% UAR without requiring narrow-band retraining.
