# VYRA — Ready-to-Use Demo Audio Samples

This directory contains **5 curated, ready-to-use audio test files** sourced directly from the verified RAVDESS dataset for manual and automated evaluation on the VYRA Localhost Dashboard (`http://localhost:5174`) and REST API (`http://localhost:8008/predict`).

---

## 1. Candidate Selection Criteria

- **Distinct Emotion Classes (5):** Neutral, Happy, Sad, Angry, Fearful.
- **Distinct Actors (5):** Each recording comes from a different speaker (3 male, 2 female).
- **Supported Duration:** Every file is between 3.1s and 3.8s (strictly within the validated $[0.50\text{s}, 10.00\text{s}]$ operational window).
- **Audio Integrity:** Original studio audio quality is preserved byte-for-byte (PCM WAV, mono, 48 kHz, 16-bit). The production inference engine automatically performs high-quality resampling (`librosa.resample(soxr_hq)`) to 16 kHz in memory during inference.

---

## 2. File Manifest & Metadata

| File Name | Actor ID | Gender | Target Emotion | Statement Spoken | Duration | Sample Rate | Channels | Format | Original RAVDESS Source |
|:---|:---:|:---:|:---:|:---|:---:|:---:|:---:|:---:|:---|
| **`01_neutral.wav`** | Actor 01 | Male | **Neutral** | *"Kids are talking by the door"* | 3.303 s | 48,000 Hz | 1 (Mono) | PCM_16 | `datasets/raw/ravdess/Audio_Speech_Actors_01-24/Actor_01/03-01-01-01-01-01-01.wav` |
| **`02_happy.wav`** | Actor 02 | Female | **Happy** | *"Kids are talking by the door"* | 3.604 s | 48,000 Hz | 1 (Mono) | PCM_16 | `datasets/raw/ravdess/Audio_Speech_Actors_01-24/Actor_02/03-01-03-01-01-01-02.wav` |
| **`03_sad.wav`** | Actor 03 | Male | **Sad** | *"Kids are talking by the door"* | 3.604 s | 48,000 Hz | 1 (Mono) | PCM_16 | `datasets/raw/ravdess/Audio_Speech_Actors_01-24/Actor_03/03-01-04-01-01-01-03.wav` |
| **`04_angry.wav`** | Actor 04 | Female | **Angry** | *"Kids are talking by the door"* | 3.704 s | 48,000 Hz | 1 (Mono) | PCM_16 | `datasets/raw/ravdess/Audio_Speech_Actors_01-24/Actor_04/03-01-05-01-01-01-04.wav` |
| **`05_fearful.wav`** | Actor 05 | Male | **Fearful** | *"Kids are talking by the door"* | 3.136 s | 48,000 Hz | 1 (Mono) | PCM_16 | `datasets/raw/ravdess/Audio_Speech_Actors_01-24/Actor_05/03-01-06-01-01-01-05.wav` |

---

## 3. Localhost Pipeline Verification Results

All 5 files were evaluated through the active VYRA inference pipeline (`http://localhost:8008/predict`) running the frozen WavLM Base Plus Layer 5 global concatenation classifier ($C=1.0$, `class_weight='balanced'`) and OOD Acoustic Manifold Guardrail.

### Summary Table

| File | Ground Truth | Predicted Class | Top Probability | Confidence Tier | OOD Status | Min Centroid Distance $d_{\min}$ | Interpretation Eligibility | Total Latency | Real-Time Factor (RTF) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `01_neutral.wav` | Neutral | **neutral** | **99.8%** | `HIGH` | `IN_DISTRIBUTION` | 31.32 ($<45.0$) | **ELIGIBLE** | 697.8 ms* | 0.211x |
| `02_happy.wav` | Happy | **happy** | **99.4%** | `HIGH` | `IN_DISTRIBUTION` | 34.73 ($<45.0$) | **ELIGIBLE** | 56.9 ms | 0.016x |
| `03_sad.wav` | Sad | **sad** | **99.8%** | `HIGH` | `IN_DISTRIBUTION` | 31.47 ($<45.0$) | **ELIGIBLE** | 54.5 ms | 0.015x |
| `04_angry.wav` | Angry | **angry** | **99.7%** | `HIGH` | `IN_DISTRIBUTION` | 34.43 ($<45.0$) | **ELIGIBLE** | 60.7 ms | 0.016x |
| `05_fearful.wav` | Fearful | **fearful** | **99.8%** | `HIGH` | `IN_DISTRIBUTION` | 37.25 ($<45.0$) | **ELIGIBLE** | 46.3 ms | 0.015x |

*\*Note: Sample 1 includes initial PyTorch graph and kernel initialization latency; subsequent queries run at steady-state ~50–60 ms ($>60\times$ faster than real-time).*

---

## 4. Full 8-Class Probability Distributions (%)

| File | Angry | Calm | Disgust | Fearful | Happy | Neutral | Sad | Surprised |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`01_neutral.wav`** | 0.00% | 0.04% | 0.00% | 0.00% | 0.08% | **99.80%** | 0.05% | 0.01% |
| **`02_happy.wav`** | 0.22% | 0.15% | 0.00% | 0.00% | **99.40%** | 0.20% | 0.02% | 0.02% |
| **`03_sad.wav`** | 0.00% | 0.09% | 0.04% | 0.01% | 0.00% | 0.08% | **99.78%** | 0.00% |
| **`04_angry.wav`** | **99.71%** | 0.00% | 0.02% | 0.00% | 0.02% | 0.20% | 0.04% | 0.01% |
| **`05_fearful.wav`** | 0.00% | 0.00% | 0.00% | **99.77%** | 0.00% | 0.00% | 0.00% | 0.23% |

---

## 5. How to Test in the Browser

1. Open your browser and navigate to:
   ```
   http://localhost:5174
   ```
2. In the **"01 Acoustic Input & Signal Inspection"** panel, drag and drop any file from the `demo_samples/` folder into the dropzone (or click *"browse"* and select it).
3. The Web Audio visualizer will render the envelope and display the duration (e.g. `3.30s`), sample rate (`48,000 Hz`), and audio channel (`Mono`).
4. Click **"Execute Paralinguistic Inference"**.
5. The **"02 Paralinguistic Inference & Affect Diagnostics"** panel will display:
   - Predicted Emotion Class
   - Softmax Probability & Calibrated Confidence Tier (`HIGH CONFIDENCE`)
   - Manifold Guardrail Status (`VALID IN-DISTRIBUTION`, $d_{\min} < 45.0$)
   - Complete 8-class probability bars
   - High-precision latency telemetry
