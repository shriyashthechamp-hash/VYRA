# VYRA EXP-06C — REAL-WORLD AUDIO RECORDING CHECKLIST

> **Mandate**: In accordance with experimental integrity guidelines, VYRA does not fabricate synthetic audio or simulate real human paralinguistics via text-to-speech. To evaluate real-world generalisation beyond the clean laboratory conditions of RAVDESS, provide genuine recordings conforming to the specifications below.

---

## 1. Technical Audio Specifications

All test recordings submitted for EXP-06C evaluation must satisfy:
- **Audio Format**: Uncompressed WAV (`PCM_16` or `PCM_24`).
- **Channels**: Single-channel Mono (if stereo, left channel will be converted to mono).
- **Sample Rate**: 16,000 Hz or 44,100 / 48,000 Hz (automatically anti-aliased and resampled to 16 kHz).
- **Duration**: **2.0 to 8.0 seconds** (strict production engine limits: minimum 0.50s, maximum 10.00s).
- **Peak Signal Level**: Between -6.0 dBFS and -1.0 dBFS (avoid clipping; minimum RMS energy > 0.001 to pass the silence guardrail).

---

## 2. Category Specifications & Script Suggestions

### Category A: Mathematics Narration (`mathematics_narration/`)
* **Objective**: Replicate the exact educational narration conditions where the frozen classifier misattributed 99.9% SAD due to domain mismatch.
* **Suggested Script**:
  > *"To solve the differential equation, we first separate the variables and integrate both sides with respect to time."*
* **Acoustics**: Quiet indoor room, lecture pacing, measured didactic intonation, neutral cadence.
* **Target Path**: `experiments/EXP06C/challenge_audio/mathematics_narration/math_narration_sample.wav`

### Category B: Natural Conversation (`natural_conversation/`)
* **Objective**: Test unscripted, spontaneous dialogue with overlapping frequencies and natural colloquial prosody.
* **Suggested Prompt**: Have two individuals discuss weekend plans or solve an interactive problem. Extract a 3-5 second continuous segment.
* **Acoustics**: Typical home or office room with slight reverberation; informal conversational pacing with micro-pauses.
* **Target Path**: `experiments/EXP06C/challenge_audio/natural_conversation/natural_dialogue_sample.wav`

### Category C: Neutral Reading (`neutral_reading/`)
* **Objective**: Evaluate continuous narrative prose reading from literature, audiobooks, or technical papers.
* **Suggested Script**:
  > *"The transformer architecture relies entirely on an attention mechanism to draw global dependencies between input and output."*
* **Acoustics**: Close-mic studio or podcasting setup; steady, articulation-focused delivery.
* **Target Path**: `experiments/EXP06C/challenge_audio/neutral_reading/audiobook_lecture_sample.wav`

### Category D: Noisy Speech (`noisy_speech/`)
* **Objective**: Verify that environmental acoustic degradation correctly triggers the OOD guardrail rather than an erroneous high-confidence affective prediction.
* **Suggested Setup**: Record clean speech while background coffee shop chatter, HVAC ventilation, or rain is audible (~10-15 dB SNR).
* **Suggested Script**:
  > *"Could you please send over the latest experiment summary when you get a chance?"*
* **Target Path**: `experiments/EXP06C/challenge_audio/noisy_speech/street_cafe_speech_sample.wav`

### Category E: Other Speakers (`other_speakers/`)
* **Objective**: Evaluate speakers with vocal timbres, accents, and age profiles distinct from the 24 North American actors in RAVDESS.
* **Existing Sample**: `experiments/EXP06C/challenge_audio/other_speakers/independent_vocal_harmonic.wav` (2.80s, available).

---

## 3. Drop-in Verification Instructions

When genuine WAV recordings are placed into their corresponding subdirectories, run:
```bash
.venv/bin/python experiments/EXP06C/evaluate_challenge_predictions.py
```
The script will compute the exact WavLM Layer 5 embedding, standardized distance $d_{\min}$, softmax probability distribution, entropy, and OOD status for each sample.
