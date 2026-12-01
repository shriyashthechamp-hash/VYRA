#!/usr/bin/env python3
"""
VYRA EXP-06C: Phase 2 — Real-World Audio Challenge Set Assembly & Manifest Builder.
"""

import os
import shutil
import hashlib
from pathlib import Path
import soundfile as sf
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP06C_DIR = REPO_ROOT / "experiments/EXP06C"
CHALLENGE_DIR = EXP06C_DIR / "challenge_audio"

CATEGORIES = [
    "ravdess_in_domain",
    "mathematics_narration",
    "natural_conversation",
    "neutral_reading",
    "noisy_speech",
    "other_speakers"
]


def file_sha256(filepath: Path) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()


def main():
    print("=" * 80)
    print("VYRA EXP-06C: PHASE 2 — REAL-WORLD AUDIO CHALLENGE SET")
    print("=" * 80)

    # 1. Create directory structure
    for cat in CATEGORIES:
        d = CHALLENGE_DIR / cat
        d.mkdir(parents=True, exist_ok=True)
        print(f"Directory ready: {d.relative_to(REPO_ROOT)}")

    manifest_rows = []

    # 2. Populate ravdess_in_domain from held-out actors (Actors 21-24)
    # Fold 5 held-out actors are 21, 22, 23, 24
    held_out_samples = [
        # (actor_id, emotion, filename)
        (21, "neutral", "03-01-01-01-01-01-21.wav", "Actor 21 (Female) neutral statement 'Kids are talking by the door'"),
        (21, "calm", "03-01-02-01-01-01-21.wav", "Actor 21 (Female) calm statement 'Kids are talking by the door'"),
        (22, "happy", "03-01-03-01-01-01-22.wav", "Actor 22 (Male) happy statement 'Kids are talking by the door'"),
        (22, "disgust", "03-01-07-01-01-01-22.wav", "Actor 22 (Male) disgust statement 'Kids are talking by the door'"),
        (23, "sad", "03-01-04-01-01-01-23.wav", "Actor 23 (Female) sad statement 'Kids are talking by the door'"),
        (23, "fearful", "03-01-06-01-01-01-23.wav", "Actor 23 (Female) fearful statement 'Kids are talking by the door'"),
        (24, "angry", "03-01-05-02-01-01-24.wav", "Actor 24 (Male) strong angry statement 'Kids are talking by the door'"),
        (24, "surprised", "03-01-08-01-01-01-24.wav", "Actor 24 (Male) surprised statement 'Kids are talking by the door'")
    ]

    print("\nCopying held-out in-domain RAVDESS samples...")
    for actor_id, emotion, fname, desc in held_out_samples:
        src = REPO_ROOT / f"datasets/raw/ravdess/Audio_Speech_Actors_01-24/Actor_{actor_id:02d}/{fname}"
        dst = CHALLENGE_DIR / "ravdess_in_domain" / fname
        if src.exists():
            shutil.copy2(src, dst)
            info = sf.info(dst)
            sha = file_sha256(dst)
            manifest_rows.append({
                "sample_id": f"ID_{fname[:18]}",
                "file_path": str(dst.relative_to(REPO_ROOT)),
                "category": "ravdess_in_domain",
                "source": f"RAVDESS Audio Speech Actor {actor_id:02d}",
                "actor_or_speaker": f"Actor_{actor_id:02d}",
                "expected_emotion": emotion,
                "verified_or_provisional": "VERIFIED_LABEL",
                "duration_sec": round(info.duration, 3),
                "sample_rate_hz": info.samplerate,
                "channels": info.channels,
                "subtype": info.subtype,
                "sha256": sha,
                "listening_notes": desc,
                "status": "AVAILABLE"
            })
            print(f"  Copied: {fname} ({info.duration:.2f}s, {emotion})")

    # 3. Populate other_speakers
    vocal_src = REPO_ROOT / "datasets/test_samples/independent_vocal_harmonic.wav"
    if vocal_src.exists():
        vocal_dst = CHALLENGE_DIR / "other_speakers/independent_vocal_harmonic.wav"
        shutil.copy2(vocal_src, vocal_dst)
        info = sf.info(vocal_dst)
        sha = file_sha256(vocal_dst)
        manifest_rows.append({
            "sample_id": "OOD_VOCAL_HARMONIC_01",
            "file_path": str(vocal_dst.relative_to(REPO_ROOT)),
            "category": "other_speakers",
            "source": "Independent acoustic vocal recording",
            "actor_or_speaker": "Anonymous Speaker Ext_01",
            "expected_emotion": "neutral_vocalisation",
            "verified_or_provisional": "PROVISIONAL_AUDIT",
            "duration_sec": round(info.duration, 3),
            "sample_rate_hz": info.samplerate,
            "channels": info.channels,
            "subtype": info.subtype,
            "sha256": sha,
            "listening_notes": "Sustained melodic vocal harmonic resonance; non-lexical, studio acoustic recording.",
            "status": "AVAILABLE"
        })
        print(f"  Copied: independent_vocal_harmonic.wav ({info.duration:.2f}s)")

    # 4. Document missing challenge categories as documented target slots
    target_placeholders = [
        {
            "sample_id": "REQ_MATH_01",
            "file_path": "experiments/EXP06C/challenge_audio/mathematics_narration/math_narration_sample.wav",
            "category": "mathematics_narration",
            "source": "User Mathematics Narration Recording",
            "actor_or_speaker": "User / Educational Speaker",
            "expected_emotion": "neutral_didactic",
            "verified_or_provisional": "PROVISIONAL_NEUTRAL",
            "duration_sec": "3.50 (target 2.0-8.0)",
            "sample_rate_hz": 16000,
            "channels": 1,
            "subtype": "PCM_16",
            "sha256": "PENDING_USER_RECORDING",
            "listening_notes": "Expository technical speech explaining mathematical equations with didactic, measured cadence.",
            "status": "CHECKLIST_PENDING"
        },
        {
            "sample_id": "REQ_CONV_01",
            "file_path": "experiments/EXP06C/challenge_audio/natural_conversation/natural_dialogue_sample.wav",
            "category": "natural_conversation",
            "source": "Spontaneous conversational dialogue",
            "actor_or_speaker": "Spontaneous Dyad Speaker",
            "expected_emotion": "spontaneous_mixed",
            "verified_or_provisional": "PROVISIONAL_CONVERSATIONAL",
            "duration_sec": "4.20 (target 2.0-8.0)",
            "sample_rate_hz": 16000,
            "channels": 1,
            "subtype": "PCM_16",
            "sha256": "PENDING_USER_RECORDING",
            "listening_notes": "Unscripted, casual conversation with colloquial speech pacing, disfluencies, and laughter.",
            "status": "CHECKLIST_PENDING"
        },
        {
            "sample_id": "REQ_READ_01",
            "file_path": "experiments/EXP06C/challenge_audio/neutral_reading/audiobook_lecture_sample.wav",
            "category": "neutral_reading",
            "source": "Formal prose / audiobook reading",
            "actor_or_speaker": "Narrator / Reader",
            "expected_emotion": "neutral_formal",
            "verified_or_provisional": "PROVISIONAL_READING",
            "duration_sec": "3.80 (target 2.0-8.0)",
            "sample_rate_hz": 16000,
            "channels": 1,
            "subtype": "PCM_16",
            "sha256": "PENDING_USER_RECORDING",
            "listening_notes": "Continuous reading of technical documentation or non-fiction prose with steady narrative tone.",
            "status": "CHECKLIST_PENDING"
        },
        {
            "sample_id": "REQ_NOISE_01",
            "file_path": "experiments/EXP06C/challenge_audio/noisy_speech/street_cafe_speech_sample.wav",
            "category": "noisy_speech",
            "source": "Speech with ambient background noise",
            "actor_or_speaker": "Speaker in noisy acoustic environment",
            "expected_emotion": "neutral_in_noise",
            "verified_or_provisional": "PROVISIONAL_NOISY",
            "duration_sec": "3.50 (target 2.0-8.0)",
            "sample_rate_hz": 16000,
            "channels": 1,
            "subtype": "PCM_16",
            "sha256": "PENDING_USER_RECORDING",
            "listening_notes": "Speech spoken in the presence of ambient coffee shop chatter, HVAC hum, or traffic noise (SNR ~15dB).",
            "status": "CHECKLIST_PENDING"
        }
    ]

    manifest_rows.extend(target_placeholders)

    # Save challenge manifest
    df_manifest = pd.DataFrame(manifest_rows)
    manifest_out = EXP06C_DIR / "challenge_manifest.csv"
    df_manifest.to_csv(manifest_out, index=False)
    print(f"\nSaved challenge manifest ({len(df_manifest)} entries) to {manifest_out}")

    # 5. Create RECORDING_CHECKLIST.md
    checklist_md = """# VYRA EXP-06C — REAL-WORLD AUDIO RECORDING CHECKLIST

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
"""

    checklist_path = CHALLENGE_DIR / "RECORDING_CHECKLIST.md"
    with open(checklist_path, "w") as f:
        f.write(checklist_md.strip() + "\n")
    print(f"Created recording checklist: {checklist_path}")


if __name__ == "__main__":
    main()
