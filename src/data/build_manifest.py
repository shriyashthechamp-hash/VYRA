#!/usr/bin/env python3
"""
Manifest builder for RAVDESS dataset.
Extracts metadata from filename conventions, inspects physical audio attributes,
assigns speaker-independent cross-validation folds, and saves CSV + JSONL manifests.
"""

import os
import glob
import json
import soundfile as sf
import pandas as pd
from pathlib import Path

# Mapping tables according to official RAVDESS specification
MODALITY_MAP = {
    "01": "full_av",
    "02": "video_only",
    "03": "audio_only"
}

VOCAL_CHANNEL_MAP = {
    "01": "speech",
    "02": "song"
}

EMOTION_MAP = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised"
}

INTENSITY_MAP = {
    "01": "normal",
    "02": "strong"
}

STATEMENT_MAP = {
    "01": "Kids are talking by the door",
    "02": "Dogs are sitting by the door"
}

# Speaker fold assignment for 5-fold speaker-independent CV (balanced male/female)
# Actors: odd = Male, even = Female
ACTOR_FOLD_MAP = {
    "01": 1, "02": 1, "03": 1, "04": 1, "05": 1,
    "06": 2, "07": 2, "08": 2, "09": 2, "10": 2,
    "11": 3, "12": 3, "13": 3, "14": 3, "15": 3,
    "16": 4, "17": 4, "18": 4, "19": 4, "20": 4,
    "21": 5, "22": 5, "23": 5, "24": 5
}

def build_ravdess_manifest(
    ravdess_dir: str = "datasets/raw/ravdess/Audio_Speech_Actors_01-24",
    output_csv: str = "datasets/metadata/ravdess_manifest.csv",
    output_jsonl: str = "datasets/metadata/ravdess_manifest.jsonl"
) -> pd.DataFrame:
    records = []
    wav_paths = sorted(glob.glob(os.path.join(ravdess_dir, "Actor_*", "*.wav")))
    
    print(f"Discovered {len(wav_paths)} audio files in {ravdess_dir}...")
    
    corrupted_count = 0
    for path in wav_paths:
        filename = os.path.basename(path)
        stem = Path(filename).stem
        parts = stem.split("-")
        
        if len(parts) != 7:
            print(f"Warning: Unexpected filename pattern: {filename}")
            continue
            
        modality_code, channel_code, emotion_code, intensity_code, statement_code, rep_code, actor_code = parts
        
        # Audio file inspection
        try:
            info = sf.info(path)
            duration_sec = round(info.duration, 4)
            sample_rate = info.samplerate
            channels = info.channels
            subtype = info.subtype
            is_valid = True
            error_msg = None
        except Exception as e:
            duration_sec = None
            sample_rate = None
            channels = None
            subtype = None
            is_valid = False
            error_msg = str(e)
            corrupted_count += 1
            
        actor_id_int = int(actor_code)
        gender = "female" if actor_id_int % 2 == 0 else "male"
        speaker_id = f"actor_{actor_code}"
        
        record = {
            "relative_path": os.path.relpath(path, start="."),
            "dataset": "ravdess",
            "speaker_id": speaker_id,
            "actor_id": actor_id_int,
            "gender": gender,
            "original_filename": filename,
            "modality": MODALITY_MAP.get(modality_code, "unknown"),
            "vocal_channel": VOCAL_CHANNEL_MAP.get(channel_code, "unknown"),
            "emotion": EMOTION_MAP.get(emotion_code, "unknown"),
            "emotion_code": emotion_code,
            "intensity": INTENSITY_MAP.get(intensity_code, "unknown"),
            "statement_code": statement_code,
            "statement_text": STATEMENT_MAP.get(statement_code, "unknown"),
            "repetition": int(rep_code),
            "duration_sec": duration_sec,
            "sample_rate": sample_rate,
            "channels": channels,
            "codec": subtype,
            "is_valid": is_valid,
            "error_msg": error_msg,
            "cv_fold": ACTOR_FOLD_MAP.get(actor_code, -1)
        }
        records.append(record)
        
    df = pd.DataFrame(records)
    
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(f"Saved manifest CSV to {output_csv} ({len(df)} records)")
    
    with open(output_jsonl, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    print(f"Saved manifest JSONL to {output_jsonl}")
    
    print("\n--- Manifest Summary ---")
    print(f"Total files: {len(df)}")
    print(f"Corrupted / Invalid: {corrupted_count}")
    print(f"Emotions distribution:\n{df['emotion'].value_counts()}")
    print(f"Gender distribution:\n{df['gender'].value_counts()}")
    print(f"Statements distribution:\n{df['statement_text'].value_counts()}")
    print(f"Folds distribution:\n{df['cv_fold'].value_counts().sort_index()}")
    
    return df

if __name__ == "__main__":
    build_ravdess_manifest()
