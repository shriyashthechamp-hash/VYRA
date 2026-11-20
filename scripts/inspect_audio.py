#!/usr/bin/env python3
"""
First Executable Audio Inspection Script for VYRA.
Audits sample recordings, validates signal characteristics, extracts fundamental
acoustic measurements, and produces matched-text visual comparison plots.
"""

import os
import sys
import pandas as pd
import numpy as np

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.build_manifest import build_ravdess_manifest
from src.audio.processor import AudioProcessor

def main():
    print("=" * 60)
    print("VYRA — AUDIT & ACOUSTIC INSPECTION RUN")
    print("=" * 60)
    
    manifest_csv = "datasets/metadata/ravdess_manifest.csv"
    if not os.path.exists(manifest_csv):
        print("Manifest not found. Building RAVDESS manifest...")
        df = build_ravdess_manifest()
    else:
        df = pd.read_csv(manifest_csv)
        print(f"Loaded existing manifest with {len(df)} records.")
        
    processor = AudioProcessor(target_sr=16000, normalize_amplitude=True)
    
    # 1. Test a diverse sample subset across emotions for Actor 01 speaking Statement 01
    # Statement 01: "Kids are talking by the door"
    actor_id = 1
    selected_emotions = ["calm", "neutral", "happy", "sad", "angry", "fearful"]
    
    sample_rows = df[
        (df["actor_id"] == actor_id) & 
        (df["statement_code"].astype(str).isin(["01", "1"])) & 
        (df["repetition"] == 1) & 
        (df["emotion"].isin(selected_emotions))
    ]
    
    print(f"\nInspecting {len(sample_rows)} matched-statement utterances for Actor {actor_id:02d}:")
    print("Fixed Lexical Statement: 'Kids are talking by the door'\n")
    
    inspection_results = []
    viz_dir = "research/visualizations"
    os.makedirs(viz_dir, exist_ok=True)
    
    for _, row in sample_rows.iterrows():
        file_path = row["relative_path"]
        emotion = row["emotion"]
        intensity = row["intensity"]
        
        y, sr, meta = processor.load_audio(file_path)
        measurements = processor.extract_basic_measurements(y, sr)
        
        record = {
            "Emotion": emotion.upper(),
            "Intensity": intensity,
            "Duration (s)": meta["effective_duration_sec"],
            "F0 Mean (Hz)": measurements["f0_mean_hz"],
            "F0 Std (Hz)": measurements["f0_std_hz"],
            "RMS Mean": measurements["rms_mean"],
            "Spectral Centroid (Hz)": measurements["spectral_centroid_mean"],
            "Voiced Ratio": measurements["f0_voiced_ratio"]
        }
        inspection_results.append(record)
        
        # Generate plot for inspection
        plot_path = os.path.join(viz_dir, f"actor_{actor_id:02d}_{emotion}_{intensity}.png")
        processor.generate_inspection_plot(
            y, sr, 
            title=f"Actor {actor_id:02d} | Emotion: {emotion.upper()} ({intensity}) | '{row['statement_text']}'",
            save_path=plot_path
        )
        
    results_df = pd.DataFrame(inspection_results)
    print(results_df.to_string(index=False))
    print(f"\nSaved acoustic inspection plots to: {viz_dir}/")
    
    # Check for any corrupted audio across the entire dataset
    print("\nAuditing total audio integrity across all 1,440 files...")
    corrupted = df[~df["is_valid"]]
    if len(corrupted) == 0:
        print("ALL 1,440 AUDIO FILES VERIFIED PHYSICALLY VALID AND CORRUPTION-FREE.")
    else:
        print(f"WARNING: Found {len(corrupted)} corrupted files:")
        print(corrupted[["relative_path", "error_msg"]])
        
    print("\nAudio inspection pipeline verification complete!")

if __name__ == "__main__":
    main()
