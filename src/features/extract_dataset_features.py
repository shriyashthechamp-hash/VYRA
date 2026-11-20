#!/usr/bin/env python3
"""
Batch acoustic feature extraction script.
Processes all audio files in the manifest, extracts acoustic feature vectors,
and saves a consolidated feature matrix alongside metadata.
"""

import os
import sys
import time
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.audio.processor import AudioProcessor
from src.features.acoustic_features import extract_acoustic_features

def process_single_file(row_dict):
    processor = AudioProcessor(target_sr=16000, normalize_amplitude=True)
    file_path = row_dict["relative_path"]
    try:
        y, sr, _ = processor.load_audio(file_path)
        feats = extract_acoustic_features(y, sr)
        feats.update(row_dict)
        return feats, None
    except Exception as e:
        return None, (file_path, str(e))

def extract_all_features(
    manifest_csv: str = "datasets/metadata/ravdess_manifest.csv",
    output_csv: str = "datasets/processed/ravdess_features.csv",
    max_workers: int = 4
):
    df_manifest = pd.read_csv(manifest_csv)
    print(f"Starting feature extraction for {len(df_manifest)} utterances...")
    start_time = time.time()
    
    records = df_manifest.to_dict(orient="records")
    feature_rows = []
    errors = []
    
    # Process with ProcessPoolExecutor (4 workers optimal for M4 16GB)
    total_files = len(records)
    completed = 0
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(process_single_file, r): r for r in records}
        for fut in as_completed(futures):
            completed += 1
            if completed % 200 == 0 or completed == total_files:
                print(f"Extracted {completed}/{total_files} ({completed/total_files*100:.1f}%) files...")
            res, err = fut.result()
            if res is not None:
                feature_rows.append(res)
            else:
                errors.append(err)
                
    elapsed = time.time() - start_time
    print(f"Feature extraction completed in {elapsed:.2f} seconds ({len(feature_rows)} succeeded, {len(errors)} failed).")
    
    if errors:
        print(f"Errors encountered in {len(errors)} files: {errors[:5]}")
        
    df_features = pd.DataFrame(feature_rows)
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    df_features.to_csv(output_csv, index=False)
    print(f"Saved feature matrix to {output_csv} (Shape: {df_features.shape})")
    
    return df_features

if __name__ == "__main__":
    extract_all_features()
