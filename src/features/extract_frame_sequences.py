#!/usr/bin/env python3
"""
Extract and cache unpadded frame-level activations for Layer 5 and Layer 6
of WavLM Base Plus across all 1,440 RAVDESS utterances.
"""

import os
import sys
import time
import numpy as np
import pandas as pd
import torch
import soundfile as sf
import librosa
from transformers import AutoModel, AutoFeatureExtractor

MODEL_ID = "microsoft/wavlm-base-plus"
TARGET_SR = 16000
MANIFEST_PATH = "datasets/metadata/ravdess_manifest.csv"
OUTPUT_DIR = "datasets/processed/wavlm_frame_sequences"


def load_audio_clip(file_path: str) -> np.ndarray:
    """Loads mono 16 kHz audio, normalized."""
    data, sr = sf.read(file_path, dtype="float32", always_2d=True)
    if data.shape[1] > 1:
        y = np.mean(data, axis=1)
    else:
        y = data[:, 0]

    if sr != TARGET_SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=TARGET_SR, res_type="soxr_hq")

    max_abs = np.max(np.abs(y)) if len(y) > 0 else 0.0
    if max_abs > 1e-6:
        y = y / max_abs
    return y


def extract_frame_sequences():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    manifest_df = pd.read_csv(MANIFEST_PATH)
    n_samples = len(manifest_df)

    l5_path = os.path.join(OUTPUT_DIR, "layer_5_frames.pt")
    l6_path = os.path.join(OUTPUT_DIR, "layer_6_frames.pt")
    out_manifest = os.path.join(OUTPUT_DIR, "manifest.csv")

    if os.path.exists(l5_path) and os.path.exists(l6_path) and os.path.exists(out_manifest):
        print(f"Frame sequences already exist in {OUTPUT_DIR}. Validating...")
        l5_data = torch.load(l5_path, map_location="cpu", weights_only=False)
        l6_data = torch.load(l6_path, map_location="cpu", weights_only=False)
        if len(l5_data) == n_samples and len(l6_data) == n_samples:
            print(f"Validation successful: {len(l5_data)} utterances available.")
            return

    print("Initializing WavLM Base Plus for Layer 5 & 6 frame extraction...")
    feature_extractor = AutoFeatureExtractor.from_pretrained(MODEL_ID)
    model = AutoModel.from_pretrained(MODEL_ID)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    # Truncate layers to 7 to compute only layers 0..6 (Layer 0 = post-CNN, Layers 1-6 = Transformer)
    model.encoder.layers = model.encoder.layers[:7]
    model.to("cpu")

    layer_5_list = []
    layer_6_list = []

    print(f"Extracting frame sequences for {n_samples} RAVDESS utterances...")
    start_time = time.time()

    for idx, row in manifest_df.iterrows():
        audio_path = row["relative_path"]
        y = load_audio_clip(audio_path)

        inputs = feature_extractor(y, sampling_rate=TARGET_SR, return_tensors="pt")
        with torch.inference_mode():
            outputs = model(input_values=inputs.input_values, output_hidden_states=True)

        # Grab Layer 5 and Layer 6: [T_i, 768] in float16
        h5 = outputs.hidden_states[5][0].cpu().to(torch.float16)
        h6 = outputs.hidden_states[6][0].cpu().to(torch.float16)

        layer_5_list.append(h5)
        layer_6_list.append(h6)

        if (idx + 1) % 100 == 0 or (idx + 1) == n_samples:
            elapsed = time.time() - start_time
            rate = (idx + 1) / elapsed
            remaining = (n_samples - (idx + 1)) / rate
            print(
                f"[{idx+1}/{n_samples}] ({((idx+1)/n_samples)*100:.1f}%) | "
                f"Elapsed: {elapsed:.1f}s | Rate: {rate:.1f} utt/s | Remaining: {remaining:.1f}s"
            )

    print(f"Saving frame sequences to {OUTPUT_DIR}...")
    torch.save(layer_5_list, l5_path)
    torch.save(layer_6_list, l6_path)
    manifest_df.to_csv(out_manifest, index=False)

    l5_size_mb = os.path.getsize(l5_path) / (1024 * 1024)
    l6_size_mb = os.path.getsize(l6_path) / (1024 * 1024)
    print(
        f"Extraction complete in {time.time() - start_time:.1f}s! "
        f"Saved Layer 5 ({l5_size_mb:.1f} MB) and Layer 6 ({l6_size_mb:.1f} MB)."
    )


if __name__ == "__main__":
    extract_frame_sequences()
