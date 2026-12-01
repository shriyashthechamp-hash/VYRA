#!/usr/bin/env python3
"""
WavLM Base Plus Feature Extractor for VYRA.
Loads microsoft/wavlm-base-plus in frozen evaluation mode.
Extracts unpadded contextual embeddings (768-dim Mean, 768-dim Std, 1536-dim Concat)
for all 1,440 RAVDESS utterances.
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
from typing import Dict, Any, List, Tuple

MODEL_ID = "microsoft/wavlm-base-plus"
TARGET_SR = 16000

class WavLMExtractor:
    def __init__(
        self,
        model_id: str = MODEL_ID,
        device: str = None,
        cache_dir: str = None
    ):
        self.model_id = model_id
        
        # Device selection: Apple Silicon MPS if available, else CPU
        if device is None:
            if torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)
            
        print(f"Initializing WavLM Extractor on device: {self.device}...")
        start_load = time.time()
        
        self.feature_extractor = AutoFeatureExtractor.from_pretrained(
            model_id, cache_dir=cache_dir
        )
        self.model = AutoModel.from_pretrained(
            model_id, cache_dir=cache_dir
        )
        
        # Strict evaluation mode & complete parameter freeze
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False
            
        self.model.to(self.device)
        self.load_time_sec = round(time.time() - start_load, 2)
        print(f"Loaded {model_id} in {self.load_time_sec}s. Parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        print(f"Hidden Dimension: {self.model.config.hidden_size}")

    def load_audio_clip(self, file_path: str) -> np.ndarray:
        """Loads and converts audio to mono 16 kHz float32 array."""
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

    @torch.inference_mode()
    def extract_single(self, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Extracts temporal Mean, Std, and Concat pooled embeddings for a single unpadded clip.
        Using unpadded single-clip inference strictly eliminates any padding artifacts
        or cross-utterance attention interference.
        """
        inputs = self.feature_extractor(
            y,
            sampling_rate=TARGET_SR,
            return_tensors="pt"
        )
        input_values = inputs.input_values.to(self.device)
        
        outputs = self.model(input_values=input_values)
        hidden_states = outputs.last_hidden_state[0]  # [T, 768]
        
        # Temporal pooling over all valid frames
        h_mean = torch.mean(hidden_states, dim=0).cpu().numpy().astype(np.float32)
        h_std = torch.std(hidden_states, dim=0).cpu().numpy().astype(np.float32)
        h_concat = np.concatenate([h_mean, h_std], axis=0).astype(np.float32)
        
        return h_mean, h_std, h_concat

def extract_ravdess_wavlm_embeddings(
    manifest_csv: str = "datasets/metadata/ravdess_manifest.csv",
    output_dir: str = "datasets/processed/wavlm_embeddings",
    force_recompute: bool = False
):
    os.makedirs(output_dir, exist_ok=True)
    df_manifest = pd.read_csv(manifest_csv)
    total_samples = len(df_manifest)
    
    mean_file = os.path.join(output_dir, "mean_embeddings.npy")
    std_file = os.path.join(output_dir, "std_embeddings.npy")
    concat_file = os.path.join(output_dir, "concat_embeddings.npy")
    manifest_out = os.path.join(output_dir, "embedding_manifest.csv")
    
    # Check if already complete and verified
    if not force_recompute and os.path.exists(mean_file) and os.path.exists(std_file) and os.path.exists(concat_file) and os.path.exists(manifest_out):
        m = np.load(mean_file)
        s = np.load(std_file)
        c = np.load(concat_file)
        df_out = pd.read_csv(manifest_out)
        if len(m) == total_samples and len(s) == total_samples and len(c) == total_samples and len(df_out) == total_samples:
            if np.all(np.isfinite(m)) and np.all(np.isfinite(s)) and np.all(np.isfinite(c)):
                print(f"Reusing verified existing embeddings in {output_dir} ({total_samples} samples).")
                return {
                    "mean_shape": list(m.shape),
                    "std_shape": list(s.shape),
                    "concat_shape": list(c.shape),
                    "total_samples": total_samples,
                    "status": "reused_verified"
                }

    extractor = WavLMExtractor()
    print(f"\nStarting unpadded WavLM embedding extraction for {total_samples} utterances...")
    
    mean_list = []
    std_list = []
    concat_list = []
    
    start_time = time.time()
    for idx, row in df_manifest.iterrows():
        y = extractor.load_audio_clip(row["relative_path"])
        h_mean, h_std, h_concat = extractor.extract_single(y)
        
        # Verify finite values
        if not np.all(np.isfinite(h_mean)) or not np.all(np.isfinite(h_std)):
            raise ValueError(f"Non-finite embedding detected in {row['relative_path']}")
            
        mean_list.append(h_mean)
        std_list.append(h_std)
        concat_list.append(h_concat)
        
        done = idx + 1
        if done % 100 == 0 or done == total_samples:
            elapsed = time.time() - start_time
            rate = done / elapsed
            remaining = (total_samples - done) / rate
            print(f"Processed {done}/{total_samples} ({done/total_samples*100:.1f}%) | {rate:.1f} clips/s | Remaining: {remaining:.1f}s")
            
    total_elapsed = time.time() - start_time
    avg_per_clip_ms = (total_elapsed / total_samples) * 1000.0
    
    all_mean = np.array(mean_list, dtype=np.float32)
    all_std = np.array(std_list, dtype=np.float32)
    all_concat = np.array(concat_list, dtype=np.float32)
    
    # Save all arrays and manifest
    np.save(mean_file, all_mean)
    np.save(std_file, all_std)
    np.save(concat_file, all_concat)
    df_manifest.to_csv(manifest_out, index=False)
    
    print("\n--- Extraction Complete & Verified ---")
    print(f"Saved Mean Embeddings:   {mean_file} (Shape: {all_mean.shape})")
    print(f"Saved Std Embeddings:    {std_file} (Shape: {all_std.shape})")
    print(f"Saved Concat Embeddings: {concat_file} (Shape: {all_concat.shape})")
    print(f"Saved Manifest:          {manifest_out} ({len(df_manifest)} records)")
    print(f"Total Time: {total_elapsed:.2f}s ({avg_per_clip_ms:.2f} ms/clip)")
    
    return {
        "mean_shape": list(all_mean.shape),
        "std_shape": list(all_std.shape),
        "concat_shape": list(all_concat.shape),
        "total_samples": total_samples,
        "total_extraction_sec": round(total_elapsed, 2),
        "avg_per_clip_ms": round(avg_per_clip_ms, 2),
        "device": str(extractor.device),
        "status": "extracted_fresh"
    }

if __name__ == "__main__":
    extract_ravdess_wavlm_embeddings()
