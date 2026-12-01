#!/usr/bin/env python3
"""
Layer-Wise WavLM Base Plus Feature Extractor for VYRA (EXP-05).

Extracts unpadded, frozen contextual embeddings across all 13 hidden layers
of microsoft/wavlm-base-plus:
- Layer 0: Post-CNN Feature Projection + Positional Embeddings + LayerNorm
- Layers 1–12: Outputs of Transformer Encoder Blocks 1 through 12
  (Layer 12 = final Transformer representation used in EXP-03/EXP-04).

Pooling Strategies per layer:
A. Temporal Mean Pooling (768d)
B. Temporal Standard Deviation Pooling (768d)
C. Temporal Mean + Std Concatenation (1,536d)

Temporal Segmentation:
Supports dividing utterance frame sequences into K equal temporal segments (K=2, 3, 4)
to evaluate temporal paralinguistic dynamics without full frame-level storage.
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
from typing import Dict, Any, List, Tuple, Optional

MODEL_ID = "microsoft/wavlm-base-plus"
TARGET_SR = 16000
NUM_LAYERS = 13  # Layer 0 (post-CNN) + Layers 1-12 (Transformer blocks)

class LayerwiseWavLMExtractor:
    def __init__(
        self,
        model_id: str = MODEL_ID,
        device: Optional[str] = None,
        cache_dir: Optional[str] = None
    ):
        self.model_id = model_id
        
        if device is None:
            if torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)
            
        print(f"Initializing Layerwise WavLM Extractor on {self.device}...")
        start_load = time.time()
        
        self.feature_extractor = AutoFeatureExtractor.from_pretrained(
            model_id, cache_dir=cache_dir
        )
        self.model = AutoModel.from_pretrained(
            model_id, cache_dir=cache_dir
        )
        
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False
            
        self.model.to(self.device)
        self.load_time_sec = round(time.time() - start_load, 2)
        print(f"Loaded {model_id} in {self.load_time_sec}s. Layers: {self.model.config.num_hidden_layers} (+1 post-CNN)")

    def load_audio_clip(self, file_path: str) -> np.ndarray:
        """Loads and converts audio to mono 16 kHz float32 array, normalized."""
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
    def extract_single(
        self, y: np.ndarray
    ) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray], Dict[int, np.ndarray], Dict[int, Dict[int, np.ndarray]]]:
        """
        Extracts pooled embeddings for all 13 hidden layers in a single forward pass.
        Returns:
            means: Dict[layer_idx, np.ndarray of shape (768,)]
            stds:  Dict[layer_idx, np.ndarray of shape (768,)]
            concats: Dict[layer_idx, np.ndarray of shape (1536,)]
            segments: Dict[layer_idx, Dict[K, np.ndarray of shape (K * 768,)]] for K in (2, 3, 4)
        """
        inputs = self.feature_extractor(
            y,
            sampling_rate=TARGET_SR,
            return_tensors="pt"
        )
        input_values = inputs.input_values.to(self.device)
        
        outputs = self.model(input_values=input_values, output_hidden_states=True)
        hidden_states = outputs.hidden_states  # tuple of 13 tensors: each [1, T, 768]
        
        means: Dict[int, np.ndarray] = {}
        stds: Dict[int, np.ndarray] = {}
        concats: Dict[int, np.ndarray] = {}
        segments: Dict[int, Dict[int, np.ndarray]] = {}
        
        for l in range(NUM_LAYERS):
            h_l = hidden_states[l][0]  # [T, 768]
            T = h_l.shape[0]
            
            # Global pooling
            m = torch.mean(h_l, dim=0).cpu().numpy().astype(np.float32)
            s = torch.std(h_l, dim=0).cpu().numpy().astype(np.float32)
            c = np.concatenate([m, s], axis=0).astype(np.float32)
            
            means[l] = m
            stds[l] = s
            concats[l] = c
            
            # Temporal segmentation pooling (K = 2, 3, 4)
            segments[l] = {}
            for K in (2, 3, 4):
                if T >= K:
                    seg_splits = np.array_split(np.arange(T), K)
                    seg_means = []
                    for split in seg_splits:
                        sub_h = h_l[split]
                        sub_m = torch.mean(sub_h, dim=0).cpu().numpy().astype(np.float32)
                        seg_means.append(sub_m)
                    segments[l][K] = np.concatenate(seg_means, axis=0).astype(np.float32)
                else:
                    # Fallback for ultra-short clip
                    segments[l][K] = np.tile(m, K).astype(np.float32)
                    
        return means, stds, concats, segments

def extract_all_layerwise_embeddings(
    manifest_csv: str = "datasets/metadata/ravdess_manifest.csv",
    output_dir: str = "datasets/processed/wavlm_layerwise",
    force_recompute: bool = False
) -> Dict[str, Any]:
    """
    Extracts and persists layer-wise pooled embeddings for all 1,440 RAVDESS utterances.
    """
    os.makedirs(output_dir, exist_ok=True)
    df_manifest = pd.read_csv(manifest_csv)
    N = len(df_manifest)
    
    # Check if already complete
    manifest_out = os.path.join(output_dir, "layerwise_manifest.csv")
    all_exist = os.path.exists(manifest_out)
    for l in range(NUM_LAYERS):
        if not (os.path.exists(os.path.join(output_dir, f"layer_{l}_mean.npy")) and
                os.path.exists(os.path.join(output_dir, f"layer_{l}_std.npy")) and
                os.path.exists(os.path.join(output_dir, f"layer_{l}_concat.npy"))):
            all_exist = False
            break
            
    if all_exist and not force_recompute:
        print(f"Reusing verified layer-wise embeddings in {output_dir} ({N} utterances).")
        return {"status": "reused", "num_samples": N, "num_layers": NUM_LAYERS}
        
    extractor = LayerwiseWavLMExtractor()
    print(f"\nStarting layer-wise extraction for {N} utterances across {NUM_LAYERS} layers...")
    start_time = time.time()
    
    means_all: Dict[int, List[np.ndarray]] = {l: [] for l in range(NUM_LAYERS)}
    stds_all: Dict[int, List[np.ndarray]] = {l: [] for l in range(NUM_LAYERS)}
    concats_all: Dict[int, List[np.ndarray]] = {l: [] for l in range(NUM_LAYERS)}
    seg2_all: Dict[int, List[np.ndarray]] = {l: [] for l in range(NUM_LAYERS)}
    seg3_all: Dict[int, List[np.ndarray]] = {l: [] for l in range(NUM_LAYERS)}
    seg4_all: Dict[int, List[np.ndarray]] = {l: [] for l in range(NUM_LAYERS)}
    
    for idx, row in df_manifest.iterrows():
        y = extractor.load_audio_clip(row["relative_path"])
        m_dict, s_dict, c_dict, seg_dict = extractor.extract_single(y)
        
        for l in range(NUM_LAYERS):
            means_all[l].append(m_dict[l])
            stds_all[l].append(s_dict[l])
            concats_all[l].append(c_dict[l])
            seg2_all[l].append(seg_dict[l][2])
            seg3_all[l].append(seg_dict[l][3])
            seg4_all[l].append(seg_dict[l][4])
            
        if (idx + 1) % 200 == 0 or (idx + 1) == N:
            elapsed = time.time() - start_time
            rate = (idx + 1) / elapsed
            print(f"  Processed {idx + 1}/{N} clips ({rate:.1f} clips/s)...")
            
    total_time = time.time() - start_time
    print(f"\nExtraction complete in {total_time:.2f}s ({N/total_time*1000:.1f} ms/clip). Saving arrays...")
    
    for l in range(NUM_LAYERS):
        arr_m = np.array(means_all[l], dtype=np.float32)
        arr_s = np.array(stds_all[l], dtype=np.float32)
        arr_c = np.array(concats_all[l], dtype=np.float32)
        arr_seg2 = np.array(seg2_all[l], dtype=np.float32)
        arr_seg3 = np.array(seg3_all[l], dtype=np.float32)
        arr_seg4 = np.array(seg4_all[l], dtype=np.float32)
        
        assert arr_m.shape == (N, 768)
        assert arr_s.shape == (N, 768)
        assert arr_c.shape == (N, 1536)
        assert arr_seg2.shape == (N, 1536)
        assert arr_seg3.shape == (N, 2304)
        assert arr_seg4.shape == (N, 3072)
        
        assert np.all(np.isfinite(arr_m)), f"Layer {l} mean contains non-finite values"
        assert np.all(np.isfinite(arr_s)), f"Layer {l} std contains non-finite values"
        assert np.all(np.isfinite(arr_c)), f"Layer {l} concat contains non-finite values"
        
        np.save(os.path.join(output_dir, f"layer_{l}_mean.npy"), arr_m)
        np.save(os.path.join(output_dir, f"layer_{l}_std.npy"), arr_s)
        np.save(os.path.join(output_dir, f"layer_{l}_concat.npy"), arr_c)
        np.save(os.path.join(output_dir, f"layer_{l}_seg2.npy"), arr_seg2)
        np.save(os.path.join(output_dir, f"layer_{l}_seg3.npy"), arr_seg3)
        np.save(os.path.join(output_dir, f"layer_{l}_seg4.npy"), arr_seg4)
        
    df_manifest.to_csv(manifest_out, index=False)
    print(f"Successfully saved all 13 layers to {output_dir}.")
    
    return {
        "status": "extracted_and_saved",
        "num_samples": N,
        "num_layers": NUM_LAYERS,
        "total_time_sec": round(total_time, 2),
        "ms_per_clip": round(total_time / N * 1000, 2)
    }

if __name__ == "__main__":
    extract_all_layerwise_embeddings()
