#!/usr/bin/env python3
"""
Hybrid Acoustic Feature Builder for VYRA (EXP-04).
Combines frozen WavLM Base Plus contextual embeddings with explicit
handcrafted prosodic descriptors:
1. f0_std (Pitch variability / inflection)
2. rms_median (Central energy baseline)
3. f0_voiced_ratio (Voicing proportion / speech flow)
4. spec_flux_mean (Spectral dynamism / timbre rate-of-change)

Guarantees 100% strict filename-aligned multi-modal feature matrices.
"""

import os
import sys
import numpy as np
import pandas as pd
import scipy.stats as stats
import librosa
from typing import Dict, Tuple, List, Any, Optional

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

PROSODY_4_NAMES = ["f0_std", "rms_median", "f0_voiced_ratio", "spec_flux_mean"]

NON_FEATURE_COLS = [
    "relative_path", "dataset", "speaker_id", "actor_id", "gender",
    "original_filename", "modality", "vocal_channel", "emotion", "emotion_code",
    "intensity", "statement_code", "statement_text", "repetition", "duration_sec",
    "sample_rate", "channels", "codec", "is_valid", "error_msg", "cv_fold"
]

def load_all_representations(
    embeddings_dir: str = "datasets/processed/wavlm_embeddings",
    features_csv: str = "datasets/processed/ravdess_features.csv"
) -> Tuple[Dict[str, np.ndarray], pd.DataFrame, List[str]]:
    """
    Loads all representations and strictly aligns them to the 1,440 RAVDESS recordings
    indexed in embedding_manifest.csv by original_filename.

    Returns:
        representations: Dict of feature arrays:
            - 'handcrafted_77d': (1440, 77)
            - 'wavlm_mean_768d': (1440, 768)
            - 'wavlm_concat_1536d': (1440, 1536)
            - 'prosody_4d': (1440, 4)
            - 'hybrid_mean_prosody_772d': (1440, 772)
            - 'hybrid_concat_prosody_1540d': (1440, 1540)
        df_manifest: DataFrame with aligned metadata (1440 rows)
        classes: Sorted list of 8 emotion classes
    """
    manifest_csv = os.path.join(embeddings_dir, "embedding_manifest.csv")
    mean_path = os.path.join(embeddings_dir, "mean_embeddings.npy")
    concat_path = os.path.join(embeddings_dir, "concat_embeddings.npy")
    
    if not os.path.exists(manifest_csv):
        raise FileNotFoundError(f"Missing embedding manifest: {manifest_csv}")
    if not os.path.exists(mean_path) or not os.path.exists(concat_path):
        raise FileNotFoundError(f"Missing embedding arrays in {embeddings_dir}")
    if not os.path.exists(features_csv):
        raise FileNotFoundError(f"Missing handcrafted features: {features_csv}")
        
    df_manifest = pd.read_csv(manifest_csv)
    X_mean = np.load(mean_path)
    X_concat = np.load(concat_path)
    
    # Load and strictly align handcrafted features by original_filename
    df_features = pd.read_csv(features_csv)
    ft_indexed = df_features.set_index("original_filename")
    
    missing_files = [fn for fn in df_manifest["original_filename"] if fn not in ft_indexed.index]
    if missing_files:
        raise ValueError(f"Found {len(missing_files)} manifest files missing in handcrafted features: {missing_files[:5]}")
        
    aligned_features = ft_indexed.loc[df_manifest["original_filename"]].reset_index()
    
    # Verify alignment
    assert (aligned_features["original_filename"] == df_manifest["original_filename"]).all(), "Filename alignment mismatch!"
    assert (aligned_features["emotion"] == df_manifest["emotion"]).all(), "Emotion label mismatch!"
    assert (aligned_features["actor_id"] == df_manifest["actor_id"]).all(), "Actor ID mismatch!"
    
    # 1. 77-d Handcrafted baseline
    feat_cols_77 = [c for c in aligned_features.columns if c not in NON_FEATURE_COLS]
    assert len(feat_cols_77) == 77, f"Expected 77 handcrafted acoustic features, found {len(feat_cols_77)}"
    X_handcrafted = aligned_features[feat_cols_77].values.astype(np.float32)
    
    # 2. 4-d Selected Prosodic Features
    for p in PROSODY_4_NAMES:
        if p not in aligned_features.columns:
            raise KeyError(f"Required prosodic feature '{p}' not found in {features_csv}")
    X_prosody = aligned_features[PROSODY_4_NAMES].values.astype(np.float32)
    
    # 3. Hybrid Concatenations
    X_hybrid_mean = np.hstack([X_mean, X_prosody]).astype(np.float32)
    X_hybrid_concat = np.hstack([X_concat, X_prosody]).astype(np.float32)
    
    # Validate dimensions
    N = len(df_manifest)
    assert N == 1440, f"Expected 1,440 samples, got {N}"
    assert X_handcrafted.shape == (N, 77)
    assert X_mean.shape == (N, 768)
    assert X_concat.shape == (N, 1536)
    assert X_prosody.shape == (N, 4)
    assert X_hybrid_mean.shape == (N, 772)
    assert X_hybrid_concat.shape == (N, 1540)
    
    # Check finite
    for name, arr in [
        ("Handcrafted_77d", X_handcrafted),
        ("WavLM_Mean_768d", X_mean),
        ("WavLM_Concat_1536d", X_concat),
        ("Prosody_4d", X_prosody),
        ("Hybrid_Mean_772d", X_hybrid_mean),
        ("Hybrid_Concat_1540d", X_hybrid_concat)
    ]:
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Array '{name}' contains non-finite (NaN/Inf) values!")
            
    classes = sorted(df_manifest["emotion"].unique().tolist())
    
    representations = {
        "Handcrafted_77d": X_handcrafted,
        "WavLM_Mean_768d": X_mean,
        "WavLM_Concat_1536d": X_concat,
        "Prosody_4d": X_prosody,
        "Hybrid_Mean_Prosody_772d": X_hybrid_mean,
        "Hybrid_Concat_Prosody_1540d": X_hybrid_concat
    }
    
    return representations, df_manifest, classes

def extract_prosody_4_single(y: np.ndarray, sr: int = 16000) -> np.ndarray:
    """
    Extracts the 4 targeted prosodic features directly from a 1D audio waveform:
    1. f0_std
    2. rms_median
    3. f0_voiced_ratio
    4. spec_flux_mean
    """
    if len(y) == 0 or np.max(np.abs(y)) < 1e-5:
        return np.zeros(4, dtype=np.float32)
        
    hop_length = int(sr * 0.010)   # 10ms hop
    frame_length = int(sr * 0.025) # 25ms window
    
    # 1. Pitch / F0 (pYIN)
    pyin_frame_len = 1024
    f0, voiced_flag, _ = librosa.pyin(
        y, fmin=65, fmax=500, sr=sr, frame_length=pyin_frame_len, hop_length=hop_length
    )
    voiced_f0 = f0[voiced_flag & ~np.isnan(f0)]
    
    if len(voiced_f0) > 0:
        f0_std = float(np.std(voiced_f0))
        f0_voiced_ratio = float(len(voiced_f0) / len(f0))
    else:
        f0_std = 0.0
        f0_voiced_ratio = 0.0
        
    # 2. RMS Energy median
    rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]
    rms_median = float(np.median(rms))
    
    # 3. Spectral Flux mean
    D = np.abs(librosa.stft(y, n_fft=frame_length, hop_length=hop_length))
    flux = np.sqrt(np.sum(np.diff(D, axis=1)**2, axis=0))
    spec_flux_mean = float(np.mean(flux)) if len(flux) > 0 else 0.0
    
    return np.array([f0_std, rms_median, f0_voiced_ratio, spec_flux_mean], dtype=np.float32)
