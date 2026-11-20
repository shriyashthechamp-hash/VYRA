#!/usr/bin/env python3
"""
Acoustic Feature Extraction for VYRA.
Computes a comprehensive acoustic prosody and spectral descriptor vector
(inspired by the eGeMAPS acoustic parameter set) from speech waveforms.
"""

import numpy as np
import scipy.stats as stats
import librosa
from typing import Dict, List, Any

FEATURE_NAMES: List[str] = []

def extract_acoustic_features(y: np.ndarray, sr: int = 16000) -> Dict[str, float]:
    """
    Extracts 68 acoustic features from a 1D audio waveform:
    - Pitch/F0 statistics (mean, std, min, max, p10, p90, iqr, voiced_ratio)
    - RMS Energy statistics (mean, std, max, median, skew)
    - Spectral characteristics (centroid, bandwidth, rolloff, flatness, flux)
    - Temporal & voice quality (ZCR mean/std, duration)
    - MFCCs (13 static means + 13 static stds)
    - Delta MFCCs (13 delta means + 13 delta stds)
    """
    feats: Dict[str, float] = {}
    
    duration = len(y) / sr
    feats["duration_sec"] = float(duration)
    
    if len(y) == 0 or np.max(np.abs(y)) < 1e-5:
        # Return zeros if audio is empty or essentially dead silence
        for i in range(1, 14):
            feats[f"mfcc_{i}_mean"] = 0.0
            feats[f"mfcc_{i}_std"] = 0.0
            feats[f"delta_mfcc_{i}_mean"] = 0.0
            feats[f"delta_mfcc_{i}_std"] = 0.0
        return feats

    hop_length = int(sr * 0.010)   # 10ms hop
    frame_length = int(sr * 0.025) # 25ms window
    
    # 1. Pitch / F0 (using pYIN)
    pyin_frame_len = 1024
    f0, voiced_flag, _ = librosa.pyin(
        y, fmin=65, fmax=500, sr=sr, frame_length=pyin_frame_len, hop_length=hop_length
    )
    voiced_f0 = f0[voiced_flag & ~np.isnan(f0)]
    
    if len(voiced_f0) > 0:
        feats["f0_mean"] = float(np.mean(voiced_f0))
        feats["f0_std"] = float(np.std(voiced_f0))
        feats["f0_min"] = float(np.min(voiced_f0))
        feats["f0_max"] = float(np.max(voiced_f0))
        feats["f0_p10"] = float(np.percentile(voiced_f0, 10))
        feats["f0_p90"] = float(np.percentile(voiced_f0, 90))
        feats["f0_iqr"] = float(np.percentile(voiced_f0, 75) - np.percentile(voiced_f0, 25))
        feats["f0_voiced_ratio"] = float(len(voiced_f0) / len(f0))
    else:
        feats["f0_mean"] = 0.0
        feats["f0_std"] = 0.0
        feats["f0_min"] = 0.0
        feats["f0_max"] = 0.0
        feats["f0_p10"] = 0.0
        feats["f0_p90"] = 0.0
        feats["f0_iqr"] = 0.0
        feats["f0_voiced_ratio"] = 0.0

    # 2. RMS Energy & Dynamics
    rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]
    feats["rms_mean"] = float(np.mean(rms))
    feats["rms_std"] = float(np.std(rms))
    feats["rms_max"] = float(np.max(rms))
    feats["rms_median"] = float(np.median(rms))
    feats["rms_skew"] = float(stats.skew(rms)) if len(rms) > 2 else 0.0

    # 3. Zero Crossing Rate
    zcr = librosa.feature.zero_crossing_rate(y=y, frame_length=frame_length, hop_length=hop_length)[0]
    feats["zcr_mean"] = float(np.mean(zcr))
    feats["zcr_std"] = float(np.std(zcr))

    # 4. Spectral Descriptors
    cent = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=frame_length, hop_length=hop_length)[0]
    feats["spec_centroid_mean"] = float(np.mean(cent))
    feats["spec_centroid_std"] = float(np.std(cent))

    bw = librosa.feature.spectral_bandwidth(y=y, sr=sr, n_fft=frame_length, hop_length=hop_length)[0]
    feats["spec_bandwidth_mean"] = float(np.mean(bw))
    feats["spec_bandwidth_std"] = float(np.std(bw))

    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr, n_fft=frame_length, hop_length=hop_length, roll_percent=0.85)[0]
    feats["spec_rolloff_mean"] = float(np.mean(rolloff))
    feats["spec_rolloff_std"] = float(np.std(rolloff))

    flatness = librosa.feature.spectral_flatness(y=y, n_fft=frame_length, hop_length=hop_length)[0]
    feats["spec_flatness_mean"] = float(np.mean(flatness))
    feats["spec_flatness_std"] = float(np.std(flatness))

    # Spectral Flux (Euclidean distance between successive STFT frames)
    D = np.abs(librosa.stft(y, n_fft=frame_length, hop_length=hop_length))
    flux = np.sqrt(np.sum(np.diff(D, axis=1)**2, axis=0))
    feats["spec_flux_mean"] = float(np.mean(flux)) if len(flux) > 0 else 0.0
    feats["spec_flux_std"] = float(np.std(flux)) if len(flux) > 0 else 0.0

    # 5. MFCCs and Delta MFCCs (13 coefficients)
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13, n_fft=frame_length, hop_length=hop_length)
    delta_mfccs = librosa.feature.delta(mfccs)

    for i in range(13):
        feats[f"mfcc_{i+1}_mean"] = float(np.mean(mfccs[i, :]))
        feats[f"mfcc_{i+1}_std"] = float(np.std(mfccs[i, :]))
        feats[f"delta_mfcc_{i+1}_mean"] = float(np.mean(delta_mfccs[i, :]))
        feats[f"delta_mfcc_{i+1}_std"] = float(np.std(delta_mfccs[i, :]))

    return feats
