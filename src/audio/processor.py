#!/usr/bin/env python3
"""
Audio Processing Pipeline for VYRA.
Handles safe audio loading, format conversion, validation, acoustic sanity metrics,
and visualization generation.
"""

import os
import math
import numpy as np
import soundfile as sf
import librosa
import matplotlib.pyplot as plt
from typing import Tuple, Dict, Any, Optional

STANDARD_SAMPLE_RATE = 16000  # 16 kHz internal standard for Speech ML

class AudioProcessor:
    """
    Standardized, reproducible audio loader and preprocessor for speech affective computing.
    """
    def __init__(self, target_sr: int = STANDARD_SAMPLE_RATE, normalize_amplitude: bool = True):
        self.target_sr = target_sr
        self.normalize_amplitude = normalize_amplitude

    def load_audio(self, file_path: str) -> Tuple[np.ndarray, int, Dict[str, Any]]:
        """
        Loads an audio file safely, converts to mono, resamples to target_sr if required,
        and returns audio array, effective sample rate, and metadata.
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Audio file does not exist: {file_path}")
            
        # Inspect original file metadata without decoding entire file first
        info = sf.info(file_path)
        orig_sr = info.samplerate
        orig_channels = info.channels
        orig_duration = info.duration
        
        # Load audio data
        # soundfile is fast and handles standard PCM WAV reliably
        data, sr = sf.read(file_path, dtype="float32", always_2d=True)
        
        # Convert stereo / multichannel to mono via channel average
        if data.shape[1] > 1:
            y = np.mean(data, axis=1)
        else:
            y = data[:, 0]
            
        # Resample if sample rate doesn't match target
        resampled = False
        if sr != self.target_sr:
            y = librosa.resample(y, orig_sr=sr, target_sr=self.target_sr, res_type="soxr_hq")
            effective_sr = self.target_sr
            resampled = True
        else:
            effective_sr = sr
            
        # Peak normalization check
        max_abs = np.max(np.abs(y)) if len(y) > 0 else 0.0
        normalized = False
        if self.normalize_amplitude and max_abs > 1e-6:
            y = y / max_abs
            normalized = True
            
        metadata = {
            "file_path": file_path,
            "orig_sample_rate": orig_sr,
            "orig_channels": orig_channels,
            "orig_duration_sec": round(orig_duration, 4),
            "effective_sample_rate": effective_sr,
            "effective_duration_sec": round(len(y) / effective_sr, 4),
            "num_samples": len(y),
            "resampled": resampled,
            "normalized": normalized,
            "max_abs_raw": float(max_abs),
            "is_silent": bool(max_abs < 1e-4)
        }
        return y, effective_sr, metadata

    def extract_basic_measurements(self, y: np.ndarray, sr: int) -> Dict[str, float]:
        """
        Extracts fundamental acoustic measurements from normalized waveform:
        - RMS Energy (mean, max, std)
        - Zero Crossing Rate
        - Spectral Centroid
        - Spectral Rolloff (85%)
        - Fundamental Frequency (F0) estimates via librosa.pyin
        """
        if len(y) == 0 or np.max(np.abs(y)) < 1e-5:
            return {
                "rms_mean": 0.0, "rms_max": 0.0, "rms_std": 0.0,
                "zcr_mean": 0.0, "spectral_centroid_mean": 0.0,
                "spectral_rolloff_mean": 0.0,
                "f0_mean_hz": 0.0, "f0_std_hz": 0.0, "f0_voiced_ratio": 0.0
            }
            
        # 1. RMS Energy
        hop_length = int(sr * 0.010)  # 10ms frame hop
        frame_length = int(sr * 0.025)  # 25ms frame window
        rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]
        
        # 2. Zero Crossing Rate
        zcr = librosa.feature.zero_crossing_rate(y=y, frame_length=frame_length, hop_length=hop_length)[0]
        
        # 3. Spectral Centroid and Rolloff
        cent = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=frame_length, hop_length=hop_length)[0]
        rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr, n_fft=frame_length, hop_length=hop_length, roll_percent=0.85)[0]
        
        # 4. F0 Estimation via probabilistic YIN (pYIN) bounded between 65 Hz and 500 Hz
        # Frame length of 1024 samples ensures >= 2 periods of 65 Hz fit within window at 16 kHz
        pyin_frame_len = 1024
        f0, voiced_flag, voiced_probs = librosa.pyin(
            y, fmin=65, fmax=500, sr=sr, frame_length=pyin_frame_len, hop_length=hop_length
        )
        voiced_f0 = f0[voiced_flag & ~np.isnan(f0)]
        f0_mean = float(np.mean(voiced_f0)) if len(voiced_f0) > 0 else 0.0
        f0_std = float(np.std(voiced_f0)) if len(voiced_f0) > 0 else 0.0
        voiced_ratio = float(len(voiced_f0) / len(f0)) if len(f0) > 0 else 0.0
        
        return {
            "rms_mean": round(float(np.mean(rms)), 5),
            "rms_max": round(float(np.max(rms)), 5),
            "rms_std": round(float(np.std(rms)), 5),
            "zcr_mean": round(float(np.mean(zcr)), 5),
            "spectral_centroid_mean": round(float(np.mean(cent)), 2),
            "spectral_rolloff_mean": round(float(np.mean(rolloff)), 2),
            "f0_mean_hz": round(f0_mean, 2),
            "f0_std_hz": round(f0_std, 2),
            "f0_voiced_ratio": round(voiced_ratio, 4)
        }

    def generate_inspection_plot(
        self, y: np.ndarray, sr: int, title: str, save_path: str
    ) -> None:
        """
        Generates a 3-panel visualization:
        1. Waveform
        2. Log Mel-Spectrogram
        3. F0 Contour
        """
        hop_length = int(sr * 0.010)
        frame_length = int(sr * 0.025)
        
        time_axis = np.linspace(0, len(y) / sr, len(y))
        
        # Compute Mel Spectrogram
        S = librosa.feature.melspectrogram(
            y=y, sr=sr, n_fft=frame_length, hop_length=hop_length, n_mels=80, fmax=8000
        )
        S_dB = librosa.power_to_db(S, ref=np.max)
        
        # Compute F0
        pyin_frame_len = 1024
        f0, voiced_flag, _ = librosa.pyin(
            y, fmin=65, fmax=500, sr=sr, frame_length=pyin_frame_len, hop_length=hop_length
        )
        f0_times = librosa.times_like(f0, sr=sr, hop_length=hop_length)
        
        plt.figure(figsize=(10, 8))
        
        # Panel 1: Waveform
        plt.subplot(3, 1, 1)
        plt.plot(time_axis, y, color="#1f77b4", linewidth=0.8)
        plt.title(f"Waveform: {title}", fontsize=11, fontweight="bold")
        plt.ylabel("Amplitude")
        plt.xlim([0, len(y) / sr])
        plt.grid(True, linestyle="--", alpha=0.5)
        
        # Panel 2: Mel-Spectrogram
        plt.subplot(3, 1, 2)
        librosa.display.specshow(
            S_dB, sr=sr, hop_length=hop_length, x_axis="time", y_axis="mel", fmax=8000, cmap="magma"
        )
        plt.colorbar(format="%+2.0f dB")
        plt.title("Log Mel-Spectrogram (80 mels, 0-8 kHz)", fontsize=11)
        plt.xlim([0, len(y) / sr])
        
        # Panel 3: Pitch (F0) Contour
        plt.subplot(3, 1, 3)
        valid_mask = voiced_flag & ~np.isnan(f0)
        plt.plot(f0_times[valid_mask], f0[valid_mask], "go-", markersize=2, linewidth=1.2, label="F0 (pYIN)")
        plt.title("Fundamental Frequency (F0 Pitch Contour)", fontsize=11)
        plt.xlabel("Time (s)")
        plt.ylabel("Frequency (Hz)")
        plt.ylim([50, 450])
        plt.xlim([0, len(y) / sr])
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.legend(loc="upper right")
        
        plt.tight_layout()
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150)
        plt.close()
