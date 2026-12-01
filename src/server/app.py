"""
VYRA — Production Inference Service & Localhost Web Application
Model Checkpoint: microsoft/wavlm-base-plus (Layer 5 Global Concatenation, 1536-dim)
Classifier: L2-Regularized Logistic Regression (C=1.0, 8 Emotions)
OOD Architecture: Unit-Normalized Cosine Distance Guardrail (EXP-06E/F Specification)
"""

import os
import sys
import io
import time
import json
import urllib.parse
from http.server import HTTPServer, SimpleHTTPRequestHandler
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
import soundfile as sf
import librosa
import torch
import joblib
from transformers import AutoFeatureExtractor, AutoModel

# Import OOD Detector from features module
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from src.features.ood_detector import OODDetector

# Server and Model Paths
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
WEB_DIR = os.path.join(BASE_DIR, "web")
MODELS_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODELS_DIR, "wavlm_layer5_logreg.joblib")
SCALER_PATH = os.path.join(MODELS_DIR, "wavlm_layer5_scaler.joblib")
METADATA_PATH = os.path.join(MODELS_DIR, "layer5_metadata.json")
OOD_METADATA_PATH = os.path.join(MODELS_DIR, "ood_metadata.json")
SAMPLE_AUDIO_DIR = os.path.join(BASE_DIR, "demo_samples")

# Audio Processing Constraints
TARGET_SR = 16000
MIN_DURATION_SEC = 0.50
MAX_DURATION_SEC = 10.00
BACKBONE_ID = "microsoft/wavlm-base-plus"

SERVER_START_TIME = time.time()


class AudioValidationError(Exception):
    """Base error for audio validation failures."""
    def __init__(self, message: str, error_type: str = "INVALID_AUDIO", error_code: str = "AUDIO_VALIDATION_ERROR", status_code: int = 400, abstention_tier: str = "INVALID_AUDIO"):
        super().__init__(message)
        self.error_type = error_type
        self.error_code = error_code
        self.status_code = status_code
        self.abstention_tier = abstention_tier


class DurationLimitExceededError(AudioValidationError):
    def __init__(self, message: str):
        super().__init__(message, error_type="DURATION_LIMIT_EXCEEDED", error_code="DURATION_LIMIT_EXCEEDED", status_code=400, abstention_tier="INVALID_AUDIO")


class CorruptAudioError(AudioValidationError):
    def __init__(self, message: str, error_type: str = "CORRUPT_AUDIO_FILE"):
        super().__init__(message, error_type=error_type, error_code="CORRUPT_AUDIO_FILE", status_code=400, abstention_tier="INVALID_AUDIO")


class SilentAudioError(AudioValidationError):
    def __init__(self, message: str):
        super().__init__(message, error_type="SILENT_AUDIO_SIGNAL", error_code="SILENCE_OR_NEAR_SILENCE", status_code=400, abstention_tier="INVALID_AUDIO")


class ClippingAudioError(AudioValidationError):
    def __init__(self, message: str):
        super().__init__(message, error_type="CLIPPING_EXCEEDED", error_code="SEVERE_CLIPPING", status_code=422, abstention_tier="INVALID_AUDIO")


class NoSpeechDetectedError(AudioValidationError):
    def __init__(self, message: str, error_code: str = "NO_SPEECH_DETECTED"):
        super().__init__(message, error_type="NO_SPEECH_DETECTED", error_code=error_code, status_code=422, abstention_tier="NO_SPEECH_DETECTED")


class VYRAInferenceEngine:
    """
    Singleton Inference Engine.
    Loads WavLM Base Plus backbone, StandardScaler, Logistic Regression, and OOD Detector.
    """
    def __init__(self, device: Optional[str] = None):
        print("=" * 80)
        print("INITIALIZING VYRA PRODUCTION INFERENCE ENGINE (RELIABILITY & OOD GUARDED)")
        print("=" * 80)
        
        self.device = torch.device(device if device else ("mps" if torch.backends.mps.is_available() else "cpu"))
        print(f"Target Compute Device: {self.device}")
        
        # 1. Load Model Metadata
        with open(METADATA_PATH, "r") as f:
            self.metadata = json.load(f)
        self.classes = self.metadata["classes"]
        print(f"Target Emotion Classes (8): {self.classes}")
        
        # 2. Load Fitted Classifier & Scaler
        t0 = time.time()
        self.clf = joblib.load(MODEL_PATH)
        self.scaler = joblib.load(SCALER_PATH)
        print(f"Loaded Layer 5 Logistic Regression & Scaler in {time.time()-t0:.3f}s")

        # 3. Initialize OOD Detector (Cosine Unit Sphere)
        self.ood_detector = OODDetector(OOD_METADATA_PATH)
        print(f"Loaded OOD Guardrail: {self.ood_detector.distance_metric} "
              f"(tau_in={self.ood_detector.threshold_in}, tau_out={self.ood_detector.threshold_out}).")
        
        # 4. Load & Truncate WavLM Backbone (Layers 0..5 only)
        print(f"Loading {BACKBONE_ID} backbone...")
        t0_bb = time.time()
        self.feature_extractor = AutoFeatureExtractor.from_pretrained(BACKBONE_ID)
        self.backbone = AutoModel.from_pretrained(BACKBONE_ID)
        self.backbone.eval()
        for p in self.backbone.parameters():
            p.requires_grad = False
            
        # Truncate to layer 6 so only layers 0..5 are computed
        self.backbone.encoder.layers = self.backbone.encoder.layers[:6]
        self.backbone.to(self.device)
        self.load_duration_sec = round(time.time() - t0_bb, 3)
        print(f"Backbone loaded & truncated (Layers 0..5) in {self.load_duration_sec}s.")
        print("=" * 80)

    def preprocess_audio_bytes(self, audio_bytes: bytes, filename: str = "upload.wav") -> Tuple[np.ndarray, Dict[str, Any], int]:
        """
        Safely decodes, validates, and normalizes raw audio bytes.
        Implements the EXP-06E safe acoustic integrity gate.
        """
        file_size_bytes = len(audio_bytes)
        if file_size_bytes == 0:
            err_t = "VALIDATION_ERROR" if filename == "upload.wav" else "CORRUPT_AUDIO_FILE"
            raise CorruptAudioError("Uploaded audio file is empty (0 bytes).", error_type=err_t)
            
        t0_ns = time.perf_counter_ns()
        try:
            bio = io.BytesIO(audio_bytes)
            data, orig_sr = sf.read(bio, dtype="float32", always_2d=True)
        except Exception as e:
            err_t = "VALIDATION_ERROR" if filename == "upload.wav" else "CORRUPT_AUDIO_FILE"
            raise CorruptAudioError(
                f"Failed to decode audio file '{filename}'. Ensure it is a valid, uncorrupted PCM WAV/FLAC file. Details: {e}",
                error_type=err_t
            )
            
        orig_channels = data.shape[1]
        orig_frames = data.shape[0]
        orig_duration = orig_frames / orig_sr if orig_sr > 0 else 0.0
        
        # 1. Strict Physical Duration Enforcement: [0.50s, 10.00s]
        if orig_duration < MIN_DURATION_SEC:
            raise DurationLimitExceededError(
                f"Audio duration ({orig_duration:.3f}s) is below the minimum supported limit ({MIN_DURATION_SEC:.2f}s). "
                f"Utterances must contain sufficient phonetic and acoustic content for paralinguistic analysis."
            )
            
        if orig_duration > MAX_DURATION_SEC:
            raise DurationLimitExceededError(
                f"Audio duration ({orig_duration:.3f}s) exceeds the maximum supported limit ({MAX_DURATION_SEC:.2f}s). "
                f"Current production pipeline processes single discrete utterances. "
                f"For long audio recordings, temporal segmentation or sliding window aggregation must be used."
            )
            
        # 1b. Raw Input Clipping Check
        raw_clip_ratio = float(np.mean(np.abs(data) >= 0.995)) if data.size > 0 else 0.0
        if raw_clip_ratio > 0.02:
            raise ClippingAudioError(
                f"Audio signal exhibits severe clipping distortion ({raw_clip_ratio*100:.2f}% of raw samples at >= 0.995 full scale). "
                f"Distortion corrupts paralinguistic spectral envelopes. Please reduce input gain."
            )

        # 2. Mono conversion
        y = np.mean(data, axis=1) if orig_channels > 1 else data[:, 0]
        
        # 3. Resampling to TARGET_SR (16,000 Hz)
        resampled = False
        if orig_sr != TARGET_SR:
            y = librosa.resample(y, orig_sr=orig_sr, target_sr=TARGET_SR, res_type="soxr_hq")
            resampled = True
            
        # 4. DC Offset Removal
        dc_offset = float(np.mean(y)) if len(y) > 0 else 0.0
        y = y - dc_offset
        
        # 5. Energy Floor Checks (Physical Silence Gate)
        peak_amp = float(np.max(np.abs(y))) if len(y) > 0 else 0.0
        rms_energy = float(np.sqrt(np.mean(y ** 2))) if len(y) > 0 else 0.0
        crest_factor = float(peak_amp / (rms_energy + 1e-9))
        
        if peak_amp < 0.005 or rms_energy < 0.0005:
            raise SilentAudioError(
                f"Audio signal is effectively silent (peak amplitude {peak_amp:.6f} < 0.005, RMS {rms_energy:.6f} < 0.0005). "
                f"Please ensure the recording device is active and audio is audible."
            )
            
        # 6. Clipping Check
        clip_ratio = float(np.mean(np.abs(y) >= 0.995)) if len(y) > 0 else 0.0
        if clip_ratio > 0.02:
            raise ClippingAudioError(
                f"Audio signal exhibits severe clipping distortion ({clip_ratio*100:.2f}% of samples at >= 0.995 full scale). "
                f"Distortion corrupts paralinguistic spectral envelopes. Please reduce input gain."
            )
            
        # 7. Frame-Level Voice Activity Detection (VAD) & Spectral Screening
        frame_len = int(0.025 * TARGET_SR) # 25ms = 400 samples
        hop_len = int(0.010 * TARGET_SR)   # 10ms = 160 samples
        
        if len(y) >= frame_len:
            frames = librosa.util.frame(y, frame_length=frame_len, hop_length=hop_len)
            frame_rms = np.sqrt(np.mean(frames ** 2, axis=0))
            noise_floor = float(np.percentile(frame_rms, 10))
            
            # Active speech frames require energy above noise floor and minimum absolute threshold
            active_frames = (frame_rms > 0.003) & (frame_rms > max(noise_floor * 3.0, 0.0015))
            vad_speech_duration_sec = float(np.sum(active_frames) * (hop_len / TARGET_SR))
            vad_speech_fraction = float(np.mean(active_frames))
            
            # Spectral centroid variance and spectral flatness
            spec = np.abs(librosa.stft(y, n_fft=512, hop_length=hop_len, win_length=frame_len))
            cent = librosa.feature.spectral_centroid(S=spec, sr=TARGET_SR)[0]
            cent_var = float(np.var(cent))
            flat = librosa.feature.spectral_flatness(S=spec)[0]
            flat_mean = float(np.mean(flat))
        else:
            vad_speech_duration_sec = 0.0
            vad_speech_fraction = 0.0
            cent_var = 0.0
            flat_mean = 0.0
            
        # Reject non-speech acoustic inputs before WavLM inference
        if vad_speech_fraction < 0.15 or vad_speech_duration_sec < 0.40:
            if flat_mean > 0.25:
                raise NoSpeechDetectedError(
                    "Uploaded audio contains stationary noise or acoustic hiss with no detectable speech.",
                    error_code="STATIONARY_NOISE_OR_HISS"
                )
            elif cent_var < 50000.0:
                raise NoSpeechDetectedError(
                    "Uploaded audio contains synthetic tones or musical chords with no speech formants.",
                    error_code="TONAL_OR_SYNTHETIC_SIGNAL"
                )
            else:
                raise NoSpeechDetectedError(
                    f"Uploaded audio contains insufficient speech activity (active duration {vad_speech_duration_sec:.2f}s < 0.40s, "
                    f"fraction {vad_speech_fraction*100:.1f}% < 15%).",
                    error_code="INSUFFICIENT_VOICE_ACTIVITY"
                )
                
        if crest_factor < 3.5 and cent_var < 250000.0:
            raise NoSpeechDetectedError(
                "Uploaded audio is dominated by stationary room rumble or HVAC hum without distinct vocal modulations.",
                error_code="STATIONARY_ROOM_RUMBLE_OR_HUM"
            )
            
        # 8. Safe Bounded Normalization (EXP-06E Specification)
        # Target 0.95 peak, capped at max digital gain of +18 dB (8.0x)
        target_gain = 0.95 / max(peak_amp, 1e-4)
        safe_gain = float(min(target_gain, 8.0))
        y = (y * safe_gain).astype(np.float32)
        
        post_peak = float(np.max(np.abs(y)))
        post_rms = float(np.sqrt(np.mean(y ** 2)))
        eff_duration = len(y) / TARGET_SR
        preprocess_ns = time.perf_counter_ns() - t0_ns
        
        # Generate 100-point waveform envelope for visualizer
        chunk_size = max(1, len(y) // 100)
        envelope = []
        for i in range(100):
            seg = y[i*chunk_size:(i+1)*chunk_size]
            envelope.append(round(float(np.max(np.abs(seg))) if len(seg) > 0 else 0.0, 3))
            
        peak_dbfs = float(20.0 * np.log10(max(peak_amp, 1e-9)))
        rms_dbfs = float(20.0 * np.log10(max(rms_energy, 1e-9)))
        gain_db = float(20.0 * np.log10(max(safe_gain, 1e-9)))

        diagnostics_dict = {
            "raw_peak_linear": round(peak_amp, 6),
            "raw_peak_dbfs": round(peak_dbfs, 2),
            "raw_rms_linear": round(rms_energy, 6),
            "raw_rms_dbfs": round(rms_dbfs, 2),
            "crest_factor": round(crest_factor, 2),
            "clipping_ratio": round(clip_ratio, 4),
            "gain_applied_linear": round(safe_gain, 2),
            "gain_applied_db": round(gain_db, 2),
            "active_speech_duration_sec": round(vad_speech_duration_sec, 3),
            "active_speech_fraction": round(vad_speech_fraction, 3)
        }

        meta = {
            "filename": filename,
            "file_size_bytes": file_size_bytes,
            "original_sample_rate_hz": orig_sr,
            "original_channels": orig_channels,
            "original_duration_sec": round(orig_duration, 3),
            "effective_duration_sec": round(eff_duration, 3),
            "duration_seconds": round(eff_duration, 3),
            "resampled": resampled,
            "dc_offset_removed": round(dc_offset, 6),
            "raw_peak_amplitude": round(peak_amp, 6),
            "raw_rms_energy": round(rms_energy, 6),
            "crest_factor": round(crest_factor, 2),
            "clipping_ratio": round(clip_ratio, 4),
            "gain_applied": round(safe_gain, 2),
            "post_gain_peak": round(post_peak, 4),
            "post_gain_rms": round(post_rms, 6),
            "vad_speech_duration_sec": round(vad_speech_duration_sec, 3),
            "vad_speech_fraction": round(vad_speech_fraction, 3),
            "waveform_envelope": envelope,
            "diagnostics": diagnostics_dict
        }
        return y, meta, preprocess_ns

    @torch.inference_mode()
    def predict(self, audio_bytes: bytes, filename: str = "upload.wav") -> Dict[str, Any]:
        """
        Runs end-to-end single-pass inference with microsecond performance profiling
        and rigorous OOD manifold evaluation.
        """
        t_pipeline_start_ns = time.perf_counter_ns()
        
        # 1. Preprocessing & Physical Validation
        y, audio_meta, preprocess_ns = self.preprocess_audio_bytes(audio_bytes, filename)
        
        # 2. WavLM Layer 5 Feature Extraction
        t0_extract_ns = time.perf_counter_ns()
        inputs = self.feature_extractor(y, sampling_rate=TARGET_SR, return_tensors="pt")
        input_values = inputs.input_values.to(self.device)
        
        outputs = self.backbone(input_values=input_values, output_hidden_states=True)
        h5 = outputs.hidden_states[5][0]  # [T, 768]
        
        # Global Concatenation (Mean + Std)
        m_pool = torch.mean(h5, dim=0).cpu().numpy().astype(np.float32)
        s_pool = torch.std(h5, dim=0).cpu().numpy().astype(np.float32)
        feat_1536 = np.concatenate([m_pool, s_pool], axis=0) # [1536]
        extract_ns = time.perf_counter_ns() - t0_extract_ns
        del outputs, input_values, h5
        
        # Validate feature vector
        if len(feat_1536) != 1536:
            raise ValueError(f"Extracted feature has invalid dimension {len(feat_1536)}; expected 1536.")
        if not np.all(np.isfinite(feat_1536)):
            raise ValueError("Extracted feature vector contains non-finite values (NaN/Inf).")
            
        # 3. Out-of-Distribution (OOD) Evaluation (Cosine Distance)
        t0_ood_ns = time.perf_counter_ns()
        ood_results = self.ood_detector.evaluate(feat_1536)
        ood_ns = time.perf_counter_ns() - t0_ood_ns
        
        ood_status = ood_results["status"] # IN_DISTRIBUTION, UNCERTAIN, OUT_OF_DISTRIBUTION
        
        # 4. Classifier Head Inference (on Scaled Representation)
        t0_head_ns = time.perf_counter_ns()
        feat_scaled = self.scaler.transform(feat_1536.reshape(1, -1))
        probs_raw = self.clf.predict_proba(feat_scaled)[0]
        head_ns = time.perf_counter_ns() - t0_head_ns
        
        total_pipeline_ns = time.perf_counter_ns() - t_pipeline_start_ns
        
        # 5. Five-Tier Policy Decision & Output Conditioning
        prob_dict = {cls_name: round(float(prob), 4) for cls_name, prob in zip(self.clf.classes_, probs_raw)}
        sorted_probs = sorted(prob_dict.items(), key=lambda x: x[1], reverse=True)
        top_prob = float(sorted_probs[0][1])
        top_class = str(sorted_probs[0][0])
        
        eps = 1e-9
        norm_entropy = float(-np.sum(probs_raw * np.log(probs_raw + eps)) / np.log(len(self.classes)))
        
        if ood_status == "OUT_OF_DISTRIBUTION":
            # Suppress classification outputs completely to prevent hallucination
            predicted_class = None
            raw_prob = None
            calibrated_tier = "UNRELIABLE (DOMAIN MISMATCH)"
            eligible_for_interpretation = False
            published_probs = None
            published_ranked = []
            disclaimer = (
                "Prediction Suppressed: Audio falls outside the verified paralinguistic domain of this model. "
                "Class probabilities are withheld to prevent hallucination."
            )
        elif ood_status == "UNCERTAIN":
            # Provide predictions with clear acoustic warning
            predicted_class = top_class
            raw_prob = round(top_prob, 4)
            calibrated_tier = "UNCERTAIN_BORDERLINE"
            eligible_for_interpretation = True
            published_probs = prob_dict
            published_ranked = [{"emotion": k, "probability": v} for k, v in sorted_probs]
            disclaimer = (
                "Acoustically Borderline / Uncertain: Audio contains channel degradation or unfamiliar prosody. "
                "Predictions are provided for exploratory analysis only."
            )
        else:
            # IN_DISTRIBUTION
            predicted_class = top_class
            raw_prob = round(top_prob, 4)
            if top_prob >= 0.50:
                calibrated_tier = "HIGH"
            elif top_prob >= 0.30:
                calibrated_tier = "MODERATE"
            else:
                calibrated_tier = "LOW"
            eligible_for_interpretation = True
            published_probs = prob_dict
            published_ranked = [{"emotion": k, "probability": v} for k, v in sorted_probs]
            disclaimer = (
                "Target corresponds to the 8-class RAVDESS acoustic affect taxonomy. "
                "Evaluated using frozen WavLM Layer 5 global concatenation."
            )
            
        prep_ms = round(preprocess_ns / 1e6, 3)
        extract_ms = round(extract_ns / 1e6, 3)
        head_ms = round(head_ns / 1e6, 3)
        ood_ms = round(ood_ns / 1e6, 3)
        total_ms = round(total_pipeline_ns / 1e6, 3)
        rtf = round((total_pipeline_ns / 1e9) / audio_meta["effective_duration_sec"], 4)
        
        is_ood = bool(ood_status == "OUT_OF_DISTRIBUTION")
        abstention_tier = ood_status  # IN_DISTRIBUTION, UNCERTAIN, or OUT_OF_DISTRIBUTION

        return {
            "status": "SUCCESS",
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "abstention_tier": abstention_tier,
            "tier": abstention_tier,
            "audio": audio_meta,
            "prediction": {
                "predicted_class": predicted_class,
                "raw_probability": raw_prob,
                "confidence": raw_prob,
                "confidence_tier": calibrated_tier,
                "abstention_tier": abstention_tier,
                "suppressed": is_ood,
                "normalized_entropy": round(norm_entropy, 4),
                "eligible_for_interpretation": eligible_for_interpretation,
                "probabilities": published_probs,
                "ranked_probabilities": published_ranked,
                "confidence_disclaimer": disclaimer
            },
            "ood_diagnostics": {
                **ood_results,
                "abstention_tier": abstention_tier
            },
            "distribution_assessment": {
                "status": ood_results["status"],
                "abstention_tier": abstention_tier,
                "notes": ood_results["notes"],
                "min_centroid_distance": ood_results["min_centroid_distance"],
                "cosine_distance": ood_results["min_centroid_distance"],
                "eligibility": ood_results["eligibility"],
                "distance_metric": ood_results["distance_metric"],
                "threshold_in_distribution": ood_results.get("threshold_in_distribution", 0.027),
                "threshold_out_of_distribution": ood_results.get("threshold_out_of_distribution", 0.042)
            },
            "latency": {
                "preprocess_ms": prep_ms,
                "feature_extraction_ms": extract_ms,
                "classifier_head_ms": head_ms,
                "ood_evaluation_ms": ood_ms,
                "total_pipeline_ms": total_ms,
                "real_time_factor": rtf
            }
        }


ENGINE: Optional[VYRAInferenceEngine] = None
SESSION_HISTORY: List[Dict[str, Any]] = []


class VYRAHTTPHandler(SimpleHTTPRequestHandler):
    """HTTP Request Handler for REST API and Dashboard assets."""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=WEB_DIR, **kwargs)

    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Requested-With")
        self.send_header("Cache-Control", "no-cache, no-store, must-revalidate, max-age=0")
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")
        super().end_headers()

    def _send_json(self, status_code: int, data: Dict[str, Any]):
        body = json.dumps(data, indent=2).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        """Handles CORS preflight."""
        self.send_response(204)
        self.end_headers()

    def do_HEAD(self):
        if self.path == "/health":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            return
        super().do_HEAD()

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        
        # 1. API: /health
        if path == "/health":
            self._send_json(200, {
                "status": "HEALTHY",
                "service": "VYRA Acoustic Affect Intelligence Engine",
                "model_loaded": ENGINE is not None,
                "device": str(ENGINE.device) if ENGINE else "none",
                "min_duration_sec": MIN_DURATION_SEC,
                "max_duration_sec": MAX_DURATION_SEC,
                "ood_metric": ENGINE.ood_detector.distance_metric if ENGINE else "none",
                "uptime_sec": round(time.time() - SERVER_START_TIME, 1)
            })
            return
            
        # 2. API: /model-info
        if path == "/model-info":
            if ENGINE is None:
                self._send_json(503, {"error": "Inference engine not initialized"})
                return
            info = dict(ENGINE.metadata)
            info["supported_duration_range_sec"] = [MIN_DURATION_SEC, MAX_DURATION_SEC]
            info["ood_guardrail"] = {
                "status": "ACTIVE",
                "distance_metric": ENGINE.ood_detector.distance_metric,
                "training_dataset": "RAVDESS Speech (1,440 utterances)",
                "in_distribution_threshold": ENGINE.ood_detector.threshold_in,
                "out_of_distribution_threshold": ENGINE.ood_detector.threshold_out
            }
            self._send_json(200, info)
            return
            
        # 3. API: /history
        if path == "/history":
            self._send_json(200, {
                "total_queries": len(SESSION_HISTORY),
                "history": list(reversed(SESSION_HISTORY[-50:]))
            })
            return
            
        # 4. API: /samples (List available sample audio for instant demo)
        if path == "/samples":
            samples = []
            if os.path.exists(SAMPLE_AUDIO_DIR):
                for f in sorted(os.listdir(SAMPLE_AUDIO_DIR)):
                    if f.endswith(".wav"):
                        parts = f.split("_")
                        emotion = parts[1].replace(".wav", "") if len(parts) >= 2 else "unknown"
                        samples.append({
                            "filename": f,
                            "emotion": emotion,
                            "url": f"/samples/{f}"
                        })
            self._send_json(200, {"samples": samples[:12]})
            return
            
        # 5. API: /samples/<filename> (Stream WAV audio file)
        if path.startswith("/samples/"):
            filename = os.path.basename(path)
            sample_path = os.path.join(SAMPLE_AUDIO_DIR, filename)
            if os.path.exists(sample_path) and filename.endswith(".wav"):
                try:
                    with open(sample_path, "rb") as f:
                        content = f.read()
                    self.send_response(200)
                    self.send_header("Content-Type", "audio/wav")
                    self.send_header("Content-Length", str(len(content)))
                    self.end_headers()
                    self.wfile.write(content)
                    return
                except Exception as e:
                    self._send_json(500, {"error": str(e)})
                    return
            else:
                self._send_json(404, {"error": "Sample file not found"})
                return
                
        # 6. Fallback: Serve static web assets from WEB_DIR
        super().do_GET()

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        
        # 1. API: /history/clear
        if path == "/history/clear":
            SESSION_HISTORY.clear()
            self._send_json(200, {"status": "SUCCESS", "message": "Session history cleared"})
            return
            
        # 2. API: /predict
        if path == "/predict":
            if ENGINE is None:
                self._send_json(503, {"error": "Inference engine is not ready."})
                return
                
            content_type = self.headers.get("Content-Type", "")
            content_length = int(self.headers.get("Content-Length", 0))
            
            # Max 25 MB payload limit
            if content_length > 25 * 1024 * 1024:
                self._send_json(413, {
                    "status": "ERROR",
                    "error_type": "INVALID_AUDIO",
                    "error_code": "PAYLOAD_TOO_LARGE",
                    "message": "Audio payload exceeds maximum limit of 25 MB."
                })
                return
                
            audio_bytes = None
            filename = self.headers.get("X-Filename", "upload.wav")
            
            try:
                # Handle multipart/form-data
                if "multipart/form-data" in content_type:
                    boundary = None
                    for part in content_type.split(";"):
                        part = part.strip()
                        if part.startswith("boundary="):
                            boundary = part.split("=", 1)[1].strip('"').encode("ascii")
                            break
                    if not boundary:
                        raise CorruptAudioError("No boundary found in multipart/form-data header.")
                    
                    raw_body = self.rfile.read(content_length)
                    boundary_marker = b"--" + boundary
                    parts = raw_body.split(boundary_marker)
                    for p in parts:
                        if b"filename=" in p:
                            h_end = p.find(b"\r\n\r\n")
                            if h_end != -1:
                                header_part = p[:h_end].decode("latin-1", errors="ignore")
                                body_part = p[h_end+4:]
                                if body_part.endswith(b"\r\n"):
                                    body_part = body_part[:-2]
                                audio_bytes = body_part
                                for line in header_part.split("\r\n"):
                                    if "filename=" in line:
                                        fn = line.split("filename=")[1].strip('" ;')
                                        if fn:
                                            filename = os.path.basename(fn)
                                break
                    if not audio_bytes:
                        raise CorruptAudioError("No audio file found in multipart upload.")
                        
                # Handle raw audio/wav body
                elif "audio" in content_type or "application/octet-stream" in content_type:
                    audio_bytes = self.rfile.read(content_length)
                    
                # Handle JSON with base64 encoded audio
                elif "application/json" in content_type:
                    raw_body = self.rfile.read(content_length).decode("utf-8")
                    json_body = json.loads(raw_body)
                    import base64
                    if "audio_base64" in json_body:
                        audio_bytes = base64.b64decode(json_body["audio_base64"])
                    filename = json_body.get("filename", filename)
                else:
                    audio_bytes = self.rfile.read(content_length)
                    
                if not audio_bytes or len(audio_bytes) == 0:
                    err_t = "VALIDATION_ERROR" if filename == "upload.wav" else "CORRUPT_AUDIO_FILE"
                    raise CorruptAudioError("Empty audio payload received.", error_type=err_t)
                    
                # Execute single-pass inference with full guardrails
                result = ENGINE.predict(audio_bytes, filename=filename)
                
                # Append to session history (keep up to 100 entries)
                SESSION_HISTORY.append({
                    "timestamp": result["timestamp"],
                    "filename": result["audio"]["filename"],
                    "duration_sec": result["audio"]["effective_duration_sec"],
                    "predicted_class": result["prediction"]["predicted_class"],
                    "raw_probability": result["prediction"]["raw_probability"],
                    "confidence_tier": result["prediction"]["confidence_tier"],
                    "ood_status": result["ood_diagnostics"]["status"],
                    "eligible_for_interpretation": result["prediction"]["eligible_for_interpretation"],
                    "latency_ms": result["latency"]["total_pipeline_ms"]
                })
                
                self._send_json(200, result)
            except AudioValidationError as ave:
                self._send_json(ave.status_code, {
                    "status": "ERROR",
                    "error_type": ave.error_type,
                    "error_code": ave.error_code,
                    "abstention_tier": ave.abstention_tier,
                    "tier": ave.abstention_tier,
                    "message": str(ave),
                    "supported_range_sec": [MIN_DURATION_SEC, MAX_DURATION_SEC]
                })
            except Exception as e:
                self._send_json(500, {
                    "status": "ERROR",
                    "error_type": "INFERENCE_ERROR",
                    "error_code": "INTERNAL_EXCEPTION",
                    "message": str(e)
                })
            return
            
        self._send_json(404, {"error": f"Endpoint not found: {path}"})


def run_server(port: int = 8008):
    global ENGINE
    print(f"Starting VYRA Backend Server on port {port}...")
    ENGINE = VYRAInferenceEngine()

    # Warmup and seed session history with benchmark verified audio
    warmup_file = os.path.join(BASE_DIR, "demo_samples/01_neutral.wav")
    if os.path.exists(warmup_file):
        try:
            with open(warmup_file, "rb") as f:
                res = ENGINE.predict(f.read(), filename="01_neutral_warmup.wav")
            SESSION_HISTORY.append({
                "timestamp": res["timestamp"],
                "filename": res["audio"]["filename"],
                "duration_sec": res["audio"]["effective_duration_sec"],
                "predicted_class": res["prediction"]["predicted_class"],
                "raw_probability": res["prediction"]["raw_probability"],
                "confidence_tier": res["prediction"]["confidence_tier"],
                "ood_status": res["ood_diagnostics"]["status"],
                "eligible_for_interpretation": res["prediction"]["eligible_for_interpretation"],
                "latency_ms": res["latency"]["total_pipeline_ms"]
            })
            print(f"Warmup inference executed successfully in {res['latency']['total_pipeline_ms']:.1f}ms.")
        except Exception as e:
            print(f"Warmup warning: {e}")

    server_address = ("", port)
    httpd = HTTPServer(server_address, VYRAHTTPHandler)
    print(f"VYRA Server listening at http://localhost:{port}/")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server gracefully...")
        httpd.server_close()


if __name__ == "__main__":
    port_arg = int(sys.argv[1]) if len(sys.argv) > 1 else 8008
    run_server(port_arg)
