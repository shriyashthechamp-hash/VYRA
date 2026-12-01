#!/usr/bin/env python3
"""
VYRA — Offline Audio Affect Inference Pipeline.

Performs acoustic affective state prediction on an arbitrary WAV recording
using frozen Microsoft WavLM Base Plus embeddings and the trained EXP-03 Logistic Regression model.

Usage:
    python scripts/predict_audio.py --audio path/to/sample.wav
    python scripts/predict_audio.py --audio path/to/sample.wav --output-json path/to/output.json
"""

import os
import sys
import time
import json
import argparse
import numpy as np
import soundfile as sf
import librosa
import joblib
from typing import Dict, Any, Optional, Tuple

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.features.wavlm_extractor import WavLMExtractor, TARGET_SR

DEFAULT_MODEL_PATH = "models/wavlm_logreg_exp03.joblib"
DEFAULT_SCALER_PATH = "models/wavlm_scaler_exp03.joblib"
DEFAULT_LABEL_PATH = "models/label_mapping.json"
DEFAULT_METADATA_PATH = "models/model_metadata.json"

def parse_args():
    parser = argparse.ArgumentParser(
        description="VYRA Acoustic Affect Inference: Predict vocal emotion from an arbitrary WAV file."
    )
    parser.add_argument(
        "--audio",
        type=str,
        required=True,
        help="Path to the WAV audio file to analyze."
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=None,
        help="Path to save output JSON prediction. Defaults to <audio_dir>/<basename>_prediction.json"
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=DEFAULT_MODEL_PATH,
        help=f"Path to saved Logistic Regression joblib. Default: {DEFAULT_MODEL_PATH}"
    )
    parser.add_argument(
        "--scaler-path",
        type=str,
        default=DEFAULT_SCALER_PATH,
        help=f"Path to saved StandardScaler joblib. Default: {DEFAULT_SCALER_PATH}"
    )
    parser.add_argument(
        "--label-mapping",
        type=str,
        default=DEFAULT_LABEL_PATH,
        help=f"Path to label mapping JSON. Default: {DEFAULT_LABEL_PATH}"
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="PyTorch device ('cpu', 'mps'). Default: auto-select."
    )
    return parser.parse_args()

def load_and_preprocess_audio(audio_path: str) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Safely loads an audio file, checks for corruption/silence,
    converts to mono, resamples to 16 kHz, and applies peak normalization.
    Exactly matches the EXP-03 extraction pipeline.
    """
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Audio file does not exist: {audio_path}")
        
    file_size_bytes = os.path.getsize(audio_path)
    if file_size_bytes == 0:
        raise ValueError(f"Audio file is empty (0 bytes): {audio_path}")
        
    start_load = time.time()
    try:
        data, orig_sr = sf.read(audio_path, dtype="float32", always_2d=True)
    except Exception as e:
        raise ValueError(f"Failed to decode audio file '{audio_path}'. File may be corrupt, truncated, or an LFS stub. Details: {e}")
        
    orig_channels = data.shape[1]
    orig_frames = data.shape[0]
    orig_duration_sec = orig_frames / orig_sr if orig_sr > 0 else 0.0
    
    if orig_duration_sec < 0.2:
        raise ValueError(f"Audio duration ({orig_duration_sec:.3f}s) is too short. Minimum required duration is 0.2s.")
        
    # 1. Convert to mono
    if orig_channels > 1:
        y = np.mean(data, axis=1)
    else:
        y = data[:, 0]
        
    # 2. Resample to 16 kHz via soxr_hq if needed
    resampled = False
    if orig_sr != TARGET_SR:
        y = librosa.resample(y, orig_sr=orig_sr, target_sr=TARGET_SR, res_type="soxr_hq")
        resampled = True
        
    # 3. Check for silence / low energy
    max_abs = float(np.max(np.abs(y))) if len(y) > 0 else 0.0
    if max_abs < 1e-4:
        raise ValueError(f"Audio signal is effectively silent (max absolute amplitude {max_abs:.6f} < 1e-4). Cannot perform affect prediction on silence.")
        
    # 4. Peak normalization (exact EXP-03 pipeline)
    if max_abs > 1e-6:
        y = y / max_abs
        
    effective_duration_sec = len(y) / TARGET_SR
    load_time_sec = time.time() - start_load
    
    metadata = {
        "audio_path": os.path.abspath(audio_path),
        "filename": os.path.basename(audio_path),
        "file_size_bytes": file_size_bytes,
        "original_sample_rate_hz": orig_sr,
        "original_channels": orig_channels,
        "original_duration_sec": round(orig_duration_sec, 4),
        "target_sample_rate_hz": TARGET_SR,
        "effective_duration_sec": round(effective_duration_sec, 4),
        "num_samples_16k": len(y),
        "resampled": resampled,
        "peak_normalized": True,
        "raw_max_abs_amplitude": round(max_abs, 6),
        "load_time_sec": round(load_time_sec, 4)
    }
    return y, metadata

def assess_distribution_status(audio_path: str, metadata: Dict[str, Any], top_prob: float) -> Dict[str, Any]:
    """
    Assesses whether the input recording is within the training distribution
    (RAVDESS: clean actor speech, 2-5s, studio SNR, 16-bit 48kHz downsampled)
    or out-of-distribution (conversational, background noise, telephony, singing, synthetic).
    """
    is_ravdess = "ravdess" in audio_path.lower()
    duration = metadata["effective_duration_sec"]
    orig_sr = metadata["original_sample_rate_hz"]
    
    notes = []
    if is_ravdess:
        status = "IN_DISTRIBUTION"
        notes.append("Audio belongs to RAVDESS benchmark corpus.")
    else:
        status = "OUT_OF_DISTRIBUTION"
        notes.append("Audio is external/unseen. Model was trained exclusively on North American scripted acted speech (RAVDESS).")
        
    if duration < 1.0 or duration > 8.0:
        notes.append(f"Utterance length ({duration:.2f}s) is outside typical RAVDESS utterance range (2.0s - 5.5s).")
    if orig_sr < 16000:
        notes.append(f"Original sample rate ({orig_sr} Hz) is lower than 16 kHz; high-frequency spectral cues are missing.")
        
    if top_prob < 0.30:
        notes.append(f"Low prediction confidence ({top_prob*100:.1f}%); distribution over classes is highly dispersed.")
        
    return {
        "status": status,
        "confidence_level": "HIGH" if top_prob >= 0.50 else ("MODERATE" if top_prob >= 0.30 else "LOW"),
        "notes": notes
    }

def run_prediction(
    audio_path: str,
    model_path: str = DEFAULT_MODEL_PATH,
    scaler_path: str = DEFAULT_SCALER_PATH,
    label_path: str = DEFAULT_LABEL_PATH,
    device: Optional[str] = None
) -> Dict[str, Any]:
    """
    Executes end-to-end inference for a single audio file.
    """
    # Verify required model artifacts
    for required_file, name in [
        (model_path, "Model classifier"),
        (scaler_path, "StandardScaler"),
        (label_path, "Label mapping")
    ]:
        if not os.path.exists(required_file):
            raise FileNotFoundError(
                f"{name} artifact not found at '{required_file}'. "
                "Ensure export script has been executed: `python src/models/export_exp03_model.py`"
            )
            
    # Load model and scaler
    t0_model = time.time()
    clf = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    with open(label_path, "r") as f:
        label_info = json.load(f)
    classes = label_info["classes"]
    model_load_latency = time.time() - t0_model
    
    # 1. Load and preprocess audio
    y, audio_meta = load_and_preprocess_audio(audio_path)
    
    # 2. Extract WavLM embeddings
    t0_embed = time.time()
    extractor = WavLMExtractor(device=device)
    h_mean, h_std, h_concat = extractor.extract_single(y)
    embed_latency = time.time() - t0_embed
    
    # Verify embedding dimensions
    if h_concat.shape[0] != 1536:
        raise ValueError(f"Expected 1,536-dim embedding, got {h_concat.shape[0]}")
    if not np.all(np.isfinite(h_concat)):
        raise ValueError("Extracted embedding contains non-finite (NaN or Inf) values.")
        
    # 3. Scale embedding
    t0_infer = time.time()
    X_input = h_concat.reshape(1, -1)
    X_scaled = scaler.transform(X_input)
    
    # 4. Predict class and probabilities
    pred_idx = clf.predict(X_scaled)[0]
    pred_class = str(pred_idx)
    
    probs = clf.predict_proba(X_scaled)[0]
    infer_latency = time.time() - t0_infer
    
    # Construct probability dictionary
    prob_dict = {cls_name: round(float(prob), 4) for cls_name, prob in zip(clf.classes_, probs)}
    sorted_probs = sorted(prob_dict.items(), key=lambda x: x[1], reverse=True)
    
    # Compute normalized Shannon entropy: H = - sum(p * log(p)) / log(K)
    eps = 1e-9
    norm_entropy = float(-np.sum(probs * np.log(probs + eps)) / np.log(len(classes)))
    top_prob = float(sorted_probs[0][1])
    
    total_pipeline_sec = audio_meta["load_time_sec"] + embed_latency + infer_latency
    rtf = total_pipeline_sec / audio_meta["effective_duration_sec"]
    
    dist_info = assess_distribution_status(audio_path, audio_meta, top_prob)
    
    prediction_result = {
        "status": "SUCCESS",
        "timestamp_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
        "audio": audio_meta,
        "prediction": {
            "predicted_emotion": pred_class,
            "confidence": round(top_prob, 4),
            "normalized_entropy": round(norm_entropy, 4),
            "probabilities": prob_dict,
            "ranked_predictions": [{"emotion": k, "probability": v} for k, v in sorted_probs]
        },
        "distribution_assessment": dist_info,
        "latency_metrics": {
            "audio_duration_sec": audio_meta["effective_duration_sec"],
            "audio_load_preprocess_ms": round(audio_meta["load_time_sec"] * 1000, 2),
            "wavlm_embedding_extraction_ms": round(embed_latency * 1000, 2),
            "classifier_inference_ms": round(infer_latency * 1000, 2),
            "total_processing_ms": round(total_pipeline_sec * 1000, 2),
            "real_time_factor_rtf": round(rtf, 4),
            "device": str(extractor.device)
        },
        "model_spec": {
            "model_path": os.path.abspath(model_path),
            "scaler_path": os.path.abspath(scaler_path),
            "base_ssl_model": "microsoft/wavlm-base-plus",
            "classifier": "LogisticRegression(C=1.0, class_weight='balanced')",
            "feature_dimension": 1536
        }
    }
    return prediction_result

def print_console_report(result: Dict[str, Any]):
    pred = result["prediction"]
    audio = result["audio"]
    lat = result["latency_metrics"]
    dist = result["distribution_assessment"]
    
    print("\n" + "=" * 70)
    print(" VYRA ACOUSTIC PARALINGUISTIC INFERENCE REPORT")
    print("=" * 70)
    print(f"File:           {audio['filename']}")
    print(f"Path:           {audio['audio_path']}")
    print(f"Duration:       {audio['effective_duration_sec']:.2f}s ({audio['original_sample_rate_hz']} Hz -> {audio['target_sample_rate_hz']} Hz mono)")
    print(f"Distribution:   [{dist['status']}] Confidence: {dist['confidence_level']}")
    for note in dist["notes"]:
        print(f"                * {note}")
    print("-" * 70)
    print(f">>> PREDICTED EMOTION:  *** {pred['predicted_emotion'].upper()} *** (Confidence: {pred['confidence']*100:.1f}%)")
    print(f"    Normalized Entropy: {pred['normalized_entropy']:.3f} (0=certain, 1=uniform)")
    print("-" * 70)
    print("CLASS PROBABILITIES:")
    for item in pred["ranked_predictions"]:
        bar = "#" * int(item["probability"] * 30)
        marker = " <--" if item["emotion"] == pred["predicted_emotion"] else ""
        print(f"  {item['emotion']:10s}: {item['probability']*100:5.1f}% | {bar:<30s}{marker}")
    print("-" * 70)
    print("LATENCY & PERFORMANCE:")
    print(f"  WavLM Feature Extraction: {lat['wavlm_embedding_extraction_ms']:.1f} ms")
    print(f"  Classifier Inference:     {lat['classifier_inference_ms']:.2f} ms")
    print(f"  Total Pipeline Time:      {lat['total_processing_ms']:.1f} ms (RTF: {lat['real_time_factor_rtf']:.3f}x)")
    print(f"  Execution Device:         {lat['device']}")
    print("=" * 70 + "\n")

def main():
    args = parse_args()
    
    try:
        result = run_prediction(
            audio_path=args.audio,
            model_path=args.model_path,
            scaler_path=args.scaler_path,
            label_path=args.label_mapping,
            device=args.device
        )
        print_console_report(result)
        
        # Save JSON output
        out_json = args.output_json
        if out_json is None:
            base_dir = os.path.dirname(args.audio) or "."
            base_name = os.path.splitext(os.path.basename(args.audio))[0]
            out_json = os.path.join(base_dir, f"{base_name}_prediction.json")
            
        os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
        with open(out_json, "w") as f:
            json.dump(result, f, indent=2)
        print(f"Prediction saved to: {out_json}")
        
    except Exception as e:
        error_result = {
            "status": "FAILED",
            "audio_path": os.path.abspath(args.audio) if args.audio else None,
            "error_type": type(e).__name__,
            "error_message": str(e),
            "timestamp_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
        }
        print(f"\n[ERROR] Inference failed: {e}", file=sys.stderr)
        if args.output_json:
            with open(args.output_json, "w") as f:
                json.dump(error_result, f, indent=2)
        sys.exit(1)

if __name__ == "__main__":
    main()
