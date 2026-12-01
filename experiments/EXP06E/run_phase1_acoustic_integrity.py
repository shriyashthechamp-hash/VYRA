import numpy as np
import soundfile as sf
import librosa
import pandas as pd
from pathlib import Path

TARGET_SR = 16000

def compute_acoustic_features(y: np.ndarray, sr: int = TARGET_SR):
    peak = float(np.max(np.abs(y))) if len(y) > 0 else 0.0
    rms = float(np.sqrt(np.mean(y ** 2))) if len(y) > 0 else 0.0
    crest = peak / (rms + 1e-9)
    dc_offset = float(np.abs(np.mean(y))) if len(y) > 0 else 0.0
    clip_ratio = float(np.mean(np.abs(y) >= 0.995)) if len(y) > 0 else 0.0
    
    # Frame-based features: 25ms window, 10ms hop
    frame_len = int(0.025 * sr)
    hop_len = int(0.010 * sr)
    
    if len(y) >= frame_len:
        frames = librosa.util.frame(y, frame_length=frame_len, hop_length=hop_len)
        frame_rms = np.sqrt(np.mean(frames ** 2, axis=0))
        
        noise_floor = np.percentile(frame_rms, 10)
        active_frames = (frame_rms > 0.003) & (frame_rms > max(noise_floor * 3.0, 0.0015))
        vad_speech_duration = float(np.sum(active_frames) * (hop_len / sr))
        vad_speech_fraction = float(np.mean(active_frames))
        
        spec = np.abs(librosa.stft(y, n_fft=512, hop_length=hop_len, win_length=frame_len))
        cent = librosa.feature.spectral_centroid(S=spec, sr=sr)[0]
        cent_var = float(np.var(cent))
        flat = librosa.feature.spectral_flatness(S=spec)[0]
        flat_mean = float(np.mean(flat))
        zcr = librosa.feature.zero_crossing_rate(y, frame_length=frame_len, hop_length=hop_len)[0]
        zcr_mean = float(np.mean(zcr))
        
        snr_est_db = float(20.0 * np.log10((np.percentile(frame_rms, 90) + 1e-9) / (noise_floor + 1e-9)))
    else:
        vad_speech_duration = 0.0
        vad_speech_fraction = 0.0
        cent_var = 0.0
        flat_mean = 0.0
        zcr_mean = 0.0
        snr_est_db = 0.0
        
    return {
        "peak": round(peak, 6),
        "rms": round(rms, 6),
        "crest_factor": round(crest, 2),
        "dc_offset": round(dc_offset, 6),
        "clip_ratio": round(clip_ratio, 4),
        "vad_speech_duration_sec": round(vad_speech_duration, 3),
        "vad_speech_fraction": round(vad_speech_fraction, 3),
        "spectral_centroid_var": round(cent_var, 1),
        "spectral_flatness_mean": round(flat_mean, 4),
        "zcr_mean": round(zcr_mean, 4),
        "snr_est_db": round(snr_est_db, 2)
    }

def simulate_pipeline(y: np.ndarray, sr: int = TARGET_SR):
    current_peak = float(np.max(np.abs(y))) if len(y) > 0 else 0.0
    current_rejected = current_peak < 1e-4
    if not current_rejected and current_peak > 1e-6:
        y_curr = y / current_peak
        curr_amp_factor = 1.0 / current_peak
        curr_post_rms = float(np.sqrt(np.mean(y_curr ** 2)))
    else:
        curr_amp_factor = 1.0
        curr_post_rms = 0.0
        
    # Safe pipeline
    y_dc_clean = y - np.mean(y) if len(y) > 0 else y
    features = compute_acoustic_features(y_dc_clean, sr)
    
    proposed_status = "PASSED"
    rejection_reason = "NONE"
    
    if features["peak"] < 0.005 or features["rms"] < 0.0005:
        proposed_status = "INVALID_AUDIO"
        rejection_reason = "SILENCE_OR_NEAR_SILENCE"
    elif features["clip_ratio"] > 0.02:
        proposed_status = "INVALID_AUDIO"
        rejection_reason = "SEVERE_CLIPPING"
    elif features["vad_speech_fraction"] < 0.15 or features["vad_speech_duration_sec"] < 0.4:
        if features["spectral_flatness_mean"] > 0.25:
            proposed_status = "NO_SPEECH_DETECTED"
            rejection_reason = "STATIONARY_NOISE_OR_HISS"
        elif features["spectral_centroid_var"] < 50000.0:
            proposed_status = "NO_SPEECH_DETECTED"
            rejection_reason = "TONAL_OR_SYNTHETIC_SIGNAL"
        else:
            proposed_status = "NO_SPEECH_DETECTED"
            rejection_reason = "INSUFFICIENT_VOICE_ACTIVITY"
    elif features["crest_factor"] < 3.5 and features["spectral_centroid_var"] < 250000.0:
        proposed_status = "NO_SPEECH_DETECTED"
        rejection_reason = "STATIONARY_ROOM_RUMBLE_OR_HUM"
            
    if proposed_status == "PASSED":
        target_gain = 0.95 / max(features["peak"], 1e-4)
        safe_gain = min(target_gain, 8.0)
        y_safe = y_dc_clean * safe_gain
        safe_amp_factor = safe_gain
        safe_post_rms = float(np.sqrt(np.mean(y_safe ** 2)))
    else:
        safe_amp_factor = 1.0
        safe_post_rms = features["rms"]
        
    return {
        **features,
        "current_peak_gate_rejected": current_rejected,
        "current_amp_factor": round(curr_amp_factor, 2),
        "current_post_norm_rms": round(curr_post_rms, 6),
        "proposed_status": proposed_status,
        "proposed_rejection_reason": rejection_reason,
        "safe_amp_factor": round(safe_amp_factor, 2),
        "safe_post_rms": round(safe_post_rms, 6)
    }

def main():
    print("=" * 80)
    print("VYRA EXP-06E — PHASE 1: ACOUSTIC INPUT INTEGRITY AUDIT")
    print("=" * 80)
    
    results = []
    
    # 1. Digital silence
    y_silence = np.zeros(TARGET_SR * 3, dtype=np.float32)
    res = simulate_pipeline(y_silence)
    results.append({"test_case": "01_digital_silence", "category": "silence", **res})
    
    # 2. Near digital silence
    y_near_silence = (np.random.RandomState(42).uniform(-1e-5, 1e-5, TARGET_SR * 3)).astype(np.float32)
    res = simulate_pipeline(y_near_silence)
    results.append({"test_case": "02_near_digital_silence_1e-5", "category": "silence", **res})
    
    # 3. Ambient room tone / background noise
    rng = np.random.RandomState(42)
    white = rng.randn(TARGET_SR * 3).astype(np.float32)
    b_noise = np.cumsum(white)
    b_noise = b_noise - np.mean(b_noise)
    b_noise = b_noise / np.max(np.abs(b_noise)) * 0.008
    res = simulate_pipeline(b_noise)
    results.append({"test_case": "03_ambient_room_noise", "category": "noise", **res})
    
    # 4. Stationary white Gaussian noise
    w_noise = rng.randn(TARGET_SR * 3).astype(np.float32)
    w_noise = (w_noise / np.max(np.abs(w_noise)) * 0.04)
    res = simulate_pipeline(w_noise)
    results.append({"test_case": "04_stationary_gaussian_noise", "category": "noise", **res})
    
    # 5. Quiet genuine speech (-30 dB)
    sample_wav = "demo_samples/01_neutral.wav"
    y_speech, sr = sf.read(sample_wav, dtype="float32")
    if sr != TARGET_SR:
        y_speech = librosa.resample(y_speech, orig_sr=sr, target_sr=TARGET_SR)
    y_quiet = y_speech * 0.0316
    res = simulate_pipeline(y_quiet)
    results.append({"test_case": "05_quiet_genuine_speech_neg30dB", "category": "speech_quiet", **res})
    
    # 6. Ultra-quiet genuine speech (-45 dB)
    y_ultra_quiet = y_speech * 0.0056
    res = simulate_pipeline(y_ultra_quiet)
    results.append({"test_case": "06_ultra_quiet_speech_neg45dB", "category": "speech_quiet", **res})
    
    # 7. Normal-volume speech
    res = simulate_pipeline(y_speech)
    results.append({"test_case": "07_normal_speech_neutral", "category": "speech_normal", **res})
    
    # 8. Normal speech angry
    y_angry, sr = sf.read("demo_samples/04_angry.wav", dtype="float32")
    if sr != TARGET_SR:
        y_angry = librosa.resample(y_angry, orig_sr=sr, target_sr=TARGET_SR)
    res = simulate_pipeline(y_angry)
    results.append({"test_case": "08_normal_speech_angry", "category": "speech_normal", **res})
    
    # 9. Severe clipped speech (boosted x35 and hard clipped to +/- 0.999)
    y_clipped = np.clip(y_speech * 200.0, -0.999, 0.999)
    res = simulate_pipeline(y_clipped)
    results.append({"test_case": "09_severe_clipped_speech", "category": "speech_clipped", **res})
    
    # 10. Music / synthesized harmonic tone
    t = np.linspace(0, 3.0, TARGET_SR * 3, endpoint=False)
    y_music = (0.3 * np.sin(2 * np.pi * 440 * t) + 0.2 * np.sin(2 * np.pi * 554.37 * t) + 0.2 * np.sin(2 * np.pi * 659.25 * t)).astype(np.float32)
    res = simulate_pipeline(y_music)
    results.append({"test_case": "10_synthesized_music_chord", "category": "music", **res})
    
    # 11. Real independent vocal harmonic recording
    vocal_path = "experiments/EXP06C/challenge_audio/other_speakers/independent_vocal_harmonic.wav"
    y_vocal, sr_v = sf.read(vocal_path, dtype="float32", always_2d=True)
    y_vocal_mono = np.mean(y_vocal, axis=1)
    if sr_v != TARGET_SR:
        y_vocal_mono = librosa.resample(y_vocal_mono, orig_sr=sr_v, target_sr=TARGET_SR)
    res = simulate_pipeline(y_vocal_mono)
    results.append({"test_case": "11_real_independent_vocal_harmonic", "category": "vocal_music", **res})
    
    # 12. DC offset corrupted speech
    y_dc = y_speech + 0.15
    res = simulate_pipeline(y_dc)
    results.append({"test_case": "12_dc_offset_corrupted_speech", "category": "speech_dc_offset", **res})
    
    # 13. Speech masked in heavy noise
    noise_match = rng.randn(len(y_speech)).astype(np.float32)
    noise_match = noise_match / np.std(noise_match) * (np.std(y_speech) * 1.41)
    y_noisy_speech = y_speech + noise_match
    res = simulate_pipeline(y_noisy_speech)
    results.append({"test_case": "13_speech_in_heavy_noise_neg3dB", "category": "speech_noisy", **res})

    df_out = pd.DataFrame(results)
    out_csv = Path("experiments/EXP06E/acoustic_integrity_results.csv")
    df_out.to_csv(out_csv, index=False)
    print(f"Saved acoustic integrity results to {out_csv}")
    print("\nSummary of Test Cases & Decision Pathways:")
    cols_show = ["test_case", "peak", "rms", "crest_factor", "vad_speech_duration_sec", "spectral_centroid_var", 
                 "current_amp_factor", "proposed_status", "proposed_rejection_reason", "safe_amp_factor"]
    print(df_out[cols_show].to_string())

if __name__ == "__main__":
    main()
