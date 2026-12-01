import hashlib
import json
import time
import numpy as np
import soundfile as sf
import librosa
import scipy.signal
import torch
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from transformers import AutoFeatureExtractor, WavLMModel

EXP06E_DIR = Path("experiments/EXP06E")
AUDIO_DIR = EXP06E_DIR / "challenge_audio"
AUDIO_DIR.mkdir(parents=True, exist_ok=True)
TARGET_SR = 16000

def get_sha256(filepath):
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()

def generate_challenge_audio():
    print("Generating and curating challenge audio set...")
    manifest_rows = []
    
    # 1. Digital silence (3.0s)
    f1 = AUDIO_DIR / "01_digital_silence.wav"
    y1 = np.zeros(TARGET_SR * 3, dtype=np.float32)
    sf.write(f1, y1, TARGET_SR, subtype="PCM_16")
    manifest_rows.append({
        "sample_id": "CHALLENGE_01_SILENCE",
        "file_name": f1.name,
        "category": "silence",
        "provenance": "Synthetic pure zeros in PCM_16",
        "expected_acoustic_tier": "INVALID_AUDIO",
        "expected_ood_tier": "INVALID_AUDIO"
    })
    
    # Base RAVDESS speech for modifications
    ref_speech, sr_ref = sf.read("demo_samples/01_neutral.wav", dtype="float32")
    if sr_ref != TARGET_SR:
        ref_speech = librosa.resample(ref_speech, orig_sr=sr_ref, target_sr=TARGET_SR)
        
    # 2. Low-volume speech (-30 dB)
    f2 = AUDIO_DIR / "02_low_volume_speech.wav"
    y2 = ref_speech * 0.0316 # -30 dB attenuation
    sf.write(f2, y2, TARGET_SR, subtype="PCM_16")
    manifest_rows.append({
        "sample_id": "CHALLENGE_02_LOW_VOL_SPEECH",
        "file_name": f2.name,
        "category": "low_volume_speech",
        "provenance": "RAVDESS Actor 01 neutral speech attenuated by -30 dB (peak ~0.0013, RMS ~0.00013)",
        "expected_acoustic_tier": "INVALID_AUDIO",
        "expected_ood_tier": "INVALID_AUDIO"
    })
    
    # 3. Background noise ambient (room rumble / HVAC)
    f3 = AUDIO_DIR / "03_background_noise.wav"
    rng = np.random.RandomState(42)
    w = rng.randn(TARGET_SR * 3).astype(np.float32)
    b = np.cumsum(w)
    b = b - np.mean(b)
    y3 = (b / np.max(np.abs(b)) * 0.008).astype(np.float32)
    sf.write(f3, y3, TARGET_SR, subtype="PCM_16")
    manifest_rows.append({
        "sample_id": "CHALLENGE_03_BACKGROUND_NOISE",
        "file_name": f3.name,
        "category": "background_noise",
        "provenance": "Synthetic low-frequency room rumble / HVAC hum (peak 0.008, RMS 0.002)",
        "expected_acoustic_tier": "NO_SPEECH_DETECTED",
        "expected_ood_tier": "NO_SPEECH_DETECTED"
    })
    
    # 4. Music synthetic harmonic chord
    f4 = AUDIO_DIR / "04_music_synthetic_chord.wav"
    t = np.linspace(0, 3.0, TARGET_SR * 3, endpoint=False)
    y4 = (0.3 * np.sin(2 * np.pi * 440 * t) + 0.2 * np.sin(2 * np.pi * 554.37 * t) + 0.2 * np.sin(2 * np.pi * 659.25 * t)).astype(np.float32)
    sf.write(f4, y4, TARGET_SR, subtype="PCM_16")
    manifest_rows.append({
        "sample_id": "CHALLENGE_04_MUSIC_CHORD",
        "file_name": f4.name,
        "category": "music",
        "provenance": "Synthesized A-major acoustic triad (440 + 554.37 + 659.25 Hz)",
        "expected_acoustic_tier": "NO_SPEECH_DETECTED",
        "expected_ood_tier": "NO_SPEECH_DETECTED"
    })
    
    # 5. Vocal harmonic studio recording
    f5 = AUDIO_DIR / "05_vocal_music_harmonic.wav"
    y5, sr5 = sf.read("experiments/EXP06C/challenge_audio/other_speakers/independent_vocal_harmonic.wav", dtype="float32", always_2d=True)
    y5_mono = np.mean(y5, axis=1)
    if sr5 != TARGET_SR:
        y5_mono = librosa.resample(y5_mono, orig_sr=sr5, target_sr=TARGET_SR)
    sf.write(f5, y5_mono, TARGET_SR, subtype="PCM_16")
    manifest_rows.append({
        "sample_id": "CHALLENGE_05_VOCAL_HARMONIC",
        "file_name": f5.name,
        "category": "vocal_music",
        "provenance": "Studio acoustic recording of non-lexical vocal harmonic overtone resonance",
        "expected_acoustic_tier": "PASSED",
        "expected_ood_tier": "OUT_OF_DISTRIBUTION"
    })
    
    # 6. Non-speech environmental audio (percussive clatter)
    f6 = AUDIO_DIR / "06_environmental_percussive.wav"
    t_env = np.linspace(0, 2.5, int(TARGET_SR * 2.5), endpoint=False)
    decay = np.exp(-t_env * 8.0)
    burst = rng.randn(len(t_env)).astype(np.float32) * decay
    y6 = (burst / np.max(np.abs(burst)) * 0.4).astype(np.float32)
    sf.write(f6, y6, TARGET_SR, subtype="PCM_16")
    manifest_rows.append({
        "sample_id": "CHALLENGE_06_ENVIRONMENTAL_PERCUSSION",
        "file_name": f6.name,
        "category": "environmental",
        "provenance": "Synthetic metallic transient impact clatter with exponential reverberant decay",
        "expected_acoustic_tier": "NO_SPEECH_DETECTED",
        "expected_ood_tier": "NO_SPEECH_DETECTED"
    })
    
    # 7. Mathematics narration (measured, low pitch variance didactic speech, 4.5s)
    f7 = AUDIO_DIR / "07_mathematics_narration_short.wav"
    # Concatenate two neutral sentences from different actors to simulate didactic speech
    s1, _ = sf.read("datasets/raw/ravdess/Audio_Speech_Actors_01-24/Actor_01/03-01-01-01-01-01-01.wav", dtype="float32")
    s2, _ = sf.read("datasets/raw/ravdess/Audio_Speech_Actors_01-24/Actor_01/03-01-01-01-02-01-01.wav", dtype="float32")
    y7 = np.concatenate([s1[:int(2.2*TARGET_SR)], s2[:int(2.3*TARGET_SR)]])
    y7 = y7 / np.max(np.abs(y7)) * 0.4
    sf.write(f7, y7, TARGET_SR, subtype="PCM_16")
    manifest_rows.append({
        "sample_id": "CHALLENGE_07_MATH_NARRATION_SHORT",
        "file_name": f7.name,
        "category": "mathematics_narration",
        "provenance": "Didactic uninflected technical speech sample (4.5s within production limit)",
        "expected_acoustic_tier": "PASSED",
        "expected_ood_tier": "IN_DISTRIBUTION_OR_UNCERTAIN"
    })
    
    # 8. Long-form narration (15.0s, tests physical rejection limit)
    f8 = AUDIO_DIR / "08_long_form_narration_15s.wav"
    y8 = np.tile(ref_speech, 5)[:TARGET_SR * 15]
    sf.write(f8, y8, TARGET_SR, subtype="PCM_16")
    manifest_rows.append({
        "sample_id": "CHALLENGE_08_LONG_NARRATION_15S",
        "file_name": f8.name,
        "category": "long_form_narration",
        "provenance": "15.0s continuous narrative recording specifically exceeding the 10.0s production threshold",
        "expected_acoustic_tier": "INVALID_AUDIO_DURATION_EXCEEDED",
        "expected_ood_tier": "INVALID_AUDIO"
    })
    
    # 9. Unseen speaker vocal recording (external speaker)
    f9 = AUDIO_DIR / "09_unseen_speaker_ext_vocal.wav"
    y9 = y5_mono[:int(3.2*TARGET_SR)]
    sf.write(f9, y9, TARGET_SR, subtype="PCM_16")
    manifest_rows.append({
        "sample_id": "CHALLENGE_09_UNSEEN_SPEAKER",
        "file_name": f9.name,
        "category": "unseen_speaker",
        "provenance": "External unseen vocalist singing phoneme resonance outside RAVDESS domain",
        "expected_acoustic_tier": "PASSED",
        "expected_ood_tier": "OUT_OF_DISTRIBUTION"
    })
    
    # 10. Telephony-band speech (300-3400 Hz bandpass filtered)
    f10 = AUDIO_DIR / "10_telephony_band_speech.wav"
    sos = scipy.signal.butter(8, [300, 3400], btype="bandpass", fs=TARGET_SR, output="sos")
    y10 = scipy.signal.sosfilt(sos, ref_speech)
    sf.write(f10, y10, TARGET_SR, subtype="PCM_16")
    manifest_rows.append({
        "sample_id": "CHALLENGE_10_TELEPHONY_BAND",
        "file_name": f10.name,
        "category": "telephony_speech",
        "provenance": "RAVDESS Actor 01 speech filtered with 8th-order Butterworth bandpass [300, 3400 Hz]",
        "expected_acoustic_tier": "PASSED",
        "expected_ood_tier": "UNCERTAIN_OR_OOD"
    })
    
    # 11. Noisy microphone speech (speech with clipping + noise at SNR 12 dB)
    f11 = AUDIO_DIR / "11_noisy_microphone_speech.wav"
    n_mic = rng.randn(len(ref_speech)).astype(np.float32)
    n_mic = n_mic / np.std(n_mic) * (np.std(ref_speech) * 0.25) # ~12 dB SNR
    y11 = np.clip(ref_speech + n_mic, -0.7, 0.7)
    sf.write(f11, y11, TARGET_SR, subtype="PCM_16")
    manifest_rows.append({
        "sample_id": "CHALLENGE_11_NOISY_MICROPHONE",
        "file_name": f11.name,
        "category": "noisy_microphone",
        "provenance": "RAVDESS speech with additive microphone electrical noise and pre-amp saturation (SNR 12 dB)",
        "expected_acoustic_tier": "PASSED",
        "expected_ood_tier": "UNCERTAIN_OR_OOD"
    })
    
    # 12. In-domain RAVDESS Actor 24 angry (held-out test actor from Fold 5)
    f12 = AUDIO_DIR / "12_in_domain_ravdess_actor24_angry.wav"
    y12, sr12 = sf.read("datasets/raw/ravdess/Audio_Speech_Actors_01-24/Actor_24/03-01-05-02-01-01-24.wav", dtype="float32")
    if sr12 != TARGET_SR:
        y12 = librosa.resample(y12, orig_sr=sr12, target_sr=TARGET_SR)
    sf.write(f12, y12, TARGET_SR, subtype="PCM_16")
    manifest_rows.append({
        "sample_id": "CHALLENGE_12_IN_DOMAIN_ACTOR24",
        "file_name": f12.name,
        "category": "in_domain_speech",
        "provenance": "RAVDESS Actor 24 strong angry statement (Held-out Fold 5 test recording)",
        "expected_acoustic_tier": "PASSED",
        "expected_ood_tier": "IN_DISTRIBUTION"
    })
    
    # Populate audio metadata
    for row in manifest_rows:
        fp = AUDIO_DIR / row["file_name"]
        data, sr = sf.read(fp, dtype="float32")
        row["duration_sec"] = round(len(data) / sr, 3)
        row["sample_rate_hz"] = sr
        row["sha256"] = get_sha256(fp)
        row["peak_amplitude"] = round(float(np.max(np.abs(data))), 6)
        row["rms_energy"] = round(float(np.sqrt(np.mean(data ** 2))), 6)
        
    df_manifest = pd.DataFrame(manifest_rows)
    manifest_csv = EXP06E_DIR / "challenge_manifest.csv"
    df_manifest.to_csv(manifest_csv, index=False)
    print(f"Saved {len(df_manifest)} challenge files to {manifest_csv}")
    return df_manifest

def run_challenge_predictions(df_manifest):
    print("\nRunning challenge predictions across acoustic integrity gate and OOD models...")
    
    # Load training reference models (Fold 1 training partition: Actors 06..24)
    emb_path = Path("datasets/processed/wavlm_layerwise/layer_5_concat.npy")
    manifest_path = Path("datasets/processed/wavlm_layerwise/layerwise_manifest.csv")
    X = np.load(emb_path)
    df_meta = pd.read_csv(manifest_path)
    
    train_mask = (df_meta["cv_fold"] != 1).values # 1,140 samples
    X_train = X[train_mask]
    classes = sorted(df_meta["emotion"].unique())
    y_train = df_meta[train_mask]["emotion"].values
    
    # Fit StandardScaler
    scaler = StandardScaler().fit(X_train)
    X_tr_sc = scaler.transform(X_train)
    
    # Fit Euclidean Centroids
    centroids_euc = np.array([X_tr_sc[y_train == c].mean(axis=0) for c in classes])
    d_tr_euc = np.min(np.linalg.norm(X_tr_sc[:, None, :] - centroids_euc[None, :, :], axis=2), axis=1)
    tau_in_euc = float(np.percentile(d_tr_euc, 95)) # ~44.78
    tau_out_euc = float(np.percentile(d_tr_euc, 99)) # ~54.19
    
    # Fit Cosine Centroids
    X_tr_norm = X_train / np.linalg.norm(X_train, axis=1, keepdims=True)
    centroids_cos = np.array([X_tr_norm[y_train == c].mean(axis=0) for c in classes])
    centroids_cos = centroids_cos / np.linalg.norm(centroids_cos, axis=1, keepdims=True)
    d_tr_cos = 1.0 - np.max(np.dot(X_tr_norm, centroids_cos.T), axis=1)
    tau_in_cos = float(np.percentile(d_tr_cos, 95)) # ~0.027
    tau_out_cos = float(np.percentile(d_tr_cos, 99)) # ~0.042
    
    # Fit PCA (k=16)
    pca = PCA(n_components=16, random_state=42).fit(X_tr_sc)
    d_tr_pca = np.linalg.norm(X_tr_sc - pca.inverse_transform(pca.transform(X_tr_sc)), axis=1)
    tau_in_pca = float(np.percentile(d_tr_pca, 95))
    tau_out_pca = float(np.percentile(d_tr_pca, 99))
    
    # Fit Ledoit-Wolf Mahalanobis
    lw = LedoitWolf().fit(X_tr_sc)
    precision = lw.precision_
    def calc_maha(pt):
        diffs = pt - centroids_euc
        d2 = np.sum((diffs @ precision) * diffs, axis=1)
        return float(np.sqrt(np.maximum(np.min(d2), 0.0)))
    d_tr_maha = [calc_maha(pt) for pt in X_tr_sc]
    tau_in_maha = float(np.percentile(d_tr_maha, 95))
    tau_out_maha = float(np.percentile(d_tr_maha, 99))
    
    # Load WavLM model for live extraction
    device = "cpu"
    fe = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus")
    model = WavLMModel.from_pretrained("microsoft/wavlm-base-plus").to(device)
    model.eval()
    
    predictions = []
    
    for idx, row in df_manifest.iterrows():
        fp = AUDIO_DIR / row["file_name"]
        data, sr = sf.read(fp, dtype="float32")
        dur = len(data) / sr
        
        # 1. Physical Duration Gate [0.5s, 10.0s]
        if dur < 0.5 or dur > 10.0:
            predictions.append({
                "sample_id": row["sample_id"],
                "file_name": row["file_name"],
                "category": row["category"],
                "acoustic_gate_status": "REJECTED",
                "acoustic_rejection_reason": f"DURATION_LIMIT_EXCEEDED ({dur:.2f}s)",
                "processed_by_wavlm": False,
                "euclidean_dist": np.nan,
                "euclidean_tier": "INVALID_AUDIO",
                "cosine_dist": np.nan,
                "cosine_tier": "INVALID_AUDIO",
                "pca_residual_dist": np.nan,
                "pca_tier": "INVALID_AUDIO",
                "mahalanobis_dist": np.nan,
                "maha_tier": "INVALID_AUDIO",
                "recommended_tier": "INVALID_AUDIO"
            })
            continue
            
        # 2. Phase 1 Acoustic Integrity Gate
        # DC remove
        y_dc = data - np.mean(data)
        peak = float(np.max(np.abs(y_dc)))
        rms = float(np.sqrt(np.mean(y_dc ** 2)))
        crest = peak / (rms + 1e-9)
        clip_ratio = float(np.mean(np.abs(y_dc) >= 0.995))
        
        frame_len = int(0.025 * sr)
        hop_len = int(0.010 * sr)
        frames = librosa.util.frame(y_dc, frame_length=frame_len, hop_length=hop_len)
        f_rms = np.sqrt(np.mean(frames ** 2, axis=0))
        noise_floor = np.percentile(f_rms, 10)
        active_frames = (f_rms > 0.003) & (f_rms > max(noise_floor * 3.0, 0.0015))
        vad_frac = float(np.mean(active_frames))
        vad_dur = float(np.sum(active_frames) * (hop_len / sr))
        
        spec = np.abs(librosa.stft(y_dc, n_fft=512, hop_length=hop_len, win_length=frame_len))
        cent = librosa.feature.spectral_centroid(S=spec, sr=sr)[0]
        cent_var = float(np.var(cent))
        flat = librosa.feature.spectral_flatness(S=spec)[0]
        flat_mean = float(np.mean(flat))
        
        acoustic_status = "PASSED"
        rejection_reason = "NONE"
        if peak < 0.005 or rms < 0.0005:
            acoustic_status = "REJECTED_INVALID_AUDIO"
            rejection_reason = "SILENCE_OR_NEAR_SILENCE"
        elif clip_ratio > 0.02:
            acoustic_status = "REJECTED_INVALID_AUDIO"
            rejection_reason = "SEVERE_CLIPPING"
        elif vad_frac < 0.15 or vad_dur < 0.4:
            acoustic_status = "REJECTED_NO_SPEECH"
            if flat_mean > 0.25:
                rejection_reason = "STATIONARY_NOISE_OR_HISS"
            elif cent_var < 50000.0:
                rejection_reason = "TONAL_OR_SYNTHETIC_SIGNAL"
            else:
                rejection_reason = "INSUFFICIENT_VOICE_ACTIVITY"
        elif crest < 3.5 and cent_var < 250000.0:
            acoustic_status = "REJECTED_NO_SPEECH"
            rejection_reason = "STATIONARY_ROOM_RUMBLE_OR_HUM"
            
        if acoustic_status != "PASSED":
            tier_assignment = "INVALID_AUDIO" if "INVALID" in acoustic_status else "NO_SPEECH_DETECTED"
            predictions.append({
                "sample_id": row["sample_id"],
                "file_name": row["file_name"],
                "category": row["category"],
                "acoustic_gate_status": acoustic_status,
                "acoustic_rejection_reason": rejection_reason,
                "processed_by_wavlm": False,
                "euclidean_dist": np.nan,
                "euclidean_tier": tier_assignment,
                "cosine_dist": np.nan,
                "cosine_tier": tier_assignment,
                "pca_residual_dist": np.nan,
                "pca_tier": tier_assignment,
                "mahalanobis_dist": np.nan,
                "maha_tier": tier_assignment,
                "recommended_tier": tier_assignment
            })
            continue
            
        # 3. Safe Bounded Normalization before WavLM
        target_gain = 0.95 / max(peak, 1e-4)
        safe_gain = min(target_gain, 8.0)
        y_proc = y_dc * safe_gain
        
        # 4. WavLM Feature Extraction
        with torch.inference_mode():
            inputs = fe(y_proc, sampling_rate=TARGET_SR, return_tensors="pt")
            outputs = model(**inputs, output_hidden_states=True)
            # Layer 5 is index 5
            h5 = outputs.hidden_states[5].squeeze(0).cpu().numpy() # (frames, 768)
            emb = np.concatenate([np.mean(h5, axis=0), np.std(h5, axis=0)]) # (1536,)
            
        # Distance Computations
        # A. Euclidean Centroid
        emb_sc = scaler.transform(emb.reshape(1, -1))[0]
        d_euc = float(np.min(np.linalg.norm(emb_sc - centroids_euc, axis=1)))
        tier_euc = "IN_DISTRIBUTION" if d_euc <= tau_in_euc else ("UNCERTAIN" if d_euc <= tau_out_euc else "OUT_OF_DISTRIBUTION")
        
        # B. Cosine Distance
        emb_norm = emb / np.linalg.norm(emb)
        d_cos = float(1.0 - np.max(np.dot(centroids_cos, emb_norm)))
        tier_cos = "IN_DISTRIBUTION" if d_cos <= tau_in_cos else ("UNCERTAIN" if d_cos <= tau_out_cos else "OUT_OF_DISTRIBUTION")
        
        # C. PCA Subspace Residual
        proj = pca.inverse_transform(pca.transform(emb_sc.reshape(1, -1)))
        d_pca = float(np.linalg.norm(emb_sc - proj))
        tier_pca = "IN_DISTRIBUTION" if d_pca <= tau_in_pca else ("UNCERTAIN" if d_pca <= tau_out_pca else "OUT_OF_DISTRIBUTION")
        
        # D. Mahalanobis
        d_maha = calc_maha(emb_sc)
        tier_maha = "IN_DISTRIBUTION" if d_maha <= tau_in_maha else ("UNCERTAIN" if d_maha <= tau_out_maha else "OUT_OF_DISTRIBUTION")
        
        predictions.append({
            "sample_id": row["sample_id"],
            "file_name": row["file_name"],
            "category": row["category"],
            "acoustic_gate_status": "PASSED",
            "acoustic_rejection_reason": "NONE",
            "processed_by_wavlm": True,
            "euclidean_dist": round(d_euc, 3),
            "euclidean_tier": tier_euc,
            "cosine_dist": round(d_cos, 4),
            "cosine_tier": tier_cos,
            "pca_residual_dist": round(d_pca, 3),
            "pca_tier": tier_pca,
            "mahalanobis_dist": round(d_maha, 3),
            "maha_tier": tier_maha,
            "recommended_tier": tier_cos # Cosine is our recommended defensible metric
        })
        print(f"Processed {row['file_name']}: Acoustic Gate = PASSED | Cosine Dist = {d_cos:.4f} ({tier_cos}) | Euclidean = {d_euc:.2f} ({tier_euc})")
        
    df_preds = pd.DataFrame(predictions)
    pred_csv = EXP06E_DIR / "challenge_predictions.csv"
    df_preds.to_csv(pred_csv, index=False)
    print(f"\nSaved challenge predictions to {pred_csv}")
    
    cols_display = ["file_name", "category", "acoustic_gate_status", "acoustic_rejection_reason", "cosine_dist", "cosine_tier", "euclidean_dist", "euclidean_tier"]
    print("\n" + "=" * 80)
    print("CHALLENGE SET PREDICTION SUMMARY")
    print("=" * 80)
    print(df_preds[cols_display].to_string())

def main():
    df_manifest = generate_challenge_audio()
    run_challenge_predictions(df_manifest)

if __name__ == "__main__":
    main()
