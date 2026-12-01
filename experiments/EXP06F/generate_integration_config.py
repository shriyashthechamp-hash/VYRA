import json
import numpy as np
import pandas as pd
from pathlib import Path

def main():
    emb_path = Path("datasets/processed/wavlm_layerwise/layer_5_concat.npy")
    manifest_path = Path("datasets/processed/wavlm_layerwise/layerwise_manifest.csv")
    
    X = np.load(emb_path) # (1440, 1536)
    df = pd.read_csv(manifest_path)
    
    classes = sorted(df["emotion"].unique())
    
    # Unit normalization per sample
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    X_unit = X / np.maximum(norms, 1e-12)
    
    # Class-specific unit centroids
    class_centroids = {}
    class_centroids_raw = {}
    for c in classes:
        mask = (df["emotion"] == c).values
        mu_c = np.mean(X[mask], axis=0)
        norm_mu = float(np.linalg.norm(mu_c))
        mu_c_unit = mu_c / max(norm_mu, 1e-12)
        class_centroids[c] = [round(float(v), 8) for v in mu_c_unit]
        class_centroids_raw[c] = mu_c_unit
        
    # Global unit centroid
    mu_global = np.mean(X, axis=0)
    mu_global_unit = mu_global / max(float(np.linalg.norm(mu_global)), 1e-12)
    
    # Verify training distances
    centroids_matrix = np.array([class_centroids_raw[c] for c in classes]) # (8, 1536)
    sims = np.dot(X_unit, centroids_matrix.T) # (1440, 8)
    dists = 1.0 - np.max(sims, axis=1) # (1440,)
    
    p50 = float(np.percentile(dists, 50))
    p90 = float(np.percentile(dists, 90))
    p95 = float(np.percentile(dists, 95))
    p99 = float(np.percentile(dists, 99))
    max_d = float(np.max(dists))
    
    print(f"Overall Corpus Cosine Distance Stats:")
    print(f"  p50 (median) = {p50:.5f}")
    print(f"  p90          = {p90:.5f}")
    print(f"  p95          = {p95:.5f}")
    print(f"  p99          = {p99:.5f}")
    print(f"  max          = {max_d:.5f}")
    
    # Leak-free thresholds determined from EXP-06E outer folds:
    # Outer-training mean p95 = 0.0270, mean p99 = 0.0420
    tau_in = 0.0270
    tau_out = 0.0420
    
    config = {
        "metadata_version": "2.0-cosine-ood",
        "description": "Production OOD detection configuration using unit-normalized Cosine distance on WavLM Layer 5 global concat representations.",
        "feature_dim": 1536,
        "num_classes": len(classes),
        "classes": classes,
        "distance_metric": "cosine_unit_sphere",
        "formula": "d_cos(x) = 1.0 - max_c ( (x / ||x||_2) · unit_centroid_c )",
        "thresholds": {
            "tau_in_distribution": tau_in,
            "tau_out_of_distribution": tau_out,
            "interpretation": {
                "in_distribution": f"d_cos <= {tau_in}",
                "uncertain": f"{tau_in} < d_cos <= {tau_out}",
                "out_of_distribution": f"d_cos > {tau_out}"
            }
        },
        "acoustic_integrity_gate": {
            "min_duration_sec": 0.50,
            "max_duration_sec": 10.00,
            "dc_offset_subtraction": True,
            "min_peak_amplitude": 0.005,
            "min_rms_energy": 0.0005,
            "max_clipping_ratio": 0.02,
            "vad_min_speech_duration_sec": 0.40,
            "vad_min_active_fraction": 0.15,
            "vad_frame_rms_threshold": 0.003,
            "min_spectral_centroid_variance": 50000.0,
            "min_crest_factor_for_hum": 3.5,
            "bounded_gain_target_peak": 0.95,
            "max_allowed_gain_linear": 8.0,
            "max_allowed_gain_db": 18.06
        },
        "training_percentiles": {
            "p50": round(p50, 5),
            "p90": round(p90, 5),
            "p95": round(p95, 5),
            "p99": round(p99, 5),
            "max": round(max_d, 5)
        },
        "class_centroids": class_centroids,
        "global_centroid": [round(float(v), 8) for v in mu_global_unit]
    }
    
    # Save to integration_config.json and models/ood_metadata.json
    out_f1 = Path("experiments/EXP06F/integration_config.json")
    with open(out_f1, "w") as f:
        json.dump(config, f, indent=2)
    print(f"Saved {out_f1}")
    
    out_f2 = Path("models/ood_metadata.json")
    with open(out_f2, "w") as f:
        json.dump(config, f, indent=2)
    print(f"Saved {out_f2}")

if __name__ == "__main__":
    main()
