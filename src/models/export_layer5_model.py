#!/usr/bin/env python3
"""
Official Model Exporter for VYRA Production Engine:
WavLM Base Plus — Layer 5 Global Concatenation (1,536-dim).

Fits the final production LogisticRegression model and StandardScaler
on all 1,440 pre-computed Layer 5 concatenated embeddings.
"""

import os
import sys
import json
import time
import hashlib
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

def compute_sha256(filepath: str) -> str:
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()

def export_layer5_artifacts():
    print("=" * 80)
    print("VYRA — EXPORTING LAYER 5 PRODUCTION MODEL ARTIFACTS")
    print("=" * 80)
    
    models_dir = "models"
    os.makedirs(models_dir, exist_ok=True)
    
    embeddings_path = "datasets/processed/wavlm_layerwise/layer_5_concat.npy"
    manifest_path = "datasets/metadata/ravdess_manifest.csv"
    
    df = pd.read_csv(manifest_path)
    X = np.load(embeddings_path)
    
    assert len(df) == 1440
    assert X.shape == (1440, 1536)
    assert np.all(np.isfinite(X))
    
    classes = sorted(df["emotion"].unique().tolist())
    y = df["emotion"].values
    
    print(f"Dataset: {len(df)} utterances across {len(classes)} classes.")
    print(f"Classes: {classes}")
    
    print("Fitting production StandardScaler on Layer 5 embeddings...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    print("Fitting production LogisticRegression (C=1.0, balanced, max_iter=1000)...")
    t0 = time.time()
    clf = LogisticRegression(
        C=1.0,
        class_weight="balanced",
        random_state=42,
        max_iter=1000,
        solver="lbfgs"
    )
    clf.fit(X_scaled, y)
    fit_sec = round(time.time() - t0, 3)
    print(f"Fitted in {fit_sec}s. Iterations: {clf.n_iter_[0]}")
    
    # Save artifacts
    model_path = os.path.join(models_dir, "wavlm_layer5_logreg.joblib")
    scaler_path = os.path.join(models_dir, "wavlm_layer5_scaler.joblib")
    meta_path = os.path.join(models_dir, "layer5_metadata.json")
    
    joblib.dump(clf, model_path)
    joblib.dump(scaler, scaler_path)
    
    metadata = {
        "model_name": "VYRA Acoustic Affect Classifier — Production Engine",
        "representation": "WavLM Base Plus (Layer 5 Global Concatenation)",
        "backbone": "microsoft/wavlm-base-plus",
        "layer_index": 5,
        "pooling": "temporal_mean_std_concatenation",
        "feature_dim": 1536,
        "classifier_type": "LogisticRegression",
        "hyperparameters": {
            "C": 1.0,
            "class_weight": "balanced",
            "solver": "lbfgs",
            "max_iter": 1000,
            "random_state": 42
        },
        "target_sample_rate": 16000,
        "classes": classes,
        "training_dataset": "RAVDESS Speech (1,440 utterances, 24 actors)",
        "fit_duration_sec": fit_sec,
        "model_sha256": compute_sha256(model_path),
        "scaler_sha256": compute_sha256(scaler_path),
        "exported_timestamp_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
        "benchmark_uar": "76.89%",
        "benchmark_accuracy": "77.22%"
    }
    
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
        
    print(f"Exported model: {model_path} ({os.path.getsize(model_path)/1024:.1f} KB)")
    print(f"Exported scaler: {scaler_path} ({os.path.getsize(scaler_path)/1024:.1f} KB)")
    print(f"Exported metadata: {meta_path}")
    print("=" * 80)

if __name__ == "__main__":
    export_layer5_artifacts()
