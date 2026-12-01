#!/usr/bin/env python3
"""
Model Exporter for EXP-03 (Frozen WavLM Base Plus + Logistic Regression).

Context:
In EXP-03, 5-fold cross-validation was evaluated in-memory to benchmark
out-of-fold generalization. The fitted fold models and scalers were not
serialized to disk during the evaluation loop.

This script explicitly exports:
1. Production Full Model: Logistic Regression fitted on all 1,440 verified
   pre-computed EXP-03 concatenated embeddings (1536-dim) with StandardScaler.
2. 5-Fold Cross-Validation Models: The exact 5 fold estimators and scalers
   from the audited EXP-01/EXP-03 speaker-independent partitions.
3. Label Mapping & Preprocessing Metadata: JSON configuration specifying
   exact class order, embedding pooling method, input sample rate, and checksums.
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

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

def compute_sha256(filepath: str) -> str:
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()

def export_exp03_artifacts(
    embeddings_dir: str = "datasets/processed/wavlm_embeddings",
    models_dir: str = "models",
    random_state: int = 42,
    C: float = 1.0,
    max_iter: int = 1000
):
    print("=" * 80)
    print("VYRA — EXPORTING EXP-03 MODEL ARTIFACTS FOR DEPLOYMENT")
    print("=" * 80)
    
    os.makedirs(models_dir, exist_ok=True)
    cv_dir = os.path.join(models_dir, "cv_folds")
    os.makedirs(cv_dir, exist_ok=True)
    
    manifest_csv = os.path.join(embeddings_dir, "embedding_manifest.csv")
    concat_path = os.path.join(embeddings_dir, "concat_embeddings.npy")
    
    if not os.path.exists(manifest_csv) or not os.path.exists(concat_path):
        raise FileNotFoundError(f"Missing required embeddings in {embeddings_dir}")
        
    df = pd.read_csv(manifest_csv)
    X_concat = np.load(concat_path)
    
    assert len(df) == 1440, f"Expected 1,440 samples, found {len(df)}"
    assert X_concat.shape == (1440, 1536), f"Expected (1440, 1536), got {X_concat.shape}"
    assert np.all(np.isfinite(X_concat)), "Non-finite values found in embeddings"
    
    classes = sorted(df["emotion"].unique().tolist())
    y = df["emotion"].values
    
    print(f"Loaded {len(df)} samples across {len(classes)} classes.")
    print(f"Classes: {classes}")
    
    # -------------------------------------------------------------
    # 1. Fit & Export Production Full Model (all 1,440 samples)
    # -------------------------------------------------------------
    print("\n--- Fitting Full Production Scaler and Logistic Regression ---")
    start_fit = time.time()
    
    scaler_full = StandardScaler()
    X_scaled = scaler_full.fit_transform(X_concat)
    
    clf_full = LogisticRegression(
        C=C,
        class_weight="balanced",
        random_state=random_state,
        max_iter=max_iter,
        solver="lbfgs"
    )
    clf_full.fit(X_scaled, y)
    fit_duration = round(time.time() - start_fit, 3)
    print(f"Fitted in {fit_duration}s. Converged in {clf_full.n_iter_[0]} iterations.")
    
    # Save artifacts
    prod_model_path = os.path.join(models_dir, "wavlm_logreg_exp03.joblib")
    prod_scaler_path = os.path.join(models_dir, "wavlm_scaler_exp03.joblib")
    
    joblib.dump(clf_full, prod_model_path)
    joblib.dump(scaler_full, prod_scaler_path)
    print(f"Saved production classifier to {prod_model_path}")
    print(f"Saved production scaler to {prod_scaler_path}")
    
    # -------------------------------------------------------------
    # 2. Fit & Export 5-Fold Cross-Validation Models
    # -------------------------------------------------------------
    print("\n--- Fitting & Exporting 5 Cross-Validation Fold Models ---")
    fold_checksums = {}
    for fold in range(1, 6):
        tr_mask = (df["cv_fold"] != fold).values
        te_mask = (df["cv_fold"] == fold).values
        
        sc_fold = StandardScaler()
        X_tr = sc_fold.fit_transform(X_concat[tr_mask])
        
        clf_fold = LogisticRegression(
            C=C,
            class_weight="balanced",
            random_state=random_state,
            max_iter=max_iter,
            solver="lbfgs"
        )
        clf_fold.fit(X_tr, y[tr_mask])
        
        fold_model_file = os.path.join(cv_dir, f"wavlm_logreg_fold_{fold}.joblib")
        fold_scaler_file = os.path.join(cv_dir, f"wavlm_scaler_fold_{fold}.joblib")
        
        joblib.dump(clf_fold, fold_model_file)
        joblib.dump(sc_fold, fold_scaler_file)
        fold_checksums[f"fold_{fold}"] = {
            "model_sha256": compute_sha256(fold_model_file),
            "scaler_sha256": compute_sha256(fold_scaler_file),
            "train_samples": int(tr_mask.sum()),
            "held_out_samples": int(te_mask.sum())
        }
    print("Saved 5 CV fold estimators and scalers.")
    
    # -------------------------------------------------------------
    # 3. Export Label Mapping and Metadata
    # -------------------------------------------------------------
    label_mapping = {
        "classes": classes,
        "class_to_idx": {c: i for i, c in enumerate(classes)},
        "idx_to_class": {i: c for i, c in enumerate(classes)},
        "num_classes": len(classes)
    }
    label_path = os.path.join(models_dir, "label_mapping.json")
    with open(label_path, "w") as f:
        json.dump(label_mapping, f, indent=2)
    print(f"Saved label mapping to {label_path}")
    
    metadata = {
        "model_name": "wavlm_logreg_exp03",
        "description": "Production affective state classifier using frozen WavLM Base Plus embeddings",
        "export_timestamp_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
        "base_ssl_model": "microsoft/wavlm-base-plus",
        "base_ssl_parameters": 94700000,
        "target_sample_rate_hz": 16000,
        "embedding_pooling": "concat_mean_std",
        "embedding_dimension": 1536,
        "classifier_type": "sklearn.linear_model.LogisticRegression",
        "hyperparameters": {
            "C": C,
            "class_weight": "balanced",
            "random_state": random_state,
            "max_iter": max_iter,
            "solver": "lbfgs"
        },
        "scaler_type": "sklearn.preprocessing.StandardScaler",
        "target_classes": classes,
        "training_dataset": "RAVDESS Speech (Audio_Speech_Actors_01-24)",
        "training_samples_count": len(df),
        "validation_benchmark_exp03": {
            "cv_scheme": "5-fold speaker-independent",
            "mean_accuracy": 0.6560,
            "std_accuracy": 0.0301,
            "mean_macro_f1": 0.6480,
            "mean_uar": 0.6574,
            "handcrafted_baseline_uar": 0.4698,
            "net_uar_gain": "+18.76 percentage points"
        },
        "artifacts": {
            "classifier_joblib": {
                "filename": os.path.basename(prod_model_path),
                "sha256": compute_sha256(prod_model_path)
            },
            "scaler_joblib": {
                "filename": os.path.basename(prod_scaler_path),
                "sha256": compute_sha256(prod_scaler_path)
            },
            "label_mapping_json": {
                "filename": os.path.basename(label_path),
                "sha256": compute_sha256(label_path)
            }
        },
        "cv_fold_artifacts": fold_checksums
    }
    
    metadata_path = os.path.join(models_dir, "model_metadata.json")
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved deployment metadata to {metadata_path}")
    
    # -------------------------------------------------------------
    # 4. Verification Check
    # -------------------------------------------------------------
    print("\n--- Verifying Serialized Artifacts ---")
    loaded_clf = joblib.load(prod_model_path)
    loaded_scaler = joblib.load(prod_scaler_path)
    
    dummy_input = np.ones((1, 1536), dtype=np.float32)
    scaled_dummy = loaded_scaler.transform(dummy_input)
    dummy_pred = loaded_clf.predict(scaled_dummy)[0]
    dummy_proba = loaded_clf.predict_proba(scaled_dummy)[0]
    
    assert dummy_pred in classes, f"Unexpected class {dummy_pred}"
    assert np.isclose(np.sum(dummy_proba), 1.0), "Probabilities do not sum to 1.0"
    print(f"Verification test passed! Dummy vector predicted: '{dummy_pred}', proba sum: {np.sum(dummy_proba):.4f}")
    print("=" * 80)
    print("ALL EXP-03 PRODUCTION ARTIFACTS EXPORTED AND VERIFIED.")
    print("=" * 80)

if __name__ == "__main__":
    export_exp03_artifacts()
