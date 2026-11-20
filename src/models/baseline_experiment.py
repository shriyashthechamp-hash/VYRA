#!/usr/bin/env python3
"""
Experiment EXP-01: Classical ML Acoustic Baseline with Speaker-Independent 5-Fold Cross-Validation.
Evaluates Logistic Regression, Support Vector Machine (RBF), and Random Forest
on the 68 extracted acoustic features across 8 emotion categories in RAVDESS.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.features.extract_dataset_features import extract_all_features
from src.evaluation.metrics import compute_classification_metrics

# Acoustic feature column prefix/matching list
NON_FEATURE_COLS = [
    "relative_path", "dataset", "speaker_id", "actor_id", "gender",
    "original_filename", "modality", "vocal_channel", "emotion", "emotion_code",
    "intensity", "statement_code", "statement_text", "repetition", "duration_sec",
    "sample_rate", "channels", "codec", "is_valid", "error_msg", "cv_fold"
]

def run_speaker_independent_baseline(
    features_csv: str = "datasets/processed/ravdess_features.csv",
    output_results_json: str = "experiments/results_exp01.json"
):
    if not os.path.exists(features_csv):
        print(f"Features CSV not found at {features_csv}. Extracting features first...")
        df = extract_all_features(output_csv=features_csv)
    else:
        df = pd.read_csv(features_csv)
        print(f"Loaded existing features from {features_csv} ({df.shape[0]} rows, {df.shape[1]} cols)")
        
    feature_cols = [c for c in df.columns if c not in NON_FEATURE_COLS]
    print(f"Using {len(feature_cols)} acoustic features for modeling.")
    
    classes = sorted(df["emotion"].unique().tolist())
    print(f"Target classes ({len(classes)}): {classes}")
    
    models = {
        "LogisticRegression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42, C=1.0
        ),
        "SVM_RBF": SVC(
            kernel="rbf", class_weight="balanced", random_state=42, C=2.0, gamma="scale"
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=150, max_depth=12, class_weight="balanced", random_state=42, n_jobs=-1
        )
    }
    
    experiment_results = {
        "experiment_id": "EXP-01",
        "description": "Speaker-Independent 5-Fold Cross-Validation on RAVDESS (8 Classes)",
        "num_features": len(feature_cols),
        "classes": classes,
        "models": {}
    }
    
    print("\n" + "=" * 75)
    print("RUNNING 5-FOLD SPEAKER-INDEPENDENT CROSS-VALIDATION")
    print("=" * 75)
    
    for model_name, clf in models.items():
        print(f"\nEvaluating Model: {model_name}...")
        fold_accs, fold_f1s, fold_uars = [], [], []
        all_y_true, all_y_pred = [], []
        
        for fold in range(1, 6):
            train_mask = (df["cv_fold"] != fold)
            test_mask = (df["cv_fold"] == fold)
            
            X_train = df.loc[train_mask, feature_cols].fillna(0.0).values
            y_train = df.loc[train_mask, "emotion"].values
            X_test = df.loc[test_mask, feature_cols].fillna(0.0).values
            y_test = df.loc[test_mask, "emotion"].values
            
            # Standardize features using training fold statistics only (prevents data leakage)
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            clf.fit(X_train_scaled, y_train)
            y_pred = clf.predict(X_test_scaled)
            
            metrics = compute_classification_metrics(y_test, y_pred, class_names=classes)
            fold_accs.append(metrics["accuracy"])
            fold_f1s.append(metrics["macro_f1"])
            fold_uars.append(metrics["uar"])
            
            all_y_true.extend(y_test)
            all_y_pred.extend(y_pred)
            
        aggregate_metrics = compute_classification_metrics(
            np.array(all_y_true), np.array(all_y_pred), class_names=classes
        )
        
        model_summary = {
            "mean_accuracy": round(float(np.mean(fold_accs)), 4),
            "std_accuracy": round(float(np.std(fold_accs)), 4),
            "mean_macro_f1": round(float(np.mean(fold_f1s)), 4),
            "std_macro_f1": round(float(np.std(fold_f1s)), 4),
            "mean_uar": round(float(np.mean(fold_uars)), 4),
            "std_uar": round(float(np.std(fold_uars)), 4),
            "fold_accuracies": fold_accs,
            "fold_macro_f1s": fold_f1s,
            "fold_uars": fold_uars,
            "overall_metrics": aggregate_metrics
        }
        
        experiment_results["models"][model_name] = model_summary
        
        print(f"  Accuracy:  {model_summary['mean_accuracy']:.4f} ± {model_summary['std_accuracy']:.4f}")
        print(f"  Macro F1:  {model_summary['mean_macro_f1']:.4f} ± {model_summary['std_macro_f1']:.4f}")
        print(f"  UAR:       {model_summary['mean_uar']:.4f} ± {model_summary['std_uar']:.4f}")
        
    os.makedirs(os.path.dirname(output_results_json), exist_ok=True)
    with open(output_results_json, "w") as f:
        json.dump(experiment_results, f, indent=2)
    print(f"\nSaved complete baseline experiment results to {output_results_json}")
    
    return experiment_results

if __name__ == "__main__":
    run_speaker_independent_baseline()
