#!/usr/bin/env python3
"""
Experiment EXP-02: Matched-Text & Content-Invariance Generalization Experiment.
Validates whether acoustic models generalize across completely different lexical utterances:
- Statement 1: 'Kids are talking by the door' (720 utterances)
- Statement 2: 'Dogs are sitting by the door' (720 utterances)

Evaluates:
1. Cross-Statement Generalization (Train on Statement 1 -> Test on Statement 2)
2. Cross-Statement Generalization (Train on Statement 2 -> Test on Statement 1)
3. Lexical Invariance Ratio (Cross-statement performance vs within-statement performance)
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.evaluation.metrics import compute_classification_metrics
from src.models.baseline_experiment import NON_FEATURE_COLS

def run_matched_text_experiment(
    features_csv: str = "datasets/processed/ravdess_features.csv",
    output_results_json: str = "experiments/results_exp02_content_invariance.json"
):
    df = pd.read_csv(features_csv)
    feature_cols = [c for c in df.columns if c not in NON_FEATURE_COLS]
    classes = sorted(df["emotion"].unique().tolist())
    
    # Statement masks
    mask_stmt1 = df["statement_code"].astype(str).isin(["01", "1"])
    mask_stmt2 = df["statement_code"].astype(str).isin(["02", "2"])
    
    df_stmt1 = df[mask_stmt1].reset_index(drop=True)
    df_stmt2 = df[mask_stmt2].reset_index(drop=True)
    
    print("=" * 75)
    print("VYRA — EXP-02: CONTENT INVARIANCE & MATCHED-TEXT EXPERIMENT")
    print("=" * 75)
    print(f"Statement 1 utterances: {len(df_stmt1)} ('Kids are talking by the door')")
    print(f"Statement 2 utterances: {len(df_stmt2)} ('Dogs are sitting by the door')")
    
    clf = SVC(kernel="rbf", class_weight="balanced", random_state=42, C=2.0)
    
    # -------------------------------------------------------------
    # Condition A: Train on Statement 1 -> Test on Statement 2
    # -------------------------------------------------------------
    X_train_s1 = df_stmt1[feature_cols].fillna(0.0).values
    y_train_s1 = df_stmt1["emotion"].values
    
    X_test_s2 = df_stmt2[feature_cols].fillna(0.0).values
    y_test_s2 = df_stmt2["emotion"].values
    
    scaler_s1 = StandardScaler()
    X_train_s1_scaled = scaler_s1.fit_transform(X_train_s1)
    X_test_s2_scaled = scaler_s1.transform(X_test_s2)
    
    clf.fit(X_train_s1_scaled, y_train_s1)
    pred_s2 = clf.predict(X_test_s2_scaled)
    metrics_s1_to_s2 = compute_classification_metrics(y_test_s2, pred_s2, class_names=classes)
    
    # -------------------------------------------------------------
    # Condition B: Train on Statement 2 -> Test on Statement 1
    # -------------------------------------------------------------
    X_train_s2 = df_stmt2[feature_cols].fillna(0.0).values
    y_train_s2 = df_stmt2["emotion"].values
    
    X_test_s1 = df_stmt1[feature_cols].fillna(0.0).values
    y_test_s1 = df_stmt1["emotion"].values
    
    scaler_s2 = StandardScaler()
    X_train_s2_scaled = scaler_s2.fit_transform(X_train_s2)
    X_test_s1_scaled = scaler_s2.transform(X_test_s1)
    
    clf.fit(X_train_s2_scaled, y_train_s2)
    pred_s1 = clf.predict(X_test_s1_scaled)
    metrics_s2_to_s1 = compute_classification_metrics(y_test_s1, pred_s1, class_names=classes)
    
    # -------------------------------------------------------------
    # Within-Statement 5-Fold Speaker-Independent Baselines
    # -------------------------------------------------------------
    def run_within_statement_cv(sub_df):
        fold_accs, fold_f1s, fold_uars = [], [], []
        for fold in range(1, 6):
            tr_mask = (sub_df["cv_fold"] != fold)
            te_mask = (sub_df["cv_fold"] == fold)
            
            X_tr = sub_df.loc[tr_mask, feature_cols].fillna(0.0).values
            y_tr = sub_df.loc[tr_mask, "emotion"].values
            X_te = sub_df.loc[te_mask, feature_cols].fillna(0.0).values
            y_te = sub_df.loc[te_mask, "emotion"].values
            
            sc = StandardScaler()
            X_tr_sc = sc.fit_transform(X_tr)
            X_te_sc = sc.transform(X_te)
            
            model = SVC(kernel="rbf", class_weight="balanced", random_state=42, C=2.0)
            model.fit(X_tr_sc, y_tr)
            p = model.predict(X_te_sc)
            m = compute_classification_metrics(y_te, p, class_names=classes)
            fold_accs.append(m["accuracy"])
            fold_f1s.append(m["macro_f1"])
            fold_uars.append(m["uar"])
            
        return {
            "mean_acc": round(float(np.mean(fold_accs)), 4),
            "mean_f1": round(float(np.mean(fold_f1s)), 4),
            "mean_uar": round(float(np.mean(fold_uars)), 4)
        }
        
    within_s1 = run_within_statement_cv(df_stmt1)
    within_s2 = run_within_statement_cv(df_stmt2)
    
    # Calculate Lexical Retention Ratios
    avg_cross_acc = (metrics_s1_to_s2["accuracy"] + metrics_s2_to_s1["accuracy"]) / 2.0
    avg_within_acc = (within_s1["mean_acc"] + within_s2["mean_acc"]) / 2.0
    lexical_retention_ratio = round(avg_cross_acc / avg_within_acc, 4) if avg_within_acc > 0 else 0.0
    
    results = {
        "experiment_id": "EXP-02",
        "description": "Cross-Statement Content Invariance on RAVDESS",
        "model": "SVC(rbf, C=2.0)",
        "within_statement_1": within_s1,
        "within_statement_2": within_s2,
        "cross_statement_s1_to_s2": {
            "accuracy": metrics_s1_to_s2["accuracy"],
            "macro_f1": metrics_s1_to_s2["macro_f1"],
            "uar": metrics_s1_to_s2["uar"]
        },
        "cross_statement_s2_to_s1": {
            "accuracy": metrics_s2_to_s1["accuracy"],
            "macro_f1": metrics_s2_to_s1["macro_f1"],
            "uar": metrics_s2_to_s1["uar"]
        },
        "summary": {
            "avg_within_statement_accuracy": round(avg_within_acc, 4),
            "avg_cross_statement_accuracy": round(avg_cross_acc, 4),
            "lexical_retention_ratio": lexical_retention_ratio,
            "interpretation": (
                "A retention ratio near 1.0 indicates strong content-invariance: "
                "the model learns affective acoustic delivery rather than memorizing statement-specific lexical phonetics."
            )
        }
    }
    
    print("\n" + "-" * 50)
    print("RESULTS:")
    print(f"Within-Statement 1 ('Kids...') Accuracy: {within_s1['mean_acc']:.4f} (UAR: {within_s1['mean_uar']:.4f})")
    print(f"Within-Statement 2 ('Dogs...') Accuracy: {within_s2['mean_acc']:.4f} (UAR: {within_s2['mean_uar']:.4f})")
    print(f"Cross-Statement (Train S1 -> Test S2) Accuracy: {metrics_s1_to_s2['accuracy']:.4f} (UAR: {metrics_s1_to_s2['uar']:.4f})")
    print(f"Cross-Statement (Train S2 -> Test S1) Accuracy: {metrics_s2_to_s1['accuracy']:.4f} (UAR: {metrics_s2_to_s1['uar']:.4f})")
    print(f"\nAverage Within-Statement Accuracy: {avg_within_acc:.4f}")
    print(f"Average Cross-Statement Accuracy:  {avg_cross_acc:.4f}")
    print(f"Lexical Invariance Retention Ratio: {lexical_retention_ratio * 100:.2f}%")
    print("-" * 50)
    
    os.makedirs(os.path.dirname(output_results_json), exist_ok=True)
    with open(output_results_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved content invariance experiment results to {output_results_json}")
    
    return results

if __name__ == "__main__":
    run_matched_text_experiment()
