#!/usr/bin/env python3
"""
Experiment EXP-03: Frozen WavLM Base Plus Benchmark against Handcrafted Acoustic Baseline.
Evaluates:
1. Speaker-Independent 5-Fold Cross-Validation (identical folds to EXP-01)
   - Models: Logistic Regression, Linear SVM, RBF SVM
   - Pooling comparison: Mean+Std (1536d) vs Mean-only (768d) vs Std-only (768d)
2. Content-Invariance 2x2 Factorial Matrix (identical partitions to EXP-02-V2)
   - C1 (Within-Spk, Within-Stmt)
   - C2 (Within-Spk, Cross-Stmt)
   - C3 (Cross-Spk, Within-Stmt)
   - C4 (Cross-Spk, Cross-Stmt: True Content Invariance)
3. Model Interpretation & Error Analysis:
   - Detailed Confusion Matrix
   - Per-class Precision, Recall, F1
   - Sad vs Calm and Happy vs Fearful resolution analysis
   - Demographic & Speaker-level accuracy breakdown
"""

import os
import sys
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC, LinearSVC

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.evaluation.metrics import compute_classification_metrics

def run_exp03_benchmark(
    embeddings_dir: str = "datasets/processed/wavlm_embeddings",
    output_results_json: str = "experiments/EXP03_WAVLM_RESULTS.json",
    output_cm_plot: str = "experiments/EXP03_WAVLM_CONFUSION_MATRIX.png"
):
    print("=" * 80)
    print("VYRA — EXP-03: FROZEN WAVLM BASE PLUS BENCHMARK")
    print("=" * 80)
    
    # Load manifest and embeddings
    manifest_csv = os.path.join(embeddings_dir, "embedding_manifest.csv")
    concat_path = os.path.join(embeddings_dir, "concat_embeddings.npy")
    mean_path = os.path.join(embeddings_dir, "mean_embeddings.npy")
    std_path = os.path.join(embeddings_dir, "std_embeddings.npy")
    
    df = pd.read_csv(manifest_csv)
    X_concat = np.load(concat_path)
    X_mean = np.load(mean_path)
    X_std = np.load(std_path)
    
    classes = sorted(df["emotion"].unique().tolist())
    y = df["emotion"].values
    
    print(f"Loaded {len(df)} samples.")
    print(f"X_concat: {X_concat.shape} | X_mean: {X_mean.shape} | X_std: {X_std.shape}")
    print(f"Classes ({len(classes)}): {classes}")
    
    results = {
        "experiment_id": "EXP-03",
        "model_under_test": "microsoft/wavlm-base-plus (Frozen)",
        "handcrafted_baseline_reference": {
            "SVM_RBF_accuracy": 0.4812,
            "SVM_RBF_macro_f1": 0.4621,
            "SVM_RBF_uar": 0.4698,
            "RandomForest_accuracy": 0.4765,
            "LogisticRegression_accuracy": 0.4678
        },
        "pooling_comparison": {},
        "exp01_speaker_independent_cv": {},
        "exp02_content_invariance_matrix": {},
        "demographic_analysis": {},
        "speaker_analysis": {},
        "error_analysis": {}
    }

    # -------------------------------------------------------------
    # 1. Pooling Strategy Comparison on Speaker-Independent 5-Fold CV
    # -------------------------------------------------------------
    print("\n--- 1. POOLING STRATEGY COMPARISON (SVM RBF) ---")
    pooling_candidates = {
        "Concat_Mean_Std_1536d": X_concat,
        "Mean_Only_768d": X_mean,
        "Std_Only_768d": X_std
    }
    
    best_pooling = "Concat_Mean_Std_1536d"
    best_uar = 0.0
    
    for pool_name, X_data in pooling_candidates.items():
        fold_accs, fold_f1s, fold_uars = [], [], []
        for fold in range(1, 6):
            tr_mask = (df["cv_fold"] != fold).values
            te_mask = (df["cv_fold"] == fold).values
            
            sc = StandardScaler()
            X_tr = sc.fit_transform(X_data[tr_mask])
            X_te = sc.transform(X_data[te_mask])
            
            clf = SVC(kernel="rbf", class_weight="balanced", random_state=42, C=2.0)
            clf.fit(X_tr, y[tr_mask])
            pred = clf.predict(X_te)
            
            m = compute_classification_metrics(y[te_mask], pred, class_names=classes)
            fold_accs.append(m["accuracy"])
            fold_f1s.append(m["macro_f1"])
            fold_uars.append(m["uar"])
            
        mean_acc = round(float(np.mean(fold_accs)), 4)
        mean_f1 = round(float(np.mean(fold_f1s)), 4)
        mean_uar = round(float(np.mean(fold_uars)), 4)
        
        results["pooling_comparison"][pool_name] = {
            "mean_accuracy": mean_acc,
            "std_accuracy": round(float(np.std(fold_accs)), 4),
            "mean_macro_f1": mean_f1,
            "std_macro_f1": round(float(np.std(fold_f1s)), 4),
            "mean_uar": mean_uar,
            "std_uar": round(float(np.std(fold_uars)), 4)
        }
        print(f"  {pool_name:25s}: Accuracy = {mean_acc:.4f} | Macro F1 = {mean_f1:.4f} | UAR = {mean_uar:.4f}")
        if mean_uar > best_uar:
            best_uar = mean_uar
            best_pooling = pool_name

    # -------------------------------------------------------------
    # 2. Classifier Comparison on Concat Embeddings (EXP-01 Protocol)
    # -------------------------------------------------------------
    print("\n--- 2. CLASSIFIER BENCHMARK (Exact EXP-01 Protocol, Concat Embeddings) ---")
    classifiers = {
        "LogisticRegression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42, C=1.0),
        "LinearSVM": LinearSVC(class_weight="balanced", random_state=42, C=1.0, max_iter=2000),
        "SVM_RBF": SVC(kernel="rbf", class_weight="balanced", random_state=42, C=2.0)
    }
    
    X_chosen = X_concat
    oof_predictions = {}
    
    for clf_name, clf in classifiers.items():
        fold_accs, fold_f1s, fold_uars = [], [], []
        y_preds = [None] * len(df)
        
        for fold in range(1, 6):
            tr_mask = (df["cv_fold"] != fold).values
            te_mask = (df["cv_fold"] == fold).values
            test_idx = df[te_mask].index
            
            sc = StandardScaler()
            X_tr = sc.fit_transform(X_chosen[tr_mask])
            X_te = sc.transform(X_chosen[te_mask])
            
            clf.fit(X_tr, y[tr_mask])
            pred = clf.predict(X_te)
            
            for idx, p in zip(test_idx, pred):
                y_preds[idx] = p
                
            m = compute_classification_metrics(y[te_mask], pred, class_names=classes)
            fold_accs.append(m["accuracy"])
            fold_f1s.append(m["macro_f1"])
            fold_uars.append(m["uar"])
            
        overall_m = compute_classification_metrics(y, np.array(y_preds), class_names=classes)
        oof_predictions[clf_name] = y_preds
        
        results["exp01_speaker_independent_cv"][clf_name] = {
            "mean_accuracy": round(float(np.mean(fold_accs)), 4),
            "std_accuracy": round(float(np.std(fold_accs)), 4),
            "mean_macro_f1": round(float(np.mean(fold_f1s)), 4),
            "std_macro_f1": round(float(np.std(fold_f1s)), 4),
            "mean_uar": round(float(np.mean(fold_uars)), 4),
            "std_uar": round(float(np.std(fold_uars)), 4),
            "overall_metrics": overall_m
        }
        print(f"  {clf_name:20s}: Accuracy = {results['exp01_speaker_independent_cv'][clf_name]['mean_accuracy']:.4f} ± {results['exp01_speaker_independent_cv'][clf_name]['std_accuracy']:.4f} | UAR = {results['exp01_speaker_independent_cv'][clf_name]['mean_uar']:.4f}")

    # -------------------------------------------------------------
    # 3. Content-Invariance Factorial Matrix (EXP-02-V2 Protocol)
    # -------------------------------------------------------------
    print("\n--- 3. CONTENT-INVARIANCE 2x2 FACTORIAL MATRIX (EXP-02-V2 Protocol) ---")
    actors_A = list(range(1, 13))   # Actors 01 to 12
    actors_B = list(range(13, 25))  # Actors 13 to 24
    
    mask_A = df["actor_id"].isin(actors_A).values
    mask_B = df["actor_id"].isin(actors_B).values
    mask_s1 = df["statement_code"].astype(str).isin(["01", "1"]).values
    mask_s2 = df["statement_code"].astype(str).isin(["02", "2"]).values
    
    def eval_factorial_split(tr_m, te_m, name):
        sc = StandardScaler()
        X_tr = sc.fit_transform(X_chosen[tr_m])
        X_te = sc.transform(X_chosen[te_m])
        
        clf = SVC(kernel="rbf", class_weight="balanced", random_state=42, C=2.0)
        clf.fit(X_tr, y[tr_m])
        pred = clf.predict(X_te)
        m = compute_classification_metrics(y[te_m], pred, class_names=classes)
        return m
        
    # C1: Within-Speaker, Within-Statement (Ceiling)
    m_c1 = eval_factorial_split(mask_A & mask_s1 & (df["repetition"] == 1).values, mask_A & mask_s1 & (df["repetition"] == 2).values, "C1")
    # C2: Within-Speaker, Cross-Statement (Old EXP-02)
    m_c2 = eval_factorial_split(mask_A & mask_s1, mask_A & mask_s2, "C2")
    # C3: Cross-Speaker, Within-Statement
    m_c3 = eval_factorial_split(mask_A & mask_s1, mask_B & mask_s1, "C3")
    # C4: Cross-Speaker, Cross-Statement (True Content Invariance) across all 4 permutations
    m_4a = eval_factorial_split(mask_A & mask_s1, mask_B & mask_s2, "4a")
    m_4b = eval_factorial_split(mask_B & mask_s2, mask_A & mask_s1, "4b")
    m_4c = eval_factorial_split(mask_A & mask_s2, mask_B & mask_s1, "4c")
    m_4d = eval_factorial_split(mask_B & mask_s1, mask_A & mask_s2, "4d")
    
    c4_accs = [m_4a["accuracy"], m_4b["accuracy"], m_4c["accuracy"], m_4d["accuracy"]]
    c4_uars = [m_4a["uar"], m_4b["uar"], m_4c["uar"], m_4d["uar"]]
    c4_f1s = [m_4a["macro_f1"], m_4b["macro_f1"], m_4c["macro_f1"], m_4d["macro_f1"]]
    
    mean_c4_acc = round(float(np.mean(c4_accs)), 4)
    mean_c4_uar = round(float(np.mean(c4_uars)), 4)
    
    # Lexical transfer retention under novel speakers
    wavlm_lexical_retention = round(mean_c4_acc / m_c3["accuracy"], 4) if m_c3["accuracy"] > 0 else 0.0
    
    results["exp02_content_invariance_matrix"] = {
        "C1_within_speaker_within_statement": m_c1,
        "C2_within_speaker_cross_statement": m_c2,
        "C3_cross_speaker_within_statement": m_c3,
        "C4_cross_speaker_cross_statement": {
            "mean_accuracy": mean_c4_acc,
            "std_accuracy": round(float(np.std(c4_accs)), 4),
            "mean_uar": mean_c4_uar,
            "std_uar": round(float(np.std(c4_uars)), 4),
            "mean_macro_f1": round(float(np.mean(c4_f1s)), 4),
            "permutations": [m_4a, m_4b, m_4c, m_4d]
        },
        "wavlm_lexical_retention_ratio": wavlm_lexical_retention,
        "handcrafted_comparison": {
            "handcrafted_C1_acc": 0.6111,
            "handcrafted_C2_acc": 0.6417,
            "handcrafted_C3_acc": 0.4417,
            "handcrafted_C4_acc": 0.4111,
            "handcrafted_retention": 0.9307
        }
    }
    
    print(f"  C1 (Within-Spk, Within-Stmt): Acc = {m_c1['accuracy']:.4f} | UAR = {m_c1['uar']:.4f}")
    print(f"  C2 (Within-Spk, Cross-Stmt):  Acc = {m_c2['accuracy']:.4f} | UAR = {m_c2['uar']:.4f}")
    print(f"  C3 (Cross-Spk, Within-Stmt):  Acc = {m_c3['accuracy']:.4f} | UAR = {m_c3['uar']:.4f}")
    print(f"  C4 (Cross-Spk, Cross-Stmt):   Acc = {mean_c4_acc:.4f} ± {np.std(c4_accs):.4f} | UAR = {mean_c4_uar:.4f}")
    print(f"  WavLM Lexical Transfer Retention: {wavlm_lexical_retention * 100:.2f}% (C4 vs C3)")

    # -------------------------------------------------------------
    # 4. Error Analysis & Specific Affective Distinctions (SVM RBF)
    # -------------------------------------------------------------
    y_pred_svm = np.array(oof_predictions["SVM_RBF"])
    df["pred_SVM_RBF"] = y_pred_svm
    
    # Demographic accuracy
    male_mask = (df["gender"] == "male").values
    female_mask = (df["gender"] == "female").values
    
    male_acc = float((df.loc[male_mask, "emotion"] == df.loc[male_mask, "pred_SVM_RBF"]).mean())
    female_acc = float((df.loc[female_mask, "emotion"] == df.loc[female_mask, "pred_SVM_RBF"]).mean())
    
    results["demographic_analysis"] = {
        "male_accuracy": round(male_acc, 4),
        "female_accuracy": round(female_acc, 4),
        "handcrafted_male_acc": 0.4097,
        "handcrafted_female_acc": 0.5528
    }
    
    # Per-actor accuracy
    per_actor = {}
    for act_id, act_df in df.groupby("actor_id"):
        per_actor[f"actor_{act_id:02d}"] = round(float((act_df["emotion"] == act_df["pred_SVM_RBF"]).mean()), 4)
    results["speaker_analysis"]["per_actor_accuracy"] = per_actor
    
    # Confusion matrix analysis
    svm_cm = np.array(results["exp01_speaker_independent_cv"]["SVM_RBF"]["overall_metrics"]["confusion_matrix"])
    
    sad_idx = classes.index("sad")
    calm_idx = classes.index("calm")
    happy_idx = classes.index("happy")
    fearful_idx = classes.index("fearful")
    
    sad_as_calm = int(svm_cm[sad_idx, calm_idx])
    calm_as_sad = int(svm_cm[calm_idx, sad_idx])
    happy_as_fear = int(svm_cm[happy_idx, fearful_idx])
    fear_as_happy = int(svm_cm[fearful_idx, happy_idx])
    
    results["error_analysis"] = {
        "sad_misclassified_as_calm": sad_as_calm,
        "calm_misclassified_as_sad": calm_as_sad,
        "happy_misclassified_as_fearful": happy_as_fear,
        "fearful_misclassified_as_happy": fear_as_happy,
        "handcrafted_sad_as_calm": 38,
        "handcrafted_calm_as_sad": 30,
        "handcrafted_happy_as_fear": 35,
        "handcrafted_fear_as_happy": 17
    }

    # Save Confusion Matrix Plot
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(svm_cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(svm_cm.shape[1]),
        yticks=np.arange(svm_cm.shape[0]),
        xticklabels=classes, yticklabels=classes,
        title="WavLM Base Plus (Frozen) — EXP-01 Out-of-Fold Confusion Matrix",
        ylabel="True affective state",
        xlabel="Predicted affective state"
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    thresh = svm_cm.max() / 2.0
    for i in range(svm_cm.shape[0]):
        for j in range(svm_cm.shape[1]):
            ax.text(j, i, format(svm_cm[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if svm_cm[i, j] > thresh else "black")
    fig.tight_layout()
    os.makedirs(os.path.dirname(output_cm_plot), exist_ok=True)
    plt.savefig(output_cm_plot, dpi=150)
    plt.close()
    print(f"\nSaved confusion matrix plot to {output_cm_plot}")

    # Save JSON results
    def np_encoder(o):
        if isinstance(o, np.generic):
            return o.item()
        return str(o)
        
    os.makedirs(os.path.dirname(output_results_json), exist_ok=True)
    with open(output_results_json, "w") as f:
        json.dump(results, f, indent=2, default=np_encoder)
    print(f"Saved complete benchmark results to {output_results_json}")

    print("\n" + "=" * 80)
    print("EXP-03 WAVLM BENCHMARK HEADLINE COMPARISON:")
    print("=" * 80)
    wavlm_uar = results["exp01_speaker_independent_cv"]["SVM_RBF"]["mean_uar"]
    wavlm_acc = results["exp01_speaker_independent_cv"]["SVM_RBF"]["mean_accuracy"]
    diff_uar = (wavlm_uar - 0.4698) * 100.0
    diff_acc = (wavlm_acc - 0.4812) * 100.0
    print(f"Handcrafted SVM Baseline:  Accuracy = 48.12% | UAR = 46.98%")
    print(f"WavLM Base Plus SVM (RBF): Accuracy = {wavlm_acc*100:.2f}% | UAR = {wavlm_uar*100:.2f}%")
    print(f"Net Paralinguistic Gain:   UAR: {diff_uar:+.2f} percentage points | Accuracy: {diff_acc:+.2f} percentage points")
    print("-" * 80)
    print(f"Content Invariance (C4):   Handcrafted = 41.11% | WavLM = {mean_c4_acc*100:.2f}%")
    print(f"Demographics (Female/Male): Handcrafted = 55.3% / 41.0% | WavLM = {female_acc*100:.1f}% / {male_acc*100:.1f}%")
    print("=" * 80)
    
    return results

if __name__ == "__main__":
    run_exp03_benchmark()
