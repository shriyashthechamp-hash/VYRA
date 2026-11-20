#!/usr/bin/env python3
"""
Experiment EXP-02-V2: Strict Speaker-Disjoint and Lexically-Disjoint Content-Invariance Experiment.

Addresses the critical flaw in EXP-01/EXP-02:
In the original EXP-02, training on Statement 1 and testing on Statement 2 preserved speaker identity
across statements (all 24 actors appeared in both sets), introducing speaker identity leakage.

EXP-02-V2 enforces complete speaker-disjoint and sentence-disjoint partitioning:
- Partition A: Actors 01-12 (6 Male, 6 Female)
- Partition B: Actors 13-24 (6 Male, 6 Female)
Zero speaker overlap: Partition A ∩ Partition B = ∅

Evaluates a 2x2 Factorial Matrix:
1. Within-Speaker, Within-Statement (Ceiling: Repetition 1 -> Repetition 2)
2. Within-Speaker, Cross-Statement (The original EXP-02 setup: evaluates lexical shift with speaker leakage)
3. Cross-Speaker, Within-Statement (Evaluates speaker shift with lexical match)
4. Cross-Speaker, Cross-Statement (EXP-02-V2 True Content Invariance: zero speaker overlap, zero lexical overlap)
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

from src.models.baseline_experiment import NON_FEATURE_COLS
from src.evaluation.metrics import compute_classification_metrics

def run_speaker_disjoint_experiment(
    features_csv: str = "datasets/processed/ravdess_features.csv",
    output_results_json: str = "experiments/EXP02_V2_RESULTS.json"
):
    df = pd.read_csv(features_csv)
    feature_cols = [c for c in df.columns if c not in NON_FEATURE_COLS]
    classes = sorted(df["emotion"].unique().tolist())
    
    # -------------------------------------------------------------
    # Define Speaker Disjoint Partitions
    # -------------------------------------------------------------
    actors_A = list(range(1, 13))   # Actors 01 to 12 (6 Male: 1,3,5,7,9,11; 6 Female: 2,4,6,8,10,12)
    actors_B = list(range(13, 25))  # Actors 13 to 24 (6 Male: 13,15,17,19,21,23; 6 Female: 14,16,18,20,22,24)
    
    mask_A = df["actor_id"].isin(actors_A)
    mask_B = df["actor_id"].isin(actors_B)
    
    mask_s1 = df["statement_code"].astype(str).isin(["01", "1"])
    mask_s2 = df["statement_code"].astype(str).isin(["02", "2"])
    
    print("=" * 80)
    print("VYRA — EXP-02-V2: SPEAKER-DISJOINT & LEXICALLY-DISJOINT CONTENT INVARIANCE")
    print("=" * 80)
    print(f"Partition A (12 actors, 6M/6F): {actors_A} -> Total {mask_A.sum()} samples")
    print(f"Partition B (12 actors, 6M/6F): {actors_B} -> Total {mask_B.sum()} samples")
    print(f"Statement 1 ('Kids...'): {mask_s1.sum()} samples | Statement 2 ('Dogs...'): {mask_s2.sum()} samples")
    print(f"Intersection of Speaker Partitions: {set(actors_A).intersection(set(actors_B))}")
    
    def evaluate_split(train_mask, test_mask, description):
        X_train = df.loc[train_mask, feature_cols].fillna(0.0).values
        y_train = df.loc[train_mask, "emotion"].values
        X_test = df.loc[test_mask, feature_cols].fillna(0.0).values
        y_test = df.loc[test_mask, "emotion"].values
        
        # Scaling strictly on train partition
        scaler = StandardScaler()
        X_train_sc = scaler.fit_transform(X_train)
        X_test_sc = scaler.transform(X_test)
        
        # Models
        clf_svm = SVC(kernel="rbf", class_weight="balanced", random_state=42, C=2.0)
        clf_svm.fit(X_train_sc, y_train)
        pred_svm = clf_svm.predict(X_test_sc)
        metrics_svm = compute_classification_metrics(y_test, pred_svm, class_names=classes)
        
        clf_rf = RandomForestClassifier(n_estimators=150, max_depth=12, class_weight="balanced", random_state=42, n_jobs=-1)
        clf_rf.fit(X_train_sc, y_train)
        pred_rf = clf_rf.predict(X_test_sc)
        metrics_rf = compute_classification_metrics(y_test, pred_rf, class_names=classes)
        
        return {
            "description": description,
            "train_samples": int(train_mask.sum()),
            "test_samples": int(test_mask.sum()),
            "svm": {
                "accuracy": metrics_svm["accuracy"],
                "macro_f1": metrics_svm["macro_f1"],
                "uar": metrics_svm["uar"],
                "per_class": metrics_svm["per_class"]
            },
            "random_forest": {
                "accuracy": metrics_rf["accuracy"],
                "macro_f1": metrics_rf["macro_f1"],
                "uar": metrics_rf["uar"]
            }
        }

    results = {
        "experiment_id": "EXP-02-V2",
        "description": "2x2 Factorial Matrix: Speaker Shift vs Lexical Shift",
        "speaker_partitions": {
            "group_A": {"actors": actors_A, "count": len(actors_A), "gender": "6M/6F"},
            "group_B": {"actors": actors_B, "count": len(actors_B), "gender": "6M/6F"}
        },
        "conditions": {}
    }

    # -------------------------------------------------------------
    # Condition 1: Within-Speaker, Within-Statement (Ceiling)
    # Train Repetition 1 -> Test Repetition 2 (same speakers, same sentence)
    # -------------------------------------------------------------
    mask_c1_tr = mask_A & mask_s1 & (df["repetition"] == 1)
    mask_c1_te = mask_A & mask_s1 & (df["repetition"] == 2)
    res_c1 = evaluate_split(mask_c1_tr, mask_c1_te, "Within-Speaker, Within-Statement (Group A, S1: Rep 1 -> Rep 2)")
    results["conditions"]["C1_within_speaker_within_statement"] = res_c1

    # -------------------------------------------------------------
    # Condition 2: Within-Speaker, Cross-Statement (Original EXP-02 Setup)
    # Train Group A on S1 -> Test Group A on S2 (same speakers, different sentence)
    # -------------------------------------------------------------
    mask_c2_tr = mask_A & mask_s1
    mask_c2_te = mask_A & mask_s2
    res_c2 = evaluate_split(mask_c2_tr, mask_c2_te, "Within-Speaker, Cross-Statement (Group A: S1 'Kids' -> S2 'Dogs')")
    results["conditions"]["C2_within_speaker_cross_statement"] = res_c2

    # -------------------------------------------------------------
    # Condition 3: Cross-Speaker, Within-Statement
    # Train Group A on S1 -> Test Group B on S1 (novel speakers, same sentence)
    # -------------------------------------------------------------
    mask_c3_tr = mask_A & mask_s1
    mask_c3_te = mask_B & mask_s1
    res_c3 = evaluate_split(mask_c3_tr, mask_c3_te, "Cross-Speaker, Within-Statement (Group A -> Group B on S1 'Kids')")
    results["conditions"]["C3_cross_speaker_within_statement"] = res_c3

    # -------------------------------------------------------------
    # Condition 4: Cross-Speaker, Cross-Statement (EXP-02-V2 True Content Invariance)
    # Zero speaker overlap AND zero sentence overlap!
    # Test all 4 permutations across partitions A/B and statements S1/S2:
    # 4a: Train Group A on S1 -> Test Group B on S2
    # 4b: Train Group B on S2 -> Test Group A on S1
    # 4c: Train Group A on S2 -> Test Group B on S1
    # 4d: Train Group B on S1 -> Test Group A on S2
    # -------------------------------------------------------------
    res_4a = evaluate_split(mask_A & mask_s1, mask_B & mask_s2, "Train A(S1 'Kids') -> Test B(S2 'Dogs')")
    res_4b = evaluate_split(mask_B & mask_s2, mask_A & mask_s1, "Train B(S2 'Dogs') -> Test A(S1 'Kids')")
    res_4c = evaluate_split(mask_A & mask_s2, mask_B & mask_s1, "Train A(S2 'Dogs') -> Test B(S1 'Kids')")
    res_4d = evaluate_split(mask_B & mask_s1, mask_A & mask_s2, "Train B(S1 'Kids') -> Test A(S2 'Dogs')")
    
    c4_accs_svm = [res_4a["svm"]["accuracy"], res_4b["svm"]["accuracy"], res_4c["svm"]["accuracy"], res_4d["svm"]["accuracy"]]
    c4_uars_svm = [res_4a["svm"]["uar"], res_4b["svm"]["uar"], res_4c["svm"]["uar"], res_4d["svm"]["uar"]]
    c4_f1s_svm = [res_4a["svm"]["macro_f1"], res_4b["svm"]["macro_f1"], res_4c["svm"]["macro_f1"], res_4d["svm"]["macro_f1"]]
    
    results["conditions"]["C4_cross_speaker_cross_statement_V2"] = {
        "description": "True Content Invariance (Disjoint Speakers AND Disjoint Sentences)",
        "permutations": {
            "4a_A_S1_to_B_S2": res_4a,
            "4b_B_S2_to_A_S1": res_4b,
            "4c_A_S2_to_B_S1": res_4c,
            "4d_B_S1_to_A_S2": res_4d
        },
        "aggregate_svm": {
            "mean_accuracy": round(float(np.mean(c4_accs_svm)), 4),
            "std_accuracy": round(float(np.std(c4_accs_svm)), 4),
            "mean_uar": round(float(np.mean(c4_uars_svm)), 4),
            "std_uar": round(float(np.std(c4_uars_svm)), 4),
            "mean_macro_f1": round(float(np.mean(c4_f1s_svm)), 4),
            "std_macro_f1": round(float(np.std(c4_f1s_svm)), 4)
        }
    }
    
    # -------------------------------------------------------------
    # Scientific Comparison & Degradation Analysis
    # -------------------------------------------------------------
    # Compare Condition 3 (Cross-speaker, within-statement) vs Condition 4 (Cross-speaker, cross-statement)
    # The true lexical shift impact under speaker-independence!
    c3_acc = res_c3["svm"]["accuracy"]
    c4_mean_acc = results["conditions"]["C4_cross_speaker_cross_statement_V2"]["aggregate_svm"]["mean_accuracy"]
    c1_acc = res_c1["svm"]["accuracy"]
    c2_acc = res_c2["svm"]["accuracy"]
    
    # True Lexical Transfer Efficiency under novel speakers:
    true_lexical_transfer_ratio = round(c4_mean_acc / c3_acc, 4) if c3_acc > 0 else 0.0
    
    results["analysis"] = {
        "C1_within_speaker_within_statement_acc": c1_acc,
        "C2_within_speaker_cross_statement_acc": c2_acc,
        "C3_cross_speaker_within_statement_acc": c3_acc,
        "C4_cross_speaker_cross_statement_acc_mean": c4_mean_acc,
        "true_lexical_transfer_ratio": true_lexical_transfer_ratio,
        "original_exp02_flaw_explanation": (
            "The original EXP-02 lexical retention ratio of 131.48% was a flawed comparison: "
            "it compared a within-speaker cross-statement test (where the model memorized the 24 actors' individual vocal timbres) "
            "against a 5-fold cross-validation setup where test speakers were held out. "
            "In EXP-02-V2, comparing Condition 4 (novel speakers + novel words) against Condition 3 (novel speakers + same words) "
            "isolates the true lexical transfer effect without speaker leakage."
        )
    }
    
    def np_encoder(object):
        if isinstance(object, np.generic):
            return object.item()
        return str(object)

    with open(output_results_json, "w") as f:
        json.dump(results, f, indent=2, default=np_encoder)
    print(f"\nSaved complete EXP-02-V2 results to {output_results_json}")
    
    print("\n" + "=" * 80)
    print("EXP-02-V2 FACTORIAL RESULTS SUMMARY (SVM RBF):")
    print("=" * 80)
    print(f"1. Within-Speaker, Within-Statement (Ceiling):       Acc = {c1_acc:.4f} | UAR = {res_c1['svm']['uar']:.4f}")
    print(f"2. Within-Speaker, Cross-Statement (EXP-02 Setup):   Acc = {c2_acc:.4f} | UAR = {res_c2['svm']['uar']:.4f}")
    print(f"3. Cross-Speaker, Within-Statement (Pure Spk Shift): Acc = {c3_acc:.4f} | UAR = {res_c3['svm']['uar']:.4f}")
    print(f"4. Cross-Speaker, Cross-Statement (EXP-02-V2 True):  Acc = {c4_mean_acc:.4f} ± {results['conditions']['C4_cross_speaker_cross_statement_V2']['aggregate_svm']['std_accuracy']:.4f} | UAR = {results['conditions']['C4_cross_speaker_cross_statement_V2']['aggregate_svm']['mean_uar']:.4f}")
    print("-" * 80)
    print(f"True Lexical Transfer Retention: {true_lexical_transfer_ratio * 100:.2f}% (C4 vs C3)")
    print("=" * 80)
    
    return results

if __name__ == "__main__":
    run_speaker_disjoint_experiment()
