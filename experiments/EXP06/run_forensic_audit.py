#!/usr/bin/env python3
"""
VYRA EXP-06A: Forensic Validation Audit Engine.

Executes a forensic reconstruction of EXP-05 results:
1. Verifies dataset, actor, and fold partitions across outer and inner CV splits.
2. Re-runs and verifies nested cross-validation layer selection without leakage.
3. Recovers utterance-level paired predictions across all key models.
4. Performs cluster-bootstrap and paired non-parametric statistical tests (resampling by actor).
5. Audits reported confusion counts and computes exact per-class metrics.
6. Exports validation_protocol.json, paired_predictions.csv, and fold_metrics.csv.
"""

import os
import sys
import json
import time
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from typing import Dict, Any, List, Tuple

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.evaluation.metrics import compute_classification_metrics

def run_forensic_audit():
    print("=" * 80)
    print("VYRA EXP-06A — FORENSIC VALIDATION AUDIT ENGINE")
    print("=" * 80)
    
    manifest_path = "datasets/metadata/ravdess_manifest.csv"
    layerwise_dir = "datasets/processed/wavlm_layerwise"
    out_dir = "experiments/EXP06"
    os.makedirs(out_dir, exist_ok=True)
    
    df = pd.read_csv(manifest_path)
    N = len(df)
    classes = sorted(df["emotion"].unique().tolist())
    y = df["emotion"].values
    actors = sorted(df["actor_id"].unique().tolist())
    
    print(f"Total utterances: {N}")
    print(f"Total actors: {len(actors)} ({actors})")
    print(f"Classes ({len(classes)}): {classes}")
    
    # -------------------------------------------------------------------------
    # 1. Reconstruct Validation Protocol & Leakage Check
    # -------------------------------------------------------------------------
    print("\n--- 1. Reconstructing Validation Protocol & Verifying Partition Integrity ---")
    
    validation_protocol = {
        "dataset": "RAVDESS Speech (Audio_Speech_Actors_01-24)",
        "total_utterances": N,
        "total_actors": len(actors),
        "target_classes": classes,
        "outer_cv_scheme": "5-fold speaker-independent cross-validation",
        "inner_cv_scheme": "4-fold grouped speaker-independent cross-validation (training folds only)",
        "classifier": {
            "type": "sklearn.linear_model.LogisticRegression",
            "hyperparameters": {
                "C": 1.0,
                "class_weight": "balanced",
                "random_state": 42,
                "max_iter": 1000,
                "solver": "lbfgs"
            }
        },
        "preprocessing": {
            "scaler": "StandardScaler",
            "fit_scope": "strictly training partition only",
            "transform_scope": "inner validation / outer test partition"
        },
        "outer_folds": {}
    }
    
    outer_actors_by_fold = {}
    for fold in range(1, 6):
        fold_actors = sorted(df[df["cv_fold"] == fold]["actor_id"].unique().tolist())
        outer_actors_by_fold[fold] = fold_actors
        
    # Check zero actor overlap across outer folds
    for i in range(1, 6):
        for j in range(i + 1, 6):
            overlap = set(outer_actors_by_fold[i]).intersection(set(outer_actors_by_fold[j]))
            assert len(overlap) == 0, f"LEAKAGE DETECTED between Fold {i} and Fold {j}: {overlap}"
            
    print("VERIFIED: Zero actor leakage across outer folds.")
    
    for outer_fold in range(1, 6):
        te_mask = (df["cv_fold"] == outer_fold).values
        tr_mask = (df["cv_fold"] != outer_fold).values
        
        te_actors = outer_actors_by_fold[outer_fold]
        tr_actors = sorted(df[tr_mask]["actor_id"].unique().tolist())
        
        inner_splits = {}
        inner_folds = [f for f in range(1, 6) if f != outer_fold]
        
        for inner_val_fold in inner_folds:
            in_val_actors = outer_actors_by_fold[inner_val_fold]
            in_tr_actors = [a for a in tr_actors if a not in in_val_actors]
            
            # Verify inner val does not touch outer test
            assert len(set(in_val_actors).intersection(set(te_actors))) == 0, "Inner val leaked outer test actors!"
            assert len(set(in_tr_actors).intersection(set(te_actors))) == 0, "Inner train leaked outer test actors!"
            
            inner_splits[f"inner_val_fold_{inner_val_fold}"] = {
                "inner_train_actor_ids": in_tr_actors,
                "inner_train_samples": int((df["cv_fold"].isin([f for f in inner_folds if f != inner_val_fold])).sum()),
                "inner_val_actor_ids": in_val_actors,
                "inner_val_samples": int((df["cv_fold"] == inner_val_fold).sum())
            }
            
        validation_protocol["outer_folds"][f"outer_fold_{outer_fold}"] = {
            "outer_fold_index": outer_fold,
            "test_actor_ids": te_actors,
            "test_samples": int(te_mask.sum()),
            "train_actor_ids": tr_actors,
            "train_samples": int(tr_mask.sum()),
            "inner_validation_splits": inner_splits
        }
        
    with open(os.path.join(out_dir, "validation_protocol.json"), "w") as f:
        json.dump(validation_protocol, f, indent=2)
    print("Saved validation protocol to experiments/EXP06/validation_protocol.json")

    # -------------------------------------------------------------------------
    # 2. Re-run and Forensic Verification of Nested CV Layer Selection
    # -------------------------------------------------------------------------
    print("\n--- 2. Auditing Nested CV Layer Selection Protocol ---")
    
    # Load all layer concat arrays
    layer_concats = {l: np.load(os.path.join(layerwise_dir, f"layer_{l}_concat.npy")) for l in range(13)}
    
    nested_preds = [None] * N
    selected_layers_verified = []
    inner_cv_scores_all = {}
    
    for outer_fold in range(1, 6):
        outer_tr_mask = (df["cv_fold"] != outer_fold).values
        outer_te_mask = (df["cv_fold"] == outer_fold).values
        outer_te_idx = df[outer_te_mask].index
        
        inner_folds = [f for f in range(1, 6) if f != outer_fold]
        inner_layer_uars = {}
        
        for l in range(13):
            X_l = layer_concats[l]
            inner_uars = []
            for inner_val_fold in inner_folds:
                in_tr_mask = (df["cv_fold"].isin([f for f in inner_folds if f != inner_val_fold])).values
                in_val_mask = (df["cv_fold"] == inner_val_fold).values
                
                sc_in = StandardScaler()
                X_in_tr = sc_in.fit_transform(X_l[in_tr_mask])
                X_in_val = sc_in.transform(X_l[in_val_mask])
                
                clf_in = LogisticRegression(C=1.0, class_weight="balanced", random_state=42, max_iter=1000)
                clf_in.fit(X_in_tr, y[in_tr_mask])
                pred_in = clf_in.predict(X_in_val)
                inner_uars.append(compute_classification_metrics(y[in_val_mask], pred_in, class_names=classes)["uar"])
            inner_layer_uars[l] = float(np.mean(inner_uars))
            
        best_l = max(inner_layer_uars, key=inner_layer_uars.get)
        selected_layers_verified.append(best_l)
        inner_cv_scores_all[f"outer_fold_{outer_fold}"] = {l: round(inner_layer_uars[l], 4) for l in range(13)}
        
        # Fit on outer train with best_l and evaluate on outer test
        X_best = layer_concats[best_l]
        sc_out = StandardScaler()
        X_out_tr = sc_out.fit_transform(X_best[outer_tr_mask])
        X_out_te = sc_out.transform(X_best[outer_te_mask])
        
        clf_out = LogisticRegression(C=1.0, class_weight="balanced", random_state=42, max_iter=1000)
        clf_out.fit(X_out_tr, y[outer_tr_mask])
        pred_out = clf_out.predict(X_out_te)
        
        for idx, p in zip(outer_te_idx, pred_out):
            nested_preds[idx] = p
            
        print(f"  Outer Fold {outer_fold}: Selected Layer {best_l} | Inner CV UAR = {inner_layer_uars[best_l]*100:.2f}% | Outer Test UAR = {compute_classification_metrics(y[outer_te_mask], pred_out, class_names=classes)['uar']*100:.2f}%")
        
    nested_m = compute_classification_metrics(y, np.array(nested_preds), class_names=classes)
    print(f"\nReproduced Nested CV Metrics:")
    print(f"  Accuracy: {nested_m['accuracy']*100:.2f}% (EXP-05 reported: 76.32%)")
    print(f"  UAR:      {nested_m['uar']*100:.2f}% (EXP-05 reported: 76.43%)")
    print(f"  Macro F1: {nested_m['macro_f1']*100:.2f}% (EXP-05 reported: 75.78%)")
    print(f"  Selected Layers across outer folds: {selected_layers_verified} (EXP-05 reported: [5, 6, 6, 5, 6])")
    
    assert selected_layers_verified == [5, 6, 6, 5, 6], "Selected layers mismatch with EXP-05!"
    assert abs(nested_m["uar"] - 0.7643) < 1e-4, "Nested UAR mismatch with EXP-05!"

    # -------------------------------------------------------------------------
    # 3. Recover Paired Predictions Across Key Models
    # -------------------------------------------------------------------------
    print("\n--- 3. Recovering Utterance-Level Paired Predictions Across Models ---")
    
    # Models to recover out-of-fold predictions for:
    # 1. Final Layer 12 Concat (1536d) - EXP-03 / EXP-04 baseline
    # 2. Layer 5 Concat (1536d) - Peak intermediate layer
    # 3. Layer 6 Mean (768d) - Peak mean layer
    # 4. Layer 6 Concat (1536d)
    # 5. Layer 6 K=1 (Global Mean, 768d)
    # 6. Layer 6 K=2 (1536d)
    # 7. Layer 6 K=3 (2304d)
    # 8. Layer 6 K=4 (3072d)
    # 9. Nested CV Model
    
    def get_oof_predictions(X_features: np.ndarray) -> Tuple[np.ndarray, List[float], List[float], List[float]]:
        oof_preds = [None] * N
        f_accs, f_f1s, f_uars = [], [], []
        for f in range(1, 6):
            tr = (df["cv_fold"] != f).values
            te = (df["cv_fold"] == f).values
            te_idx = df[te].index
            
            sc = StandardScaler()
            X_tr = sc.fit_transform(X_features[tr])
            X_te = sc.transform(X_features[te])
            
            clf = LogisticRegression(C=1.0, class_weight="balanced", random_state=42, max_iter=1000)
            clf.fit(X_tr, y[tr])
            pred = clf.predict(X_te)
            
            for idx, p in zip(te_idx, pred):
                oof_preds[idx] = p
                
            m = compute_classification_metrics(y[te], pred, class_names=classes)
            f_accs.append(m["accuracy"])
            f_f1s.append(m["macro_f1"])
            f_uars.append(m["uar"])
            
        return np.array(oof_preds), f_accs, f_f1s, f_uars

    models_eval = {
        "Layer_12_Concat_1536d": np.load(os.path.join(layerwise_dir, "layer_12_concat.npy")),
        "Layer_05_Concat_1536d": np.load(os.path.join(layerwise_dir, "layer_5_concat.npy")),
        "Layer_06_Mean_768d": np.load(os.path.join(layerwise_dir, "layer_6_mean.npy")),
        "Layer_06_Concat_1536d": np.load(os.path.join(layerwise_dir, "layer_6_concat.npy")),
        "Layer_06_K1_GlobalMean_768d": np.load(os.path.join(layerwise_dir, "layer_6_mean.npy")),
        "Layer_06_K2_Segments_1536d": np.load(os.path.join(layerwise_dir, "layer_6_seg2.npy")),
        "Layer_06_K3_Segments_2304d": np.load(os.path.join(layerwise_dir, "layer_6_seg3.npy")),
        "Layer_06_K4_Segments_3072d": np.load(os.path.join(layerwise_dir, "layer_6_seg4.npy")),
    }
    
    paired_df = df[["original_filename", "actor_id", "gender", "statement_code", "repetition", "emotion", "cv_fold"]].copy()
    paired_df = paired_df.rename(columns={"emotion": "true_emotion"})
    
    fold_metrics_records = []
    
    for m_name, X_feat in models_eval.items():
        preds, f_accs, f_f1s, f_uars = get_oof_predictions(X_feat)
        paired_df[f"pred_{m_name}"] = preds
        
        overall = compute_classification_metrics(y, preds, class_names=classes)
        fold_metrics_records.append({
            "model": m_name,
            "overall_accuracy": round(overall["accuracy"], 4),
            "overall_macro_f1": round(overall["macro_f1"], 4),
            "overall_uar": round(overall["uar"], 4),
            "mean_fold_accuracy": round(float(np.mean(f_accs)), 4),
            "std_fold_accuracy": round(float(np.std(f_accs)), 4),
            "mean_fold_uar": round(float(np.mean(f_uars)), 4),
            "std_fold_uar": round(float(np.std(f_uars)), 4),
            "fold_1_uar": round(f_uars[0], 4),
            "fold_2_uar": round(f_uars[1], 4),
            "fold_3_uar": round(f_uars[2], 4),
            "fold_4_uar": round(f_uars[3], 4),
            "fold_5_uar": round(f_uars[4], 4)
        })
        
    paired_df["pred_Nested_CV_LayerSelect"] = nested_preds
    
    # Compute nested fold metrics
    nested_f_uars, nested_f_accs, nested_f_f1s = [], [], []
    for f in range(1, 6):
        te = (df["cv_fold"] == f).values
        m = compute_classification_metrics(y[te], np.array(nested_preds)[te], class_names=classes)
        nested_f_uars.append(m["uar"])
        nested_f_accs.append(m["accuracy"])
        nested_f_f1s.append(m["macro_f1"])
        
    fold_metrics_records.append({
        "model": "Nested_CV_LayerSelect",
        "overall_accuracy": round(nested_m["accuracy"], 4),
        "overall_macro_f1": round(nested_m["macro_f1"], 4),
        "overall_uar": round(nested_m["uar"], 4),
        "mean_fold_accuracy": round(float(np.mean(nested_f_accs)), 4),
        "std_fold_accuracy": round(float(np.std(nested_f_accs)), 4),
        "mean_fold_uar": round(float(np.mean(nested_f_uars)), 4),
        "std_fold_uar": round(float(np.std(nested_f_uars)), 4),
        "fold_1_uar": round(nested_f_uars[0], 4),
        "fold_2_uar": round(nested_f_uars[1], 4),
        "fold_3_uar": round(nested_f_uars[2], 4),
        "fold_4_uar": round(nested_f_uars[3], 4),
        "fold_5_uar": round(nested_f_uars[4], 4)
    })
    
    df_fold_metrics = pd.DataFrame(fold_metrics_records)
    df_fold_metrics.to_csv(os.path.join(out_dir, "fold_metrics.csv"), index=False)
    paired_df.to_csv(os.path.join(out_dir, "paired_predictions.csv"), index=False)
    print("Saved fold metrics to experiments/EXP06/fold_metrics.csv")
    print("Saved paired predictions to experiments/EXP06/paired_predictions.csv")

    # -------------------------------------------------------------------------
    # 4. Statistical Analysis: Layer 6 Global Mean vs Layer 6 K=4
    # -------------------------------------------------------------------------
    print("\n--- 4. Rigorous Statistical Analysis: Layer 6 Global Mean vs Layer 6 K=4 ---")
    
    pred_k1 = paired_df["pred_Layer_06_K1_GlobalMean_768d"].values
    pred_k4 = paired_df["pred_Layer_06_K4_Segments_3072d"].values
    
    # A. Per-Actor UAR comparison (N=24 actors)
    actor_uars_k1 = []
    actor_uars_k4 = []
    actor_diffs = []
    
    for a in actors:
        act_mask = (df["actor_id"] == a).values
        u_k1 = compute_classification_metrics(y[act_mask], pred_k1[act_mask], class_names=classes)["uar"]
        u_k4 = compute_classification_metrics(y[act_mask], pred_k4[act_mask], class_names=classes)["uar"]
        actor_uars_k1.append(u_k1)
        actor_uars_k4.append(u_k4)
        actor_diffs.append(u_k4 - u_k1)
        
    actor_diffs = np.array(actor_diffs)
    wilcoxon_stat, wilcoxon_p = stats.wilcoxon(actor_diffs, alternative="two-sided")
    t_stat, t_p = stats.ttest_rel(actor_uars_k4, actor_uars_k1)
    
    print(f"Per-Actor Analysis (N=24 Actor Clusters):")
    print(f"  Mean Actor UAR (K=1 Global Mean): {np.mean(actor_uars_k1)*100:.2f}% +/- {np.std(actor_uars_k1)*100:.2f}%")
    print(f"  Mean Actor UAR (K=4 Segments):    {np.mean(actor_uars_k4)*100:.2f}% +/- {np.std(actor_uars_k4)*100:.2f}%")
    print(f"  Mean Paired Difference:           {np.mean(actor_diffs)*100:+.2f}%")
    print(f"  Paired Wilcoxon Signed-Rank Test: W = {wilcoxon_stat}, p = {wilcoxon_p:.4f}")
    print(f"  Paired Student's t-test:          t = {t_stat:.3f}, p = {t_p:.4f}")
    
    # B. Cluster Bootstrap Resampling (1,000 resamples at the Actor Level)
    np.random.seed(42)
    B = 2000
    boot_diffs = []
    actor_idx_map = {a: df[df["actor_id"] == a].index.values for a in actors}
    
    for _ in range(B):
        boot_actors = np.random.choice(actors, size=len(actors), replace=True)
        boot_idx = np.concatenate([actor_idx_map[a] for a in boot_actors])
        
        y_b = y[boot_idx]
        p_k1_b = pred_k1[boot_idx]
        p_k4_b = pred_k4[boot_idx]
        
        uar_k1_b = compute_classification_metrics(y_b, p_k1_b, class_names=classes)["uar"]
        uar_k4_b = compute_classification_metrics(y_b, p_k4_b, class_names=classes)["uar"]
        boot_diffs.append(uar_k4_b - uar_k1_b)
        
    boot_diffs = np.array(boot_diffs)
    ci_low, ci_high = np.percentile(boot_diffs, [2.5, 97.5])
    boot_p_sup = float(np.mean(boot_diffs > 0))
    boot_p_two_tailed = float(2 * min(np.mean(boot_diffs <= 0), np.mean(boot_diffs >= 0)))
    
    print(f"\nCluster Bootstrap Analysis (B={B} Actor Resamples):")
    print(f"  Paired UAR Delta (K=4 minus K=1): {np.mean(boot_diffs)*100:+.2f}%")
    print(f"  95% Bootstrap Confidence Interval: [{ci_low*100:+.2f}%, {ci_high*100:+.2f}%]")
    print(f"  P(K=4 > K=1):                     {boot_p_sup:.4f}")
    print(f"  Two-tailed Bootstrap p-value:     {boot_p_two_tailed:.4f}")
    
    # C. Also compare Layer 5 Concat vs Layer 12 Concat (Final baseline)
    pred_l5 = paired_df["pred_Layer_05_Concat_1536d"].values
    pred_l12 = paired_df["pred_Layer_12_Concat_1536d"].values
    
    boot_diffs_l5_l12 = []
    for _ in range(B):
        boot_actors = np.random.choice(actors, size=len(actors), replace=True)
        boot_idx = np.concatenate([actor_idx_map[a] for a in boot_actors])
        u_l5_b = compute_classification_metrics(y[boot_idx], pred_l5[boot_idx], class_names=classes)["uar"]
        u_l12_b = compute_classification_metrics(y[boot_idx], pred_l12[boot_idx], class_names=classes)["uar"]
        boot_diffs_l5_l12.append(u_l5_b - u_l12_b)
        
    ci_l5_low, ci_l5_high = np.percentile(boot_diffs_l5_l12, [2.5, 97.5])
    print(f"\nLayer 5 Concat vs Layer 12 Concat (Actor Bootstrap):")
    print(f"  Paired UAR Delta (L5 minus L12):  {np.mean(boot_diffs_l5_l12)*100:+.2f}%")
    print(f"  95% Bootstrap Confidence Interval: [{ci_l5_low*100:+.2f}%, {ci_l5_high*100:+.2f}%]")
    print(f"  Two-tailed Bootstrap p-value:     {float(2 * min(np.mean(np.array(boot_diffs_l5_l12) <= 0), np.mean(np.array(boot_diffs_l5_l12) >= 0))):.4f}")

    # -------------------------------------------------------------------------
    # 5. Audit the Confusion Results and Error Definitions
    # -------------------------------------------------------------------------
    print("\n--- 5. Auditing Confusion Matrix Counts and Metrics ---")
    
    cm_l5 = compute_classification_metrics(y, pred_l5, class_names=classes)["confusion_matrix"]
    cm_l12 = compute_classification_metrics(y, pred_l12, class_names=classes)["confusion_matrix"]
    cm_nested = compute_classification_metrics(y, np.array(nested_preds), class_names=classes)["confusion_matrix"]
    
    sad_idx = classes.index("sad")
    calm_idx = classes.index("calm")
    happy_idx = classes.index("happy")
    fearful_idx = classes.index("fearful")
    angry_idx = classes.index("angry")
    disgust_idx = classes.index("disgust")
    neutral_idx = classes.index("neutral")
    
    print("\nExact Confusion Dissection across All 1,440 Out-of-Fold Predictions:")
    print("1. Sad vs Calm:")
    print(f"   Layer 12: Sad->Calm = {cm_l12[sad_idx][calm_idx]}, Calm->Sad = {cm_l12[calm_idx][sad_idx]} | Sum = {cm_l12[sad_idx][calm_idx] + cm_l12[calm_idx][sad_idx]}")
    print(f"   Layer 05: Sad->Calm = {cm_l5[sad_idx][calm_idx]}, Calm->Sad = {cm_l5[calm_idx][sad_idx]} | Sum = {cm_l5[sad_idx][calm_idx] + cm_l5[calm_idx][sad_idx]}")
    print(f"   Nested:   Sad->Calm = {cm_nested[sad_idx][calm_idx]}, Calm->Sad = {cm_nested[calm_idx][sad_idx]} | Sum = {cm_nested[sad_idx][calm_idx] + cm_nested[calm_idx][sad_idx]}")
    
    print("2. Angry vs Disgust:")
    print(f"   Layer 12: Angry->Disgust = {cm_l12[angry_idx][disgust_idx]}, Disgust->Angry = {cm_l12[disgust_idx][angry_idx]} | Sum = {cm_l12[angry_idx][disgust_idx] + cm_l12[disgust_idx][angry_idx]}")
    print(f"   Layer 05: Angry->Disgust = {cm_l5[angry_idx][disgust_idx]}, Disgust->Angry = {cm_l5[disgust_idx][angry_idx]} | Sum = {cm_l5[angry_idx][disgust_idx] + cm_l5[disgust_idx][angry_idx]}")
    
    print("3. Happy vs Fearful:")
    print(f"   Layer 12: Happy->Fearful = {cm_l12[happy_idx][fearful_idx]}, Fearful->Happy = {cm_l12[fearful_idx][happy_idx]} | Sum = {cm_l12[happy_idx][fearful_idx] + cm_l12[fearful_idx][happy_idx]}")
    print(f"   Layer 05: Happy->Fearful = {cm_l5[happy_idx][fearful_idx]}, Fearful->Happy = {cm_l5[fearful_idx][happy_idx]} | Sum = {cm_l5[happy_idx][fearful_idx] + cm_l5[fearful_idx][happy_idx]}")
    
    # Compute per-class recall and precision
    print("\nPer-Class Recall Comparison (Layer 12 vs Layer 5 vs Nested CV):")
    print(f"{'Class':10s} | {'Support':7s} | {'L12 Recall':10s} | {'L5 Recall':10s} | {'Nested Recall':13s} | {'L12 Prec':8s} | {'L5 Prec':8s}")
    print("-" * 80)
    for i, c in enumerate(classes):
        supp = int(sum(y == c))
        rec_l12 = cm_l12[i][i] / supp
        rec_l5 = cm_l5[i][i] / supp
        rec_nest = cm_nested[i][i] / supp
        col_sum_l12 = sum(cm_l12[r][i] for r in range(len(classes)))
        col_sum_l5 = sum(cm_l5[r][i] for r in range(len(classes)))
        prec_l12 = cm_l12[i][i] / col_sum_l12 if col_sum_l12 > 0 else 0.0
        prec_l5 = cm_l5[i][i] / col_sum_l5 if col_sum_l5 > 0 else 0.0
        print(f"{c:10s} | {supp:7d} | {rec_l12*100:9.1f}% | {rec_l5*100:8.1f}% | {rec_nest*100:12.1f}% | {prec_l12*100:7.1f}% | {prec_l5*100:7.1f}%")
        
    print("\nFORENSIC AUDIT ENGINE COMPLETE.")

if __name__ == "__main__":
    run_forensic_audit()
