#!/usr/bin/env python3
"""
VYRA — Experiment EXP-04: Hybrid Acoustic Intelligence Benchmark.
Evaluates whether combining frozen WavLM Base Plus representations with
explicit handcrafted prosodic descriptors improves speaker-independent
vocal affect recognition.

Phases Implemented:
- Phase 2: Controlled 5-Fold Speaker-Independent CV across 6 representations and 3 classifiers
- Phase 3: Targeted Emotion Analysis (Sad vs Calm/Neutral, Happy vs Fearful, Angry vs Disgust) & Feature Ablations
- Phase 4: EXP-02-V2 2x2 Factorial Content-Invariance Matrix
- Phase 5: Grouped Speaker-Aware Bootstrap Resampling (1,000 resamples by actor)
- Phase 6: Controlled Telephony & Degradation Robustness Track
"""

import os
import sys
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import signal
import soundfile as sf
import librosa
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC, LinearSVC
from typing import Dict, Any, List, Tuple

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.features.hybrid_features import (
    load_all_representations,
    extract_prosody_4_single,
    PROSODY_4_NAMES
)
from src.evaluation.metrics import compute_classification_metrics

def run_exp04_benchmark(
    output_json: str = "experiments/EXP04_HYBRID_RESULTS.json",
    output_plot: str = "experiments/EXP04_CONFUSION_MATRICES.png"
):
    print("=" * 80)
    print("VYRA — EXP-04: HYBRID ACOUSTIC INTELLIGENCE BENCHMARK")
    print("=" * 80)
    
    # -------------------------------------------------------------
    # 1. Load All Aligned Feature Representations
    # -------------------------------------------------------------
    print("\n--- Phase 1: Loading & Validating Aligned Feature Representations ---")
    reps, df, classes = load_all_representations()
    y = df["emotion"].values
    num_samples = len(df)
    
    print(f"Loaded {num_samples} samples across {len(classes)} classes.")
    for name, arr in reps.items():
        print(f"  {name:28s}: shape={arr.shape}, finite={np.all(np.isfinite(arr))}")
        
    results: Dict[str, Any] = {
        "experiment_id": "EXP-04",
        "description": "Hybrid Acoustic Intelligence: Frozen WavLM + Handcrafted Prosody",
        "date_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
        "phase2_cv_benchmark": {},
        "phase3_targeted_analysis": {},
        "phase3_feature_ablation": {},
        "phase4_content_invariance": {},
        "phase5_statistical_reliability": {},
        "phase6_telephony_robustness": {}
    }

    # -------------------------------------------------------------
    # Phase 2: Controlled 5-Fold Speaker-Independent CV
    # -------------------------------------------------------------
    print("\n" + "=" * 80)
    print("PHASE 2: CONTROLLED 5-FOLD SPEAKER-INDEPENDENT CLASSIFICATION EXPERIMENT")
    print("=" * 80)
    
    classifiers = {
        "LogisticRegression": lambda: LogisticRegression(
            C=1.0, class_weight="balanced", random_state=42, max_iter=1000, solver="lbfgs"
        ),
        "LinearSVM": lambda: LinearSVC(
            C=1.0, class_weight="balanced", random_state=42, dual=False, max_iter=2000
        ),
        "SVM_RBF": lambda: SVC(
            C=2.0, kernel="rbf", class_weight="balanced", random_state=42
        )
    }
    
    cv_predictions: Dict[str, Dict[str, np.ndarray]] = {}
    
    for rep_name, X_data in reps.items():
        print(f"\nEvaluating Representation: [{rep_name}] (dim={X_data.shape[1]})")
        results["phase2_cv_benchmark"][rep_name] = {}
        cv_predictions[rep_name] = {}
        
        for clf_name, clf_builder in classifiers.items():
            fold_accs, fold_f1s, fold_uars = [], [], []
            oof_preds = [None] * num_samples
            
            for fold in range(1, 6):
                tr_mask = (df["cv_fold"] != fold).values
                te_mask = (df["cv_fold"] == fold).values
                te_idx = df[te_mask].index
                
                sc = StandardScaler()
                X_tr = sc.fit_transform(X_data[tr_mask])
                X_te = sc.transform(X_data[te_mask])
                
                clf = clf_builder()
                clf.fit(X_tr, y[tr_mask])
                pred = clf.predict(X_te)
                
                for idx, p in zip(te_idx, pred):
                    oof_preds[idx] = p
                    
                m = compute_classification_metrics(y[te_mask], pred, class_names=classes)
                fold_accs.append(m["accuracy"])
                fold_f1s.append(m["macro_f1"])
                fold_uars.append(m["uar"])
                
            oof_preds_arr = np.array(oof_preds)
            cv_predictions[rep_name][clf_name] = oof_preds_arr
            overall_m = compute_classification_metrics(y, oof_preds_arr, class_names=classes)
            
            mean_acc = round(float(np.mean(fold_accs)), 4)
            std_acc = round(float(np.std(fold_accs)), 4)
            mean_f1 = round(float(np.mean(fold_f1s)), 4)
            std_f1 = round(float(np.std(fold_f1s)), 4)
            mean_uar = round(float(np.mean(fold_uars)), 4)
            std_uar = round(float(np.std(fold_uars)), 4)
            
            results["phase2_cv_benchmark"][rep_name][clf_name] = {
                "mean_accuracy": mean_acc,
                "std_accuracy": std_acc,
                "mean_macro_f1": mean_f1,
                "std_macro_f1": std_f1,
                "mean_uar": mean_uar,
                "std_uar": std_uar,
                "fold_accuracies": [round(float(a), 4) for a in fold_accs],
                "fold_uars": [round(float(u), 4) for u in fold_uars],
                "overall_metrics": overall_m
            }
            print(f"  {clf_name:18s}: Acc = {mean_acc*100:5.2f}% +/- {std_acc*100:4.2f}% | UAR = {mean_uar*100:5.2f}% +/- {std_uar*100:4.2f}% | F1 = {mean_f1*100:5.2f}%")

    # -------------------------------------------------------------
    # Phase 3: Targeted Emotion Analysis & Feature Ablation
    # -------------------------------------------------------------
    print("\n" + "=" * 80)
    print("PHASE 3: TARGETED EMOTION BOUNDARY ANALYSIS & FEATURE ABLATION")
    print("=" * 80)
    
    # Boundary pairs of specific clinical/paralinguistic interest
    pairs = [
        ("sad", "calm", "Sad vs Calm (Low Arousal Discrimination)"),
        ("sad", "neutral", "Sad vs Neutral (Depressive affect separation)"),
        ("happy", "fearful", "Happy vs Fearful (Arousal-Valence Crossover)"),
        ("angry", "disgust", "Angry vs Disgust (High-Arousal Negative Separation)")
    ]
    
    print("\nTargeted Confusion Pair Frequency (LogReg Out-of-Fold):")
    for rep_name in ["Handcrafted_77d", "WavLM_Mean_768d", "WavLM_Concat_1536d", "Hybrid_Mean_Prosody_772d", "Hybrid_Concat_Prosody_1540d"]:
        preds = cv_predictions[rep_name]["LogisticRegression"]
        cm = np.array(results["phase2_cv_benchmark"][rep_name]["LogisticRegression"]["overall_metrics"]["confusion_matrix"])
        
        pair_stats = {}
        for c1, c2, desc in pairs:
            idx1 = classes.index(c1)
            idx2 = classes.index(c2)
            # count c1 misclassified as c2, and c2 misclassified as c1
            mis_1_as_2 = int(cm[idx1, idx2])
            mis_2_as_1 = int(cm[idx2, idx1])
            total_pair_errors = mis_1_as_2 + mis_2_as_1
            pair_stats[f"{c1}_as_{c2}"] = mis_1_as_2
            pair_stats[f"{c2}_as_{c1}"] = mis_2_as_1
            pair_stats[f"{c1}_{c2}_total_confusions"] = total_pair_errors
            
        results["phase3_targeted_analysis"][rep_name] = pair_stats
        print(f"  [{rep_name}]: Sad<->Calm: {pair_stats['sad_calm_total_confusions']} | Sad<->Neutral: {pair_stats['sad_neutral_total_confusions']} | Happy<->Fearful: {pair_stats['happy_fearful_total_confusions']} | Angry<->Disgust: {pair_stats['angry_disgust_total_confusions']}")

    # Feature Ablation on Hybrid_Concat_Prosody_1540d (LogReg)
    print("\n--- Feature Ablation on Hybrid Representation (Leave-One-Out Prosody) ---")
    base_hybrid_uar = results["phase2_cv_benchmark"]["Hybrid_Concat_Prosody_1540d"]["LogisticRegression"]["mean_uar"]
    base_wavlm_uar = results["phase2_cv_benchmark"]["WavLM_Concat_1536d"]["LogisticRegression"]["mean_uar"]
    
    X_wavlm_concat = reps["WavLM_Concat_1536d"]
    X_prosody = reps["Prosody_4d"]
    
    ablation_results = {}
    ablation_results["Full_Hybrid_1540d"] = {
        "features_included": PROSODY_4_NAMES,
        "mean_uar": base_hybrid_uar,
        "delta_vs_wavlm": round((base_hybrid_uar - base_wavlm_uar) * 100, 2)
    }
    
    for i, drop_feat in enumerate(PROSODY_4_NAMES):
        remaining_indices = [j for j in range(4) if j != i]
        remaining_names = [PROSODY_4_NAMES[j] for j in remaining_indices]
        
        X_ablated = np.hstack([X_wavlm_concat, X_prosody[:, remaining_indices]])
        
        fold_uars = []
        for fold in range(1, 6):
            tr_mask = (df["cv_fold"] != fold).values
            te_mask = (df["cv_fold"] == fold).values
            sc = StandardScaler()
            X_tr = sc.fit_transform(X_ablated[tr_mask])
            X_te = sc.transform(X_ablated[te_mask])
            
            clf = LogisticRegression(C=1.0, class_weight="balanced", random_state=42, max_iter=1000)
            clf.fit(X_tr, y[tr_mask])
            pred = clf.predict(X_te)
            m = compute_classification_metrics(y[te_mask], pred, class_names=classes)
            fold_uars.append(m["uar"])
            
        ablated_uar = round(float(np.mean(fold_uars)), 4)
        delta = round((ablated_uar - base_hybrid_uar) * 100, 2)
        ablation_results[f"Drop_{drop_feat}"] = {
            "dropped_feature": drop_feat,
            "remaining_features": remaining_names,
            "mean_uar": ablated_uar,
            "delta_vs_full_hybrid": delta
        }
        print(f"  Dropped {drop_feat:18s}: UAR = {ablated_uar*100:.2f}% (Delta vs Full Hybrid: {delta:+.2f}%)")
        
    results["phase3_feature_ablation"] = ablation_results

    # -------------------------------------------------------------
    # Phase 4: EXP-02-V2 2x2 Factorial Content-Invariance Matrix
    # -------------------------------------------------------------
    print("\n" + "=" * 80)
    print("PHASE 4: EXP-02-V2 2x2 FACTORIAL CONTENT-INVARIANCE MATRIX")
    print("=" * 80)
    
    actors_A = list(range(1, 13))   # Actors 01 to 12
    actors_B = list(range(13, 25))  # Actors 13 to 24
    
    mask_A = df["actor_id"].isin(actors_A).values
    mask_B = df["actor_id"].isin(actors_B).values
    mask_s1 = df["statement_code"].astype(str).isin(["01", "1"]).values
    mask_s2 = df["statement_code"].astype(str).isin(["02", "2"]).values
    
    def eval_factorial(X_feat, tr_m, te_m):
        sc = StandardScaler()
        X_tr = sc.fit_transform(X_feat[tr_m])
        X_te = sc.transform(X_feat[te_m])
        clf = LogisticRegression(C=1.0, class_weight="balanced", random_state=42, max_iter=1000)
        clf.fit(X_tr, y[tr_m])
        pred = clf.predict(X_te)
        return compute_classification_metrics(y[te_m], pred, class_names=classes)
        
    for comp_name, X_eval in [
        ("WavLM_Concat_1536d", reps["WavLM_Concat_1536d"]),
        ("Hybrid_Concat_Prosody_1540d", reps["Hybrid_Concat_Prosody_1540d"])
    ]:
        m_c1 = eval_factorial(X_eval, mask_A & mask_s1 & (df["repetition"] == 1).values, mask_A & mask_s1 & (df["repetition"] == 2).values)
        m_c2 = eval_factorial(X_eval, mask_A & mask_s1, mask_A & mask_s2)
        m_c3 = eval_factorial(X_eval, mask_A & mask_s1, mask_B & mask_s1)
        
        m_4a = eval_factorial(X_eval, mask_A & mask_s1, mask_B & mask_s2)
        m_4b = eval_factorial(X_eval, mask_B & mask_s2, mask_A & mask_s1)
        m_4c = eval_factorial(X_eval, mask_A & mask_s2, mask_B & mask_s1)
        m_4d = eval_factorial(X_eval, mask_B & mask_s1, mask_A & mask_s2)
        
        c4_accs = [m_4a["accuracy"], m_4b["accuracy"], m_4c["accuracy"], m_4d["accuracy"]]
        c4_uars = [m_4a["uar"], m_4b["uar"], m_4c["uar"], m_4d["uar"]]
        mean_c4_acc = round(float(np.mean(c4_accs)), 4)
        mean_c4_uar = round(float(np.mean(c4_uars)), 4)
        
        retention = round(mean_c4_acc / m_c3["accuracy"], 4) if m_c3["accuracy"] > 0 else 0.0
        
        results["phase4_content_invariance"][comp_name] = {
            "C1_acc": m_c1["accuracy"],
            "C1_uar": m_c1["uar"],
            "C2_acc": m_c2["accuracy"],
            "C2_uar": m_c2["uar"],
            "C3_acc": m_c3["accuracy"],
            "C3_uar": m_c3["uar"],
            "C4_acc_mean": mean_c4_acc,
            "C4_acc_std": round(float(np.std(c4_accs)), 4),
            "C4_uar_mean": mean_c4_uar,
            "C4_uar_std": round(float(np.std(c4_uars)), 4),
            "lexical_retention_ratio": retention
        }
        print(f"  [{comp_name}]: C1={m_c1['accuracy']*100:.1f}% | C2={m_c2['accuracy']*100:.1f}% | C3={m_c3['accuracy']*100:.1f}% | C4={mean_c4_acc*100:.2f}% (UAR={mean_c4_uar*100:.2f}%) | Retention={retention*100:.2f}%")

    # -------------------------------------------------------------
    # Phase 5: Statistical Reliability & Grouped Actor Bootstrap
    # -------------------------------------------------------------
    print("\n" + "=" * 80)
    print("PHASE 5: STATISTICAL RELIABILITY & GROUPED ACTOR BOOTSTRAP RESAMPLING")
    print("=" * 80)
    
    # We resample the 24 actors with replacement for 1,000 iterations
    actors = np.array(sorted(df["actor_id"].unique().tolist()))
    num_actors = len(actors)
    n_boot = 1000
    np.random.seed(42)
    
    pred_wavlm = cv_predictions["WavLM_Concat_1536d"]["LogisticRegression"]
    pred_hybrid = cv_predictions["Hybrid_Concat_Prosody_1540d"]["LogisticRegression"]
    
    actor_indices = {act: df[df["actor_id"] == act].index.values for act in actors}
    
    boot_uars_wavlm = []
    boot_uars_hybrid = []
    boot_diffs = []
    
    for _ in range(n_boot):
        sample_actors = np.random.choice(actors, size=num_actors, replace=True)
        sample_idx = np.concatenate([actor_indices[a] for a in sample_actors])
        
        y_sample = y[sample_idx]
        p_w = pred_wavlm[sample_idx]
        p_h = pred_hybrid[sample_idx]
        
        uar_w = compute_classification_metrics(y_sample, p_w, class_names=classes)["uar"]
        uar_h = compute_classification_metrics(y_sample, p_h, class_names=classes)["uar"]
        
        boot_uars_wavlm.append(uar_w)
        boot_uars_hybrid.append(uar_h)
        boot_diffs.append(uar_h - uar_w)
        
    boot_diffs = np.array(boot_diffs)
    ci_w_low, ci_w_high = np.percentile(boot_uars_wavlm, [2.5, 97.5])
    ci_h_low, ci_h_high = np.percentile(boot_uars_hybrid, [2.5, 97.5])
    ci_diff_low, ci_diff_high = np.percentile(boot_diffs, [2.5, 97.5])
    p_value_superior = float(np.mean(boot_diffs > 0))
    p_value_two_tailed = float(2 * min(np.mean(boot_diffs <= 0), np.mean(boot_diffs >= 0)))
    
    results["phase5_statistical_reliability"] = {
        "bootstrap_iterations": n_boot,
        "resampling_unit": "actor_id (24 clusters)",
        "wavlm_uar_mean": round(float(np.mean(boot_uars_wavlm)), 4),
        "wavlm_uar_95ci": [round(float(ci_w_low), 4), round(float(ci_w_high), 4)],
        "hybrid_uar_mean": round(float(np.mean(boot_uars_hybrid)), 4),
        "hybrid_uar_95ci": [round(float(ci_h_low), 4), round(float(ci_h_high), 4)],
        "paired_difference_mean": round(float(np.mean(boot_diffs)), 4),
        "paired_difference_95ci": [round(float(ci_diff_low), 4), round(float(ci_diff_high), 4)],
        "p_value_hybrid_superior": round(p_value_superior, 4),
        "p_value_two_tailed": round(p_value_two_tailed, 4)
    }
    
    print(f"  WavLM Concat UAR 95% CI:       {np.mean(boot_uars_wavlm)*100:.2f}% [{ci_w_low*100:.2f}%, {ci_w_high*100:.2f}%]")
    print(f"  Hybrid Concat UAR 95% CI:      {np.mean(boot_uars_hybrid)*100:.2f}% [{ci_h_low*100:.2f}%, {ci_h_high*100:.2f}%]")
    print(f"  Paired Delta (Hybrid - WavLM): {np.mean(boot_diffs)*100:+.2f}% 95% CI: [{ci_diff_low*100:+.2f}%, {ci_diff_high*100:+.2f}%]")
    print(f"  P(Hybrid > WavLM):             {p_value_superior:.4f} (Two-tailed p-value: {p_value_two_tailed:.4f})")

    # -------------------------------------------------------------
    # Phase 6: Telephony and Acoustic Degradation Track
    # -------------------------------------------------------------
    print("\n" + "=" * 80)
    print("PHASE 6: TELEPHONY AND ACOUSTIC DEGRADATION TRACK")
    print("=" * 80)
    
    # We evaluate robustness on Fold 1 (288 test utterances across Actors 01-05)
    # trained on clean Folds 2-5 (1,152 utterances)
    fold1_tr = (df["cv_fold"] != 1).values
    fold1_te = (df["cv_fold"] == 1).values
    test_manifest = df[fold1_te].reset_index(drop=True)
    
    print(f"Evaluating controlled acoustic degradation on Fold 1 ({len(test_manifest)} test recordings)...")
    
    # We will import WavLMExtractor to process degraded test signals
    from src.features.wavlm_extractor import WavLMExtractor
    extractor = WavLMExtractor()
    
    degradation_conditions = [
        ("Clean_16kHz", "Clean 16 kHz uncompressed"),
        ("Telephone_Bandpass_300_3400Hz", "Telephone bandpass filter (300–3400 Hz 4th-order Butterworth)"),
        ("Resampled_8kHz_Telephone", "Anti-aliased downsampling to 8 kHz, upsampled back to 16 kHz"),
        ("Noise_SNR_20dB", "Additive Gaussian white noise at +20 dB SNR"),
        ("Noise_SNR_10dB", "Additive Gaussian white noise at +10 dB SNR")
    ]
    
    # Fit clean models on clean Fold 2-5
    sc_clean_w = StandardScaler()
    X_tr_w = sc_clean_w.fit_transform(reps["WavLM_Concat_1536d"][fold1_tr])
    clf_w = LogisticRegression(C=1.0, class_weight="balanced", random_state=42, max_iter=1000)
    clf_w.fit(X_tr_w, y[fold1_tr])
    
    sc_clean_h = StandardScaler()
    X_tr_h = sc_clean_h.fit_transform(reps["Hybrid_Concat_Prosody_1540d"][fold1_tr])
    clf_h = LogisticRegression(C=1.0, class_weight="balanced", random_state=42, max_iter=1000)
    clf_h.fit(X_tr_h, y[fold1_tr])
    
    def apply_degradation(y_in: np.ndarray, cond: str) -> np.ndarray:
        if cond == "Clean_16kHz":
            return y_in
        elif cond == "Telephone_Bandpass_300_3400Hz":
            # 4th-order Butterworth bandpass 300 to 3400 Hz at sr=16000
            sos = signal.butter(4, [300, 3400], btype="bandpass", fs=16000, output="sos")
            return signal.sosfilt(sos, y_in)
        elif cond == "Resampled_8kHz_Telephone":
            # Downsample to 8kHz with anti-aliasing filter, then upsample back to 16kHz
            y_8k = librosa.resample(y_in, orig_sr=16000, target_sr=8000, res_type="soxr_hq")
            return librosa.resample(y_8k, orig_sr=8000, target_sr=16000, res_type="soxr_hq")
        elif cond == "Noise_SNR_20dB":
            p_signal = np.mean(y_in**2)
            p_noise = p_signal / (10**(20 / 10))
            noise = np.random.normal(0, np.sqrt(p_noise), size=len(y_in))
            return y_in + noise
        elif cond == "Noise_SNR_10dB":
            p_signal = np.mean(y_in**2)
            p_noise = p_signal / (10**(10 / 10))
            noise = np.random.normal(0, np.sqrt(p_noise), size=len(y_in))
            return y_in + noise
        return y_in

    telephony_results = {}
    
    for cond_key, cond_desc in degradation_conditions:
        print(f"\nProcessing Condition: {cond_key}...")
        w_feats = []
        p_feats = []
        
        for _, row in test_manifest.iterrows():
            y_raw = extractor.load_audio_clip(row["relative_path"])
            y_deg = apply_degradation(y_raw, cond_key)
            
            # Peak normalize
            max_abs = np.max(np.abs(y_deg))
            if max_abs > 1e-6:
                y_deg = y_deg / max_abs
                
            _, _, h_concat = extractor.extract_single(y_deg)
            p_4 = extract_prosody_4_single(y_deg, sr=16000)
            
            w_feats.append(h_concat)
            p_feats.append(p_4)
            
        X_deg_w = np.array(w_feats, dtype=np.float32)
        X_deg_p = np.array(p_feats, dtype=np.float32)
        X_deg_h = np.hstack([X_deg_w, X_deg_p])
        
        # Evaluate WavLM alone
        X_deg_w_scaled = sc_clean_w.transform(X_deg_w)
        pred_deg_w = clf_w.predict(X_deg_w_scaled)
        m_deg_w = compute_classification_metrics(y[fold1_te], pred_deg_w, class_names=classes)
        
        # Evaluate Hybrid
        X_deg_h_scaled = sc_clean_h.transform(X_deg_h)
        pred_deg_h = clf_h.predict(X_deg_h_scaled)
        m_deg_h = compute_classification_metrics(y[fold1_te], pred_deg_h, class_names=classes)
        
        telephony_results[cond_key] = {
            "description": cond_desc,
            "wavlm_accuracy": m_deg_w["accuracy"],
            "wavlm_uar": m_deg_w["uar"],
            "wavlm_f1": m_deg_w["macro_f1"],
            "hybrid_accuracy": m_deg_h["accuracy"],
            "hybrid_uar": m_deg_h["uar"],
            "hybrid_f1": m_deg_h["macro_f1"],
            "delta_uar": round((m_deg_h["uar"] - m_deg_w["uar"]) * 100, 2),
            "wavlm_uar_drop": round((m_deg_w["uar"] - results["phase2_cv_benchmark"]["WavLM_Concat_1536d"]["LogisticRegression"]["fold_uars"][0]) * 100, 2),
            "hybrid_uar_drop": round((m_deg_h["uar"] - results["phase2_cv_benchmark"]["Hybrid_Concat_Prosody_1540d"]["LogisticRegression"]["fold_uars"][0]) * 100, 2)
        }
        print(f"  {cond_key:28s}: WavLM UAR = {m_deg_w['uar']*100:.2f}% | Hybrid UAR = {m_deg_h['uar']*100:.2f}% | Delta = {telephony_results[cond_key]['delta_uar']:+.2f}%")
        
    results["phase6_telephony_robustness"] = telephony_results

    # -------------------------------------------------------------
    # Visualizations: Multi-panel Confusion Matrices
    # -------------------------------------------------------------
    print("\n--- Generating Visualization Panels ---")
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    
    cms = [
        ("Handcrafted 77d Baseline", np.array(results["phase2_cv_benchmark"]["Handcrafted_77d"]["LogisticRegression"]["overall_metrics"]["confusion_matrix"])),
        ("WavLM Concat 1536d", np.array(results["phase2_cv_benchmark"]["WavLM_Concat_1536d"]["LogisticRegression"]["overall_metrics"]["confusion_matrix"])),
        ("Hybrid Concat 1540d", np.array(results["phase2_cv_benchmark"]["Hybrid_Concat_Prosody_1540d"]["LogisticRegression"]["overall_metrics"]["confusion_matrix"]))
    ]
    
    for ax, (title, cm) in zip(axes, cms):
        im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set(
            xticks=np.arange(cm.shape[1]),
            yticks=np.arange(cm.shape[0]),
            xticklabels=classes, yticklabels=classes,
            title=title,
            ylabel="True Affective State",
            xlabel="Predicted Affective State"
        )
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
        thresh = cm.max() / 2.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, format(cm[i, j], 'd'),
                        ha="center", va="center",
                        color="white" if cm[i, j] > thresh else "black", fontsize=8)
                        
    fig.tight_layout()
    os.makedirs(os.path.dirname(output_plot), exist_ok=True)
    plt.savefig(output_plot, dpi=150)
    plt.close()
    print(f"Saved confusion matrix panels to {output_plot}")

    # -------------------------------------------------------------
    # Save Results JSON
    # -------------------------------------------------------------
    def np_encoder(o):
        if isinstance(o, np.generic):
            return o.item()
        return str(o)
        
    os.makedirs(os.path.dirname(output_json), exist_ok=True)
    with open(output_json, "w") as f:
        json.dump(results, f, indent=2, default=np_encoder)
    print(f"Saved complete EXP-04 benchmark results to {output_json}")
    
    return results

if __name__ == "__main__":
    run_exp04_benchmark()
