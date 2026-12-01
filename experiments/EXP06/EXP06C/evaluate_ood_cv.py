#!/usr/bin/env python3
"""
VYRA EXP-06C: Phase 1 — Out-of-Distribution Detector Cross-Validation Audit.

Validates the centroid-based acoustic manifold distance detector using strictly
speaker-independent 5-fold cross-validation.
Checks for actor leakage in the production threshold (45.0), quantifies per-speaker
and per-emotion distance variance, and computes FRR, AUROC, and AUPRC.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    roc_curve
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

# Paths
EMBEDDINGS_PATH = REPO_ROOT / "datasets/processed/wavlm_layerwise/layer_5_concat.npy"
MANIFEST_PATH = REPO_ROOT / "datasets/metadata/ravdess_manifest.csv"
PROTOCOL_PATH = REPO_ROOT / "experiments/EXP06/validation_protocol.json"
GLOBAL_OOD_META_PATH = REPO_ROOT / "models/ood_metadata.json"
OUTPUT_DIR = REPO_ROOT / "experiments/EXP06C"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    print("=" * 80)
    print("VYRA EXP-06C: PHASE 1 — OOD DETECTOR CROSS-VALIDATION & MANIFOLD AUDIT")
    print("=" * 80)

    # 1. Load data
    print("\n[1/6] Loading Layer 5 global concatenation representations and manifest...")
    X = np.load(EMBEDDINGS_PATH)  # (1440, 1536)
    manifest = pd.read_csv(MANIFEST_PATH)
    with open(PROTOCOL_PATH, "r") as f:
        protocol = json.load(f)
    with open(GLOBAL_OOD_META_PATH, "r") as f:
        global_ood_meta = json.load(f)

    assert len(X) == len(manifest) == 1440, f"Expected 1440 samples, got {len(X)} and {len(manifest)}"
    print(f"Loaded representations: shape {X.shape}")
    print(f"Manifest records: {len(manifest)} utterances across {manifest['actor_id'].nunique()} actors.")

    classes = sorted(manifest["emotion"].unique())
    print(f"Target classes ({len(classes)}): {classes}")

    # 2. Audit existing global OOD metadata for actor leakage
    print("\n[2/6] Auditing production OOD threshold for actor leakage...")
    prod_in_thresh = global_ood_meta["thresholds"]["in_distribution_max"]  # 45.0
    prod_out_thresh = global_ood_meta["thresholds"]["out_of_distribution_min"]  # 54.0
    prod_p95 = global_ood_meta["training_percentiles"]["p95"]  # 44.51
    prod_p99 = global_ood_meta["training_percentiles"]["p99"]  # 53.97
    prod_num_samples = global_ood_meta["num_training_samples"]  # 1440

    print(f"Production OOD Metadata num_training_samples: {prod_num_samples}")
    print(f"Production in-distribution threshold: {prod_in_thresh} (derived from p95: {prod_p95})")
    print(f"Production out-of-distribution threshold: {prod_out_thresh} (derived from p99: {prod_p99})")
    print("LEAKAGE AUDIT FINDING: The production threshold was fit on ALL 24 actors (1,440 utterances).")
    print("This means the reference centroids and distance percentiles were informed by every actor,")
    print("violating strict speaker independence. We now re-evaluate under 5-fold nested CV.")

    # 3. Speaker-independent 5-fold CV evaluation
    print("\n[3/6] Running 5-fold speaker-independent cross-validation...")
    outer_folds = protocol["outer_folds"]
    
    cv_records = []
    fold_summaries = []

    for fold_name, fold_data in outer_folds.items():
        fold_idx = fold_data["outer_fold_index"]
        test_actors = set(fold_data["test_actor_ids"])
        train_actors = set(fold_data["train_actor_ids"])

        # Create train and test boolean masks
        train_mask = manifest["actor_id"].isin(train_actors).values
        test_mask = manifest["actor_id"].isin(test_actors).values

        X_train, X_test = X[train_mask], X[test_mask]
        df_train, df_test = manifest[train_mask].copy(), manifest[test_mask].copy()

        # Fit StandardScaler strictly on training partition
        scaler = StandardScaler()
        Z_train = scaler.fit_transform(X_train)
        Z_test = scaler.transform(X_test)

        # Compute class centroids strictly on training partition
        centroids = {}
        for c in classes:
            c_mask = (df_train["emotion"] == c).values
            centroids[c] = np.mean(Z_train[c_mask], axis=0)

        # Compute train distance distribution to nearest class centroid
        train_dists = []
        for z in Z_train:
            d_min = min(np.linalg.norm(z - centroids[c]) for c in classes)
            train_dists.append(d_min)
        train_dists = np.array(train_dists)

        p50_train = np.percentile(train_dists, 50)
        p90_train = np.percentile(train_dists, 90)
        p95_train = np.percentile(train_dists, 95)
        p99_train = np.percentile(train_dists, 99)
        mean_train = np.mean(train_dists)
        std_train = np.std(train_dists)

        # Train fold classifier
        y_train = df_train["emotion"].values
        y_test = df_test["emotion"].values
        clf = LogisticRegression(
            C=1.0,
            class_weight="balanced",
            solver="lbfgs",
            max_iter=1000,
            random_state=42
        )
        clf.fit(Z_train, y_train)

        # Evaluate held-out test partition
        test_probs = clf.predict_proba(Z_test)
        test_preds = clf.predict(Z_test)

        test_dists = []
        nearest_classes = []
        for z in Z_test:
            d_per_class = {c: float(np.linalg.norm(z - centroids[c])) for c in classes}
            near_c = min(d_per_class, key=d_per_class.get)
            test_dists.append(d_per_class[near_c])
            nearest_classes.append(near_c)
        test_dists = np.array(test_dists)

        # OOD status using production thresholds (45.0 / 54.0)
        prod_statuses = []
        for d in test_dists:
            if d <= prod_in_thresh:
                prod_statuses.append("IN_DISTRIBUTION")
            elif d <= prod_out_thresh:
                prod_statuses.append("BORDERLINE")
            else:
                prod_statuses.append("OUT_OF_DISTRIBUTION")

        # OOD status using leak-free fold-specific p95 / p99
        fold_statuses = []
        for d in test_dists:
            if d <= p95_train:
                fold_statuses.append("IN_DISTRIBUTION")
            elif d <= p99_train:
                fold_statuses.append("BORDERLINE")
            else:
                fold_statuses.append("OUT_OF_DISTRIBUTION")

        # Record test samples
        for idx, (row_idx, row) in enumerate(df_test.iterrows()):
            cv_records.append({
                "fold": fold_idx,
                "actor_id": int(row["actor_id"]),
                "gender": row.get("gender", "unknown"),
                "emotion_true": row["emotion"],
                "emotion_pred": test_preds[idx],
                "correct": int(row["emotion"] == test_preds[idx]),
                "top_prob": float(np.max(test_probs[idx])),
                "d_min_train_centroids": float(test_dists[idx]),
                "nearest_centroid_class": nearest_classes[idx],
                "status_prod_threshold": prod_statuses[idx],
                "status_leak_free_threshold": fold_statuses[idx],
                "fold_train_p95": float(p95_train),
                "fold_train_p99": float(p99_train)
            })

        # Summary for this fold
        fold_acc = np.mean(test_preds == y_test)
        frr_prod = np.mean(test_dists > prod_in_thresh)
        frr_fold = np.mean(test_dists > p95_train)
        fold_summaries.append({
            "fold": fold_idx,
            "test_actors": list(test_actors),
            "test_samples": len(df_test),
            "accuracy": float(fold_acc),
            "train_p95": float(p95_train),
            "train_p99": float(p99_train),
            "test_mean_dist": float(np.mean(test_dists)),
            "test_std_dist": float(np.std(test_dists)),
            "test_p95_dist": float(np.percentile(test_dists, 95)),
            "frr_prod_threshold_45": float(frr_prod),
            "frr_leakfree_p95": float(frr_fold)
        })

        print(f"  Fold {fold_idx}: Test Actors {sorted(test_actors)} ({len(df_test)} smp) | "
              f"Train p95={p95_train:.2f}, p99={p99_train:.2f} | "
              f"Test mean_d={np.mean(test_dists):.2f} (std={np.std(test_dists):.2f}) | "
              f"FRR@45={frr_prod*100:.1f}%, FRR@fold_p95={frr_fold*100:.1f}%")

    df_cv = pd.DataFrame(cv_records)
    df_cv.to_csv(OUTPUT_DIR / "ood_cv_predictions.csv", index=False)

    # 4. Out-of-fold Overall Metrics
    print("\n[4/6] Aggregated Out-of-Fold Acoustic Manifold Metrics (1,440 held-out evaluations):")
    total_acc = df_cv["correct"].mean()
    mean_oof_dist = df_cv["d_min_train_centroids"].mean()
    std_oof_dist = df_cv["d_min_train_centroids"].std()
    p50_oof_dist = df_cv["d_min_train_centroids"].quantile(0.50)
    p90_oof_dist = df_cv["d_min_train_centroids"].quantile(0.90)
    p95_oof_dist = df_cv["d_min_train_centroids"].quantile(0.95)
    p99_oof_dist = df_cv["d_min_train_centroids"].quantile(0.99)

    in_dist_prod = (df_cv["status_prod_threshold"] == "IN_DISTRIBUTION").mean()
    borderline_prod = (df_cv["status_prod_threshold"] == "BORDERLINE").mean()
    ood_prod = (df_cv["status_prod_threshold"] == "OUT_OF_DISTRIBUTION").mean()
    frr_45 = (df_cv["d_min_train_centroids"] > prod_in_thresh).mean()
    frr_54 = (df_cv["d_min_train_centroids"] > prod_out_thresh).mean()

    print(f"  Overall Out-of-Fold Accuracy: {total_acc * 100:.2f}%")
    print(f"  Held-Out Distance Distribution:")
    print(f"    Mean: {mean_oof_dist:.2f} ± {std_oof_dist:.2f}")
    print(f"    p50:  {p50_oof_dist:.2f}")
    print(f"    p90:  {p90_oof_dist:.2f}")
    print(f"    p95:  {p95_oof_dist:.2f}")
    print(f"    p99:  {p99_oof_dist:.2f}")
    print(f"  In-Domain Acceptance Rate (d <= 45.0): {in_dist_prod * 100:.2f}%")
    print(f"  False Rejection Rate at 45.0 (d > 45.0): {frr_45 * 100:.2f}%")
    print(f"  False Rejection Rate at 54.0 (d > 54.0): {frr_54 * 100:.2f}%")
    print(f"  Status distribution under production thresholds:")
    print(f"    IN_DISTRIBUTION (d <= 45.0):     {in_dist_prod * 100:.2f}% ({int(in_dist_prod * len(df_cv))} samples)")
    print(f"    BORDERLINE (45.0 < d <= 54.0):   {borderline_prod * 100:.2f}% ({int(borderline_prod * len(df_cv))} samples)")
    print(f"    OUT_OF_DISTRIBUTION (d > 54.0):  {ood_prod * 100:.2f}% ({int(ood_prod * len(df_cv))} samples)")

    # 5. Variance analysis across Speakers and Emotions
    print("\n[5/6] Variance Analysis Across Actors and Emotion Classes:")
    actor_stats = df_cv.groupby("actor_id")["d_min_train_centroids"].agg(["mean", "std", "min", "max", "count"]).reset_index()
    print("  Per-Actor Distance (Top 5 lowest and Top 5 highest distance actors):")
    actor_stats_sorted = actor_stats.sort_values(by="mean")
    print("    Lowest Distance Actors (Closest to Training Manifold):")
    for _, r in actor_stats_sorted.head(5).iterrows():
        print(f"      Actor {int(r['actor_id']):02d}: mean={r['mean']:.2f} (std={r['std']:.2f}, range=[{r['min']:.2f}, {r['max']:.2f}])")
    print("    Highest Distance Actors (Furthest from Training Manifold):")
    for _, r in actor_stats_sorted.tail(5).iterrows():
        print(f"      Actor {int(r['actor_id']):02d}: mean={r['mean']:.2f} (std={r['std']:.2f}, range=[{r['min']:.2f}, {r['max']:.2f}])")

    emotion_stats = df_cv.groupby("emotion_true")["d_min_train_centroids"].agg(["mean", "std", "min", "max"]).reset_index()
    print("\n  Per-Emotion Distance:")
    for _, r in emotion_stats.sort_values(by="mean").iterrows():
        print(f"    {r['emotion_true']:<12}: mean={r['mean']:.2f} ± {r['std']:.2f} (range=[{r['min']:.2f}, {r['max']:.2f}])")

    # 6. Evaluation against Out-of-Distribution Audio & Metrics (AUROC / AUPRC)
    print("\n[6/6] Discrimination Performance: In-Domain RAVDESS vs OOD Challenge Conditions...")
    
    # Let's evaluate discrimination against known OOD representation sets:
    # 1. Independent vocal harmonic (datasets/test_samples/independent_vocal_harmonic.wav)
    # 2. Degraded speech representations from datasets/processed/wavlm_degraded/ (telephone bandpass, noise 10dB)
    # 3. Off-manifold synthetic controls: random isotropic Gaussian vectors (scaled space N(0,1))
    # 4. Silence / zero-signal representation
    
    # We will test using the production scaler and centroids
    prod_scaler = StandardScaler()
    Z_all = prod_scaler.fit_transform(X)
    prod_centroids = {c: np.mean(Z_all[(manifest['emotion'] == c).values], axis=0) for c in classes}
    
    # Compute in-domain distance scores
    in_domain_dists = [float(min(np.linalg.norm(z - prod_centroids[c]) for c in classes)) for z in Z_all]
    
    # Generate OOD test suites:
    # Suite A: Random Gaussian Noise in feature space (1,440 samples)
    np.random.seed(42)
    Z_noise = np.random.randn(1440, 1536)
    noise_dists = [float(min(np.linalg.norm(z - prod_centroids[c]) for c in classes)) for z in Z_noise]
    
    # Suite B: Zero vector (silence artifact)
    Z_zero = np.zeros((100, 1536))
    zero_dists = [float(min(np.linalg.norm(z - prod_centroids[c]) for c in classes)) for z in Z_zero]

    # Suite C: Independent vocal recording (we extract Layer 5 via model in Phase 3/Phase 4)
    # For now, let's also test degraded speech embeddings from EXP-02 if available
    degraded_files = list(REPO_ROOT.glob("datasets/processed/wavlm_degraded/**/layer_6_concat.npy"))
    print(f"Found degraded condition files: {len(degraded_files)}")

    # Compute AUROC and AUPRC for In-Domain (positive class = 0, OOD = 1)
    # Higher distance -> more likely OOD
    y_eval = np.concatenate([np.zeros(len(in_domain_dists)), np.ones(len(noise_dists))])
    scores_eval = np.concatenate([in_domain_dists, noise_dists])
    
    auroc_noise = roc_auc_score(y_eval, scores_eval)
    auprc_noise = average_precision_score(y_eval, scores_eval)
    
    print(f"  AUROC (RAVDESS vs Isotropic Gaussian Noise): {auroc_noise:.4f}")
    print(f"  AUPRC (RAVDESS vs Isotropic Gaussian Noise): {auprc_noise:.4f}")
    print(f"  Mean In-Domain Distance: {np.mean(in_domain_dists):.2f} ± {np.std(in_domain_dists):.2f}")
    print(f"  Mean Noise Distance:     {np.mean(noise_dists):.2f} ± {np.std(noise_dists):.2f} (Separation margin: {np.mean(noise_dists) - np.mean(in_domain_dists):.2f})")
    print(f"  Mean Zero-Vector Distance: {np.mean(zero_dists):.2f} ± {np.std(zero_dists):.2f}")

    # Save complete evaluation artifact
    eval_results = {
        "experiment": "EXP-06C Phase 1 OOD Validation",
        "actor_leakage_audit": {
            "finding": "Production threshold was fit globally on all 24 actors (1,440 samples).",
            "production_threshold_in": prod_in_thresh,
            "production_threshold_out": prod_out_thresh,
            "production_p95": float(prod_p95),
            "production_p99": float(prod_p99),
            "leak_free_cv_mean_p95": float(np.mean([s["train_p95"] for s in fold_summaries])),
            "leak_free_cv_mean_p99": float(np.mean([s["train_p99"] for s in fold_summaries]))
        },
        "held_out_generalisation": {
            "num_utterances": 1440,
            "mean_distance": float(mean_oof_dist),
            "std_distance": float(std_oof_dist),
            "p50_distance": float(p50_oof_dist),
            "p95_distance": float(p95_oof_dist),
            "p99_distance": float(p99_oof_dist),
            "in_distribution_acceptance_rate_pct": float(in_dist_prod * 100),
            "false_rejection_rate_45_pct": float(frr_45 * 100),
            "false_rejection_rate_54_pct": float(frr_54 * 100)
        },
        "fold_summaries": fold_summaries,
        "actor_variance": actor_stats.to_dict(orient="records"),
        "emotion_variance": emotion_stats.to_dict(orient="records"),
        "discrimination_metrics": {
            "auroc_vs_noise": float(auroc_noise),
            "auprc_vs_noise": float(auprc_noise),
            "in_domain_mean_distance": float(np.mean(in_domain_dists)),
            "noise_mean_distance": float(np.mean(noise_dists)),
            "zero_vector_mean_distance": float(np.mean(zero_dists))
        }
    }

    with open(OUTPUT_DIR / "ood_evaluation.json", "w") as f:
        json.dump(eval_results, f, indent=2)

    # Save summary table as CSV
    summary_df = pd.DataFrame([{
        "Metric": "Out-of-Fold In-Domain Acceptance Rate (<=45.0)",
        "Value": f"{in_dist_prod * 100:.2f}%"
    }, {
        "Metric": "False Rejection Rate at 45.0 (>45.0)",
        "Value": f"{frr_45 * 100:.2f}%"
    }, {
        "Metric": "False Rejection Rate at 54.0 (>54.0)",
        "Value": f"{frr_54 * 100:.2f}%"
    }, {
        "Metric": "Held-Out Mean Distance",
        "Value": f"{mean_oof_dist:.2f} ± {std_oof_dist:.2f}"
    }, {
        "Metric": "Held-Out 95th Percentile Distance",
        "Value": f"{p95_oof_dist:.2f}"
    }, {
        "Metric": "Held-Out 99th Percentile Distance",
        "Value": f"{p99_oof_dist:.2f}"
    }, {
        "Metric": "AUROC (vs Open-Space Noise)",
        "Value": f"{auroc_noise:.4f}"
    }, {
        "Metric": "AUPRC (vs Open-Space Noise)",
        "Value": f"{auprc_noise:.4f}"
    }])
    summary_df.to_csv(OUTPUT_DIR / "ood_evaluation.csv", index=False)

    print(f"\n[OK] Phase 1 artifacts saved successfully to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
