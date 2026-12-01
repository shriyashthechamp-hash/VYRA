import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA

EXP06E_DIR = Path("experiments/EXP06E")

def main():
    print("=" * 80)
    print("VYRA EXP-06E — PHASE 2: OOD ALGORITHM COMPARISON ACROSS RECONCILED FOLDS")
    print("=" * 80)
    
    with open("experiments/EXP06/validation_protocol.json") as f:
        protocol = json.load(f)
    outer_folds = protocol["outer_folds"]
    
    emb_path = Path("datasets/processed/wavlm_layerwise/layer_5_concat.npy")
    manifest_path = Path("datasets/processed/wavlm_layerwise/layerwise_manifest.csv")
    
    X = np.load(emb_path)
    manifest = pd.read_csv(manifest_path)
    print(f"Loaded {X.shape[0]} embeddings of dimension {X.shape[1]}")
    
    records = []
    
    # 500 samples of standardized isotropic Gaussian noise Z ~ N(0, I)
    rng = np.random.RandomState(42)
    Z_std = rng.randn(500, X.shape[1]).astype(np.float32)
    
    for fold_name, fold_data in outer_folds.items():
        fold_idx = fold_data["outer_fold_index"]
        test_actors = set(fold_data["test_actor_ids"])
        train_actors = set(fold_data["train_actor_ids"])
        
        train_mask = manifest["actor_id"].isin(train_actors).values
        test_mask = manifest["actor_id"].isin(test_actors).values
        
        X_train, X_test = X[train_mask], X[test_mask]
        df_train, df_test = manifest[train_mask].copy(), manifest[test_mask].copy()
        
        # 1. Standard Scaler fit exclusively on training partition
        scaler = StandardScaler()
        X_tr_sc = scaler.fit_transform(X_train)
        X_te_sc = scaler.transform(X_test)
        
        classes = sorted(df_train["emotion"].unique())
        
        # ----------------------------------------------------------------------
        # METHOD A: Euclidean Centroid Distance (Standardized Space)
        # ----------------------------------------------------------------------
        centroids_euc = np.array([X_tr_sc[df_train["emotion"].values == c].mean(axis=0) for c in classes])
        
        d_tr_euc = np.min(np.linalg.norm(X_tr_sc[:, None, :] - centroids_euc[None, :, :], axis=2), axis=1)
        tau_in_euc = float(np.percentile(d_tr_euc, 95))
        tau_out_euc = float(np.percentile(d_tr_euc, 99))
        
        d_te_euc = np.min(np.linalg.norm(X_te_sc[:, None, :] - centroids_euc[None, :, :], axis=2), axis=1)
        d_z_euc = np.min(np.linalg.norm(Z_std[:, None, :] - centroids_euc[None, :, :], axis=2), axis=1)
        
        acc_rate_euc = float(np.mean(d_te_euc <= tau_in_euc))
        frr_euc = float(np.mean(d_te_euc > tau_out_euc))
        unc_euc = float(np.mean((d_te_euc > tau_in_euc) & (d_te_euc <= tau_out_euc)))
        noise_fa_euc = float(np.mean(d_z_euc <= tau_in_euc))
        
        records.append({
            "fold": fold_idx,
            "method": "Euclidean_Centroid",
            "tau_in": round(tau_in_euc, 3),
            "tau_out": round(tau_out_euc, 3),
            "in_domain_acceptance": round(acc_rate_euc, 4),
            "uncertain_rate": round(unc_euc, 4),
            "false_rejection_rate": round(frr_euc, 4),
            "mean_test_dist": round(float(np.mean(d_te_euc)), 3),
            "noise_acceptance_rate": round(noise_fa_euc, 4),
            "noise_mean_dist": round(float(np.mean(d_z_euc)), 3)
        })
        
        # ----------------------------------------------------------------------
        # METHOD B: Cosine Distance (Unit Sphere Representation)
        # ----------------------------------------------------------------------
        X_tr_norm = X_train / np.linalg.norm(X_train, axis=1, keepdims=True)
        X_te_norm = X_test / np.linalg.norm(X_test, axis=1, keepdims=True)
        Z_norm = Z_std / np.linalg.norm(Z_std, axis=1, keepdims=True)
        
        centroids_cos = np.array([X_tr_norm[df_train["emotion"].values == c].mean(axis=0) for c in classes])
        centroids_cos = centroids_cos / np.linalg.norm(centroids_cos, axis=1, keepdims=True)
        
        cos_sim_tr = np.dot(X_tr_norm, centroids_cos.T)
        d_tr_cos = 1.0 - np.max(cos_sim_tr, axis=1)
        tau_in_cos = float(np.percentile(d_tr_cos, 95))
        tau_out_cos = float(np.percentile(d_tr_cos, 99))
        
        cos_sim_te = np.dot(X_te_norm, centroids_cos.T)
        d_te_cos = 1.0 - np.max(cos_sim_te, axis=1)
        cos_sim_z = np.dot(Z_norm, centroids_cos.T)
        d_z_cos = 1.0 - np.max(cos_sim_z, axis=1)
        
        acc_rate_cos = float(np.mean(d_te_cos <= tau_in_cos))
        frr_cos = float(np.mean(d_te_cos > tau_out_cos))
        unc_cos = float(np.mean((d_te_cos > tau_in_cos) & (d_te_cos <= tau_out_cos)))
        noise_fa_cos = float(np.mean(d_z_cos <= tau_in_cos))
        
        records.append({
            "fold": fold_idx,
            "method": "Cosine_Distance",
            "tau_in": round(tau_in_cos, 4),
            "tau_out": round(tau_out_cos, 4),
            "in_domain_acceptance": round(acc_rate_cos, 4),
            "uncertain_rate": round(unc_cos, 4),
            "false_rejection_rate": round(frr_cos, 4),
            "mean_test_dist": round(float(np.mean(d_te_cos)), 4),
            "noise_acceptance_rate": round(noise_fa_cos, 4),
            "noise_mean_dist": round(float(np.mean(d_z_cos)), 4)
        })
        
        # ----------------------------------------------------------------------
        # METHOD C: Shrinkage Mahalanobis Distance (Ledoit-Wolf)
        # ----------------------------------------------------------------------
        lw = LedoitWolf().fit(X_tr_sc)
        precision = lw.precision_
        
        def mahalanobis_min_dist(X_pts, centroids, prec):
            min_dists = []
            for pt in X_pts:
                diffs = pt - centroids
                d2 = np.sum((diffs @ prec) * diffs, axis=1)
                min_dists.append(np.sqrt(np.maximum(np.min(d2), 0.0)))
            return np.array(min_dists)
            
        d_tr_maha = mahalanobis_min_dist(X_tr_sc, centroids_euc, precision)
        tau_in_maha = float(np.percentile(d_tr_maha, 95))
        tau_out_maha = float(np.percentile(d_tr_maha, 99))
        
        d_te_maha = mahalanobis_min_dist(X_te_sc, centroids_euc, precision)
        d_z_maha = mahalanobis_min_dist(Z_std, centroids_euc, precision)
        
        acc_rate_maha = float(np.mean(d_te_maha <= tau_in_maha))
        frr_maha = float(np.mean(d_te_maha > tau_out_maha))
        unc_maha = float(np.mean((d_te_maha > tau_in_maha) & (d_te_maha <= tau_out_maha)))
        noise_fa_maha = float(np.mean(d_z_maha <= tau_in_maha))
        
        records.append({
            "fold": fold_idx,
            "method": "Shrinkage_Mahalanobis",
            "tau_in": round(tau_in_maha, 3),
            "tau_out": round(tau_out_maha, 3),
            "in_domain_acceptance": round(acc_rate_maha, 4),
            "uncertain_rate": round(unc_maha, 4),
            "false_rejection_rate": round(frr_maha, 4),
            "mean_test_dist": round(float(np.mean(d_te_maha)), 3),
            "noise_acceptance_rate": round(noise_fa_maha, 4),
            "noise_mean_dist": round(float(np.mean(d_z_maha)), 3)
        })
        
        # ----------------------------------------------------------------------
        # METHOD D: PCA Subspace Residual Distance (k=16)
        # ----------------------------------------------------------------------
        pca = PCA(n_components=16, random_state=42)
        pca.fit(X_tr_sc)
        
        def pca_residual_norm(X_pts):
            proj = pca.inverse_transform(pca.transform(X_pts))
            return np.linalg.norm(X_pts - proj, axis=1)
            
        d_tr_pca = pca_residual_norm(X_tr_sc)
        tau_in_pca = float(np.percentile(d_tr_pca, 95))
        tau_out_pca = float(np.percentile(d_tr_pca, 99))
        
        d_te_pca = pca_residual_norm(X_te_sc)
        d_z_pca = pca_residual_norm(Z_std)
        
        acc_rate_pca = float(np.mean(d_te_pca <= tau_in_pca))
        frr_pca = float(np.mean(d_te_pca > tau_out_pca))
        unc_pca = float(np.mean((d_te_pca > tau_in_pca) & (d_te_pca <= tau_out_pca)))
        noise_fa_pca = float(np.mean(d_z_pca <= tau_in_pca))
        
        records.append({
            "fold": fold_idx,
            "method": "PCA_Subspace_Residual_k16",
            "tau_in": round(tau_in_pca, 3),
            "tau_out": round(tau_out_pca, 3),
            "in_domain_acceptance": round(acc_rate_pca, 4),
            "uncertain_rate": round(unc_pca, 4),
            "false_rejection_rate": round(frr_pca, 4),
            "mean_test_dist": round(float(np.mean(d_te_pca)), 3),
            "noise_acceptance_rate": round(noise_fa_pca, 4),
            "noise_mean_dist": round(float(np.mean(d_z_pca)), 3)
        })

    df_records = pd.DataFrame(records)
    out_csv = EXP06E_DIR / "ood_algorithm_comparison.csv"
    df_records.to_csv(out_csv, index=False)
    print(f"\nSaved OOD algorithm comparison to {out_csv}")
    
    summary = df_records.groupby("method").agg({
        "in_domain_acceptance": ["mean", "std"],
        "uncertain_rate": ["mean"],
        "false_rejection_rate": ["mean"],
        "noise_acceptance_rate": ["mean", "max"],
        "noise_mean_dist": "mean",
        "mean_test_dist": "mean"
    }).round(4)
    
    print("\n" + "=" * 80)
    print("AGGREGATED 5-FOLD SUMMARY ACROSS CANDIDATE OOD ALGORITHMS")
    print("=" * 80)
    print(summary)

if __name__ == "__main__":
    main()
