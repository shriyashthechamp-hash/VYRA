"""
Unit and Forensic Verification Tests for EXP-06A
"""
import os
import json
import unittest
import numpy as np
import pandas as pd


class TestForensicValidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
        cls.exp06_dir = os.path.join(cls.repo_root, "experiments", "EXP06")
        
        # Load protocol JSON
        protocol_path = os.path.join(cls.exp06_dir, "validation_protocol.json")
        with open(protocol_path, "r") as f:
            cls.protocol = json.load(f)
            
        # Load paired predictions
        pred_path = os.path.join(cls.exp06_dir, "paired_predictions.csv")
        cls.paired_df = pd.read_csv(pred_path)
        
        # Load fold metrics
        fold_metrics_path = os.path.join(cls.exp06_dir, "fold_metrics.csv")
        cls.fold_metrics_df = pd.read_csv(fold_metrics_path)

    def test_zero_actor_leakage_outer_folds(self):
        """Verify that no actor appears in both train and test across any outer fold."""
        outer_folds = self.protocol["outer_folds"]
        all_actors = set()
        for f_key, f_info in outer_folds.items():
            train_actors = set(f_info["train_actor_ids"])
            test_actors = set(f_info["test_actor_ids"])
            overlap = train_actors.intersection(test_actors)
            self.assertEqual(len(overlap), 0, f"Actor leakage in {f_key}: {overlap}")
            all_actors.update(test_actors)
            
        self.assertEqual(len(all_actors), 24, "Not all 24 actors are represented across folds.")

    def test_nested_cv_inner_folds_no_test_leakage(self):
        """Verify that outer test actors never appear in any inner training or validation fold."""
        outer_folds = self.protocol["outer_folds"]
        for f_key, f_info in outer_folds.items():
            test_actors = set(f_info["test_actor_ids"])
            for inner_k, inner_f in f_info["inner_validation_splits"].items():
                inner_train = set(inner_f["inner_train_actor_ids"])
                inner_val = set(inner_f["inner_val_actor_ids"])
                self.assertEqual(len(test_actors.intersection(inner_train)), 0)
                self.assertEqual(len(test_actors.intersection(inner_val)), 0)
                self.assertEqual(len(inner_train.intersection(inner_val)), 0)

    def test_nested_cv_metrics_reproducibility(self):
        """Verify that Nested CV reproduction exactly matches EXP-05 reported headline."""
        col = "pred_Nested_CV_LayerSelect"
        nested_acc = (self.paired_df[col] == self.paired_df["true_emotion"]).mean() * 100
        
        # Compute UAR
        classes = sorted(self.paired_df["true_emotion"].unique())
        recalls = []
        for c in classes:
            mask = self.paired_df["true_emotion"] == c
            rec = (self.paired_df.loc[mask, col] == c).mean()
            recalls.append(rec)
        nested_uar = np.mean(recalls) * 100
        
        self.assertAlmostEqual(nested_acc, 76.32, places=1)
        self.assertAlmostEqual(nested_uar, 76.43, places=1)

    def test_temporal_segmentation_statistical_insignificance(self):
        """
        Verify that Layer 6 K=4 temporal pooling is NOT statistically significant over K=1 global mean.
        The 95% bootstrap confidence interval of (K4 - K1) must cross zero.
        """
        actors = sorted(self.paired_df["actor_id"].unique())
        k1_uars = []
        k4_uars = []
        for a in actors:
            a_df = self.paired_df[self.paired_df["actor_id"] == a]
            classes = a_df["true_emotion"].unique()
            k1_rec = np.mean([(a_df[a_df["true_emotion"] == c]["pred_Layer_06_K1_GlobalMean_768d"] == c).mean() for c in classes])
            k4_rec = np.mean([(a_df[a_df["true_emotion"] == c]["pred_Layer_06_K4_Segments_3072d"] == c).mean() for c in classes])
            k1_uars.append(k1_rec)
            k4_uars.append(k4_rec)
            
        diffs = np.array(k4_uars) - np.array(k1_uars)
        se = np.std(diffs, ddof=1) / np.sqrt(len(diffs))
        mean_diff = np.mean(diffs)
        ci_lower = mean_diff - 1.96 * se
        ci_upper = mean_diff + 1.96 * se
        self.assertLess(ci_lower, 0.0, f"CI lower bound {ci_lower} unexpectedly > 0")
        self.assertGreater(ci_upper, 0.0, f"CI upper bound {ci_upper} unexpectedly < 0")

    def test_layer5_vs_layer12_statistical_significance(self):
        """Verify that Layer 5 is significantly superior to Layer 12 (CI strictly > 0)."""
        actors = sorted(self.paired_df["actor_id"].unique())
        l5_uars = []
        l12_uars = []
        for a in actors:
            a_df = self.paired_df[self.paired_df["actor_id"] == a]
            classes = a_df["true_emotion"].unique()
            l5_rec = np.mean([(a_df[a_df["true_emotion"] == c]["pred_Layer_05_Concat_1536d"] == c).mean() for c in classes])
            l12_rec = np.mean([(a_df[a_df["true_emotion"] == c]["pred_Layer_12_Concat_1536d"] == c).mean() for c in classes])
            l5_uars.append(l5_rec)
            l12_uars.append(l12_rec)
            
        diffs = np.array(l5_uars) - np.array(l12_uars)
        se = np.std(diffs, ddof=1) / np.sqrt(len(diffs))
        mean_diff = np.mean(diffs)
        ci_lower = mean_diff - 1.96 * se
        self.assertGreater(ci_lower, 0.05, "Layer 5 improvement over Layer 12 should be strongly positive (>5%).")

    def test_confusion_count_bilateral_symmetry(self):
        """Verify that the reported drop in 'Sad vs Calm' confusions is indeed the bidirectional sum."""
        y_true = self.paired_df["true_emotion"]
        p_l12 = self.paired_df["pred_Layer_12_Concat_1536d"]
        p_l5 = self.paired_df["pred_Layer_05_Concat_1536d"]
        
        # Layer 12
        l12_sad_as_calm = ((y_true == "sad") & (p_l12 == "calm")).sum()
        l12_calm_as_sad = ((y_true == "calm") & (p_l12 == "sad")).sum()
        self.assertEqual(l12_sad_as_calm + l12_calm_as_sad, 54)
        
        # Layer 5
        l5_sad_as_calm = ((y_true == "sad") & (p_l5 == "calm")).sum()
        l5_calm_as_sad = ((y_true == "calm") & (p_l5 == "sad")).sum()
        self.assertEqual(l5_sad_as_calm + l5_calm_as_sad, 44)


if __name__ == "__main__":
    unittest.main()
