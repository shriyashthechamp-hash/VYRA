"""
Forensic and Architectural Unit Tests for EXP-06B (Temporal Modelling)
"""

import os
import json
import unittest
import numpy as np
import pandas as pd
import torch

from experiments.EXP06B.run_exp06b_temporal import (
    TemporalCNN,
    TemporalAttentionPooling,
    compute_segment_pooling
)


class TestTemporalModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
        cls.exp06b_dir = os.path.join(cls.repo_root, "experiments", "EXP06B")

        # Load results JSON
        with open(os.path.join(cls.exp06b_dir, "results.json"), "r") as f:
            cls.results = json.load(f)

        # Load paired predictions
        cls.paired_df = pd.read_csv(os.path.join(cls.exp06b_dir, "paired_predictions.csv"))

        # Load fold metrics
        cls.fold_metrics = pd.read_csv(os.path.join(cls.exp06b_dir, "fold_metrics.csv"))

    def test_temporal_cnn_shapes_and_masking(self):
        """Verify that TemporalCNN correctly handles masked input and produces valid logits."""
        model = TemporalCNN(in_dim=768, num_classes=8)
        B, T = 4, 150
        x = torch.randn(B, T, 768)
        mask = torch.ones(B, T, dtype=torch.bool)
        mask[0, 80:] = False
        mask[1, 100:] = False

        out = model(x, mask)
        self.assertEqual(out.shape, (B, 8))
        self.assertTrue(torch.isfinite(out).all())

    def test_temporal_attention_shapes_and_masking(self):
        """Verify that TemporalAttentionPooling correctly handles masked input."""
        model = TemporalAttentionPooling(in_dim=768, num_classes=8)
        B, T = 4, 150
        x = torch.randn(B, T, 768)
        mask = torch.ones(B, T, dtype=torch.bool)
        mask[2, 50:] = False

        out = model(x, mask)
        self.assertEqual(out.shape, (B, 8))
        self.assertTrue(torch.isfinite(out).all())

    def test_segment_pooling_dimensions(self):
        """Verify segment pooling dimensionality across K=1..4."""
        dummy_frames = [torch.randn(100, 768) for _ in range(5)]
        feat_k2_mean = compute_segment_pooling(dummy_frames, K=2, pooling_type="mean")
        feat_k2_concat = compute_segment_pooling(dummy_frames, K=2, pooling_type="concat")
        feat_k4_concat = compute_segment_pooling(dummy_frames, K=4, pooling_type="concat")

        self.assertEqual(feat_k2_mean.shape, (5, 2 * 768))
        self.assertEqual(feat_k2_concat.shape, (5, 2 * 1536))
        self.assertEqual(feat_k4_concat.shape, (5, 4 * 1536))

    def test_paired_predictions_consistency(self):
        """Verify that paired predictions match reported accuracy in results.json."""
        models = ["L5_Global_Concat", "L5_Temporal_CNN", "Nested_Temporal_Selection"]
        for m in models:
            pred_col = f"pred_{m}"
            self.assertIn(pred_col, self.paired_df.columns)
            acc_calc = (self.paired_df[pred_col] == self.paired_df["true_emotion"]).mean() * 100
            acc_rep = self.results["model_summaries"][m]["accuracy"]
            self.assertAlmostEqual(acc_calc, acc_rep, places=1)

    def test_temporal_improvement_insignificant(self):
        """
        Forensic check: Verify that the 95% bootstrap CI of (TemporalCNN - GlobalConcat)
        crosses zero, confirming no statistically significant advantage.
        """
        boot_info = self.results["bootstrap_vs_l5_concat"]["L5_Temporal_CNN"]
        ci_low = boot_info["ci_95_low"]
        ci_high = boot_info["ci_95_high"]
        self.assertLess(ci_low, 0.0, f"Expected CI lower bound < 0, got {ci_low}")
        self.assertGreater(ci_high, 0.0, f"Expected CI upper bound > 0, got {ci_high}")

    def test_zero_actor_leakage_across_folds(self):
        """Verify that all 24 actors are partitioned strictly across the 5 outer folds."""
        fold_actors = {}
        for f in range(1, 6):
            f_actors = set(self.paired_df.loc[self.paired_df["cv_fold"] == f, "actor_id"].unique())
            fold_actors[f] = f_actors

        all_seen = set()
        for f, acts in fold_actors.items():
            overlap = all_seen.intersection(acts)
            self.assertEqual(len(overlap), 0, f"Actor overlap detected in fold {f}: {overlap}")
            all_seen.update(acts)

        self.assertEqual(len(all_seen), 24, "Missing actors across CV folds.")


if __name__ == "__main__":
    unittest.main()
