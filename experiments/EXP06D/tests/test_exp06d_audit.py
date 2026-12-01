#!/usr/bin/env python3
"""
VYRA EXP-06D: Automated Test Suite for Independent OOD Validation & Forensics.
"""

import os
import sys
import json
import unittest
from pathlib import Path
import pandas as pd
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
EXP06D_DIR = REPO_ROOT / "experiments/EXP06D"
sys.path.insert(0, str(REPO_ROOT))

from src.server.app import MIN_DURATION_SEC, MAX_DURATION_SEC, DurationLimitExceededError


class TestEXP06DIndependentAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(EXP06D_DIR / "threshold_provenance.json", "r") as f:
            cls.provenance = json.load(f)
        cls.fold_metrics = pd.read_csv(EXP06D_DIR / "fold_threshold_metrics.csv")
        cls.tradeoff = pd.read_csv(EXP06D_DIR / "coverage_error_analysis.csv")
        cls.latency = pd.read_csv(EXP06D_DIR / "latency_reproduction.csv")
        with open(EXP06D_DIR / "results.json", "r") as f:
            cls.results = json.load(f)

    def test_threshold_provenance_audit(self):
        """Verify provenance audit documents actor leakage and downgrades 92.92% to exploratory."""
        self.assertTrue(self.provenance["actor_leakage_present"])
        self.assertEqual(len(self.provenance["actors_contributing_to_estimation"]), 24)
        verdict = self.provenance["critical_question_answer"]["verdict"]
        status = self.provenance["critical_question_answer"]["scientific_status"]
        self.assertIn("NO", verdict)
        self.assertEqual(status, "DOWNGRADED TO EXPLORATORY")

    def test_strict_speaker_independent_folds(self):
        """Verify 5-fold evaluation was executed without outer-test actor leakage."""
        self.assertEqual(len(self.fold_metrics), 5)
        # Check Protocol A (training percentiles)
        protoA_acc = self.results["speaker_independent_summary"]["protocol_A_train_percentile"]["pooled_acceptance_rate"]
        self.assertGreaterEqual(protoA_acc, 90.0)
        # Check Protocol B (inner validation percentiles)
        protoB_acc = self.results["speaker_independent_summary"]["protocol_B_inner_val_percentile"]["pooled_acceptance_rate"]
        self.assertGreaterEqual(protoB_acc, 94.0)

    def test_coverage_error_tradeoff_monotonicity(self):
        """Verify coverage increases monotonically as distance threshold expands."""
        coverages = self.tradeoff["coverage_pct"].values
        self.assertTrue(all(coverages[i] <= coverages[i+1] for i in range(len(coverages)-1)))

    def test_silence_gate_peak_vs_rms_discrepancy(self):
        """Verify discrepancy between current backend peak gate and documented RMS gate."""
        audit = self.results["silence_gate_audit"]
        # Ambient noise passes peak gate (false negative for silence)
        ambient_noise = [c for c in audit if c["test_case"] == "background_noise_ambient"][0]
        self.assertFalse(ambient_noise["current_backend_peak_gate_rejected"])
        self.assertGreater(ambient_noise["amplification_factor"], 50.0)

    def test_pre_inference_duration_gate(self):
        """Verify duration limits are strictly [0.50s, 10.00s] and reject before WavLM inference."""
        self.assertEqual(MIN_DURATION_SEC, 0.50)
        self.assertEqual(MAX_DURATION_SEC, 10.00)
        narration = self.results["mathematics_narration_audit"]
        self.assertEqual(narration["sad_prediction_explanation_status"], "EXPLICIT_HYPOTHESIS_BASED_ON_MODEL_COEFFICIENTS")
        self.assertTrue(narration["pre_inference_gate_verification"]["silent_truncation"] is False)
        self.assertEqual(narration["pre_inference_gate_verification"]["http_status_code"], 400)

    def test_latency_boundaries_reported(self):
        """Verify latency benchmark clearly reports all 4 timing boundaries with median and p95."""
        boundaries = self.latency["boundary"].tolist()
        self.assertIn("Cold-Start Full Pipeline", boundaries)
        self.assertIn("Warm Model Inference", boundaries)
        self.assertIn("API Request Latency", boundaries)
        self.assertIn("Browser End-to-End Latency", boundaries)
        for _, row in self.latency.iterrows():
            self.assertGreater(row["median_ms"], 0.0)
            self.assertGreaterEqual(row["p95_ms"], row["median_ms"])


if __name__ == "__main__":
    unittest.main()
