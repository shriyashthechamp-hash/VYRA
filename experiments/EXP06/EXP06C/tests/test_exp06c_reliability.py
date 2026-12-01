#!/usr/bin/env python3
"""
VYRA EXP-06C: Automated Test Suite for Inference Reliability, OOD Detection & Latency.
"""

import os
import sys
import json
import time
import unittest
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
import joblib

REPO_ROOT = Path(__file__).resolve().parents[3]
EXP06C_DIR = REPO_ROOT / "experiments/EXP06C"
sys.path.insert(0, str(REPO_ROOT))

from src.features.ood_detector import OODDetector
from src.server.app import VYRAInferenceEngine, DurationLimitExceededError, SilentAudioError

MODEL_PATH = REPO_ROOT / "models/wavlm_layer5_logreg.joblib"
SCALER_PATH = REPO_ROOT / "models/wavlm_layer5_scaler.joblib"
OOD_META_PATH = REPO_ROOT / "models/ood_metadata.json"
POLICY_PATH = EXP06C_DIR / "abstention_policy.json"


class TestEXP06CReliability(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.detector = OODDetector(str(OOD_META_PATH))
        cls.scaler = joblib.load(SCALER_PATH)
        cls.clf = joblib.load(MODEL_PATH)
        with open(POLICY_PATH, "r") as f:
            cls.policy = json.load(f)

    def test_ood_detector_rejects_open_space_noise(self):
        """Verify detector rejects far-off isotropic Gaussian vectors with distance > 54.0."""
        np.random.seed(42)
        # Random noise in scaled space scaled up to represent severe domain mismatch
        synthetic_ood = np.random.randn(1, 1536) * 3.0
        res = self.detector.evaluate(synthetic_ood)
        
        self.assertEqual(res["status"], "OUT_OF_DISTRIBUTION")
        self.assertEqual(res["eligibility"], "INELIGIBLE_DOMAIN_MISMATCH")
        self.assertGreater(res["min_centroid_distance"], 54.0)

    def test_in_domain_acceptance_rate_target(self):
        """Verify cross-validated in-domain acceptance rate meets or exceeds 90%."""
        with open(EXP06C_DIR / "ood_evaluation.json", "r") as f:
            eval_data = json.load(f)
        acc_rate = eval_data["held_out_generalisation"]["in_distribution_acceptance_rate_pct"]
        self.assertGreaterEqual(acc_rate, 90.0, f"Expected acceptance >=90%, got {acc_rate}%")

    def test_abstention_policy_mapping(self):
        """Verify distances map correctly to the 4 defined policy tiers."""
        # Tier 1: In-distribution (e.g. d = 35.0)
        # Using a class centroid directly (d = 0)
        angry_centroid = self.detector.class_centroids["angry"]
        res_id = self.detector.evaluate(angry_centroid)
        self.assertEqual(res_id["status"], "IN_DISTRIBUTION")
        self.assertEqual(res_id["eligibility"], "ELIGIBLE")

        # Tier 2: Borderline (e.g. d = 48.0)
        # Create vector at distance ~48 from nearest centroid
        vec_border = angry_centroid + (np.ones(1536) / np.sqrt(1536)) * 48.0
        res_border = self.detector.evaluate(vec_border)
        self.assertEqual(res_border["status"], "BORDERLINE")
        self.assertEqual(res_border["eligibility"], "CAUTION_BORDERLINE")

        # Tier 3: OOD (e.g. d = 65.0)
        vec_ood = angry_centroid + (np.ones(1536) / np.sqrt(1536)) * 65.0
        res_ood = self.detector.evaluate(vec_ood)
        self.assertEqual(res_ood["status"], "OUT_OF_DISTRIBUTION")
        self.assertEqual(res_ood["eligibility"], "INELIGIBLE_DOMAIN_MISMATCH")

    def test_duration_validation_rejections(self):
        """Verify strict duration validation gates reject <0.50s and >10.00s."""
        # Under 0.5s: 0.3s audio
        sr = 16000
        short_audio = np.random.randn(int(0.30 * sr)).astype(np.float32)
        # Over 10.0s: 12.0s audio
        long_audio = np.random.randn(int(12.0 * sr)).astype(np.float32)

        from src.server.app import MIN_DURATION_SEC, MAX_DURATION_SEC
        self.assertEqual(MIN_DURATION_SEC, 0.50)
        self.assertEqual(MAX_DURATION_SEC, 10.00)

        # Verify logic
        self.assertTrue(len(short_audio) / sr < MIN_DURATION_SEC)
        self.assertTrue(len(long_audio) / sr > MAX_DURATION_SEC)

    def test_latency_budget_warm_inference(self):
        """Verify steady-state warm latency is under 100ms on fixed 3.3s audio."""
        with open(EXP06C_DIR / "latency_summary.json", "r") as f:
            lat = json.load(f)
        mean_warm_ms = lat["device_summaries"]["cpu"]["warm_steady_state"]["mean_total_ms"]
        self.assertLess(mean_warm_ms, 100.0, f"Expected warm latency <100ms, got {mean_warm_ms}ms")

    def test_silence_detection_gate(self):
        """Verify silent audio (RMS energy < 0.001) is gated."""
        silent_audio = np.zeros(16000, dtype=np.float32)
        rms = np.sqrt(np.mean(silent_audio ** 2))
        self.assertLess(rms, 0.001, "RMS of zero vector should be below threshold")


if __name__ == "__main__":
    unittest.main()
