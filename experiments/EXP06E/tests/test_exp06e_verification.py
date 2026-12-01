import unittest
import json
import pandas as pd
from pathlib import Path

EXP06E_DIR = Path(__file__).resolve().parent.parent

class TestEXP06EVerification(unittest.TestCase):
    def test_reconciled_folds(self):
        with open(EXP06E_DIR / "fold_provenance_audit.json") as f:
            audit = json.load(f)
        self.assertEqual(len(audit["canonical_folds"]), 5)
        self.assertEqual(audit["canonical_folds"][0]["test_actors"], [1, 2, 3, 4, 5])
        self.assertEqual(audit["canonical_folds"][4]["test_actors"], [21, 22, 23, 24])
        self.assertEqual(audit["verification_status"], "RECONCILED_AND_CONFIRMED")

    def test_acoustic_integrity_results(self):
        df = pd.read_csv(EXP06E_DIR / "acoustic_integrity_results.csv")
        self.assertGreaterEqual(len(df), 12)
        # Silence must be invalid
        silence_row = df[df["test_case"] == "01_digital_silence"].iloc[0]
        self.assertEqual(silence_row["proposed_status"], "INVALID_AUDIO")
        # Stationary noise must be NO_SPEECH_DETECTED
        noise_row = df[df["test_case"] == "04_stationary_gaussian_noise"].iloc[0]
        self.assertEqual(noise_row["proposed_status"], "NO_SPEECH_DETECTED")
        # Normal speech must pass with bounded gain <= 8.0
        speech_row = df[df["test_case"] == "07_normal_speech_neutral"].iloc[0]
        self.assertEqual(speech_row["proposed_status"], "PASSED")
        self.assertLessEqual(speech_row["safe_amp_factor"], 8.0)

    def test_ood_algorithm_comparison(self):
        df = pd.read_csv(EXP06E_DIR / "ood_algorithm_comparison.csv")
        # Cosine distance must have 0.0% noise acceptance and >90% in-domain acceptance
        cos_df = df[df["method"] == "Cosine_Distance"]
        self.assertEqual(len(cos_df), 5)
        self.assertGreater(cos_df["in_domain_acceptance"].mean(), 0.90)
        self.assertEqual(cos_df["noise_acceptance_rate"].mean(), 0.0)
        
        # Euclidean must show vulnerability on isotropic noise
        euc_df = df[df["method"] == "Euclidean_Centroid"]
        self.assertEqual(euc_df["noise_acceptance_rate"].mean(), 1.0)

    def test_challenge_manifest_and_predictions(self):
        df_manifest = pd.read_csv(EXP06E_DIR / "challenge_manifest.csv")
        df_preds = pd.read_csv(EXP06E_DIR / "challenge_predictions.csv")
        self.assertEqual(len(df_manifest), len(df_preds))
        
        # Digital silence rejected before WavLM
        silence_pred = df_preds[df_preds["file_name"] == "01_digital_silence.wav"].iloc[0]
        self.assertFalse(silence_pred["processed_by_wavlm"])
        self.assertEqual(silence_pred["recommended_tier"], "INVALID_AUDIO")
        
        # 15s narration rejected by duration check
        long_pred = df_preds[df_preds["file_name"] == "08_long_form_narration_15s.wav"].iloc[0]
        self.assertFalse(long_pred["processed_by_wavlm"])
        self.assertEqual(long_pred["recommended_tier"], "INVALID_AUDIO")
        
        # In-domain speech accepted
        id_pred = df_preds[df_preds["file_name"] == "12_in_domain_ravdess_actor24_angry.wav"].iloc[0]
        self.assertTrue(id_pred["processed_by_wavlm"])
        self.assertEqual(id_pred["recommended_tier"], "IN_DISTRIBUTION")

    def test_plots_exist(self):
        plots = [
            "coverage_vs_error_tradeoff.png",
            "cosine_distance_distributions.png",
            "actor_acceptance_variance.png"
        ]
        for p in plots:
            fp = EXP06E_DIR / "plots" / p
            self.assertTrue(fp.exists())
            self.assertGreater(fp.stat().st_size, 10000)

if __name__ == "__main__":
    unittest.main()
