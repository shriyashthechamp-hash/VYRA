#!/usr/bin/env python3
"""
Unit tests for the VYRA offline inference pipeline (scripts/predict_audio.py).
"""

import os
import sys
import unittest
import numpy as np
import soundfile as sf
import joblib

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from scripts.predict_audio import load_and_preprocess_audio, run_prediction

class TestInferencePipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models_dir = "models"
        cls.model_path = os.path.join(cls.models_dir, "wavlm_logreg_exp03.joblib")
        cls.scaler_path = os.path.join(cls.models_dir, "wavlm_scaler_exp03.joblib")
        cls.label_path = os.path.join(cls.models_dir, "label_mapping.json")
        
        # Temporary test audio
        cls.test_wav = "tests/test_temp_audio.wav"
        cls.empty_wav = "tests/test_temp_empty.wav"
        cls.corrupt_wav = "tests/test_temp_corrupt.wav"
        
        sr = 16000
        dur = 0.5
        t = np.linspace(0, dur, int(sr * dur), endpoint=False)
        audio = 0.5 * np.sin(2 * np.pi * 220 * t)
        sf.write(cls.test_wav, audio, sr)
        
        with open(cls.empty_wav, "w") as f:
            pass
            
        with open(cls.corrupt_wav, "w") as f:
            f.write("NOT_A_WAV_FILE")

    @classmethod
    def tearDownClass(cls):
        for p in [cls.test_wav, cls.empty_wav, cls.corrupt_wav]:
            if os.path.exists(p):
                os.remove(p)

    def test_model_artifacts_exist(self):
        self.assertTrue(os.path.exists(self.model_path), "Model joblib does not exist.")
        self.assertTrue(os.path.exists(self.scaler_path), "Scaler joblib does not exist.")
        self.assertTrue(os.path.exists(self.label_path), "Label mapping JSON does not exist.")

    def test_scaler_and_model_shapes(self):
        scaler = joblib.load(self.scaler_path)
        clf = joblib.load(self.model_path)
        
        self.assertEqual(scaler.mean_.shape[0], 1536)
        self.assertEqual(clf.coef_.shape[1], 1536)
        self.assertEqual(len(clf.classes_), 8)

    def test_audio_preprocessing_valid(self):
        y, meta = load_and_preprocess_audio(self.test_wav)
        self.assertEqual(meta["target_sample_rate_hz"], 16000)
        self.assertTrue(np.all(np.isfinite(y)))
        self.assertAlmostEqual(float(np.max(np.abs(y))), 1.0, places=4)

    def test_empty_audio_raises_error(self):
        with self.assertRaises(ValueError):
            load_and_preprocess_audio(self.empty_wav)

    def test_corrupt_audio_raises_error(self):
        with self.assertRaises(ValueError):
            load_and_preprocess_audio(self.corrupt_wav)

if __name__ == "__main__":
    unittest.main()
