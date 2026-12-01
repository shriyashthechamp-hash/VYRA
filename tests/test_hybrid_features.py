#!/usr/bin/env python3
"""
Unit tests for hybrid feature construction (EXP-04).
"""

import os
import sys
import unittest
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.features.hybrid_features import (
    load_all_representations,
    extract_prosody_4_single,
    PROSODY_4_NAMES
)

class TestHybridFeatures(unittest.TestCase):
    def test_load_all_representations(self):
        reps, df, classes = load_all_representations()
        
        self.assertEqual(len(df), 1440)
        self.assertEqual(len(classes), 8)
        
        self.assertEqual(reps["Handcrafted_77d"].shape, (1440, 77))
        self.assertEqual(reps["WavLM_Mean_768d"].shape, (1440, 768))
        self.assertEqual(reps["WavLM_Concat_1536d"].shape, (1440, 1536))
        self.assertEqual(reps["Prosody_4d"].shape, (1440, 4))
        self.assertEqual(reps["Hybrid_Mean_Prosody_772d"].shape, (1440, 772))
        self.assertEqual(reps["Hybrid_Concat_Prosody_1540d"].shape, (1440, 1540))
        
        for k, v in reps.items():
            self.assertTrue(np.all(np.isfinite(v)), f"Non-finite values found in {k}")

    def test_extract_prosody_4_single(self):
        sr = 16000
        dur = 0.5
        t = np.linspace(0, dur, int(sr * dur), endpoint=False)
        y = 0.5 * np.sin(2 * np.pi * 200 * t)
        
        p = extract_prosody_4_single(y, sr=sr)
        self.assertEqual(p.shape, (4,))
        self.assertTrue(np.all(np.isfinite(p)))
        self.assertGreater(p[1], 0.0) # rms_median > 0
        self.assertGreater(p[3], 0.0) # spec_flux_mean > 0

    def test_empty_audio_prosody(self):
        p = extract_prosody_4_single(np.zeros(100), sr=16000)
        self.assertEqual(p.shape, (4,))
        self.assertTrue(np.all(np.isfinite(p)))
        self.assertEqual(p[0], 0.0)

if __name__ == "__main__":
    unittest.main()
