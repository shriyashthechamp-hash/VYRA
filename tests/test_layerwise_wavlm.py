#!/usr/bin/env python3
"""
Unit tests for Layerwise WavLM Extractor (EXP-05).
"""

import os
import sys
import unittest
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.features.layerwise_wavlm import LayerwiseWavLMExtractor, NUM_LAYERS

class TestLayerwiseWavLM(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.extractor = LayerwiseWavLMExtractor(device="cpu")
        sr = 16000
        dur = 0.5
        t = np.linspace(0, dur, int(sr * dur), endpoint=False)
        cls.dummy_audio = (0.5 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)

    def test_num_layers(self):
        self.assertEqual(NUM_LAYERS, 13)

    def test_extract_single_shapes(self):
        means, stds, concats, segs = self.extractor.extract_single(self.dummy_audio)
        
        self.assertEqual(len(means), 13)
        self.assertEqual(len(stds), 13)
        self.assertEqual(len(concats), 13)
        self.assertEqual(len(segs), 13)
        
        for l in range(NUM_LAYERS):
            self.assertEqual(means[l].shape, (768,))
            self.assertEqual(stds[l].shape, (768,))
            self.assertEqual(concats[l].shape, (1536,))
            self.assertEqual(segs[l][2].shape, (1536,))
            self.assertEqual(segs[l][3].shape, (2304,))
            self.assertEqual(segs[l][4].shape, (3072,))
            
            self.assertTrue(np.all(np.isfinite(means[l])))
            self.assertTrue(np.all(np.isfinite(stds[l])))
            self.assertTrue(np.all(np.isfinite(concats[l])))

if __name__ == "__main__":
    unittest.main()
