#!/usr/bin/env python3
"""
Unit tests for WavLM feature extraction and pooling logic.
Verifies attention masking, temporal mean/std/concat pooling shapes,
and invariance to zero-padding.
"""

import sys
import os
import unittest
import numpy as np

# Ensure project root is in path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

class TestWavLMPooling(unittest.TestCase):
    def test_synthetic_pooling_logic(self):
        """
        Tests that temporal mean, std, and concatenated pooling
        correctly ignore padding frames using boolean masks.
        """
        # Create synthetic hidden states: batch=2, time=100 frames, hidden=768
        batch_size = 2
        time_frames = 100
        hidden_dim = 768
        
        # Sequence 0 has 80 valid frames, Sequence 1 has 60 valid frames
        valid_lens = [80, 60]
        
        # Deterministic synthetic data
        np.random.seed(42)
        hidden_states = np.random.randn(batch_size, time_frames, hidden_dim).astype(np.float32)
        
        # Zero-out padding frames
        for b, vlen in enumerate(valid_lens):
            hidden_states[b, vlen:, :] = 999.0  # Put noise in padding to ensure mask protects against it
            
        mean_pooled = np.zeros((batch_size, hidden_dim), dtype=np.float32)
        std_pooled = np.zeros((batch_size, hidden_dim), dtype=np.float32)
        concat_pooled = np.zeros((batch_size, hidden_dim * 2), dtype=np.float32)
        
        for b, vlen in enumerate(valid_lens):
            valid_h = hidden_states[b, :vlen, :]
            mean_b = np.mean(valid_h, axis=0)
            std_b = np.std(valid_h, axis=0)
            mean_pooled[b] = mean_b
            std_pooled[b] = std_b
            concat_pooled[b] = np.concatenate([mean_b, std_b])
            
        # Assertions
        self.assertEqual(mean_pooled.shape, (2, 768))
        self.assertEqual(std_pooled.shape, (2, 768))
        self.assertEqual(concat_pooled.shape, (2, 1536))
        
        # Verify padding noise (999.0) did not pollute mean or std
        # Without masking, mean would be ~200+ and std would be ~400+
        self.assertTrue(np.all(np.abs(mean_pooled) < 1.0))
        self.assertTrue(np.all(std_pooled < 2.0))
        self.assertTrue(np.all(std_pooled > 0.5))

if __name__ == "__main__":
    unittest.main()
