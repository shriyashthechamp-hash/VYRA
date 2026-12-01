"""
Automated Integration Tests for the VYRA Production HTTP Server & Inference Engine.
"""

import os
import sys
import unittest
import urllib.request
import urllib.error
import json

SERVER_URL = "http://localhost:8008"
SAMPLE_WAV = "datasets/raw/ravdess/Audio_Speech_Actors_01-24/Actor_01/03-01-05-01-01-01-01.wav"


class TestVYRAServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Verify server is up
        try:
            with urllib.request.urlopen(f"{SERVER_URL}/health", timeout=3) as resp:
                data = json.loads(resp.read().decode())
                assert data["status"] == "HEALTHY"
        except Exception as e:
            raise unittest.SkipTest(f"VYRA server not reachable at {SERVER_URL}: {e}")

    def test_health_endpoint(self):
        with urllib.request.urlopen(f"{SERVER_URL}/health") as resp:
            self.assertEqual(resp.status, 200)
            data = json.loads(resp.read().decode())
            self.assertEqual(data["status"], "HEALTHY")
            self.assertTrue(data["model_loaded"])

    def test_model_info_endpoint(self):
        with urllib.request.urlopen(f"{SERVER_URL}/model-info") as resp:
            self.assertEqual(resp.status, 200)
            data = json.loads(resp.read().decode())
            self.assertEqual(data["layer_index"], 5)
            self.assertEqual(data["feature_dim"], 1536)
            self.assertEqual(len(data["classes"]), 8)
            self.assertIn("angry", data["classes"])

    def test_predict_real_audio(self):
        self.assertTrue(os.path.exists(SAMPLE_WAV), f"Sample file missing: {SAMPLE_WAV}")
        with open(SAMPLE_WAV, "rb") as f:
            audio_bytes = f.read()

        req = urllib.request.Request(
            f"{SERVER_URL}/predict",
            data=audio_bytes,
            headers={"Content-Type": "audio/wav"}
        )
        with urllib.request.urlopen(req) as resp:
            self.assertEqual(resp.status, 200)
            data = json.loads(resp.read().decode())
            self.assertEqual(data["status"], "SUCCESS")
            self.assertEqual(data["prediction"]["predicted_class"], "angry")
            probs = data["prediction"]["probabilities"]
            self.assertEqual(len(probs), 8)
            self.assertAlmostEqual(sum(probs.values()), 1.0, places=2)
            self.assertEqual(len(data["audio"]["waveform_envelope"]), 100)

    def test_predict_empty_audio_returns_400(self):
        req = urllib.request.Request(
            f"{SERVER_URL}/predict",
            data=b"",
            headers={"Content-Type": "audio/wav"}
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req)
        self.assertEqual(ctx.exception.code, 400)
        err_data = json.loads(ctx.exception.read().decode())
        self.assertEqual(err_data["error_type"], "VALIDATION_ERROR")

    def test_predict_corrupt_audio_returns_400(self):
        req = urllib.request.Request(
            f"{SERVER_URL}/predict",
            data=b"INVALID_HEADER_NOT_A_WAV",
            headers={"Content-Type": "audio/wav"}
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req)
        self.assertEqual(ctx.exception.code, 400)
        err_data = json.loads(ctx.exception.read().decode())
        self.assertEqual(err_data["error_type"], "VALIDATION_ERROR")

    def test_history_endpoint(self):
        with urllib.request.urlopen(f"{SERVER_URL}/history") as resp:
            self.assertEqual(resp.status, 200)
            data = json.loads(resp.read().decode())
            self.assertIn("history", data)
            self.assertGreaterEqual(len(data["history"]), 1)


if __name__ == "__main__":
    unittest.main()
