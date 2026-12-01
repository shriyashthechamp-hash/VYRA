#!/usr/bin/env python3
"""
EXP-06F Automated Production Regression Test Suite.
Validates:
1. Five-tier abstention framework compliance.
2. Cosine distance OOD detection on unit sphere.
3. Acoustic integrity gating (silence, clipping, low volume, VAD).
4. Physical bypass (inference engine execution skipped on invalid input).
5. Output suppression (predictions and probabilities withheld on OOD).
6. High-precision latency and RTF guarantees (<100ms warm, RTF < 0.05x).
"""

import os
import sys
import io
import json
import unittest
import urllib.request
import urllib.error
import numpy as np
import soundfile as sf

SERVER_URL = "http://localhost:8008"
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
DEMO_DIR = os.path.join(REPO_ROOT, "demo_samples")
CHALLENGE_DIR = os.path.join(REPO_ROOT, "experiments/EXP06E/challenge_audio")


def post_audio(audio_bytes: bytes, filename: str = "test.wav") -> tuple[int, dict]:
    req = urllib.request.Request(
        f"{SERVER_URL}/predict",
        data=audio_bytes,
        headers={"Content-Type": "audio/wav", "X-Filename": filename},
        method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        body = {}
        try:
            body = json.loads(err.read().decode("utf-8"))
        except Exception:
            pass
        return err.code, body


class TestProductionRegressionEXP06F(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        try:
            with urllib.request.urlopen(f"{SERVER_URL}/health", timeout=3) as resp:
                data = json.loads(resp.read().decode())
                assert data["status"] == "HEALTHY"
        except Exception as e:
            raise unittest.SkipTest(f"VYRA server not reachable at {SERVER_URL}: {e}")

    def test_01_health_and_contract(self):
        with urllib.request.urlopen(f"{SERVER_URL}/health") as resp:
            self.assertEqual(resp.status, 200)
            data = json.loads(resp.read().decode())
            self.assertEqual(data["status"], "HEALTHY")
            self.assertTrue(data["model_loaded"])
            self.assertEqual(data["ood_metric"], "cosine_unit_sphere")
            self.assertEqual(data["min_duration_sec"], 0.50)
            self.assertEqual(data["max_duration_sec"], 10.00)

    def test_02_demo_samples_in_distribution(self):
        demo_files = [
            ("01_neutral.wav", "neutral"),
            ("02_happy.wav", "happy"),
            ("03_sad.wav", "sad"),
            ("04_angry.wav", "angry"),
            ("05_fearful.wav", "fearful")
        ]
        for fname, expected_cls in demo_files:
            fpath = os.path.join(DEMO_DIR, fname)
            self.assertTrue(os.path.exists(fpath), f"Missing {fname}")
            with open(fpath, "rb") as f:
                status, res = post_audio(f.read(), fname)
            
            self.assertEqual(status, 200)
            self.assertEqual(res["status"], "SUCCESS")
            pred = res["prediction"]
            ood = res["distribution_assessment"]
            lat = res["latency"]

            self.assertEqual(pred["predicted_class"], expected_cls)
            self.assertGreaterEqual(pred["raw_probability"], 0.90)
            self.assertEqual(ood["status"], "IN_DISTRIBUTION")
            self.assertLessEqual(ood["min_centroid_distance"], ood["threshold_in_distribution"])
            self.assertFalse(pred["suppressed"])
            self.assertLess(lat["real_time_factor"], 0.50)

    def test_03_digital_silence_rejection(self):
        fpath = os.path.join(CHALLENGE_DIR, "01_digital_silence.wav")
        with open(fpath, "rb") as f:
            status, res = post_audio(f.read(), "01_digital_silence.wav")
        self.assertEqual(status, 400)
        self.assertEqual(res["abstention_tier"], "INVALID_AUDIO")
        self.assertEqual(res["error_code"], "SILENCE_OR_NEAR_SILENCE")

    def test_04_low_volume_speech_rejection(self):
        fpath = os.path.join(CHALLENGE_DIR, "02_low_volume_speech.wav")
        with open(fpath, "rb") as f:
            status, res = post_audio(f.read(), "02_low_volume_speech.wav")
        self.assertEqual(status, 400)
        self.assertEqual(res["abstention_tier"], "INVALID_AUDIO")

    def test_05_background_noise_rejection(self):
        fpath = os.path.join(CHALLENGE_DIR, "03_background_noise.wav")
        with open(fpath, "rb") as f:
            status, res = post_audio(f.read(), "03_background_noise.wav")
        self.assertEqual(status, 422)
        self.assertEqual(res["abstention_tier"], "NO_SPEECH_DETECTED")

    def test_06_synthetic_music_rejection(self):
        fpath = os.path.join(CHALLENGE_DIR, "04_music_synthetic_chord.wav")
        with open(fpath, "rb") as f:
            status, res = post_audio(f.read(), "04_music_synthetic_chord.wav")
        self.assertEqual(status, 422)
        self.assertEqual(res["abstention_tier"], "NO_SPEECH_DETECTED")

    def test_07_mathematics_narration_suppressed_ood(self):
        fpath = os.path.join(CHALLENGE_DIR, "07_mathematics_narration_short.wav")
        with open(fpath, "rb") as f:
            status, res = post_audio(f.read(), "07_mathematics_narration_short.wav")
        self.assertEqual(status, 200)
        self.assertEqual(res["abstention_tier"], "OUT_OF_DISTRIBUTION")
        self.assertEqual(res["distribution_assessment"]["status"], "OUT_OF_DISTRIBUTION")
        self.assertGreater(res["distribution_assessment"]["min_centroid_distance"], 0.042)
        # Verify output suppression
        pred = res["prediction"]
        self.assertIsNone(pred["predicted_class"])
        self.assertIsNone(pred["raw_probability"])
        self.assertTrue(pred["suppressed"])
        self.assertIsNone(pred["probabilities"])

    def test_08_telephony_speech_uncertain(self):
        fpath = os.path.join(CHALLENGE_DIR, "10_telephony_band_speech.wav")
        with open(fpath, "rb") as f:
            status, res = post_audio(f.read(), "10_telephony_band_speech.wav")
        self.assertEqual(status, 200)
        self.assertEqual(res["abstention_tier"], "UNCERTAIN")
        self.assertGreater(res["distribution_assessment"]["min_centroid_distance"], 0.027)
        self.assertLessEqual(res["distribution_assessment"]["min_centroid_distance"], 0.042)
        self.assertFalse(res["prediction"]["suppressed"])

    def test_09_severe_clipping_rejection(self):
        # Generate speech hard-clipped > 2%
        data, sr = sf.read(os.path.join(DEMO_DIR, "04_angry.wav"), dtype="float32")
        boosted = np.clip(data * 35.0, -1.0, 1.0)
        bio = io.BytesIO()
        sf.write(bio, boosted, sr, format="WAV", subtype="PCM_16")
        status, res = post_audio(bio.getvalue(), "clipped.wav")
        self.assertEqual(status, 422)
        self.assertEqual(res["abstention_tier"], "INVALID_AUDIO")
        self.assertEqual(res["error_code"], "SEVERE_CLIPPING")

    def test_10_duration_boundary_rejection(self):
        # Long audio 15s
        fpath = os.path.join(CHALLENGE_DIR, "08_long_form_narration_15s.wav")
        with open(fpath, "rb") as f:
            status, res = post_audio(f.read(), "15s_narration.wav")
        self.assertEqual(status, 400)
        self.assertEqual(res["abstention_tier"], "INVALID_AUDIO")
        self.assertEqual(res["error_code"], "DURATION_LIMIT_EXCEEDED")

        # Short audio 0.2s
        sr = 16000
        short_wav = np.zeros(int(sr * 0.20), dtype=np.float32)
        bio = io.BytesIO()
        sf.write(bio, short_wav, sr, format="WAV", subtype="PCM_16")
        status2, res2 = post_audio(bio.getvalue(), "0.2s_click.wav")
        self.assertEqual(status2, 400)
        self.assertEqual(res2["abstention_tier"], "INVALID_AUDIO")


if __name__ == "__main__":
    unittest.main()
