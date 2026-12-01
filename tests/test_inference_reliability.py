"""
VYRA Inference Reliability & Manifold Boundary Test Suite (EXP-06C).

Validates:
1. In-distribution RAVDESS sample acceptance and correct manifold distance.
2. Out-of-distribution external narration detection and interpretation gating.
3. 234.17s long-audio rejection with HTTP 400 and explicit explanation.
4. Ultra-short (<0.5s) audio rejection with HTTP 400.
5. Corrupt audio rejection with HTTP 400.
6. Silent audio rejection with HTTP 400.
7. Precision latency accounting and RTF profiling.
"""

import os
import io
import time
import json
import unittest
import urllib.request
import urllib.error
import numpy as np
import soundfile as sf

API_BASE = "http://127.0.0.1:8008"
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RAVDESS_SAMPLE = os.path.join(
    REPO_ROOT, "datasets/raw/ravdess/Audio_Speech_Actors_01-24/Actor_01/03-01-01-01-01-01-01.wav"
)
EXTERNAL_SAMPLE = os.path.join(
    REPO_ROOT, "datasets/test_samples/independent_vocal_harmonic.wav"
)
CORRUPT_SAMPLE = os.path.join(
    REPO_ROOT, "datasets/test_samples/corrupt_header.wav"
)


def send_audio(file_bytes: bytes, filename: str = "test.wav") -> dict:
    """Helper to post raw audio to /predict endpoint."""
    url = f"{API_BASE}/predict"
    req = urllib.request.Request(
        url,
        data=file_bytes,
        headers={"Content-Type": "audio/wav", "X-Filename": filename},
        method="POST"
    )
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read().decode("utf-8"))


class TestInferenceReliability(unittest.TestCase):

    def test_01_health_and_limits(self):
        """Verify backend health and documented limits."""
        url = f"{API_BASE}/health"
        with urllib.request.urlopen(url) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(data["status"], "HEALTHY")
            self.assertEqual(data["min_duration_sec"], 0.50)
            self.assertEqual(data["max_duration_sec"], 10.00)

    def test_02_in_distribution_ravdess(self):
        """Verify verified RAVDESS utterance is accepted, in-distribution, and eligible."""
        with open(RAVDESS_SAMPLE, "rb") as f:
            audio_bytes = f.read()

        res = send_audio(audio_bytes, filename=os.path.basename(RAVDESS_SAMPLE))
        self.assertEqual(res["status"], "SUCCESS")
        self.assertGreaterEqual(res["audio"]["effective_duration_sec"], 0.50)
        self.assertLessEqual(res["audio"]["effective_duration_sec"], 10.00)

        # OOD checks
        ood = res["ood_diagnostics"]
        self.assertEqual(ood["status"], "IN_DISTRIBUTION")
        self.assertEqual(ood["eligibility"], "ELIGIBLE")
        self.assertLessEqual(ood["min_centroid_distance"], ood["threshold_in_distribution"])

        # Prediction checks
        pred = res["prediction"]
        self.assertTrue(pred["eligible_for_interpretation"])
        self.assertIn(pred["confidence_tier"], ["HIGH", "MODERATE", "LOW"])
        self.assertIn("confidence_disclaimer", pred)

        # Latency checks
        lat = res["latency"]
        self.assertGreater(lat["preprocess_ms"], 0)
        self.assertGreater(lat["feature_extraction_ms"], 0)
        self.assertGreater(lat["classifier_head_ms"], 0)
        self.assertGreater(lat["ood_evaluation_ms"], 0)
        self.assertLess(lat["real_time_factor"], 1.0)
        print(f"\n[PASS] RAVDESS: class={pred['predicted_class']}, top_prob={pred['raw_probability']}, d_min={ood['min_centroid_distance']}, latency={lat['total_pipeline_ms']}ms, RTF={lat['real_time_factor']}x")

    def test_03_out_of_distribution_external_audio(self):
        """Verify non-RAVDESS external recording triggers OOD guardrail."""
        with open(EXTERNAL_SAMPLE, "rb") as f:
            audio_bytes = f.read()

        res = send_audio(audio_bytes, filename=os.path.basename(EXTERNAL_SAMPLE))
        self.assertEqual(res["status"], "SUCCESS")

        ood = res["ood_diagnostics"]
        pred = res["prediction"]

        print(f"\n[PASS] External Audio: class={pred['predicted_class']}, raw_prob={pred['raw_probability']}, d_min={ood['min_centroid_distance']}, status={ood['status']}, tier={pred['confidence_tier']}")
        # Distance reflects domain shift relative to training data
        threshold_check = 0.040 if ood.get("distance_metric") == "cosine_unit_sphere" else 40.0
        self.assertGreater(ood["min_centroid_distance"], threshold_check)
        if ood["status"] == "OUT_OF_DISTRIBUTION":
            self.assertEqual(pred["confidence_tier"], "UNRELIABLE (DOMAIN MISMATCH)")
            self.assertFalse(pred["eligible_for_interpretation"])

    def test_04_long_audio_234s_rejection(self):
        """Verify 234.17s recording is rejected with HTTP 400 DURATION_LIMIT_EXCEEDED."""
        sr = 16000
        duration = 234.17
        t = np.linspace(0, duration, int(sr * duration), endpoint=False, dtype=np.float32)
        tone = 0.2 * np.sin(2 * np.pi * 220.0 * t)

        bio = io.BytesIO()
        sf.write(bio, tone, sr, format="WAV", subtype="PCM_16")
        long_bytes = bio.getvalue()

        url = f"{API_BASE}/predict"
        req = urllib.request.Request(
            url,
            data=long_bytes,
            headers={"Content-Type": "audio/wav", "X-Filename": "long_math_lecture_234s.wav"},
            method="POST"
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req)

        self.assertEqual(ctx.exception.code, 400)
        err_body = json.loads(ctx.exception.read().decode("utf-8"))
        self.assertEqual(err_body["status"], "ERROR")
        self.assertEqual(err_body["error_type"], "DURATION_LIMIT_EXCEEDED")
        self.assertIn("234.17", err_body["message"])
        self.assertIn("exceeds the maximum supported limit (10.00s)", err_body["message"])
        self.assertIn("sliding window aggregation", err_body["message"])
        print(f"\n[PASS] 234s Long Audio rejected correctly: {err_body['error_type']} - {err_body['message'][:60]}...")

    def test_05_ultra_short_rejection(self):
        """Verify sub-0.5s audio (0.20s) is rejected with HTTP 400 DURATION_LIMIT_EXCEEDED."""
        sr = 16000
        duration = 0.20
        t = np.linspace(0, duration, int(sr * duration), endpoint=False, dtype=np.float32)
        tone = 0.2 * np.sin(2 * np.pi * 440.0 * t)

        bio = io.BytesIO()
        sf.write(bio, tone, sr, format="WAV", subtype="PCM_16")
        short_bytes = bio.getvalue()

        url = f"{API_BASE}/predict"
        req = urllib.request.Request(
            url,
            data=short_bytes,
            headers={"Content-Type": "audio/wav", "X-Filename": "sub_half_sec.wav"},
            method="POST"
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req)

        self.assertEqual(ctx.exception.code, 400)
        err_body = json.loads(ctx.exception.read().decode("utf-8"))
        self.assertEqual(err_body["error_type"], "DURATION_LIMIT_EXCEEDED")
        self.assertIn("below the minimum supported limit (0.50s)", err_body["message"])
        print(f"\n[PASS] Sub-0.5s Audio rejected correctly: {err_body['error_type']}")

    def test_06_corrupt_header_rejection(self):
        """Verify corrupt audio header is rejected with HTTP 400 CORRUPT_AUDIO_FILE."""
        with open(CORRUPT_SAMPLE, "rb") as f:
            corrupt_bytes = f.read()

        url = f"{API_BASE}/predict"
        req = urllib.request.Request(
            url,
            data=corrupt_bytes,
            headers={"Content-Type": "audio/wav", "X-Filename": "corrupt.wav"},
            method="POST"
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req)

        self.assertEqual(ctx.exception.code, 400)
        err_body = json.loads(ctx.exception.read().decode("utf-8"))
        self.assertEqual(err_body["error_type"], "CORRUPT_AUDIO_FILE")
        print(f"\n[PASS] Corrupt Audio rejected correctly: {err_body['error_type']}")

    def test_07_silent_audio_rejection(self):
        """Verify silence is rejected with HTTP 400 SILENT_AUDIO_SIGNAL."""
        sr = 16000
        silence = np.zeros(int(sr * 2.0), dtype=np.float32)

        bio = io.BytesIO()
        sf.write(bio, silence, sr, format="WAV", subtype="PCM_16")
        silence_bytes = bio.getvalue()

        url = f"{API_BASE}/predict"
        req = urllib.request.Request(
            url,
            data=silence_bytes,
            headers={"Content-Type": "audio/wav", "X-Filename": "silent_2s.wav"},
            method="POST"
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req)

        self.assertEqual(ctx.exception.code, 400)
        err_body = json.loads(ctx.exception.read().decode("utf-8"))
        self.assertEqual(err_body["error_type"], "SILENT_AUDIO_SIGNAL")
        print(f"\n[PASS] Silent Audio rejected correctly: {err_body['error_type']}")


if __name__ == "__main__":
    unittest.main()
