#!/usr/bin/env python3
"""
EXP-06F Production Regression & Challenge Suite Runner.
Executes systematic regression against the live VYRA production server (port 8008),
validating the 5-tier abstention framework, cosine OOD detection, acoustic integrity gating,
and generating regression_results.csv, challenge_results.csv, and latency_comparison.csv.
"""

import os
import sys
import io
import time
import json
import csv
import urllib.request
import urllib.error
import numpy as np
import soundfile as sf

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
SERVER_URL = "http://localhost:8008"
PREDICT_URL = f"{SERVER_URL}/predict"

EXP06F_DIR = os.path.join(REPO_ROOT, "experiments/EXP06F")
CHALLENGE_DIR = os.path.join(REPO_ROOT, "experiments/EXP06E/challenge_audio")
DEMO_DIR = os.path.join(REPO_ROOT, "demo_samples")


def query_server(audio_bytes: bytes, filename: str) -> dict:
    req = urllib.request.Request(
        PREDICT_URL,
        data=audio_bytes,
        headers={"Content-Type": "audio/wav", "X-Filename": filename},
        method="POST"
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            client_rt_ms = (time.perf_counter() - t0) * 1000.0
            data = json.loads(resp.read().decode("utf-8"))
            return {
                "http_status": resp.status,
                "client_roundtrip_ms": client_rt_ms,
                "response": data,
                "error": None
            }
    except urllib.error.HTTPError as http_err:
        client_rt_ms = (time.perf_counter() - t0) * 1000.0
        err_body = None
        try:
            err_body = json.loads(http_err.read().decode("utf-8"))
        except Exception:
            pass
        return {
            "http_status": http_err.code,
            "client_roundtrip_ms": client_rt_ms,
            "response": err_body,
            "error": str(http_err)
        }
    except Exception as e:
        client_rt_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "http_status": 0,
            "client_roundtrip_ms": client_rt_ms,
            "response": None,
            "error": str(e)
        }


def generate_clipped_audio(source_wav: str) -> bytes:
    """Generates digitally clipped speech with >2% hard-clipping at 1.0 rail."""
    data, sr = sf.read(source_wav, dtype="float32")
    # Boost by 35x to force ~5% of speech samples into hard rail clipping
    boosted = data * 35.0
    clipped = np.clip(boosted, -1.0, 1.0)
    bio = io.BytesIO()
    sf.write(bio, clipped, sr, format="WAV", subtype="PCM_16")
    return bio.getvalue()


def generate_short_audio(duration: float = 0.2) -> bytes:
    """Generates ultra-short audio below 0.5s limit."""
    sr = 16000
    t = np.linspace(0, duration, int(sr * duration), endpoint=False, dtype=np.float32)
    tone = 0.3 * np.sin(2 * np.pi * 440.0 * t)
    bio = io.BytesIO()
    sf.write(bio, tone, sr, format="WAV", subtype="PCM_16")
    return bio.getvalue()


def run_suite():
    print("=" * 80)
    print("RUNNING EXP-06F CONTROLLED PRODUCTION INTEGRATION REGRESSION SUITE")
    print(f"Target Server: {SERVER_URL}")
    print("=" * 80)

    # 1. Health check
    with urllib.request.urlopen(f"{SERVER_URL}/health") as resp:
        health = json.loads(resp.read().decode())
        print(f"Server Health: {health['status']}, Model: {health['model_loaded']}, OOD: {health['ood_metric']}")

    regression_records = []
    challenge_records = []
    latency_records = []

    # =========================================================================
    # PART 1: 5 DEMO SAMPLES (IN-DISTRIBUTION VERIFICATION)
    # =========================================================================
    demo_files = [
        ("01_neutral.wav", "neutral"),
        ("02_happy.wav", "happy"),
        ("03_sad.wav", "sad"),
        ("04_angry.wav", "angry"),
        ("05_fearful.wav", "fearful")
    ]

    print("\n--- 1. Evaluating 5 Ready-to-Use Demo Samples ---")
    for fname, expected_cls in demo_files:
        fpath = os.path.join(DEMO_DIR, fname)
        with open(fpath, "rb") as f:
            raw_bytes = f.read()

        res = query_server(raw_bytes, fname)
        status = res["http_status"]
        resp_data = res["response"] or {}
        pred = resp_data.get("prediction", {})
        audio = resp_data.get("audio", {})
        ood = resp_data.get("distribution_assessment", {})
        lat = resp_data.get("latency", {})
        diag = audio.get("diagnostics", {})

        tier = pred.get("abstention_tier", "UNKNOWN")
        pred_cls = pred.get("predicted_class", "NONE")
        prob = pred.get("raw_probability", 0.0)
        d_cos = ood.get("min_centroid_distance", 0.0)
        dur = audio.get("effective_duration_sec") or audio.get("duration_seconds", 0.0)

        record = {
            "test_id": f"DEMO_{fname[:2]}",
            "file_name": fname,
            "category": "demo_sample",
            "expected_tier": "IN_DISTRIBUTION",
            "observed_tier": tier,
            "http_status": status,
            "expected_class": expected_cls,
            "predicted_class": pred_cls,
            "top_probability": f"{prob:.4f}" if prob is not None else "SUPPRESSED",
            "cosine_distance": f"{d_cos:.4f}",
            "model_executed": True,
            "passed": bool(status == 200 and tier == "IN_DISTRIBUTION" and pred_cls == expected_cls),
            "total_ms": lat.get("total_pipeline_ms", 0.0),
            "rtf": lat.get("real_time_factor", 0.0)
        }
        regression_records.append(record)

        latency_records.append({
            "sample_name": fname,
            "duration_sec": f"{dur:.2f}",
            "preprocess_ms": f"{lat.get('preprocess_ms', 0.0):.2f}",
            "backbone_ms": f"{lat.get('feature_extraction_ms', 0.0):.2f}",
            "classifier_head_ms": f"{lat.get('classifier_head_ms', 0.0):.3f}",
            "ood_evaluation_ms": f"{lat.get('ood_evaluation_ms', 0.0):.3f}",
            "server_total_ms": f"{lat.get('total_pipeline_ms', 0.0):.2f}",
            "client_roundtrip_ms": f"{res['client_roundtrip_ms']:.2f}",
            "rtf": f"{lat.get('real_time_factor', 0.0):.4f}"
        })

        print(f"  [{'PASS' if record['passed'] else 'FAIL'}] {fname}: class={pred_cls} ({prob*100:.1f}%), d_cos={d_cos:.4f}, tier={tier}, latency={lat.get('total_pipeline_ms', 0.0):.1f}ms")

    # =========================================================================
    # PART 2: CHALLENGE AUDIO SET (INTEGRITY GATE & OOD SUPPRESSION)
    # =========================================================================
    print("\n--- 2. Evaluating EXP-06E Challenge Audio Suite ---")
    challenge_test_cases = [
        ("CHALLENGE_01_SILENCE", "01_digital_silence.wav", "silence", 400, "INVALID_AUDIO", False),
        ("CHALLENGE_02_LOW_VOL", "02_low_volume_speech.wav", "low_volume_speech", 400, "INVALID_AUDIO", False),
        ("CHALLENGE_03_BG_NOISE", "03_background_noise.wav", "background_noise", 422, "NO_SPEECH_DETECTED", False),
        ("CHALLENGE_04_SYNTH_MUSIC", "04_music_synthetic_chord.wav", "synthetic_music", 422, "NO_SPEECH_DETECTED", False),
        ("CHALLENGE_05_VOCAL_MUSIC", "05_vocal_music_harmonic.wav", "vocal_music", 200, "OUT_OF_DISTRIBUTION", True),
        ("CHALLENGE_06_PERCUSSION", "06_environmental_percussive.wav", "environmental_noise", 200, "OUT_OF_DISTRIBUTION", True),
        ("CHALLENGE_07_MATH_NARR", "07_mathematics_narration_short.wav", "didactic_narration", 200, "OUT_OF_DISTRIBUTION", True),
        ("CHALLENGE_08_LONG_15S", "08_long_form_narration_15s.wav", "long_duration", 400, "INVALID_AUDIO", False),
        ("CHALLENGE_09_UNSEEN_VOCAL", "09_unseen_speaker_ext_vocal.wav", "unseen_vocal", 200, "OUT_OF_DISTRIBUTION", True),
        ("CHALLENGE_10_TELEPHONY", "10_telephony_band_speech.wav", "telephony_speech", 200, "UNCERTAIN", True),
        ("CHALLENGE_11_NOISY_MIC", "11_noisy_microphone_speech.wav", "noisy_microphone", 200, "OUT_OF_DISTRIBUTION", True),
        ("CHALLENGE_12_ACTOR24_IN", "12_in_domain_ravdess_actor24_angry.wav", "in_domain_speech", 200, "IN_DISTRIBUTION", True)
    ]

    for cid, cfname, cat, exp_http, exp_tier, exp_model_exec in challenge_test_cases:
        cfpath = os.path.join(CHALLENGE_DIR, cfname)
        if not os.path.exists(cfpath):
            print(f"  [SKIP] {cfname} missing")
            continue
        with open(cfpath, "rb") as f:
            raw_bytes = f.read()

        res = query_server(raw_bytes, cfname)
        status = res["http_status"]
        resp_data = res["response"] or {}
        pred = resp_data.get("prediction", {})
        audio = resp_data.get("audio", {})
        ood = resp_data.get("distribution_assessment", {})
        lat = resp_data.get("latency", {})
        diag = audio.get("diagnostics", {})

        obs_tier = resp_data.get("abstention_tier") or pred.get("abstention_tier", "REJECTED")
        if not obs_tier and "error_type" in resp_data:
            obs_tier = resp_data["error_type"]

        model_exec = bool(lat.get("classifier_head_ms", 0.0) > 0 or pred.get("confidence_tier") is not None)
        pred_cls = pred.get("predicted_class")
        raw_prob = pred.get("raw_probability")
        d_cos = ood.get("min_centroid_distance")

        # Correctness logic
        passed = (status == exp_http and obs_tier == exp_tier and model_exec == exp_model_exec)
        # On OOD, probabilities must be strictly suppressed
        if obs_tier == "OUT_OF_DISTRIBUTION":
            passed = passed and (pred_cls is None and raw_prob is None and pred.get("suppressed") is True)

        ch_rec = {
            "sample_id": cid,
            "file_name": cfname,
            "category": cat,
            "expected_http": exp_http,
            "observed_http": status,
            "expected_tier": exp_tier,
            "observed_tier": obs_tier,
            "model_executed": model_exec,
            "predicted_class": str(pred_cls) if pred_cls else "SUPPRESSED",
            "raw_probability": f"{raw_prob:.4f}" if raw_prob is not None else "SUPPRESSED",
            "cosine_distance": f"{d_cos:.4f}" if d_cos is not None else "N/A",
            "peak_linear": f"{diag.get('raw_peak_linear', 0.0):.4f}" if diag else "N/A",
            "rms_linear": f"{diag.get('raw_rms_linear', 0.0):.5f}" if diag else "N/A",
            "crest_factor": f"{diag.get('crest_factor', 0.0):.2f}" if diag else "N/A",
            "safe_gain_db": f"{diag.get('gain_applied_db', 0.0):.1f}" if diag else "N/A",
            "active_speech_sec": f"{diag.get('active_speech_duration_sec', 0.0):.2f}" if diag else "N/A",
            "passed": passed
        }
        challenge_records.append(ch_rec)
        print(f"  [{'PASS' if passed else 'FAIL'}] {cfname} ({cat}): HTTP {status}, Tier={obs_tier}, ExecModel={model_exec}, d_cos={ch_rec['cosine_distance']}")

    # =========================================================================
    # PART 3: MALFORMED / BOUNDARY STRESS TESTS
    # =========================================================================
    print("\n--- 3. Evaluating Input Integrity & Boundary Stress Cases ---")
    stress_cases = [
        ("STRESS_CLIPPED", "clipped_speech_8pct.wav", generate_clipped_audio(os.path.join(DEMO_DIR, "04_angry.wav")), 422, "INVALID_AUDIO"),
        ("STRESS_SUB_HALF_SEC", "chirp_0.20s.wav", generate_short_audio(0.20), 400, "INVALID_AUDIO"),
        ("STRESS_CORRUPT_HEADER", "corrupt_header.wav", b"RIFF\x00\x00\x00\x00NOT_WAV_BODY_TRUNCATED", 400, "INVALID_AUDIO"),
        ("STRESS_EMPTY_PAYLOAD", "empty_0bytes.wav", b"", 400, "INVALID_AUDIO")
    ]

    for sid, sfname, sbytes, exp_status, exp_tier in stress_cases:
        res = query_server(sbytes, sfname)
        status = res["http_status"]
        resp_data = res["response"] or {}
        obs_tier = resp_data.get("abstention_tier") or resp_data.get("error_type")
        passed = (status == exp_status and obs_tier == exp_tier)
        rec = {
            "test_id": sid,
            "file_name": sfname,
            "category": "stress_integrity",
            "expected_tier": exp_tier,
            "observed_tier": obs_tier,
            "http_status": status,
            "expected_class": "N/A",
            "predicted_class": "NONE",
            "top_probability": "SUPPRESSED",
            "cosine_distance": "N/A",
            "model_executed": False,
            "passed": passed,
            "total_ms": 0.0,
            "rtf": 0.0
        }
        regression_records.append(rec)
        print(f"  [{'PASS' if passed else 'FAIL'}] {sfname}: HTTP {status} (exp {exp_status}), Tier={obs_tier} (exp {exp_tier})")

    # =========================================================================
    # SAVE OUTPUT CSV ARTIFACTS
    # =========================================================================
    reg_csv = os.path.join(EXP06F_DIR, "regression_results.csv")
    with open(reg_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(regression_records[0].keys()))
        writer.writeheader()
        writer.writerows(regression_records)
    print(f"\nWrote {len(regression_records)} regression rows to {reg_csv}")

    chal_csv = os.path.join(EXP06F_DIR, "challenge_results.csv")
    with open(chal_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(challenge_records[0].keys()))
        writer.writeheader()
        writer.writerows(challenge_records)
    print(f"Wrote {len(challenge_records)} challenge rows to {chal_csv}")

    lat_csv = os.path.join(EXP06F_DIR, "latency_comparison.csv")
    with open(lat_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(latency_records[0].keys()))
        writer.writeheader()
        writer.writerows(latency_records)
    print(f"Wrote {len(latency_records)} latency benchmark rows to {lat_csv}")

    all_passed = all(r["passed"] for r in regression_records) and all(r["passed"] for r in challenge_records)
    print("\n" + "=" * 80)
    print(f"REGRESSION SUITE COMPLETED: {'ALL TESTS PASSED' if all_passed else 'FAILURES DETECTED'}")
    print("=" * 80)
    return all_passed


if __name__ == "__main__":
    success = run_suite()
    if not success:
        sys.exit(1)
