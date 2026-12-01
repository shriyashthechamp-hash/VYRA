#!/usr/bin/env python3
"""
VYRA EXP-07B — Controlled Staged CREMA-D Audio Recovery and Integrity Verification.
Acquires the 7,442 WAV files partition-by-partition, verifies bit-level SHA-256 integrity
against official Git LFS pointers, validates audio decode via soundfile, and records full metadata.
"""

import os
import sys
import io
import shutil
import glob
import hashlib
import json
import csv
import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import hf_hub_download

STAGING_DIR = "datasets/raw/CREMA-D_staging/AudioWAV"
STUBS_DIR = "datasets/raw/crema_d/AudioWAV"
OUTPUT_DIR = "experiments/EXP07/EXP07B"
SAFETY_FLOOR_GB = 5.5

def get_free_space_gb():
    stat = os.statvfs(".")
    return (stat.f_bavail * stat.f_frsize) / (1024 ** 3)

def check_safety_floor():
    free_gb = get_free_space_gb()
    if free_gb < SAFETY_FLOOR_GB:
        raise RuntimeError(f"ABORT: Free disk space {free_gb:.2f} GB is below safety floor of {SAFETY_FLOOR_GB} GB.")
    return free_gb

def parse_stubs():
    stubs = {}
    for p in glob.glob(os.path.join(STUBS_DIR, "*.wav")):
        name = os.path.basename(p)
        oid = None
        size = None
        with open(p, "r", errors="ignore") as f:
            for l in f:
                if l.startswith("oid sha256:"):
                    oid = l.split(":")[1].strip()
                elif l.startswith("size "):
                    size = int(l.split()[1].strip())
        stubs[name] = {"oid": oid, "size": size}
    return stubs

def main():
    print("=== VYRA EXP-07B Staged AudioWAV Recovery ===")
    initial_free = check_safety_floor()
    print(f"Initial available disk space: {initial_free:.2f} GB")

    os.makedirs(STAGING_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Parsing official Git LFS stubs...")
    stubs = parse_stubs()
    print(f"Loaded {len(stubs)} reference stubs.")

    file_integrity_records = []
    audio_metadata_records = []
    corrupted_files = []

    partitions = [
        "data/train-00000-of-00004.parquet",
        "data/train-00001-of-00004.parquet",
        "data/train-00002-of-00004.parquet",
        "data/train-00003-of-00004.parquet",
    ]

    total_recovered = 0

    for part_idx, part_file in enumerate(partitions):
        print(f"\n--- Processing Partition {part_idx + 1}/4: {part_file} ---")
        check_safety_floor()

        # Download partition parquet
        print(f"Downloading {part_file}...")
        parquet_path = hf_hub_download(
            repo_id="cfahlgren1/crema-d",
            filename=part_file,
            repo_type="dataset"
        )
        print(f"Downloaded to: {parquet_path} ({os.path.getsize(parquet_path) / (1024*1024):.1f} MB)")

        # Read parquet
        table = pq.read_table(parquet_path)
        num_rows = table.num_rows
        print(f"Extracting {num_rows} audio records...")

        for r_idx in range(num_rows):
            row = {col: table[col][r_idx].as_py() for col in table.column_names}
            src_file = row["source_file"]
            audio_data = row["audio"]
            audio_bytes = audio_data["bytes"]

            byte_size = len(audio_bytes)
            sha256_hash = hashlib.sha256(audio_bytes).hexdigest()

            # Compare against reference LFS stub
            ref = stubs.get(src_file)
            lfs_match = False
            ref_sha = ""
            ref_size = -1
            if ref:
                ref_sha = ref.get("oid", "")
                ref_size = ref.get("size", -1)
                lfs_match = (sha256_hash == ref_sha) and (byte_size == ref_size)

            # Audio decode validation via soundfile
            is_valid_audio = False
            sr = 0
            channels = 0
            frames = 0
            duration = 0.0
            error_msg = ""

            try:
                with sf.SoundFile(io.BytesIO(audio_bytes)) as sf_file:
                    sr = sf_file.samplerate
                    channels = sf_file.channels
                    frames = sf_file.frames
                    duration = frames / sr if sr > 0 else 0.0
                    fmt = sf_file.format
                    subtype = sf_file.subtype
                    
                    if fmt == "WAV" and sr == 16000 and channels == 1 and duration > 0.0:
                        is_valid_audio = True
                    else:
                        error_msg = f"Unexpected audio format/props: {fmt}, sr={sr}, ch={channels}"
            except Exception as e:
                error_msg = f"SoundFile decode error: {str(e)}"

            if not is_valid_audio or not lfs_match:
                corrupted_files.append({
                    "filename": src_file,
                    "is_valid_audio": is_valid_audio,
                    "lfs_match": lfs_match,
                    "error": error_msg,
                    "actual_sha": sha256_hash,
                    "expected_sha": ref_sha
                })

            # Save WAV file to staging directory
            dest_wav = os.path.join(STAGING_DIR, src_file)
            with open(dest_wav, "wb") as f_out:
                f_out.write(audio_bytes)

            total_recovered += 1

            # Integrity record
            file_integrity_records.append({
                "filename": src_file,
                "size_bytes": byte_size,
                "expected_size_bytes": ref_size,
                "sha256": sha256_hash,
                "expected_sha256": ref_sha,
                "sha256_match": lfs_match,
                "is_valid_audio": is_valid_audio,
                "error": error_msg
            })

            # Audio metadata record
            audio_metadata_records.append({
                "filename": src_file,
                "actor_id": row["actor_id"],
                "sentence_code": row["sentence_code"],
                "sentence": row["sentence"],
                "emotion_code": row["emotion_code"],
                "emotion_intensity": row["emotion_intensity"],
                "intensity_code": row["intensity_code"],
                "samplerate": sr,
                "channels": channels,
                "frames": frames,
                "duration_sec": round(duration, 4)
            })

        # Reclaim space: remove parquet file from cache immediately
        print("Reclaiming parquet cache...")
        if os.path.exists(parquet_path):
            os.remove(parquet_path)
        cache_parent = os.path.dirname(parquet_path)
        # Attempt to remove snapshot directory if empty or clean up
        try:
            shutil.rmtree("/Users/shriyasdeshmukh/.cache/huggingface/hub/datasets--cfahlgren1--crema-d", ignore_errors=True)
        except Exception:
            pass

        cur_free = get_free_space_gb()
        print(f"Partition {part_idx + 1} completed. Total files recovered so far: {total_recovered}. Free disk: {cur_free:.2f} GB")

    print("\n=== All Partitions Processed ===")
    print(f"Total files written to staging: {total_recovered}")
    print(f"Corrupt / mismatch count: {len(corrupted_files)}")

    # Write file_integrity.csv
    integrity_csv_path = os.path.join(OUTPUT_DIR, "file_integrity.csv")
    with open(integrity_csv_path, "w", newline="") as f:
        fieldnames = ["filename", "size_bytes", "expected_size_bytes", "sha256", "expected_sha256", "sha256_match", "is_valid_audio", "error"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(file_integrity_records)
    print(f"Wrote {integrity_csv_path}")

    # Write audio_metadata.csv
    metadata_csv_path = os.path.join(OUTPUT_DIR, "audio_metadata.csv")
    with open(metadata_csv_path, "w", newline="") as f:
        fieldnames = ["filename", "actor_id", "sentence_code", "sentence", "emotion_code", "emotion_intensity", "intensity_code", "samplerate", "channels", "frames", "duration_sec"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(audio_metadata_records)
    print(f"Wrote {metadata_csv_path}")

    # Write corruption_report.md
    corruption_report_path = os.path.join(OUTPUT_DIR, "corruption_report.md")
    with open(corruption_report_path, "w") as f:
        f.write("# VYRA EXP-07B — Audio Recovery Corruption & Integrity Report\n\n")
        f.write(f"**Date:** 2026-11-30  \n")
        f.write(f"**Total Files Audited:** {total_recovered}  \n")
        f.write(f"**Corrupted / Invalid Files:** {len(corrupted_files)}  \n")
        f.write(f"**Integrity Pass Rate:** {(total_recovered - len(corrupted_files))/total_recovered * 100:.2f}%\n\n")
        f.write("## 1. Audit Summary\n\n")
        f.write("| Check | Expected | Actual | Status |\n")
        f.write("| :--- | :--- | :--- | :--- |\n")
        f.write(f"| Total File Count | 7,442 | {total_recovered} | {'PASSED' if total_recovered == 7442 else 'FAILED'} |\n")
        f.write(f"| SHA-256 Git LFS Matches | 7,442 | {sum(1 for r in file_integrity_records if r['sha256_match'])} | {'PASSED' if sum(1 for r in file_integrity_records if r['sha256_match']) == 7442 else 'FAILED'} |\n")
        f.write(f"| Valid 16kHz Mono PCM Audio | 7,442 | {sum(1 for r in file_integrity_records if r['is_valid_audio'])} | {'PASSED' if sum(1 for r in file_integrity_records if r['is_valid_audio']) == 7442 else 'FAILED'} |\n")
        f.write(f"| SoundFile Decoding Exceptions | 0 | {len(corrupted_files)} | {'PASSED' if len(corrupted_files) == 0 else 'FAILED'} |\n\n")
        
        f.write("## 2. Detailed Anomaly Log\n\n")
        if len(corrupted_files) == 0:
            f.write("Zero anomalies, zero corruptions, zero checksum mismatches detected across all 7,442 files.\n")
        else:
            f.write("| Filename | Audio Valid | LFS Match | Error Details |\n")
            f.write("| :--- | :--- | :--- | :--- |\n")
            for c in corrupted_files:
                f.write(f"| {c['filename']} | {c['is_valid_audio']} | {c['lfs_match']} | {c['error']} |\n")

    print(f"Wrote {corruption_report_path}")
    final_free = get_free_space_gb()
    print(f"Final available disk space: {final_free:.2f} GB")

if __name__ == "__main__":
    main()
