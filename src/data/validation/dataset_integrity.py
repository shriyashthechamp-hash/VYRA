"""
VYRA Dataset Integrity Verification Engine.

Provides automated, robust integrity validation across raw speech datasets.
Verifies audio decodability, duration boundaries, sampling rate standardization,
channel configurations, and bit-level checksum adherence.
"""

import os
import glob
import hashlib
from typing import Dict, Any, List, Optional
import soundfile as sf


class DatasetIntegrityValidator:
    """Verifies acoustic and cryptographic integrity of speech datasets."""

    def __init__(
        self,
        target_dir: str,
        expected_sr: int = 16000,
        expected_channels: int = 1,
        min_duration_sec: float = 0.2,
        max_duration_sec: float = 30.0,
    ):
        self.target_dir = target_dir
        self.expected_sr = expected_sr
        self.expected_channels = expected_channels
        self.min_duration_sec = min_duration_sec
        self.max_duration_sec = max_duration_sec

    def validate_file(self, file_path: str, expected_sha256: Optional[str] = None) -> Dict[str, Any]:
        """Validates a single audio file."""
        res = {
            "file_path": file_path,
            "filename": os.path.basename(file_path),
            "is_valid": True,
            "errors": [],
            "warnings": [],
            "samplerate": None,
            "channels": None,
            "duration_sec": 0.0,
            "sha256": None,
        }

        if not os.path.exists(file_path):
            res["is_valid"] = False
            res["errors"].append("File does not exist")
            return res

        # File size check
        size = os.path.getsize(file_path)
        if size == 0:
            res["is_valid"] = False
            res["errors"].append("File is empty (0 bytes)")
            return res

        # Checksum calculation
        try:
            with open(file_path, "rb") as f:
                content = f.read()
                res["sha256"] = hashlib.sha256(content).hexdigest()
        except Exception as e:
            res["is_valid"] = False
            res["errors"].append(f"Failed to read file for hashing: {str(e)}")
            return res

        if expected_sha256 and res["sha256"] != expected_sha256:
            res["is_valid"] = False
            res["errors"].append(f"SHA-256 mismatch: got {res['sha256']}, expected {expected_sha256}")

        # Audio decode verification
        try:
            with sf.SoundFile(file_path) as sff:
                res["samplerate"] = sff.samplerate
                res["channels"] = sff.channels
                frames = sff.frames
                duration = frames / sff.samplerate if sff.samplerate > 0 else 0.0
                res["duration_sec"] = round(duration, 4)

                if sff.samplerate != self.expected_sr:
                    res["is_valid"] = False
                    res["errors"].append(f"Unexpected sample rate: {sff.samplerate} (expected {self.expected_sr})")

                if sff.channels != self.expected_channels:
                    res["is_valid"] = False
                    res["errors"].append(f"Unexpected channels: {sff.channels} (expected {self.expected_channels})")

                if duration < self.min_duration_sec:
                    res["is_valid"] = False
                    res["errors"].append(f"Duration {duration:.3f}s is below minimum {self.min_duration_sec}s")

                if duration > self.max_duration_sec:
                    res["warnings"].append(f"Duration {duration:.3f}s exceeds maximum {self.max_duration_sec}s")

        except Exception as e:
            res["is_valid"] = False
            res["errors"].append(f"Acoustic decode exception: {str(e)}")

        return res

    def validate_directory(
        self,
        file_pattern: str = "*.wav",
        checksum_dict: Optional[Dict[str, str]] = None
    ) -> Dict[str, Any]:
        """Validates all matching audio files in target directory."""
        files = sorted(glob.glob(os.path.join(self.target_dir, file_pattern)))
        total_files = len(files)
        valid_count = 0
        failed_count = 0
        failures: List[Dict[str, Any]] = []

        durations: List[float] = []

        for fpath in files:
            fname = os.path.basename(fpath)
            exp_sha = checksum_dict.get(fname) if checksum_dict else None
            report = self.validate_file(fpath, expected_sha256=exp_sha)
            if report["is_valid"]:
                valid_count += 1
                durations.append(report["duration_sec"])
            else:
                failed_count += 1
                failures.append(report)

        pass_rate = (valid_count / total_files) if total_files > 0 else 0.0

        return {
            "target_dir": os.path.abspath(self.target_dir),
            "total_files": total_files,
            "valid_files": valid_count,
            "failed_files": failed_count,
            "pass_rate": round(pass_rate, 4),
            "all_passed": (failed_count == 0 and total_files > 0),
            "mean_duration_sec": round(sum(durations) / len(durations), 4) if durations else 0.0,
            "failures": failures[:50],  # cap reporting at first 50
        }
