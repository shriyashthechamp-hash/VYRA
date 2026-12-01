"""
CREMA-D Dataset Adapter for VYRA.

Parses CREMA-D audio recordings, joins actor demographic metadata,
standardizes categorical emotion labels, and yields unified DatasetRecord objects.
"""

import os
import glob
import csv
import hashlib
from typing import Generator, Dict, Any, Optional
import soundfile as sf
from src.data.schemas.dataset_record import DatasetRecord

EMOTION_MAP = {
    "ANG": "angry",
    "DIS": "disgust",
    "FEA": "fearful",
    "HAP": "happy",
    "NEU": "neutral",
    "SAD": "sad",
}

INTENSITY_MAP = {
    "LO": "low",
    "MD": "medium",
    "HI": "high",
    "XX": "unspecified",
}

SENTENCE_MAP = {
    "IEO": "It's eleven o'clock",
    "TIE": "That is extremely easy",
    "IOM": "I'm on my way to the meeting",
    "IWW": "I wonder what this is about",
    "WSI": "The woman is second in line",
    "DFA": "Don't forget a jacket",
    "ITH": "I think I have seen this before",
    "ITS": "The surface is slick",
    "IWL": "I would like a new alarm clock",
    "MTI": "Maybe tomorrow it will be cold",
    "TSI": "The sign indicates a curvature",
    "TAI": "The airplane is almost full",
}


class CremaDAdapter:
    """Adapter for reading and normalizing CREMA-D speech emotion data."""

    def __init__(self, data_dir: str, demographics_path: Optional[str] = None):
        self.data_dir = data_dir
        self.demographics_path = demographics_path
        self.demographics: Dict[str, Dict[str, Any]] = {}
        if self.demographics_path and os.path.exists(self.demographics_path):
            self._load_demographics()

    def _load_demographics(self):
        with open(self.demographics_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                actor_id = row.get("ActorID", "").strip()
                self.demographics[actor_id] = {
                    "age": int(row["Age"]) if row.get("Age", "").isdigit() else None,
                    "gender": row.get("Sex", "").lower(),
                    "race": row.get("Race", ""),
                    "ethnicity": row.get("Ethnicity", ""),
                }

    @staticmethod
    def parse_filename(filename: str) -> Dict[str, str]:
        """
        Parses filename format: <ActorID>_<SentenceCode>_<EmotionCode>_<IntensityCode>.wav
        e.g. 1001_DFA_ANG_XX.wav
        """
        base = os.path.splitext(os.path.basename(filename))[0]
        parts = base.split("_")
        if len(parts) != 4:
            raise ValueError(f"Invalid CREMA-D filename format: {filename}")
        return {
            "actor_id": parts[0],
            "sentence_code": parts[1],
            "emotion_code": parts[2],
            "intensity_code": parts[3],
        }

    def load_record(self, wav_path: str, compute_sha256: bool = False) -> DatasetRecord:
        """Loads a single CREMA-D WAV file and constructs a DatasetRecord."""
        filename = os.path.basename(wav_path)
        meta = self.parse_filename(filename)

        with sf.SoundFile(wav_path) as sf_file:
            sr = sf_file.samplerate
            channels = sf_file.channels
            frames = sf_file.frames
            duration_sec = frames / sr if sr > 0 else 0.0

        sha = None
        if compute_sha256:
            with open(wav_path, "rb") as f:
                sha = hashlib.sha256(f.read()).hexdigest()

        speaker_id = meta["actor_id"]
        speaker_info = dict(self.demographics.get(speaker_id, {}))
        speaker_info["speaker_id"] = speaker_id

        cat_emotion = EMOTION_MAP.get(meta["emotion_code"], "unknown")
        intensity = INTENSITY_MAP.get(meta["intensity_code"], "unspecified")
        transcript = SENTENCE_MAP.get(meta["sentence_code"], "")

        record = DatasetRecord(
            record_id=f"crema_d_{os.path.splitext(filename)[0]}",
            dataset_name="CREMA-D",
            record_type="categorical_utterance",
            audio_path=os.path.abspath(wav_path),
            duration_sec=round(duration_sec, 4),
            sample_rate=sr,
            channels=channels,
            speaker_id=speaker_id,
            speaker_metadata=speaker_info,
            text_transcript=transcript,
            categorical_emotion=cat_emotion,
            emotion_intensity=intensity,
            continuous_affect=None,  # Acted discrete dataset; no ground-truth continuous VAD
            turn_metadata=None,
            sha256=sha,
            custom_attributes={
                "sentence_code": meta["sentence_code"],
                "raw_emotion_code": meta["emotion_code"],
                "raw_intensity_code": meta["intensity_code"],
            },
        )
        return record

    def iterate_records(self, compute_sha256: bool = False) -> Generator[DatasetRecord, None, None]:
        """Iterates over all WAV files in data_dir, yielding DatasetRecords."""
        wav_paths = sorted(glob.glob(os.path.join(self.data_dir, "*.wav")))
        for p in wav_paths:
            yield self.load_record(p, compute_sha256=compute_sha256)
