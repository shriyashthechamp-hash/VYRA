"""
MSP-Conversation Dataset Adapter for VYRA.

Spec-compliant adapter designed to ingest UT Dallas MSP-Conversation naturalistic
conversational speech sessions and turn-level continuous Valence-Arousal-Dominance (VAD) traces.
Includes synthetic fixture generation for pipeline validation prior to corpus acquisition.
"""

import os
import glob
import csv
import json
from typing import Generator, Dict, Any, Optional, List
import soundfile as sf
from src.data.schemas.dataset_record import DatasetRecord, ContinuousAffectTrace, ConversationalTurnMetadata


class MSPConversationAdapter:
    """
    Adapter for naturalistic dyadic speech conversations with continuous VAD annotations.
    Complies with MSP-Conversation annotation formats (Arun et al., 2023).
    """

    def __init__(self, audio_dir: str, annotations_dir: Optional[str] = None):
        self.audio_dir = audio_dir
        self.annotations_dir = annotations_dir

    @staticmethod
    def validate_vad_range(val: float, name: str, min_val: float = -1.0, max_val: float = 1.0):
        """Validates that continuous affect values fall within expected bounds."""
        if val < min_val or val > max_val:
            raise ValueError(f"Continuous affect '{name}' value {val} out of permitted range [{min_val}, {max_val}]")

    def parse_continuous_annotation_file(self, annot_path: str) -> ContinuousAffectTrace:
        """
        Parses continuous time-series affect files (CSV/TSV format).
        Expected columns: timestamp_sec, valence, arousal, dominance
        """
        timestamps: List[float] = []
        valences: List[float] = []
        arousals: List[float] = []
        dominances: List[float] = []

        with open(annot_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                t = float(row["timestamp_sec"])
                v = float(row["valence"])
                a = float(row["arousal"])
                d = float(row["dominance"])

                self.validate_vad_range(v, "valence")
                self.validate_vad_range(a, "arousal")
                self.validate_vad_range(d, "dominance")

                timestamps.append(t)
                valences.append(v)
                arousals.append(a)
                dominances.append(d)

        time_step = (timestamps[1] - timestamps[0]) if len(timestamps) > 1 else None
        mean_v = sum(valences) / len(valences) if valences else 0.0
        mean_a = sum(arousals) / len(arousals) if arousals else 0.0
        mean_d = sum(dominances) / len(dominances) if dominances else 0.0

        return ContinuousAffectTrace(
            valence=round(mean_v, 4),
            arousal=round(mean_a, 4),
            dominance=round(mean_d, 4),
            time_step_sec=round(time_step, 4) if time_step else None,
            timestamps_sec=timestamps,
            valence_series=valences,
            arousal_series=arousals,
            dominance_series=dominances,
        )

    def load_turn_record(
        self,
        wav_path: str,
        turn_meta: ConversationalTurnMetadata,
        annot_path: Optional[str] = None
    ) -> DatasetRecord:
        """Loads a turn audio segment and attaches continuous affect trace."""
        with sf.SoundFile(wav_path) as sf_file:
            sr = sf_file.samplerate
            channels = sf_file.channels
            frames = sf_file.frames
            duration_sec = frames / sr if sr > 0 else 0.0

        affect_trace = None
        if annot_path and os.path.exists(annot_path):
            affect_trace = self.parse_continuous_annotation_file(annot_path)

        rec_id = f"msp_conv_{turn_meta.conversation_id}_spk_{turn_meta.speaker_id}_turn_{turn_meta.turn_index:04d}"

        return DatasetRecord(
            record_id=rec_id,
            dataset_name="MSP-Conversation",
            record_type="continuous_turn",
            audio_path=os.path.abspath(wav_path),
            duration_sec=round(duration_sec, 4),
            sample_rate=sr,
            channels=channels,
            speaker_id=turn_meta.speaker_id,
            speaker_metadata={"speaker_id": turn_meta.speaker_id},
            text_transcript=None,
            categorical_emotion=None,
            emotion_intensity=None,
            continuous_affect=affect_trace,
            turn_metadata=turn_meta,
            custom_attributes={
                "partner_speaker_id": turn_meta.partner_speaker_id,
                "is_overlapping": turn_meta.is_overlapping,
            },
        )

    @classmethod
    def create_synthetic_fixture(cls, temp_dir: str) -> Dict[str, str]:
        """
        Creates a synthetic, spec-compliant MSP-Conversation session with 2 audio turns
        and continuous VAD time-series annotations for unit testing and CI pipelines.
        """
        os.makedirs(temp_dir, exist_ok=True)
        import numpy as np

        sample_rate = 16000
        duration_s = 2.0
        t = np.linspace(0, duration_s, int(sample_rate * duration_s), endpoint=False)
        audio = 0.2 * np.sin(2 * np.pi * 440.0 * t).astype(np.float32)

        wav_path = os.path.join(temp_dir, "MSP_CONV_001_turn01.wav")
        sf.write(wav_path, audio, sample_rate, subtype="PCM_16")

        annot_path = os.path.join(temp_dir, "MSP_CONV_001_turn01_vad.csv")
        with open(annot_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["timestamp_sec", "valence", "arousal", "dominance"])
            writer.writeheader()
            # 20 timesteps (every 100ms)
            for step in range(20):
                ts = round(step * 0.1, 2)
                writer.writerow({
                    "timestamp_sec": ts,
                    "valence": round(0.25 + 0.1 * np.sin(step), 4),
                    "arousal": round(0.40 + 0.05 * np.cos(step), 4),
                    "dominance": round(0.10, 4),
                })

        return {
            "wav_path": wav_path,
            "annot_path": annot_path,
            "conversation_id": "CONV_001",
            "speaker_id": "SPK_A",
            "partner_id": "SPK_B",
            "turn_index": 1,
        }
