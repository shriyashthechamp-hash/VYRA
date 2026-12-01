"""
VYRA Unified Dataset Record Schema.

Defines standardized, type-safe data models representing paralinguistic audio records,
supporting both static categorical speech utterances and continuous time-resolved
conversational turns (Valence, Arousal, Dominance).
"""

from dataclasses import dataclass, field, asdict
from typing import Dict, Any, Optional, List
import json


@dataclass
class ContinuousAffectTrace:
    """Represents time-series or scalar continuous affect annotations (VAD)."""
    valence: Optional[float] = None
    arousal: Optional[float] = None
    dominance: Optional[float] = None
    time_step_sec: Optional[float] = None
    timestamps_sec: Optional[List[float]] = None
    valence_series: Optional[List[float]] = None
    arousal_series: Optional[List[float]] = None
    dominance_series: Optional[List[float]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v is not None}


@dataclass
class ConversationalTurnMetadata:
    """Metadata specific to naturalistic conversational turns."""
    conversation_id: str
    turn_index: int
    turn_start_sec: float
    turn_end_sec: float
    speaker_id: str
    partner_speaker_id: Optional[str] = None
    is_overlapping: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DatasetRecord:
    """
    Standardized atomic representation of a speech affect recording.
    Unifies acted discrete datasets (RAVDESS, CREMA-D) with naturalistic continuous corpora (MSP-Conversation).
    """
    record_id: str
    dataset_name: str
    record_type: str  # "categorical_utterance" or "continuous_turn"
    audio_path: str
    duration_sec: float
    sample_rate: int = 16000
    channels: int = 1
    speaker_id: str = ""
    speaker_metadata: Dict[str, Any] = field(default_factory=dict)
    text_transcript: Optional[str] = None
    categorical_emotion: Optional[str] = None
    emotion_intensity: Optional[str] = None
    continuous_affect: Optional[ContinuousAffectTrace] = None
    turn_metadata: Optional[ConversationalTurnMetadata] = None
    sha256: Optional[str] = None
    custom_attributes: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        if self.continuous_affect:
            data["continuous_affect"] = self.continuous_affect.to_dict()
        if self.turn_metadata:
            data["turn_metadata"] = self.turn_metadata.to_dict()
        return data

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DatasetRecord":
        aff = data.get("continuous_affect")
        turn = data.get("turn_metadata")
        
        aff_obj = ContinuousAffectTrace(**aff) if aff else None
        turn_obj = ConversationalTurnMetadata(**turn) if turn else None
        
        cleaned = dict(data)
        cleaned["continuous_affect"] = aff_obj
        cleaned["turn_metadata"] = turn_obj
        return cls(**cleaned)
