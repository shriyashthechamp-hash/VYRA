# VYRA Unified Dataset Schema & Interface Specification

**Date:** 2026-11-30  
**Phase:** EXP-07B (Phase 5 — Unified Dataset Schema & Interface)  
**Modules:**  
- `src/data/schemas/dataset_record.py`
- `src/data/adapters/crema_d.py`
- `src/data/adapters/msp_conversation.py`
- `src/data/validation/dataset_integrity.py`

---

## 1. Motivation & Architecture Philosophy

Prior to EXP-07, VYRA operated exclusively on RAVDESS (acted, isolated utterances, 8 discrete classes). To scale paralinguistic intelligence into real-world conversational dynamics (EXP-07 and beyond), the system must ingest:
1. **Discrete Acted Speech:** Fixed-sentence, discrete emotion classes, single speakers (e.g., RAVDESS, CREMA-D).
2. **Continuous Naturalistic Dialogue:** Multi-turn, dyadic/conversational, continuous time-series affect (Valence, Arousal, Dominance) (e.g., MSP-Conversation, IEMOCAP).

Instead of fragmented pipeline forks or ad-hoc scripts, VYRA introduces the **Unified Dataset Interface**. It decouples downstream acoustic encoders (WavLM Base Plus) and temporal regressors/classifiers from raw file formats and corpus idiosyncrasies.

---

## 2. Core Schema Components

```
                   ┌─────────────────────────────────────────┐
                   │              DatasetRecord              │
                   └────────────────────┬────────────────────┘
                                        │
           ┌────────────────────────────┼────────────────────────────┐
           ▼                            ▼                            ▼
┌──────────────────────┐    ┌──────────────────────┐    ┌──────────────────────────┐
│  Acoustic Properties │    │ Discrete Attributes  │    │  Continuous Dimensions   │
│  - audio_path        │    │  - categorical_emo   │    │  ContinuousAffectTrace:  │
│  - sample_rate: 16k  │    │  - emotion_intensity │    │  - valence (mean/series) │
│  - channels: 1       │    │  - transcript        │    │  - arousal (mean/series) │
│  - duration_sec      │    │  - speaker_id        │    │  - dominance (mean/series│
│  - sha256 checksum   │    │  - demographics      │    │  - timestamps_sec        │
└──────────────────────┘    └──────────────────────┘    └─────────────┬────────────┘
                                                                      │
                                                        ┌─────────────▼────────────┐
                                                        │ Conversational Turn Meta │
                                                        │ - conversation_id        │
                                                        │ - turn_index             │
                                                        │ - turn_start / end_sec   │
                                                        │ - partner_speaker_id     │
                                                        │ - is_overlapping         │
                                                        └──────────────────────────┘
```

### 2.1 `DatasetRecord` Specification
- `record_id` (`str`): Globally unique identifier across all ingested datasets (e.g., `crema_d_1001_DFA_ANG_XX` or `msp_conv_001_spk_A_turn_0001`).
- `dataset_name` (`str`): Originating corpus identifier (`"CREMA-D"`, `"RAVDESS"`, `"MSP-Conversation"`).
- `record_type` (`str`): Type discriminator: `"categorical_utterance"` vs. `"continuous_turn"`.
- `audio_path` (`str`): Absolute filesystem path to standardized 16 kHz Mono WAV audio.
- `duration_sec` (`float`): Utterance or turn length in seconds.
- `sample_rate` (`int`): Audio sampling rate (standardized to 16,000 Hz).
- `channels` (`int`): Channel count (standardized to 1 / Mono).
- `speaker_id` (`str`): Unique speaker ID within dataset.
- `speaker_metadata` (`dict`): Demographics (gender, age, race, ethnicity).
- `text_transcript` (`Optional[str]`): Spoken linguistic prompt or dialogue transcript.
- `categorical_emotion` (`Optional[str]`): Normalized discrete label (`"angry"`, `"happy"`, `"sad"`, `"neutral"`, `"fearful"`, `"disgust"`).
- `emotion_intensity` (`Optional[str]`): Expressive intensity level (`"low"`, `"medium"`, `"high"`, `"unspecified"`).
- `continuous_affect` (`Optional[ContinuousAffectTrace]`): Time-resolved continuous VAD trajectories.
- `turn_metadata` (`Optional[ConversationalTurnMetadata]`): Dialogue turn boundaries, partner ID, overlap flags.
- `sha256` (`Optional[str]`): Bit-level verification hash.
- `custom_attributes` (`dict`): Corpus-specific raw fields.

---

## 3. Adapter Implementations

### 3.1 `CremaDAdapter` (`src/data/adapters/crema_d.py`)
- Ingests verified 7,442 CREMA-D WAV files.
- Automatically parses filename syntax: `<ActorID>_<SentenceCode>_<EmotionCode>_<IntensityCode>.wav`.
- Joins actor demographic metadata from `VideoDemographics.csv` (Age, Gender, Race, Ethnicity).
- Normalizes emotion codes to lowercase canonical strings.
- Sets `record_type="categorical_utterance"`.
- Sets `continuous_affect=None` (strictly adhering to VYRA's policy forbidding synthetic VAD fabrication).

### 3.2 `MSPConversationAdapter` (`src/data/adapters/msp_conversation.py`)
- Ingests naturalistic dyadic conversational sessions.
- Parses continuous VAD time-series CSVs into `ContinuousAffectTrace` with sub-second resolution.
- Validates that affect values fall strictly within normalized mathematical bounds ($[-1.0, 1.0]$).
- Attaches turn-taking context (`turn_start_sec`, `turn_end_sec`, `partner_speaker_id`, `is_overlapping`).
- Provides synthetic fixture factory (`create_synthetic_fixture`) enabling CI/CD verification without raw corpus files.

### 3.3 `DatasetIntegrityValidator` (`src/data/validation/dataset_integrity.py`)
- Standalone verification engine capable of crawling any speech dataset directory.
- Evaluates audio decodability via `soundfile`, checks headers, sampling rate, mono channels, and duration boundaries.
- Computes SHA-256 hashes and verifies 100% compliance against reference manifests.
- Returns structured JSON-serializable diagnostic reports.
