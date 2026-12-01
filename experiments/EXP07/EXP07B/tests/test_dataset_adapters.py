"""
Unit tests for VYRA EXP-07B Dataset Schemas, Adapters, and Integrity Validator.
"""

import os
import unittest
import tempfile
import shutil
import numpy as np
import soundfile as sf

from src.data.schemas.dataset_record import DatasetRecord, ContinuousAffectTrace, ConversationalTurnMetadata
from src.data.adapters.crema_d import CremaDAdapter
from src.data.adapters.msp_conversation import MSPConversationAdapter
from src.data.validation.dataset_integrity import DatasetIntegrityValidator


class TestDatasetSchemasAndAdapters(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.crema_audio_dir = "datasets/raw/crema_d/AudioWAV"
        self.demographics_csv = "datasets/raw/crema_d/VideoDemographics.csv"

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_dataset_record_serialization_roundtrip(self):
        """Tests that DatasetRecord serializes to dict/json and reconstructs cleanly."""
        aff = ContinuousAffectTrace(
            valence=0.45,
            arousal=-0.12,
            dominance=0.88,
            time_step_sec=0.1,
            timestamps_sec=[0.0, 0.1, 0.2],
            valence_series=[0.4, 0.45, 0.5],
            arousal_series=[-0.1, -0.12, -0.15],
            dominance_series=[0.85, 0.88, 0.9],
        )
        turn = ConversationalTurnMetadata(
            conversation_id="CONV_042",
            turn_index=5,
            turn_start_sec=12.4,
            turn_end_sec=15.1,
            speaker_id="SPK_101",
            partner_speaker_id="SPK_102",
            is_overlapping=False,
        )
        record = DatasetRecord(
            record_id="test_rec_001",
            dataset_name="TestDataset",
            record_type="continuous_turn",
            audio_path="/tmp/test.wav",
            duration_sec=2.7,
            sample_rate=16000,
            channels=1,
            speaker_id="SPK_101",
            speaker_metadata={"age": 28, "gender": "female"},
            text_transcript="Testing serialization roundtrip",
            categorical_emotion="happy",
            emotion_intensity="medium",
            continuous_affect=aff,
            turn_metadata=turn,
            sha256="abcdef123456",
            custom_attributes={"attr1": "value1"},
        )

        d = record.to_dict()
        self.assertEqual(d["record_id"], "test_rec_001")
        self.assertEqual(d["continuous_affect"]["valence"], 0.45)
        self.assertEqual(d["turn_metadata"]["conversation_id"], "CONV_042")

        # JSON serialization
        j = record.to_json()
        self.assertIn("CONV_042", j)

        # Reconstruction
        reconstructed = DatasetRecord.from_dict(d)
        self.assertEqual(reconstructed.record_id, record.record_id)
        self.assertEqual(reconstructed.continuous_affect.valence, 0.45)
        self.assertEqual(reconstructed.turn_metadata.turn_index, 5)

    def test_crema_d_filename_parsing(self):
        """Tests parsing of valid and invalid CREMA-D file names."""
        parsed = CremaDAdapter.parse_filename("1001_DFA_ANG_XX.wav")
        self.assertEqual(parsed["actor_id"], "1001")
        self.assertEqual(parsed["sentence_code"], "DFA")
        self.assertEqual(parsed["emotion_code"], "ANG")
        self.assertEqual(parsed["intensity_code"], "XX")

        with self.assertRaises(ValueError):
            CremaDAdapter.parse_filename("invalid_format_name.wav")

    def test_crema_d_adapter_real_audio_record(self):
        """Tests loading an actual recovered CREMA-D audio file."""
        test_file = os.path.join(self.crema_audio_dir, "1001_DFA_ANG_XX.wav")
        if not os.path.exists(test_file):
            self.skipTest("CREMA-D audio files not available locally")

        adapter = CremaDAdapter(
            data_dir=self.crema_audio_dir,
            demographics_path=self.demographics_csv
        )
        rec = adapter.load_record(test_file, compute_sha256=True)

        self.assertEqual(rec.dataset_name, "CREMA-D")
        self.assertEqual(rec.record_type, "categorical_utterance")
        self.assertEqual(rec.sample_rate, 16000)
        self.assertEqual(rec.channels, 1)
        self.assertGreater(rec.duration_sec, 1.0)
        self.assertEqual(rec.categorical_emotion, "angry")
        self.assertEqual(rec.speaker_id, "1001")
        # Demographics join
        self.assertEqual(rec.speaker_metadata.get("gender"), "male")
        self.assertEqual(rec.speaker_metadata.get("age"), 51)
        self.assertEqual(rec.sha256, "c6f94b2592487c7556bd86df7df6e8f4420d1b9c11414aeec9d8e5e640b51495")
        # Strict policy: no continuous affect on acted discrete dataset
        self.assertIsNone(rec.continuous_affect)

    def test_msp_conversation_adapter_synthetic_fixture(self):
        """Tests MSP-Conversation adapter using synthetic fixture with continuous VAD."""
        fix = MSPConversationAdapter.create_synthetic_fixture(self.temp_dir)
        adapter = MSPConversationAdapter(audio_dir=self.temp_dir)

        turn_meta = ConversationalTurnMetadata(
            conversation_id=fix["conversation_id"],
            turn_index=fix["turn_index"],
            turn_start_sec=0.0,
            turn_end_sec=2.0,
            speaker_id=fix["speaker_id"],
            partner_speaker_id=fix["partner_id"],
            is_overlapping=False,
        )

        record = adapter.load_turn_record(
            wav_path=fix["wav_path"],
            turn_meta=turn_meta,
            annot_path=fix["annot_path"]
        )

        self.assertEqual(record.dataset_name, "MSP-Conversation")
        self.assertEqual(record.record_type, "continuous_turn")
        self.assertEqual(record.sample_rate, 16000)
        self.assertIsNotNone(record.continuous_affect)
        self.assertIsNotNone(record.continuous_affect.valence_series)
        self.assertEqual(len(record.continuous_affect.timestamps_sec), 20)
        self.assertAlmostEqual(record.continuous_affect.time_step_sec, 0.1, places=2)

    def test_msp_conversation_vad_out_of_bounds_rejection(self):
        """Tests that out-of-bounds VAD scores (> 1.0 or < -1.0) trigger validation error."""
        bad_annot_path = os.path.join(self.temp_dir, "bad_vad.csv")
        with open(bad_annot_path, "w", newline="") as f:
            f.write("timestamp_sec,valence,arousal,dominance\n0.0,5.8,0.2,0.1\n")

        adapter = MSPConversationAdapter(audio_dir=self.temp_dir)
        with self.assertRaises(ValueError):
            adapter.parse_continuous_annotation_file(bad_annot_path)

    def test_dataset_integrity_validator_corrupt_file_rejection(self):
        """Tests that DatasetIntegrityValidator correctly identifies corrupt / non-audio files."""
        # Create valid WAV
        valid_wav = os.path.join(self.temp_dir, "valid.wav")
        audio = np.zeros(16000, dtype=np.float32)
        sf.write(valid_wav, audio, 16000, subtype="PCM_16")

        # Create corrupt pseudo-WAV (text file with .wav extension)
        corrupt_wav = os.path.join(self.temp_dir, "corrupt.wav")
        with open(corrupt_wav, "wb") as f:
            f.write(b"NOT_A_RIFF_HEADER_CORRUPTED_STREAM")

        validator = DatasetIntegrityValidator(target_dir=self.temp_dir)
        val_rep = validator.validate_file(valid_wav)
        self.assertTrue(val_rep["is_valid"])

        corrupt_rep = validator.validate_file(corrupt_wav)
        self.assertFalse(corrupt_rep["is_valid"])
        self.assertTrue(any("Acoustic decode exception" in e for e in corrupt_rep["errors"]))


if __name__ == "__main__":
    unittest.main()
