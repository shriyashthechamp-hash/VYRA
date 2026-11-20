# VYRA — Acoustic Paralinguistic Intelligence

> **Detecting and estimating vocal affective states from speech audio alone — decoupling paralinguistic delivery from lexical content.**

---

## 1. Overview
VYRA is an audio machine learning engine built to analyze *how* speech is delivered (prosody, fundamental frequency dynamics, voice perturbation, and spectral tilt) rather than *what* lexical words are spoken.

### Key Capabilities
- Continuous Arousal & Valence Tracking
- Vocal Affective State Classification (Calm, Stressed, Angry, Evasive, Distressed, Resigned, Cooperative)
- Hard Deterministic Safety Layer (Distress Interception, Human Handoff)
- Rigorous Content-Invariance Verification (Matched-Text Acoustic Generalization)

---

## 2. Directory Structure
```
VYRA/
├── research/
│   ├── dataset_audits/      # Audits for RAVDESS, CREMA-D, and MSP-Podcast
│   └── visualizations/        # Inspection plots (waveform, mel-spec, F0 contours)
├── datasets/
│   ├── raw/                 # Original dataset archives
│   ├── processed/           # Cached acoustic feature matrices
│   └── metadata/            # Manifests, splits, and registries
├── docs/
│   └── PROJECT_STATUS.md    # Active system status & progress log
├── experiments/
│   ├── EXPERIMENT_LOG.md    # Experiment configurations and findings
│   ├── results_exp01.json   # EXP-01 metrics (5-fold Speaker-Independent CV)
│   └── results_exp02_content_invariance.json # EXP-02 metrics (Matched-text)
├── src/
│   ├── audio/               # Safe audio I/O, resampling, validation
│   ├── data/                # Manifest generation and partitioning
│   ├── features/            # 77-dimensional acoustic feature extraction
│   ├── models/              # Baseline models & content-invariance experiments
│   ├── evaluation/          # Paralinguistic metrics (UAR, Macro F1, CCC)
│   └── safety/              # Deterministic safety rules and handoff policies
└── scripts/
    └── inspect_audio.py     # End-to-end audio inspection runner
```

---

## 3. Quickstart

### Virtual Environment Setup
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install numpy scipy soundfile librosa pandas scikit-learn matplotlib
```

### Run Audio Inspection & Verification
```bash
python scripts/inspect_audio.py
```

### Run Speaker-Independent Baseline (EXP-01)
```bash
python src/models/baseline_experiment.py
```

### Run Content-Invariance & Matched-Text Validation (EXP-02)
```bash
python src/models/matched_text_experiment.py
```
