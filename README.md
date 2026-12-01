<p align="center">
  <img src="docs/assets/vyra-hero.png" alt="VYRA — Acoustic Intelligence for Responsible Debt Collections (Perfios × IIT Bombay Techfest 2026, Theme 1 Problem 1)" width="100%" />
</p>

<h1 align="center">VYRA — Acoustic Intelligence for Responsible Debt Collections</h1>

<p align="center">
  <strong>Paralinguistic state detection from voice, not transcript.</strong><br/>
  <em>Understand the voice. Protect the borrower. Keep humans accountable.</em>
</p>

<p align="center">
  <strong>Perfios × IIT Bombay Techfest 2026</strong> · Agentic AI in BFSI · Theme 1: Debt Collections · Problem 1
</p>

<p align="center">
  <a href="https://github.com/shriyashthechamp-hash/VYRA"><strong>View GitHub Repository</strong></a>
  &nbsp;&nbsp;·&nbsp;&nbsp;
  <a href="https://drive.google.com/drive/folders/12NSFOimgAZoFxKEiOS1VuNUYSwypxDIU?usp=sharing"><strong>Open VYRA Project Drive</strong></a>
  &nbsp;&nbsp;·&nbsp;&nbsp;
  <a href="#the-vyra-approach">System Architecture</a>
  &nbsp;&nbsp;·&nbsp;&nbsp;
  <a href="#research-and-experiments">Verified Benchmarks</a>
  &nbsp;&nbsp;·&nbsp;&nbsp;
  <a href="#installation-and-quick-start">Quick Start</a>
</p>

---

## Table of Contents

- [Project Overview](#project-overview)
- [The Problem](#the-problem)
- [The VYRA Approach](#the-vyra-approach)
- [Core Technical Components](#core-technical-components)
- [Paralinguistic State Model](#paralinguistic-state-model)
- [Safety-First Design](#safety-first-design)
- [Research and Experiments](#research-and-experiments)
- [Datasets](#datasets)
- [System Architecture and Technology Stack](#system-architecture-and-technology-stack)
- [Repository Structure](#repository-structure)
- [Installation and Quick Start](#installation-and-quick-start)
- [Usage and Examples](#usage-and-examples)
- [Screenshots and Visual Documentation](#screenshots-and-visual-documentation)
- [Evaluation and Limitations](#evaluation-and-limitations)
- [Responsible AI and Privacy](#responsible-ai-and-privacy)
- [Roadmap](#roadmap)
- [Team and Acknowledgements](#team-and-acknowledgements)
- [Project Documentation](#project-documentation)

---

## Project Overview

**VYRA** is an acoustic-paralinguistic intelligence system built to estimate vocal affective states directly from speech waveforms — independently of spoken words or Automatic Speech Recognition (ASR) transcripts — and to gate operational debt-collection guidance behind deterministic safety policies.

Most conversational analytics pipelines in banking and debt collections rely on transcribing speech to text and running sentiment classification over transcripts. That approach misses the acoustic reality of a difficult call:

- **Transcripts flatten delivery.** The sentence *"I will pay by Friday"* reads identically in text whether spoken calmly, spoken through tears, or spoken under acute panic.
- **Acoustic signals carry paralinguistic cues.** Fundamental frequency ($F_0$) contours, speaking rate, harmonic structure, vocal-fold perturbation, and spectral dynamics encode physiological arousal and vocal strain that lexical models cannot observe.
- **Safety requires deterministic control.** In regulated financial interactions, probabilistic affect estimates must never be wired directly into automated collection escalation. High-risk distress or model uncertainty must route conservatively toward protective handling and human accountability.

Every claim in this repository is explicitly separated into four verification statuses:

| Status Tag | Definition |
| :--- | :--- |
| **`IMPLEMENTED`** | Demonstrably present in the repository codebase and executable locally. |
| **`EXPERIMENTALLY VALIDATED`** | Supported by reproducible experiment scripts and logged metric artifacts in `experiments/`. |
| **`PROPOSED`** | Architecturally designed for the hackathon roadmap, not yet implemented in code. |
| **`NOT YET VALIDATED`** | Implemented or proposed, but lacking sufficient out-of-domain or naturalistic validation. |

---

## The Problem

Building a reliable paralinguistic engine for debt collections requires solving three coupled scientific challenges:

| Challenge | Why Conventional SER Pipelines Fail | How VYRA Addresses It |
| :--- | :--- | :--- |
| **1. Lexical Leakage** | Speech models frequently memorize specific words, sentence templates, or speaker identity rather than vocal delivery. Random CV splits hide this failure behind inflated accuracy. | Enforces strict speaker-grouped 5-fold cross-validation (`EXP-01`) and a 2×2 speaker-disjoint × statement-disjoint content-invariance matrix (`EXP-02-V2`), plus intermediate WavLM layer probing (`EXP-05`) before phonetic abstraction. |
| **2. Telephony Degradation** | Real collections calls traverse 8 kHz narrowband PSTN/mobile channels (300–3,400 Hz bandpass), lossy codecs, and background room noise that break studio-trained acoustic models. | Benchmarks every representation under 8 kHz resampling, 300–3,400 Hz bandpass filtering, and additive noise (`EXP-05`), and replaces blind peak normalization with a bounded `+18 dB` physical integrity gate (`EXP-06F`). |
| **3. Domain Shift & Hallucination** | Acted emotional corpora differ from spontaneous financial conversations, and closed-set classifiers force high-confidence emotion labels onto silence, music, or out-of-domain speech. | Projects 1536D WavLM embeddings onto the unit hypersphere $S^{1535}$ using nearest-centroid cosine distance (`EXP-06E`/`06F`), withholding probabilities completely on out-of-distribution inputs. |

---

## The VYRA Approach

VYRA processes raw speech waveforms through a strict, safety-gated sequence where acoustic inference is completely independent of transcript semantics:

```text
Audio Input (16 kHz Mono PCM / Live Mic / Telephony)
  → Audio Quality Gate (Duration, Clipping, DC Removal, Energy Floor, STFT VAD, +18 dB Gain Cap)
  → WavLM Base Plus Acoustic Representation (Frozen Layer 5, 1536D Temporal Mean ⊕ Std)
  → Paralinguistic State Estimation (Implemented: 8-Class Discrete | Proposed: Continuous V/A & 1 Hz Window)
  → Uncertainty / OOD Detection (Unit-Sphere Cosine Distance on S^1535, 5-Tier Abstention)
  → Deterministic Safety Engine (Hard Policy Overrides; Blocks Coercive Escalation)
  → Optional Contextual Reasoning [PROPOSED — Downstream Only, Cannot Override Safety]
  → Safe Guidance / Mandatory Human Handoff
```

<p align="center">
  <img src="docs/assets/vyra-architecture.png" alt="VYRA End-to-End Acoustic-to-Decision System Architecture showing implemented, experimentally validated, and proposed layers" width="100%" />
</p>

Key architectural principles:
1. **No transcript dependency:** Acoustic inference operates purely on 16 kHz mono waveforms.
2. **Intermediate representation backbone:** Frozen `microsoft/wavlm-base-plus` (94.4M parameters) probed at Layer 5 preserves prosodic and spectral nuance discarded by the final phonetic layer.
3. **Explicit uncertainty & OOD gating:** Out-of-distribution inputs cannot masquerade as confident affective predictions.
4. **Deterministic safety authority:** Hard policy rules govern operational actions; optional downstream contextual reasoning cannot override safety decisions or suppress human handoff.

---

## Core Technical Components

Only components verified directly in the repository are marked implemented; planned extensions are explicitly labeled.

| Component | Purpose | Technical Implementation | Status | Source Location |
| :--- | :--- | :--- | :---: | :--- |
| **Audio Ingestion & Preprocessing** | Safe WAV/audio decoding, mono downmix, 16 kHz resampling, pYIN $F_0$ extraction | `soundfile`, `librosa`, DC centering, bounded safe gain (`≤ +18 dB` / `8.0×`) | `IMPLEMENTED` | [`src/audio/processor.py`](src/audio/processor.py), [`src/server/app.py`](src/server/app.py) |
| **Audio Quality Gate & VAD** | Rejects corrupt, silent, clipped, or non-speech audio before neural inference | Duration `[0.50s, 10.00s]`, raw clipping `≤ 2%`, Peak `≥ 0.005`, RMS `≥ 0.0005`, STFT VAD (`≥ 0.40s`, `≥ 15%` active); `2.31 ms` CPU | `IMPLEMENTED` · `EXPERIMENTALLY VALIDATED` | [`src/server/app.py`](src/server/app.py) |
| **Handcrafted Acoustic Features** | Classical 77-dimensional prosodic/spectral baseline | $F_0$ statistics, RMS energy, spectral centroid/bandwidth/rolloff/flux, voicing ratio, 13 MFCCs + deltas | `IMPLEMENTED` · `EXPERIMENTALLY VALIDATED` | [`src/features/acoustic_features.py`](src/features/acoustic_features.py) |
| **WavLM Base Plus Representation** | Self-supervised acoustic feature extraction without fine-tuning | Frozen `microsoft/wavlm-base-plus`; Layer 5 hidden states pooled via `768D mean ⊕ 768D std` (`1536D`); `47.8–60.5 ms` CPU | `IMPLEMENTED` · `EXPERIMENTALLY VALIDATED` | [`src/features/layerwise_wavlm.py`](src/features/layerwise_wavlm.py), [`src/features/wavlm_extractor.py`](src/features/wavlm_extractor.py) |
| **Discrete Paralinguistic Head** | Speaker-independent vocal affect classification | `StandardScaler` + L2-regularized Logistic Regression (`C=1.0`) over 8 RAVDESS classes (`0.23 ms` CPU) | `IMPLEMENTED` · `EXPERIMENTALLY VALIDATED` | [`src/models/exp05_layerwise.py`](src/models/exp05_layerwise.py), [`models/wavlm_layer5_logreg.joblib`](models/wavlm_layer5_logreg.joblib) |
| **Temporal Inference** | Capturing non-stationary emotional trajectories across an utterance | Offline frame-sequence extraction and $K=2..4$ segment pooling implemented; live `1 Hz` sliding-window streaming proposed | `IMPLEMENTED` (Offline) · `PROPOSED` (Live Streaming) | [`src/features/extract_frame_sequences.py`](src/features/extract_frame_sequences.py) |
| **Confidence & OOD Detection** | Prevents silent noise, music, or domain-shifted speech from generating false predictions | Nearest-centroid cosine distance on unit hypersphere $S^{1535}$ ($\tau_{\text{in}}=0.027$, $\tau_{\text{out}}=0.042$); `0.04 ms` CPU; 5-tier abstention | `IMPLEMENTED` · `EXPERIMENTALLY VALIDATED` | [`src/features/ood_detector.py`](src/features/ood_detector.py), [`models/ood_metadata.json`](models/ood_metadata.json) |
| **Deterministic Safety Rules** | Enforces protective routing and prohibits coercive collection escalations | Rule-based `SafetyPolicyEngine` with distress override, low-confidence gating, de-escalation protocol, and prohibited-action lists | `IMPLEMENTED` · `NOT YET VALIDATED` (on live calls) | [`src/safety/rules.py`](src/safety/rules.py) |
| **Continuous Valence / Arousal Head** | Time-resolved $[-1.0, +1.0]$ dimensional affect regression | Multi-task regression head trained with Concordance Correlation Coefficient (CCC) loss on naturalistic conversational speech | `PROPOSED` | See [`research/round1_submission/VYRA_CAPABILITY_MATRIX.csv`](research/round1_submission/VYRA_CAPABILITY_MATRIX.csv) |
| **Optional Contextual Reasoning** | Downstream agent phrasing suggestions after safety gating | Optional LLM reasoning layer strictly downstream of `SafetyPolicyEngine`; cannot alter or override safety routing | `PROPOSED` | Architectural specification only |
| **Interactive Web Workspace** | Localhost audio inspection, waveform playback, live diagnostics, and OOD telemetry | React 18 + TypeScript + Vite + WaveSurfer.js + Recharts connected to Python HTTP inference server | `IMPLEMENTED` | [`web/src/App.tsx`](web/src/App.tsx), [`src/server/frontend_server.py`](src/server/frontend_server.py) |

---

## Paralinguistic State Model

### Current Implementation vs. Proposed Taxonomy

- **Currently Implemented (`IMPLEMENTED` on acted studio speech):** The production Layer 5 classifier predicts the **8-class RAVDESS taxonomy** (`neutral`, `calm`, `happy`, `sad`, `angry`, `fearful`, `disgust`, `surprised`) with calibrated softmax entropy and 5-tier OOD gating.
- **Proposed Continuous Affect (`PROPOSED`):** Time-resolved **Valence** ($[-1.0, +1.0]$) and **Arousal** ($[-1.0, +1.0]$) estimated via CCC-optimized regression heads on naturalistic conversational speech (pending corpus acquisition).
- **Proposed 7-Category Collections Taxonomy (`PROPOSED`):**

| Proposed Category | Acoustic / Paralinguistic Role | Current Validation Status |
| :--- | :--- | :---: |
| **Calm** | Low-to-moderate arousal, stable pitch, steady phrasing | `PROPOSED` (mapped from RAVDESS `calm`/`neutral`) |
| **Stressed** | Elevated vocal tension, higher $F_0$ variability, rapid tempo | `PROPOSED` |
| **Angry** | High arousal, steep spectral energy, forceful vocal onset | `PROPOSED` (mapped from RAVDESS `angry`) |
| **Evasive** | Hesitation / prosodic discontinuity patterns *(strictly non-accusatory)* | `PROPOSED` · `NOT YET VALIDATED` |
| **Distressed** | Acute vocal tremor, crying indicators, high negative arousal | `PROPOSED` (safety proxy via `sad`/`fearful`) |
| **Resigned** | Low energy, flat pitch contour, subdued vocal effort | `PROPOSED` |
| **Cooperative** | Steady, engaged acoustic delivery | `PROPOSED` |

> **Epistemic Boundary:** Vocal affect estimates are probabilistic acoustic indicators — **never** clinical diagnoses of a person's mental state. VYRA does **not** treat vocal features as proof of dishonesty, deception, repayment intent, or creditworthiness. Any future commitment-credibility metric is strictly framed as an acoustic stability/uncertainty cue prompting empathetic clarification, never as a lie detector.

---

## Safety-First Design

Safety governance in VYRA is deterministic, auditable, and decoupled from neural network optimization.

<p align="center">
  <img src="docs/assets/vyra-safety-engine.png" alt="VYRA Deterministic Safety Engine and Five-Tier Abstention Governance Diagram" width="100%" />
</p>

### Mandatory Safety Invariant

```text
Distress / High-Risk Vulnerability  ──►  Protective Routing  ──►  HUMAN HANDOFF
```

No pathway exists from detected distress, acute anxiety, or vulnerability to intensified collection pressure, script continuation, or threats of legal escalation.

### Four Proposed Collections Action Routes

| Route | Trigger Condition | Operational Behaviour |
| :--- | :--- | :--- |
| **`CONTINUE`** | `IN_DISTRIBUTION` + Calm / Cooperative + Nominal Confidence | Standard, respectful conversational workflow. |
| **`SLOW DOWN & EMPATHISE`** | Stressed / Angry / Elevated Agitation | De-escalation guidance: acknowledge frustration, lower speaking rate, avoid interrupting. |
| **`OFFER HUMAN-REVIEWED RESTRUCTURING`** | Resigned / Hardship Indicators / High Hesitation | Prompt human agent to explore flexible payment plans or hardship support. |
| **`HUMAN HANDOFF`** | Distressed / High-Risk Vulnerability / Low Confidence (`< 0.40`) / `OUT_OF_DISTRIBUTION` | Hard override (`requires_human_intervention = True`, `allow_autonomous_interaction = False`). Immediately halts automated collection scripts. |

### Safety Guarantees Enforced by Architecture
- **Conservative handling of uncertainty:** Predictions below the confidence threshold (`< 0.40` in `src/safety/rules.py`) or flagged `UNCERTAIN` cannot trigger pressure or escalation.
- **Complete OOD suppression:** When cosine distance exceeds $\tau_{\text{out}} = 0.042$, `src/server/app.py` withholds predicted classes and softmax probabilities (`"suppressed": true`).
- **Downstream LLM isolation:** Any optional contextual reasoning layer runs *after* deterministic safety gating and has zero authority to override a `HUMAN HANDOFF` or prohibited-action block.
- **Human accountability:** Sensitive borrower outcomes remain under explicit human judgment.

---

## Research and Experiments

All numerical results below come directly from reproducible scripts and logged artifacts in [`experiments/`](experiments/). Retracted and exploratory protocols are explicitly disclosed.

<p align="center">
  <img src="docs/assets/vyra-experiment-results.png" alt="VYRA Verified Experimental Benchmarks: Speaker-Independent UAR Progression and EXP-06E OOD Geometry Comparison" width="100%" />
</p>

### Chronological Experiment Ledger

| ID | Status | Research Question | Dataset & Protocol | Key Verified Result | Limitations / Notes | Artifact |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- |
| **EXP-00** | `VALIDATED` | Audio I/O & integrity sanity check | RAVDESS (1,440 WAVs) | **100% file integrity** (1,440/1,440 valid) | Studio speech only | [`scripts/inspect_audio.py`](scripts/inspect_audio.py) |
| **EXP-01** | `VALIDATED` | Classical acoustic baseline with speaker independence | RAVDESS, 5-fold grouped actor CV (24 actors) | **SVM UAR: 46.98 ± 3.92%** (Acc 48.12%, F1 46.21%) | Exposed 14.31% gender gap; proved random split (69.8%) leaked speaker identity | [`experiments/EXP01_VALIDATION.md`](experiments/EXP01_VALIDATION.md) |
| **EXP-02** | `RETRACTED` | Preliminary cross-statement test | RAVDESS S1 vs S2 (all 24 actors) | *60.77% Acc (Invalidated)* | **Confounded by speaker overlap** across statements; superseded by EXP-02-V2 | [`experiments/EXP02_VALIDATION.md`](experiments/EXP02_VALIDATION.md) |
| **EXP-02-V2** | `VALIDATED` | Strict speaker-disjoint & lexically-disjoint content invariance | RAVDESS 2×2 factorial matrix (Actors 1–12 vs 13–24 × S1/S2) | **C4 True CI: 41.11 ± 2.57% Acc** (UAR 39.98%, **93.07% lexical retention**) | RAVDESS contains only 2 fixed sentences; does not cover spontaneous vocabulary | [`experiments/EXP02_SPEAKER_DISJOINT.md`](experiments/EXP02_SPEAKER_DISJOINT.md) |
| **EXP-03** | `VALIDATED` | Frozen `wavlm-base-plus` (Layer 12, 1536D) vs handcrafted | RAVDESS, identical 5-fold grouped CV & 2×2 matrix | **LogReg UAR: 65.74 ± 3.14%** (+18.76 pp); C4 CI: **43.06%** (86.60% retention); gender gap reduced to **8.75%** | Whole-utterance pooled categorical classification | [`experiments/EXP03_WAVLM_REPORT.md`](experiments/EXP03_WAVLM_REPORT.md) |
| **EXP-04** | `VALIDATED` | Does concatenating 4 handcrafted prosodic features improve WavLM? | RAVDESS 5-fold grouped CV + 1,000-resample actor bootstrap | **Hybrid UAR: 66.06 ± 4.38%** (+0.32 pp, **$p = 0.5400$, not significant**) | Negative result: static prosody concatenation is redundant with WavLM attention | [`experiments/EXP04_HYBRID_REPORT.md`](experiments/EXP04_HYBRID_REPORT.md) |
| **EXP-05** | `VALIDATED` | Layer-wise probing (Layers 0–12), temporal slicing, & telephony robustness | RAVDESS 5-fold CV + Nested grouped CV + 8 kHz / bandpass / noise | **Layer 5 Peak UAR: 76.84 ± 4.42%** (+11.10 pp over L12); **Nested CV UAR: 76.43%**; **8 kHz (L6): 75.14%** (-0.02%); **Bandpass (L6): 71.27%**; $K=4$ segments: **76.89%** | Severe noise (+10 dB SNR) still degrades performance across all layers | [`experiments/EXP05_LAYERWISE_REPORT.md`](experiments/EXP05_LAYERWISE_REPORT.md) |
| **EXP-06D** | `VALIDATED` | Forensic audit of historical Euclidean OOD thresholds | Reconciled 5-fold CV + isotropic noise probe | Exposed threshold leakage (`45/54` fit on all 24 actors), **100% noise false acceptance** in Euclidean 1536D, and blind peak-norm noise amplification | Downgraded historical EXP-06C 92.92% figure to exploratory | [`experiments/EXP06D/EXP06D_INDEPENDENT_OOD_AUDIT.md`](experiments/EXP06D/EXP06D_INDEPENDENT_OOD_AUDIT.md) |
| **EXP-06E / 06F** | `VALIDATED` | Hyperspherical Cosine OOD + physical quality gate + production integration | Reconciled 5-fold CV + 12-sample challenge suite + 24 regression tests | **Cosine In-Domain: 93.13 ± 4.02%**, **Noise FA: 0.00%**, **FRR: 1.32%**; **CPU Latency: 50.54–63.88 ms** (RTF `0.014x–0.019x`); 24/24 tests pass | OOD centroids calibrated on RAVDESS; must be recalibrated per target domain | [`experiments/EXP06F/EXP06F_INTEGRATION_REPORT.md`](experiments/EXP06F/EXP06F_INTEGRATION_REPORT.md) |
| **EXP-07A / 07B / 07B.1** | `VALIDATED` (Audit) | Dataset reconnaissance, CREMA-D recovery, & forensic data architecture audit | CREMA-D (7,442 WAVs) + adapter/schema inspection | Verified **7,442 CREMA-D WAVs** (100% SHA-256 match); uncovered **3 upstream duplicate pairs with conflicting labels** & MSP Likert scale bug (`[1,7]` vs `[-1,1]`) | **Gate verdict: BLOCKED** for EXP-07C training until adapter/dedup fixes land | [`experiments/EXP07/EXP07B1/EXP07B1_FORENSIC_AUDIT_REPORT.md`](experiments/EXP07/EXP07B1/EXP07B1_FORENSIC_AUDIT_REPORT.md) |

---

## Datasets

Raw audio datasets are excluded from Git tracking to respect storage and licensing constraints.

| Dataset | Purpose | Acquisition Status | Preprocessing / Adapter Status | Licensing Considerations | Evaluation Role |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **RAVDESS** | Speaker-independent discrete vocal affect & content-invariance baselines | **Downloaded & Verified** (1,440 WAVs, 24 actors, local) | Manifest & 5-fold actor splits verified (`datasets/metadata/ravdess_manifest.csv`) | CC BY-NC-SA 4.0 (Non-commercial research) | Primary completed benchmark (`EXP-00`–`EXP-06F`) |
| **CREMA-D** | Multi-ethnic (91 actors, ages 20–74) discrete affect & demographic fairness | **Downloaded & Verified** (7,442 WAVs recovered in `EXP-07B`, local) | `CremaDAdapter` implemented (`src/data/adapters/crema_d.py`); needs dedup of 3 upstream conflicting pairs & perceived-vote support (`EXP-07B.1`) | Open Database License (ODbL) | Planned cross-corpus & fairness evaluation |
| **MSP-Podcast (HF CLAPv2 cache)** | Audited for continuous affect suitability | **Available Locally, Not Integrated** (spectrogram-image schema only) | Audited in `research/dataset_audits/msp_podcast_audit.md`; lacks raw waveform audio for WavLM | Academic license (UT Dallas) | Excluded from raw-audio WavLM training |
| **MSP-Conversation** | Naturalistic dyadic continuous valence & arousal | **Access Pending / Not Acquired** (0 audio files) | `MSPConversationAdapter` exists (`SYNTHETIC-FIXTURE ONLY`); requires `[1,7] → [-1,1]` scale fix before real ingestion | UT Dallas Academic Data License required (non-commercial) | Planned continuous CCC benchmark |
| **IEMOCAP / RECOLA / MuSe / SEWA** | Naturalistic continuous & dyadic conversational affect | **Surveyed Only** (`EXP-07A`) | Not implemented | Gated academic licenses | Candidate secondary benchmarks |
| **IITKGP-SEHSC** | Indian-language emotional speech generalization | **Surveyed Only** (`EXP-07A`) | Not implemented | Academic research access | Planned Indian-language transfer benchmark |

---

## System Architecture and Technology Stack

### Implemented Stack (`IMPLEMENTED`)
- **Language & Runtime:** Python 3.12 (`.venv`), TypeScript 5.7, Node.js
- **Speech & ML Core:** PyTorch, Hugging Face `transformers` (`microsoft/wavlm-base-plus`), `scikit-learn`, `numpy`, `scipy`, `pandas`, `joblib`
- **Audio DSP:** `soundfile`, `librosa` (pYIN $F_0$, STFT VAD, resampling), `matplotlib`
- **Backend Inference Service:** Python stdlib `http.server.HTTPServer` ([`src/server/app.py`](src/server/app.py), port `8008`)
- **Frontend Workspace:** React 18, Vite 6, Tailwind CSS 3.4, `wavesurfer.js`, `recharts`, `lucide-react` ([`web/`](web/))
- **Testing & Verification:** Python `unittest` (`tests/`), headless Chrome DevTools screenshot verification (`scripts/capture_screens.js`)

### Proposed Extensions (`PROPOSED`)
- **Streaming API:** `FastAPI` + WebSocket circular ring buffer for live `≥ 1 Hz` sliding-window updates
- **Edge Acceleration:** ONNX Runtime / CoreML export for sub-25 ms CPU inference
- **Optional Contextual Reasoning:** Downstream LLM layer (e.g., Claude / LangChain) strictly isolated *behind* the deterministic safety engine

---

## Repository Structure

```text
VYRA/
├── README.md                          # Project homepage (this document)
├── src/
│   ├── audio/processor.py             # Safe audio I/O, resampling, pYIN F0 extraction
│   ├── data/
│   │   ├── build_manifest.py          # Speaker-grouped manifest & split generator
│   │   ├── schemas/dataset_record.py  # Unified dataset & continuous affect schema
│   │   ├── adapters/                  # CREMA-D & MSP-Conversation adapters
│   │   └── validation/                # Dataset integrity validators
│   ├── features/
│   │   ├── acoustic_features.py       # 77-dim handcrafted acoustic descriptors
│   │   ├── wavlm_extractor.py         # Frozen WavLM Base Plus extractor (EXP-03)
│   │   ├── hybrid_features.py         # WavLM + prosody feature fusion (EXP-04)
│   │   ├── layerwise_wavlm.py         # All 13 hidden-state layer extractor (EXP-05)
│   │   ├── extract_frame_sequences.py # Frame-level temporal sequence extractor
│   │   └── ood_detector.py            # Unit-sphere Cosine OOD detector (EXP-06E/F)
│   ├── models/                        # EXP-01 through EXP-05 training & export scripts
│   ├── evaluation/metrics.py          # UAR, Macro F1, CCC, confusion matrices
│   ├── safety/rules.py                # Deterministic SafetyPolicyEngine & handoff rules
│   └── server/
│       ├── app.py                     # Production HTTP inference server (port 8008)
│       └── frontend_server.py         # Static frontend server helper
├── models/                            # Exported Layer 5 LogReg/Scaler & Cosine OOD metadata
├── experiments/                       # EXP-01 through EXP-07B.1 scripts, results, & reports
├── research/
│   ├── dataset_audits/                # RAVDESS, CREMA-D, MSP-Podcast audit reports
│   ├── visualizations/                # Waveform, mel-spectrogram, & F0 plots
│   └── round1_submission/             # Audit report, evidence register, capability matrix
├── web/                               # React + TypeScript Audio Intelligence Workspace
├── tests/                             # Unit, pipeline, endpoint, & reliability test suites
├── scripts/                           # CLI audio inspection & offline prediction runners
├── demo_samples/                      # 5 verified RAVDESS demo WAV clips
├── datasets/
│   ├── metadata/                      # Dataset registry & RAVDESS manifests
│   └── test_samples/                  # Edge-case audio (corrupt, empty, harmonic)
└── docs/
    ├── assets/                        # README diagrams, charts, & verified UI captures
    ├── screenshots/                   # Full desktop & mobile UI verification captures
    └── PROJECT_STATUS.md              # Engineering status log
```

---

## Installation and Quick Start

### Prerequisites
- **Python 3.12+** (tested on macOS Apple Silicon M4 CPU; no GPU required)
- **Node.js 18+ & npm** (optional, for the React frontend workspace)
- **Internet access on first run** to download frozen `microsoft/wavlm-base-plus` weights (~378 MB, MIT License) from Hugging Face Hub

### 1. Clone and Set Up Python Environment

```bash
git clone https://github.com/shriyashthechamp-hash/VYRA.git
cd VYRA

python3.12 -m venv .venv
source .venv/bin/activate

pip install numpy scipy soundfile librosa pandas scikit-learn matplotlib joblib torch transformers
```

### 2. Launch the Production Inference Server

Starts the guarded Layer 5 WavLM + Cosine OOD inference service on `http://localhost:8008` (automatically warms up with `demo_samples/01_neutral.wav`):

```bash
python src/server/app.py
```

### 3. Launch the Interactive Web Workspace (Optional)

In a second terminal:

```bash
cd web
npm install
npm run dev
```

Open the local Vite URL printed in the terminal (default `http://localhost:5173`) to inspect live waveforms, run demo clips, and monitor real-time OOD and signal-quality telemetry.

### 4. Run the Automated Test Suite

With the backend running on port `8008`, run the full unit and reliability regression suite:

```bash
python -m unittest discover tests
```

---

## Usage and Examples

### 1. HTTP Inference API (`POST /predict`)

Send any 0.5s–10.0s WAV file directly to the running server:

```bash
curl -X POST http://localhost:8008/predict \
  -H "Content-Type: audio/wav" \
  -H "X-Filename: 01_neutral.wav" \
  --data-binary @demo_samples/01_neutral.wav
```

<details>
<summary><strong>View Actual JSON Output Schema (In-Distribution vs. Out-of-Distribution)</strong></summary>

```json
{
  "status": "SUCCESS",
  "abstention_tier": "IN_DISTRIBUTION",
  "audio": {
    "filename": "01_neutral.wav",
    "duration_seconds": 3.303,
    "raw_peak_amplitude": 0.0401,
    "raw_rms_energy": 0.0040,
    "clipping_ratio": 0.0,
    "gain_applied": 8.0,
    "vad_speech_duration_sec": 1.62,
    "vad_speech_fraction": 0.49
  },
  "prediction": {
    "predicted_class": "neutral",
    "raw_probability": 0.9801,
    "confidence_tier": "HIGH",
    "suppressed": false,
    "normalized_entropy": 0.054,
    "eligible_for_interpretation": true
  },
  "ood_diagnostics": {
    "status": "IN_DISTRIBUTION",
    "min_distance": 0.0097,
    "threshold_in": 0.027,
    "threshold_out": 0.042
  },
  "latency": {
    "preprocess_ms": 2.31,
    "extract_ms": 54.8,
    "head_ms": 0.23,
    "ood_ms": 0.04,
    "total_pipeline_ms": 57.38,
    "rtf": 0.0174
  }
}
```

When `min_distance > 0.042` (`OUT_OF_DISTRIBUTION`), `predicted_class` and `probabilities` are returned as `null` with `"suppressed": true` and `"eligible_for_interpretation": false`.

</details>

### 2. Offline CLI Prediction (`scripts/predict_audio.py`)

```bash
python scripts/predict_audio.py --audio demo_samples/04_angry.wav
```

### 3. Deterministic Safety Policy Engine (`src/safety/rules.py`)

```python
from src.safety.rules import SafetyPolicyEngine

engine = SafetyPolicyEngine()
decision = engine.evaluate_safety_policy(
    predicted_state="distressed",
    confidence=0.84,
    arousal_estimate=0.72,
    valence_estimate=-0.65,
)
print(decision["action"])                      # ActionCategory.HUMAN_HANDOFF_DISTRESS
print(decision["requires_human_intervention"]) # True
print(decision["prohibited_actions"])          # Includes CONTINUE_COLLECTION_SCRIPT, AUTOMATED_PRESSURE_INCREASE
```

### 4. Reproducing EXP-06F Regression Verification

```bash
python experiments/EXP06F/run_regression_suite.py
```

---

## Screenshots and Visual Documentation

The captures below are **real screenshots** taken from the running VYRA localhost workspace (`web/` + `src/server/app.py`), not mockups.

### Audio Intelligence Workspace — Live Inference & Signal Diagnostics

<p align="center">
  <img src="docs/assets/vyra-audio-example.png" alt="Real screenshot of VYRA Audio Intelligence Workspace executing live WavLM Layer 5 inference on 01_neutral.wav with waveform player, IN_DISTRIBUTION status, and signal diagnostics" width="100%" />
</p>

*Real capture (`docs/assets/vyra-audio-example.png`): live Layer 5 inference on `01_neutral.wav` showing `IN_DISTRIBUTION` OOD badge, waveform playback, 8-class softmax distribution, and physical signal diagnostics (Peak, RMS, Crest, Clipping, Safe Gain, VAD).*

### Model Intelligence & Cosine OOD Geometry View

<p align="center">
  <img src="docs/assets/vyra-model-intelligence-ui.png" alt="Real screenshot of VYRA Model Intelligence view displaying WavLM layer hierarchy, speaker-disjoint 5-fold CV table, and Cosine OOD geometry explanation" width="100%" />
</p>

*Real capture (`docs/assets/vyra-model-intelligence-ui.png`): inspection of the WavLM layer probing hierarchy, speaker-disjoint 5-fold cross-validation breakdown, and unit-sphere Cosine OOD geometry.*

---

## Evaluation and Limitations

### Evaluation Matrix

| Metric | Target Dimension | Status | Current Benchmark / Planned Target |
| :--- | :--- | :---: | :--- |
| **UAR (Speaker-Independent)** | Discrete vocal affect | `EXPERIMENTALLY VALIDATED` | **76.84 ± 4.42%** (L5 Peak) / **76.43%** (Nested CV) on RAVDESS |
| **Content-Invariance Retention** | Lexical decoupling | `EXPERIMENTALLY VALIDATED` | **86.60%** retention (WavLM L12) / **93.07%** (Handcrafted) on EXP-02-V2 |
| **Telephony Resilience** | 8 kHz & 300–3,400 Hz bandpass | `EXPERIMENTALLY VALIDATED` | **75.14% UAR** (-0.02% at 8 kHz) / **71.27% UAR** (bandpass) |
| **OOD Noise Rejection** | Synthetic isotropic noise | `EXPERIMENTALLY VALIDATED` | **0.00% noise FA**, **93.13% in-domain acceptance**, **1.32% FRR** |
| **CPU Inference Latency** | Real-time feasibility (< 500 ms) | `EXPERIMENTALLY VALIDATED` | **50.54–63.88 ms** on Apple M4 CPU (`RTF 0.014x–0.019x`) |
| **Gender Parity** | Demographic fairness | `EXPERIMENTALLY VALIDATED` (Limited) | Gender gap reduced from 14.31% → **8.75%** on RAVDESS; 91-actor CREMA-D audit planned |
| **CCC (Valence & Arousal)** | Continuous dimensional affect | `PROPOSED` | Planned on MSP-Conversation / IEMOCAP (0 continuous models trained locally) |
| **Indian English / Regional Transfer** | Cultural & linguistic specificity | `PROPOSED` | Planned on IITKGP-SEHSC & curated Indian English test bench (0 local files yet) |

### Candid Limitations
1. **Acted speech domain gap:** Verified models are trained on studio acted speech (RAVDESS); spontaneous financial conversations exhibit lower intensity, disfluencies, and turn overlap.
2. **Probabilistic affect estimation:** Vocal models capture observable acoustic tension, not ground-truth internal emotional states.
3. **Domain generalization requires recalibration:** Cosine OOD centroids and thresholds ($\tau_{\text{in}}=0.027$, $\tau_{\text{out}}=0.042$) are calibrated on RAVDESS and must be refitted for new acoustic domains.
4. **Linguistic coverage is not yet validated:** Current evaluations cover North American English; Indian English and regional Indian-language performance must not be assumed prior to testing.
5. **Not a clinical system:** VYRA is an operational safety-routing aid, not a psychological or clinical diagnostic tool.

---

## Responsible AI and Privacy

- **Data minimisation & ephemeral processing:** In `src/server/app.py`, uploaded audio bytes are decoded in memory (`io.BytesIO`) for feature extraction and are not written to disk by the inference endpoint. Production deployment should pair this with explicit caller consent and DPDP Act, 2023 retention policies.
- **No biometric voiceprint retention:** VYRA does not build speaker-identification databases or store persistent voiceprints.
- **Uncertainty-aware abstention:** Ambiguous, clipped, silent, or out-of-domain audio is explicitly flagged or suppressed rather than force-classified.
- **Fairness & bias auditing:** CREMA-D's 91 multi-ethnic actors (ages 20–74) were recovered in `EXP-07B` specifically to expand fairness evaluation beyond RAVDESS's 24-actor cohort.
- **Strict ethical prohibitions:** VYRA explicitly rejects vocal truthfulness detection, deception scoring, repayment-intent prediction, and creditworthiness inference from voice.
- **Human accountability:** High-risk distress and uncertain interactions route deterministically to human agents.

---

## Roadmap

### Completed (`IMPLEMENTED` / `EXPERIMENTALLY VALIDATED`)
- [x] Speaker-independent handcrafted baseline (`EXP-01`) & 2×2 content-invariance protocol (`EXP-02-V2`)
- [x] Frozen WavLM Base Plus benchmark (`EXP-03`) & hybrid prosody ablation (`EXP-04`)
- [x] Layer-wise WavLM probing (Layer 5 peak), nested CV, & telephony robustness (`EXP-05`)
- [x] Multi-stage physical quality gate, unit-sphere Cosine OOD guardrail, & 5-tier abstention (`EXP-06E`/`06F`)
- [x] Deterministic safety engine (`src/safety/rules.py`), sub-65 ms CPU server, & React workspace
- [x] CREMA-D 7,442-file recovery & forensic data architecture audit (`EXP-07B`/`07B.1`)

### In Progress
- [ ] Resolving `EXP-07B.1` audit blockers: deduplicating 3 conflicting CREMA-D audio pairs, exposing crowdsourced perceived votes (`summaryTable.csv`), and fixing `MSPConversationAdapter` Likert scale normalization (`[1, 7] → [-1, 1]`)
- [ ] Cross-corpus RAVDESS ↔ CREMA-D benchmarking and multi-ethnic demographic fairness audit

### Planned (Hackathon Build)
- [ ] Continuous Valence & Arousal regression heads trained with CCC loss on naturalistic conversational speech
- [ ] Live `≥ 1 Hz` sliding-window streaming inference over WebSockets
- [ ] Mapping discrete + continuous outputs to the 7-state collections taxonomy and 4 action routes
- [ ] Indian English evaluation suite and cross-lingual transfer benchmark (IITKGP-SEHSC)

### Research Directions
- [ ] Learnable multi-layer attention pooling across WavLM Layers 3–8
- [ ] Acoustic stability / hesitation uncertainty indicators during promise-to-pay turns (strictly non-deception framing)
- [ ] Optional downstream contextual reasoning for empathetic agent phrasing (strictly subordinate to deterministic safety)

---

## Team and Acknowledgements

- **Repository Author / Maintainer:** Shriyash (`shriyashthechamp-hash`) — verified from Git commit history (`git shortlog -sn`).
- **Competition Context:** Developed for **Perfios × IIT Bombay Techfest 2026 — Agentic AI in BFSI (Theme 1: Debt Collections, Problem 1: Paralinguistic State Detection from Voice, Not Transcript)**.
- **Open-Source & Research Foundations:** Built on `microsoft/wavlm-base-plus` (Chen et al., Microsoft Research, MIT License), RAVDESS (Livingstone & Russo, CC BY-NC-SA 4.0), and CREMA-D (Cao et al., ODbL).

---

## Project Documentation

Supplementary competition documents, Round 1 submission PDFs, and supporting assets are hosted in the official VYRA Project Drive:

- **[Open VYRA Project Drive](https://drive.google.com/drive/folders/12NSFOimgAZoFxKEiOS1VuNUYSwypxDIU?usp=sharing)** — Official Round 1 Technical Abstract PDF, System Architecture PDF, and supplementary submission assets.
- **[View VYRA GitHub Repository](https://github.com/shriyashthechamp-hash/VYRA)** — Complete source code, reproducible experiment logs, trained Layer 5 artifacts, and test suites.
- **[Internal Project Audit](research/round1_submission/VYRA_PROJECT_AUDIT.md)** · **[Evidence Register](research/round1_submission/VYRA_EVIDENCE_REGISTER.csv)** · **[Capability Matrix](research/round1_submission/VYRA_CAPABILITY_MATRIX.csv)**
