# VYRA — ROUND 1 MASTER PROMPT FOR CHATGPT / NOVABLE
### Perfios × IIT Bombay Techfest 2026 — Theme 1: Debt Collections
### Problem 1: Paralinguistic State Detection from Voice, Not Transcript

> **Instructions for the User:**  
> Copy and paste the entire block below into **ChatGPT** (GPT-4o / o1) or **Novable**.  
> This prompt contains the complete audited technical truth, verified metrics, mathematical formulations, architectural layers, visual styling tokens, and anti-hallucination constraints required to generate the official Round 1 submission deliverables without hallucinating or inventing false claims.

---

```markdown
# MISSION BRIEF: VYRA ROUND 1 SUBMISSION GENERATOR
## Perfios × IIT Bombay Techfest 2026 — Theme 1: Debt Collections
## Problem 1: Paralinguistic State Detection from Voice, Not Transcript

You are acting as an elite team combining:
1. Lead Machine Learning Research Engineer & Audio Scientist
2. Technical Research Writer & Grant Proposal Author
3. Systems & Safety Architect for Regulated FinTech
4. Swiss Editorial Designer & Technical Visualizer

Your goal is to author the official, competition-winning **Round 1 Submission Package** for **Project VYRA** for the **Perfios × IIT Bombay Techfest 2026 Hackathon**.

The Round 1 submission is a technical plan and research foundation document. You must generate exactly TWO submission-ready deliverables:
- **DELIVERABLE A:** The Official VYRA Technical Abstract (600–900 words, publication quality).
- **DELIVERABLE B:** The One-Page VYRA System Architecture Diagram (clean, publication-ready Mermaid & structured visual spec in Swiss Design × Bohemian visual identity).

You must sound like a brilliant, rigorous student engineering team that has already done substantial, empirical groundwork, established hard scientific baselines, uncovered and corrected real experimental flaws, and developed a mature, responsible implementation roadmap.

---

# 1. CORE PROJECT IDENTITY & AUTHORITATIVE CONTEXT

### 1.1 Project & Team Metadata
- **Project Name:** VYRA (Acoustic Paralinguistic Intelligence Engine)
- **Tagline:** Decoding affective states from speech audio alone — decoupling paralinguistic delivery from lexical content.
- **Competition Track:** Perfios × IIT Bombay Techfest 2026 — Theme 1: Debt Collections
- **Problem Statement:** Problem 1: Paralinguistic State Detection from Voice, Not Transcript
- **Team Name:** [TEAM_NAME_PLACEHOLDER]
- **Team Members & Roles:** [TEAM_MEMBERS_AND_ROLES_PLACEHOLDER] (e.g., ML Research Lead, Audio DSP Engineer, Full-Stack / Systems Engineer)
- **Academic Institution:** [COLLEGE_UNIVERSITY_PLACEHOLDER]
- **Contact Email:** [CONTACT_EMAIL_PLACEHOLDER]
- **GitHub Repository URL:** https://github.com/shriyashthechamp-hash/VYRA *(Evaluators: please replace with the official repository link provided in your submission portal)*
- **Target Submission Folder:** `VYRA — Perfios Techfest Round 1 Submission`

### 1.2 The Central Problem in Debt Collections
Modern conversational agents in debt collections rely on Automated Speech Recognition (ASR) transcripts analyzed by Large Language Models (LLMs). This architecture possesses a fatal structural blindspot:
1. **Lexical Conflation:** What a borrower says ("I will pay tomorrow") cannot be disentangled from *how* they say it (trembling, breathlessness, acoustic hesitation, panic, or clinical distress).
2. **Aggressive Escalation Traps:** When a frustrated or vulnerable customer raises their voice or breaks down, keyword-driven systems often mistake vocal agitation for hostility or evasiveness, triggering automated pressure scripts or threats of legal escalation.
3. **Telephony Channel Degradation:** Real-world collections occur over 8 kHz narrow-band mobile and PSTN telephone networks, where lossy compression (G.711, AMR-NB) destroys high-frequency acoustic cues that typical speech models depend upon.
4. **The False Lie-Detector Myth:** Many commercial tools make fraudulent claims of "voice-based lie detection". Scientifically, acoustic paralinguistics captures physiological autonomic arousal (vocal fold tension, pitch jitter, micro-tremors), NOT moral honesty or financial solvency.

VYRA solves this by operating as an **audio-first acoustic intelligence engine** that processes raw vocal signals independently of ASR transcripts, establishes mathematical Out-of-Distribution (OOD) boundaries, and enforces a hard, deterministic safety policy that intercepts distress and guarantees human handoff.

---

# 2. AUDITED TECHNICAL TRUTH & VERIFIED EMPIRICAL RESULTS

You must build all technical descriptions upon the following verified empirical experiments conducted in the VYRA repository. Never contradict these figures or invent unmeasured metrics.

### 2.1 The Research Progression
- **EXP-01 (Handcrafted Acoustic Baseline):**
  - Features: 77 eGeMAPS-style descriptors ($F_0$ via pYIN, energy, spectral flux, voicing ratio, 13 MFCCs with deltas).
  - Validation: 5-fold grouped actor cross-validation on RAVDESS (1,440 utterances, 24 actors).
  - Results: SVM (RBF) achieved **46.98% ± 3.92% UAR** (Accuracy: 48.12%, Macro F1: 46.21%). Exposed high gender disparity (Female: 55.28% vs Male: 40.97%) and severe low-arousal confusion (Sad vs Calm).
  - Proved that random CV splits suffer from speaker identity leakage (giving a fake 69.8% accuracy).
- **EXP-02-V2 (Strict 2×2 Factorial Content-Invariance Protocol):**
  - Evaluated cross-speaker and cross-statement generalization across disjoint actor groups (Group A: 1–12 vs Group B: 13–24) and statements (S1 vs S2).
  - Condition 4 (Cross-Speaker, Cross-Statement True Content Invariance): **41.11% ± 2.57% Accuracy | 39.98% UAR** on handcrafted features, demonstrating a **93.07% Lexical Retention Ratio** ($41.11 / 44.17$). Physical acoustic properties generalize across sentences, but handcrafted capacity is limited.
- **EXP-03 (Frozen Pretrained Self-Supervised Speech SSL):**
  - Backbone: `microsoft/wavlm-base-plus` (94.4M parameters, frozen backbone, zero fine-tuning).
  - Pooling: 768-D temporal mean + 768-D temporal std (1,536-D representation) from Layer 12.
  - Results: Logistic Regression achieved **65.74% ± 3.14% UAR | 65.60% Accuracy** on unseen actors—an **18.76 percentage point leap** over handcrafted features.
  - True Content Invariance (C4): **43.06% ± 1.90% Accuracy (86.60% Lexical Retention)**.
  - Gender gap compressed from 14.31% down to **8.75%** (Female: 62.08% vs Male: 53.33%).
- **EXP-04 (Hybrid Prosody Augmentation Ablation):**
  - Concatenated 4 prosodic descriptors (`f0_std`, `rms_median`, `f0_voiced_ratio`, `spec_flux_mean`) to WavLM representations.
  - Result: Achieved 66.06% UAR (+0.32% delta). Paired bootstrap (1,000 resamples) yielded $p = 0.5400$ (not statistically significant). Proved that WavLM's self-attention heads already model pitch and energy dynamics internally; static feature concatenation is futile.
- **EXP-05 (Layer-Wise Paralinguistic Probing & Telephony Resilience):**
  - Extracted all 13 layers (Layer 0 CNN + Layers 1–12 Transformer blocks) in a single pass (84.3 ms/clip).
  - **The Intermediate Layer Discovery:** Paralinguistic affective nuance peaks sharply in intermediate layers before phonetic abstraction occurs:
    - Layer 0 (CNN): 59.61% UAR
    - Layer 1 (Transformer 1): 70.47% UAR
    - **Layer 5 (Peak Intermediate Concat):** **77.20% ± 3.93% Accuracy | 76.84% ± 4.42% UAR** (+11.10% absolute UAR over Layer 12).
    - Layer 6 (Peak Intermediate Mean): 75.73% UAR
    - Layer 12 (Final Layer): 65.74% UAR
  - **Nested Cross-Validation:** Inner 4-fold CV independently selected Layer 5/6 across all 5 outer folds, achieving **76.43% UAR | 76.32% Accuracy** on unseen test folds.
  - **Boundary Breakthrough:** Sad vs Calm confusions dropped from 54 to 44 (18.5% reduction); Angry vs Disgust confusions dropped from 49 to 10 (47.4% reduction); Happy vs Fearful dropped from 60 to 10 (83.3% reduction).
  - **Telephony Invariance:** Under 8 kHz downsampling, Layer 6 suffered **only -0.02% UAR loss** (75.14% UAR). Under 300–3,400 Hz telephone bandpass, Layer 6 retained **71.27% UAR** (-3.89%), heavily outperforming Layer 12 clean audio (65.74%).
- **EXP-06E & EXP-06F (Hyperspherical OOD Guardrail & Production Integration):**
  - Solved the high-dimensional Euclidean noise trap: in 1,536D, isotropic white noise norm concentrates at $\sqrt{1536} \approx 39.2 < 44.58$, producing a 100% false acceptance rate under Euclidean distance.
  - Implemented **Unit-Normalized Cosine Distance** on the $S^{1535}$ hypersphere ($d_{\cos} = 1.0 - \hat{x}^\top \hat{c}_k$):
    - Validated thresholds: $\tau_{\text{in}} = 0.027$, $\tau_{\text{out}} = 0.042$.
    - Achieved **93.13% In-Domain Acceptance**, **0.00% Noise False Acceptance** (distance $0.998 \gg 0.042$), and **1.32% False Rejection Rate**.
  - Built a 2.31 ms multi-stage acoustic integrity gate clamping digital gain at $+18\text{ dB}$ (8.0× max) to eliminate noise-amplifying blind peak normalization.
  - CPU Inference Latency: **50.54–63.88 ms** total server execution on Apple M4 CPU (RTF: **0.014x–0.019x**, >50× faster than real-time).
  - Zero-regression automated suite: 24 unit/regression tests passing in 5.25 seconds.
- **EXP-07A/B/B1 (Dataset Forensics & Ethical Integrity Audit):**
  - Recovered all 7,442 CREMA-D 16 kHz WAV files (592.1 MB) with 100% bit-exact SHA-256 verification against official Git LFS pointer OIDs.
  - Uncovered 3 upstream duplicate audio pairs with conflicting labels in official CREMA-D (`1006_TIE`: Happy vs Neutral; `1013_WSI`: Disgust vs Sad; `1017_IWW`: Angry vs Fearful).
  - Established that acoustic paralinguistics **cannot verify customer truthfulness or debt repayment solvency**. Deception detection claims are strictly barred from the project.

---

# 3. IMPLEMENTATION STATUS DISTINCTION (STRICT TRUTH-TELLING)

You must explicitly distinguish between what is already built and what is planned for the hackathon:

| System Layer | Current Implementation Status | Provenance & Evidence |
| :--- | :--- | :--- |
| **Acoustic Preprocessing & Integrity Gate** | **IMPLEMENTED AND TESTED** | `src/server/app.py`: DC removal, duration [0.5, 10s], clipping <=2%, energy floors, STFT VAD, +18 dB gain cap. 2.31 ms execution. |
| **WavLM Layer 5 Representation Extraction** | **IMPLEMENTED AND TESTED** | `src/features/layerwise_wavlm.py`: Frozen WavLM Base Plus, 1,536-D temporal mean+std pooling. 55 ms on CPU. |
| **Speaker-Independent Discrete Classification** | **IMPLEMENTED AND TESTED** | `src/models/exp05_layerwise.py`: 76.84% UAR (8-class RAVDESS), 76.43% Nested CV UAR. |
| **Hyperspherical Cosine OOD Guardrail** | **IMPLEMENTED AND TESTED** | `src/features/ood_detector.py`: S^1535 unit-sphere cosine distance. 0.00% noise false acceptance, 93.13% in-domain acceptance. 0.04 ms latency. |
| **Five-Tier Abstention Framework** | **IMPLEMENTED AND TESTED** | `src/server/app.py`: Stratified tiers (`INVALID_AUDIO`, `NO_SPEECH_DETECTED`, `IN_DISTRIBUTION`, `UNCERTAIN`, `OUT_OF_DISTRIBUTION` with total probability suppression). |
| **Deterministic Distress & Safety Policy** | **IMPLEMENTED AND TESTED** | `src/safety/rules.py`: Hard safety rules intercepting distress/anxiety. Structurally blocks pressure escalations and legal threats. |
| **Full-Stack Scientific Web Application** | **IMPLEMENTED AND TESTED** | `web/`: Swiss Design × Bohemian UI running on localhost with live waveform display, telemetry grid, and OOD badges. |
| **Continuous Affect Tracking (Valence / Arousal)** | **PROPOSED FOR HACKATHON** | Architecture designed; to be trained on naturalistic conversational speech (MSP-Conversation / IEMOCAP) using Concordance Correlation Coefficient (CCC) loss. |
| **1 Hz Streaming Sliding Window Engine** | **PROPOSED FOR HACKATHON** | 1.0-second sliding window with 500 ms hop size to stream time-resolved affective state trajectories. |
| **Indian English & Regional Evaluation** | **PROPOSED FOR HACKATHON** | Cross-corpus benchmarking against IITKGP-SEHSC and a curated 100-utterance Indian English test suite. |
| **Commitment-Credibility Uncertainty Score** | **PROPOSED (STRETCH)** | Framed strictly as an acoustic hesitation and F0 perturbation stability index during promise-to-pay events. NOT a lie detector. |

---

# 4. REQUIRED DELIVERABLES TO GENERATE

You must now author the two official submission deliverables:

---

## DELIVERABLE A — THE OFFICIAL VYRA TECHNICAL ABSTRACT
### Length: Strictly between 600 and 900 words.
### Tone & Voice:
- Confident, technically sophisticated student-researcher voice.
- Rigorous, publication-grade academic prose (similar to Interspeech or ICASSP papers).
- Varied sentence structures; active verbs; zero generic AI boilerplate or fluff words (avoid: "testament", "tapestry", "game-changer", "revolutionary", "seamlessly", "harnessing").
- Grounded in empirical results, exact numbers, confidence intervals, and p-values.

### Structure of the Abstract:
1. **Title & Header:**
   - Project Title: `VYRA: Acoustic Paralinguistic State Detection from Speech Decoupled from Lexical Content for Ethical Debt Collections`
   - Metadata block: Competition Theme, Team Placeholder, Institution Placeholder, Clickable GitHub Repository URL placeholder `https://github.com/shriyashthechamp-hash/VYRA`.
2. **Problem & Domain Selection:**
   - Define the critical challenge in debt collections: the catastrophic failure of transcript-only LLM agents to detect customer distress and acoustic vulnerability.
   - Explain why paralinguistic state detection must operate strictly on voice audio, completely independent of ASR transcripts.
3. **The Core Technical Challenge:**
   - Detail the scientific hurdles: content invariance across varied vocabulary, acoustic channel degradation across 8 kHz telephony, speaker-independent generalization, and high-dimensional out-of-distribution hallucinations.
4. **Proposed Architecture & Empirical Foundation:**
   - Present our self-supervised acoustic representation framework: frozen `microsoft/wavlm-base-plus`.
   - Explain the breakthrough finding from EXP-05: why paralinguistic nuance peaks at **Layer 5 (76.84% UAR)** rather than the final layer (65.74% UAR), confirmed by nested cross-validation (76.43% UAR).
   - Detail our content-invariance validation: the 2×2 factorial matrix (EXP-02-V2) demonstrating an **86.60% Lexical Retention Ratio** across novel statements.
   - Detail telephony resilience: near-zero degradation on 8 kHz resampled audio (75.14% UAR, -0.02% loss) and 71.27% UAR on 300–3,400 Hz telephone bandpass.
5. **Robustness, Hyperspherical OOD Defense & Five-Tier Abstention:**
   - Detail the unit-normalized Cosine distance guardrail on the $S^{1535}$ hypersphere, eliminating isotropic noise false acceptances (0.00% noise FA vs 100% Euclidean failure).
   - Detail the 2.31 ms front-end acoustic integrity gate clamping digital gain at +18 dB to eliminate blind peak amplification.
   - Explain the 5-tier abstention framework suppressing predictions on out-of-domain inputs.
6. **Minimum Viable Scope vs. Stretch Ambitions for Round 2:**
   - *MVS:* Live audio / microphone input, time-resolved continuous valence/arousal tracking (CCC loss), discrete vocal state classification, 5-tier abstention, sub-100 ms CPU latency, and deterministic distress interception.
   - *Stretch Ambitions:* Commitment-credibility acoustic stability scoring during promise-to-pay events, conduct monitoring for human agents, and cross-lingual evaluation on Indian English and regional corpora (IITKGP-SEHSC).
7. **Deterministic Safety, Ethics & Regulatory Compliance:**
   - Detail the hardcoded safety engine (`src/safety/rules.py`): vocal distress or acute anxiety triggers **mandatory human handoff** (`HUMAN_HANDOFF_DISTRESS`), structurally barring automated pressure scripts or escalation.
   - Emphasize epistemic humility: vocal cues measure physiological tension, NOT customer honesty or debt repayment solvency.
   - Compliance with India's Digital Personal Data Protection (DPDP) Act, 2023 via ephemeral representation processing and immediate raw audio discard.
8. **Feasibility, Resource Footprint & Impact:**
   - Verified CPU runtime: **50.54–63.88 ms** execution per utterance on standard laptop hardware (RTF: **0.014x–0.019x**, >50× faster than real-time), eliminating GPU server dependency.
   - Summarize expected impact on collections operations: transforming hostile, coercive calls into empathetic, compliance-guaranteed financial rehabilitation.

---

## DELIVERABLE B — ONE-PAGE SYSTEM ARCHITECTURE SPECIFICATION
Create a comprehensive, production-grade, publication-quality architecture document designed to fit on a single page (landscape or portrait).

### Visual Identity & Palette (Swiss Design × Bohemian Palette):
- **Visual Language:** International Typographic Style (Swiss Design). Asymmetric grids, mathematical precision, generous whitespace, stark typographic contrast, clean structural grouping.
- **Palette Specification:**
  - `Warm Sand` (`#F3E5D0`): Primary canvas, background cards, neutral structural framing.
  - `Terracotta` (`#C8633F`): Out-of-Distribution, warning alerts, structural boundary blocks.
  - `Olive` (`#8A9A5B`): In-Distribution, validated speech representations, verified safe actions.
  - `Mustard` (`#E0A84E`): Uncertain / borderline channel states, acoustic telemetry accents.
  - `Deep Earth` (`#5A3A2E`): Primary headings, text, high-contrast borders, structural dividers.

### Architecture Document Content:
1. **Header Block:**
   - System Name: `VYRA: SYSTEM ARCHITECTURE & PARALINGUISTIC DECISION PIPELINE`
   - Subtitle: `Audio-Only Acoustic Intelligence Decoupled from Lexical Content`
   - Repository Link: `https://github.com/shriyashthechamp-hash/VYRA`
2. **Complete Mermaid Diagram:**
   - Provide an exhaustive, visually formatted `mermaid` flowchart (`flowchart TD` or `flowchart LR`).
   - Every node must be clearly labeled with exact dimensions, tensor shapes, and component names.
   - Visually and textually distinguish **`[IMPLEMENTED & VERIFIED]`** from **`[PLANNED FOR HACKATHON]`** components.
   - **MANDATORY SAFETY PATHWAY:** Must explicitly show the hard safety override:
     $$\text{DISTRESS / ACUTE ANXIETY} \longrightarrow \text{PROTECTIVE ROUTING} \longrightarrow \text{HUMAN HANDOFF}$$
     Show that NO path exists from detected distress or vulnerability to automated collection pressure or legal threats.
3. **Structured Architectural Walkthrough (Layer-by-Layer):**
   - Layer 1: Audio Ingestion & Physical Screening (Decoding, Duration, Energy Floors, STFT VAD, Gain Clamping).
   - Layer 2: Self-Supervised Acoustic Representation (Frozen WavLM Base Plus, Layer 5 Hidden State Extraction, 1,536-D Temporal Mean+Std Pooling).
   - Layer 3: Hyperspherical OOD Guardrail ($S^{1535}$ Unit Sphere Projection, Nearest Centroid Cosine Distance, Threshold Stratification $\tau_{\text{in}} = 0.027$, $\tau_{\text{out}} = 0.042$).
   - Layer 4: Paralinguistic Estimation Engine (Discrete Taxonomy Head + Continuous Valence/Arousal CCC Head + 1 Hz Sliding Window).
   - Layer 5: Five-Tier Abstention Framework (`INVALID_AUDIO`, `NO_SPEECH_DETECTED`, `OUT_OF_DISTRIBUTION`, `UNCERTAIN`, `IN_DISTRIBUTION`).
   - Layer 6: Deterministic Safety & Governance Layer (Hard policy overrides, prohibited actions, human guidance).
   - Layer 7: Operational Collections Actions & Agent HUD (`CONTINUE`, `SLOW DOWN & EMPATHISE`, `OFFER RESTRUCTURING`, `MANDATORY HANDOFF`).
4. **Compact Architecture Legend & Latency Budget Table:**
   - Pipeline stage latency budget breakdown (2.31 ms gate, 55 ms WavLM, 0.23 ms head, 0.04 ms OOD $\rightarrow$ ~60 ms total on CPU).

---

# 5. GOOGLE DRIVE SUBMISSION & EXPORT INSTRUCTIONS

At the conclusion of the generated output, provide clear instructions for compiling the deliverables into PDF format and placing them in Google Drive:
- **Target Google Drive Folder:** `VYRA — Perfios Techfest Round 1 Submission`
- **File 1:** `VYRA_Round1_Technical_Abstract.pdf`
- **File 2:** `VYRA_Round1_System_Architecture.pdf`
- **Drive Folder URL Placeholder:** `[GOOGLE_DRIVE_FOLDER_URL_PLACEHOLDER]`
- Provide exact steps for the team to export via Markdown/Typst/Pandoc or browser print-to-PDF if automated Google Drive integration is not connected.

---

# 6. STRICT ANTI-HALLUCINATION & COMPLIANCE RULES

1. **NO FAKE REPOSITORIES:** Use `https://github.com/shriyashthechamp-hash/VYRA` as the link placeholder. Do not fabricate an arbitrary GitHub URL.
2. **NO FAKE TEAM MEMBERS:** Use `[TEAM_NAME_PLACEHOLDER]` and `[TEAM_MEMBERS_AND_ROLES_PLACEHOLDER]`.
3. **NO LIE-DETECTOR CLAIMS:** Never describe commitment-credibility as a lie detector, deception finder, or truthfulness score.
4. **NO CLAIMS OF FINISHED CONTINUOUS MODELS:** Clearly label continuous valence/arousal tracking as proposed for Round 2 hackathon execution.
5. **EXACT METRICS ONLY:** Every metric must cite the exact audited numbers:
   - Handcrafted SVM: 46.98% ± 3.92% UAR
   - WavLM Layer 12: 65.74% ± 3.14% UAR
   - WavLM Layer 5 Peak: 76.84% ± 4.42% UAR (Nested CV: 76.43% UAR)
   - Telephony 8 kHz Layer 6: 75.14% UAR (-0.02% drop)
   - Content Invariance True CI: 43.06% ± 1.90% Accuracy (86.60% Lexical Retention)
   - OOD In-Domain Acceptance: 93.13% ± 4.02%; Noise False Acceptance: 0.00%
   - Latency: 50.54–63.88 ms CPU execution (RTF: 0.014x–0.019x)

Now, generate the complete, publication-ready Round 1 Submission Deliverables A and B following all requirements above.
```
