# VYRA — Round 1 Submission Risks, Technical Blockers & Governance Register
## Perfios × IIT Bombay Techfest 2026 — Theme 1: Debt Collections (Problem 1)

**Document Date:** 2026-11-30  
**Purpose:** Identify unverified technical claims, dataset limitations, licensing hazards, architectural blockers, and decisions requiring human confirmation before final submission.

---

## 1. Unverified Claims & Permitted Technical Wording

To prevent disqualification, scientific embarrassment, or referee skepticism during Round 1 evaluation, the following boundaries must be strictly observed in the abstract and presentation:

| Item / Claim Area | Unverified or Exaggerated Formulation (FORBIDDEN) | Verified Empirical Reality | Permitted Accurate Wording (MANDATORY) |
| :--- | :--- | :--- | :--- |
| **Continuous Affect Tracking** | "VYRA continuously tracks real-time valence and arousal with high CCC accuracy." | No continuous models have been trained locally. RAVDESS and CREMA-D provide discrete categorical labels only. | "We propose a continuous affect tracking architecture evaluated via Concordance Correlation Coefficient (CCC) on conversational corpora, building upon our validated intermediate WavLM representations." |
| **Commitment-Credibility as Truth Detection** | "Our system detects whether a customer is lying or genuinely planning to pay their debt." | Scientifically and ethically unsupportable. Paralinguistics captures physiological acoustic tension, not internal honesty or financial solvency. | "Commitment-credibility is modeled strictly as an acoustic stability and hesitation metric during structured commitment statements, prompting agents to explore restructuring when high acoustic uncertainty is present." |
| **Indian Language Generalization** | "The model is fully tested and proven across Indian languages and regional dialects." | Zero Indian language or Indian English audio files have been ingested or evaluated in the local training pipeline. | "We plan to benchmark cross-lingual generalization on regional Indian speech (e.g., IITKGP-SEHSC) and curate an Indian English evaluation suite to measure acoustic transfer across diverse regional accents." |
| **End-to-End Prototype Completion** | "VYRA is a fully finished, end-to-end deployed production system for debt collections." | Round 1 is a plan and research foundation. While our audio pipeline, WavLM layer probing, OOD guardrails, and web UI are operational on localhost, continuous conversational modeling is planned for Round 2. | "VYRA combines an empirically validated paralinguistic foundation (sub-65 ms CPU inference, Layer 5 probing, and unit-normalized OOD defense) with a clear, staged roadmap for continuous conversational tracking during the hackathon." |
| **Naturalistic Conversational Generalization** | "Our 76.8% UAR proves the system works in live, messy, multi-speaker customer call centers." | Evaluated on the 1,440-utterance RAVDESS studio speech corpus. Studio acted speech does not capture overlapping turns, telephone clipping, or spontaneous conversational dynamics. | "While our intermediate representation achieves 76.84% UAR under 5-fold speaker-independent evaluation on benchmark speech, our hackathon roadmap focuses on domain adaptation to naturalistic dyadic dialogues." |

---

## 2. Dataset Limitations & Acquisition Hazards

### 2.1 The Acted Speech Domain Gap
- **Status:** Our local training corpora—**RAVDESS** (1,440 clips, 24 actors) and **CREMA-D** (7,442 clips, 91 actors)—consist entirely of studio-recorded theatrical monologues.
- **Risk:** Models trained exclusively on theatrical speech often overfit to exaggerated acoustic displays and experience significant performance degradation when deployed on spontaneous, low-intensity conversational speech.
- **Mitigation for Hackathon:** Use transfer learning: retain the frozen WavLM Base Plus backbone (pre-trained on 60,000 hours of natural speech), and fine-tune lightweight temporal regression heads on naturalistic conversational corpora (MSP-Conversation or IEMOCAP).

### 2.2 CREMA-D Upstream Defect (Finding F-02)
- **Defect:** 3 duplicate audio pairs in official CREMA-D carry contradictory upstream emotion labels (`1006_TIE`: Happy vs Neutral; `1013_WSI`: Disgust vs Sad; `1017_IWW`: Angry vs Fearful).
- **Risk:** Evaluating on contaminated duplicates corrupts benchmark validity and creates a reproducibility vulnerability.
- **Mitigation:** Filter out these 3 duplicate pairs prior to training or evaluation, and document the deduplication in data manifests.

### 2.3 MSP-Conversation Adapter Scale Hazard (Finding F-07)
- **Defect:** `MSPConversationAdapter` enforces a strict range check of $[-1.0, 1.0]$. Raw UT Dallas corpora are annotated on a 7-point Likert scale ($[1.0, 7.0]$).
- **Risk:** Feeding raw UT Dallas annotations into the existing adapter will cause a fatal `ValueError` on line 1 of real data.
- **Mitigation:** Update `MSPConversationAdapter` to automatically normalize raw $[1.0, 7.0]$ values:
  $$\tilde{y} = \frac{y - 4.0}{3.0} \in [-1.0, +1.0]$$

### 2.4 MSP-Conversation Storage Sizing Discrepancy
- **Defect:** EXP-07A estimated MSP-Conversation at **77.5 hours / ~4.6 GB**, whereas EXP-07B cited **~15.2 hours / 22.5–35.0 GB**.
- **Risk:** Initiating an unverified acquisition on local developer hardware (~4.5 GiB free disk space) risks immediate disk exhaustion.
- **Mitigation:** Verify the official UT Dallas release manifest before initiating data download; acquire compressed audio streams or execute dataset extraction in a cloud environment.

---

## 3. Licensing & Academic Compliance Concerns

1. **MSP-Conversation & MSP-Podcast:** Requires an executed Academic Software/Data License Agreement with the University of Texas at Dallas (Multimodal Signal Processing Laboratory). Commercial use in live debt collection is strictly prohibited under the academic license.
   - *Submission Wording:* Clarify that academic datasets are used exclusively for academic research benchmarking in the IIT Bombay Techfest competition context, with commercial deployment requiring proprietary in-domain data.
2. **RAVDESS & CREMA-D:** RAVDESS is licensed under CC BY-NC-SA 4.0 (Creative Commons Non-Commercial); CREMA-D is licensed under Open Database License (ODbL). Both are permissible for student hackathon submissions.
3. **Pretrained WavLM Weights:** `microsoft/wavlm-base-plus` is released under the MIT License, which permits research and commercial application with appropriate copyright attribution.

---

## 4. Missing Team & Institutional Information Placeholders

The following organizational information cannot be inferred from the codebase and must be supplied by the student team lead:

| Field | Placeholder Marker | Required Action Before Submission |
| :--- | :--- | :--- |
| **Team Name** | `[TEAM_NAME_PLACEHOLDER]` | Enter registered team name from Techfest portal |
| **Team Members** | `[TEAM_MEMBERS_AND_ROLES_PLACEHOLDER]` | List full names, institutional affiliations, and engineering roles |
| **Academic Institution** | `[COLLEGE_UNIVERSITY_PLACEHOLDER]` | Name of university / department / program |
| **Contact Email** | `[CONTACT_EMAIL_PLACEHOLDER]` | Primary point of contact email |
| **GitHub Repository URL** | `https://github.com/shriyashthechamp-hash/VYRA` | Verified and configured as `origin` remote |
| **Google Drive Submission Folder** | `[GOOGLE_DRIVE_FOLDER_URL_PLACEHOLDER]` | Create folder named `VYRA — Perfios Techfest Round 1 Submission` and link it |

---

## 5. Architectural & Technical Blockers for Hackathon Round 2

1. **Untracked Working Tree State:**
   - All code developed from EXP-03 to EXP-07B (`src/features/`, `src/models/`, `src/server/`, `models/`, `web/`, and `experiments/EXP03` to `EXP07`) is untracked in Git.
   - *Action Required:* Create clean, atomic feature commits on `feature/ralph-test` or a clean integration branch before sharing the repository with evaluators.
2. **Git LFS Pointers in Fresh Clones:**
   - If audio datasets or large model weights are added to Git without LFS bandwidth considerations, cloning the repo will fail or leave empty pointer stubs.
   - *Action Required:* Keep large datasets out of Git tracking; provide automated setup scripts (`scripts/download_models.py`).
3. **Real-Time Sliding Window Streaming Integration:**
   - The current production server processes discrete audio requests via HTTP `POST /predict`.
   - *Action Required:* Implement a WebSocket streaming endpoint with a circular audio ring buffer for true 1 Hz live audio feed processing during the prototype demonstration.

---

## 6. Key Decisions Requiring Human Confirmation

1. **Taxonomy Consolidation Decision:**
   - Competition taxonomy requires 7 discrete states: *Calm, Stressed, Angry, Evasive, Distressed, Resigned, Cooperative*.
   - Currently, our production model predicts 8 RAVDESS categories (*neutral, calm, happy, sad, angry, fearful, disgust, surprised*).
   - *Decision:* Confirm whether to map RAVDESS states to the 7 competition categories via explicit rule-based clustering (e.g. `fearful` $\rightarrow$ `stressed`, `sad` $\rightarrow$ `distressed`/`resigned`, `calm`/`neutral` $\rightarrow$ `calm`/`cooperative`) or to train a native 7-class head on combined multi-corpus data.
2. **Commitment-Credibility Scope:**
   - *Decision:* Reaffirm that commitment-credibility will **never** be marketed as a lie detector or veracity score in the submission materials, but strictly as an acoustic composure and stability index.
3. **Repository Visibility:**
   - *Decision:* Ensure the GitHub repository is public or has appropriate collaborator access granted to IIT Bombay Techfest / Perfios evaluators before submission.
