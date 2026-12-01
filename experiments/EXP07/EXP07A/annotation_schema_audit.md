# VYRA EXP-07A — Annotation Schema & Affect Representation Audit

**Author:** Antigravity Research Agent  
**Context:** VYRA Audio-Only Paralinguistic Intelligence Pipeline  
**Focus:** Continuous Affect, Conversational Dynamics, Inter-Annotator Reliability, and Semantic Boundary Guardrails  

---

## 1. Dimensional Affect Foundations: Valence, Arousal, Dominance (VAD)

Affective computing differentiates between **discrete categorical emotions** (Ekman’s 6 basic emotions: anger, disgust, fear, happiness, sadness, surprise) and **dimensional continuous representations** (Russell’s Circumplex Model). 

For conversational voice intelligence, discrete categories fail to capture the subtle, mixed, and transitioning states common in natural dialogue. Dimensional affect provides a continuous coordinate space:

| Affect Dimension | Psychological Definition | Vocal Acoustic Correlates | Scale Range in Literature |
|:---|:---|:---|:---:|
| **Valence** | Hedonic tone / intrinsic pleasure: from deeply negative / displeased to highly positive / delighted. | Harmonic-to-noise ratio (HNR), formant dispersions (F1/F2 ratio), spectral slope, vocal smile effects. *Acoustically hardest to predict from voice alone without linguistic context.* | Continuous $[-1.0, +1.0]$ or Likert $[1, 5] / [1, 7]$ |
| **Arousal (Activation)**| Neurophysiological alertness / energy level: from calm / lethargic to hyperactive / excited. | Mean fundamental frequency ($F_0$), pitch dynamic range, RMS intensity, speech rate, high-frequency energy ratio. *Acoustically most robust paralinguistic signal.* | Continuous $[-1.0, +1.0]$ or Likert $[1, 5] / [1, 7]$ |
| **Dominance (Power)** | Social agency / perceived control: from submissive / helpless / intimidated to authoritative / dominant / controlling. | Vocal intensity, lower-register fundamental stability, low jitter/shimmer, sustained spectral energy. | Continuous $[-1.0, +1.0]$ or Likert $[1, 5] / [1, 7]$ |

---

## 2. Granularity & Temporal Alignment Comparison

Different corpora implement drastically different annotation paradigms. The table below audits the temporal resolution, annotator density, and alignment mechanisms across candidates:

| Dataset | Annotation Paradigm | Granularity | Annotators per Sample | Inter-Rater Reliability Metric | Reaction Delay Compensation |
|:---|:---|:---:|:---:|:---:|:---:|
| **MSP-Conversation** | **Time-Continuous Traces + In-Context Turns** | Frame-level continuous curves across 10–20 min podcasts | $5 - 6$ crowd raters per conversation | Evaluator Agreement via Concordance Correlation Coefficient (CCC) | Continuous joystick tracking; in-context evaluation captures interlocutor reaction |
| **IEMOCAP** | **Turn-Level Consensus (Static)** | Single scalar mean per conversational utterance | $2 - 3$ raters per utterance | Cronbach’s $\alpha$ for dimensions; Fleiss' $\kappa$ for categories | None (Evaluators listen to isolated turn within session context) |
| **RECOLA / MuSe** | **Continuous Time-Resolved (Synchronized)** | $40\text{ ms}$ bins ($25\text{ Hz}$) continuous curves | $6$ gender-balanced native raters | Cross-correlation CCC ($r_{\text{ccc}} \approx 0.70 - 0.82$) | Explicit 4.0s lag compensation via peak cross-correlation alignment |
| **CREMA-D** | **Static Utterance Categorical** | Single categorical vote distribution per clip | $10 - 40$ crowd raters per sentence | Majority vote consensus + perceived intensity score | None (Isolated short clips, $1.5 - 4.0\text{s}$) |
| **RAVDESS (Current)** | **Static Utterance Categorical** | Single ground-truth target per clip (Actor intended) | Validation by $247$ raters ($10$ per clip) | Percentage consensus agreement ($>70\%$ required for inclusion) | None (Laboratory acted, fully isolated sentences) |
| **IITKGP-SEHSC** | **Static Utterance Categorical** | Intended simulated category | Checked by $10$ listeners | Subjective listening test recognition accuracy | None (Laboratory simulated sentences) |

### 2.1 Critical Finding: Continuous Traces vs. Turn Averages

- In **IEMOCAP**, the dimensional labels are **static single numbers per utterance** (e.g. an entire 4.2-second sentence receives a single value: $\text{Valence} = 2.33$, $\text{Arousal} = 3.67$). This cannot train a dynamic sequence model (such as frame-level temporal pooling or LSTM/Transformer sequence trackers) to detect emotional inflection points within a single phrase.
- In **MSP-Conversation** and **RECOLA**, annotations are **continuous time traces**. Evaluators continuously adjust a slider while listening in real time. This produces a temporal trajectory $y(t)$ aligned directly with audio frames.
- **Reaction Time Delay:** In continuous time tracking, human raters exhibit a physiological lag of $1.5$ to $4.0$ seconds between acoustic onset and physical slider movement. RECOLA explicitly shifts labels backwards by $\approx 4\text{s}$ using cross-correlation. For MSP-Conversation, evaluator smoothing and alignment windows are critical to prevent acoustic misattribution.

---

## 3. Diarization, Conversational Turns, and Speaker Independence

### 3.1 Conversational Dyadic Structure vs. Monologues

Conversational affect is not an individual phenomenon; it is an interactive dynamical system:
- **Speech Overlap:** In natural discussions, interruptions, backchannels (*"uh-huh"*, *"yeah"*), and simultaneous laughter occur in $15 - 25\%$ of speaking time.
- **Interlocutor Entrainment:** A speaker's pitch, intensity, and arousal frequently entrain (converge or diverge) with their conversation partner.
- **Diarization Necessity:** To evaluate an audio-only system like VYRA on conversational speech, the dataset must provide accurate speaker turn boundaries (timestamped start and end for Speaker A and Speaker B).
  - **MSP-Conversation:** Provides clean speaker diarization and turn segmentations.
  - **IEMOCAP:** Recorded with separate close-talk lavalier microphones for both actors, providing near-ideal channel separation.
  - **RECOLA:** Recorded with individual headset microphones in separate rooms over video conference.

### 3.2 Evaluation Partitioning & Data Leakage Prevention

In conversational affect research, **random utterance-level splitting is fatal to scientific validity**:
1. **Speaker Overlap Leakage:** If Speaker A's utterances appear in both training and test sets, the model learns speaker biometric identification (e.g., pitch baseline, timbre) rather than paralinguistic affect.
2. **Conversational Context Leakage:** In multi-turn dialogue, consecutive turns share room acoustics, background noise, microphone characteristics, and topical context. If Turn $t$ from Conversation $C$ is in train, and Turn $t+1$ is in test, out-of-fold generalization metrics are heavily contaminated.
3. **Partitioning Requirement for VYRA:**
   - **Conversation-Disjoint & Speaker-Disjoint Folds:** Outer folds must hold out entire conversations and all participating speakers simultaneously.
   - Both MSP-Conversation (Release 2.0) and IEMOCAP (5 sessions) provide established speaker-disjoint cross-validation protocols.

---

## 4. Mandatory Scientific Boundary Guardrails

To prevent pseudoscience, model over-claiming, and regulatory liability in commercial paralinguistic applications, VYRA strictly enforces the following scientific guardrails:

> [!CAUTION]
> ### 1. Acted Emotion $\neq$ Natural Conversational State
> Acted laboratory corpora (RAVDESS, CREMA-D, IITKGP-SEHSC) feature professional actors executing exaggerated, stereotypical facial and vocal patterns on predetermined semantic scripts. In real-world conversational interactions, affect is predominantly subtle, mixed, suppressed, or context-governed. Models trained on acted corpora routinely fail when deployed on natural speech unless calibrated via rigorous OOD detection.

> [!CAUTION]
> ### 2. RAVDESS Taxonomy $\neq$ Conversational Intent
> RAVDESS categories (`angry`, `calm`, `disgust`, `fearful`, `happy`, `neutral`, `sad`, `surprised`) describe theatrical affective displays. They **must never be equated with behavioral or conversational constructs** such as *stress*, *distress*, *hostility*, *cooperation*, or *evasiveness*.

> [!CAUTION]
> ### 3. Valence/Arousal $\neq$ Credibility, Honesty, or Commitment
> Under no circumstances can continuous valence or arousal be claimed to measure *veracity*, *honesty*, *fraud risk*, or *payment commitment credibility*. A borrower speaking with high arousal and low valence may simply be fatigued, speaking in a noisy environment, or naturally intense. Paralinguistic intelligence measures acoustic modulation, not cognitive intent or integrity.

> [!WARNING]
> ### 4. Spectrogram PNG Images $\neq$ Raw Audio Pipeline
> In earlier exploration, an MSP-Podcast distribution (`CLAPv2/MSP_podcast`) was inspected and found to contain only pre-computed Mel-spectrogram PNG images without raw audio waveforms or speaker IDs. **Spectrogram images are completely unsuitable for VYRA's primary inference pipeline.** VYRA relies on frozen WavLM Base Plus transformer self-attention representations extracted directly from raw 16 kHz PCM audio. Image-based representations discard phase, pitch harmonics, and time-domain fine structure required by WavLM.

---

## 5. Summary Schema Evaluation Table

| Evaluation Criterion | MSP-Conversation | CREMA-D | IEMOCAP | IITKGP-SEHSC | RECOLA |
|:---|:---:|:---:|:---:|:---:|:---:|
| **Affect Continuity** | **Continuous Traces** | Discrete Only | Turn Averages | Discrete Only | **Continuous Traces** |
| **Affect Dimensions** | **Valence, Arousal, Dominance** | Discrete 6-Class | Valence, Arousal, Dominance | Discrete 8-Class | **Valence, Arousal** |
| **Conversational Dynamics**| **Natural Multi-Speaker** | Isolated Utterances | Dyadic Roleplay | Isolated Utterances | **Natural Dyadic** |
| **Diarization Quality** | **Verified Podcast Turns** | None (Single Speaker) | **High (Lavalier Mics)** | None (Single Speaker) | **High (Separate Rooms)**|
| **Commercial Feasibility** | **Negotiable (UT Dallas)** | **Open (ODbL v1.0)** | **Restricted (Non-Comm)** | Restricted | Restricted (Non-Comm) |
| **Suitability for VYRA EXP-07** | **PRIMARY (Tier 1)** | **AUXILIARY (Tier 3)** | **BENCHMARK (Tier 2)** | AUXILIARY (Tier 4) | **VALIDATOR (Tier 2)** |
