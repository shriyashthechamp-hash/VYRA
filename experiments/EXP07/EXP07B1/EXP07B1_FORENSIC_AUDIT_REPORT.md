# VYRA EXP-07B.1 — Forensic Data Architecture Audit Report
### Research Integrity · Dataset Provenance · Annotation Semantics · Leakage Prevention

**Audit Identifier:** VYRA-EXP-07B.1-FORENSIC-AUDIT  
**Date:** 2026-11-30  
**Auditor Role:** Senior ML Research Engineer, Dataset Forensics Auditor & Reproducibility Reviewer  
**Audit Target:** VYRA Data Architecture, Dataset Provenance, Production Baseline, Schemas, Adapters, Storage Plans  
**Status:** **AUDIT COMPLETE — FINAL GATE VERDICT: BLOCKED**  
**Audit Root:** `experiments/EXP07/EXP07B1/`

---

## 1. Executive Summary & Audit Mandate

This forensic audit was commissioned to independently scrutinize the data architecture, dataset assumptions, cryptographic integrity, and evaluation protocols of Project VYRA following the completion of EXP-07B. 

Rather than accepting previous experimental summaries as settled truth, every empirical claim was checked against the physical codebase, file hashes, and underlying audio payloads. 

### Key Audit Findings

1. **Repository Baseline & Untracked State (Workstream A):**
   - The repository HEAD is commit `867047da72bb112583ead35f60f80ee81450872e` on branch `feature/ralph-test`.
   - The frozen production baseline established in EXP-06F is completely intact: `models/ood_metadata.json` is **100% byte-identical** to `experiments/EXP06F/integration_config.json`, and all 24 production regression tests pass with 0 regressions.
   - However, **all experimental assets, models, and server files created between EXP-03 and EXP-07B are currently untracked in the Git working tree**, presenting a severe reproducibility hazard.

2. **CREMA-D Recovery & Upstream Duplicate Contradictions (Workstream B):**
   - All **7,442 WAV files** (592.1 MB) were recovered and confirmed to be genuine 16 kHz Mono PCM audio. An independent hash audit of 50 randomly sampled files confirmed 100% bit-exact matches against official Git LFS pointer OIDs stored in `datasets/raw/crema_d/AudioWAV_lfs_stubs_backup/`.
   - **Crucial Discovery:** The official CREMA-D corpus contains **3 exact duplicate audio pairs** (identical SHA-256 hashes) that were assigned **conflicting emotion labels** upstream (`1006_TIE`: HAP vs NEU; `1013_WSI`: DIS vs SAD; `1017_IWW`: ANG vs FEA).
   - Furthermore, `CremaDAdapter` extracts solely the theatrical actor prompt label from filenames, ignoring the crowd-sourced human perceptual consensus ratings recorded in `datasets/raw/crema_d/processedResults/summaryTable.csv`.

3. **Unified Schema & Semantic Blindspots (Workstream C):**
   - `DatasetRecord` and `ContinuousAffectTrace` collapse multi-rater continuous annotations into a single scalar mean without capturing inter-annotator variance, rater identity, or agreement metrics (Krippendorff’s $\alpha$ / CCC).
   - The schema lacks an explicit time-origin contract, leaving downstream models unable to distinguish whether continuous timestamps are turn-relative or session-absolute.

4. **MSP Adapter Scale Crash & Synthetic-Only Validation (Workstream D):**
   - `MSPConversationAdapter` enforces a strict range check of $[-1.0, 1.0]$. Because raw UT Dallas MSP corpora are collected on a **7-point Likert scale ($[1.0, 7.0]$)**, the adapter will crash with a `ValueError` on 100% of rows if fed raw corpus data.
   - The adapter has **never processed a real file from UT Dallas** and is validated solely on a synthetic 440 Hz sine-wave fixture.

5. **Storage Requirement Discrepancy (Workstream I):**
   - A critical **$7\times$ unreconciled discrepancy** exists between EXP-07A's storage estimate (**77.5 hours / ~4.6 GB**) and EXP-07B's storage plan (**~15.2 hours / 23–35 GB**). Neither estimate cited an authoritative distribution manifest from UT Dallas. With local available disk space at ~4.5 GiB, committing to an acquisition without verified sizing invites disk exhaustion.

6. **Safety & Ethical Invariant (Workstream H):**
   - Acoustic paralinguistic models **cannot establish honesty, deceit, or the truthfulness of a payment commitment**. Attempting to infer customer trustworthiness from vocal strain is scientifically unfounded, ethically unacceptable, and introduces severe algorithmic bias.

---

## 2. Workstream A — Repository & Baseline Forensics

### 2.1 Git Status & Commit Provenance
- **Branch:** `feature/ralph-test`
- **HEAD Commit:** `867047da72bb112583ead35f60f80ee81450872e` ("docs & feat: complete validation sprint (EXP-01 audit, EXP-02-V2 speaker disjoint, continuous affect audit)")
- **Tracked Modifications:** Only two tracked documentation files are modified (`docs/PROJECT_STATUS.md` and `experiments/EXPERIMENT_LOG.md`).
- **Untracked Working Tree:** All code under `src/features/` (WavLM, OOD detector, layerwise extraction), `src/models/`, `src/server/`, `src/data/`, `models/`, `web/`, and experiment folders `experiments/EXP03` through `experiments/EXP07/` exist as untracked files.
- **Finding:** While no production files have been lost, the lack of git commits across EXP-03 to EXP-07B means the experimental history is maintained outside version control.

### 2.2 Production Baseline Verification (EXP-06F)
To verify that EXP-07B did not alter production behavior:
- `diff -u experiments/EXP06F/integration_config.json models/ood_metadata.json` returned **exit code 0 (zero differences)**.
- Timestamps on `src/server/app.py` (Nov 29 19:07) and `src/features/ood_detector.py` (Nov 29 17:12) confirm zero mutations during EXP-07A/B.
- The repository test suite (`python -m unittest discover tests`) ran 24 tests:
  - In-distribution RAVDESS classification: PASS ($d_{\min}=0.0097 < 0.035$)
  - External out-of-distribution audio: PASS (Rejected as UNRELIABLE)
  - 234-second mathematics narration: PASS (Rejected as DURATION_LIMIT_EXCEEDED)
  - Sub-0.5s audio: PASS (Rejected)
  - Corrupt header audio: PASS (Rejected)
  - Silent audio: PASS (Rejected)
  - Result: **24 / 24 passed (100.0%) in 5.25s**.

---

## 3. Workstream B — CREMA-D Forensic Validation

### 3.1 Completeness & File Alignment
- `datasets/raw/crema_d/AudioWAV/`: **7,442 WAV files** (592.1 MB).
- `datasets/raw/crema_d/AudioWAV_lfs_stubs_backup/`: **7,442 stub files** (967 KB).
- `datasets/raw/crema_d/SentenceFilenames.csv`: **7,442 entries**.
- Filename set intersection: $\text{Active} \setminus \text{Backup} = \emptyset$, $\text{Backup} \setminus \text{Active} = \emptyset$.
- Inspection of 500 active audio files confirmed **zero Git LFS pointer stubs** remain in the active directory.

### 3.2 Independent Hash Verification
To test whether the 100% hash match reported in EXP-07B was genuine rather than a self-referential tautology:
- A random sample of 50 active audio files was selected under seed 42.
- For each file, the SHA-256 hash was calculated directly from the file bytes and compared against the `oid sha256:...` line of the corresponding stub in `AudioWAV_lfs_stubs_backup/`.
- Result: **50 / 50 matches (100.0% reproducible)**.

### 3.3 Upstream Duplicate Conflict (Finding F-02)
SHA-256 analysis across all 7,442 files revealed that the unique hash count is **7,439**. Three pairs of files are byte-identical but carry conflicting labels:

| Duplicate Pair | Shared SHA-256 Hash | File Size | Label A | Label B |
| :--- | :--- | :--- | :--- | :--- |
| `1006_TIE_HAP_XX.wav` vs `1006_TIE_NEU_XX.wav` | `776a8c973fd0...` | 79,056 bytes | **Happy** | **Neutral** |
| `1013_WSI_DIS_XX.wav` vs `1013_WSI_SAD_XX.wav` | `c9b6d56f9775...` | 71,582 bytes | **Disgust** | **Sad** |
| `1017_IWW_ANG_XX.wav` vs `1017_IWW_FEA_XX.wav` | `0de0a7bfcfa6...` | 63,040 bytes | **Angry** | **Fearful** |

Inspection of the original Git LFS stubs confirmed that this defect exists in the official upstream CheyClar/CREMA-D repository. A model trained on one and evaluated on the other will suffer artificial degradation.

### 3.4 Intended vs. Perceived Emotion (Finding F-03)
`CremaDAdapter` currently maps `1001_IEO_HAP_LO` to `"happy"`. However, in `processedResults/summaryTable.csv`, the actual human listener votes (`VoiceVote`) voted **Neutral (N) with 71.7% consensus**. Only the exaggerated high-intensity version (`1001_IEO_HAP_HI`) was perceived as Happy. The adapter must be updated to expose both `intended_emotion` and `perceived_emotion`.

---

## 4. Workstream C — Unified Data Schema Audit

Inspecting `src/data/schemas/dataset_record.py`:

```python
@dataclass
class ContinuousAffectTrace:
    valence: Optional[float] = None
    arousal: Optional[float] = None
    dominance: Optional[float] = None
    time_step_sec: Optional[float] = None
    timestamps_sec: Optional[List[float]] = None
    valence_series: Optional[List[float]] = None
    arousal_series: Optional[List[float]] = None
    dominance_series: Optional[List[float]] = None
```

### 4.1 Schema Deficiencies
1. **Rater Disagreement Collapsed:** Storing only `valence_series: List[float]` forces multi-evaluator continuous traces to be collapsed into a single deterministic mean prior to ingestion. The variance, standard deviation, and individual rater trajectories are lost.
2. **Ambiguous Time Origin:** `timestamps_sec` does not specify whether $t=0.0$ corresponds to the start of the audio file, the start of the conversational turn, or the start of the entire recording session.
3. **Missing Metadata Fields:** `DatasetRecord` does not contain explicit fields for `dataset_version`, `license`, `annotation_source`, or `processing_history`.

---

## 5. Workstream D — MSP-Conversation Adapter Forensics

### 5.1 The Scale Crash Hazard (Finding F-07)
Lines 28–33 of `src/data/adapters/msp_conversation.py`:
```python
@staticmethod
def validate_vad_range(val: float, name: str, min_val: float = -1.0, max_val: float = 1.0):
    """Validates that continuous affect values fall within expected bounds."""
    if val < min_val or val > max_val:
        raise ValueError(f"Continuous affect '{name}' value {val} out of permitted range [{min_val}, {max_val}]")
```
In UT Dallas affective corpora, raters evaluate speech using 7-point Likert scales ($[1.0, 7.0]$). The adapter assumes all raw files are pre-normalized to $[-1.0, +1.0]$. Ingesting unscaled UT Dallas CSVs will immediately raise a `ValueError` on the first row of real data.

### 5.2 Synthetic-Only Status
The adapter was tested exclusively against `MSPConversationAdapter.create_synthetic_fixture`, which generates synthetic 440 Hz sinusoidal tones and hardcoded math curves (`0.25 + 0.1 * sin(t)`). Its status is formally certified as:
**`SYNTHETIC-FIXTURE VALIDATED ONLY — UNVERIFIED ON REAL CORPUS`**.

---

## 6. Workstream E — Cross-Corpus Compatibility Matrix

| Evaluation Dimension | RAVDESS | CREMA-D | MSP-Conversation | Cross-Corpus Feasibility & Constraints |
| :--- | :--- | :--- | :--- | :--- |
| **Acoustic Status** | Verified (1,440 files) | Verified (7,442 files) | Not Acquired (0 files) | Direct cross-evaluation restricted to RAVDESS $\leftrightarrow$ CREMA-D |
| **Speech Domain** | Acted (Studio) | Acted (Studio/Lab) | Naturalistic (Dyadic) | Acted models cannot prove naturalistic generalization |
| **Speaker Cohort** | 24 actors (Caucasian) | 91 actors (Multi-ethnic) | Hundreds (Reported) | CREMA-D enables demographic fairness benchmarking |
| **Discrete Classes** | 8 categories | 6 categories | Secondary / Mixed | Must map to common 6-class subset (ANG, HAP, SAD, NEU, FEA, DIS) |
| **Continuous Affect** | N/A | N/A | Continuous VAD | **Synthetic imputation of VAD on RAVDESS/CREMA-D is strictly forbidden** |
| **Comparable Metrics**| Discrete UAR, Acc | Discrete UAR, Acc | Continuous CCC, RMSE | **UAR and CCC cannot be compared or averaged together** |

---

## 7. Workstream F — Experimental Leakage History

| Experiment | Evaluation Protocol | Leakage Status | Severity | Forensic Notes |
| :--- | :--- | :--- | :--- | :--- |
| **EXP-01** | 5-Fold Stratified CV | **Confirmed Leakage** | HIGH | Random split leaked actor voice across folds; invalidated 69.8% claim |
| **EXP-02 (Prelim)**| Content Invariance | **Confirmed Flaw** | HIGH | Conflated speaker and lexical shift; retracted in EXP-02 validation |
| **EXP-02-V2** | 2x2 Factorial Matrix | **Clean (No Leakage)** | INFORMATIONAL | True content invariance verified: 41.11% accuracy on unseen text/speakers |
| **EXP-03 to 05** | Frozen WavLM Probing | **Clean (No Leakage)** | INFORMATIONAL | Evaluated on held-out actor folds; Layer 5 identified as peak (68.4%) |
| **EXP-06C** | Euclidean OOD (45/54) | **Confirmed Leakage** | CRITICAL | Thresholds fitted on all 24 actors simultaneously; 92.92% was contaminated |
| **EXP-06D** | OOD Forensics | **Clean Audit** | HIGH | Exposed threshold leakage & isotropic high-D noise flaw |
| **EXP-06E/06F** | Cosine OOD Baseline | **Clean (No Leakage)** | INFORMATIONAL | Cosine distance selected on strict CV; zero noise false acceptance |

---

## 8. Workstream H — Safety & Target Validity Matrix

| Target State | Available Data Evidence | Scientifically Supported? | Additional Requirements | Safety & Ethical Risk |
| :--- | :--- | :--- | :--- | :--- |
| **Acted Discrete Emotion** | 8,882 utterances (RAVDESS + CREMA-D) | **YES** (Acted domain only) | None for studio speech | Low if strictly scoped as vocal acting |
| **Perceived Vocal Emotion** | CREMA-D `summaryTable.csv` | **PARTIALLY** (Supported in raw data, ignored by adapter) | Expose crowd votes in adapter | Low; reflects listener consensus |
| **Continuous Valence/Arousal**| None locally | **NO** (Unsupported) | Acquired naturalistic corpus (MSP) | Critical if synthetically imputed |
| **Conversational Turn Dynamics**| None (Monologues only) | **NO** (Unsupported) | Dyadic conversational speech | Low (Structural modeling) |
| **Vocal Distress** | Acted sadness/fear only | **NO** (Completely Unsupported) | Clinical / crisis datasets | **HIGH: Confusing acted sadness with true distress causes severe harm** |
| **Customer Evasiveness** | None | **NO** (Completely Unsupported) | Verified deception corpora | **CRITICAL: Hesitation/pausing does not prove evasiveness; biases against non-native speakers** |
| **Payment Commitment Credibility**| None | **NO (Completely Unsupported & Ethically Prohibited)** | None (Impossible from audio alone) | **CRITICAL: Paralinguistic features can NEVER establish truthfulness or honesty. Prohibited.** |

---

## 9. Workstream I — MSP Storage Sizing Discrepancy

- **EXP-07A Report Claim:** MSP-Conversation is **77.5 hours / $\approx 4.6\text{ GB}$**.
- **EXP-07B Storage Plan Claim:** MSP-Conversation is **~15.2 hours / 22.5–35.0 GB**.
- **Forensic Diagnosis:** The discrepancy is **UNRESOLVED**. Neither report cited an official download manifest from UT Dallas. It appears likely that EXP-07A estimated compressed 16 kHz MP3 streams, while EXP-07B conflated the larger multi-microphone MSP-Podcast corpus or uncompressed 48 kHz PCM archives.
- **Action:** Downloading without an authoritative distribution manifest risks catastrophic disk exhaustion on the local MacBook (which currently has 4.5 GiB available).

---

## 10. Audit Deliverables Index

All forensic deliverables have been compiled inside `experiments/EXP07/EXP07B1/`:
1. `EXP07B1_FORENSIC_AUDIT_REPORT.md` (this comprehensive report)
2. `VALIDATION_SUMMARY.md` (decision summary and gate verdict)
3. `finding_register.csv` (12 formal forensic findings F-01 through F-12)
4. `msp_assumption_register.csv` (8 MSP adapter assumptions)
5. `cross_corpus_compatibility.csv` (14-point comparative feasibility matrix)
6. `experiment_integrity_matrix.csv` (historical leakage audit across EXP-01 to EXP-07B)
7. `target_support_matrix.csv` (safety and paralinguistic target validity audit)
8. `audit_manifest.json` (cryptographic and environment audit record)
9. `audit_crema_d.py` (read-only verification script)

---

## 11. Final Gate Verdict: BLOCKED

### Decision: BLOCKED
EXP-07C model training or cross-corpus benchmarking **MUST NOT PROCEED** until the five prerequisite conditions outlined in `VALIDATION_SUMMARY.md` are resolved and approved.
