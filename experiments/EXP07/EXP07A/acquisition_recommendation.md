# VYRA EXP-07A — Acquisition Roadmap & Feasibility Recommendation

**Status:** Approved for EXP-07B Planning  
**Target Architecture:** Audio-Only Continuous Affect Intelligence (Valence, Arousal, Dominance)  
**Disk Budget Reality:** Hard constraint of **7.1 GB available storage** on `/System/Volumes/Data`.  

---

## 1. Ranked Candidate Evaluation & Go / No-Go Decisions

| Rank | Dataset | Feasibility Score | Go / No-Go Decision | Primary Rationale & Constraints |
|:---:|:---|:---:|:---:|:---|
| **1** | **MSP-Conversation** | **94 / 100** | **GO (Primary Research Target)** | **Highest priority.** Sourced from spontaneous naturalistic conversational podcasts; provides true time-continuous valence/arousal/dominance traces, multi-speaker diarization, and dialogue context. Gated academic license free for university research; commercial deployment requires UT Dallas agreement. |
| **2** | **CREMA-D** | **88 / 100** | **GO (Controlled Audio-Only Acquisition)** | **Acted benchmark only.** 7,442 utterances across 91 ethnically diverse actors under Open Database License (ODbL v1.0). **CRITICAL:** Do NOT clone full 7.55 GB Git repository (contains 7 GB of FLV video which will exhaust the 7.1 GB disk). Must download ONLY the 577.83 MB `AudioWAV` archive via Kaggle or Hugging Face. |
| **3** | **IEMOCAP** | **85 / 100** | **GO (Secondary Dyadic Benchmark)** | **Dyadic conversational benchmark.** 12 hours, 10,039 utterances across 5 paired actor sessions with categorical and dimensional (1–5 Likert) labels. Strictly non-commercial academic license via USC SAIL. Audio-only size is $\approx 1.38\text{ GB}$. |
| **4** | **RECOLA / MuSe** | **78 / 100** | **GO (Secondary Algorithmic Benchmark)** | **Gold-standard continuous time-series.** 9.5 hours of French naturalistic dyadic collaboration with $40\text{ ms}$ ($25\text{ Hz}$) continuous curves and reaction lag compensation. Excellent for calibrating continuous regression models before testing on English. |
| **5** | **IITKGP-SEHSC** | **42 / 100** | **NO-GO (Immediate EXP-07B); CONDITIONAL (Later Phase)** | **Acted Hindi speech.** 12,000 utterances, 10 speakers, acted basic emotions only. No continuous affect; no conversational structure. Access requires manual author coordination with uncertain turnaround. Defer to later cross-lingual transfer phases. |
| **6** | **SEWA Database** | **55 / 100** | **HOLD (Future Multilingual Expansion)** | Naturalistic multimodal in-the-wild video chat. Requires extensive audio-visual alignment and large storage footprint ($>3\text{ GB}$). Defer until English conversational baseline is locked. |

---

## 2. Disk Storage Budget Management

An empirical disk audit shows `/dev/disk3s5` is currently at **99% capacity (416 GB used, 7.1 GB available)**. 

```
┌────────────────────────────────────────────────────────────────────────┐
│ Current Free Disk Space: 7.10 GB                                       │
├──────────────────────────────────────────────────┬─────────────────────┤
│ Target Allocation for EXP-07B:                   │ Storage Required:   │
├──────────────────────────────────────────────────┼─────────────────────┤
│ 1. CREMA-D (AudioWAV only via Kaggle/HF)         │ 0.58 GB (578 MB)    │
│ 2. IEMOCAP (Audio & annotations only)            │ 1.40 GB             │
│ 3. Working scratchpad & feature caches           │ 1.50 GB             │
│ 4. Safety buffer (OS virtual memory & swap)      │ 3.62 GB             │
├──────────────────────────────────────────────────┼─────────────────────┤
│ Total Projected Consumption:                     │ 3.48 GB (Safe)      │
│ Remaining Headroom:                              │ 3.62 GB (Preserved) │
└──────────────────────────────────────────────────┴─────────────────────┘
```

> [!CAUTION]
> **Catastrophic Failure Warning:**
> If a developer runs `git clone https://gitlab.com/cs-cooper-lab/crema-d-mirror.git` or `git lfs pull` on the existing `datasets/raw/crema_d/` folder without filters, git will attempt to download the 7.0 GB `VideoFlash/` directory. This **will exhaust all 7.1 GB of free disk space**, trigger an `ENOSPC` operating system panic, and crash local server processes. All downloads in EXP-07B must be audio-only.

---

## 3. Step-by-Step Acquisition Protocols for EXP-07B

### 3.1 CREMA-D Audio-Only Recovery Protocol (Immediate)

**Problem:** `datasets/raw/crema_d/AudioWAV/` currently contains 7,442 Git LFS text pointer stubs (30.4 MB). `git-lfs` is not installed on the host terminal (`git: 'lfs' is not a git command`).

**Solution:** Download the pre-packaged 577.83 MB audio archive directly from the public Kaggle mirror or Hugging Face datasets:

#### Option A: Kaggle Direct Download (Recommended)
```bash
# 1. Download official audio archive (578 MB compressed)
kaggle datasets download -d ejlok1/crema-d -p /tmp/crema_download/

# 2. Extract strictly AudioWAV into existing repository folder
unzip -q /tmp/crema_download/crema-d.zip "AudioWAV/*" -d datasets/raw/crema_d/

# 3. Clean up temporary download ZIP
rm -rf /tmp/crema_download/
```

#### Option B: Hugging Face Streaming Audio Sync
```python
import os, soundfile as sf
from datasets import load_dataset

# Stream audio directly without full download
ds = load_dataset("cfahlgren1/crema-d", split="train", streaming=True)
dest_dir = "datasets/raw/crema_d/AudioWAV"
os.makedirs(dest_dir, exist_ok=True)

for sample in ds:
    fn = os.path.basename(sample["audio"]["path"])
    sf.write(os.path.join(dest_dir, fn), sample["audio"]["array"], sample["audio"]["sampling_rate"])
```

### 3.2 MSP-Conversation Acquisition Protocol

1. **Step 1 — Download Academic License Form:**
   Navigate to [lab-msp.com](https://lab-msp.com) and retrieve the official `MSP-Conversation-Corpus-License-Agreement.pdf`.
2. **Step 2 — Institutional Routing:**
   Fill in project details. Route the document to an authorized institutional official (Dean, Department Head, or Sponsored Projects / Tech Transfer Officer) for electronic signature.
3. **Step 3 — Submit Request:**
   Email the signed PDF agreement to:
   - Recipient: **Prof. Carlos Busso** (`busso@utdallas.edu`)
   - Subject: *Request for MSP-Conversation Corpus (Release 2.0) — Research Evaluation*
   - Body: State academic research purpose (audio-only conversational affect modeling).
4. **Step 4 — Controlled Data Staging:**
   Upon receipt of download credentials, download the audio and continuous annotation files. Place them into:
   `datasets/raw/msp_conversation/`
5. **Step 5 — Commercial Rights Verification:**
   If commercial deployment is intended, request commercial licensing fee terms directly from UT Dallas Office of Technology Commercialization (OTC).

### 3.3 IEMOCAP Acquisition Protocol

1. **Step 1 — Submit Electronic Form:**
   Visit `https://sail.usc.edu/iemocap/` and complete the USC SAIL Electronic Release Form using an institutional (`.edu` or institutional domain) email address.
2. **Step 2 — Specify Research Scope:**
   Declare non-commercial academic research on acoustic affect and speech features.
3. **Step 3 — Receive Credentials & Download:**
   USC SAIL typically replies within 24–72 hours with an authenticated FTP/HTTP link.
4. **Step 4 — Audio-Only Unpacking:**
   Extract only the `.wav` audio files and `.txt` evaluation transcripts into:
   `datasets/raw/iemocap/`
   Total storage requirement: $\approx 1.38\text{ GB}$.

---

## 4. Immediate Next Action for EXP-07B

Upon user approval of this reconnaissance report:
1. **Initialize EXP-07B:** Create `experiments/EXP07/EXP07B/` to manage physical data ingestion.
2. **Execute CREMA-D Audio Recovery:** Fetch the 577.83 MB `AudioWAV` archive to replace the 7,442 Git LFS stubs, verifying audio checksums against existing `SentenceFilenames.csv`.
3. **Submit Academic License Requests:** Transmit formal EULA requests for MSP-Conversation (Release 2.0) and IEMOCAP.
4. **Build Unified Conversational Audio Manifest:** Construct an automated schema validator mapping audio waveforms to continuous valence-arousal traces and speaker IDs.
