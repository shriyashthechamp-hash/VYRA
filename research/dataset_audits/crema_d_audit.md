# Dataset Audit: CREMA-D (Crowd-sourced Emotional Multimodal Actors Dataset)

**Audit Date:** November 2026  
**Auditor:** VYRA Research & Engineering Team  
**Dataset Location:** `datasets/raw/crema_d/`  
**Dataset Reference:** Cao H, Cooper DG, Keutmann MK, Gur RC, Nenkova A, Verma R (2014) *CREMA-D: Crowd-sourced Emotional Multimodal Actors Dataset*. IEEE Transactions on Affective Computing. https://github.com/CheyneyComputerScience/CREMA-D  

---

## 1. Physical Verification & Completeness Finding

| Audit Criterion | Finding | Status |
| :--- | :--- | :--- |
| **Directory Exists** | `datasets/raw/crema_d/` | **VERIFIED** |
| **Git Clone State** | Cloned via Git from `CheyneyComputerScience/CREMA-D.git` | **VERIFIED** |
| **Expected Files** | 7,442 WAV files listed in `AudioWAV/` | **FOUND IN CATALOG** |
| **Actual File Payload** | **Git LFS text pointers (ASCII text), NOT binary audio** | **CRITICAL DEFECT** |
| **Actual Directory Size** | 29 MB total (due to LFS pointers and CSV metadata) | **INCOMPLETE** |
| **Git-LFS Tool State** | `git-lfs` is NOT installed on the host system | **BLOCKED** |
| **Usability for Audio ML** | **Unusable without running `git lfs pull`** | **HALTED** |

### Evidence of Defect
Inspecting any `.wav` file in `datasets/raw/crema_d/AudioWAV/` (e.g. `1022_ITS_ANG_XX.wav`) reveals:
```text
version https://git-lfs.github.com/spec/v1
oid sha256:fecbafb73519e601c5c012a65a6bbccaa22fad0555318bfd77dc3b436d2a0e94
size 77988
```
The file is an ASCII text pointer of 134 bytes pointing to an upstream Git LFS object of size 77,988 bytes. None of the 7,442 WAV audio recordings have been downloaded to the local filesystem.

---

## 2. Storage & Environmental Constraints

- **Host Available Disk Space:** ~7.9 GiB total available on `/System/Volumes/Data`.
- **Estimated Size to Download AudioWAV:** ~580 MB – 750 MB for uncompressed audio waveforms.
- **Estimated Size for Full Multimodal Repository (AudioWAV + AudioMP3 + VideoFlash):** > 5.0 GiB (which would risk exhausting available host disk space).
- **Tooling Blocker:** `git-lfs` binary is absent from `/opt/homebrew/bin` and system PATH.

---

## 3. Metadata & Annotation Assessment (Files Present & Verified)

Although audio files are currently pointer stubs, the tabular metadata files in the repository are complete and readable:

1. **`SentenceFilenames.csv`:**
   - 7,442 rows mapping stimulus numbers to file stems (e.g. `1001_IEO_NEU_XX`).
   - 12 standard sentences:
     - "It's eleven o'clock" (IEO)
     - "That is exactly what happened" (TIE)
     - "I'm on my way to the meeting" (IOM)
     - "I wonder what this is about" (IWW)
     - "The cakes are almost done" (TAA)
     - "The earth is definitely flat" (TEF)
     - "The party is tomorrow night" (TPT)
     - "There is a movie tomorrow night" (TMT)
     - "We'll meet at twelve o'clock" (WMT)
     - "I would like a new alarm clock" (IWL)
     - "I think I have seen this before" (ITH)
     - "You're trying to fool me" (YTF)
2. **`VideoDemographics.csv`:**
   - 91 actors (48 male, 43 female).
   - Ages 20 to 74.
   - Diverse racial/ethnic backgrounds: Caucasian, African American, Asian, Hispanic.
3. **`finishedEmoResponses.csv` & Tabulated Ratings:**
   - Crowdsourced perceptual ratings across 6 emotions: Anger, Disgust, Fear, Happy, Neutral, Sad.
   - Intensity levels: Unspecified (XX), Low (LO), Medium (MD), High (HI).

---

## 4. Audit Verdict & Execution Mandate

**STATUS: INCOMPLETE — TRAINING PATH HALTED.**

Per the project execution rules:
> *"If a dataset is incomplete, stop that dataset's training path and document exactly what is missing. Do not train on an unverified or incomplete dataset."*

1. **No Training or Feature Extraction on CREMA-D** will occur in the initial execution phases.
2. Metadata and demographic tables can be used for schema harmonisation and experimental design reference.
3. To enable CREMA-D audio in a subsequent phase:
   - User approval is required to install `git-lfs` via Homebrew (`brew install git-lfs`).
   - Run selective LFS pull only for `AudioWAV/` (`git lfs pull --include="AudioWAV/*"`), explicitly avoiding `VideoFlash/` to protect host disk capacity.
