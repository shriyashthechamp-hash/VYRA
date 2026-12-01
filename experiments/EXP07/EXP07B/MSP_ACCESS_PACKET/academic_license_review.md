# MSP-Conversation Academic License Review

**Date:** 2026-11-30  
**Target Resource:** MSP-Conversation Database  
**Licensor:** Multimodal Signal Processing (MSP) Laboratory, The University of Texas at Dallas  
**Director:** Prof. Carlos Busso  

---

## 1. Executive Summary & Legal Framework

The MSP-Conversation corpus is governed by the UT Dallas End User License Agreement (EULA) for Speech and Multimodal Corpora. The agreement is a specialized academic research covenant designed to facilitate naturalistic affective computing research while strictly safeguarding speaker privacy and institutional intellectual property.

---

## 2. Granular Permitted vs. Prohibited Uses

| Category | Permitted Under Academic EULA | Strictly Prohibited |
| :--- | :--- | :--- |
| **Research Scope** | Algorithmic benchmarking, academic papers, master/doctoral theses, open-source model architectures | Commercial product integration, paid API services, proprietary software training |
| **Data Distribution** | Publishing statistical aggregates, confusion matrices, evaluation metrics, and non-reconstructible embeddings | Distributing raw audio, spectrograms, or resynthesizable acoustic features |
| **Hosting & Access** | Local password-protected, encrypted workstations, isolated university lab clusters | Public GitHub/HuggingFace buckets, open S3 buckets, shared unauthenticated drives |
| **Biometrics & Identity** | Affect recognition, prosody modeling, dialogue state tracking, turn-taking dynamics | Speaker identification, voice biometrics, voice cloning, speaker de-anonymization |
| **Derivative Works** | Published academic code repositories consuming data locally | Re-licensing, sublicensing, or selling derivative speech datasets |

---

## 3. Data Protection and Ethical Mandates

1. **Human Subjects & Privacy:** The recordings contain naturalistic, emotionally charged personal interactions. Researchers must respect the conversational integrity and maintain confidentiality.
2. **Revocation / Termination Clause:** The license is terminable upon breach of non-commercial terms or upon graduation/departure of key researchers if not renewed under an active institutional PI.
3. **Mandatory Citation:**
   ```bibtex
   @inproceedings{arun2023mspconversation,
     title={MSP-Conversation: A Database of Natural Conversations Annotated with Continuous and Categorical Emotion Labels},
     author={Arun, et al. and Busso, Carlos},
     booktitle={Interspeech},
     year={2023}
   }
   ```
