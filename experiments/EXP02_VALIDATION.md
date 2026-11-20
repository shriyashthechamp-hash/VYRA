# EXP-02 Methodological Audit & Retraction of Preliminary Metric

**Audit Date:** November 2026  
**Auditor:** Senior ML Research Engineer (Antigravity)  
**Subject:** Critical Methodological Review of Original EXP-02 (Cross-Statement Experiment)  

---

## 1. Summary of Methodological Defect in Original EXP-02

The original EXP-02 aimed to evaluate content invariance by training a classifier on RAVDESS Statement 1 (*"Kids are talking by the door"*) and evaluating on Statement 2 (*"Dogs are sitting by the door"*).

While the linguistic text was disjoint between training and test sets, **the speaker population was completely identical**:
- Training Set: 720 utterances from **all 24 actors** (Statement 1).
- Test Set: 720 utterances from **the exact same 24 actors** (Statement 2).

### Why This Caused Data Confounding:
Speech classifiers trained with expressive acoustic features (such as MFCCs and pitch tracks) can readily memorize speaker-specific vocal tracts, base pitch ranges, and idiosyncratic timbres. When evaluated on Statement 2, the classifier did not have to generalize strictly to abstract emotional prosody; it was able to recognize:
> *"This is Actor 01 shouting, and whenever Actor 01 has an F0 above 300 Hz, it is anger."*

Consequently, the high reported accuracy of **60.77%** was confounded by **speaker identity leakage**.

---

## 2. Deconstruction and Retraction of the "131.48% Lexical Retention Ratio"

In the preliminary report, a "Lexical Retention Ratio" of 131.48% was computed as:

$$\text{Flawed Ratio} = \frac{\text{Cross-Statement Accuracy (With Speaker Overlap)}}{\text{Within-Statement Accuracy (5-Fold CV Without Speaker Overlap)}} = \frac{60.77\%}{46.21\%} = 131.48\%$$

### Scientific Assessment:
1. **Apples-to-Oranges Comparison:** The numerator allowed the model to see all 24 speakers during training. The denominator came from a 5-fold cross-validation where test speakers were strictly held out.
2. **False Signal:** The ratio exceeded 100% not because lexical changes made emotion detection "better", but because speaker memorization in the numerator provided an unfair advantage over the speaker-independent denominator.
3. **Formal Action:** **The 131.48% headline claim is hereby formally retracted and removed from all VYRA claims of content invariance.**

---

## 3. Required Remediation Protocol

To establish scientifically rigorous evidence of content invariance, an experiment must simultaneously enforce **two orthogonal boundaries**:
1. **Lexical Disjointness:** $\text{Text}(\text{Train}) \cap \text{Text}(\text{Test}) = \emptyset$
2. **Speaker Disjointness:** $\text{Speakers}(\text{Train}) \cap \text{Speakers}(\text{Test}) = \emptyset$

This protocol has been formulated and executed as **EXP-02-V2**. Its complete design, methodology, and empirical findings are documented in `experiments/EXP02_SPEAKER_DISJOINT.md`.
