# NHAMCS OOD Experiments

Train on competition data (`clean_train.csv`), evaluate on real-world NHAMCS ED 2022 data as an out-of-distribution generalization test.

**Key question:** Does the model learn real clinical triage signal, or competition-specific patterns?

---

## Baseline Results (Decision Tree)

| Run | Train CV | NHAMCS OOD | Gap |
|-----|----------|------------|-----|
| All features (101 cols) | 0.814 | 0.200 | +0.614 |
| Shared features only (58 cols) | 0.759 | 0.229 | +0.530 |
| Random baseline (5-class) | — | 0.200 | — |

**Test set:** stratified sample of NHAMCS, 139 per class × 5 classes = 695 rows.
Class 1 (immediate) is never predicted in either run.

---

## Files

| File | Description |
|------|-------------|
| `align_nhamcs.py` | Recodes NHAMCS ed2022.csv to competition feature schema → `data/additional_data/aligned_nhamcs.csv` |
| `eval_nhamcs.py` | Trains on competition data, evaluates on balanced NHAMCS. Runs both all-features and shared-features versions. |
| `SHARED_FEATURES.md` | Documents which 39 features are populated in both datasets |
| `nhamcs_all_features.png` | Confusion matrix — all features run |
| `nhamcs_shared_features.png` | Confusion matrix — shared features run |

---

## Planned Experiments

### exp_01 — Random Forest, shared features
**Hypothesis:** Decision trees don't generalize OOD. A random forest on the 39 shared features should improve NHAMCS accuracy meaningfully above random (>0.25).
**Model:** `RandomForestClassifier`, shared features only
**Status:** TODO

---

### exp_02 — Gradient Boosting, shared features
**Hypothesis:** XGBoost/LightGBM will find non-linear interactions between vitals and comorbidities that the decision tree misses.
**Model:** `XGBClassifier` or `LGBMClassifier`, shared features only
**Status:** TODO

---

### exp_03 — Logistic Regression, vitals only
**Hypothesis:** A simple linear model on just the 7 vital signs + 3 missing flags is more robust OOD than a complex tree. This also tests whether triage acuity is linearly separable from vitals alone.
**Features:** `heart_rate`, `systolic_bp`, `diastolic_bp`, `respiratory_rate`, `temperature_c`, `spo2`, `pain_score`, `bp_missing`, `respiratory_rate_missing`, `temperature_missing`
**Status:** TODO

---

### exp_04 — Decision Tree, vitals only
**Hypothesis:** The vitals-only tree generalizes better than the full tree. If yes, the non-vital features are competition-specific noise.
**Model:** Decision tree tuned on vitals-only feature set
**Status:** TODO

---

### exp_05 — Train on NHAMCS, test on competition holdout
**Hypothesis:** Reverse direction — a model trained on NHAMCS and tested on competition data will underperform, but how much? Tells us which direction the distributional shift is worst.
**Status:** TODO

---

### exp_06 — Combined training (competition + NHAMCS shared features)
**Hypothesis:** Adding 10k real NHAMCS rows during training improves both CV accuracy and OOD generalization. Tests whether the datasets are compatible enough to merge.
**Notes:** Must restrict to shared features only for the combined training set. Use source as a feature (competition=0, nhamcs=1) to let the model account for distribution shift.
**Status:** TODO

---

## Interpretation Guide

- **OOD acc > 0.35** on balanced test = model is capturing real clinical signal
- **OOD acc ~0.20** (random) = model is memorizing competition-specific patterns
- **Class 1 recall = 0** = critical failure — model cannot identify most severe patients on real data
- **Gap < 0.30** = acceptable generalization for a tree-based model
