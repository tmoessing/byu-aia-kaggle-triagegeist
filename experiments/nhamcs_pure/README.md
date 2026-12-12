# NHAMCS Pure Experiments

Train and evaluate entirely on NHAMCS ED 2022 data. No competition/synthetic data.

**Purpose:** Establish what's actually achievable on real ED data with the shared feature set. This is the ground-truth ceiling for OOD generalization.

- **Data:** `data/additional_data/aligned_nhamcs.csv` — 10,207 rows, 39 shared features
- **Split:** Stratified 80/20 (train=8,165 / test=2,042)
- **Features:** Shared features only (vitals, demographics, comorbidities, arrival info)

---

## Planned Experiments

| Exp | Model | Status | Notes |
|-----|-------|--------|-------|
| `train_nhamcs.py` | Decision Tree | TODO | Baseline — same architecture as competition model |
| exp_rf.py | Random Forest | TODO | Ensemble — should reduce variance on small dataset |
| exp_lgbm.py | LightGBM | TODO | Gradient boosting — best shot at real-world performance |
| exp_logreg.py | Logistic Regression | TODO | Vitals-only linear baseline |

---

## Files

| File | Description |
|------|-------------|
| `train_nhamcs.py` | Decision tree baseline on NHAMCS only |
| `confusion_matrix.png` | Test set confusion matrix (generated on run) |
| `feature_importance.png` | Top 20 features by importance (generated on run) |

---

## Results

| Model | Train CV | Test Acc | Gap | Notes |
|-------|----------|----------|-----|-------|
| Decision Tree | — | — | — | not run yet |

---

## Context

The competition model (trained on 80k synthetic rows) scored **0.814 CV** but only **0.20 OOD** on NHAMCS — indistinguishable from random on a balanced test set.

The NHAMCS-pure experiments answer: **what does real performance look like on real data?** If a model trained and tested entirely on NHAMCS achieves, say, 0.45, that becomes the realistic target for what the competition model should generalize to.
