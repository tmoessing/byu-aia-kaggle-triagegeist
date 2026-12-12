"""
Train on competition data, evaluate on aligned NHAMCS as OOD generalization test.
Two runs:
  1. All features (full model)
  2. Shared features only — columns actually populated in NHAMCS (<50% null)
"""

import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay, accuracy_score
import matplotlib.pyplot as plt

# ── load ─────────────────────────────────────────────────────────────────────
train  = pd.read_csv("../../data/competion_data/clean_train.csv")
nhamcs = pd.read_csv("../../data/additional_data/aligned_nhamcs.csv")

TARGET    = "triage_acuity"
DROP_COLS = ["patient_id", "chief_complaint_raw", "chief_complaint_system",
             "disposition", "ed_los_hours", "triage_nurse_id", "site_id"]

# features actually populated in NHAMCS (<50% null), excluding drop/target
SHARED_FEATURES = [c for c in nhamcs.columns
                   if c not in DROP_COLS and c != TARGET
                   and nhamcs[c].isnull().mean() < 0.5]
print(f"Shared features ({len(SHARED_FEATURES)}): {SHARED_FEATURES}")

CATEGORICAL_COLS = [c for c in train.columns
                    if c not in DROP_COLS and c != TARGET
                    and not pd.api.types.is_numeric_dtype(train[c])]

# ── balanced NHAMCS sampler ───────────────────────────────────────────────────
def balanced_nhamcs(X, y, seed=42):
    n = y.value_counts().min()
    idx = (pd.Series(y.values)
           .groupby(y.values)
           .apply(lambda g: g.sample(n=n, random_state=seed))
           .droplevel(0).index)
    return X.iloc[idx], y.iloc[idx], n

# ── grid search helper ────────────────────────────────────────────────────────
def fit_tree(X, y):
    param_grid = {
        "max_depth":         [5, 10, 15, 20, None],
        "min_samples_split": [2, 10, 50],
        "min_samples_leaf":  [1, 5, 20],
        "criterion":         ["gini", "entropy"],
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    gs = GridSearchCV(DecisionTreeClassifier(random_state=42), param_grid,
                      cv=cv, scoring="accuracy", n_jobs=-1, verbose=0)
    gs.fit(X, y)
    return gs.best_estimator_, gs.best_score_, gs.best_params_

# ── report helper ─────────────────────────────────────────────────────────────
def evaluate(model, X, y, label, cv_acc, img_path):
    y_pred = model.predict(X)
    acc = accuracy_score(y, y_pred)
    print(f"\n{'='*55}")
    print(f"  {label}")
    print(f"{'='*55}")
    print(f"  Train CV acc : {cv_acc:.4f}")
    print(f"  NHAMCS OOD   : {acc:.4f}   (gap: {cv_acc - acc:+.4f})")
    print(f"{'='*55}")
    print(classification_report(y, y_pred, digits=3, zero_division=0))

    cm   = confusion_matrix(y, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[1,2,3,4,5])
    fig, ax = plt.subplots(figsize=(8, 6))
    disp.plot(ax=ax, cmap="Oranges")
    plt.title(f"{label}  (OOD acc={acc:.3f})")
    plt.tight_layout()
    plt.savefig(img_path, dpi=150)
    plt.close()
    print(f"Saved: {img_path}")
    return acc

# ══════════════════════════════════════════════════════════════════════════════
# RUN 1 — ALL FEATURES
# ══════════════════════════════════════════════════════════════════════════════
print("\n--- RUN 1: ALL FEATURES ---")

train_enc = pd.get_dummies(train, columns=CATEGORICAL_COLS, drop_first=True)
ALL_FEAT  = sorted([c for c in train_enc.columns if c not in DROP_COLS and c != TARGET])

X_train_all = train_enc[ALL_FEAT].fillna(-1)
y_train      = train_enc[TARGET]

nhamcs_cats = [c for c in CATEGORICAL_COLS if c in nhamcs.columns]
nhamcs_enc  = pd.get_dummies(nhamcs, columns=nhamcs_cats, drop_first=True)
for col in ALL_FEAT:
    if col not in nhamcs_enc.columns:
        nhamcs_enc[col] = 0

X_nhamcs_all, y_nhamcs_all = nhamcs_enc[ALL_FEAT].fillna(-1), nhamcs_enc[TARGET]
X_nb_all, y_nb_all, n = balanced_nhamcs(X_nhamcs_all, y_nhamcs_all)
print(f"Train: {X_train_all.shape}  |  NHAMCS balanced: {X_nb_all.shape} ({n}/class)")

model_all, cv_all, params_all = fit_tree(X_train_all, y_train)
print(f"Best params: {params_all}  CV: {cv_all:.4f}")
acc_all = evaluate(model_all, X_nb_all, y_nb_all,
                   "RUN 1 — All Features",
                   cv_all, "nhamcs_all_features.png")

# ══════════════════════════════════════════════════════════════════════════════
# RUN 2 — SHARED FEATURES ONLY
# ══════════════════════════════════════════════════════════════════════════════
print("\n--- RUN 2: SHARED FEATURES ONLY ---")

shared_cats   = [c for c in CATEGORICAL_COLS if c in SHARED_FEATURES]
shared_num    = [c for c in SHARED_FEATURES if c not in shared_cats]

train_enc2    = pd.get_dummies(train[SHARED_FEATURES + [TARGET]], columns=shared_cats, drop_first=True)
SHARED_FEAT   = sorted([c for c in train_enc2.columns if c != TARGET])

X_train_sh    = train_enc2[SHARED_FEAT].fillna(-1)

nhamcs_enc2   = pd.get_dummies(nhamcs[SHARED_FEATURES + [TARGET]], columns=shared_cats, drop_first=True)
for col in SHARED_FEAT:
    if col not in nhamcs_enc2.columns:
        nhamcs_enc2[col] = 0

X_nhamcs_sh   = nhamcs_enc2[SHARED_FEAT].fillna(-1)
y_nhamcs_sh   = nhamcs_enc2[TARGET]
X_nb_sh, y_nb_sh, n2 = balanced_nhamcs(X_nhamcs_sh, y_nhamcs_sh)
print(f"Train: {X_train_sh.shape}  |  NHAMCS balanced: {X_nb_sh.shape} ({n2}/class)")
print(f"Shared feature columns after encoding: {len(SHARED_FEAT)}")

model_sh, cv_sh, params_sh = fit_tree(X_train_sh, y_train)
print(f"Best params: {params_sh}  CV: {cv_sh:.4f}")
acc_sh = evaluate(model_sh, X_nb_sh, y_nb_sh,
                  "RUN 2 — Shared Features Only",
                  cv_sh, "nhamcs_shared_features.png")

# ── summary ───────────────────────────────────────────────────────────────────
print(f"\n{'='*55}")
print(f"  SUMMARY")
print(f"{'='*55}")
print(f"  {'':30s}  Train CV   NHAMCS OOD   Gap")
print(f"  {'All features':30s}  {cv_all:.4f}     {acc_all:.4f}       {cv_all-acc_all:+.4f}")
print(f"  {'Shared features only':30s}  {cv_sh:.4f}     {acc_sh:.4f}       {cv_sh-acc_sh:+.4f}")
print(f"  Random baseline (5-class)          0.2000")
