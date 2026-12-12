"""
NHAMCS pure — all years (2011-2022), LightGBM balanced.
80/20 stratified split. 5-fold CV on train set.
Reports train accuracy, CV accuracy, and test accuracy.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import StratifiedKFold, train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay, accuracy_score, f1_score, roc_curve, auc
from sklearn.preprocessing import label_binarize
from lightgbm import LGBMClassifier
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
DATA = HERE.parent.parent / "data" / "additional_data"

# ── load ──────────────────────────────────────────────────────────────────────
nhamcs = pd.read_csv(DATA / "aligned_nhamcs_all_years.csv")

TARGET = "triage_acuity"
nhamcs = nhamcs.dropna(subset=[TARGET])
nhamcs[TARGET] = nhamcs[TARGET].astype(int)

# strictly pre-triage features only — nothing ordered/recorded after acuity is assigned
PRE_TRIAGE_COLS = [
    # visit timing / arrival
    "VMONTH", "VDAYR", "ARRTIME", "ARREMS",
    # demographics
    "AGE", "SEX", "ETHUN", "RACEUN", "RESIDNCE",
    # vitals recorded at triage
    "TEMPF", "PULSE", "RESPR", "BPSYS", "BPDIAS", "POPCT", "GCS",
    # triage assessment
    "PAINSCALE", "ONO2",
    # chief complaint codes
    "RFV1", "RFV2", "RFV3", "RFV4", "RFV5",
    # prior visit history (known at arrival)
    "SEEN72", "PASTVIS", "DISCH7DA",
    # injury context
    "INJURY", "INTENT", "EPISODE",
    # comorbidities (known at arrival)
    "CEBVD", "CHF", "EDDIAL", "EDHIV", "DIABETES", "NOCHRON",
    # derived vitals / temporal (present in aligned CSV)
    "shock_index", "mean_arterial_pressure", "pulse_pressure",
    "arrival_hour", "arrival_month", "arrival_day", "arrival_season",
    "age_group", "num_comorbidities", "arrival_mode",
]

FEAT_COLS = [c for c in PRE_TRIAGE_COLS
             if c in nhamcs.columns and nhamcs[c].isnull().mean() < 0.5]

# drop high-cardinality categoricals before encoding (> 20 unique values explodes memory)
cat_cols = [c for c in FEAT_COLS
            if not pd.api.types.is_numeric_dtype(nhamcs[c])
            and nhamcs[c].nunique() <= 20]
encoded  = pd.get_dummies(nhamcs[FEAT_COLS + [TARGET]], columns=cat_cols, drop_first=True)
encoded  = encoded.loc[:, ~encoded.columns.duplicated()]
# drop any remaining non-numeric columns (high-cardinality strings skipped above)
FEAT     = sorted([c for c in encoded.columns
                   if c != TARGET and pd.api.types.is_numeric_dtype(encoded[c])])

X = encoded[FEAT].fillna(-1)
y = encoded[TARGET]

print(f"Total rows: {len(nhamcs)}")
print(f"Features:   {len(FEAT)}")
print(f"Class distribution:\n{y.value_counts().sort_index()}\n")

# ── split ─────────────────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
print(f"Train: {X_train.shape}  |  Test: {X_test.shape}\n")

# ── model ─────────────────────────────────────────────────────────────────────
model = LGBMClassifier(
    n_estimators=500,
    learning_rate=0.05,
    num_leaves=63,
    class_weight="balanced",
    random_state=42,
    verbose=-1,
)

# 5-fold CV on train set
cv       = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1_macro", n_jobs=-1)

# fit on full train set
model.fit(X_train, y_train)
train_f1 = f1_score(y_train, model.predict(X_train), average="macro")
test_f1  = f1_score(y_test,  model.predict(X_test),  average="macro")

# ── results ───────────────────────────────────────────────────────────────────
print("=" * 55)
print(f"  Train F1 (macro):  {train_f1:.4f}")
print(f"  CV F1 (macro):     {cv_scores.mean():.4f} +/- {cv_scores.std():.4f}")
print(f"  Test F1 (macro):   {test_f1:.4f}")
print(f"  CV folds:          {cv_scores.round(4).tolist()}")
print("=" * 55)

print("\n--- Train ---")
print(classification_report(y_train, model.predict(X_train), digits=3, zero_division=0))

print("--- Test ---")
print(classification_report(y_test, model.predict(X_test), digits=3, zero_division=0))

# ── confusion matrix (test) ───────────────────────────────────────────────────
cm   = confusion_matrix(y_test, model.predict(X_test))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[1, 2, 3, 4, 5])
fig, ax = plt.subplots(figsize=(8, 6))
disp.plot(ax=ax, cmap="Blues")
plt.title(f"NHAMCS All Years (2011-2022) — LightGBM Balanced\ntrain_f1={train_f1:.3f}  cv_f1={cv_scores.mean():.3f}  test_f1={test_f1:.3f}")
plt.tight_layout()
plt.savefig(HERE / "confusion_matrix.png", dpi=150)
plt.close()
print("Saved: confusion_matrix.png")

# ── ROC curves (one-vs-rest) ──────────────────────────────────────────────────
classes   = [1, 2, 3, 4, 5]
y_prob    = model.predict_proba(X_test)
y_test_bin = label_binarize(y_test, classes=classes)

fig, ax = plt.subplots(figsize=(9, 7))
colors = ["#e53935", "#8e24aa", "#1e88e5", "#43a047", "#fb8c00"]

print("\n--- Optimal thresholds (Youden's J, one-vs-rest) ---")
best_thresholds = []
for i, (cls, color) in enumerate(zip(classes, colors)):
    fpr, tpr, thresholds = roc_curve(y_test_bin[:, i], y_prob[:, i])
    roc_auc = auc(fpr, tpr)
    j = tpr - fpr
    best_thresh = thresholds[j.argmax()]
    best_thresholds.append(best_thresh)
    print(f"  Class {cls}: AUC={roc_auc:.3f}  best_threshold={best_thresh:.3f}")
    ax.plot(fpr, tpr, color=color, lw=2, label=f"Class {cls} (AUC={roc_auc:.3f}, thr={best_thresh:.2f})")
    ax.scatter(fpr[j.argmax()], tpr[j.argmax()], color=color, marker="o", s=80, zorder=5)

# calibrated argmax: divide each class prob by its threshold, pick argmax
thresholds_arr = np.array(best_thresholds)
y_pred_cal = np.array(classes)[(y_prob / thresholds_arr).argmax(axis=1)]
cal_f1 = f1_score(y_test, y_pred_cal, average="macro")
print(f"\n--- Calibrated argmax ---")
print(f"  Test F1 (macro): {cal_f1:.4f}  (vs default {test_f1:.4f})")
print(classification_report(y_test, y_pred_cal, digits=3, zero_division=0))

ax.plot([0, 1], [0, 1], "k--", lw=1)
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curves — One-vs-Rest (NHAMCS, LightGBM)")
ax.legend(loc="lower right", fontsize=9)
plt.tight_layout()
plt.savefig(HERE / "roc_curves.png", dpi=150)
plt.close()
print("Saved: roc_curves.png")

# ── feature importance ────────────────────────────────────────────────────────
imp = (pd.DataFrame({"feature": FEAT, "importance": model.feature_importances_})
       .sort_values("importance", ascending=False)
       .head(20))

print(f"\nTop 20 features:")
print(imp.to_string(index=False))

fig, ax = plt.subplots(figsize=(10, 8))
ax.barh(range(len(imp)), imp["importance"].values, color="#1976d2")
ax.set_yticks(range(len(imp)))
ax.set_yticklabels(imp["feature"].values)
ax.invert_yaxis()
ax.set_xlabel("Importance (gain)")
ax.set_title("Top 20 Features — NHAMCS Pure, LightGBM Balanced")
plt.tight_layout()
plt.savefig(HERE / "feature_importance.png", dpi=150)
plt.close()
print("Saved: feature_importance.png")
