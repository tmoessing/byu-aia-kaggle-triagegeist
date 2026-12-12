"""
Optuna hyperparameter search for NHAMCS pure LightGBM.
Runs N trials, prints best params, then evaluates on held-out test set.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import optuna
from optuna.samplers import TPESampler
from sklearn.model_selection import StratifiedKFold, train_test_split, cross_val_score
from sklearn.metrics import f1_score
from lightgbm import LGBMClassifier

optuna.logging.set_verbosity(optuna.logging.WARNING)

HERE = Path(__file__).parent
DATA = HERE.parent.parent / "data" / "additional_data"

N_TRIALS = 50

# ── load (same feature set as main.py) ───────────────────────────────────────
nhamcs = pd.read_csv(DATA / "aligned_nhamcs_all_years.csv", low_memory=False)
nhamcs = nhamcs.dropna(subset=["triage_acuity"])
nhamcs["triage_acuity"] = nhamcs["triage_acuity"].astype(int)

PRE_TRIAGE_COLS = [
    "VMONTH", "VDAYR", "ARRTIME", "ARREMS",
    "AGE", "SEX", "ETHUN", "RACEUN", "RESIDNCE",
    "TEMPF", "PULSE", "RESPR", "BPSYS", "BPDIAS", "POPCT", "GCS",
    "PAINSCALE", "ONO2",
    "RFV1", "RFV2", "RFV3", "RFV4", "RFV5",
    "SEEN72", "PASTVIS", "DISCH7DA",
    "INJURY", "INTENT", "EPISODE",
    "CEBVD", "CHF", "EDDIAL", "EDHIV", "DIABETES", "NOCHRON",
    "shock_index", "mean_arterial_pressure", "pulse_pressure",
    "arrival_hour", "arrival_month", "arrival_day", "arrival_season",
    "age_group", "num_comorbidities", "arrival_mode",
]

TARGET = "triage_acuity"
FEAT_COLS = [c for c in PRE_TRIAGE_COLS
             if c in nhamcs.columns and nhamcs[c].isnull().mean() < 0.5]

cat_cols = [c for c in FEAT_COLS
            if not pd.api.types.is_numeric_dtype(nhamcs[c])
            and nhamcs[c].nunique() <= 20]
encoded = pd.get_dummies(nhamcs[FEAT_COLS + [TARGET]], columns=cat_cols, drop_first=True)
encoded = encoded.loc[:, ~encoded.columns.duplicated()]
FEAT = sorted([c for c in encoded.columns
               if c != TARGET and pd.api.types.is_numeric_dtype(encoded[c])])

X = encoded[FEAT].fillna(-1)
y = encoded[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
print(f"Features: {len(FEAT)}  |  Train: {X_train.shape[0]}  |  Test: {X_test.shape[0]}")

# ── objective ─────────────────────────────────────────────────────────────────
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

def objective(trial):
    params = {
        "n_estimators":      trial.suggest_int("n_estimators", 200, 1000),
        "learning_rate":     trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "num_leaves":        trial.suggest_int("num_leaves", 20, 150),
        "min_child_samples": trial.suggest_int("min_child_samples", 10, 100),
        "subsample":         trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree":  trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_lambda":        trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        "reg_alpha":         trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
        "class_weight": "balanced",
        "random_state": 42,
        "verbose": -1,
    }
    model = LGBMClassifier(**params)
    scores = cross_val_score(model, X_train, y_train, cv=cv,
                             scoring="f1_macro", n_jobs=-1)
    return scores.mean()

# ── search ────────────────────────────────────────────────────────────────────
study = optuna.create_study(direction="maximize", sampler=TPESampler(seed=42))
print(f"Running {N_TRIALS} Optuna trials...")
study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=True)

print(f"\nBest CV F1:  {study.best_value:.4f}")
print(f"Best params: {study.best_params}")

# ── final eval with best params ───────────────────────────────────────────────
best = LGBMClassifier(**study.best_params, class_weight="balanced",
                      random_state=42, verbose=-1)
best.fit(X_train, y_train)
test_f1 = f1_score(y_test, best.predict(X_test), average="macro")
train_f1 = f1_score(y_train, best.predict(X_train), average="macro")

print(f"\n{'='*50}")
print(f"  Train F1 (macro): {train_f1:.4f}")
print(f"  CV F1   (macro):  {study.best_value:.4f}")
print(f"  Test F1 (macro):  {test_f1:.4f}")
print(f"{'='*50}")
