"""
Experiment B: NEWS2 Only
- Drops all raw vitals that compose NEWS2 (and their derived columns)
- Keeps news2_score as the sole vital-sign signal
- Also drops missingness flags (meaningless without the underlying vitals)
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score
import lightgbm as lgb
import warnings
warnings.filterwarnings("ignore")

# ── Paths ────────────────────────────────────────────────────────────────────
DATA_DIR   = "../../data/competion_data"
TRAIN_PATH = f"{DATA_DIR}/clean_train.csv"
TEST_PATH  = f"{DATA_DIR}/clean_test.csv"
OUT_PATH   = "predictions/submission.csv"

# ── Feature config ───────────────────────────────────────────────────────────
TARGET = "triage_acuity"

ALWAYS_DROP = [
    "patient_id", "triage_nurse_id",
    "chief_complaint_raw",
    "disposition", "ed_los_hours",
]

# raw NEWS2 inputs + derived vital columns + missingness flags
EXP_DROP = [
    # direct NEWS2 inputs
    "respiratory_rate", "spo2", "systolic_bp", "heart_rate",
    "temperature_c", "mental_status_triage",
    # derived from raw vitals
    "diastolic_bp", "mean_arterial_pressure", "pulse_pressure", "shock_index",
    # missingness flags (no longer meaningful without the vitals)
    "bp_missing", "respiratory_rate_missing", "temperature_missing",
]

CATEGORICALS = [
    "site_id", "arrival_mode", "arrival_day", "arrival_season",
    "shift", "age_group", "sex", "language", "insurance_type",
    "transport_origin", "pain_location",
    "chief_complaint_system",
    # note: mental_status_triage dropped in this experiment
]

# ── LightGBM params ──────────────────────────────────────────────────────────
LGB_PARAMS = {
    "objective":         "multiclass",
    "num_class":         5,
    "metric":            "multi_logloss",
    "learning_rate":     0.05,
    "num_leaves":        127,
    "min_child_samples": 20,
    "feature_fraction":  0.8,
    "bagging_fraction":  0.8,
    "bagging_freq":      1,
    "verbose":           -1,
    "n_jobs":            -1,
    "seed":              42,
}
N_ROUNDS   = 1000
EARLY_STOP = 50
N_FOLDS    = 5


def load_data():
    train = pd.read_csv(TRAIN_PATH)
    test  = pd.read_csv(TEST_PATH)
    return train, test


def prepare(df, drop_cols, is_train=True):
    df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")
    for col in CATEGORICALS:
        if col in df.columns:
            df[col] = df[col].astype("category")
    if is_train:
        X = df.drop(columns=[TARGET])
        y = df[TARGET] - 1  # LightGBM needs 0-indexed classes
        return X, y
    return df


def evaluate(y_true, y_pred):
    qwk = cohen_kappa_score(y_true, y_pred, weights="quadratic")
    acc = accuracy_score(y_true, y_pred)
    f1  = f1_score(y_true, y_pred, average="weighted")
    return qwk, acc, f1


def run():
    print("=== Experiment B: NEWS2 Only ===\n")

    train, test = load_data()
    drop_cols   = ALWAYS_DROP + EXP_DROP
    X, y        = prepare(train, drop_cols, is_train=True)
    X_test      = prepare(test,  drop_cols, is_train=False)

    print(f"Features: {X.shape[1]}  |  Train rows: {len(X)}  |  Test rows: {len(X_test)}")
    print(f"Dropped:  {[c for c in EXP_DROP if c in train.columns]}\n")

    skf        = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    oof        = np.zeros((len(X), 5))
    test_preds = np.zeros((len(X_test), 5))
    fold_metrics = []

    for fold, (tr_idx, val_idx) in enumerate(skf.split(X, y), 1):
        X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]

        dtrain = lgb.Dataset(X_tr, label=y_tr, categorical_feature=CATEGORICALS, free_raw_data=False)
        dval   = lgb.Dataset(X_val, label=y_val, categorical_feature=CATEGORICALS, free_raw_data=False)

        model = lgb.train(
            LGB_PARAMS, dtrain,
            num_boost_round=N_ROUNDS,
            valid_sets=[dval],
            callbacks=[
                lgb.early_stopping(EARLY_STOP, verbose=False),
                lgb.log_evaluation(period=0),
            ],
        )

        val_probs    = model.predict(X_val)
        oof[val_idx] = val_probs
        test_preds  += model.predict(X_test) / N_FOLDS

        val_labels = val_probs.argmax(axis=1)
        qwk, acc, f1 = evaluate(y_val, val_labels)
        fold_metrics.append((qwk, acc, f1))
        print(f"  Fold {fold}  QWK={qwk:.4f}  Acc={acc:.4f}  F1={f1:.4f}  rounds={model.best_iteration}")

    # OOF metrics
    oof_labels = oof.argmax(axis=1)
    qwk, acc, f1 = evaluate(y, oof_labels)
    print(f"\n  OOF   QWK={qwk:.4f}  Acc={acc:.4f}  F1={f1:.4f}")

    # Save submission
    test_labels = test_preds.argmax(axis=1) + 1  # back to 1-5
    submission = pd.DataFrame({"patient_id": test["patient_id"], "triage_acuity": test_labels})
    submission.to_csv(OUT_PATH, index=False)
    print(f"\nSaved: {OUT_PATH}")


if __name__ == "__main__":
    run()
