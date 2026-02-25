# src/features/preprocess.py
import logging
import numpy as np
import pandas as pd
import joblib
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.config import (
    RAW_CSV, TARGET, RANDOM_SEED,
    TEST_SIZE, VAL_SIZE, SCALE_COLS,
    SMOTE_SAMPLING_STRATEGY, SMOTE_K_NEIGHBORS,
    MODELS_DIR, SCALER_PATH,
)

log = logging.getLogger(__name__)


def load_data() -> pd.DataFrame:
    if not RAW_CSV.exists():
        raise FileNotFoundError(
            f"\n❌  Dataset not found: {RAW_CSV}\n"
            "    Download creditcard.csv from:\n"
            "    https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud\n"
        )
    df = pd.read_csv(RAW_CSV)
    log.info("Loaded %d rows, %d cols", *df.shape)
    log.info("Fraud rate: %.4f%%  (%d fraud / %d total)",
             df[TARGET].mean() * 100, df[TARGET].sum(), len(df))
    return df


def split_scale_smote(df: pd.DataFrame):
    X = df.drop(columns=[TARGET]).values
    y = df[TARGET].values
    feature_names = df.drop(columns=[TARGET]).columns.tolist()

    # Step 1 — hold out test set
    X_tv, X_test, y_tv, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_SEED,
    )

    # Step 2 — carve out val set from remaining train+val
    val_fraction = VAL_SIZE / (1 - TEST_SIZE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tv, y_tv,
        test_size=val_fraction,
        stratify=y_tv,
        random_state=RANDOM_SEED,
    )

    # Step 3 — scale Time and Amount on train, apply to val and test
    scale_idx = [feature_names.index(c) for c in SCALE_COLS]
    scaler = StandardScaler()
    X_train[:, scale_idx] = scaler.fit_transform(X_train[:, scale_idx])
    X_val[:, scale_idx]   = scaler.transform(X_val[:, scale_idx])
    X_test[:, scale_idx]  = scaler.transform(X_test[:, scale_idx])

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"scaler": scaler, "scale_idx": scale_idx}, SCALER_PATH)
    log.info("Scaler saved → %s", SCALER_PATH)

    # Step 4 — SMOTE on train only
    log.info("Before SMOTE — fraud: %d / %d (%.3f%%)",
             y_train.sum(), len(y_train), y_train.mean() * 100)
    sm = SMOTE(
        sampling_strategy=SMOTE_SAMPLING_STRATEGY,
        k_neighbors=SMOTE_K_NEIGHBORS,
        random_state=RANDOM_SEED,
    )
    X_train_res, y_train_res = sm.fit_resample(X_train, y_train)
    log.info("After  SMOTE — fraud: %d / %d (%.3f%%)",
             y_train_res.sum(), len(y_train_res), y_train_res.mean() * 100)

    log.info("Shapes → train %s | val %s | test %s",
             X_train_res.shape, X_val.shape, X_test.shape)

    return (
        (X_train_res, y_train_res),
        (X_val,       y_val),
        (X_test,      y_test),
        feature_names,
    )