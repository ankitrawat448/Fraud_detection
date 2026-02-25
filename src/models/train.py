# src/models/train.py
import json
import logging
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shap
from lightgbm import LGBMClassifier
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.config import (
    ARTIFACTS_DIR, EXPLAINER_PATH, LGB_PARAMS,
    METRICS_PATH, MODEL_PATH, MODELS_DIR,
    RANDOM_SEED, SHAP_BACKGROUND_SAMPLES,
    SHAP_PLOT_PATH, THRESHOLD_PATH, THRESHOLD_STEPS,
    XGB_PARAMS,
)
from src.features.preprocess import load_data, split_scale_smote

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


def tune_threshold(model, X_val: np.ndarray, y_val: np.ndarray) -> float:
    proba      = model.predict_proba(X_val)[:, 1]
    thresholds = np.linspace(0.01, 0.99, THRESHOLD_STEPS)
    best_t, best_f1 = 0.5, 0.0
    for t in thresholds:
        preds = (proba >= t).astype(int)
        f1    = f1_score(y_val, preds, pos_label=1, zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    log.info("Best threshold: %.4f  →  Val F1(fraud): %.4f", best_t, best_f1)
    return best_t


def evaluate(name, model, threshold, X_test, y_test) -> dict:
    proba = model.predict_proba(X_test)[:, 1]
    preds = (proba >= threshold).astype(int)
    metrics = {
        "model":     name,
        "auc_roc":   round(roc_auc_score(y_test, proba), 4),
        "auc_pr":    round(average_precision_score(y_test, proba), 4),
        "f1_fraud":  round(f1_score(y_test, preds, pos_label=1), 4),
        "precision": round(precision_score(y_test, preds, pos_label=1, zero_division=0), 4),
        "recall":    round(recall_score(y_test, preds, pos_label=1, zero_division=0), 4),
        "threshold": round(threshold, 4),
    }
    log.info(
        "%s | AUC-ROC %.4f | AUC-PR %.4f | F1 %.4f | P %.4f | R %.4f",
        name, metrics["auc_roc"], metrics["auc_pr"],
        metrics["f1_fraud"], metrics["precision"], metrics["recall"],
    )
    return metrics


def save_shap(model, X_bg: np.ndarray, feature_names: list, name: str):
    log.info("Building SHAP explainer (%s) ...", name)
    explainer = shap.TreeExplainer(model)
    shap_vals  = explainer.shap_values(X_bg)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10, 7))
    shap.summary_plot(shap_vals, X_bg, feature_names=feature_names,
                      show=False, max_display=20)
    plt.tight_layout()
    plt.savefig(SHAP_PLOT_PATH, dpi=150, bbox_inches="tight")
    plt.close()
    log.info("SHAP plot → %s", SHAP_PLOT_PATH)
    return explainer


def train():
    # 1. Load and preprocess
    df = load_data()
    (X_train, y_train), (X_val, y_val), (X_test, y_test), feature_names = \
        split_scale_smote(df)

    # 2. class weight for loss function
    neg      = (y_train == 0).sum()
    pos      = (y_train == 1).sum()
    spw      = neg / pos
    log.info("scale_pos_weight = %.2f", spw)

    # 3. Train XGBoost
    log.info("Training XGBoost ...")
    xgb = XGBClassifier(**XGB_PARAMS, scale_pos_weight=spw)
    xgb.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )
    xgb_t       = tune_threshold(xgb, X_val, y_val)
    xgb_metrics = evaluate("XGBoost", xgb, xgb_t, X_test, y_test)

    # 4. Train LightGBM
    log.info("Training LightGBM ...")
    lgb = LGBMClassifier(**LGB_PARAMS, scale_pos_weight=spw)
    lgb.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
    )
    lgb_t       = tune_threshold(lgb, X_val, y_val)
    lgb_metrics = evaluate("LightGBM", lgb, lgb_t, X_test, y_test)

    # 5. Pick best model by F1(fraud)
    if xgb_metrics["f1_fraud"] >= lgb_metrics["f1_fraud"]:
        best_model, best_t, best_name = xgb, xgb_t, "XGBoost"
    else:
        best_model, best_t, best_name = lgb, lgb_t, "LightGBM"
    log.info("Best model: %s", best_name)

    # 6. Save model + threshold
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)
    with open(THRESHOLD_PATH, "w") as f:
        json.dump({"threshold": best_t, "model": best_name}, f)
    log.info("Model → %s", MODEL_PATH)
    log.info("Threshold → %s", THRESHOLD_PATH)

    # 7. SHAP explainer on best model
    rng    = np.random.default_rng(RANDOM_SEED)
    bg_idx = rng.choice(len(X_train),
                        size=min(SHAP_BACKGROUND_SAMPLES, len(X_train)),
                        replace=False)
    explainer = save_shap(best_model, X_train[bg_idx], feature_names, best_name)
    joblib.dump(
        {"explainer": explainer, "feature_names": feature_names},
        EXPLAINER_PATH,
    )
    log.info("SHAP explainer → %s", EXPLAINER_PATH)

    # 8. Save metrics
    summary = {
        "XGBoost":  xgb_metrics,
        "LightGBM": lgb_metrics,
        "best":     best_name,
    }
    with open(METRICS_PATH, "w") as f:
        json.dump(summary, f, indent=2)
    log.info("Metrics → %s", METRICS_PATH)

    log.info("=" * 55)
    log.info("Training complete. Best model: %s", best_name)
    log.info("Next: uvicorn src.api.app:app --reload")
    log.info("=" * 55)


if __name__ == "__main__":
    train()