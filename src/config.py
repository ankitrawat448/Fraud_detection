# src/config.py
from pathlib import Path

ROOT          = Path(__file__).resolve().parents[1]
DATA_RAW      = ROOT / "data" / "raw"
MODELS_DIR    = ROOT / "models"
ARTIFACTS_DIR = ROOT / "models" / "artifacts"

RAW_CSV = DATA_RAW / "creditcard.csv"
TARGET  = "Class"   # 1 = fraud, 0 = legit

# Split
TEST_SIZE   = 0.20
VAL_SIZE    = 0.10
RANDOM_SEED = 42

# Scaling
SCALE_COLS = ["Time", "Amount"]   # V1-V28 are already PCA-scaled

# SMOTE
SMOTE_SAMPLING_STRATEGY = 0.1    # fraud becomes ~9% of train set
SMOTE_K_NEIGHBORS       = 5

# XGBoost
XGB_PARAMS = dict(
    n_estimators          = 500,
    max_depth             = 6,
    learning_rate         = 0.05,
    subsample             = 0.8,
    colsample_bytree      = 0.8,
    eval_metric           = "aucpr",
    early_stopping_rounds = 30,
    random_state          = RANDOM_SEED,
)

# LightGBM
LGB_PARAMS = dict(
    n_estimators     = 500,
    max_depth        = 6,
    learning_rate    = 0.05,
    subsample        = 0.8,
    colsample_bytree = 0.8,
    random_state     = RANDOM_SEED,
    n_jobs           = -1,
    verbose          = -1,
)

# Threshold tuning
THRESHOLD_STEPS = 200    # grid points between 0.01 and 0.99

# SHAP
SHAP_BACKGROUND_SAMPLES = 200

# Artifact paths
MODEL_PATH     = MODELS_DIR / "best_model.joblib"
THRESHOLD_PATH = MODELS_DIR / "best_threshold.json"
SCALER_PATH    = MODELS_DIR / "scaler.joblib"
EXPLAINER_PATH = MODELS_DIR / "shap_explainer.joblib"
METRICS_PATH   = ARTIFACTS_DIR / "metrics_summary.json"
SHAP_PLOT_PATH = ARTIFACTS_DIR / "shap_summary.png"

# API
API_HOST = "0.0.0.0"
API_PORT = 8000