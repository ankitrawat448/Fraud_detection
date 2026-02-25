# src/api/app.py
import json
import logging
from contextlib import asynccontextmanager
from typing import Any

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import EXPLAINER_PATH, MODEL_PATH, SCALER_PATH, THRESHOLD_PATH

log = logging.getLogger(__name__)

# ── Global state ───────────────────────────────────────────────────────────
_state: dict[str, Any] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("Loading artifacts ...")

    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model not found at {MODEL_PATH}. Run train.py first.")

    _state["model"]        = joblib.load(MODEL_PATH)
    _state["scaler"]       = joblib.load(SCALER_PATH)

    with open(THRESHOLD_PATH) as f:
        meta = json.load(f)
    _state["threshold"]    = meta["threshold"]
    _state["model_name"]   = meta["model"]

    explainer_data             = joblib.load(EXPLAINER_PATH)
    _state["explainer"]        = explainer_data["explainer"]
    _state["feature_names"]    = explainer_data["feature_names"]

    log.info("Ready — model=%s  threshold=%.4f",
             _state["model_name"], _state["threshold"])
    yield
    _state.clear()


app = FastAPI(
    title="Fraud Detection API",
    description="Real-time credit card fraud scoring with SHAP explanations",
    version="1.0.0",
    lifespan=lifespan,
)


# ── Schemas ────────────────────────────────────────────────────────────────

class Transaction(BaseModel):
    Time:   float = Field(..., description="Seconds elapsed since first transaction")
    Amount: float = Field(..., description="Transaction amount")
    V1:  float;  V2:  float;  V3:  float;  V4:  float
    V5:  float;  V6:  float;  V7:  float;  V8:  float
    V9:  float;  V10: float;  V11: float;  V12: float
    V13: float;  V14: float;  V15: float;  V16: float
    V17: float;  V18: float;  V19: float;  V20: float
    V21: float;  V22: float;  V23: float;  V24: float
    V25: float;  V26: float;  V27: float;  V28: float


class PredictionResponse(BaseModel):
    fraud_probability: float
    is_fraud:          bool
    threshold:         float
    model:             str
    top_shap_drivers:  list[dict]


class BatchRequest(BaseModel):
    transactions: list[Transaction]


class BatchResponse(BaseModel):
    predictions: list[PredictionResponse]


# ── Helpers ────────────────────────────────────────────────────────────────

def _to_array(txn: Transaction) -> np.ndarray:
    feature_names  = _state["feature_names"]
    row            = np.array([[getattr(txn, f) for f in feature_names]])
    scaler_payload = _state["scaler"]
    row[:, scaler_payload["scale_idx"]] = scaler_payload["scaler"].transform(
        row[:, scaler_payload["scale_idx"]]
    )
    return row


def _shap_drivers(row: np.ndarray, top_n: int = 5) -> list[dict]:
    explainer     = _state["explainer"]
    feature_names = _state["feature_names"]
    shap_vals     = explainer.shap_values(row)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]
    pairs = sorted(
        zip(feature_names, shap_vals[0].tolist()),
        key=lambda x: abs(x[1]),
        reverse=True,
    )
    return [{"feature": f, "shap_value": round(v, 6)} for f, v in pairs[:top_n]]


def _score(txn: Transaction) -> PredictionResponse:
    row       = _to_array(txn)
    proba     = float(_state["model"].predict_proba(row)[0, 1])
    is_fraud  = proba >= _state["threshold"]
    drivers   = _shap_drivers(row)
    return PredictionResponse(
        fraud_probability = round(proba, 6),
        is_fraud          = is_fraud,
        threshold         = _state["threshold"],
        model             = _state["model_name"],
        top_shap_drivers  = drivers,
    )


# ── Routes ─────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok", "model": _state.get("model_name", "not_loaded")}


@app.get("/model/info")
def model_info():
    return {
        "model":     _state.get("model_name"),
        "threshold": _state.get("threshold"),
        "features":  _state.get("feature_names"),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(txn: Transaction):
    try:
        return _score(txn)
    except Exception as e:
        log.exception("Prediction failed")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(req: BatchRequest):
    try:
        return BatchResponse(predictions=[_score(t) for t in req.transactions])
    except Exception as e:
        log.exception("Batch prediction failed")
        raise HTTPException(status_code=500, detail=str(e))