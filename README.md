# Real-Time Credit Card Fraud Detection

A production-grade fraud detection system built on the **ULB Credit Card Fraud** dataset. Trains XGBoost and LightGBM models with SMOTE oversampling and custom threshold tuning, serves real-time predictions via a FastAPI REST API with per-prediction SHAP explanations, and packages everything in Docker.

---

## Demo

![SHAP Summary](models/artifacts/shap_summary.png)

---

## Features

- **SMOTE oversampling** — handles extreme class imbalance (0.17% fraud rate) by generating synthetic fraud samples on the training set only
- **Dual model training** — XGBoost and LightGBM trained in parallel, best selected by F1(fraud)
- **Threshold tuning** — grid search on validation set to find optimal decision threshold (not default 0.5)
- **SHAP explainability** — every prediction returns top 5 decision drivers showing why the model flagged a transaction
- **FastAPI REST API** — `/predict`, `/predict/batch`, `/health`, `/model/info` with auto-generated Swagger UI
- **Docker** — multi-stage build for lean production image with healthcheck

---

## Project Structure

```
fraud_detection/
├── data/raw/creditcard.csv         ← download from Kaggle
├── models/                         ← auto-created by train.py
│   ├── best_model.joblib
│   ├── best_threshold.json
│   ├── scaler.joblib
│   ├── shap_explainer.joblib
│   └── artifacts/
│       ├── metrics_summary.json
│       └── shap_summary.png
├── src/
│   ├── config.py
│   ├── features/preprocess.py      # load → split → scale → SMOTE
│   ├── models/train.py             # train, tune threshold, save artifacts
│   └── api/app.py                  # FastAPI scoring endpoints
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

---

## Quickstart

### 1. Clone and install

```bash
git clone https://github.com/ankitrawat448/fraud_detection.git
cd fraud_detection

uv venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

uv add pandas numpy scikit-learn xgboost lightgbm imbalanced-learn shap fastapi "uvicorn[standard]" python-multipart joblib matplotlib
```

### 2. Download dataset

Download `creditcard.csv` from [Kaggle — ULB Credit Card Fraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place at `data/raw/creditcard.csv`

### 3. Train

```bash
python -m src.models.train
```

### 4. Run API

```bash
uvicorn src.api.app:app --reload --port 8000
```

Open **http://localhost:8000/docs** for interactive Swagger UI.

### 5. Docker

```bash
docker-compose up --build
```

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Liveness probe |
| GET | `/model/info` | Model name, threshold, feature list |
| POST | `/predict` | Single transaction → fraud score + SHAP |
| POST | `/predict/batch` | List of transactions → list of scores |

### Sample request

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"Time": 406, "Amount": 2.69, "V1": -2.3, "V2": 1.7, "V3": -2.3, "V4": 0.8, "V5": -0.6, "V6": -1.2, "V7": -2.0, "V8": 0.2, "V9": -0.7, "V10": -1.6, "V11": 2.0, "V12": -2.5, "V13": -0.1, "V14": -2.8, "V15": 0.1, "V16": -1.0, "V17": -2.2, "V18": -1.0, "V19": 0.4, "V20": 0.3, "V21": 0.5, "V22": -0.2, "V23": 0.0, "V24": 0.3, "V25": 0.5, "V26": 0.1, "V27": 0.2, "V28": 0.1}'
```

### Sample response

```json
{
  "fraud_probability": 0.603277,
  "is_fraud": false,
  "threshold": 0.9014,
  "model": "LightGBM",
  "top_shap_drivers": [
    {"feature": "V14", "shap_value": 3.987246},
    {"feature": "V12", "shap_value": 2.373238},
    {"feature": "Time", "shap_value": -2.238655},
    {"feature": "V17", "shap_value": 1.679350},
    {"feature": "V3",  "shap_value": 1.113674}
  ]
}
```

---

## How It Works

### 3-Layer Imbalance Handling

The dataset has only 0.17% fraud. Predicting everything as legit gives 99.83% accuracy but catches zero fraud.

| Layer | Technique | Where |
|---|---|---|
| 1 | SMOTE — synthetic fraud samples | Train set only |
| 2 | `scale_pos_weight` — upweights fraud in loss | Model training |
| 3 | Threshold tuning — grid search on val set | Post-training |

### Train / Val / Test Split

```
Full dataset  284,807
├── Test  20%  56,962   ← isolated first, touched once at final eval
├── Val   10%  28,481   ← threshold tuning only, never resampled
└── Train 70% 199,364   ← SMOTE applied here only
      └── After SMOTE: 218,920 rows  (fraud 0.17% → 9.09%)
```

### Threshold Tuning

Grid search across 200 points (0.01–0.99) on val set. Picks threshold that maximises F1(fraud). Tuned threshold landed at **0.90** — much higher than default 0.5 — meaning the model only flags transactions it is very confident about.

### SHAP Explanations

`shap.TreeExplainer` runs on every request. Positive value = pushes toward fraud, negative = pushes away. Mirrors regulatory explainability requirements for automated financial decisions.

---

## Model Performance

| Model | AUC-ROC | AUC-PR | F1(fraud) | Precision | Recall | Threshold |
|---|---|---|---|---|---|---|
| XGBoost | 0.9782 | 0.8439 | 0.8272 | 0.8495 | 0.8061 | 0.9555 |
| **LightGBM** ✓ | **0.9771** | **0.8677** | **0.8290** | **0.8421** | **0.8163** | **0.9014** |

AUC-PR is the primary selection metric — unlike AUC-ROC it is not inflated by the large number of true negatives in imbalanced datasets.

---

## Stack

| Component | Technology |
|---|---|
| Data processing | pandas, numpy |
| Imbalance handling | imbalanced-learn (SMOTE) |
| Models | XGBoost, LightGBM |
| Explainability | SHAP TreeExplainer |
| API | FastAPI + Uvicorn |
| Containerisation | Docker + docker-compose |

---

## Dataset

[ULB Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) — 284,807 transactions, 492 fraud (0.17%). Features V1–V28 are PCA-anonymised. Only Time and Amount are raw features.
