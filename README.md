# Fraud Detection App (ML + DL + Fusion)

This project exposes a **FastAPI** backend that supports:

- **GET `/`** health check
- **POST `/predict`**: Machine Learning (ML) only
- **POST `/fusion`**: Fusion of ML + Deep Learning (DL)

## Project structure

```
fraud-detection-app/
├── backend/
│   ├── main.py
│   ├── model_loader.py
│   ├── schema.py
├── models/
│   ├── model.pkl
│   ├── scaler_ml.pkl
│   ├── features.pkl
│   ├── dl_model.keras              (optional; or "Dropout Neural Network.keras")
│   ├── scaler_dl.pkl               (optional)
├── src/
│   └── dl/
│       └── predict_dl.py
├── data/
│   └── raw/
│       └── creditcard.csv
├── run.py
├── requirements.txt
└── README.md
```

## Setup

Create/activate a virtualenv, then install deps:

```bash
pip install -r requirements.txt
```

### Important (Windows / multiple Pythons)

If `py` points to a Python version that doesn't support TensorFlow (common on Windows),
run everything using the project virtualenv Python:

```powershell
.\venv\Scripts\python.exe --version
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe run.py
```

## Generate ML artifacts (first time only)

This repo includes a training script that generates the required ML files:

- `models/model.pkl`
- `models/scaler_ml.pkl`
- `models/features.pkl`

Run:

```bash
py src/ml/train.py
```

## Run the backend

```bash
py run.py
```

If you’re on Windows, prefer:

```powershell
.\venv\Scripts\python.exe run.py
```

Open docs:

- Swagger UI: `http://127.0.0.1:8000/docs`

## Run the Streamlit UI

The Streamlit entrypoint is `streamlit_app.py` (not `app.py`).

```bash
streamlit run streamlit_app.py
```

If your backend is running on a different port (e.g. 8001), set:

```powershell
$env:FRAUD_API_URL = "http://127.0.0.1:8001"
streamlit run streamlit_app.py
```

## Example requests

### ML only

`POST /predict`

```json
{
  "amount": 849.99,
  "transaction_hour": 2,
  "foreign_transaction": 1,
  "location_mismatch": 1,
  "device_trust_score": 0.12,
  "velocity_last_24h": 6,
  "cardholder_age": 29,
  "merchant_category": "grocery"
}
```

### Fusion (ML + DL)

`POST /fusion`

```json
{
  "transaction": {
    "amount": 849.99,
    "transaction_hour": 2,
    "foreign_transaction": 1,
    "location_mismatch": 1,
    "device_trust_score": 0.12,
    "velocity_last_24h": 6,
    "cardholder_age": 29
  },
  "image_path": "data/test/invoice1.jpg",
  "alpha": 0.6
}
```

## Troubleshooting

### 1) Port 8000 already used (WinError 10048)

Stop the process that is listening on 8000, or run uvicorn on another port.

### 2) 503 "Model artifacts not found"

Make sure `models/` contains:

- `model.pkl`
- `scaler_ml.pkl`
- `features.pkl`

Generate them with:

```bash
py src/ml/train.py
```

### 3) 503 "DL model not available"

Place your DL model at one of:

- `models/dl_model.keras`
- `models/Dropout Neural Network.keras`

Also ensure TensorFlow is installed:

```bash
pip install tensorflow
```

