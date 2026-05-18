import asyncio
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from .schema import (
    TransactionInput,
    PredictionResponse,
    FusionInput,
    FusionResponse,
)
from .model_loader import predict_ml
from src.dl.predict_dl import predict_dl_score

# ───────── APP ─────────
app = FastAPI(title="Fraud Detection API")

# ───────── CORS ─────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ───────── HEALTH ─────────
@app.get("/")
def health():
    return {"status": "ok"}

# ───────── ML ONLY ─────────
@app.post("/predict", response_model=PredictionResponse)
async def predict(transaction: TransactionInput):
    try:
        data = transaction.model_dump(exclude_none=True)

        ml_prob = await asyncio.to_thread(predict_ml, data)

        return {
            "fraud": ml_prob > 0.5,
            "probability": ml_prob,
            "threshold_used": 0.5,
            "risk_level": "HIGH" if ml_prob > 0.5 else "LOW"
        }

    except Exception as e:
        if isinstance(e, FileNotFoundError):
            # Service isn't usable until model artifacts exist
            raise HTTPException(status_code=503, detail=str(e))
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict-dl")
async def predict_dl(path: str):
    """
    DL-only endpoint for Streamlit UI.
    Returns: { fraud: bool, score: float, model: "DL" }
    """
    try:
        dl_score = await asyncio.to_thread(predict_dl_score, path)
        return {
            "fraud": dl_score > 0.5,
            "score": float(dl_score),
            "model": "DL",
        }
    except Exception as e:
        if isinstance(e, FileNotFoundError):
            raise HTTPException(status_code=503, detail=str(e))
        raise HTTPException(status_code=500, detail=str(e))

def _risk_level(score: float) -> str:
    if score < 0.25:
        return "LOW"
    if score < 0.50:
        return "MEDIUM"
    if score < 0.75:
        return "HIGH"
    return "CRITICAL"


# ───────── FUSION (ML + DL) ─────────
@app.post("/fusion", response_model=FusionResponse)
async def fusion(payload: FusionInput):
    try:
        tx = payload.transaction.model_dump(exclude_none=True)

        ml_prob = await asyncio.to_thread(predict_ml, tx)
        dl_score = await asyncio.to_thread(predict_dl_score, payload.image_path)

        alpha = float(payload.alpha)
        final_score = alpha * ml_prob + (1.0 - alpha) * dl_score

        return {
            "fraud": final_score > 0.5,
            "final_score": float(final_score),
            "ml_score": float(ml_prob),
            "dl_score": float(dl_score),
            "alpha": alpha,
            "risk_level": _risk_level(float(final_score)),
        }
    except Exception as e:
        if isinstance(e, FileNotFoundError):
            raise HTTPException(status_code=503, detail=str(e))
        raise HTTPException(status_code=500, detail=str(e))