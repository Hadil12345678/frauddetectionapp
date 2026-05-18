from typing import Optional

from pydantic import BaseModel, Field


# ───────── ML INPUT ─────────
class TransactionInput(BaseModel):

    # Keep fields optional so missing keys never crash the API.
    # Values are validated if provided; missing ones are treated as 0/neutral.
    amount: Optional[float] = Field(default=None, gt=0, example=349.99)
    transaction_hour: Optional[int] = Field(default=None, ge=0, le=23, example=14)
    foreign_transaction: Optional[int] = Field(default=None, ge=0, le=1, example=0)
    location_mismatch: Optional[int] = Field(default=None, ge=0, le=1, example=1)
    device_trust_score: Optional[float] = Field(default=None, ge=0.0, le=1.0, example=0.35)
    velocity_last_24h: Optional[int] = Field(default=None, ge=0, example=5)
    cardholder_age: Optional[int] = Field(default=None, ge=18, le=100, example=34)
    merchant_category: Optional[str] = Field(
        default=None,
        description="Optional category used for one-hot encoding if model supports it",
        example="grocery",
    )

    class Config:
        json_schema_extra = {
            "example": {
                "amount": 849.99,
                "transaction_hour": 2,
                "foreign_transaction": 1,
                "location_mismatch": 1,
                "device_trust_score": 0.12,
                "velocity_last_24h": 6,
                "cardholder_age": 29,
            }
        }


# ───────── ML OUTPUT ─────────
class PredictionResponse(BaseModel):

    fraud: bool
    probability: float
    threshold_used: float
    risk_level: str

    class Config:
        json_schema_extra = {
            "example": {
                "fraud": True,
                "probability": 0.8732,
                "threshold_used": 0.3145,
                "risk_level": "CRITICAL",
            }
        }


# ───────── DL INPUT ─────────
class DLInput(BaseModel):
    image_path: str = Field(
        ...,
        description="Path to invoice/receipt image",
        example="data/test/invoice1.jpg"
    )


class FusionInput(BaseModel):
    transaction: TransactionInput
    image_path: str = Field(
        ...,
        description="Path to invoice/receipt image",
        example="data/test/invoice1.jpg",
    )
    alpha: float = Field(
        0.6,
        ge=0.0,
        le=1.0,
        description="Fusion weight: alpha*ML + (1-alpha)*DL",
        example=0.6,
    )


class FusionResponse(BaseModel):
    fraud: bool
    final_score: float
    ml_score: float
    dl_score: float
    alpha: float
    risk_level: str


# ───────── DL OUTPUT ─────────
class DLResponse(BaseModel):
    fraud: bool
    score: float
    model: str = "DL"

    class Config:
        json_schema_extra = {
            "example": {
                "fraud": True,
                "score": 0.82,
                "model": "DL"
            }
        }