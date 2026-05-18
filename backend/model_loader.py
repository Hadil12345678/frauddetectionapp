import joblib
import pandas as pd
from pathlib import Path
import os
from typing import Optional, Tuple, Any

# ───────── PATHS ─────────
_BACKEND_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _BACKEND_DIR.parent

_ENV_MODEL_DIR = os.getenv("FRAUD_MODEL_DIR")
_MODEL_DIR_CANDIDATES = [
    Path(_ENV_MODEL_DIR).expanduser().resolve() if _ENV_MODEL_DIR else None,
    _PROJECT_ROOT / "models",
    _BACKEND_DIR / "models",
]

_REQUIRED_FILES = ("model.pkl", "scaler_ml.pkl", "features.pkl")


def _resolve_model_dir() -> Path:
    candidates = [c for c in _MODEL_DIR_CANDIDATES if c is not None]
    for d in candidates:
        if all((d / name).exists() for name in _REQUIRED_FILES):
            return d

    tried = "\n".join(f"- {str(d)}" for d in candidates)
    missing = ", ".join(_REQUIRED_FILES)
    raise FileNotFoundError(
        "Model artifacts not found. Expected these files: "
        f"{missing}\nSearched directories:\n{tried}\n\n"
        "Fix: create a 'models' folder (recommended at project root) and place the files there, "
        "or set the environment variable FRAUD_MODEL_DIR to the folder that contains them."
    )

# ───────── GLOBALS ─────────
ml_model = None
scaler_ml = None
features = None
dl_model = None
dl_scaler = None
dl_model_path: Optional[Path] = None

# ───────── LOAD ─────────
def load_models():
    global ml_model, scaler_ml, features, dl_model, dl_scaler, dl_model_path

    model_dir = _resolve_model_dir()

    ml_model = joblib.load(model_dir / "model.pkl")
    scaler_ml = joblib.load(model_dir / "scaler_ml.pkl")
    features = joblib.load(model_dir / "features.pkl")

    # DL is optional; load if present.
    try:
        from tensorflow import keras  # lazy import to avoid slow startup if unused

        candidates = [
            model_dir / "dl_model.keras",
            model_dir / "Dropout Neural Network.keras",
        ]
        dl_model_path = next((p for p in candidates if p.exists()), None)
        if dl_model_path is not None:
            dl_model = keras.models.load_model(dl_model_path)

        dl_scaler_path = model_dir / "scaler_dl.pkl"
        if dl_scaler_path.exists():
            dl_scaler = joblib.load(dl_scaler_path)
    except Exception:
        # Keep ML usable even if TF/DL isn't configured.
        dl_model = None
        dl_scaler = None
        dl_model_path = None

    print("ML model loaded")

# ───────── GET MODELS ─────────
def get_models():
    global ml_model, scaler_ml, features, dl_model, dl_scaler, dl_model_path

    if ml_model is None or scaler_ml is None or features is None:
        load_models()

    return ml_model, scaler_ml, features, dl_model, dl_scaler, dl_model_path

# ───────── ML PREDICT ─────────
def predict_ml(data):
    ml_model, scaler_ml, features, _, _, _ = get_models()

    # 🔥 convertir en DataFrame
    payload = dict(data or {})

    # If merchant_category is provided, map to one-hot column if present in features.
    merchant_category = payload.pop("merchant_category", None)
    if merchant_category:
        one_hot_col = f"merchant_category_{merchant_category}"
        payload[one_hot_col] = 1

    df = pd.DataFrame([payload])

    # 🔥 corriger automatiquement les features (clé du problème)
    df = df.reindex(columns=features, fill_value=0)

    # scaling
    X_scaled = scaler_ml.transform(df)

    # prediction
    prob = ml_model.predict_proba(X_scaled)[0][1]

    return float(prob)


def get_dl_bundle() -> Tuple[Any, Any, Optional[Path]]:
    """
    Returns (dl_model, dl_scaler, dl_model_path). Raises FileNotFoundError if DL is unavailable.
    """
    _, _, _, dl_model, dl_scaler, dl_model_path = get_models()
    if dl_model is None:
        raise FileNotFoundError(
            "DL model not available. Expected one of: "
            "'models/dl_model.keras' or 'models/Dropout Neural Network.keras'. "
            "Also ensure TensorFlow is installed."
        )
    return dl_model, dl_scaler, dl_model_path