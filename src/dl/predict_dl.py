from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple, Any

import numpy as np
from PIL import Image
import joblib


_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_MODELS_DIR = _PROJECT_ROOT / "models"

_DL_MODEL_CANDIDATES = (
    _MODELS_DIR / "dl_model.keras",
    _MODELS_DIR / "Dropout Neural Network.keras",
)


def _load_dl_bundle() -> Tuple[Any, Optional[Any], Path]:
    """
    Loads and returns (keras_model, optional_scaler, model_path).
    Raises FileNotFoundError with actionable message if missing.
    """
    try:
        from tensorflow import keras  # local import so ML-only users can run without TF
    except Exception as e:  # pragma: no cover
        raise FileNotFoundError(
            "TensorFlow is required for DL inference. Install it via requirements.txt. "
            f"Import error: {e}"
        )

    model_path = next((p for p in _DL_MODEL_CANDIDATES if p.exists()), None)
    if model_path is None:
        raise FileNotFoundError(
            "DL model file not found. Expected one of:\n"
            f"- {str(_MODELS_DIR / 'dl_model.keras')}\n"
            f"- {str(_MODELS_DIR / 'Dropout Neural Network.keras')}"
        )

    model = keras.models.load_model(model_path)

    scaler_path = _MODELS_DIR / "scaler_dl.pkl"
    scaler = joblib.load(scaler_path) if scaler_path.exists() else None

    return model, scaler, model_path


def _infer_target_size(model: Any) -> Tuple[int, int]:
    """
    Tries to infer (width, height) from Keras input shape.
    Falls back to 224x224.
    """
    try:
        shape = model.input_shape
        # common cases: (None, H, W, C) or [(None, H, W, C), ...]
        if isinstance(shape, list):
            shape = shape[0]
        if shape and len(shape) >= 4:
            h = int(shape[1]) if shape[1] else 224
            w = int(shape[2]) if shape[2] else 224
            return w, h
    except Exception:
        pass
    return 224, 224

def _model_expects_image(model: Any) -> bool:
    """
    True if model input looks like (None, H, W, C).
    """
    shape = getattr(model, "input_shape", None)
    if isinstance(shape, list):
        shape = shape[0]
    return bool(shape and isinstance(shape, tuple) and len(shape) >= 4)


def preprocess_image(image_path: str, model: Any) -> np.ndarray:
    """
    Builds an image tensor (1, H, W, C). Only used if the DL model expects an image input.
    """
    p = Path(image_path)
    if not p.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    w, h = _infer_target_size(model)
    img = Image.open(p).convert("RGB").resize((w, h))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = np.expand_dims(arr, axis=0)  # (1, H, W, C)
    return arr


def extract_tabular_features_from_invoice(image_path: str) -> np.ndarray:
    """
    Extracts a minimal, stable 3-value feature vector from an invoice image.
    This is compatible with tabular DL models that expect input shape (None, 3).
    """
    # Preferred path: OCR -> regex info (if Tesseract is installed).
    try:
        from src.dl.ocr import extract_text
        from src.dl.extract import extract_info

        text = extract_text(image_path)
        info = extract_info(text)

        total = float(info.get("total", 0.0) or 0.0)
        text_len = float(len(text))
        num_lines = float(max(1, len([ln for ln in text.splitlines() if ln.strip()])))

        return np.array([[total, text_len, num_lines]], dtype=np.float32)
    except Exception:
        # Fallback: robust image statistics (no external OCR dependency).
        p = Path(image_path)
        if not p.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        img = Image.open(p).convert("L").resize((224, 224))
        arr = np.asarray(img, dtype=np.float32) / 255.0
        mean = float(arr.mean())
        std = float(arr.std())
        energy = float((arr * arr).mean())
        return np.array([[mean, std, energy]], dtype=np.float32)

def extract_features(preprocessed: np.ndarray, model: Any) -> np.ndarray:
    """
    Minimal implementation:
    - If model outputs a single probability, return it.
    - If model outputs a vector, return it (caller will reduce).
    """
    preds = model.predict(preprocessed, verbose=0)
    return np.asarray(preds)


def _reduce_to_score(preds: np.ndarray) -> float:
    """
    Convert arbitrary model output into a single fraud score in [0, 1].
    """
    x = np.asarray(preds).reshape((preds.shape[0], -1))
    row = x[0]

    if row.size == 1:
        score = float(row[0])
    else:
        # Heuristic: if looks like probabilities, take max; else squash mean.
        if np.all((row >= 0.0) & (row <= 1.0)) and np.isclose(row.sum(), 1.0, atol=1e-2):
            score = float(row.max())
        else:
            score = float(1.0 / (1.0 + np.exp(-row.mean())))

    # clamp
    return float(min(1.0, max(0.0, score)))


def predict_dl_score(image_path: str) -> float:
    """
    Returns a DL fraud score in [0, 1].
    """
    model, scaler, _ = _load_dl_bundle()
    if _model_expects_image(model):
        x = preprocess_image(image_path, model)
        preds = extract_features(x, model)
        return _reduce_to_score(np.asarray(preds))

    # Tabular model: expect (None, 3) by default in this repo
    x = extract_tabular_features_from_invoice(image_path)
    if scaler is not None:
        try:
            x = scaler.transform(x)
        except Exception:
            pass
    preds = model.predict(x, verbose=0)
    return _reduce_to_score(np.asarray(preds))