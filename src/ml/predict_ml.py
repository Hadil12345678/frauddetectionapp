import pandas as pd
import joblib
from pathlib import Path

FEATURES_PATH = Path("models/features.pkl")
features = joblib.load(FEATURES_PATH)

def predict_ml(data):
    ml_model, scaler_ml, _, _ = get_models()

    # 🔥 convertir en DataFrame
    df = pd.DataFrame([data])

    # 🔥 corriger automatiquement les features (très important)
    df = df.reindex(columns=features, fill_value=0)

    # scaling
    X_scaled = scaler_ml.transform(df)

    # prediction
    prob = ml_model.predict_proba(X_scaled)[0][1]

    return float(prob)