from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Dict, Any
import pandas as pd
import numpy as np
import joblib, json
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL_PATH = HERE / "house_price_model.pkl"
PREPROC_PATH = HERE / "preprocessor.pkl"
COLS_PATH = HERE / "feature_columns.json"

model = joblib.load(MODEL_PATH)
preprocessor = joblib.load(PREPROC_PATH)
feature_columns = json.loads(COLS_PATH.read_text())

try:
    num_cols = list(preprocessor.transformers_[0][2])  
    cat_cols = list(preprocessor.transformers_[1][2])  
except Exception:
    num_cols = []
    cat_cols = feature_columns  

app = FastAPI(title="House Price Prediction API", version="1.0")

class HouseFeatures(BaseModel):
    features: Dict[str, Any]

@app.post("/predict")
def predict_price(payload: HouseFeatures):
    try:
        df = pd.DataFrame([payload.features])

        df = df.reindex(columns=feature_columns)

        if num_cols:
            for c in num_cols:
                if c in df.columns:
                    df[c] = pd.to_numeric(df[c], errors="coerce")
        if cat_cols:
            for c in cat_cols:
                if c in df.columns:
                    df[c] = df[c].astype("string").astype("object")

        X_trans = preprocessor.transform(df)
        y_hat = model.predict(X_trans)
        return {"predicted_price": float(y_hat[0])}

    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Inference error: {e}. "
                   f"Tip: ensure numeric fields are numbers (not strings) and keys match training features."
        )

@app.get("/expected_features")
def expected_features():
    return {
        "count": len(feature_columns),
        "numeric": num_cols,
        "categorical": cat_cols
    }