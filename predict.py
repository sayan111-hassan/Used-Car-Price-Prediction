"""Inference utilities for the trained Used Car Price Prediction model."""
from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"

model = joblib.load(MODEL_DIR / "car_price_model.joblib")
scaler = joblib.load(MODEL_DIR / "scaler.joblib")
brand_mapping = joblib.load(MODEL_DIR / "brand_mapping.joblib")
model_mapping = joblib.load(MODEL_DIR / "model_mapping.joblib")
training_columns = joblib.load(MODEL_DIR / "training_columns.joblib")

NUMERIC_COLUMNS = [
    "vehicle_age", "km_driven", "mileage", "engine", "max_power", "seats"
]
CATEGORICAL_COLUMNS = [
    "seller_type", "fuel_type", "transmission_type"
]

def predict_car_price(input_data: dict) -> float:
    """Predict a car's selling price in INR from raw vehicle attributes."""
    required = {
        "brand", "model", "vehicle_age", "km_driven", "mileage",
        "engine", "max_power", "seats", "seller_type", "fuel_type",
        "transmission_type"
    }
    missing = required.difference(input_data)
    if missing:
        raise ValueError(f"Missing required fields: {', '.join(sorted(missing))}")

    row = pd.DataFrame([{key: input_data[key] for key in required}])
    for col in NUMERIC_COLUMNS:
        row[col] = pd.to_numeric(row[col], errors="raise")

    # Target encodings were learned from the training split only.
    row["brand_encoded"] = row["brand"].map(brand_mapping)
    row["model_encoded"] = row["model"].map(model_mapping)
    row["brand_encoded"] = row["brand_encoded"].fillna(float(brand_mapping.mean()))
    row["model_encoded"] = row["model_encoded"].fillna(float(model_mapping.mean()))
    row = row.drop(columns=["brand", "model"])

    row = pd.get_dummies(
        row, columns=CATEGORICAL_COLUMNS, dtype=int
    )
    row = row.reindex(columns=training_columns, fill_value=0)
    row[NUMERIC_COLUMNS] = scaler.transform(row[NUMERIC_COLUMNS])

    prediction = float(model.predict(row)[0])
    return max(0.0, prediction)

def available_brands():
    return sorted(brand_mapping.index.astype(str).tolist())

def available_models():
    return sorted(model_mapping.index.astype(str).tolist())
