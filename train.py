"""Train the Random Forest model from cardekho_imputated.csv."""
from pathlib import Path
import argparse
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
DATA_PATH = ROOT / "data" / "cardekho_imputated.csv"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tune", action="store_true", help="Run 50-candidate, 5-fold RandomizedSearchCV.")
    args = parser.parse_args()

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Place cardekho_imputated.csv at: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    df = df.drop(columns=["car_name", "Unnamed: 0"], errors="ignore")
    X = df.drop(columns=["selling_price"])
    y = df["selling_price"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Fit target encodings on training data only to avoid test leakage.
    train_temp = X_train.copy()
    train_temp["selling_price"] = y_train
    brand_mapping = train_temp.groupby("brand")["selling_price"].mean()
    model_mapping = train_temp.groupby("model")["selling_price"].mean()
    brand_fallback = float(brand_mapping.mean())
    model_fallback = float(model_mapping.mean())

    for frame in (X_train, X_test):
        frame["brand_encoded"] = frame["brand"].map(brand_mapping).fillna(brand_fallback)
        frame["model_encoded"] = frame["model"].map(model_mapping).fillna(model_fallback)
        frame.drop(columns=["brand", "model"], inplace=True)

    low_cardinality = ["seller_type", "fuel_type", "transmission_type"]
    X_train = pd.get_dummies(X_train, columns=low_cardinality, drop_first=True, dtype=int)
    X_test = pd.get_dummies(X_test, columns=low_cardinality, drop_first=True, dtype=int)
    X_train, X_test = X_train.align(X_test, join="left", axis=1, fill_value=0)

    numeric_cols = ["vehicle_age", "km_driven", "mileage", "engine", "max_power", "seats"]
    scaler = StandardScaler()
    X_train[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
    X_test[numeric_cols] = scaler.transform(X_test[numeric_cols])

    params = dict(
        n_estimators=500, min_samples_split=2, max_features=7,
        max_depth=15, random_state=42, n_jobs=-1
    )
    if args.tune:
        search = RandomizedSearchCV(
            RandomForestRegressor(random_state=42, n_jobs=-1),
            {
                "max_depth": [5, 8, 10, 15, None],
                "max_features": ["sqrt", "log2", 5, 7, 8],
                "min_samples_split": [2, 8, 15, 20],
                "n_estimators": [100, 200, 500, 1000],
            },
            n_iter=50, cv=5, scoring="r2", n_jobs=-1, random_state=42, verbose=1
        )
        search.fit(X_train, y_train)
        params.update(search.best_params_)
        print("Best CV R²:", search.best_score_)

    model = RandomForestRegressor(**params)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    print(f"MAE:  ₹{mean_absolute_error(y_test, pred):,.2f}")
    print(f"RMSE: ₹{np.sqrt(mean_squared_error(y_test, pred)):,.2f}")
    print(f"R²:   {r2_score(y_test, pred):.4f}")

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_DIR / "car_price_model.joblib", compress=3)
    joblib.dump(scaler, MODEL_DIR / "scaler.joblib", compress=3)
    joblib.dump(brand_mapping, MODEL_DIR / "brand_mapping.joblib", compress=3)
    joblib.dump(model_mapping, MODEL_DIR / "model_mapping.joblib", compress=3)
    joblib.dump(X_train.columns.tolist(), MODEL_DIR / "training_columns.joblib", compress=3)
    print("Saved model and preprocessing artifacts to models/")

if __name__ == "__main__":
    main()
