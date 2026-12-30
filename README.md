# Used Car Price Prediction 🚗

An end-to-end supervised machine learning project that estimates the selling price of pre-owned cars in India using a **Random Forest Regressor**.

## Project overview

The used-car market is fragmented and prices vary with brand, model, age, kilometres driven and mechanical specifications. This project builds a data-driven benchmark to estimate a car's expected listing price.

- **Task:** Supervised learning — regression
- **Target:** `selling_price` (INR)
- **Algorithm:** `RandomForestRegressor`
- **Interface:** Streamlit web application
- **Training dataset:** 15,411 records, 14 columns (as reported in the source notebook)

## Dataset features

| Feature | Description |
|---|---|
| `car_name` | Full car name |
| `brand` | Manufacturer |
| `model` | Model name |
| `vehicle_age` | Vehicle age in years |
| `km_driven` | Total distance driven in kilometres |
| `seller_type` | Individual, Dealer or Trustmark Dealer |
| `fuel_type` | Fuel category |
| `transmission_type` | Manual or Automatic |
| `mileage` | Fuel efficiency (km/l) |
| `engine` | Engine capacity (cc) |
| `max_power` | Maximum power (bhp) |
| `seats` | Number of seats |
| `selling_price` | Target price in INR |

The notebook reports 15,411 rows and no missing values in the supplied dataset snapshot. The redundant `Unnamed: 0` and `car_name` columns were removed before model training.

## Workflow

1. Load libraries and dataset.
2. Inspect data types, summary statistics, missing values and distributions.
3. Perform EDA on categorical and numerical variables.
4. Split the data into training and testing sets (80:20, `random_state=42`).
5. Target-encode `brand` and `model` using training data only.
6. One-hot encode `seller_type`, `fuel_type` and `transmission_type`.
7. Standardize numerical features using a scaler fitted on training data.
8. Compare baseline regressors.
9. Tune Random Forest hyperparameters with `RandomizedSearchCV` (50 candidates, 5-fold CV, R² scoring).
10. Evaluate the selected model and inspect feature importance / SHAP explanations.
11. Use the saved preprocessing artifacts and model for inference.

## Model results

Reported results from the supplied notebook:

| Metric | Result |
|---|---:|
| Training R² | 0.9793 |
| Test R² | **0.9498** |
| Training RMSE | ₹129,454.13 |
| Test RMSE | ₹194,340.39 |

The notebook's baseline comparison reported a test R² of approximately 0.947 for the Random Forest, outperforming the listed linear, KNN and single Decision Tree baselines. The final tuned model achieved the test R² shown above.

**Important:** These are results reported by the supplied notebook, not a fresh independent benchmark. The exact MAE for the final tuned model was not present in the extracted final evaluation output.

## Best Random Forest parameters

```python
{
    "n_estimators": 500,
    "min_samples_split": 2,
    "max_features": 7,
    "max_depth": 15,
    "random_state": 42
}
```

## Repository structure

```text
used-car-price-prediction/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── src/
│   └── predict.py
├── models/
│   ├── car_price_model.joblib
│   ├── scaler.joblib
│   ├── brand_mapping.joblib
│   ├── model_mapping.joblib
│   └── training_columns.joblib
├── data/
│   └── (place cardekho_imputated.csv here to retrain)
└── notebooks/
    └── (add your original EDA/training notebook here)
```

## Run locally

**1. Clone the repository**
```bash
git clone https://github.com/YOUR_USERNAME/used-car-price-prediction.git
cd used-car-price-prediction
```

**2. Create and activate a virtual environment**
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

**4. Launch the app**
```bash
streamlit run app.py
```

The app opens in your browser. Enter the vehicle details and click **Predict estimated price**.

## Inference example

```python
from src.predict import predict_car_price

sample_car = {
    "brand": "Maruti",
    "model": "Swift",
    "vehicle_age": 5,
    "km_driven": 40000,
    "mileage": 20.0,
    "engine": 1197,
    "max_power": 81.8,
    "seats": 5,
    "seller_type": "Individual",
    "fuel_type": "Petrol",
    "transmission_type": "Manual"
}

price = predict_car_price(sample_car)
print(f"Predicted Selling Price: ₹{price:,.2f}")
```

The supplied notebook reports **₹437,930.43** for this sample input. Small differences can occur across software versions.

## Model explainability

- Random Forest feature importance was used to rank influential predictors.
- The supplied notebook identifies `model_encoded` and `max_power` as leading drivers, followed by features including `vehicle_age`, `km_driven` and `engine`.
- SHAP TreeExplainer was used for beeswarm, heatmap and waterfall explanations.

## Notes and limitations

- This model estimates prices from historical dataset patterns; it does not inspect physical condition, accident history, ownership count, service records, city-level demand or live market listings.
- Unknown brands/models are encoded using the mean of the corresponding training mapping.
- The original trained model was saved with scikit-learn 1.6.1. The requirements pin that version for compatibility with the serialized estimator.
- The original dataset is not included. Add `cardekho_imputated.csv` locally if you want to reproduce training.
- Model artifacts are included in this repository bundle. If you later replace them with a larger model, consider Git LFS or GitHub Releases.

## Author

**Sayan Hassan**  
GitHub: [@sayan_hassan111](https://github.com/sayan_hassan111)

## License

Add a license file before making this repository public. Confirm the dataset's redistribution terms before publishing the dataset itself.
