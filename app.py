import streamlit as st
from src.predict import predict_car_price, available_brands, available_models

st.set_page_config(
    page_title="Used Car Price Predictor",
    page_icon="🚗",
    layout="wide"
)

st.title("🚗 Used Car Price Prediction")
st.caption("Estimate a pre-owned car's listing price in India using a Random Forest Regressor.")
st.info("This is an ML-based estimate, not a certified valuation. Actual prices depend on condition, location, service history and market demand.")

with st.form("car_details"):
    left, right = st.columns(2)
    with left:
        st.subheader("Vehicle details")
        brand_options = available_brands()
        brand = st.selectbox("Brand", brand_options, index=brand_options.index("Maruti") if "Maruti" in brand_options else 0)
        model_options = available_models()
        model_name = st.selectbox("Model", model_options, index=model_options.index("Swift") if "Swift" in model_options else 0)
        vehicle_age = st.number_input("Vehicle age (years)", min_value=0, max_value=40, value=5)
        km_driven = st.number_input("Kilometres driven (km)", min_value=0, max_value=1000000, value=40000, step=1000)
        seats = st.number_input("Number of seats", min_value=2, max_value=10, value=5)
    with right:
        st.subheader("Mechanical specifications")
        mileage = st.number_input("Mileage (km/l)", min_value=1.0, max_value=60.0, value=20.0, step=0.1)
        engine = st.number_input("Engine capacity (cc)", min_value=500, max_value=7000, value=1197, step=1)
        max_power = st.number_input("Maximum power (bhp)", min_value=20.0, max_value=700.0, value=81.8, step=0.1)
        seller_type = st.selectbox("Seller type", ["Individual", "Dealer", "Trustmark Dealer"])
        fuel_type = st.selectbox("Fuel type", ["Petrol", "Diesel", "CNG", "LPG", "Electric"])
        transmission_type = st.selectbox("Transmission", ["Manual", "Automatic"])

    submitted = st.form_submit_button("Predict estimated price", type="primary", use_container_width=True)

if submitted:
    details = {
        "brand": brand, "model": model_name, "vehicle_age": vehicle_age,
        "km_driven": km_driven, "mileage": mileage, "engine": engine,
        "max_power": max_power, "seats": seats, "seller_type": seller_type,
        "fuel_type": fuel_type, "transmission_type": transmission_type
    }
    try:
        estimate = predict_car_price(details)
        st.success("Prediction generated")
        st.metric("Estimated selling price", f"₹{estimate:,.0f}")
        st.caption("Treat this as an indicative benchmark. Inspect the vehicle and compare local listings before deciding a price.")
    except Exception as exc:
        st.error(f"Could not generate prediction: {exc}")

st.divider()
st.caption("Model: RandomForestRegressor · 500 trees · max_depth=15 · random_state=42")
