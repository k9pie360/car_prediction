
import streamlit as st
import pandas as pd
import joblib
import datetime

st.set_page_config(page_title="Car Price Predictor", layout="centered")
st.title("🚗 Car Price Prediction")
st.markdown("### Enter the following details to predict the car price")

# Load model and feature columns
@st.cache_resource
def load_model():
    model = joblib.load('car_price_model.pkl')
    feature_columns = joblib.load('feature_columns.pkl')
    return model, feature_columns

model, feature_columns = load_model()

# Input fields - exactly as you requested
col1, col2 = st.columns(2)

with col1:
    manufacturer = st.selectbox("Manufacturer", options=["LEXUS", "TOYOTA", "HONDA", "MERCEDES-BENZ", "BMW", "HYUNDAI", "FORD", "CHEVROLET", "NISSAN"])
    prod_year = st.number_input("Production Year (Prod_Year)", min_value=1990, max_value=2026, value=2018)

with col2:
    engine_volume = st.number_input("Engine Volume (liters)", min_value=0.5, max_value=8.0, value=2.0, step=0.1)

# Optional fields with sensible defaults
levy = st.number_input("Levy", min_value=0, value=500, step=50)
mileage = st.number_input("Mileage (km)", min_value=0, value=50000, step=1000)
cylinders = st.number_input("Cylinders", min_value=1, max_value=16, value=4)
airbags = st.number_input("Airbags", min_value=0, max_value=16, value=6)

if st.button("🔮 Predict Car Price", type="primary"):
    age = datetime.datetime.now().year - prod_year

    # Prepare input data
    input_num = pd.DataFrame({
        'Age': [age],
        'Engine volume': [engine_volume],
        'Levy': [levy],
        'Mileage': [mileage],
        'Cylinders': [cylinders],
        'Airbags': [airbags]
    })

    # Add Manufacturer as one-hot
    input_cat = pd.get_dummies(pd.DataFrame({'Manufacturer': [manufacturer]}), drop_first=True)

    # Combine and align columns exactly as during training
    input_full = pd.concat([input_num, input_cat], axis=1)
    input_full = input_full.reindex(columns=feature_columns, fill_value=0)

    # Make prediction
    predicted_price = model.predict(input_full)[0]

    st.success(f"**Predicted Price: ${predicted_price:,.0f}**")

    st.info(f"""
    **Input Summary**
    • Manufacturer: **{manufacturer}**
    • Production Year: **{prod_year}** (Age: {age} years)
    • Engine Volume: **{engine_volume} L**
    """)
