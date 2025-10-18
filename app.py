import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load saved model and scaler
model = joblib.load("logistic_model.pkl")
scaler = joblib.load("scaler.pkl")

st.title("Credit Card Fraud Detection")
st.write("Enter transaction details below:")

# Input fields
features = [f"V{i}" for i in range(1, 29)]

col1, col2 = st.columns(2)
input_values = []

for i, col in enumerate(features, start=1):
    if i <= 14:
        val = col1.number_input(f"{col}", value=0.0, format="%.5f", key=col)
    else:
        val = col2.number_input(f"{col}", value=0.0, format="%.5f", key=col)
    input_values.append(val)

amount = st.number_input("Amount", value=100.00, format="%.2f")

 # --- Prediction ---
if st.button("Predict"):
    row = input_values + [amount]
    feature_names = features + ["Amount"]
    input_df = pd.DataFrame([row], columns=feature_names)

    # Scale the amount column
    input_df["Amount"] = scaler.transform(input_df[["Amount"]])


    # Predict
    prediction = model.predict(input_df)[0]
    proba = model.predict_proba(input_df)[0][1]


    st.write(f"**Fraud Probability:** {proba:.2%}")

    if prediction == 1:
        st.error("⚠️ Fraudulent Transaction Detected!")
    else:
        st.success("✅ Legitimate Transaction.")
