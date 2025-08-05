import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os # Import the os module

# Load saved model and scaler
# We need to specify the path to the models folder
model_path = os.path.join("models", "logistic_model.pkl")
scaler_path = os.path.join("models", "scaler.pkl")

# Use these new paths to load the files
try:
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    st.success("Model and scaler loaded successfully!")
except FileNotFoundError as e:
    st.error(f"Error loading model files: {e}")
    st.stop()


st.title(" Credit Card Fraud Detection")
st.write("Upload transaction details to check for fraud.")

# Input fields
amount = st.number_input("Transaction Amount", min_value=0.0)
features = [st.number_input(f"V{i}", format="%.5f") for i in range(1, 29)]

if st.button("Predict"):
    # Reshape the input data to match the model's expected input
    # The order of features should be V1-V28, followed by Amount
    input_data = np.array(features + [amount]).reshape(1, -1)

    # Scale the Amount feature using the pre-trained scaler
    # The scaler was trained on a single column, so we need to pass a 2D array
    # We are scaling the last column (index -1)
    input_data[:, -1] = scaler.transform(input_data[:, -1].reshape(-1, 1)).flatten()
    
    # Make a prediction
    prediction = model.predict(input_data)[0]

    if prediction == 1:
        st.error("️ Fraudulent Transaction Detected!")
    else:
        st.success(" Normal Transaction")

