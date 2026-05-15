# -*- coding: utf-8 -*-
"""
Customer Churn Prediction - Streamlit Deployment
"""

import pandas as pd
import streamlit as st
import joblib

# -------------------------------------------------
# Page Configuration
# -------------------------------------------------
st.set_page_config(
    page_title="Customer Churn Prediction",
    layout="centered"
)

st.title("📉 Customer Churn Prediction App")
st.write("Predict whether a customer will churn using a trained ML model.")

# -------------------------------------------------
# Load Trained Model
# -------------------------------------------------
@st.cache_resource
def load_model():
    return joblib.load("svm_churn_pipeline.pkl")

model = load_model()

# -------------------------------------------------
# Sidebar - User Inputs
# -------------------------------------------------
st.sidebar.header("Enter Customer Details")

def user_input_features():
    # ⚠️ Required by pipeline
    CustomerId = 15600000  

    CreditScore = st.sidebar.number_input("Credit Score", 300, 900, 650)
    Age = st.sidebar.number_input("Age", 18, 100, 35)
    Tenure = st.sidebar.number_input("Tenure (Years)", 0, 10, 3)
    Balance = st.sidebar.number_input("Balance", 0.0, 300000.0, 50000.0)
    NumOfProducts = st.sidebar.selectbox("Number of Products", [1, 2, 3, 4])
    HasCrCard = st.sidebar.selectbox("Has Credit Card", [0, 1])
    IsActiveMember = st.sidebar.selectbox("Is Active Member", [0, 1])
    EstimatedSalary = st.sidebar.number_input("Estimated Salary", 0.0, 200000.0, 60000.0)

    Geography = st.sidebar.selectbox("Geography", ["France", "Germany", "Spain"])
    Gender = st.sidebar.selectbox("Gender", ["Male", "Female"])

    data = {
        "CustomerId": CustomerId,        # REQUIRED
        "CreditScore": CreditScore,
        "Age": Age,
        "Tenure": Tenure,
        "Balance": Balance,
        "NumOfProducts": NumOfProducts,
        "HasCrCard": HasCrCard,
        "IsActiveMember": IsActiveMember,
        "EstimatedSalary": EstimatedSalary,
        "Geography": Geography,
        "Gender": Gender
    }

    return pd.DataFrame(data, index=[0])

# -------------------------------------------------
# Display User Input
# -------------------------------------------------
input_df = user_input_features()

st.subheader("📌 Customer Input Data")
st.write(input_df)

# -------------------------------------------------
# Prediction
# -------------------------------------------------
prediction = model.predict(input_df)
prediction_proba = model.predict_proba(input_df)

# -------------------------------------------------
# Output Results
# -------------------------------------------------
st.subheader("🔍 Prediction Result")

if prediction[0] == 1:
    st.error("⚠️ Customer is likely to CHURN")
else:
    st.success("✅ Customer is NOT likely to churn")

st.subheader("📊 Prediction Probability")
st.write({
    "Not Churn": prediction_proba[0][0],
    "Churn": prediction_proba[0][1]
})
