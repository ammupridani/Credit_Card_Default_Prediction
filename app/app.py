import streamlit as st
import pandas as pd
import joblib

model = joblib.load("model/credit_card_default_model.pkl")
scaler = joblib.load("model/credit_card_scaler.pkl")
feature_columns = joblib.load("model/feature_columns.pkl")

st.set_page_config(
    page_title="Credit Card Default Prediction",
    page_icon="💳",
    layout="centered"
)

st.title("💳 Credit Card Default Risk Prediction")
st.caption("Machine Learning based prediction system for assessing credit card default risk.")
st.write("Enter customer details to predict the risk of credit card default.")
st.info("This application uses a trained Random Forest machine learning model to predict whether a customer is at high or low risk of credit card default.")
st.divider()

st.header("👤 Customer Information")

LIMIT_BAL = st.number_input(
    "Credit Limit",
    min_value=10000,
    max_value=1000000,
    value=50000,
    step=10000
)

AGE = st.number_input(
    "Age",
    min_value=18,
    max_value=100,
    value=30
)

PAY_0 = st.number_input(
    "Recent Payment Status (PAY_0)",
    min_value=-2,
    max_value=8,
    value=0
)

SEX = st.selectbox(
    "Sex",
    ["M", "F"]
)

EDUCATION = st.selectbox(
    "Education",
    ["University", "Graduate School", "High School", "Others"]
)

MARRIAGE = st.selectbox(
    "Marriage Status",
    ["Married", "Single", "Others"]
)

st.subheader("💳 Payment History")

PAY_2 = st.number_input("PAY_2", min_value=-2, max_value=8, value=0)
PAY_3 = st.number_input("PAY_3", min_value=-2, max_value=8, value=0)
PAY_4 = st.number_input("PAY_4", min_value=-2, max_value=8, value=0)
PAY_5 = st.number_input("PAY_5", min_value=-2, max_value=8, value=0)
PAY_6 = st.number_input("PAY_6", min_value=-2, max_value=8, value=0)

st.subheader("🧾 Bill Amounts")

BILL_AMT1 = st.number_input("Bill Amount 1", min_value=0.0, value=0.0)
BILL_AMT2 = st.number_input("Bill Amount 2", min_value=0.0, value=0.0)
BILL_AMT3 = st.number_input("Bill Amount 3", min_value=0.0, value=0.0)
BILL_AMT4 = st.number_input("Bill Amount 4", min_value=0.0, value=0.0)
BILL_AMT5 = st.number_input("Bill Amount 5", min_value=0.0, value=0.0)
BILL_AMT6 = st.number_input("Bill Amount 6", min_value=0.0, value=0.0)

st.subheader("💰 Payment Amounts")

PAY_AMT1 = st.number_input("Payment Amount 1", min_value=0.0, value=0.0)
PAY_AMT2 = st.number_input("Payment Amount 2", min_value=0.0, value=0.0)
PAY_AMT3 = st.number_input("Payment Amount 3", min_value=0.0, value=0.0)
PAY_AMT4 = st.number_input("Payment Amount 4", min_value=0.0, value=0.0)
PAY_AMT5 = st.number_input("Payment Amount 5", min_value=0.0, value=0.0)
PAY_AMT6 = st.number_input("Payment Amount 6", min_value=0.0, value=0.0)

if st.button("🔍 Predict Default Risk", use_container_width=True):

    input_data = pd.DataFrame({
        "LIMIT_BAL": [LIMIT_BAL],
        "SEX": [SEX],
        "EDUCATION": [EDUCATION],
        "MARRIAGE": [MARRIAGE],
        "AGE": [AGE],
        "PAY_0": [PAY_0],
        "PAY_2": [PAY_2],
        "PAY_3": [PAY_3],
        "PAY_4": [PAY_4],
        "PAY_5": [PAY_5],
        "PAY_6": [PAY_6],
        "BILL_AMT1": [BILL_AMT1],
        "BILL_AMT2": [BILL_AMT2],
        "BILL_AMT3": [BILL_AMT3],
        "BILL_AMT4": [BILL_AMT4],
        "BILL_AMT5": [BILL_AMT5],
        "BILL_AMT6": [BILL_AMT6],
        "PAY_AMT1": [PAY_AMT1],
        "PAY_AMT2": [PAY_AMT2],
        "PAY_AMT3": [PAY_AMT3],
        "PAY_AMT4": [PAY_AMT4],
        "PAY_AMT5": [PAY_AMT5],
        "PAY_AMT6": [PAY_AMT6]
    })

    input_data = pd.get_dummies(
        input_data,
        columns=["SEX", "EDUCATION", "MARRIAGE"],
        drop_first=True
    )

    input_data = input_data.reindex(
        columns=feature_columns,
        fill_value=0
    )

    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)[0]

    if prediction == 1:
        st.error("⚠️ High Risk: Customer may default.")
    else:
        st.success("✅ Low Risk: Customer is unlikely to default.")