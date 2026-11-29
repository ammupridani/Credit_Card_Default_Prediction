import streamlit as st
import pandas as pd
import joblib
import sys
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Add src folder to Python import path
SRC_DIR = BASE_DIR / "src"
sys.path.insert(0, str(SRC_DIR))

# Import custom preprocessing class
from prediction_pipeline import CreditCardFeatureEncoder

# Model path
MODEL_PATH = BASE_DIR / "model" / "credit_card_default_pipeline.pkl"

# Load complete ML pipeline
pipeline = joblib.load(MODEL_PATH)


# Page configuration
st.set_page_config(
    page_title="Credit Card Default Prediction",
    page_icon="💳",
    layout="centered"
)

# Application heading
st.title("💳 Credit Card Default Risk Prediction")

st.caption(
    "Machine Learning based prediction system "
    "for assessing credit card default risk."
)

st.write(
    "Enter customer details to predict the risk "
    "of credit card default."
)

st.info(
    "This application uses an optimized Random Forest "
    "machine learning pipeline to predict credit card "
    "default risk."
)

st.divider()

# Customer information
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

SEX = st.selectbox("Sex", ["F", "M"])

EDUCATION = st.selectbox(
    "Education",
    ["0", "Graduate school", "High School",
     "Others", "University", "Unknown"]
)

MARRIAGE = st.selectbox(
    "Marriage Status",
    ["0", "Married", "Other", "Single"]
)

# Payment history
st.subheader("💳 Payment History")

PAY_2 = st.number_input("PAY_2", -2, 8, 0)
PAY_3 = st.number_input("PAY_3", -2, 8, 0)
PAY_4 = st.number_input("PAY_4", -2, 8, 0)
PAY_5 = st.number_input("PAY_5", -2, 8, 0)
PAY_6 = st.number_input("PAY_6", -2, 8, 0)

# Bill amounts
st.subheader("🧾 Bill Amounts")

BILL_AMT1 = st.number_input("Bill Amount 1", min_value=0.0)
BILL_AMT2 = st.number_input("Bill Amount 2", min_value=0.0)
BILL_AMT3 = st.number_input("Bill Amount 3", min_value=0.0)
BILL_AMT4 = st.number_input("Bill Amount 4", min_value=0.0)
BILL_AMT5 = st.number_input("Bill Amount 5", min_value=0.0)
BILL_AMT6 = st.number_input("Bill Amount 6", min_value=0.0)

# Payment amounts
st.subheader("💰 Payment Amounts")

PAY_AMT1 = st.number_input("Payment Amount 1", min_value=0.0)
PAY_AMT2 = st.number_input("Payment Amount 2", min_value=0.0)
PAY_AMT3 = st.number_input("Payment Amount 3", min_value=0.0)
PAY_AMT4 = st.number_input("Payment Amount 4", min_value=0.0)
PAY_AMT5 = st.number_input("Payment Amount 5", min_value=0.0)
PAY_AMT6 = st.number_input("Payment Amount 6", min_value=0.0)


# Prediction button
if st.button("🔍 Predict Default Risk", use_container_width=True):

    # Create raw customer input
    input_data = pd.DataFrame([{
        "LIMIT_BAL": LIMIT_BAL,
        "SEX": SEX,
        "EDUCATION": EDUCATION,
        "MARRIAGE": MARRIAGE,
        "AGE": AGE,
        "PAY_0": PAY_0,
        "PAY_2": PAY_2,
        "PAY_3": PAY_3,
        "PAY_4": PAY_4,
        "PAY_5": PAY_5,
        "PAY_6": PAY_6,
        "BILL_AMT1": BILL_AMT1,
        "BILL_AMT2": BILL_AMT2,
        "BILL_AMT3": BILL_AMT3,
        "BILL_AMT4": BILL_AMT4,
        "BILL_AMT5": BILL_AMT5,
        "BILL_AMT6": BILL_AMT6,
        "PAY_AMT1": PAY_AMT1,
        "PAY_AMT2": PAY_AMT2,
        "PAY_AMT3": PAY_AMT3,
        "PAY_AMT4": PAY_AMT4,
        "PAY_AMT5": PAY_AMT5,
        "PAY_AMT6": PAY_AMT6
    }])

    # Predict using complete pipeline
    try:
        prediction = pipeline.predict(input_data)[0]

        st.write("Number of input features:", 29)

        st.divider()
        st.subheader("📊 Prediction Result")

        if prediction == 1:
            st.error(
                "⚠️ High Risk: Customer may default."
            )
        else:
            st.success(
                "✅ Low Risk: Customer is unlikely to default."
            )

    except Exception as e:
        st.error(f"Prediction error: {e}")