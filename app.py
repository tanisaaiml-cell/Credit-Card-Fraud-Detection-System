import os
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Credit Card Fraud Detection", page_icon="💳", layout="wide")
st.title("💳 Credit Card Fraud Detection Dashboard")
st.write("A machine learning dashboard that predicts whether a transaction is normal or suspicious.")

MODEL_PATH = "models/fraud_detection_model.pkl"

if not os.path.exists(MODEL_PATH):
    st.error("Model not found. First run: python main.py")
    st.stop()

model = joblib.load(MODEL_PATH)

col1, col2, col3 = st.columns(3)
with col1:
    amount = st.number_input("Transaction Amount", min_value=1.0, value=850.0)
    hour = st.slider("Transaction Hour", 0, 23, 2)
    distance = st.number_input("Distance from Home (km)", min_value=0.0, value=120.0)
with col2:
    count_24h = st.number_input("Transactions in Last 24 Hours", min_value=0, value=11)
    avg_7d = st.number_input("Average Amount in Last 7 Days", min_value=1.0, value=95.0)
    foreign = st.selectbox("Foreign Transaction?", [0, 1], index=1)
with col3:
    merchant = st.selectbox("Merchant Category", ["grocery", "fuel", "shopping", "restaurant", "travel", "entertainment", "electronics"], index=6)
    device = st.selectbox("Device Type", ["mobile", "web", "pos"], index=1)

transaction = pd.DataFrame([{
    "amount": amount,
    "hour": hour,
    "distance_from_home_km": distance,
    "transaction_count_24h": count_24h,
    "avg_amount_7d": avg_7d,
    "is_foreign_transaction": foreign,
    "amount_to_avg_ratio": amount / (avg_7d + 1),
    "is_night_transaction": 1 if hour < 6 or hour > 22 else 0,
    "merchant_category": merchant,
    "device_type": device,
}])

if st.button("Predict Fraud Risk"):
    pred = model.predict(transaction)[0]
    prob = model.predict_proba(transaction)[0][1]
    if pred == 1:
        st.error(f"🚨 FRAUD ALERT — Probability: {prob:.2%}")
    else:
        st.success(f"✅ Normal Transaction — Fraud Probability: {prob:.2%}")

st.divider()
st.subheader("Model Results")
if os.path.exists("outputs/model_metrics.csv"):
    st.dataframe(pd.read_csv("outputs/model_metrics.csv"), use_container_width=True)

left, right = st.columns(2)
with left:
    if os.path.exists("images/confusion_matrix.png"):
        st.image("images/confusion_matrix.png", caption="Confusion Matrix")
with right:
    if os.path.exists("images/roc_curve.png"):
        st.image("images/roc_curve.png", caption="ROC Curve")

st.subheader("Top Fraud Alerts")
if os.path.exists("outputs/fraud_alerts.csv"):
    st.dataframe(pd.read_csv("outputs/fraud_alerts.csv").head(20), use_container_width=True)
