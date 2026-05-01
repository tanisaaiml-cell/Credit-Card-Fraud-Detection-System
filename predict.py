import joblib
import pandas as pd

MODEL_PATH = "models/fraud_detection_model.pkl"

def predict_transaction(transaction):
    model = joblib.load(MODEL_PATH)
    df = pd.DataFrame([transaction])
    pred = model.predict(df)[0]
    prob = model.predict_proba(df)[0][1]
    label = "FRAUD ALERT" if pred == 1 else "NORMAL TRANSACTION"
    return label, prob

if __name__ == "__main__":
    sample_transaction = {
        "amount": 850.0,
        "hour": 2,
        "distance_from_home_km": 120.0,
        "transaction_count_24h": 11,
        "avg_amount_7d": 95.0,
        "is_foreign_transaction": 1,
        "amount_to_avg_ratio": 850.0 / 96.0,
        "is_night_transaction": 1,
        "merchant_category": "electronics",
        "device_type": "web",
    }
    label, probability = predict_transaction(sample_transaction)
    print("Prediction:", label)
    print(f"Fraud Probability: {probability:.2%}")
