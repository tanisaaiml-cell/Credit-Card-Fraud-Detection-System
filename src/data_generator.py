import os
import numpy as np
import pandas as pd

def generate_synthetic_transactions(n_samples=10000, fraud_ratio=0.035, output_path="data/transactions.csv", random_state=42):
    rng = np.random.default_rng(random_state)
    n_fraud = int(n_samples * fraud_ratio)
    n_normal = n_samples - n_fraud

    normal_df = pd.DataFrame({
        "amount": rng.gamma(2.2, 35, n_normal),
        "hour": rng.choice(np.arange(24), n_normal),
        "distance_from_home_km": rng.exponential(8, n_normal),
        "transaction_count_24h": rng.poisson(3, n_normal),
        "avg_amount_7d": rng.gamma(2.2, 35, n_normal) * rng.normal(1.0, 0.25, n_normal),
        "merchant_category": rng.choice(["grocery","fuel","shopping","restaurant","travel","entertainment"], n_normal),
        "device_type": rng.choice(["mobile","web","pos"], n_normal, p=[0.45,0.30,0.25]),
        "is_foreign_transaction": rng.choice([0,1], n_normal, p=[0.94,0.06]),
        "is_fraud": 0
    })

    fraud_probs = np.array([0.07,0.07,0.07,0.06,0.06,0.05,0.03,0.03,0.03,0.03,0.03,0.03,
                            0.03,0.03,0.03,0.03,0.03,0.03,0.04,0.04,0.05,0.06,0.07,0.07], dtype=float)
    fraud_probs = fraud_probs / fraud_probs.sum()

    fraud_amount = rng.gamma(5.0, 75, n_fraud)
    fraud_df = pd.DataFrame({
        "amount": fraud_amount,
        "hour": rng.choice(np.arange(24), n_fraud, p=fraud_probs),
        "distance_from_home_km": rng.exponential(45, n_fraud),
        "transaction_count_24h": rng.poisson(9, n_fraud),
        "avg_amount_7d": fraud_amount * rng.normal(0.45, 0.20, n_fraud),
        "merchant_category": rng.choice(["shopping","travel","entertainment","electronics"], n_fraud),
        "device_type": rng.choice(["mobile","web","pos"], n_fraud, p=[0.60,0.35,0.05]),
        "is_foreign_transaction": rng.choice([0,1], n_fraud, p=[0.55,0.45]),
        "is_fraud": 1
    })

    df = pd.concat([normal_df, fraud_df], ignore_index=True).sample(frac=1, random_state=random_state).reset_index(drop=True)
    for c in ["amount", "avg_amount_7d"]:
        df[c] = df[c].clip(lower=1).round(2)
    df["distance_from_home_km"] = df["distance_from_home_km"].clip(lower=0).round(2)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    return df

if __name__ == "__main__":
    print(generate_synthetic_transactions().head())
