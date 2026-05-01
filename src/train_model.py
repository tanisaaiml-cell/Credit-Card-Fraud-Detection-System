import os
import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report, confusion_matrix, roc_curve

TARGET = "is_fraud"
RANDOM_STATE = 42
NUMERIC_COLS = ["amount", "hour", "distance_from_home_km", "transaction_count_24h", "avg_amount_7d", "is_foreign_transaction", "amount_to_avg_ratio", "is_night_transaction"]
CATEGORICAL_COLS = ["merchant_category", "device_type"]

def clean_data(df):
    df = df.copy()
    if "distance_from_home" in df.columns and "distance_from_home_km" not in df.columns:
        df = df.rename(columns={"distance_from_home": "distance_from_home_km"})
    required = ["amount", "hour", "distance_from_home_km", "transaction_count_24h", "avg_amount_7d", "merchant_category", "device_type", "is_foreign_transaction", TARGET]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    for col in ["amount", "hour", "distance_from_home_km", "transaction_count_24h", "avg_amount_7d", "is_foreign_transaction"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df[col].fillna(df[col].median())
    for col in CATEGORICAL_COLS:
        df[col] = df[col].fillna("unknown").astype(str)
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce").fillna(0).astype(int)
    return df

def add_features(df):
    df = df.copy()
    df["amount_to_avg_ratio"] = df["amount"] / (df["avg_amount_7d"] + 1)
    df["is_night_transaction"] = df["hour"].apply(lambda h: 1 if h < 6 or h > 22 else 0)
    return df

def build_preprocessor():
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLS)
    ])

def ensure_dirs():
    for d in ["models", "outputs", "images"]:
        os.makedirs(d, exist_ok=True)

def save_confusion_matrix(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    plt.imshow(cm)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.xticks([0, 1], ["Normal", "Fraud"])
    plt.yticks([0, 1], ["Normal", "Fraud"])
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center")
    plt.tight_layout()
    plt.savefig("images/confusion_matrix.png", dpi=150)
    plt.close()

def save_roc_curve(y_true, y_prob):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.title("ROC Curve")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.tight_layout()
    plt.savefig("images/roc_curve.png", dpi=150)
    plt.close()

def save_eda_charts(df):
    counts = df[TARGET].value_counts().sort_index()
    plt.figure(figsize=(7, 5))
    plt.bar(["Normal", "Fraud"], [counts.get(0, 0), counts.get(1, 0)])
    plt.title("Class Distribution: Normal vs Fraud")
    plt.tight_layout()
    plt.savefig("images/class_distribution.png", dpi=150)
    plt.close()

    by_hour = df.groupby(["hour", TARGET]).size().unstack(fill_value=0)
    plt.figure(figsize=(8, 5))
    plt.plot(by_hour.index, by_hour.get(0, 0), marker="o", label="Normal")
    plt.plot(by_hour.index, by_hour.get(1, 0), marker="o", label="Fraud")
    plt.title("Fraud by Hour")
    plt.xlabel("Hour")
    plt.ylabel("Transaction Count")
    plt.legend()
    plt.tight_layout()
    plt.savefig("images/fraud_by_hour.png", dpi=150)
    plt.close()

def train_and_evaluate(data_path="data/transactions.csv"):
    ensure_dirs()
    df = add_features(clean_data(pd.read_csv(data_path)))
    save_eda_charts(df)

    X = df[NUMERIC_COLS + CATEGORICAL_COLS]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y)

    models = {
        "logistic_regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE),
        "random_forest": RandomForestClassifier(n_estimators=120, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1)
    }

    rows = []
    best_name, best_pipeline, best_score = None, None, -1
    for name, model in models.items():
        pipeline = Pipeline([("preprocessor", build_preprocessor()), ("model", model)])
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        y_prob = pipeline.predict_proba(X_test)[:, 1]
        row = {
            "model": name,
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "recall": recall_score(y_test, y_pred, zero_division=0),
            "f1_score": f1_score(y_test, y_pred, zero_division=0),
            "roc_auc": roc_auc_score(y_test, y_prob)
        }
        rows.append(row)
        if row["f1_score"] > best_score:
            best_score = row["f1_score"]
            best_name = name
            best_pipeline = pipeline

    pd.DataFrame(rows).to_csv("outputs/model_metrics.csv", index=False)
    y_pred = best_pipeline.predict(X_test)
    y_prob = best_pipeline.predict_proba(X_test)[:, 1]
    save_confusion_matrix(y_test, y_pred)
    save_roc_curve(y_test, y_prob)

    with open("outputs/classification_report.txt", "w") as f:
        f.write(f"Best Model: {best_name}\n\n")
        f.write(classification_report(y_test, y_pred, target_names=["Normal", "Fraud"], zero_division=0))

    alerts = X_test.copy()
    alerts["actual_is_fraud"] = y_test.values
    alerts["predicted_is_fraud"] = y_pred
    alerts["fraud_probability"] = y_prob
    alerts.sort_values("fraud_probability", ascending=False).head(50).to_csv("outputs/fraud_alerts.csv", index=False)

    joblib.dump(best_pipeline, "models/fraud_detection_model.pkl")
    summary = {"best_model": best_name, "rows": int(len(df)), "fraud_rows": int(df[TARGET].sum()), "normal_rows": int((df[TARGET] == 0).sum()), "metrics": rows}
    with open("outputs/run_summary.json", "w") as f:
        json.dump(summary, f, indent=4)
    return summary
