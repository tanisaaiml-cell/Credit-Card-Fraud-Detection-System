# Credit Card Fraud Detection System

A complete machine learning project for detecting suspicious credit card transactions using synthetic transaction data and virtual simulation.

## What this project contains

- Synthetic transaction dataset generator
- Fraud detection ML training pipeline
- Logistic Regression and Random Forest models
- Model evaluation with precision, recall, F1-score, ROC-AUC
- Fraud alert CSV generation
- Confusion matrix and ROC curve visualizations
- Streamlit dashboard

## Folder Structure

```text
Credit-Card-Fraud-Detection-FIXED/
├── data/
├── notebooks/
├── src/
├── models/
├── outputs/
├── images/
├── docs/
├── app.py
├── main.py
├── predict.py
├── requirements.txt
└── README.md
```

## How to Run

### Windows CMD

```bat
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python main.py
python predict.py
streamlit run app.py
```

### Git Bash

```bash
python -m venv .venv
source .venv/Scripts/activate
pip install -r requirements.txt
python main.py
python predict.py
streamlit run app.py
```

## Dashboard

Run:

```bash
streamlit run app.py
```

## GitHub Description

Machine Learning Credit Card Fraud Detection System with synthetic transaction simulation, fraud alerts, visualizations, and Streamlit dashboard.

## Tags

`machine-learning` `fraud-detection` `credit-card-fraud` `banking-analytics` `streamlit` `python` `scikit-learn`
