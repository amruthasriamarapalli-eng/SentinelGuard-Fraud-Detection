# SentinelGuard-Fraud-Detection
AI-powered Banking Fraud Detection and Explainable Risk Scoring System using XGBoost, SHAP, Autoencoder and Gradio.

# SentinelGuard – Banking Fraud Intelligence & Explainable Risk Scoring

## Project Overview

SentinelGuard is an AI-powered banking fraud detection system designed to identify potentially fraudulent transactions using Machine Learning, Deep Learning, and Explainable AI.

The system combines XGBoost classification, Autoencoder-based anomaly detection, SHAP explanations, and an interactive Gradio dashboard to analyze transaction risk.

## Key Features

- Credit card fraud detection using XGBoost.
- Anomaly detection using Autoencoders.
- Explainable AI using SHAP.
- Transaction risk scoring.
- Low, Medium, and High Risk categorization.
- Interactive Gradio dashboard.
- CSV transaction upload and analysis.
- Suspicious transaction identification.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- TensorFlow / Keras
- SHAP
- Matplotlib
- Gradio

## Dataset Information

The project uses a credit card transaction dataset containing 9,965 records and 31 columns.

After removing one incomplete row:

- Cleaned records: 9,964
- Features: 30
- Genuine transactions: 9,926
- Fraudulent transactions: 38

The dataset is highly imbalanced.

## Machine Learning Models

1. Logistic Regression
2. Random Forest
3. XGBoost

XGBoost was selected as the primary classification model based on its F1-score on the held-out test split.

## Model Performance

| Metric | Logistic Regression | Random Forest | XGBoost |
|---|---:|---:|---:|
| Accuracy | 99.85% | 99.85% | 99.90% |
| Precision | 85.71% | 100% | 100% |
| Recall | 75% | 62.5% | 75% |
| F1-score | 80% | 76.92% | 85.71% |

### Autoencoder Performance

- Precision: 17.14%
- Recall: 75%
- F1-score: 28.57%

The Autoencoder is used as a supplementary anomaly detection signal, not as the primary fraud classifier.

## Explainable AI

SHAP (SHapley Additive exPlanations) is used to explain model predictions and identify the features that influence fraud predictions.

## Dashboard

The Gradio dashboard provides:

- CSV file upload
- Fraud probability calculation
- Transaction risk categorization
- Anomaly detection
- Suspicious transaction results
- Visual charts
- Individual SHAP explanations

## Project Structure

```text
SentinelGuard-Fraud-Detection/
│
├── notebooks/
│   └── SentinelGuard_complete_code.ipynb
│
├── models/
│   ├── sentinelguard_xgboost.json
│   ├── sentinelguard_autoencoder.keras
│   └── sentinelguard_scaler.pkl
│
├── dashboard/
│   └── app.py
│
├── docs/
│
├── requirements.txt
└── README.md
```

## Limitations

- The dataset contains very few fraud examples.
- Performance metrics may vary with different data splits.
- Risk thresholds are demonstration thresholds and are not calibrated for real banking decisions.
- The system is a prototype and is not intended for real-world financial decision-making.

## Future Scope

- Larger and more diverse transaction datasets.
- Real-time fraud monitoring.
- Improved threshold calibration.
- Advanced model explainability.
- Secure API integration.
- Cloud deployment.

## Disclaimer

This project is developed for educational and internship purposes. It is not a production-ready banking fraud detection system.

