
import os
import pandas as pd
import numpy as np
import gradio as gr
import matplotlib.pyplot as plt
import shap
import joblib

from xgboost import XGBClassifier
from tensorflow.keras.models import load_model

# --------------------------------
# 1. LOAD SAVED MODELS
# --------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "..", "models")

xgb_model = XGBClassifier()
xgb_model.load_model(
    os.path.join(MODEL_DIR, "sentinelguard_xgboost.json")
)

autoencoder = load_model(
    os.path.join(MODEL_DIR, "sentinelguard_autoencoder.keras")
)

ae_scaler = joblib.load(
    os.path.join(MODEL_DIR, "sentinelguard_scaler.pkl")
)

# --------------------------------
# 2. FEATURE CONFIGURATION
# --------------------------------

feature_columns = (
    ["Time"] +
    [f"V{i}" for i in range(1, 29)] +
    ["Amount"]
)

anomaly_threshold = 3.754324

shap_explainer = shap.TreeExplainer(xgb_model)


# --------------------------------
# 3. PREDICTION FUNCTION
# --------------------------------

def predict_transactions(data):

    missing_columns = [
        col for col in feature_columns
        if col not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    X = data[feature_columns].copy()
    X = X.apply(pd.to_numeric, errors="coerce")

    if X.isnull().any().any():
        raise ValueError(
            "Dataset contains missing or invalid values."
        )

    fraud_probability = xgb_model.predict_proba(X)[:, 1]

    risk_score = fraud_probability * 100

    risk_category = []

    for score in risk_score:
        if score >= 80:
            risk_category.append("High Risk")
        elif score >= 50:
            risk_category.append("Medium Risk")
        else:
            risk_category.append("Low Risk")

    X_scaled = ae_scaler.transform(X)

    reconstructed = autoencoder.predict(
        X_scaled, verbose=0
    )

    errors = np.mean(
        np.square(X_scaled - reconstructed),
        axis=1
    )

    anomaly_status = [
        "Anomaly Detected" if error > anomaly_threshold
        else "Normal"
        for error in errors
    ]

    results = data.copy()

    results["Fraud Probability (%)"] = np.round(
        fraud_probability * 100, 2
    )

    results["Risk Score"] = np.round(risk_score, 2)

    results["Risk Category"] = risk_category

    results["Anomaly Status"] = anomaly_status

    results["Reconstruction Error"] = np.round(
        errors, 4
    )

    return results, X


# --------------------------------
# 4. DASHBOARD FUNCTION
# --------------------------------

def run_dashboard(file_path, row_index):

    if file_path is None:
        raise gr.Error("Please upload a CSV file.")

    try:
        data = pd.read_csv(file_path)

        results, X = predict_transactions(data)

        total = len(results)

        high = int(
            (results["Risk Category"] == "High Risk").sum()
        )

        medium = int(
            (results["Risk Category"] == "Medium Risk").sum()
        )

        low = int(
            (results["Risk Category"] == "Low Risk").sum()
        )

        anomalies = int(
            (results["Anomaly Status"] == "Anomaly Detected").sum()
        )

        suspicious = results[
            (results["Risk Category"] != "Low Risk") |
            (results["Anomaly Status"] == "Anomaly Detected")
        ]

        summary = f"""
        ## SentinelGuard Analysis Report

        - **Total Transactions:** {total}
        - **High Risk:** {high}
        - **Medium Risk:** {medium}
        - **Low Risk:** {low}
        - **Anomalies Detected:** {anomalies}
        - **Suspicious Transactions:** {len(suspicious)}
        """

        # Risk distribution chart
        fig1, ax1 = plt.subplots()
        ax1.bar(
            ["High Risk", "Medium Risk", "Low Risk"],
            [high, medium, low]
        )
        ax1.set_title("Transaction Risk Distribution")
        ax1.set_ylabel("Number of Transactions")
        ax1.tick_params(axis="x", rotation=15)
        fig1.tight_layout()

        # Anomaly distribution chart
        normal = total - anomalies

        fig2, ax2 = plt.subplots()
        ax2.bar(
            ["Normal", "Anomaly Detected"],
            [normal, anomalies]
        )
        ax2.set_title("Anomaly Detection Distribution")
        ax2.set_ylabel("Number of Transactions")
        fig2.tight_layout()

        # Fraud probability histogram
        fig3, ax3 = plt.subplots()
        ax3.hist(
            results["Fraud Probability (%)"],
            bins=30
        )
        ax3.set_title("Fraud Probability Distribution")
        ax3.set_xlabel("Fraud Probability (%)")
        ax3.set_ylabel("Number of Transactions")
        fig3.tight_layout()

        # SHAP explanation
        row_index = int(row_index)

        if row_index < 0 or row_index >= len(X):
            raise ValueError(
                f"Choose a row between 0 and {len(X)-1}."
            )

        sample = X.iloc[[row_index]]

        shap_values = shap_explainer(sample)

        fig4, ax4 = plt.subplots(figsize=(10, 6))
        plt.close(fig4)

        shap.plots.waterfall(
            shap_values[0],
            max_display=10,
            show=False
        )

        fig4 = plt.gcf()
        fig4.tight_layout()

        return (
            summary,
            results,
            suspicious,
            fig1,
            fig2,
            fig3,
            fig4
        )

    except Exception as e:
        raise gr.Error(str(e))


# --------------------------------
# 5. GRADIO INTERFACE
# --------------------------------

with gr.Blocks(
    title="SentinelGuard Fraud Detection"
) as demo:

    gr.Markdown(
        """
        # SentinelGuard
        ### Banking Fraud Intelligence & Explainable Risk Scoring

        Upload transaction data to identify potential fraud,
        calculate risk scores and detect unusual transactions.
        """
    )

    file_input = gr.File(
        label="Upload Transaction CSV",
        file_types=[".csv"],
        type="filepath"
    )

    row_input = gr.Number(
        label="Transaction Row Number for SHAP Explanation",
        value=0,
        precision=0
    )

    analyze_button = gr.Button(
        "Analyze Transactions",
        variant="primary"
    )

    summary_output = gr.Markdown()

    results_output = gr.Dataframe(
        label="All Transaction Results"
    )

    suspicious_output = gr.Dataframe(
        label="Suspicious Transactions"
    )

    with gr.Row():
        risk_plot = gr.Plot(label="Risk Distribution")
        anomaly_plot = gr.Plot(label="Anomaly Distribution")

    probability_plot = gr.Plot(
        label="Fraud Probability Distribution"
    )

    shap_plot = gr.Plot(
        label="SHAP Transaction Explanation"
    )

    analyze_button.click(
        fn=run_dashboard,
        inputs=[file_input, row_input],
        outputs=[
            summary_output,
            results_output,
            suspicious_output,
            risk_plot,
            anomaly_plot,
            probability_plot,
            shap_plot
        ]
    )


# --------------------------------
# 6. LAUNCH DASHBOARD
# --------------------------------

demo.launch(share=True)
