import pandas as pd

from src.config import ALERTS_PATH, OUTPUT_DIR, RANDOM_STATE


def predict_single_transaction(model, transaction_df: pd.DataFrame) -> dict:
    """
    Predict a single transaction.
    transaction_df must contain the same feature columns used during training.
    """
    prediction = int(model.predict(transaction_df)[0])
    fraud_probability = float(model.predict_proba(transaction_df)[0][1])

    result = {
        "prediction": prediction,
        "fraud_probability": round(fraud_probability, 4),
        "message": "Fraud Alert!" if prediction == 1 else "Transaction looks normal.",
    }

    pd.DataFrame([result]).to_csv(OUTPUT_DIR / "sample_prediction.csv", index=False)
    return result


def assign_risk_level(probability: float) -> str:
    if probability >= 0.75:
        return "HIGH"
    if probability >= 0.40:
        return "MEDIUM"
    return "LOW"


def assign_alert_action(risk_level: str) -> str:
    if risk_level == "HIGH":
        return "BLOCK TRANSACTION AND VERIFY CUSTOMER"
    if risk_level == "MEDIUM":
        return "SEND OTP / ADDITIONAL VERIFICATION"
    return "ALLOW TRANSACTION"


def simulate_alert_system(model, X_test, y_test, sample_size: int = 25) -> pd.DataFrame:
    """Simulate real-time fraud alerts for sample transactions."""
    simulation_df = X_test.copy()
    simulation_df["Actual_Class"] = y_test.values
    simulation_df = simulation_df.sample(min(sample_size, len(simulation_df)), random_state=RANDOM_STATE)

    feature_df = simulation_df.drop("Actual_Class", axis=1)
    simulation_df["Fraud_Probability"] = model.predict_proba(feature_df)[:, 1]
    simulation_df["Predicted_Class"] = model.predict(feature_df)
    simulation_df["Risk_Level"] = simulation_df["Fraud_Probability"].apply(assign_risk_level)
    simulation_df["Alert_Action"] = simulation_df["Risk_Level"].apply(assign_alert_action)

    output_cols = [
        "Amount",
        "Actual_Class",
        "Predicted_Class",
        "Fraud_Probability",
        "Risk_Level",
        "Alert_Action",
    ]

    alert_df = simulation_df[output_cols].sort_values(
        by="Fraud_Probability",
        ascending=False,
    )

    alert_df.to_csv(ALERTS_PATH, index=False)
    print(f"[INFO] Simulated alerts saved at: {ALERTS_PATH}")
    return alert_df
