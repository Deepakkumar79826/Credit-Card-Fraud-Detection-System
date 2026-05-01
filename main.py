from src.config import create_project_directories, OUTPUT_DIR, MODEL_DIR
from src.data_loader import load_dataset
from src.preprocessing import clean_data
from src.visualize import run_eda
from src.train_model import train_model
from src.evaluate import evaluate_model
from src.predict import predict_single_transaction, simulate_alert_system
from src.utils import print_section, list_generated_files


def main() -> None:
    print_section("Credit Card Fraud Detection System")

    create_project_directories()

    print_section("Step 1: Load Dataset")
    df = load_dataset()

    print_section("Step 2: Clean Dataset")
    df = clean_data(df)

    print_section("Step 3: Exploratory Data Analysis")
    run_eda(df)

    print_section("Step 4: Train Model")
    model, X_test, y_test = train_model(df)

    print_section("Step 5: Evaluate Model")
    evaluate_model(model, X_test, y_test)

    print_section("Step 6: Single Transaction Prediction")
    sample_transaction = X_test.sample(1, random_state=10)
    result = predict_single_transaction(model, sample_transaction)
    print(result)

    print_section("Step 7: Fraud Alert Simulation")
    alerts = simulate_alert_system(model, X_test, y_test)
    print(alerts.head(10))

    print_section("Execution Completed")
    list_generated_files(OUTPUT_DIR)
    list_generated_files(MODEL_DIR)
    print("\nProject executed successfully.")
    print("Check outputs/ for charts, reports, and alert simulation.")
    print("Check models/ for the saved ML model.")


if __name__ == "__main__":
    main()
