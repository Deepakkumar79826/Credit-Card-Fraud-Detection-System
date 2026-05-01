# Credit Card Fraud Detection System

An industry-oriented machine learning project that detects fraudulent credit card transactions using Python, SMOTE, Random Forest, evaluation metrics, and fraud alert simulation.

This project is beginner-friendly, placement-oriented, and GitHub-ready.

---

## Problem Statement

Banks and fintech companies process millions of credit-card transactions. Some transactions are fraudulent and can cause financial loss. Manual detection is slow, so machine learning can help identify suspicious transactions faster.

The goal of this project is to classify a transaction as:

```text
0 = Normal Transaction
1 = Fraud Transaction
```

---

## Project Workflow

```text
Transaction Data
      ↓
Data Cleaning
      ↓
EDA and Visualization
      ↓
Feature Scaling
      ↓
SMOTE Imbalance Handling
      ↓
Random Forest Model
      ↓
Fraud Prediction
      ↓
Risk Alert Simulation
```

---

## Tech Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- Imbalanced-learn
- Matplotlib
- Seaborn
- Joblib

---

## Folder Structure

```text
Credit-Card-Fraud-Detection-System/
│
├── data/
├── notebooks/
├── src/
├── models/
├── outputs/
├── images/
├── architecture/
├── README.md
├── requirements.txt
└── main.py
```

---

## Dataset

You can use either:

1. Kaggle Credit Card Fraud Detection dataset as `data/creditcard.csv`
2. Built-in synthetic dataset generator

If `data/creditcard.csv` is not found, the project automatically creates:

```text
data/synthetic_creditcard.csv
```

---

## Installation

### Windows

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

### Mac / Linux

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python main.py
```

---

## Outputs Generated

After running the project, check the `outputs/` folder:

```text
dataset_preview.csv
class_distribution.png
amount_distribution.png
correlation_heatmap.png
confusion_matrix.png
roc_curve.png
precision_recall_curve.png
feature_importance.png
feature_importance.csv
metrics_report.txt
sample_prediction.csv
simulated_alerts.csv
```

The trained model is saved in:

```text
models/fraud_detection_model.pkl
```

---

## Evaluation Metrics

This project uses:

- Precision
- Recall
- F1-score
- Confusion Matrix
- ROC-AUC
- PR-AUC

For fraud detection, recall is very important because missing a fraudulent transaction can be costly.

---

## Alert Simulation

The project assigns fraud risk using model probability:

```text
LOW Risk     → Allow Transaction
MEDIUM Risk  → OTP / Additional Verification
HIGH Risk    → Block Transaction and Verify Customer
```

The alert simulation output is saved at:

```text
outputs/simulated_alerts.csv
```

---

## Architecture

Read full architecture here:

```text
architecture/architecture.md
architecture/data_flow.txt
```

---

## Screenshots to Add

Add screenshots of:

- Dataset preview
- Class distribution
- Amount distribution
- Confusion matrix
- ROC curve
- Precision-recall curve
- Feature importance
- Simulated alerts CSV
- GitHub repository preview

---

## GitHub Upload Commands

```bash
git init
git add .
git commit -m "Initial commit: Credit card fraud detection system"
git branch -M main
git remote add origin YOUR_GITHUB_REPO_URL
git push -u origin main
```

---

## Future Improvements

- Add Streamlit dashboard
- Add FastAPI inference API
- Add XGBoost / LightGBM model
- Add MLflow tracking
- Add Docker deployment
- Add database integration
- Add real-time fraud monitoring dashboard

---

## Author

Deepak Kumar

---

## Suitable For

- Data Science portfolio
- Machine Learning portfolio
- Banking Analytics project
- Fraud Detection project
- Internship and placement preparation
