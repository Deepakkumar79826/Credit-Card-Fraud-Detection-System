# Project Architecture

## Credit Card Fraud Detection System

This project follows a modular machine-learning architecture.

```text
Credit-Card-Fraud-Detection-System/
│
├── data/                  # creditcard.csv or generated synthetic data
├── notebooks/             # EDA and experimentation notebook
├── src/                   # reusable Python source code
│   ├── config.py           # project paths and constants
│   ├── data_loader.py      # data loading and synthetic data generation
│   ├── preprocessing.py    # cleaning and feature-target split
│   ├── visualize.py        # EDA charts
│   ├── train_model.py      # model pipeline and training
│   ├── evaluate.py         # metrics and evaluation plots
│   ├── predict.py          # prediction and alert simulation
│   └── utils.py            # helper functions
│
├── models/                # saved model file
├── outputs/               # reports, charts, CSV outputs
├── images/                # screenshots for README/LinkedIn
├── architecture/          # architecture docs and diagrams
├── main.py                # main executable file
├── requirements.txt       # dependencies
└── README.md              # project documentation
```

## Data Flow

```text
Transaction Data
      ↓
Data Cleaning
      ↓
Exploratory Data Analysis
      ↓
Train/Test Split
      ↓
Standard Scaling
      ↓
SMOTE Oversampling on Training Data
      ↓
Random Forest Classifier
      ↓
Fraud / Non-Fraud Prediction
      ↓
Fraud Probability Score
      ↓
Risk Level Assignment
      ↓
Alert Action
```

## Model Pipeline

```text
Input Features
      ↓
StandardScaler
      ↓
SMOTE
      ↓
RandomForestClassifier
      ↓
Prediction + Probability
```

## Alert Logic

```text
Fraud Probability < 0.40       → LOW Risk    → Allow Transaction
Fraud Probability 0.40 - 0.75  → MEDIUM Risk → OTP / Additional Verification
Fraud Probability >= 0.75      → HIGH Risk   → Block + Verify Customer
```

## Important Design Decision

SMOTE is applied only on the training data through an imbalanced-learn pipeline. This avoids data leakage into the test set.
