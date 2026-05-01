import numpy as np
import pandas as pd

from src.config import (
    DATA_PATH,
    SYNTHETIC_DATA_PATH,
    RANDOM_STATE,
    FRAUD_RATIO,
    SYNTHETIC_ROWS,
)


def generate_synthetic_credit_card_data(
    n_samples: int = SYNTHETIC_ROWS,
    fraud_ratio: float = FRAUD_RATIO,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """
    Generate synthetic credit card transaction data.

    Output columns follow the common Kaggle credit-card-fraud format:
    Time, V1-V28, Amount, Class

    Class:
    0 = normal transaction
    1 = fraud transaction
    """
    rng = np.random.default_rng(random_state)

    y = rng.choice([0, 1], size=n_samples, p=[1 - fraud_ratio, fraud_ratio])

    data = {
        "Time": rng.integers(0, 172800, size=n_samples),
    }

    normal_amount = rng.lognormal(mean=3.2, sigma=0.9, size=n_samples)
    fraud_amount = rng.lognormal(mean=4.4, sigma=1.1, size=n_samples)
    data["Amount"] = np.where(y == 1, fraud_amount, normal_amount).round(2)

    fraud_shift_cols = {
        1: 2.5,
        2: -2.0,
        3: 2.2,
        4: -2.4,
        7: 2.8,
        10: -2.7,
        14: 3.0,
        17: -2.6,
    }

    for i in range(1, 29):
        feature = rng.normal(loc=0, scale=1, size=n_samples)
        if i in fraud_shift_cols:
            shift = fraud_shift_cols[i]
            feature[y == 1] += rng.normal(loc=shift, scale=0.8, size=(y == 1).sum())
        data[f"V{i}"] = feature

    data["Class"] = y

    columns = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount", "Class"]
    return pd.DataFrame(data)[columns]


def load_dataset() -> pd.DataFrame:
    """
    Load the public Kaggle-style dataset from data/creditcard.csv.
    If the file is unavailable, create a synthetic dataset automatically.
    """
    if DATA_PATH.exists():
        print(f"[INFO] Loading public dataset from: {DATA_PATH}")
        return pd.read_csv(DATA_PATH)

    print("[INFO] data/creditcard.csv not found.")
    print("[INFO] Creating synthetic fraud detection dataset instead...")
    df = generate_synthetic_credit_card_data()
    df.to_csv(SYNTHETIC_DATA_PATH, index=False)
    print(f"[INFO] Synthetic dataset saved at: {SYNTHETIC_DATA_PATH}")
    return df
