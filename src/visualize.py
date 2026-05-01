import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

from src.config import OUTPUT_DIR


def run_eda(df: pd.DataFrame) -> None:
    """Generate EDA plots and save them inside outputs/."""
    print("\n========== CLASS DISTRIBUTION ==========")
    print(df["Class"].value_counts())
    print("\nClass percentage:")
    print((df["Class"].value_counts(normalize=True) * 100).round(4))

    plt.figure(figsize=(6, 4))
    sns.countplot(data=df, x="Class")
    plt.title("Class Distribution: Normal vs Fraud")
    plt.xlabel("Class: 0 = Normal, 1 = Fraud")
    plt.ylabel("Transaction Count")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "class_distribution.png", dpi=300)
    plt.close()

    plt.figure(figsize=(7, 5))
    sns.histplot(data=df, x=np.log1p(df["Amount"]), hue="Class", bins=50, kde=True)
    plt.title("Transaction Amount Distribution using log(Amount + 1)")
    plt.xlabel("Log Amount")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "amount_distribution.png", dpi=300)
    plt.close()

    selected_cols = ["Time", "Amount", "Class"] + [f"V{i}" for i in range(1, 11) if f"V{i}" in df.columns]
    plt.figure(figsize=(10, 7))
    sns.heatmap(df[selected_cols].corr(), cmap="coolwarm", annot=False)
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "correlation_heatmap.png", dpi=300)
    plt.close()

    print("[INFO] EDA plots saved inside outputs/ folder.")
