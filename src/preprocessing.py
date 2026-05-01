import pandas as pd

from src.config import OUTPUT_DIR


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean dataset and save a preview for GitHub proof."""
    if "Class" not in df.columns:
        raise ValueError("Target column 'Class' is missing. Expected 0 = normal, 1 = fraud.")

    print("\n========== DATA OVERVIEW ==========")
    print(df.head())
    print("Shape before cleaning:", df.shape)

    missing_count = int(df.isna().sum().sum())
    duplicate_count = int(df.duplicated().sum())

    print("Missing values:", missing_count)
    print("Duplicate rows:", duplicate_count)

    df = df.drop_duplicates().dropna().copy()

    df["Class"] = df["Class"].astype(int)

    preview_path = OUTPUT_DIR / "dataset_preview.csv"
    df.head(10).to_csv(preview_path, index=False)
    print(f"[INFO] Dataset preview saved at: {preview_path}")
    print("Shape after cleaning:", df.shape)

    return df


def split_features_target(df: pd.DataFrame):
    """Split dataframe into features X and target y."""
    X = df.drop("Class", axis=1)
    y = df["Class"]
    return X, y
