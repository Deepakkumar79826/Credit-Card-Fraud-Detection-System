import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline

from src.config import MODEL_PATH, RANDOM_STATE, TEST_SIZE
from src.preprocessing import split_features_target


def build_model_pipeline() -> Pipeline:
    """Build preprocessing + SMOTE + Random Forest model pipeline."""
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("smote", SMOTE(random_state=RANDOM_STATE)),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=120,
                    random_state=RANDOM_STATE,
                    class_weight="balanced",
                    n_jobs=-1,
                    max_depth=None,
                ),
            ),
        ]
    )


def train_model(df):
    """Train model and save it to models/fraud_detection_model.pkl."""
    X, y = split_features_target(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    print("\n========== TRAIN TEST SPLIT ==========")
    print("X_train:", X_train.shape)
    print("X_test :", X_test.shape)
    print("Fraud ratio in train:", round(y_train.mean(), 4))
    print("Fraud ratio in test :", round(y_test.mean(), 4))

    model = build_model_pipeline()

    print("\n[INFO] Training model. This may take a little time...")
    model.fit(X_train, y_train)

    joblib.dump(model, MODEL_PATH)
    print(f"[INFO] Model saved at: {MODEL_PATH}")

    return model, X_test, y_test
