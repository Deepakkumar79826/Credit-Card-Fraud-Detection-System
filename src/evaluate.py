import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from src.config import METRICS_PATH, OUTPUT_DIR


def evaluate_model(model, X_test, y_test) -> dict:
    """Evaluate model and save metrics plus charts."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    report = classification_report(
        y_test,
        y_pred,
        target_names=["Normal", "Fraud"],
        zero_division=0,
    )
    cm = confusion_matrix(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)
    pr_auc = average_precision_score(y_test, y_prob)

    print("\n========== CLASSIFICATION REPORT ==========")
    print(report)
    print("\n========== CONFUSION MATRIX ==========")
    print(cm)
    print("ROC-AUC:", round(roc_auc, 4))
    print("PR-AUC :", round(pr_auc, 4))

    with open(METRICS_PATH, "w", encoding="utf-8") as file:
        file.write("CREDIT CARD FRAUD DETECTION SYSTEM - METRICS REPORT\n")
        file.write("=" * 60 + "\n\n")
        file.write(report)
        file.write("\nConfusion Matrix:\n")
        file.write(str(cm))
        file.write(f"\n\nROC-AUC: {roc_auc:.4f}")
        file.write(f"\nPR-AUC : {pr_auc:.4f}\n")

    save_confusion_matrix(cm)
    save_roc_curve(y_test, y_prob, roc_auc)
    save_precision_recall_curve(y_test, y_prob, pr_auc)
    save_feature_importance(model, X_test)

    print(f"[INFO] Metrics saved at: {METRICS_PATH}")

    return {
        "classification_report": report,
        "confusion_matrix": cm,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
    }


def save_confusion_matrix(cm) -> None:
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Normal", "Fraud"],
        yticklabels=["Normal", "Fraud"],
    )
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=300)
    plt.close()


def save_roc_curve(y_test, y_prob, roc_auc) -> None:
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"ROC-AUC = {roc_auc:.4f}")
    plt.plot([0, 1], [0, 1], linestyle="--", label="Random Guess")
    plt.title("ROC Curve")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "roc_curve.png", dpi=300)
    plt.close()


def save_precision_recall_curve(y_test, y_prob, pr_auc) -> None:
    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    plt.figure(figsize=(6, 5))
    plt.plot(recall, precision, label=f"PR-AUC = {pr_auc:.4f}")
    plt.title("Precision-Recall Curve")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "precision_recall_curve.png", dpi=300)
    plt.close()


def save_feature_importance(model, X_test) -> None:
    model_step = model.named_steps["model"]
    importance_df = pd.DataFrame(
        {
            "Feature": X_test.columns,
            "Importance": model_step.feature_importances_,
        }
    ).sort_values(by="Importance", ascending=False).head(15)

    importance_df.to_csv(OUTPUT_DIR / "feature_importance.csv", index=False)

    plt.figure(figsize=(8, 5))
    sns.barplot(data=importance_df, x="Importance", y="Feature")
    plt.title("Top 15 Important Features")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "feature_importance.png", dpi=300)
    plt.close()
