from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    classification_report,
    ConfusionMatrixDisplay,
    RocCurveDisplay
)

BASE_DIR = Path(__file__).resolve().parents[1]
CHART_DIR = BASE_DIR / "results" / "charts"
METRICS_DIR = BASE_DIR / "results" / "metrics"

CHART_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)


def evaluate_model(
        model, X_val, y_val,
        model_name, file_name, training_time):

    y_pred = model.predict(X_val)
    y_prob = model.predict_proba(X_val)[:, 1]

    metrics = {
        "Model": model_name,
        "Accuracy": accuracy_score(y_val, y_pred),
        "Precision": precision_score(
            y_val, y_pred, zero_division=0
        ),
        "Recall": recall_score(
            y_val, y_pred, zero_division=0
        ),
        "F1 Score": f1_score(
            y_val, y_pred, zero_division=0
        ),
        "ROC AUC": roc_auc_score(y_val, y_prob),
        "Average Precision": average_precision_score(
            y_val, y_prob
        ),
        "Training Time": training_time
    }

    print("\nMODEL EVALUATION RESULTS")

    for key, value in metrics.items():
        print(f"{key}: {value}")

    print("\nClassification Report:")
    print(classification_report(
        y_val, y_pred, zero_division=0
    ))

    pd.DataFrame([metrics]).to_csv(
        METRICS_DIR / f"{file_name}_metrics.csv",
        index=False
    )

    # Confusion matrix
    ConfusionMatrixDisplay.from_predictions(
        y_val,
        y_pred,
        display_labels=["No Attrition", "Attrition"],
        cmap="Blues"
    )

    plt.title(f"{model_name} - Confusion Matrix")
    plt.tight_layout()
    plt.savefig(
        CHART_DIR / f"{file_name}_confusion_matrix.png",
        dpi=300
    )
    plt.close()

    # ROC curve
    RocCurveDisplay.from_predictions(y_val, y_prob)

    plt.title(f"{model_name} - ROC Curve")
    plt.tight_layout()
    plt.savefig(
        CHART_DIR / f"{file_name}_roc_curve.png",
        dpi=300
    )
    plt.close()

    return metrics