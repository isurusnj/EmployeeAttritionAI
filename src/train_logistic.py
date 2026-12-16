from pathlib import Path
import time

import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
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

from preprocessing import (
    prepare_data,
    create_preprocessor,
    split_data
)

BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_DIR = BASE_DIR / "models"
CHART_DIR = BASE_DIR / "results" / "charts"
METRICS_DIR = BASE_DIR / "results" / "metrics"

for directory in [MODEL_DIR, CHART_DIR, METRICS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Load dataset
df = pd.read_csv(BASE_DIR / "data" / "train.csv")

# Prepare input features and target
X, y = prepare_data(df)

# Split dataset
X_train, X_val, y_train, y_val = split_data(X, y)

print("Training records:", len(X_train))
print("Validation records:", len(X_val))
print("Number of input features:", X.shape[1])

# Create preprocessing pipeline
preprocessor = create_preprocessor(X_train)

# Create model pipeline
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        max_iter=1000,
        random_state=42
    ))
])

# Train model
print("\nTraining Logistic Regression...")

start_time = time.time()

model.fit(X_train, y_train)

training_time = time.time() - start_time

# Generate predictions
y_pred = model.predict(X_val)
y_prob = model.predict_proba(X_val)[:, 1]

# Calculate evaluation metrics
metrics = {
    "Model": "Logistic Regression",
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

# Display results
print("\nMODEL EVALUATION RESULTS")

for key, value in metrics.items():
    print(f"{key}: {value}")

print("\nClassification Report:")
print(classification_report(
    y_val, y_pred, zero_division=0
))

# Save evaluation metrics
pd.DataFrame([metrics]).to_csv(
    METRICS_DIR / "logistic_regression_metrics.csv",
    index=False
)

# Save confusion matrix
ConfusionMatrixDisplay.from_predictions(
    y_val,
    y_pred,
    display_labels=["No Attrition", "Attrition"],
    cmap="Blues"
)

plt.title("Logistic Regression - Confusion Matrix")
plt.tight_layout()
plt.savefig(
    CHART_DIR / "logistic_confusion_matrix.png",
    dpi=300
)
plt.close()

# Save ROC curve
RocCurveDisplay.from_predictions(y_val, y_prob)

plt.title("Logistic Regression - ROC Curve")
plt.tight_layout()
plt.savefig(
    CHART_DIR / "logistic_roc_curve.png",
    dpi=300
)
plt.close()

# Save complete model pipeline
joblib.dump(
    model,
    MODEL_DIR / "logistic_regression.joblib"
)

print("\nModel saved successfully.")