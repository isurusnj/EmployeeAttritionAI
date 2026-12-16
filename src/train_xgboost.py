from pathlib import Path
import time

import pandas as pd
import joblib

from xgboost import XGBClassifier
from sklearn.pipeline import Pipeline

from preprocessing import (
    prepare_data,
    create_preprocessor,
    split_data
)

from evaluate import evaluate_model

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Load dataset
df = pd.read_csv(BASE_DIR / "data" / "train.csv")

# Prepare features and target
X, y = prepare_data(df)

# Use the same training and validation split
X_train, X_val, y_train, y_val = split_data(X, y)

# Create preprocessing pipeline
preprocessor = create_preprocessor(X_train)

# Preserve explicit zero values for XGBoost
preprocessor.set_params(sparse_threshold=0.0)

# Configure XGBoost classifier
classifier = XGBClassifier(
    n_estimators=350,
    max_depth=5,
    learning_rate=0.06,
    subsample=0.85,
    colsample_bytree=0.9,
    min_child_weight=5,
    reg_alpha=0.1,
    reg_lambda=1.0,
    objective="binary:logistic",
    eval_metric="auc",
    tree_method="hist",
    random_state=42,
    n_jobs=4
)

# Create complete pipeline
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", classifier)
])

print("Training records:", len(X_train))
print("Validation records:", len(X_val))

print("\nTraining XGBoost model...")

# Train model
start_time = time.time()

model.fit(X_train, y_train)

training_time = time.time() - start_time

# Evaluate model
evaluate_model(
    model=model,
    X_val=X_val,
    y_val=y_val,
    model_name="XGBoost",
    file_name="xgboost",
    training_time=training_time
)

# Save trained model
joblib.dump(
    model,
    MODEL_DIR / "xgboost.joblib",
    compress=3
)

print("\nXGBoost model saved successfully.")