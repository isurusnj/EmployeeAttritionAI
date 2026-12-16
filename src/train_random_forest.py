from pathlib import Path
import time

import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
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

# Use the same validation split as Logistic Regression
X_train, X_val, y_train, y_val = split_data(X, y)

# Create preprocessing pipeline
preprocessor = create_preprocessor(X_train)

# Configure Random Forest
classifier = RandomForestClassifier(
    n_estimators=100,
    max_depth=16,
    min_samples_split=10,
    min_samples_leaf=20,
    max_features="sqrt",
    random_state=42,
    n_jobs=4,
    verbose=1
)

# Combine preprocessing and classifier
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", classifier)
])

print("Training records:", len(X_train))
print("Validation records:", len(X_val))

print("\nTraining Random Forest...")

start_time = time.time()

model.fit(X_train, y_train)

training_time = time.time() - start_time

# Evaluate the model
evaluate_model(
    model=model,
    X_val=X_val,
    y_val=y_val,
    model_name="Random Forest",
    file_name="random_forest",
    training_time=training_time
)

# Save trained pipeline
joblib.dump(
    model,
    MODEL_DIR / "random_forest.joblib",
    compress=3
)

print("\nRandom Forest model saved successfully.")