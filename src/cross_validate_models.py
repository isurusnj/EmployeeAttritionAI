from pathlib import Path
import gc
import time

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from tensorflow import keras
from tensorflow.keras import layers

from sklearn.base import clone
from sklearn.model_selection import (
    StratifiedKFold,
    train_test_split
)
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)

from preprocessing import (
    prepare_data,
    create_preprocessor,
    split_data
)

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = BASE_DIR / "models"
METRICS_DIR = BASE_DIR / "results" / "metrics"

METRICS_DIR.mkdir(parents=True, exist_ok=True)

# Load dataset
df = pd.read_csv(BASE_DIR / "data" / "train.csv")

X, y = prepare_data(df)

# Use only the original training partition
X_train, X_holdout, y_train, y_holdout = split_data(X, y)

employee_ids = df.loc[X_train.index, "id"].to_numpy()

X_train = X_train.reset_index(drop=True)
y_train = y_train.reset_index(drop=True)

# Clone models to retain hyperparameters,
# but remove previously fitted model state
models = {
    "Logistic Regression": clone(joblib.load(
        MODEL_DIR / "logistic_regression.joblib"
    )),
    "Random Forest": clone(joblib.load(
        MODEL_DIR / "random_forest.joblib"
    )),
    "XGBoost": clone(joblib.load(
        MODEL_DIR / "xgboost.joblib"
    ))
}


# ANN cross-validation function
def train_ann_fold(X_fit, y_fit, X_val, fold):

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(42 + fold)

    # Independent early stopping partition
    X_inner, X_early, y_inner, y_early = (
        train_test_split(
            X_fit,
            y_fit,
            test_size=0.10,
            random_state=42,
            stratify=y_fit
        )
    )

    preprocessor = create_preprocessor(X_inner)
    preprocessor.set_params(sparse_threshold=0.0)

    X_inner = preprocessor.fit_transform(
        X_inner
    ).astype(np.float32)

    X_early = preprocessor.transform(
        X_early
    ).astype(np.float32)

    X_val = preprocessor.transform(
        X_val
    ).astype(np.float32)

    model = keras.Sequential([
        layers.Input(shape=(X_inner.shape[1],)),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(32, activation="relu"),
        layers.Dropout(0.1),
        layers.Dense(1, activation="sigmoid")
    ])

    model.compile(
        optimizer=keras.optimizers.Adam(
            learning_rate=0.001
        ),
        loss="binary_crossentropy",
        metrics=[keras.metrics.AUC(name="auc")]
    )

    early_stopping = keras.callbacks.EarlyStopping(
        monitor="val_auc",
        mode="max",
        patience=5,
        restore_best_weights=True
    )

    model.fit(
        X_inner,
        y_inner.to_numpy(),
        validation_data=(
            X_early,
            y_early.to_numpy()
        ),
        epochs=30,
        batch_size=1024,
        callbacks=[early_stopping],
        verbose=0
    )

    probabilities = model.predict(
        X_val,
        batch_size=2048,
        verbose=0
    ).ravel()

    return probabilities


# Configure five-fold cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

results = []

oof = pd.DataFrame({
    "id": employee_ids,
    "attrition": y_train.to_numpy()
})

model_names = list(models.keys()) + [
    "Artificial Neural Network"
]

# Cross-validation loop
for fold, (train_idx, val_idx) in enumerate(
        cv.split(X_train, y_train), start=1):

    print(f"\n========== FOLD {fold} ==========")

    X_fit = X_train.iloc[train_idx]
    y_fit = y_train.iloc[train_idx]

    X_val = X_train.iloc[val_idx]
    y_val = y_train.iloc[val_idx]

    oof.loc[val_idx, "Fold"] = fold

    for model_name in model_names:

        print(f"\nTraining: {model_name}")

        start = time.perf_counter()

        if model_name == "Artificial Neural Network":

            probabilities = train_ann_fold(
                X_fit, y_fit, X_val, fold
            )

        else:

            model = clone(models[model_name])

            model.fit(X_fit, y_fit)

            probabilities = model.predict_proba(
                X_val
            )[:, 1]

            del model

        elapsed = time.perf_counter() - start

        predictions = (
            probabilities >= 0.5
        ).astype(int)

        metrics = {
            "Model": model_name,
            "Fold": fold,
            "Accuracy": accuracy_score(
                y_val, predictions
            ),
            "Precision": precision_score(
                y_val, predictions, zero_division=0
            ),
            "Recall": recall_score(
                y_val, predictions, zero_division=0
            ),
            "F1 Score": f1_score(
                y_val, predictions, zero_division=0
            ),
            "ROC AUC": roc_auc_score(
                y_val, probabilities
            ),
            "Average Precision":
                average_precision_score(
                    y_val, probabilities
                ),
            "Runtime Seconds": elapsed
        }

        results.append(metrics)

        oof.loc[val_idx, model_name] = probabilities

        print(f"ROC-AUC: {metrics['ROC AUC']:.6f}")
        print(f"F1 Score: {metrics['F1 Score']:.6f}")

        # Save partial results after every experiment
        pd.DataFrame(results).to_csv(
            METRICS_DIR / "cross_validation_results.csv",
            index=False
        )

        gc.collect()


# Summarize the cross-validation results
results_df = pd.DataFrame(results)

summary = results_df.groupby("Model").agg(
    Mean_Accuracy=("Accuracy", "mean"),
    Mean_Precision=("Precision", "mean"),
    Mean_Recall=("Recall", "mean"),
    Mean_F1=("F1 Score", "mean"),
    Mean_ROC_AUC=("ROC AUC", "mean"),
    Std_ROC_AUC=("ROC AUC", "std"),
    Mean_Average_Precision=(
        "Average Precision", "mean"
    )
).sort_values(
    "Mean_ROC_AUC", ascending=False
)

summary.to_csv(
    METRICS_DIR / "cross_validation_summary.csv"
)

# Out-of-fold predictions for threshold optimization
oof.to_csv(
    METRICS_DIR / "oof_predictions.csv",
    index=False
)

print("\nCROSS-VALIDATION SUMMARY")
print(summary.to_string())

print("\nCross-validation completed successfully.")