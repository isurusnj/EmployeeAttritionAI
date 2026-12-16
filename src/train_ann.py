from pathlib import Path
import time

import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.model_selection import train_test_split

from preprocessing import (
    prepare_data,
    create_preprocessor,
    split_data
)

from evaluate import evaluate_model

BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_DIR = BASE_DIR / "models"
CHART_DIR = BASE_DIR / "results" / "charts"
METRICS_DIR = BASE_DIR / "results" / "metrics"

for directory in [MODEL_DIR, CHART_DIR, METRICS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Set random seed
tf.keras.utils.set_random_seed(42)

# Load training dataset
df = pd.read_csv(BASE_DIR / "data" / "train.csv")

# Prepare features and target
X, y = prepare_data(df)

# Identical outer validation split
X_train, X_val, y_train, y_val = split_data(X, y)

# Inner validation split for early stopping
X_fit, X_early, y_fit, y_early = train_test_split(
    X_train,
    y_train,
    test_size=0.10,
    random_state=42,
    stratify=y_train
)

print("ANN training records:", len(X_fit))
print("Early stopping records:", len(X_early))
print("Final validation records:", len(X_val))

start_time = time.time()

# Create and fit preprocessing pipeline
preprocessor = create_preprocessor(X_fit)

# Neural network requires dense input
preprocessor.set_params(sparse_threshold=0.0)

X_fit_processed = preprocessor.fit_transform(
    X_fit
).astype(np.float32)

X_early_processed = preprocessor.transform(
    X_early
).astype(np.float32)

X_val_processed = preprocessor.transform(
    X_val
).astype(np.float32)

# Define ANN architecture
model = keras.Sequential([
    layers.Input(
        shape=(X_fit_processed.shape[1],)
    ),
    layers.Dense(64, activation="relu"),
    layers.Dropout(0.2),
    layers.Dense(32, activation="relu"),
    layers.Dropout(0.1),
    layers.Dense(1, activation="sigmoid")
])

# Compile the neural network
model.compile(
    optimizer=keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="binary_crossentropy",
    metrics=[
        keras.metrics.BinaryAccuracy(
            name="accuracy"
        ),
        keras.metrics.AUC(name="auc")
    ]
)

model.summary()

# Configure early stopping
early_stopping = EarlyStopping(
    monitor="val_auc",
    mode="max",
    patience=5,
    restore_best_weights=True
)

# Train neural network
print("\nTraining Artificial Neural Network...")

history = model.fit(
    X_fit_processed,
    y_fit.to_numpy(),
    validation_data=(
        X_early_processed,
        y_early.to_numpy()
    ),
    epochs=30,
    batch_size=1024,
    callbacks=[early_stopping],
    verbose=1
)

training_time = time.time() - start_time


# Adapter for our existing evaluation module
class KerasModelAdapter:

    def __init__(self, keras_model):
        self.model = keras_model

    def predict_proba(self, X):

        probabilities = self.model.predict(
            X,
            batch_size=2048,
            verbose=0
        ).ravel()

        return np.column_stack([
            1 - probabilities,
            probabilities
        ])

    def predict(self, X):

        probabilities = self.predict_proba(X)[:, 1]

        return (probabilities >= 0.5).astype(int)


# Evaluate ANN using the untouched validation set
adapter = KerasModelAdapter(model)

evaluate_model(
    model=adapter,
    X_val=X_val_processed,
    y_val=y_val,
    model_name="Artificial Neural Network",
    file_name="ann",
    training_time=training_time
)

# Save model and preprocessing separately
model.save(MODEL_DIR / "ann.keras")

joblib.dump(
    preprocessor,
    MODEL_DIR / "ann_preprocessor.joblib"
)

# Save training history
history_df = pd.DataFrame(history.history)

history_df.to_csv(
    METRICS_DIR / "ann_training_history.csv",
    index=False
)

# Plot training and validation loss
plt.figure(figsize=(8, 5))

plt.plot(history.history["loss"],
         label="Training Loss")

plt.plot(history.history["val_loss"],
         label="Validation Loss")

plt.title("ANN Training and Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Binary Cross-Entropy Loss")
plt.legend()
plt.tight_layout()

plt.savefig(
    CHART_DIR / "ann_loss_curve.png",
    dpi=300
)

plt.close()

# Plot training and validation AUC
plt.figure(figsize=(8, 5))

plt.plot(history.history["auc"],
         label="Training AUC")

plt.plot(history.history["val_auc"],
         label="Validation AUC")

plt.title("ANN Training and Validation AUC")
plt.xlabel("Epoch")
plt.ylabel("AUC")
plt.legend()
plt.tight_layout()

plt.savefig(
    CHART_DIR / "ann_auc_curve.png",
    dpi=300
)

plt.close()

print("\nANN model saved successfully.")