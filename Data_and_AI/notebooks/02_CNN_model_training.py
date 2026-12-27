# %%
# Standard library imports for OS operations, serialization, randomness, and file paths
import os
import json
import pickle
import random
import warnings
import joblib
from pathlib import Path

# Core scientific computing and visualization libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf

# Scikit-learn evaluation metrics and class weighting utilities
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)
from sklearn.utils.class_weight import compute_class_weight

# Suppress non-critical FutureWarnings to keep notebook logs readable
warnings.filterwarnings("ignore", category=FutureWarning)

# Print runtime environment diagnostics (TensorFlow version, working directory, GPUs)
print("TensorFlow version:", tf.__version__)
print("Working directory:", Path.cwd())
print("GPU devices:", tf.config.list_physical_devices("GPU"))

# %%
# Global training hyperparameters and reproducibility settings
SEED = 42
BATCH_SIZE = 256
EPOCHS = 50
LEARNING_RATE = 1e-3
EARLY_STOPPING_PATIENCE = 8
REDUCE_LR_PATIENCE = 3

# Seed Python, NumPy, and TensorFlow RNGs for deterministic runs
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# Define project directories for processed data, saved models, and experiment outputs
DATA_DIR = Path("../data/processed_data")
MODEL_DIR = Path("../saved_models")
RESULTS_DIR = Path("../results/LSTM")

# Create output directories if they do not already exist
MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Dataset split paths
TRAIN_PATH = DATA_DIR / "train_processed.csv"
VAL_PATH = DATA_DIR / "validation_processed.csv"
TEST_PATH = DATA_DIR / "test_processed.csv"

# Preprocessing artifact paths generated during data preparation
ENCODER_PATH = MODEL_DIR / "encoder.pkl"
CLASS_WEIGHTS_PATH = MODEL_DIR / "class_weights.pkl"
FEATURE_COLUMNS_PATH = MODEL_DIR / "feature_columns.pkl"

# Model checkpoint and final exported model paths
CHECKPOINT_PATH = MODEL_DIR / "best_lstm_checkpoint.keras"
FINAL_MODEL_PATH = MODEL_DIR / "best_lstm_model.keras"

# Expected CICIoT23 tabular schema dimensions
N_FEATURES_EXPECTED = 46
N_CLASSES_EXPECTED = 34

# Log resolved directory paths
print("DATA_DIR:", DATA_DIR.resolve())
print("MODEL_DIR:", MODEL_DIR.resolve())
print("RESULTS_DIR:", RESULTS_DIR.resolve())

# %%
# Verify all required dataset files and serialized artifacts exist before loading
required_files = [
    TRAIN_PATH, VAL_PATH, TEST_PATH,
    ENCODER_PATH, CLASS_WEIGHTS_PATH, FEATURE_COLUMNS_PATH
]

missing_files = [str(p.resolve()) for p in required_files if not p.exists()]

if missing_files:
    raise FileNotFoundError(
        "Missing required files:\n" + "\n".join(missing_files)
    )

print("All required data and artifact files are available.")

# %%

# ==========================================
# Load Preprocessing Artifacts
# ==========================================

# Load fitted label encoder, precomputed class weights, and ordered feature list
label_encoder = joblib.load(ENCODER_PATH)

class_weights_dict = joblib.load(CLASS_WEIGHTS_PATH)

feature_columns = joblib.load(FEATURE_COLUMNS_PATH)

# Extract class names and total number of target classes
class_names = list(label_encoder.classes_)
n_classes = len(class_names)

print("Artifacts loaded successfully!")

print("Number of features:", len(feature_columns))
print("Number of classes:", n_classes)

print("First classes:", class_names[:5])
print("Number of class weights:", len(class_weights_dict))
print("First weight entries:", list(class_weights_dict.items())[:5])

# Enforce expected schema and class-weight key coverage
assert len(feature_columns) == 46
assert n_classes == 34

assert set(class_weights_dict.keys()) == set(range(34))

print("\nAll artifact checks passed successfully!")

# %%
# Load preprocessed train and validation splits into memory
train_df = pd.read_csv(TRAIN_PATH)
val_df = pd.read_csv(VAL_PATH)

# Expected column order: 46 scaled features followed by encoded target label
expected_columns = feature_columns + ["label"]

# Validate column parity, ordering, and absence of missing values
for split_name, frame in [("Train", train_df), ("Validation", val_df)]:
    if list(frame.columns) != expected_columns:
        raise ValueError(
            f"{split_name} columns/order do not match feature_columns + label."
        )
    if frame.isna().any().any():
        raise ValueError(f"{split_name} contains missing values.")

print("Train shape:", train_df.shape)
print("Validation shape:", val_df.shape)
print("Train classes:", train_df["label"].nunique())
print("Validation classes:", val_df["label"].nunique())

# %%
# Extract feature matrices (float32 for memory efficiency)
X_train = train_df[feature_columns].to_numpy(dtype=np.float32)
X_val = val_df[feature_columns].to_numpy(dtype=np.float32)

# Labels are already integer-encoded (0 to 33)
y_train = train_df["label"].to_numpy(dtype=np.int32)
y_val = val_df["label"].to_numpy(dtype=np.int32)

# Verify feature dimensions
assert X_train.shape[1] == 46
assert X_val.shape[1] == 46

# Verify encoded class IDs are within valid range
assert y_train.min() >= 0 and y_train.max() < n_classes
assert y_val.min() >= 0 and y_val.max() < n_classes

print("Data loaded and verified successfully!")
print("X_train:", X_train.shape)
print("y_train:", y_train.shape)
print("X_val:", X_val.shape)
print("y_val:", y_val.shape)

print("\nUnique training classes:", len(np.unique(y_train)))
print("Unique validation classes:", len(np.unique(y_val)))

# %%
# Reshape tabular features into (samples, timesteps=46, channels=1) for LSTM input
X_train = X_train.reshape(-1, 46, 1)
X_val = X_val.reshape(-1, 46, 1)

print("LSTM input shapes:")
print("X_train:", X_train.shape)
print("X_val:", X_val.shape)

assert X_train.shape[1:] == (46, 1)
assert X_val.shape[1:] == (46, 1)

# %%
# Map per-class weights to per-sample weights for the training set

sample_weights = np.array(
    [class_weights_dict[int(class_id)] for class_id in y_train],
    dtype=np.float32
)

print("Sample weights generated successfully!")
print("Sample weights shape:", sample_weights.shape)
print("Minimum weight:", sample_weights.min())
print("Maximum weight:", sample_weights.max())
print("Mean weight:", sample_weights.mean())

# Verify sample weight length, finiteness, and positivity
assert len(sample_weights) == len(y_train)
assert np.all(np.isfinite(sample_weights))
assert np.all(sample_weights > 0)

# %%
# Defensive reshape check in case input arrays are still 2D

if X_train.ndim == 2:
    X_train = X_train.reshape(-1, 46, 1)

if X_val.ndim == 2:
    X_val = X_val.reshape(-1, 46, 1)

print("LSTM data shapes:")
print("X_train:", X_train.shape)
print("X_val:", X_val.shape)
print("y_train:", y_train.shape)
print("y_val:", y_val.shape)

# Verify tensor shapes and sample alignment between X and y
assert X_train.shape[1:] == (46, 1)
assert X_val.shape[1:] == (46, 1)

assert X_train.shape[0] == y_train.shape[0]
assert X_val.shape[0] == y_val.shape[0]

print("\nLSTM input data verified successfully!")

# %%
# Re-verify sample weights alignment and numerical validity

print("Sample weights information:")
print("Shape:", sample_weights.shape)
print("Minimum:", sample_weights.min())
print("Maximum:", sample_weights.max())
print("Mean:", sample_weights.mean())

assert sample_weights.shape[0] == y_train.shape[0]
assert np.all(np.isfinite(sample_weights))
assert np.all(sample_weights > 0)

print("\nSample weights verified successfully!")

# %%
# Build tf.data pipelines for shuffled, batched, prefetched training and evaluation

BATCH_SIZE = 256
AUTOTUNE = tf.data.AUTOTUNE

# Training dataset includes sample weights for class-imbalance mitigation
train_dataset = tf.data.Dataset.from_tensor_slices(
    (X_train, y_train, sample_weights)
)

train_dataset = (
    train_dataset
    .shuffle(
        buffer_size=min(len(X_train), 20000),
        seed=42,
        reshuffle_each_iteration=True
    )
    .batch(BATCH_SIZE)
    .prefetch(AUTOTUNE)
)

# Validation dataset does not use sample weights
val_dataset = tf.data.Dataset.from_tensor_slices(
    (X_val, y_val)
)

val_dataset = (
    val_dataset
    .batch(BATCH_SIZE)
    .prefetch(AUTOTUNE)
)

print("TensorFlow datasets created successfully!")
print("Batch size:", BATCH_SIZE)
print("Training batches:", tf.data.experimental.cardinality(train_dataset).numpy())
print("Validation batches:", tf.data.experimental.cardinality(val_dataset).numpy())

# %%
# Define and compile the stacked LSTM classifier

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input,
    LSTM,
    Dense,
    Dropout
)

model = Sequential([
    Input(shape=(46, 1)),

    # First recurrent layer returns full sequence for stacking
    LSTM(
        64,
        return_sequences=True,
        name="lstm_1"
    ),

    Dropout(0.25),

    # Second recurrent layer summarizes sequence into a fixed vector
    LSTM(
        32,
        name="lstm_2"
    ),

    Dropout(0.30),

    # Dense classification head with ReLU activation
    Dense(
        64,
        activation="relu",
        name="dense_hidden"
    ),

    Dropout(0.25),

    # Softmax output layer over all 34 CICIoT23 classes
    Dense(
        n_classes,
        activation="softmax",
        name="output"
    )
])

# Compile with Adam optimizer and integer-target cross-entropy loss
model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["sparse_categorical_accuracy"]
)

model.summary()

# %%
# Smoke-test forward pass to confirm output shape and probability normalization

sample_input = X_train[:4]

sample_output = model.predict(
    sample_input,
    verbose=0
)

print("Input shape:", sample_input.shape)
print("Output shape:", sample_output.shape)

print("\nProbability sums:")
print(np.sum(sample_output, axis=1))

assert sample_output.shape == (4, n_classes)
assert np.allclose(
    np.sum(sample_output, axis=1),
    1.0,
    atol=1e-5
)

print("\nModel architecture verified successfully!")

# %%
# Configure training callbacks for checkpointing, early stopping, and LR scheduling

from tensorflow.keras.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    ReduceLROnPlateau
)

from pathlib import Path

LSTM_RESULTS_DIR = Path("../results/LSTM")
LSTM_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

LSTM_MODEL_DIR = Path("../saved_models")
LSTM_MODEL_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINT_PATH = LSTM_MODEL_DIR / "best_lstm_checkpoint.keras"
FINAL_MODEL_PATH = LSTM_MODEL_DIR / "best_lstm_model.keras"

callbacks = [

    # Save weights only when validation loss improves
    ModelCheckpoint(
        filepath=str(CHECKPOINT_PATH),
        monitor="val_loss",
        save_best_only=True,
        mode="min",
        verbose=1
    ),

    # Stop training early if validation loss stagnates and restore best weights
    EarlyStopping(
        monitor="val_loss",
        patience=8,
        restore_best_weights=True,
        verbose=1
    ),

    # Halve learning rate when validation loss plateaus
    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        min_lr=1e-6,
        verbose=1
    )
]

print("Callbacks configured successfully!")

# %%
# Train the LSTM model

EPOCHS = 50

history = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=1
)

print("\nLSTM training completed successfully!")

# %%
# Reload the best saved checkpoint and export it as the final model artifact

if not CHECKPOINT_PATH.exists():
    raise FileNotFoundError(
        f"Best checkpoint not found: {CHECKPOINT_PATH}"
    )

model = tf.keras.models.load_model(
    str(CHECKPOINT_PATH)
)

# Save final best model
model.save(str(FINAL_MODEL_PATH))

print("Best LSTM model loaded and saved successfully!")
print("Model path:", FINAL_MODEL_PATH.resolve())

# %%
# Export epoch-by-epoch training history and print headline metrics

history_df = pd.DataFrame(history.history)

history_path = LSTM_RESULTS_DIR / "lstm_training_history.csv"

history_df.to_csv(
    history_path,
    index=False
)

print("Training history saved:", history_path)

print("\nBest training accuracy:",
      history_df["sparse_categorical_accuracy"].max())

print("Best validation accuracy:",
      history_df["val_sparse_categorical_accuracy"].max())

print("Best validation loss:",
      history_df["val_loss"].min())

# %%
# Plot and save training/validation accuracy and loss curves

import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Accuracy curve
axes[0].plot(
    history.history["sparse_categorical_accuracy"],
    label="Training Accuracy"
)

axes[0].plot(
    history.history["val_sparse_categorical_accuracy"],
    label="Validation Accuracy"
)

axes[0].set_title("LSTM Accuracy")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Accuracy")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Loss curve
axes[1].plot(
    history.history["loss"],
    label="Training Loss"
)

axes[1].plot(
    history.history["val_loss"],
    label="Validation Loss"
)

axes[1].set_title("LSTM Loss")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Loss")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()

plot_path = LSTM_RESULTS_DIR / "lstm_training_curves.png"

plt.savefig(
    plot_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Training curves saved:", plot_path)

# %%
# Import scikit-learn metric functions for validation and test evaluation

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

print("Evaluation metrics imported successfully!")

# %%
# Run inference on the validation dataset (dropping labels from tuples)

X_val_dataset = val_dataset.map(
    lambda features, labels: features
)

y_val_pred_prob = model.predict(
    X_val_dataset,
    verbose=1
)

# Convert class probabilities to predicted class indices
y_val_pred = np.argmax(
    y_val_pred_prob,
    axis=1
)

print("Validation prediction completed!")
print("Predictions shape:", y_val_pred.shape)

assert len(y_val_pred) == len(y_val)

# %%
# Compute overall, macro-averaged, and weighted validation metrics

validation_metrics = {
    "accuracy": accuracy_score(y_val, y_val_pred),

    "macro_precision": precision_score(
        y_val, y_val_pred,
        average="macro",
        zero_division=0
    ),

    "macro_recall": recall_score(
        y_val, y_val_pred,
        average="macro",
        zero_division=0
    ),

    "macro_f1": f1_score(
        y_val, y_val_pred,
        average="macro",
        zero_division=0
    ),

    "weighted_precision": precision_score(
        y_val, y_val_pred,
        average="weighted",
        zero_division=0
    ),

    "weighted_recall": recall_score(
        y_val, y_val_pred,
        average="weighted",
        zero_division=0
    ),

    "weighted_f1": f1_score(
        y_val, y_val_pred,
        average="weighted",
        zero_division=0
    )
}

print("LSTM Validation Results")
print("=" * 45)

for metric, value in validation_metrics.items():
    print(f"{metric:25s}: {value:.6f}")

# %%
# Generate and save the per-class validation classification report

val_report = classification_report(
    y_val,
    y_val_pred,
    labels=np.arange(n_classes),
    target_names=class_names,
    output_dict=True,
    zero_division=0
)

val_report_df = pd.DataFrame(val_report).transpose()

val_report_path = (
    LSTM_RESULTS_DIR / "lstm_validation_classification_report.csv"
)

val_report_df.to_csv(val_report_path)

print("Validation classification report saved:")
print(val_report_path)

display(val_report_df.head(10))

# %%
# Compute, row-normalize, plot, and save the validation confusion matrix

val_cm = confusion_matrix(
    y_val,
    y_val_pred,
    labels=np.arange(n_classes)
)

# Normalize each row by its true class total (safely handling zero-sum rows)
val_cm_normalized = np.divide(
    val_cm.astype(np.float64),
    val_cm.sum(axis=1, keepdims=True),
    out=np.zeros_like(val_cm, dtype=np.float64),
    where=val_cm.sum(axis=1, keepdims=True) != 0
)

plt.figure(figsize=(18, 15))

sns.heatmap(
    val_cm_normalized,
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.title("LSTM - Validation Normalized Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("True Class")
plt.xticks(rotation=90)
plt.yticks(rotation=0)
plt.tight_layout()

val_cm_path = (
    LSTM_RESULTS_DIR / "lstm_validation_confusion_matrix.png"
)

plt.savefig(
    val_cm_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Validation confusion matrix saved:", val_cm_path)

# %%
# Verify that the preprocessed test CSV exists before chunked inference

from pathlib import Path

TEST_PROCESSED_PATH = Path(
    "../data/processed_data/test_processed.csv"
)

assert TEST_PROCESSED_PATH.exists(), (
    f"Test dataset not found: {TEST_PROCESSED_PATH.resolve()}"
)

print("Test dataset found successfully!")
print("Path:", TEST_PROCESSED_PATH.resolve())

# %%
# Stream test_processed.csv in chunks to run memory-safe LSTM inference

CHUNK_SIZE = 100_000

y_test_all = []
y_test_pred_all = []

test_chunks = pd.read_csv(
    TEST_PROCESSED_PATH,
    chunksize=CHUNK_SIZE
)

total_chunks = 0

for chunk in test_chunks:

    # Extract scaled input features
    X_chunk = chunk[feature_columns].to_numpy(
        dtype=np.float32
    )

    # Extract already encoded ground-truth labels
    y_chunk = chunk["label"].to_numpy(
        dtype=np.int32
    )

    # Reshape chunk for LSTM input
    X_chunk = X_chunk.reshape(-1, 46, 1)

    # Predict class probabilities and take argmax
    predictions = model.predict(
        X_chunk,
        batch_size=BATCH_SIZE,
        verbose=0
    )

    y_pred_chunk = np.argmax(
        predictions,
        axis=1
    )

    # Accumulate chunk ground truth and predictions
    y_test_all.append(y_chunk)
    y_test_pred_all.append(y_pred_chunk)

    total_chunks += 1

    print(
        f"Processed chunk {total_chunks} "
        f"- Samples: {len(y_chunk):,}"
    )

# Concatenate all chunks into full test arrays
y_test = np.concatenate(y_test_all)
y_test_pred = np.concatenate(y_test_pred_all)

print("\nTest prediction completed!")
print("Total chunks:", total_chunks)
print("Test samples:", len(y_test))
print("Predictions:", len(y_test_pred))

assert len(y_test) == len(y_test_pred)

# %%
# Compute overall, macro-averaged, and weighted test metrics

test_metrics = {
    "accuracy": accuracy_score(y_test, y_test_pred),

    "macro_precision": precision_score(
        y_test, y_test_pred,
        average="macro",
        zero_division=0
    ),

    "macro_recall": recall_score(
        y_test, y_test_pred,
        average="macro",
        zero_division=0
    ),

    "macro_f1": f1_score(
        y_test, y_test_pred,
        average="macro",
        zero_division=0
    ),

    "weighted_precision": precision_score(
        y_test, y_test_pred,
        average="weighted",
        zero_division=0
    ),

    "weighted_recall": recall_score(
        y_test, y_test_pred,
        average="weighted",
        zero_division=0
    ),

    "weighted_f1": f1_score(
        y_test, y_test_pred,
        average="weighted",
        zero_division=0
    )
}

print("LSTM Test Results")
print("=" * 45)

for metric, value in test_metrics.items():
    print(f"{metric:25s}: {value:.6f}")

# %%
# Generate and save the per-class test classification report

test_report = classification_report(
    y_test,
    y_test_pred,
    labels=np.arange(n_classes),
    target_names=class_names,
    output_dict=True,
    zero_division=0
)

test_report_df = pd.DataFrame(test_report).transpose()

test_report_path = (
    LSTM_RESULTS_DIR / "lstm_test_classification_report.csv"
)

test_report_df.to_csv(test_report_path)

print("Test classification report saved:")
print(test_report_path)

display(test_report_df.head(10))

# %%
# Compute, row-normalize, plot, and save the test confusion matrix

test_cm = confusion_matrix(
    y_test,
    y_test_pred,
    labels=np.arange(n_classes)
)

# Normalize each row by its true class total (safely handling zero-sum rows)
test_cm_normalized = np.divide(
    test_cm.astype(np.float64),
    test_cm.sum(axis=1, keepdims=True),
    out=np.zeros_like(test_cm, dtype=np.float64),
    where=test_cm.sum(axis=1, keepdims=True) != 0
)

plt.figure(figsize=(18, 15))

sns.heatmap(
    test_cm_normalized,
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.title("LSTM - Test Normalized Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("True Class")
plt.xticks(rotation=90)
plt.yticks(rotation=0)
plt.tight_layout()

test_cm_path = (
    LSTM_RESULTS_DIR / "lstm_test_confusion_matrix.png"
)

plt.savefig(
    test_cm_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Test confusion matrix saved:", test_cm_path)

# %%
# Serialize experiment configuration, metrics, and methodological notes to JSON

experiment_summary = {
    "model_name": "LSTM",

    "architecture": {
        "input_shape": [46, 1],
        "lstm_1_units": 64,
        "lstm_2_units": 32,
        "dense_units": 64,
        "output_classes": n_classes,
        "dropout_rates": [0.25, 0.30, 0.25]
    },

    "training_configuration": {
        "epochs_requested": EPOCHS,
        "epochs_completed": len(history.history["loss"]),
        "batch_size": BATCH_SIZE,
        "learning_rate": 0.001,
        "optimizer": "Adam",
        "loss": "Sparse Categorical Crossentropy",
        "class_weighting": True,
        "smote_applied": False
    },

    "validation_metrics": {
        key: float(value)
        for key, value in validation_metrics.items()
    },

    "test_metrics": {
        key: float(value)
        for key, value in test_metrics.items()
    },

    "methodological_note": (
        "The 46 tabular features are treated as a pseudo-sequence "
        "by the LSTM. They do not represent genuine temporal "
        "observations or consecutive network packets."
    )
}

summary_path = (
    LSTM_RESULTS_DIR / "lstm_experiment_summary.json"
)

with open(summary_path, "w", encoding="utf-8") as file:
    json.dump(
        experiment_summary,
        file,
        indent=4,
        ensure_ascii=False
    )

print("Experiment summary saved successfully!")
print(summary_path)

# %%
# Verify that all expected LSTM output artifacts were created

expected_files = [
    FINAL_MODEL_PATH,
    history_path,
    plot_path,
    val_report_path,
    val_cm_path,
    test_report_path,
    test_cm_path,
    summary_path
]

print("LSTM OUTPUT FILES")
print("=" * 55)

all_files_exist = True

for file_path in expected_files:

    exists = file_path.exists()

    print(
        f"{'OK' if exists else 'MISSING'}: "
        f"{file_path.name}"
    )

    if not exists:
        all_files_exist = False

assert all_files_exist, "Some LSTM output files are missing!"

print("\nAll LSTM output files verified successfully!")
