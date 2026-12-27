# %%
import os
import json
import pickle
import random
import warnings
import joblib
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)
from sklearn.utils.class_weight import compute_class_weight

warnings.filterwarnings("ignore", category=FutureWarning)

print("TensorFlow version:", tf.__version__)
print("Working directory:", Path.cwd())
print("GPU devices:", tf.config.list_physical_devices("GPU"))

# %%
SEED = 42
BATCH_SIZE = 256
EPOCHS = 50
LEARNING_RATE = 1e-3
EARLY_STOPPING_PATIENCE = 8
REDUCE_LR_PATIENCE = 3

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

DATA_DIR = Path("../data/processed_data")
MODEL_DIR = Path("../saved_models")
RESULTS_DIR = Path("../results/LSTM")

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_PATH = DATA_DIR / "train_processed.csv"
VAL_PATH = DATA_DIR / "validation_processed.csv"
TEST_PATH = DATA_DIR / "test_processed.csv"

ENCODER_PATH = MODEL_DIR / "encoder.pkl"
CLASS_WEIGHTS_PATH = MODEL_DIR / "class_weights.pkl"
FEATURE_COLUMNS_PATH = MODEL_DIR / "feature_columns.pkl"

CHECKPOINT_PATH = MODEL_DIR / "best_lstm_checkpoint.keras"
FINAL_MODEL_PATH = MODEL_DIR / "best_lstm_model.keras"

N_FEATURES_EXPECTED = 46
N_CLASSES_EXPECTED = 34

print("DATA_DIR:", DATA_DIR.resolve())
print("MODEL_DIR:", MODEL_DIR.resolve())
print("RESULTS_DIR:", RESULTS_DIR.resolve())

# %%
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

label_encoder = joblib.load(ENCODER_PATH)

class_weights_dict = joblib.load(CLASS_WEIGHTS_PATH)

feature_columns = joblib.load(FEATURE_COLUMNS_PATH)

class_names = list(label_encoder.classes_)
n_classes = len(class_names)

print("Artifacts loaded successfully!")

print("Number of features:", len(feature_columns))
print("Number of classes:", n_classes)

print("First classes:", class_names[:5])
print("Number of class weights:", len(class_weights_dict))
print("First weight entries:", list(class_weights_dict.items())[:5])


assert len(feature_columns) == 46
assert n_classes == 34

assert set(class_weights_dict.keys()) == set(range(34))

print("\nAll artifact checks passed successfully!")

# %%
train_df = pd.read_csv(TRAIN_PATH)
val_df = pd.read_csv(VAL_PATH)

expected_columns = feature_columns + ["label"]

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
# Extract features
X_train = train_df[feature_columns].to_numpy(dtype=np.float32)
X_val = val_df[feature_columns].to_numpy(dtype=np.float32)

# Labels are already encoded (0 to 33)
y_train = train_df["label"].to_numpy(dtype=np.int32)
y_val = val_df["label"].to_numpy(dtype=np.int32)

# Verify dimensions
assert X_train.shape[1] == 46
assert X_val.shape[1] == 46

# Verify class IDs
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
# Reshape data for LSTM
X_train = X_train.reshape(-1, 46, 1)
X_val = X_val.reshape(-1, 46, 1)

print("LSTM input shapes:")
print("X_train:", X_train.shape)
print("X_val:", X_val.shape)

assert X_train.shape[1:] == (46, 1)
assert X_val.shape[1:] == (46, 1)

# %%
# Calculate sample weights using numeric class IDs

sample_weights = np.array(
    [class_weights_dict[int(class_id)] for class_id in y_train],
    dtype=np.float32
)

print("Sample weights generated successfully!")
print("Sample weights shape:", sample_weights.shape)
print("Minimum weight:", sample_weights.min())
print("Maximum weight:", sample_weights.max())
print("Mean weight:", sample_weights.mean())

assert len(sample_weights) == len(y_train)
assert np.all(np.isfinite(sample_weights))
assert np.all(sample_weights > 0)

# %%
# Reshape data for LSTM

if X_train.ndim == 2:
    X_train = X_train.reshape(-1, 46, 1)

if X_val.ndim == 2:
    X_val = X_val.reshape(-1, 46, 1)

print("LSTM data shapes:")
print("X_train:", X_train.shape)
print("X_val:", X_val.shape)
print("y_train:", y_train.shape)
print("y_val:", y_val.shape)

# Verify shapes
assert X_train.shape[1:] == (46, 1)
assert X_val.shape[1:] == (46, 1)

assert X_train.shape[0] == y_train.shape[0]
assert X_val.shape[0] == y_val.shape[0]

print("\nLSTM input data verified successfully!")

# %%
# Verify sample weights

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
# TensorFlow Dataset configuration

BATCH_SIZE = 256
AUTOTUNE = tf.data.AUTOTUNE

# Training dataset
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

# Validation dataset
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
# Build LSTM model

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input,
    LSTM,
    Dense,
    Dropout
)

model = Sequential([
    Input(shape=(46, 1)),

    LSTM(
        64,
        return_sequences=True,
        name="lstm_1"
    ),

    Dropout(0.25),

    LSTM(
        32,
        name="lstm_2"
    ),

    Dropout(0.30),

    Dense(
        64,
        activation="relu",
        name="dense_hidden"
    ),

    Dropout(0.25),

    Dense(
        n_classes,
        activation="softmax",
        name="output"
    )
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["sparse_categorical_accuracy"]
)

model.summary()

# %%
# Test model output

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
# Training callbacks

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

    ModelCheckpoint(
        filepath=str(CHECKPOINT_PATH),
        monitor="val_loss",
        save_best_only=True,
        mode="min",
        verbose=1
    ),

    EarlyStopping(
        monitor="val_loss",
        patience=8,
        restore_best_weights=True,
        verbose=1
    ),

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
# Train LSTM model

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
# Load the best checkpoint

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
# Save training history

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
# Plot training and validation curves

import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Accuracy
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

# Loss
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
# Evaluation metrics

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
# Predict validation dataset

X_val_dataset = val_dataset.map(
    lambda features, labels: features
)

y_val_pred_prob = model.predict(
    X_val_dataset,
    verbose=1
)

y_val_pred = np.argmax(
    y_val_pred_prob,
    axis=1
)

print("Validation prediction completed!")
print("Predictions shape:", y_val_pred.shape)

assert len(y_val_pred) == len(y_val)

# %%
# Calculate validation metrics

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
# Generate validation classification report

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
# Generate normalized validation confusion matrix

val_cm = confusion_matrix(
    y_val,
    y_val_pred,
    labels=np.arange(n_classes)
)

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
# Verify test dataset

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
# Chunk-based prediction on test dataset

CHUNK_SIZE = 100_000

y_test_all = []
y_test_pred_all = []

test_chunks = pd.read_csv(
    TEST_PROCESSED_PATH,
    chunksize=CHUNK_SIZE
)

total_chunks = 0

for chunk in test_chunks:

    # Extract features
    X_chunk = chunk[feature_columns].to_numpy(
        dtype=np.float32
    )

    # Extract already encoded labels
    y_chunk = chunk["label"].to_numpy(
        dtype=np.int32
    )

    # Reshape for LSTM
    X_chunk = X_chunk.reshape(-1, 46, 1)

    # Predict
    predictions = model.predict(
        X_chunk,
        batch_size=BATCH_SIZE,
        verbose=0
    )

    y_pred_chunk = np.argmax(
        predictions,
        axis=1
    )

    # Store results
    y_test_all.append(y_chunk)
    y_test_pred_all.append(y_pred_chunk)

    total_chunks += 1

    print(
        f"Processed chunk {total_chunks} "
        f"- Samples: {len(y_chunk):,}"
    )

# Concatenate all predictions
y_test = np.concatenate(y_test_all)
y_test_pred = np.concatenate(y_test_pred_all)

print("\nTest prediction completed!")
print("Total chunks:", total_chunks)
print("Test samples:", len(y_test))
print("Predictions:", len(y_test_pred))

assert len(y_test) == len(y_test_pred)

# %%
# Calculate test metrics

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
# Generate test classification report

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
# Generate normalized test confusion matrix

test_cm = confusion_matrix(
    y_test,
    y_test_pred,
    labels=np.arange(n_classes)
)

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
# Save LSTM experiment summary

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
# Verify all LSTM output files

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


