# %%
# ============================================
# 1. IMPORT LIBRARIES
# ============================================

import os
import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.tree import DecisionTreeClassifier, export_text

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

warnings.filterwarnings("ignore")

print("All libraries imported successfully!")

# %%
# ============================================
# 2. CONFIGURATION
# ============================================

SEED = 42

np.random.seed(SEED)

# Decision Tree hyperparameters
DEPTH_VALUES = list(range(2, 23))

MIN_SAMPLES_SPLIT = 20
MIN_SAMPLES_LEAF = 10

# Data processing
CHUNK_SIZE = 100_000

# General configuration
N_FEATURES = 46
EXPECTED_CLASSES = 34

print("Configuration initialized successfully!")

print("Random seed:", SEED)
print("Depth candidates:", DEPTH_VALUES)
print("Minimum samples split:", MIN_SAMPLES_SPLIT)
print("Minimum samples leaf:", MIN_SAMPLES_LEAF)
print("Chunk size:", CHUNK_SIZE)

# %%
# ============================================
# 3. DEFINE PROJECT PATHS
# ============================================

DATA_DIR = Path("../data/processed_data")

MODEL_DIR = Path("../saved_models")

RESULTS_DIR = Path("../results/Decision_Tree")

# Create output directories
MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Processed datasets
TRAIN_PATH = DATA_DIR / "train_processed.csv"

VAL_PATH = DATA_DIR / "validation_processed.csv"

TEST_PATH = DATA_DIR / "test_processed.csv"

# Preprocessing artifacts
ENCODER_PATH = MODEL_DIR / "encoder.pkl"

FEATURES_PATH = MODEL_DIR / "feature_columns.pkl"

# Model output
BEST_MODEL_PATH = MODEL_DIR / "dt_model.pkl"

# Results output
DEPTH_RESULTS_PATH = RESULTS_DIR / "dt_depth_results.csv"

SUMMARY_PATH = RESULTS_DIR / "dt_metrics.json"

print("Project paths configured successfully!")

print("Data directory:", DATA_DIR.resolve())
print("Model directory:", MODEL_DIR.resolve())
print("Results directory:", RESULTS_DIR.resolve())

# %%
# ============================================
# 4. VERIFY INPUT FILES
# ============================================

required_files = [
    TRAIN_PATH,
    VAL_PATH,
    TEST_PATH,
    ENCODER_PATH,
    FEATURES_PATH
]

print("Checking required files...")
print("=" * 50)

for file_path in required_files:

    if not file_path.exists():
        raise FileNotFoundError(
            f"Required file not found: {file_path.resolve()}"
        )

    print("OK:", file_path.name)

print("\nAll required files are available!")

# %%
# ============================================
# 5. LOAD PREPROCESSING ARTIFACTS
# ============================================

label_encoder = joblib.load(ENCODER_PATH)

feature_columns = joblib.load(FEATURES_PATH)

class_names = list(label_encoder.classes_)

n_classes = len(class_names)

n_features = len(feature_columns)

print("Artifacts loaded successfully!")

print("Number of features:", n_features)
print("Number of classes:", n_classes)

print("\nFirst classes:")
print(class_names[:5])

# Verify dimensions
assert n_features == N_FEATURES
assert n_classes == EXPECTED_CLASSES

# Verify unique classes
assert len(set(class_names)) == n_classes

print("\nAll artifact checks passed successfully!")

# %%
# ============================================
# 6. LOAD TRAINING DATA
# ============================================

train_df = pd.read_csv(TRAIN_PATH)

print("Training dataset loaded successfully!")

print("Training shape:", train_df.shape)

print("\nFirst rows:")
display(train_df.head())

# Verify columns
expected_columns = feature_columns + ["label"]

assert list(train_df.columns) == expected_columns

# Extract features
X_train = train_df[feature_columns].to_numpy(
    dtype=np.float32
)

# Labels are already encoded
y_train = train_df["label"].to_numpy(
    dtype=np.int32
)

print("\nTraining arrays:")
print("X_train:", X_train.shape)
print("y_train:", y_train.shape)

# Delete DataFrame to reduce memory usage
del train_df

# Verify dimensions and labels
assert X_train.shape[1] == n_features

assert len(X_train) == len(y_train)

assert y_train.min() >= 0
assert y_train.max() < n_classes

assert np.all(np.isfinite(X_train))

print("\nTraining data verified successfully!")

# %%
# ============================================
# 7. TRAINING CLASS DISTRIBUTION
# ============================================

train_distribution = pd.Series(
    y_train
).value_counts().sort_index()

train_distribution_df = pd.DataFrame({
    "Class_ID": np.arange(n_classes),
    "Class_Name": class_names,
    "Number_of_Samples": [
        train_distribution.get(i, 0)
        for i in range(n_classes)
    ]
})

train_distribution_df["Percentage"] = (
    train_distribution_df["Number_of_Samples"]
    / len(y_train)
) * 100

display(
    train_distribution_df.sort_values(
        "Number_of_Samples",
        ascending=False
    )
)

print("\nNumber of training classes:",
      len(train_distribution_df[
          train_distribution_df["Number_of_Samples"] > 0
      ]))

assert train_distribution_df[
    "Number_of_Samples"
].gt(0).all()

print("\nTraining distribution verified!")

# %%
# ============================================
# 8. EVALUATION HELPER FUNCTIONS
# ============================================

def metrics_from_confusion_matrix(cm):

    cm = np.asarray(cm, dtype=np.float64)

    true_positive = np.diag(cm)

    actual_count = cm.sum(axis=1)

    predicted_count = cm.sum(axis=0)

    precision = np.divide(
        true_positive,
        predicted_count,
        out=np.zeros_like(true_positive),
        where=predicted_count != 0
    )

    recall = np.divide(
        true_positive,
        actual_count,
        out=np.zeros_like(true_positive),
        where=actual_count != 0
    )

    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) != 0
    )

    total = cm.sum()

    accuracy = (
        true_positive.sum() / total
        if total > 0 else 0.0
    )

    weighted_precision = (
        np.sum(precision * actual_count) / total
        if total > 0 else 0.0
    )

    weighted_recall = (
        np.sum(recall * actual_count) / total
        if total > 0 else 0.0
    )

    weighted_f1 = (
        np.sum(f1 * actual_count) / total
        if total > 0 else 0.0
    )

    return {
        "accuracy": float(accuracy),

        "macro_precision": float(np.mean(precision)),

        "macro_recall": float(np.mean(recall)),

        "macro_f1": float(np.mean(f1)),

        "weighted_precision": float(weighted_precision),

        "weighted_recall": float(weighted_recall),

        "weighted_f1": float(weighted_f1)
    }


def evaluate_in_chunks(model, csv_path, chunk_size=100_000):

    cm = np.zeros(
        (n_classes, n_classes),
        dtype=np.int64
    )

    total_samples = 0

    start_time = time.time()

    for chunk_number, chunk in enumerate(
        pd.read_csv(csv_path, chunksize=chunk_size),
        start=1
    ):

        X_chunk = chunk[feature_columns].to_numpy(
            dtype=np.float32
        )

        y_chunk = chunk["label"].to_numpy(
            dtype=np.int32
        )

        predictions = model.predict(X_chunk)

        cm += confusion_matrix(
            y_chunk,
            predictions,
            labels=np.arange(n_classes)
        )

        total_samples += len(y_chunk)

        print(
            f"Processed chunk {chunk_number} "
            f"| Samples: {total_samples:,}"
        )

    elapsed_time = time.time() - start_time

    metrics = metrics_from_confusion_matrix(cm)

    metrics["samples"] = int(total_samples)

    metrics["inference_time_seconds"] = float(elapsed_time)

    return metrics, cm


print("Evaluation helper functions created successfully!")

# %%
# ============================================
# 9. VERIFY VALIDATION DATA
# ============================================

validation_rows = 0

validation_classes = set()

for chunk in pd.read_csv(
    VAL_PATH,
    chunksize=CHUNK_SIZE
):

    X_chunk = chunk[feature_columns].to_numpy(
        dtype=np.float32
    )

    y_chunk = chunk["label"].to_numpy(
        dtype=np.int32
    )

    assert X_chunk.shape[1] == n_features

    assert np.all(np.isfinite(X_chunk))

    assert y_chunk.min() >= 0
    assert y_chunk.max() < n_classes

    validation_rows += len(chunk)

    validation_classes.update(
        np.unique(y_chunk).tolist()
    )

print("Validation data verified successfully!")

print("Validation samples:", f"{validation_rows:,}")

print("Validation classes:", len(validation_classes))

assert len(validation_classes) == n_classes

# %%
# ============================================
# 10. DECISION TREE HYPERPARAMETER TUNING
# ============================================

depth_results = []

best_model = None

best_depth = None

best_macro_f1 = -1.0

best_validation_accuracy = -1.0

for depth in DEPTH_VALUES:

    print("\n" + "=" * 60)
    print(f"Training Decision Tree with max_depth={depth}")
    print("=" * 60)

    # Create model
    dt_model = DecisionTreeClassifier(
        criterion="gini",
        max_depth=depth,
        min_samples_split=MIN_SAMPLES_SPLIT,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        class_weight="balanced",
        random_state=SEED
    )

    # Training
    start_time = time.time()

    dt_model.fit(
        X_train,
        y_train
    )

    training_time = time.time() - start_time

    # Validation evaluation
    val_metrics, val_cm = evaluate_in_chunks(
        dt_model,
        VAL_PATH,
        CHUNK_SIZE
    )

    # Store results
    result = {
        "max_depth": depth,
        "training_time_seconds": training_time,
        "accuracy": val_metrics["accuracy"],
        "macro_precision": val_metrics["macro_precision"],
        "macro_recall": val_metrics["macro_recall"],
        "macro_f1": val_metrics["macro_f1"],
        "weighted_f1": val_metrics["weighted_f1"],
        "inference_time_seconds": val_metrics[
            "inference_time_seconds"
        ]
    }

    depth_results.append(result)

    print("\nValidation results:")
    print("Accuracy:", f"{val_metrics['accuracy']:.6f}")
    print("Macro-F1:", f"{val_metrics['macro_f1']:.6f}")
    print("Weighted-F1:", f"{val_metrics['weighted_f1']:.6f}")

    # Select best model using validation Macro-F1
    is_better = (
        val_metrics["macro_f1"] > best_macro_f1
        or (
            np.isclose(
                val_metrics["macro_f1"],
                best_macro_f1
            )
            and val_metrics["accuracy"] > best_validation_accuracy
        )
    )

    if is_better:

        best_macro_f1 = val_metrics["macro_f1"]

        best_validation_accuracy = val_metrics["accuracy"]

        best_depth = depth

        best_model = dt_model

        print("\nNew best model found!")

    else:

        del dt_model

    print("\nCurrent best depth:", best_depth)
    print("Current best Macro-F1:", f"{best_macro_f1:.6f}")


print("\n" + "=" * 60)
print("HYPERPARAMETER TUNING COMPLETED")
print("=" * 60)

print("Best depth:", best_depth)

print("Best Validation Macro-F1:",
      f"{best_macro_f1:.6f}")

print("Best Validation Accuracy:",
      f"{best_validation_accuracy:.6f}")

assert best_model is not None

# %%
# ============================================
# 11. SAVE HYPERPARAMETER RESULTS
# ============================================

depth_results_df = pd.DataFrame(depth_results)

depth_results_df = depth_results_df.sort_values(
    "max_depth"
).reset_index(drop=True)

depth_results_df.to_csv(
    DEPTH_RESULTS_PATH,
    index=False
)

print("Hyperparameter results saved successfully!")

display(depth_results_df)

print("\nSelected depth:", best_depth)

# %%
# ============================================
# 12. VISUALIZE DEPTH SELECTION
# ============================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(15, 5)
)

# Macro-F1
axes[0].plot(
    depth_results_df["max_depth"],
    depth_results_df["macro_f1"],
    marker="o",
    label="Validation Macro-F1"
)

axes[0].axvline(
    best_depth,
    linestyle="--",
    label=f"Best depth = {best_depth}"
)

axes[0].set_title("Decision Tree - Macro-F1 vs Max Depth")
axes[0].set_xlabel("Maximum Depth")
axes[0].set_ylabel("Macro-F1")
axes[0].set_xticks(DEPTH_VALUES)
axes[0].legend()
axes[0].grid(alpha=0.3)

# Accuracy
axes[1].plot(
    depth_results_df["max_depth"],
    depth_results_df["accuracy"],
    marker="o",
    label="Validation Accuracy"
)

axes[1].axvline(
    best_depth,
    linestyle="--",
    label=f"Best depth = {best_depth}"
)

axes[1].set_title("Decision Tree - Accuracy vs Max Depth")
axes[1].set_xlabel("Maximum Depth")
axes[1].set_ylabel("Accuracy")
axes[1].set_xticks(DEPTH_VALUES)
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()

depth_plot_path = (
    RESULTS_DIR / "dt_depth_curve.png"
)

plt.savefig(
    depth_plot_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Depth selection plot saved:", depth_plot_path)

# %%
# ============================================
# 13. SAVE BEST DECISION TREE MODEL
# ============================================

if best_model is None:
    raise RuntimeError("No valid Decision Tree model was selected.")

joblib.dump(
    best_model,
    BEST_MODEL_PATH
)

print("Best Decision Tree model saved successfully!")

print("Model path:", BEST_MODEL_PATH.resolve())

print("\nSelected hyperparameters:")

print("Criterion:", best_model.criterion)

print("Max depth:", best_model.max_depth)

print("Min samples split:", best_model.min_samples_split)

print("Min samples leaf:", best_model.min_samples_leaf)

print("Class weight:", best_model.class_weight)

print("\nNumber of tree nodes:", best_model.tree_.node_count)

print("Actual tree depth:", best_model.tree_.max_depth)

# %%
# ============================================
# 14. RELOAD AND VERIFY SAVED MODEL
# ============================================

loaded_dt_model = joblib.load(BEST_MODEL_PATH)

# Test prediction on a few training samples
sample_predictions = loaded_dt_model.predict(
    X_train[:10]
)

print("Saved model loaded successfully!")

print("Sample predictions:", sample_predictions)

print("Expected labels:", y_train[:10])

assert len(sample_predictions) == 10

assert loaded_dt_model.n_features_in_ == n_features

assert loaded_dt_model.n_classes_ == n_classes

print("\nModel verification passed!")

# %%
# ============================================
# 15. FINAL VALIDATION EVALUATION
# ============================================

validation_metrics, val_cm = evaluate_in_chunks(
    loaded_dt_model,
    VAL_PATH,
    CHUNK_SIZE
)

print("\nDECISION TREE - VALIDATION RESULTS")
print("=" * 55)

for metric, value in validation_metrics.items():

    if isinstance(value, float):

        print(f"{metric:30s}: {value:.6f}")

    else:

        print(f"{metric:30s}: {value:,}")

# %%
# ============================================
# 16. VALIDATION CLASSIFICATION REPORT
# ============================================

val_precision = precision_score(
    np.repeat(np.arange(n_classes), 0),
    np.array([], dtype=np.int32),
    average="macro",
    zero_division=0
) if False else None

# Reconstruct per-class metrics from confusion matrix
val_tp = np.diag(val_cm)

val_support = val_cm.sum(axis=1)

val_predicted = val_cm.sum(axis=0)

val_precision_per_class = np.divide(
    val_tp,
    val_predicted,
    out=np.zeros(n_classes, dtype=float),
    where=val_predicted != 0
)

val_recall_per_class = np.divide(
    val_tp,
    val_support,
    out=np.zeros(n_classes, dtype=float),
    where=val_support != 0
)

val_f1_per_class = np.divide(
    2 * val_precision_per_class * val_recall_per_class,
    val_precision_per_class + val_recall_per_class,
    out=np.zeros(n_classes, dtype=float),
    where=(
        val_precision_per_class + val_recall_per_class
    ) != 0
)

val_report_df = pd.DataFrame({
    "precision": val_precision_per_class,
    "recall": val_recall_per_class,
    "f1-score": val_f1_per_class,
    "support": val_support
}, index=class_names)

val_report_path = (
    RESULTS_DIR / "dt_validation_classification_report.csv"
)

val_report_df.to_csv(val_report_path)

display(val_report_df)

print("\nValidation report saved:", val_report_path)

# %%
# ============================================
# 17. VALIDATION CONFUSION MATRIX
# ============================================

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

plt.title(
    "Decision Tree - Validation Normalized Confusion Matrix"
)

plt.xlabel("Predicted Class")

plt.ylabel("True Class")

plt.xticks(rotation=90)

plt.yticks(rotation=0)

plt.tight_layout()

val_cm_path = (
    RESULTS_DIR / "dt_validation_confusion_matrix.png"
)

plt.savefig(
    val_cm_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Validation confusion matrix saved:", val_cm_path)

# %%
# ============================================
# 18. FINAL TEST EVALUATION
# ============================================

test_metrics, test_cm = evaluate_in_chunks(
    loaded_dt_model,
    TEST_PATH,
    CHUNK_SIZE
)

print("\nDECISION TREE - TEST RESULTS")
print("=" * 55)

for metric, value in test_metrics.items():

    if isinstance(value, float):

        print(f"{metric:30s}: {value:.6f}")

    else:

        print(f"{metric:30s}: {value:,}")

# %%
# ============================================
# 19. TEST CLASSIFICATION REPORT
# ============================================

test_tp = np.diag(test_cm)

test_support = test_cm.sum(axis=1)

test_predicted = test_cm.sum(axis=0)

test_precision_per_class = np.divide(
    test_tp,
    test_predicted,
    out=np.zeros(n_classes, dtype=float),
    where=test_predicted != 0
)

test_recall_per_class = np.divide(
    test_tp,
    test_support,
    out=np.zeros(n_classes, dtype=float),
    where=test_support != 0
)

test_f1_per_class = np.divide(
    2 * test_precision_per_class * test_recall_per_class,
    test_precision_per_class + test_recall_per_class,
    out=np.zeros(n_classes, dtype=float),
    where=(
        test_precision_per_class + test_recall_per_class
    ) != 0
)

test_report_df = pd.DataFrame({
    "precision": test_precision_per_class,
    "recall": test_recall_per_class,
    "f1-score": test_f1_per_class,
    "support": test_support
}, index=class_names)

test_report_path = (
    RESULTS_DIR / "dt_test_classification_report.csv"
)

test_report_df.to_csv(test_report_path)

display(test_report_df)

print("\nTest report saved:", test_report_path)

# %%
# ============================================
# 20. TEST CONFUSION MATRIX
# ============================================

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

plt.title(
    "Decision Tree - Test Normalized Confusion Matrix"
)

plt.xlabel("Predicted Class")

plt.ylabel("True Class")

plt.xticks(rotation=90)

plt.yticks(rotation=0)

plt.tight_layout()

test_cm_path = (
    RESULTS_DIR / "dt_test_confusion_matrix.png"
)

plt.savefig(
    test_cm_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Test confusion matrix saved:", test_cm_path)

# %%
# ============================================
# 21. FEATURE IMPORTANCE
# ============================================

feature_importance_df = pd.DataFrame({
    "Feature": feature_columns,
    "Importance": loaded_dt_model.feature_importances_
})

feature_importance_df = feature_importance_df.sort_values(
    by="Importance",
    ascending=False
).reset_index(drop=True)

print("Top 20 Important Features:")

display(feature_importance_df.head(20))

importance_csv_path = (
    RESULTS_DIR / "dt_feature_importance.csv"
)

feature_importance_df.to_csv(
    importance_csv_path,
    index=False
)

print("\nFeature importance saved:", importance_csv_path)

# %%
# ============================================
# 22. FEATURE IMPORTANCE VISUALIZATION
# ============================================

top_features = feature_importance_df.head(20)

plt.figure(figsize=(12, 8))

sns.barplot(
    data=top_features,
    x="Importance",
    y="Feature"
)

plt.title("Decision Tree - Top 20 Feature Importances")

plt.xlabel("Importance Score")

plt.ylabel("Feature")

plt.tight_layout()

importance_plot_path = (
    RESULTS_DIR / "dt_feature_importance.png"
)

plt.savefig(
    importance_plot_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Feature importance plot saved:", importance_plot_path)

# %%
# ============================================
# 23. EXPORT DECISION TREE RULES
# ============================================

tree_rules = export_text(
    loaded_dt_model,
    feature_names=feature_columns,
    max_depth=5
)

rules_path = RESULTS_DIR / "dt_tree_rules.txt"

with open(
    rules_path,
    "w",
    encoding="utf-8"
) as file:

    file.write(tree_rules)

print("Decision Tree rules saved successfully!")

print("\nFirst rules:")
print(tree_rules[:5000])

print("\nRules file:", rules_path)

# %%
# ============================================
# 24. SAVE EXPERIMENT SUMMARY
# ============================================

experiment_summary = {

    "model_name": "Decision Tree",

    "dataset": "CICIoT2023",

    "number_of_features": int(n_features),

    "number_of_classes": int(n_classes),

    "training_samples": int(len(y_train)),

    "validation_samples": int(validation_metrics["samples"]),

    "test_samples": int(test_metrics["samples"]),

    "preprocessing": {
        "scaling": "Applied during preprocessing",
        "smote": False,
        "class_weighting": "balanced"
    },

    "hyperparameters": {

        "criterion": loaded_dt_model.criterion,

        "max_depth": int(best_depth),

        "min_samples_split": int(MIN_SAMPLES_SPLIT),

        "min_samples_leaf": int(MIN_SAMPLES_LEAF),

        "class_weight": "balanced",

        "random_state": int(SEED)
    },

    "tree_information": {

        "actual_depth": int(loaded_dt_model.tree_.max_depth),

        "number_of_nodes": int(loaded_dt_model.tree_.node_count),

        "number_of_leaves": int(loaded_dt_model.tree_.n_leaves)
    },

    "validation_metrics": {
        key: float(value)
        for key, value in validation_metrics.items()
        if isinstance(value, (int, float, np.integer, np.floating))
    },

    "test_metrics": {
        key: float(value)
        for key, value in test_metrics.items()
        if isinstance(value, (int, float, np.integer, np.floating))
    },

    "methodological_note": (
        "The Decision Tree model was trained using the sampled "
        "training dataset. Class weighting was used to address "
        "class imbalance. Hyperparameter selection was based "
        "on validation Macro-F1. The independent test dataset "
        "was used only for final evaluation."
    )
}

with open(
    SUMMARY_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        experiment_summary,
        file,
        indent=4,
        ensure_ascii=False
    )

print("Experiment summary saved successfully!")

print("Summary path:", SUMMARY_PATH.resolve())

# %%
# ============================================
# 25. VERIFY ALL DECISION TREE OUTPUT FILES
# ============================================

expected_output_files = [

    BEST_MODEL_PATH,

    DEPTH_RESULTS_PATH,

    depth_plot_path,

    val_report_path,

    val_cm_path,

    test_report_path,

    test_cm_path,

    importance_csv_path,

    importance_plot_path,

    rules_path,

    SUMMARY_PATH
]

print("DECISION TREE OUTPUT FILES")
print("=" * 60)

all_files_exist = True

for file_path in expected_output_files:

    exists = file_path.exists()

    print(
        f"{'OK' if exists else 'MISSING'}: "
        f"{file_path.name}"
    )

    if not exists:
        all_files_exist = False

assert all_files_exist, (
    "Some Decision Tree output files are missing!"
)

print("\nAll Decision Tree output files verified successfully!")

# %%
from sklearn.tree import export_text

# Export the complete decision tree rules
full_tree_rules = export_text(
    best_model,
    feature_names=feature_columns,
    max_depth=20
)

# Save complete rules
full_rules_path = RESULTS_DIR / "dt_tree_rules_full.txt"

with open(full_rules_path, "w", encoding="utf-8") as f:
    f.write(full_tree_rules)

print("Full Decision Tree rules exported successfully!")
print("Saved to:", full_rules_path)
print("Number of lines:", len(full_tree_rules.splitlines()))


