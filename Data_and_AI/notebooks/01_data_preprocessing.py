# %%

# ============================================================
# CELL 1 — CONFIGURATION AND RAW DATA VERIFICATION
# ============================================================

from pathlib import Path
import pandas as pd
import numpy as np
from collections import Counter

# Path relative to the Data_and_AI/notebooks directory
RAW_ROOT = Path("../data/raw_data/CICIOT23")

DATASETS = {
    "train": RAW_ROOT / "train" / "train.csv",
    "validation": RAW_ROOT / "validation" / "validation.csv",
    "test": RAW_ROOT / "test" / "test.csv",
}

print("Current working directory:", Path.cwd().resolve())
print("\nVerifying files:")

for split, path in DATASETS.items():
    print(f"{split:12} : {path.resolve()}")
    print("              Exists :", path.is_file())

    if not path.is_file():
        raise FileNotFoundError(
            f"File not found for {split}: {path.resolve()}"
        )

print("\nAll CSV files are accessible.")


# %%

# ============================================================
# CELL 2 — COLUMN AUDIT
# ============================================================

headers = {}

for split, path in DATASETS.items():
    # Read header only (0 rows) to inspect column names
    df_header = pd.read_csv(path, nrows=0)
    headers[split] = list(df_header.columns)

    print(f"\n{split.upper()}")
    print("Number of columns :", len(headers[split]))
    print("First columns     :", headers[split][:5])
    print("Last column       :", headers[split][-1])

# Verify that the target column ('label') is present in all splits
for split, columns in headers.items():
    if "label" not in columns:
        raise ValueError(
            f"The 'label' column is missing from {split}."
        )

# Verify feature column consistency across all splits
reference_features = [
    col for col in headers["train"] if col != "label"
]

for split in ["validation", "test"]:
    current_features = [
        col for col in headers[split] if col != "label"
    ]

    if set(current_features) != set(reference_features):
        raise ValueError(
            f"Features in {split} do not match train."
        )

print("\nNumber of features :", len(reference_features))
print("Reference order    :", reference_features)
print("\nColumn structure verified.")


# %%

# ============================================================
# CELL 3 — FULL CHUNK-BASED DATA AUDIT
# ============================================================

CHUNK_SIZE = 100_000

audit_results = {}

for split, path in DATASETS.items():

    print(f"\n{'=' * 55}")
    print(f"AUDIT : {split.upper()}")
    print(f"{'=' * 55}")

    total_rows = 0
    class_counter = Counter()

    missing_counter = Counter()
    infinite_counter = Counter()
    invalid_numeric_counter = Counter()

    # Read dataset in chunks to reduce memory usage
    reader = pd.read_csv(
        path,
        chunksize=CHUNK_SIZE,
        low_memory=False
    )

    for chunk_number, chunk in enumerate(reader, start=1):

        total_rows += len(chunk)

        # Update class distribution counter
        class_counter.update(
            chunk["label"].astype(str).value_counts().to_dict()
        )

        features = chunk.drop(columns=["label"])

        # Count missing values (NaN) per column
        missing = features.isna().sum()
        for col, count in missing.items():
            missing_counter[col] += int(count)

        # Check for non-numeric and infinite values
        for col in features.columns:

            original = features[col]

            numeric = pd.to_numeric(
                original,
                errors="coerce"
            )

            # Identify values that were not null originally but failed numeric conversion
            invalid = (
                original.notna()
                & numeric.isna()
            )

            invalid_count = int(invalid.sum())

            if invalid_count:
                invalid_numeric_counter[col] += invalid_count

            # Identify infinite values (+inf / -inf)
            infinite_count = int(
                np.isinf(numeric).sum()
            )

            if infinite_count:
                infinite_counter[col] += infinite_count

        if chunk_number % 10 == 0:
            print(
                f"Chunks processed: {chunk_number} | "
                f"Rows: {total_rows:,}"
            )

    audit_results[split] = {
        "rows": total_rows,
        "classes": class_counter,
        "missing": missing_counter,
        "infinite": infinite_counter,
        "invalid_numeric": invalid_numeric_counter,
    }

    print("\nTotal number of rows :", f"{total_rows:,}")
    print("Number of classes    :", len(class_counter))

    print("\nClass distribution:")
    for label, count in sorted(class_counter.items()):
        print(f"{label:40} {count:>12,}")

    print("\nTotal NaN :", sum(missing_counter.values()))
    print("Total Inf :", sum(infinite_counter.values()))
    print(
        "Total non-numeric values :",
        sum(invalid_numeric_counter.values())
    )

print("\nAudit completed.")


# %%

# ============================================================
# CELL 4 — CLASS DISTRIBUTION COMPARISON
# ============================================================

# Collect all unique class labels across train, validation, and test sets
all_classes = sorted(
    set().union(
        *[
            set(audit_results[split]["classes"].keys())
            for split in DATASETS
        ]
    )
)

distribution_df = pd.DataFrame(index=all_classes)

for split in DATASETS:
    counts = audit_results[split]["classes"]

    distribution_df[split] = [
        counts.get(label, 0)
        for label in all_classes
    ]

distribution_df["total"] = distribution_df.sum(axis=1)

print("Class distribution across the three splits:")
display(distribution_df)

print("\nNumber of classes per split:")

for split in DATASETS:
    print(
        split,
        "=>",
        len(audit_results[split]["classes"])
    )

print("\nTotal number of classes:", len(all_classes))


# %%

# ============================================================
# CELL 5 — DUPLICATE & OVERLAP CHECK (VALIDATION vs TEST)
# ============================================================

import numpy as np
import pandas as pd
from pathlib import Path

RAW_ROOT = Path("../data/raw_data/CICIOT23")

VALIDATION_PATH = RAW_ROOT / "validation" / "validation.csv"
TEST_PATH = RAW_ROOT / "test" / "test.csv"

CHUNK_SIZE = 100_000


def calculate_hashes(file_path):
    """Compute 64-bit hashes for each row (46 features + label) in chunks."""
    hashes = []

    for chunk in pd.read_csv(
        file_path,
        chunksize=CHUNK_SIZE,
        low_memory=False
    ):
        # Hash all 46 features + label
        chunk_hashes = pd.util.hash_pandas_object(
            chunk,
            index=False
        ).to_numpy(dtype=np.uint64)

        hashes.append(chunk_hashes)

    return np.concatenate(hashes)


print("Calculating hashes for Validation...")
validation_hashes = calculate_hashes(VALIDATION_PATH)

print("Calculating hashes for Test...")
test_hashes = calculate_hashes(TEST_PATH)

# Count internal duplicates within each split
validation_duplicates = (
    pd.Series(validation_hashes).duplicated().sum()
)

test_duplicates = (
    pd.Series(test_hashes).duplicated().sum()
)

# Find overlapping records present in both Validation and Test
shared_hashes = np.intersect1d(
    validation_hashes,
    test_hashes
)

validation_test_overlap = np.isin(
    validation_hashes,
    shared_hashes
).sum()

test_validation_overlap = np.isin(
    test_hashes,
    shared_hashes
).sum()

print("\n========== RESULTS ==========")

print("Internal duplicates in Validation :", validation_duplicates)
print("Internal duplicates in Test       :", test_duplicates)

print("Unique shared hashes              :", len(shared_hashes))
print("Affected Validation rows          :", validation_test_overlap)
print("Affected Test rows                :", test_validation_overlap)


# %%

# ============================================================
# CELL 6 — FULL DUPLICATE & OVERLAP AUDIT (ALL SPLITS)
# ============================================================

import numpy as np
import pandas as pd
from pathlib import Path

RAW_ROOT = Path("../data/raw_data/CICIOT23")

FILES = {
    "TRAIN": RAW_ROOT / "train" / "train.csv",
    "VALIDATION": RAW_ROOT / "validation" / "validation.csv",
    "TEST": RAW_ROOT / "test" / "test.csv",
}

CHUNK_SIZE = 100_000

# Extract feature column names from the TRAIN file
feature_columns = pd.read_csv(
    FILES["TRAIN"], nrows=0
).columns.drop("label").tolist()

all_columns = feature_columns + ["label"]


def calculate_hashes(file_path, columns):
    """Compute 64-bit hashes for the specified columns in chunks."""
    hashes = []

    for chunk in pd.read_csv(
        file_path,
        usecols=columns,
        chunksize=CHUNK_SIZE,
        low_memory=False
    ):
        # Standardize column order before hashing
        chunk = chunk[columns]

        chunk_hashes = pd.util.hash_pandas_object(
            chunk,
            index=False
        ).to_numpy(dtype=np.uint64)

        hashes.append(chunk_hashes)

    return np.concatenate(hashes)


# Compute both exact (features + label) and features-only hashes
hashes = {}

for name, path in FILES.items():
    print(f"Calculating hashes: {name}")
    hashes[name] = {
        "exact": calculate_hashes(path, all_columns),
        "features": calculate_hashes(path, feature_columns)
    }

    print(f"Number of rows: {len(hashes[name]['exact']):,}")


def compare_sets(a, b, hash_type):
    """Compare two dataset splits and count shared hashes and affected rows."""
    hashes_a = hashes[a][hash_type]
    hashes_b = hashes[b][hash_type]

    common = np.intersect1d(
        hashes_a,
        hashes_b,
        assume_unique=False
    )

    rows_a = np.isin(hashes_a, common).sum()
    rows_b = np.isin(hashes_b, common).sum()

    return len(common), int(rows_a), int(rows_b)


print("\n========== EXACT COMPARISON (FEATURES + LABEL) ==========")

pairs = [
    ("TRAIN", "VALIDATION"),
    ("TRAIN", "TEST"),
    ("VALIDATION", "TEST")
]

for a, b in pairs:
    unique, rows_a, rows_b = compare_sets(
        a, b, "exact"
    )

    print(f"\n{a} <-> {b}")
    print("Unique shared hashes :", unique)
    print(f"Affected rows in {a} :", rows_a)
    print(f"Affected rows in {b} :", rows_b)


print("\n========== FEATURES-ONLY COMPARISON ==========")

for a, b in pairs:
    unique, rows_a, rows_b = compare_sets(
        a, b, "features"
    )

    print(f"\n{a} <-> {b}")
    print("Unique shared hashes :", unique)
    print(f"Affected rows in {a} :", rows_a)
    print(f"Affected rows in {b} :", rows_b)


print("\n========== INTERNAL DUPLICATES ==========")

for name in FILES:
    for hash_type in ["exact", "features"]:
        duplicate_count = pd.Series(
            hashes[name][hash_type]
        ).duplicated().sum()

        print(
            f"{name} - {hash_type} : "
            f"{duplicate_count:,}"
        )

print("\nDuplicate audit completed.")


# %%

# ============================================================
# CELL 7 — REMOVE CROSS-SPLIT DATA LEAKAGE (OVERLAPS)
# ============================================================

import numpy as np
import pandas as pd
from pathlib import Path

# Original raw dataset paths
RAW_ROOT = Path("../data/raw_data/CICIOT23")

FILES = {
    "TRAIN": RAW_ROOT / "train" / "train.csv",
    "VALIDATION": RAW_ROOT / "validation" / "validation.csv",
    "TEST": RAW_ROOT / "test" / "test.csv",
}

# Create a new output directory to avoid overwriting raw data
CLEAN_ROOT = Path("../data/cleaned_data_no_overlap")
CLEAN_ROOT.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 100_000

# Reference column order
all_columns = pd.read_csv(
    FILES["TRAIN"], nrows=0
).columns.tolist()

# Use previously computed TEST hashes as the immutable benchmark set
test_hash_set = set(hashes["TEST"]["exact"])

# ------------------------------------------------
# 1. Remove TEST records from VALIDATION
# ------------------------------------------------

validation_output = CLEAN_ROOT / "validation.csv"

validation_kept_hashes = set()
validation_removed = 0
validation_kept = 0

for chunk in pd.read_csv(
    FILES["VALIDATION"],
    chunksize=CHUNK_SIZE,
    low_memory=False
):
    chunk = chunk[all_columns]

    chunk_hashes = pd.util.hash_pandas_object(
        chunk,
        index=False
    ).to_numpy(dtype=np.uint64)

    keep_mask = ~np.isin(
        chunk_hashes,
        list(test_hash_set)
    )

    filtered = chunk.loc[keep_mask]

    validation_removed += int((~keep_mask).sum())
    validation_kept += len(filtered)

    validation_kept_hashes.update(
        chunk_hashes[keep_mask].tolist()
    )

    filtered.to_csv(
        validation_output,
        mode="a" if validation_output.exists() else "w",
        header=not validation_output.exists(),
        index=False
    )

print("VALIDATION cleaning completed")
print("Rows kept    :", validation_kept)
print("Rows removed :", validation_removed)


# ------------------------------------------------
# 2. Remove TEST and remaining VALIDATION records from TRAIN
# ------------------------------------------------

train_output = CLEAN_ROOT / "train.csv"

forbidden_hashes = (
    test_hash_set | validation_kept_hashes
)

train_kept = 0
train_removed = 0

for chunk in pd.read_csv(
    FILES["TRAIN"],
    chunksize=CHUNK_SIZE,
    low_memory=False
):
    chunk = chunk[all_columns]

    chunk_hashes = pd.util.hash_pandas_object(
        chunk,
        index=False
    ).to_numpy(dtype=np.uint64)

    keep_mask = ~np.isin(
        chunk_hashes,
        list(forbidden_hashes)
    )

    filtered = chunk.loc[keep_mask]

    train_removed += int((~keep_mask).sum())
    train_kept += len(filtered)

    filtered.to_csv(
        train_output,
        mode="a" if train_output.exists() else "w",
        header=not train_output.exists(),
        index=False
    )

print("\nTRAIN cleaning completed")
print("Rows kept    :", train_kept)
print("Rows removed :", train_removed)


# ------------------------------------------------
# 3. Final summary
# ------------------------------------------------

print("\n========== NEW DIMENSIONS ==========")

print("TRAIN         :", f"{train_kept:,}")
print("VALIDATION    :", f"{validation_kept:,}")
print("Original TEST :", f"{len(hashes['TEST']['exact']):,}")

print("\nFiles created:")
print(train_output)
print(validation_output)
print("TEST kept at its original location.")

print("\nCleaning completed.")


# %%

# ============================================================
# CELL 8 — VERIFY ZERO OVERLAP AFTER CLEANING
# ============================================================

CLEAN_FILES = {
    "TRAIN": CLEAN_ROOT / "train.csv",
    "VALIDATION": CLEAN_ROOT / "validation.csv",
    "TEST": FILES["TEST"],
}

clean_hashes = {}

for name, path in CLEAN_FILES.items():
    print("Verifying:", name)

    clean_hashes[name] = calculate_hashes(
        path,
        all_columns
    )

print("\n========== FINAL OVERLAP VERIFICATION ==========")

for a, b in [
    ("TRAIN", "VALIDATION"),
    ("TRAIN", "TEST"),
    ("VALIDATION", "TEST")
]:
    common = np.intersect1d(
        clean_hashes[a],
        clean_hashes[b]
    )

    print(f"{a} <-> {b} : {len(common):,} shared hashes")

print("\nVerification completed.")


# %%

# ============================================================
# CELL 9 — CLASS DISTRIBUTION AFTER CLEANING
# ============================================================

import pandas as pd
from pathlib import Path

CLEAN_ROOT = Path("../data/cleaned_data_no_overlap")

DATASETS_CLEAN = {
    "TRAIN": CLEAN_ROOT / "train.csv",
    "VALIDATION": CLEAN_ROOT / "validation.csv",
    "TEST": Path("../data/raw_data/CICIOT23/test/test.csv"),
}

CHUNK_SIZE = 100_000

class_distributions = {}

for name, path in DATASETS_CLEAN.items():

    print("\n" + "=" * 55)
    print("DISTRIBUTION:", name)
    print("=" * 55)

    counts = {}

    for chunk in pd.read_csv(
        path,
        usecols=["label"],
        chunksize=CHUNK_SIZE,
        low_memory=False
    ):
        current_counts = chunk["label"].value_counts()

        for label, count in current_counts.items():
            counts[label] = counts.get(label, 0) + int(count)

    class_distributions[name] = pd.Series(
        counts,
        name=name
    )

    print("Total rows        :", sum(counts.values()))
    print("Number of classes :", len(counts))
    print("\nDistribution:")
    print(class_distributions[name].sort_values())

# Compare all 34 classes across the cleaned splits
distribution_df = pd.concat(
    class_distributions.values(),
    axis=1
).fillna(0).astype(int)

distribution_df["TOTAL"] = distribution_df.sum(axis=1)

print("\n" + "=" * 55)
print("COMPARISON OF THE THREE SPLITS")
print("=" * 55)

print(distribution_df.to_string())

print("\nNumber of classes per split:")

for name in DATASETS_CLEAN:
    print(
        name,
        "=>",
        int((class_distributions[name] > 0).sum())
    )

# Check for any missing classes in each split
all_classes = set(distribution_df.index)

for name in DATASETS_CLEAN:
    missing = all_classes - set(class_distributions[name].index)

    print(f"\nMissing classes in {name}:", missing)

# Save the post-cleaning distribution report to CSV
distribution_df.to_csv(
    CLEAN_ROOT / "class_distribution_after_cleaning.csv"
)

print("\nReport saved.")


# %%

# ============================================================
# PART 2 — FINAL DATA PREPROCESSING
# ============================================================

import os
import gc
import random
import joblib

import numpy as np
import pandas as pd

from pathlib import Path
from collections import Counter

from sklearn.preprocessing import LabelEncoder, StandardScaler

# ------------------------------------------------------------
# 1. Reproducibility
# ------------------------------------------------------------

SEED = 42

random.seed(SEED)
np.random.seed(SEED)

# ------------------------------------------------------------
# 2. Project paths
# ------------------------------------------------------------

RAW_ROOT = Path("../data/raw_data/CICIOT23")
CLEAN_ROOT = Path("../data/cleaned_data_no_overlap")

PROCESSED_ROOT = Path("../data/processed_data")
MODELS_ROOT = Path("../saved_models")

# Create output directories if they do not exist
PROCESSED_ROOT.mkdir(parents=True, exist_ok=True)
MODELS_ROOT.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------
# 3. Input dataset paths
# ------------------------------------------------------------

TRAIN_PATH = CLEAN_ROOT / "train.csv"
VALIDATION_PATH = CLEAN_ROOT / "validation.csv"
TEST_PATH = RAW_ROOT / "test" / "test.csv"

# ------------------------------------------------------------
# 4. Output processed dataset paths
# ------------------------------------------------------------

TRAIN_PROCESSED_PATH = PROCESSED_ROOT / "train_processed.csv"
VALIDATION_PROCESSED_PATH = PROCESSED_ROOT / "validation_processed.csv"
TEST_PROCESSED_PATH = PROCESSED_ROOT / "test_processed.csv"

# ------------------------------------------------------------
# 5. Saved preprocessing artifact paths
# ------------------------------------------------------------

ENCODER_PATH = MODELS_ROOT / "encoder.pkl"
SCALER_PATH = MODELS_ROOT / "scaler.pkl"
FEATURE_COLUMNS_PATH = MODELS_ROOT / "feature_columns.pkl"

# ------------------------------------------------------------
# 6. General configuration
# ------------------------------------------------------------

LABEL_COLUMN = "label"
CHUNK_SIZE = 100_000

print("Configuration initialized successfully.")

print("\nInput datasets:")
print("TRAIN      :", TRAIN_PATH.resolve())
print("VALIDATION :", VALIDATION_PATH.resolve())
print("TEST       :", TEST_PATH.resolve())

print("\nOutput directories:")
print("PROCESSED  :", PROCESSED_ROOT.resolve())
print("MODELS     :", MODELS_ROOT.resolve())


# %%

# ============================================================
# DATASET STRUCTURE VALIDATION
# ============================================================

DATASET_PATHS = {
    "TRAIN": TRAIN_PATH,
    "VALIDATION": VALIDATION_PATH,
    "TEST": TEST_PATH
}

# Verify that all required files exist
for name, path in DATASET_PATHS.items():

    if not path.is_file():
        raise FileNotFoundError(
            f"{name} dataset not found: {path.resolve()}"
        )

    print(f"{name}: File found.")

# Read header row only to inspect column names
columns = {}

for name, path in DATASET_PATHS.items():

    columns[name] = pd.read_csv(
        path,
        nrows=0
    ).columns.tolist()

    print(
        f"{name}: {len(columns[name])} columns"
    )

# Verify exact column name and order consistency across splits
reference_columns = columns["TRAIN"]

for name in ["VALIDATION", "TEST"]:

    if columns[name] != reference_columns:

        raise ValueError(
            f"Column mismatch between TRAIN and {name}."
        )

# Extract feature column names (excluding the target label)
FEATURE_COLUMNS = [
    col for col in reference_columns
    if col != LABEL_COLUMN
]

# Verify expected dimensions (46 features + 1 label)
assert len(FEATURE_COLUMNS) == 46
assert LABEL_COLUMN in reference_columns

print("\nDataset structure verified successfully.")

print("Number of features:", len(FEATURE_COLUMNS))
print("Label column:", LABEL_COLUMN)

print("\nFeature columns:")
print(FEATURE_COLUMNS)


# %%

# ============================================================
# LABEL DISTRIBUTION AND CLASS VALIDATION
# ============================================================

class_counts = {}

for name, path in DATASET_PATHS.items():

    print(f"\nAuditing labels: {name}")

    counts = Counter()

    for chunk in pd.read_csv(
        path,
        usecols=[LABEL_COLUMN],
        chunksize=CHUNK_SIZE,
        low_memory=False
    ):

        # Ensure there are no missing labels
        if chunk[LABEL_COLUMN].isna().any():
            raise ValueError(
                f"Missing labels found in {name}."
            )

        counts.update(
            chunk[LABEL_COLUMN].value_counts().to_dict()
        )

    class_counts[name] = counts

    print("Total rows:", sum(counts.values()))
    print("Number of classes:", len(counts))

    # Ensure all 34 expected classes are present
    if len(counts) != 34:
        raise ValueError(
            f"Expected 34 classes in {name}, "
            f"found {len(counts)}."
        )

# Verify identical class sets across TRAIN, VALIDATION, and TEST
train_classes = set(class_counts["TRAIN"].keys())

for name in ["VALIDATION", "TEST"]:

    current_classes = set(class_counts[name].keys())

    if current_classes != train_classes:

        raise ValueError(
            f"Class mismatch between TRAIN and {name}."
        )

# Display consolidated class distribution table
distribution = pd.DataFrame({
    name: pd.Series(counts)
    for name, counts in class_counts.items()
}).fillna(0).astype(int)

print("\n========== CLASS DISTRIBUTION ==========")
print(distribution.to_string())

print("\nAll datasets contain the same 34 classes.")


# %%

# ==========================================
# CELL 4: MEMORY-EFFICIENT STRATIFIED SAMPLING
# ==========================================

MAX_SAMPLES_PER_CLASS = 5000
SAMPLING_PRIORITY = "__sampling_priority__"

# Ensure the reserved priority column name does not collide with existing columns
assert SAMPLING_PRIORITY not in FEATURE_COLUMNS + [LABEL_COLUMN], (
    f"Reserved column name already exists: {SAMPLING_PRIORITY}"
)

rng = np.random.default_rng(SEED)

# Dictionary storing the reservoir sample for each class
reservoirs = {}

total_chunks = 0
total_rows_read = 0

print("Starting chunk-based stratified sampling...")
print(f"Maximum samples per class: {MAX_SAMPLES_PER_CLASS:,}")
print(f"Chunk size: {CHUNK_SIZE:,}")

# Read TRAIN in chunks to minimize memory consumption
for chunk in pd.read_csv(
    TRAIN_PATH,
    chunksize=CHUNK_SIZE
):
    total_chunks += 1
    total_rows_read += len(chunk)

    # Process each class separately within the current chunk
    for class_name, class_chunk in chunk.groupby(
        LABEL_COLUMN,
        sort=False
    ):

        class_chunk = class_chunk.copy()

        # Assign a random priority value to each row for reservoir sampling
        class_chunk[SAMPLING_PRIORITY] = rng.random(
            len(class_chunk)
        )

        # Combine new candidate rows with the existing class reservoir
        if class_name in reservoirs:

            candidates = pd.concat(
                [
                    reservoirs[class_name],
                    class_chunk
                ],
                ignore_index=True
            )

        else:
            candidates = class_chunk

        # Keep the top MAX_SAMPLES_PER_CLASS rows with the lowest random priority
        reservoirs[class_name] = (
            candidates
            .nsmallest(
                MAX_SAMPLES_PER_CLASS,
                SAMPLING_PRIORITY
            )
            .reset_index(drop=True)
        )

    if total_chunks % 10 == 0:
        print(
            f"Processed {total_chunks} chunks | "
            f"Rows read: {total_rows_read:,}"
        )

print("\nSampling completed.")
print(f"Total chunks processed: {total_chunks}")
print(f"Total rows read: {total_rows_read:,}")

# Concatenate sampled rows from all classes
train_sampled = pd.concat(
    list(reservoirs.values()),
    ignore_index=True
)

# Remove the temporary sampling priority column
train_sampled = train_sampled.drop(
    columns=[SAMPLING_PRIORITY]
)

# Shuffle the sampled dataset randomly
train_sampled = train_sampled.sample(
    frac=1,
    random_state=SEED
).reset_index(drop=True)

# Verify that all 34 classes are retained
assert train_sampled[LABEL_COLUMN].nunique() == 34

# Verify that no class exceeds MAX_SAMPLES_PER_CLASS
sampled_distribution = train_sampled[
    LABEL_COLUMN
].value_counts().sort_index()

assert sampled_distribution.max() <= MAX_SAMPLES_PER_CLASS

# Save the intermediate sampled training set
TRAIN_SAMPLED_PATH = PROCESSED_ROOT / "train_sampled.csv"

train_sampled.to_csv(
    TRAIN_SAMPLED_PATH,
    index=False
)

print("\n========== TRAIN SAMPLING RESULTS ==========")
print(f"Original rows: {total_rows_read:,}")
print(f"Sampled rows: {len(train_sampled):,}")
print(f"Number of classes: {train_sampled[LABEL_COLUMN].nunique()}")

print("\nSampled class distribution:")
print(sampled_distribution.to_string())

print("\nSaved to:")
print(TRAIN_SAMPLED_PATH.resolve())


# %%

# ==========================================
# CELL 5: LABEL ENCODING & FEATURE SCALING
# ==========================================

print("Starting Label Encoding and Feature Scaling...")

# 1. Prepare target labels as strings
y_train_text = train_sampled[LABEL_COLUMN].astype(str)

# 2. Fit LabelEncoder using TRAIN_SAMPLED only to prevent data leakage
encoder = LabelEncoder()
encoder.fit(y_train_text)

NUM_CLASSES = len(encoder.classes_)
NUM_FEATURES = len(FEATURE_COLUMNS)

assert NUM_CLASSES == 34
assert NUM_FEATURES == 46

print(f"Number of classes: {NUM_CLASSES}")
print(f"Number of features: {NUM_FEATURES}")

print("\nClass encoding:")
for index, class_name in enumerate(encoder.classes_):
    print(f"{index:2d} -> {class_name}")

# 3. Fit StandardScaler using TRAIN_SAMPLED only to prevent data leakage
X_train_raw = train_sampled[FEATURE_COLUMNS].astype(np.float32)

scaler = StandardScaler()
scaler.fit(X_train_raw)

print("\nStandardScaler fitted successfully.")

# 4. Save preprocessing artifacts for inference and later evaluation
joblib.dump(encoder, ENCODER_PATH)
joblib.dump(scaler, SCALER_PATH)
joblib.dump(FEATURE_COLUMNS, FEATURE_COLUMNS_PATH)

print("\nArtifacts saved successfully:")
print(f"Encoder: {ENCODER_PATH.resolve()}")
print(f"Scaler: {SCALER_PATH.resolve()}")
print(f"Feature columns: {FEATURE_COLUMNS_PATH.resolve()}")


# %%

# ==========================================
# CELL 6: TRANSFORM AND SAVE TRAIN
# ==========================================

print("Processing TRAIN dataset...")

# 1. Scale features using the fitted StandardScaler
X_train_scaled = scaler.transform(
    train_sampled[FEATURE_COLUMNS].astype(np.float32)
).astype(np.float32)

# 2. Encode string labels into integer IDs using the fitted LabelEncoder
y_train_encoded = encoder.transform(
    train_sampled[LABEL_COLUMN].astype(str)
).astype(np.int32)

# 3. Reconstruct the processed DataFrame
train_processed = pd.DataFrame(
    X_train_scaled,
    columns=FEATURE_COLUMNS
)

train_processed[LABEL_COLUMN] = y_train_encoded

# 4. Save processed TRAIN dataset to CSV
train_processed.to_csv(
    TRAIN_PROCESSED_PATH,
    index=False
)

# 5. Basic integrity verification
assert train_processed.shape == (
    len(train_sampled),
    NUM_FEATURES + 1
)

assert train_processed.isna().sum().sum() == 0

assert np.isfinite(
    train_processed[FEATURE_COLUMNS].to_numpy()
).all()

assert train_processed[LABEL_COLUMN].nunique() == NUM_CLASSES

print("\nTRAIN processing completed.")
print(f"Shape: {train_processed.shape}")
print(f"Features: {NUM_FEATURES}")
print(f"Classes: {NUM_CLASSES}")
print(f"Saved to: {TRAIN_PROCESSED_PATH.resolve()}")

print("\nEncoded label distribution:")
print(
    train_processed[LABEL_COLUMN]
    .value_counts()
    .sort_index()
    .to_string()
)


# %%

# ==========================================
# CELL 7: CHUNK-BASED VALIDATION & TEST
# ==========================================

def process_dataset_in_chunks(
    input_path,
    output_path,
    dataset_name,
    chunksize=CHUNK_SIZE
):
    """
    Transform a dataset in chunks using the
    already-fitted TRAIN scaler and encoder.
    """

    print(f"\nProcessing {dataset_name}...")

    total_rows = 0
    first_chunk = True

    # Read input CSV chunk by chunk
    for chunk_number, chunk in enumerate(
        pd.read_csv(input_path, chunksize=chunksize),
        start=1
    ):

        # Verify expected column names and order
        assert list(chunk.columns) == FEATURE_COLUMNS + [LABEL_COLUMN], (
            f"Unexpected columns in {dataset_name}"
        )

        # Extract numerical features as float32
        X = chunk[FEATURE_COLUMNS].astype(np.float32)

        # Scale features using TRAIN scaler
        X_scaled = scaler.transform(X).astype(np.float32)

        # Encode labels using TRAIN encoder
        y_encoded = encoder.transform(
            chunk[LABEL_COLUMN].astype(str)
        ).astype(np.int32)

        # Build processed chunk DataFrame
        processed_chunk = pd.DataFrame(
            X_scaled,
            columns=FEATURE_COLUMNS
        )

        processed_chunk[LABEL_COLUMN] = y_encoded

        # Verify chunk has no NaN or infinite values
        assert processed_chunk.isna().sum().sum() == 0

        assert np.isfinite(
            processed_chunk[FEATURE_COLUMNS].to_numpy()
        ).all()

        # Write chunk to CSV (overwrite on first chunk, append afterwards)
        processed_chunk.to_csv(
            output_path,
            mode="w" if first_chunk else "a",
            header=first_chunk,
            index=False
        )

        first_chunk = False
        total_rows += len(chunk)

        if chunk_number % 5 == 0:
            print(
                f"{dataset_name}: "
                f"{total_rows:,} rows processed"
            )

    print(f"\n{dataset_name} completed.")
    print(f"Total rows processed: {total_rows:,}")
    print(f"Saved to: {output_path.resolve()}")

    return total_rows


# Process VALIDATION dataset
validation_rows = process_dataset_in_chunks(
    input_path=VALIDATION_PATH,
    output_path=VALIDATION_PROCESSED_PATH,
    dataset_name="VALIDATION"
)

# Process TEST dataset
test_rows = process_dataset_in_chunks(
    input_path=TEST_PATH,
    output_path=TEST_PROCESSED_PATH,
    dataset_name="TEST"
)

print("\n========== PROCESSING SUMMARY ==========")
print(f"TRAIN sampled: {len(train_processed):,}")
print(f"VALIDATION:    {validation_rows:,}")
print(f"TEST:          {test_rows:,}")


# %%

# ==========================================
# CELL 8: FINAL DATA VALIDATION
# ==========================================

def validate_processed_dataset(
    file_path,
    dataset_name,
    expected_rows
):
    """Validate columns, missing/infinite values, label bounds, and row count."""
    print(f"\nValidating {dataset_name}...")

    total_rows = 0
    class_counts = np.zeros(NUM_CLASSES, dtype=np.int64)

    for chunk in pd.read_csv(
        file_path,
        chunksize=CHUNK_SIZE
    ):

        # Verify column names and order
        assert list(chunk.columns) == FEATURE_COLUMNS + [LABEL_COLUMN], (
            f"Invalid columns in {dataset_name}"
        )

        # Verify absence of missing values
        assert not chunk.isna().any().any(), (
            f"Missing values found in {dataset_name}"
        )

        # Verify all numerical features are finite
        X = chunk[FEATURE_COLUMNS].to_numpy(dtype=np.float32)

        assert np.isfinite(X).all(), (
            f"NaN or Inf found in {dataset_name}"
        )

        # Verify encoded labels fall within [0, NUM_CLASSES - 1]
        y = chunk[LABEL_COLUMN].to_numpy(dtype=np.int64)

        assert y.min() >= 0
        assert y.max() < NUM_CLASSES

        class_counts += np.bincount(
            y,
            minlength=NUM_CLASSES
        )

        total_rows += len(chunk)

    # Verify total row count matches expected count
    assert total_rows == expected_rows, (
        f"Unexpected row count in {dataset_name}: "
        f"{total_rows} != {expected_rows}"
    )

    # Verify that every class has at least one sample
    assert np.all(class_counts > 0), (
        f"Some classes are missing in {dataset_name}"
    )

    print(f"{dataset_name}: PASSED")
    print(f"Rows: {total_rows:,}")
    print(f"Classes: {len(class_counts)}")
    print("Missing values: 0")
    print("NaN / Inf: 0")

    return class_counts


# Validate TRAIN dataset
train_counts_final = validate_processed_dataset(
    TRAIN_PROCESSED_PATH,
    "TRAIN",
    len(train_sampled)
)

# Validate VALIDATION dataset
validation_counts_final = validate_processed_dataset(
    VALIDATION_PROCESSED_PATH,
    "VALIDATION",
    1_164_429
)

# Validate TEST dataset
test_counts_final = validate_processed_dataset(
    TEST_PROCESSED_PATH,
    "TEST",
    1_176_851
)

# Display final encoded class distribution summary
final_distribution = pd.DataFrame(
    {
        "TRAIN": train_counts_final,
        "VALIDATION": validation_counts_final,
        "TEST": test_counts_final
    },
    index=encoder.classes_
)

print("\n========== FINAL ENCODED DISTRIBUTION ==========")
print(final_distribution.to_string())

print("\nALL DATASETS PASSED VALIDATION.")


# %%

# ==========================================
# CELL 9: CLASS WEIGHTS
# ==========================================

from sklearn.utils.class_weight import compute_class_weight

print("Calculating class weights...")

# Load encoded labels from processed TRAIN set
y_train_for_weights = train_processed[LABEL_COLUMN].to_numpy(
    dtype=np.int32
)

# Compute balanced class weights inversely proportional to class frequencies
class_weights_array = compute_class_weight(
    class_weight="balanced",
    classes=np.arange(NUM_CLASSES),
    y=y_train_for_weights
)

# Convert array to a dictionary format compatible with Keras
class_weights = {
    int(class_index): float(weight)
    for class_index, weight in enumerate(class_weights_array)
}

# Save class weights dictionary
CLASS_WEIGHTS_PATH = MODELS_ROOT / "class_weights.pkl"

joblib.dump(
    class_weights,
    CLASS_WEIGHTS_PATH
)

# Build and display sorted summary table of class weights
class_weights_table = pd.DataFrame({
    "Class_ID": np.arange(NUM_CLASSES),
    "Class_Name": encoder.classes_,
    "Train_Samples": train_counts_final,
    "Class_Weight": class_weights_array
})

class_weights_table = class_weights_table.sort_values(
    by="Class_Weight",
    ascending=False
)

print("\n========== CLASS WEIGHTS ==========")
print(class_weights_table.to_string(index=False))

print("\nClass weights saved to:")
print(CLASS_WEIGHTS_PATH.resolve())


# %%

# ==========================================
# CELL 10: SAVE PREPROCESSING METADATA
# ==========================================

PREPROCESSING_METADATA_PATH = (
    MODELS_ROOT / "preprocessing_metadata.pkl"
)

# Store key preprocessing configuration and dataset statistics
metadata = {
    "random_state": SEED,
    "number_of_features": NUM_FEATURES,
    "number_of_classes": NUM_CLASSES,
    "max_samples_per_class": MAX_SAMPLES_PER_CLASS,
    "training_strategy": "class_weighting_without_smote",
    "feature_columns": FEATURE_COLUMNS,
    "class_names": list(encoder.classes_),
    "train_rows": len(train_processed),
    "validation_rows": validation_rows,
    "test_rows": test_rows,
    "scaler_fitted_on": "TRAIN_SAMPLED_ONLY",
    "encoder_fitted_on": "TRAIN_SAMPLED_ONLY"
}

joblib.dump(
    metadata,
    PREPROCESSING_METADATA_PATH
)

print("Preprocessing metadata saved successfully.")
print(PREPROCESSING_METADATA_PATH.resolve())

print("\n========== FINAL PREPROCESSING STATUS ==========")
print("Label Encoding: DONE")
print("Feature Scaling: DONE")
print("Train Processing: DONE")
print("Validation Processing: DONE")
print("Test Processing: DONE")
print("Class Weights: DONE")
print("SMOTE: NOT APPLIED")
print("Data Validation: PASSED")
