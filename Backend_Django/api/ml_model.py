
"""Load trained IDS artifacts and run memory-efficient inference
on raw CICIoT2023-style CSV files using chunked processing.
"""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
from pathlib import Path
import re

import joblib
import numpy as np
import pandas as pd


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = PROJECT_ROOT / "Data_and_AI" / "saved_models"

MODEL_FILES = {
    "cnn": ARTIFACTS_DIR / "best_cnn_model.keras",
    "lstm": ARTIFACTS_DIR / "best_lstm_model.keras",
    "decision_tree": ARTIFACTS_DIR / "dt_model.pkl",
}

PREPROCESSOR_FILES = {
    "scaler.pkl": ARTIFACTS_DIR / "scaler.pkl",
    "encoder.pkl": ARTIFACTS_DIR / "encoder.pkl",
    "feature_columns.pkl": ARTIFACTS_DIR / "feature_columns.pkl",
}

CHUNK_SIZE = 5000
MAX_RETURNED_PREDICTIONS = 500
MODEL_BATCH_SIZE = 1024


# ============================================================
# ARTIFACTS STATUS
# ============================================================

def artifacts_status() -> dict[str, bool]:
    """Return availability of preprocessing and model artifacts."""

    status = {
        name: path.is_file()
        for name, path in PREPROCESSOR_FILES.items()
    }

    status.update({
        f"model_{key}": path.is_file()
        for key, path in MODEL_FILES.items()
    })

    return status


def _require_preprocessors() -> None:
    """Check only the preprocessing artifacts."""

    missing = [
        name
        for name, path in PREPROCESSOR_FILES.items()
        if not path.is_file()
    ]

    if missing:
        raise RuntimeError(
            f"Missing preprocessing artifacts in '{ARTIFACTS_DIR}': "
            f"{', '.join(missing)}"
        )


def _require_model(model_key: str) -> None:
    """Check only the selected model."""

    if model_key not in MODEL_FILES:
        raise ValueError(
            "Unsupported model. Choose cnn, lstm or decision_tree."
        )

    model_path = MODEL_FILES[model_key]

    if not model_path.is_file():
        raise RuntimeError(
            f"Selected model '{model_key}' is missing: {model_path.name}"
        )


@lru_cache(maxsize=1)
def _load_preprocessors():
    """Load preprocessing objects once per Django process."""

    _require_preprocessors()

    scaler = joblib.load(PREPROCESSOR_FILES["scaler.pkl"])
    encoder = joblib.load(PREPROCESSOR_FILES["encoder.pkl"])
    feature_columns = joblib.load(
        PREPROCESSOR_FILES["feature_columns.pkl"]
    )

    feature_columns = [
        str(col) for col in list(feature_columns)
    ]

    if not feature_columns:
        raise RuntimeError(
            "feature_columns.pkl contains no features."
        )

    return scaler, encoder, feature_columns


@lru_cache(maxsize=3)
def _load_model(model_key: str):
    """Load only the requested model once per Django process."""

    _require_model(model_key)

    model_path = MODEL_FILES[model_key]

    if model_key == "decision_tree":
        return joblib.load(model_path)

    try:
        from tensorflow.keras.models import load_model
    except ImportError as exc:
        raise RuntimeError(
            "TensorFlow is required for CNN/LSTM predictions. "
            "Install a compatible TensorFlow version."
        ) from exc

    return load_model(model_path, compile=False)


# ============================================================
# MODEL INPUT PREPARATION
# ============================================================

def _prepare_model_input(
    model,
    X_scaled: np.ndarray,
    feature_count: int,
) -> np.ndarray:
    """Adapt scaled rows to the saved neural model input dimensions."""

    input_shape = model.input_shape

    if isinstance(input_shape, list):
        raise RuntimeError(
            "Multi-input neural models are not supported."
        )

    if len(input_shape) == 2:
        expected = input_shape[-1]

        if expected is not None and int(expected) != feature_count:
            raise RuntimeError(
                f"Model expects {expected} features, "
                f"but feature_columns.pkl has {feature_count}."
            )

        return X_scaled

    if len(input_shape) == 3:
        steps, channels = input_shape[1], input_shape[2]

        if steps not in (None, feature_count) or channels not in (None, 1):
            raise RuntimeError(
                f"Unsupported neural input shape {input_shape}; "
                f"expected (samples, {feature_count}, 1)."
            )

        return X_scaled.reshape(
            (len(X_scaled), feature_count, 1)
        )

    raise RuntimeError(
        f"Unsupported neural model input shape: {input_shape}"
    )


# ============================================================
# LABEL HELPERS
# ============================================================

def _decode_predictions(predicted, encoder) -> list[str]:
    """Decode Decision Tree predictions when they are integer IDs."""

    values = np.asarray(predicted)

    if values.size == 0:
        return []

    if np.issubdtype(values.dtype, np.integer):
        try:
            values = encoder.inverse_transform(
                values.astype(int).reshape(-1)
            )
        except Exception as exc:
            raise RuntimeError(
                "Decision Tree class IDs do not match encoder.pkl."
            ) from exc

    return [
        str(value)
        for value in values.reshape(-1)
    ]


def _is_benign(label: str) -> bool:
    normalized = re.sub(
        r"[^a-z]",
        "",
        label.lower()
    )

    return normalized in {
        "benign",
        "benigntraffic",
        "normal",
        "normaltraffic",
    }


# ============================================================
# CSV VALIDATION
# ============================================================

def _validate_columns(columns, feature_columns):
    """Check CSV columns against the training feature columns."""

    columns = list(columns)

    if "label" in columns:
        columns.remove("label")

    missing = [
        col for col in feature_columns
        if col not in columns
    ]

    extra = [
        col for col in columns
        if col not in feature_columns
    ]

    if missing or extra:
        details = []

        if missing:
            details.append(
                f"missing columns: {missing[:10]}"
            )

        if extra:
            details.append(
                f"unexpected columns: {extra[:10]}"
            )

        raise ValueError(
            "CSV feature mismatch; " + "; ".join(details)
        )


# ============================================================
# NUMERIC PREPROCESSING
# ============================================================

def _prepare_features(
    chunk: pd.DataFrame,
    feature_columns: list[str],
    scaler,
) -> np.ndarray:
    """Convert one CSV chunk into scaled numerical features."""

    if "label" in chunk.columns:
        chunk = chunk.drop(columns=["label"])

    _validate_columns(
        chunk.columns,
        feature_columns
    )

    X_frame = chunk.loc[:, feature_columns].copy()

    invalid_text = []

    for col in feature_columns:
        original = X_frame[col]

        converted = pd.to_numeric(
            original,
            errors="coerce"
        )

        bad_text = (
            original.notna()
            & converted.isna()
        )

        if bad_text.any():
            invalid_text.append(col)

        X_frame[col] = converted

    if invalid_text:
        raise ValueError(
            "Non-numeric values found in feature columns: "
            + ", ".join(invalid_text[:10])
        )

    X_frame = X_frame.replace(
        [np.inf, -np.inf],
        np.nan
    ).fillna(0)

    try:
        X_scaled = scaler.transform(
            X_frame
        ).astype(np.float32)

    except Exception as exc:
        raise ValueError(
            f"Scaler could not transform this CSV chunk: {exc}"
        ) from exc

    return X_scaled


# ============================================================
# PREDICTION FOR ONE CHUNK
# ============================================================

def _predict_chunk(
    X_scaled: np.ndarray,
    model,
    model_key: str,
    encoder,
    feature_count: int,
):
    """Predict labels and optional confidence for one chunk."""

    confidence = None

    if model_key == "decision_tree":

        predicted = model.predict(X_scaled)

        labels = _decode_predictions(
            predicted,
            encoder
        )

        if hasattr(model, "predict_proba"):
            try:
                confidence = np.max(
                    model.predict_proba(X_scaled),
                    axis=1
                )
            except Exception:
                confidence = None

    else:

        model_input = _prepare_model_input(
            model,
            X_scaled,
            feature_count
        )

        probabilities = np.asarray(
            model.predict(
                model_input,
                batch_size=MODEL_BATCH_SIZE,
                verbose=0
            )
        )

        if (
            probabilities.ndim != 2
            or probabilities.shape[1] < 2
        ):
            raise RuntimeError(
                f"Expected multiclass probability output "
                f"from {model_key.upper()}, "
                f"got shape {probabilities.shape}."
            )

        if probabilities.shape[1] != len(encoder.classes_):
            raise RuntimeError(
                f"{model_key.upper()} outputs "
                f"{probabilities.shape[1]} classes, but "
                f"encoder.pkl contains {len(encoder.classes_)}."
            )

        predicted_ids = probabilities.argmax(axis=1)

        confidence = probabilities.max(axis=1)

        try:
            predicted = encoder.inverse_transform(
                predicted_ids.astype(int)
            )
        except Exception as exc:
            raise RuntimeError(
                f"{model_key.upper()} output classes "
                "do not match encoder.pkl."
            ) from exc

        labels = [
            str(value)
            for value in predicted
        ]

    return labels, confidence


# ============================================================
# MAIN CSV INFERENCE
# ============================================================

def predict_csv(uploaded_file, model_key: str) -> dict:
    """
    Process the uploaded CSV incrementally.

    The complete CSV is never loaded into one DataFrame.
    Features are ordered using feature_columns.pkl.
    The optional target column 'label' is ignored.
    The saved scaler is applied exactly once per row.
    """

    if model_key not in MODEL_FILES:
        raise ValueError(
            "Unsupported model. Choose cnn, lstm or decision_tree."
        )

    # Check preprocessors and selected model independently.
    _require_preprocessors()
    _require_model(model_key)

    scaler, encoder, feature_columns = (
        _load_preprocessors()
    )

    model = _load_model(model_key)

    # --------------------------------------------------------
    # Read CSV header first.
    # --------------------------------------------------------

    try:
        uploaded_file.seek(0)

        header = pd.read_csv(
            uploaded_file,
            nrows=0
        )

        _validate_columns(
            header.columns,
            feature_columns
        )

        uploaded_file.seek(0)

        reader = pd.read_csv(
            uploaded_file,
            chunksize=CHUNK_SIZE,
            low_memory=False
        )

    except Exception as exc:
        if isinstance(exc, ValueError):
            raise

        raise ValueError(
            f"Could not read the uploaded CSV file: {exc}"
        ) from exc

    # --------------------------------------------------------
    # Statistics
    # --------------------------------------------------------

    class_counter = Counter()

    returned_predictions = []
    returned_confidence = []

    total = 0
    benign = 0
    attack = 0

    try:

        for chunk in reader:

            if chunk.empty:
                continue

            X_scaled = _prepare_features(
                chunk,
                feature_columns,
                scaler
            )

            labels, confidence = _predict_chunk(
                X_scaled,
                model,
                model_key,
                encoder,
                len(feature_columns)
            )

            chunk_total = len(labels)

            chunk_benign = sum(
                _is_benign(label)
                for label in labels
            )

            chunk_attack = (
                chunk_total - chunk_benign
            )

            total += chunk_total
            benign += chunk_benign
            attack += chunk_attack

            class_counter.update(labels)

            remaining = (
                MAX_RETURNED_PREDICTIONS
                - len(returned_predictions)
            )

            if remaining > 0:

                returned_predictions.extend(
                    labels[:remaining]
                )

                if confidence is not None:
                    returned_confidence.extend(
                        np.asarray(confidence)
                        .reshape(-1)[:remaining]
                        .tolist()
                    )

    except (ValueError, RuntimeError):
        raise

    except Exception as exc:
        raise ValueError(
            f"CSV chunk processing failed: {exc}"
        ) from exc

    finally:
        reader.close()

    if total == 0:
        raise ValueError(
            "The uploaded CSV file contains no data rows."
        )

    distribution = {
        str(label): int(count)
        for label, count in sorted(
            class_counter.items()
        )
    }

    response = {
        "total_flows": total,
        "benign_flows": benign,
        "attack_flows": attack,
        "detection_rate": round(
            attack / total * 100,
            2
        ),
        "class_distribution": distribution,
        "predictions": returned_predictions,
        "predictions_returned": len(
            returned_predictions
        ),
        "note": (
            f"CSV processed in chunks of {CHUNK_SIZE} rows. "
            f"Summary statistics cover all {total} flows. "
            f"Only the first {MAX_RETURNED_PREDICTIONS} "
            "predictions are returned."
        ),
    }

    if returned_confidence:
        response["confidence"] = [
            round(float(value), 6)
            for value in returned_confidence
        ]

    return response

