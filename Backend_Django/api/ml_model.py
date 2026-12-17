"""Load trained IDS artifacts and run inference on raw CICIoT2023-style CSV files."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import re

import joblib
import numpy as np
import pandas as pd

# Expected project layout:
# IDS_CyberSecurity_Project/
#   Data_and_AI/saved_models/{scaler.pkl, encoder.pkl, feature_columns.pkl, ...}
#   Backend_Django/api/ml_model.py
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


def artifacts_status() -> dict[str, bool]:
    """Return the availability of all preprocessing and model artifacts."""
    status = {name: path.is_file() for name, path in PREPROCESSOR_FILES.items()}
    status.update({f"model_{key}": path.is_file() for key, path in MODEL_FILES.items()})
    return status


def _require_artifacts() -> None:
    missing = [name for name, exists in artifacts_status().items() if not exists]
    if missing:
        raise RuntimeError(
            f"Missing ML artifacts in '{ARTIFACTS_DIR}': {', '.join(missing)}"
        )


@lru_cache(maxsize=1)
def _load_preprocessors():
    """Load preprocessing objects once per Django process."""
    _require_artifacts()
    scaler = joblib.load(PREPROCESSOR_FILES["scaler.pkl"])
    encoder = joblib.load(PREPROCESSOR_FILES["encoder.pkl"])
    feature_columns = joblib.load(PREPROCESSOR_FILES["feature_columns.pkl"])
    feature_columns = [str(col) for col in list(feature_columns)]
    if not feature_columns:
        raise RuntimeError("feature_columns.pkl contains no features.")
    return scaler, encoder, feature_columns


@lru_cache(maxsize=3)
def _load_model(model_key: str):
    """Load a model once; clear this cache after replacing a model file."""
    _require_artifacts()
    model_path = MODEL_FILES[model_key]
    if model_key == "decision_tree":
        return joblib.load(model_path)
    try:
        from tensorflow.keras.models import load_model
    except ImportError as exc:
        raise RuntimeError(
            "TensorFlow is required for CNN/LSTM predictions. Install a TensorFlow "
            "version compatible with your Python environment."
        ) from exc
    return load_model(model_path, compile=False)


def _prepare_model_input(model, X_scaled: np.ndarray, feature_count: int) -> np.ndarray:
    """Adapt scaled tabular rows to the saved neural model's input dimensions."""
    input_shape = model.input_shape
    if isinstance(input_shape, list):
        raise RuntimeError("Multi-input neural models are not supported by this API.")
    if len(input_shape) == 2:
        expected = input_shape[-1]
        if expected is not None and int(expected) != feature_count:
            raise RuntimeError(
                f"Model expects {expected} features, but feature_columns.pkl has {feature_count}."
            )
        return X_scaled
    if len(input_shape) == 3:
        steps, channels = input_shape[1], input_shape[2]
        if steps not in (None, feature_count) or channels not in (None, 1):
            raise RuntimeError(
                f"Unsupported neural input shape {input_shape}; expected (samples, {feature_count}, 1)."
            )
        return X_scaled.reshape((len(X_scaled), feature_count, 1))
    raise RuntimeError(f"Unsupported neural model input shape: {input_shape}")


def _decode_predictions(predicted, encoder) -> list[str]:
    values = np.asarray(predicted)
    if values.size == 0:
        return []
    # Encoded sklearn targets are often numpy integer scalars, not Python int.
    if np.issubdtype(values.dtype, np.integer):
        try:
            values = encoder.inverse_transform(values.astype(int).reshape(-1))
        except Exception as exc:
            raise RuntimeError(
                "The Decision Tree returned integer class IDs that do not match encoder.pkl."
            ) from exc
    return [str(value) for value in values.reshape(-1)]


def _is_benign(label: str) -> bool:
    normalized = re.sub(r"[^a-z]", "", label.lower())
    return normalized in {"benign", "benigntraffic", "normal", "normaltraffic"}


def predict_csv(uploaded_file, model_key: str) -> dict:
    """Run inference on a CSV containing raw, unscaled training features.

    The optional target column named 'label' is ignored. Features are ordered
    using feature_columns.pkl and transformed exactly once with scaler.pkl.
    """
    if model_key not in MODEL_FILES:
        raise ValueError("Unsupported model. Choose cnn, lstm or decision_tree.")
    _require_artifacts()
    scaler, encoder, feature_columns = _load_preprocessors()

    try:
        uploaded_file.seek(0)
        frame = pd.read_csv(uploaded_file)
    except Exception as exc:
        raise ValueError(f"Could not read the uploaded CSV file: {exc}") from exc

    if frame.empty:
        raise ValueError("The uploaded CSV file contains no data rows.")
    if "label" in frame.columns:
        frame = frame.drop(columns=["label"])

    missing = [col for col in feature_columns if col not in frame.columns]
    extra = [col for col in frame.columns if col not in feature_columns]
    if missing or extra:
        details = []
        if missing:
            details.append(f"missing columns: {missing[:10]}")
        if extra:
            details.append(f"unexpected columns: {extra[:10]}")
        raise ValueError("CSV feature mismatch; " + "; ".join(details))

    # Reorder to the exact training order; reject non-numeric feature values.
    X_frame = frame.loc[:, feature_columns].copy()
    invalid_text = []
    for col in feature_columns:
        original = X_frame[col]
        converted = pd.to_numeric(original, errors="coerce")
        # Missing values are normalized to zero as in preprocessing; non-empty
        # strings that cannot be parsed as numbers are rejected.
        bad_text = original.notna() & converted.isna()
        if bad_text.any():
            invalid_text.append(col)
        X_frame[col] = converted
    if invalid_text:
        raise ValueError(
            "Non-numeric values found in feature columns: " + ", ".join(invalid_text[:10])
        )

    X = X_frame.to_numpy(dtype=np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    try:
        X_scaled = scaler.transform(X).astype(np.float32)
    except Exception as exc:
        raise ValueError(f"Scaler could not transform this CSV: {exc}") from exc

    model = _load_model(model_key)
    confidence = None
    if model_key == "decision_tree":
        predicted = model.predict(X_scaled)
        if hasattr(model, "predict_proba"):
            try:
                confidence = np.max(model.predict_proba(X_scaled), axis=1)
            except Exception:
                confidence = None
    else:
        model_input = _prepare_model_input(model, X_scaled, len(feature_columns))
        probabilities = np.asarray(model.predict(model_input, verbose=0))
        if probabilities.ndim != 2 or probabilities.shape[1] < 2:
            raise RuntimeError(
                f"Expected multiclass probability output from {model_key.upper()}, got shape {probabilities.shape}."
            )
        predicted_ids = probabilities.argmax(axis=1)
        confidence = probabilities.max(axis=1)
        try:
            predicted = encoder.inverse_transform(predicted_ids.astype(int))
        except Exception as exc:
            raise RuntimeError(
                f"{model_key.upper()} output classes do not match encoder.pkl."
            ) from exc

    labels = _decode_predictions(predicted, encoder) if model_key == "decision_tree" else [str(x) for x in predicted]
    total = len(labels)
    benign = sum(_is_benign(label) for label in labels)
    attack = total - benign
    unique, counts = np.unique(np.asarray(labels, dtype=str), return_counts=True)
    distribution = {str(label): int(count) for label, count in zip(unique, counts)}

    response = {
        "total_flows": total,
        "benign_flows": benign,
        "attack_flows": attack,
        "detection_rate": round(attack / total * 100, 2) if total else 0.0,
        "class_distribution": distribution,
        "predictions": labels[:500],
        "predictions_returned": min(total, 500),
        "note": "Predictions are returned for the first 500 rows; summary counts cover the full file.",
    }
    if confidence is not None:
        response["confidence"] = [round(float(x), 6) for x in np.asarray(confidence).reshape(-1)[:500]]
    return response

