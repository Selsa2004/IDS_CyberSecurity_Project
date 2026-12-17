"""Lazy model loading and CSV prediction adapter.
Place trained artifacts in 1_Data_and_AI/saved_models before enabling real predictions.
"""
from pathlib import Path
import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = PROJECT_ROOT / "1_Data_and_AI" / "saved_models"
MODEL_FILES = {
    "cnn": ARTIFACTS / "best_cnn_model.keras",
    "lstm": ARTIFACTS / "best_lstm_model.keras",
    "decision_tree": ARTIFACTS / "dt_model.pkl",
}

def artifacts_status():
    required = ["scaler.pkl", "encoder.pkl", "feature_columns.pkl"]
    status = {name: (ARTIFACTS / name).exists() for name in required}
    status.update({f"model_{key}": path.exists() for key, path in MODEL_FILES.items()})
    return status

def predict_csv(uploaded_file, model_key):
    """Returns row-level predictions. Raises a clear error until artifacts exist."""
    status = artifacts_status()
    missing = [name for name, exists in status.items() if not exists]
    if missing:
        raise RuntimeError("Model artifacts are missing: " + ", ".join(missing))
    if model_key not in MODEL_FILES:
        raise ValueError("Unsupported model selection.")
    try:
        feature_columns = joblib.load(ARTIFACTS / "feature_columns.pkl")
        scaler = joblib.load(ARTIFACTS / "scaler.pkl")
        encoder = joblib.load(ARTIFACTS / "encoder.pkl")
        frame = pd.read_csv(uploaded_file)
        # A prediction file must contain exactly the training features (label is optional and ignored).
        if "label" in frame.columns:
            frame = frame.drop(columns=["label"])
        missing_columns = [c for c in feature_columns if c not in frame.columns]
        extra_columns = [c for c in frame.columns if c not in feature_columns]
        if missing_columns or extra_columns:
            raise ValueError(f"CSV feature mismatch. Missing: {missing_columns[:8]}; unexpected: {extra_columns[:8]}")
        X = frame[feature_columns].replace([float("inf"), float("-inf")], 0).fillna(0)
        X_scaled = scaler.transform(X)
        if model_key == "decision_tree":
            model = joblib.load(MODEL_FILES[model_key])
            predicted = model.predict(X_scaled)
        else:
            try:
                from tensorflow.keras.models import load_model
            except ImportError as exc:
                raise RuntimeError("TensorFlow is required for CNN/LSTM inference. Install tensorflow in this environment.") from exc
            model = load_model(MODEL_FILES[model_key])
            predicted_ids = model.predict(X_scaled.reshape((len(X_scaled), len(feature_columns), 1)), verbose=0).argmax(axis=1)
            predicted = encoder.inverse_transform(predicted_ids)
        # Decision Tree may predict encoded class IDs depending on training pipeline.
        if len(predicted) and isinstance(predicted[0], (int,)):
            try:
                predicted = encoder.inverse_transform(predicted.astype(int))
            except Exception:
                pass
        labels = [str(value) for value in predicted]
        benign = sum(label.lower() in {"benign", "benigntraffic", "benign traffic"} for label in labels)
        total = len(labels)
        return {"total_flows": total, "benign_flows": benign, "attack_flows": total-benign,
                "detection_rate": round(((total-benign)/total)*100, 2) if total else 0,
                "predictions": labels[:500], "note": "Only the first 500 row labels are returned to the browser."}
    except (ValueError, RuntimeError):
        raise
    except Exception as exc:
        raise RuntimeError(f"Prediction failed: {exc}") from exc
