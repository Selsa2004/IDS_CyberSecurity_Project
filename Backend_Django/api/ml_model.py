# ============================================================
# api/ml_model.py — Chargement unique des modèles ML (Singleton)
# Rôle : charger CNN, LSTM, encodeur, scaler et ordre des colonnes
#        une seule fois au démarrage, puis prédire (single & batch).
# ============================================================
import os
import json
import joblib
import numpy as np
import keras

# --- Chemin vers saved_models/ ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAVED_MODELS = os.path.abspath(
    os.path.join(BASE_DIR, "..", "Data_and_AI", "saved_models")
)

# --- Singleton ---
_loaded = {}


def _load():
    """Charge tous les artefacts si ce n'est pas déjà fait."""
    if _loaded:
        return _loaded

    # 1. Contrat d'entrée
    _loaded["feature_cols"] = joblib.load(os.path.join(SAVED_MODELS, "feature_columns.pkl"))
    _loaded["encoder"]      = joblib.load(os.path.join(SAVED_MODELS, "encoder.pkl"))
    _loaded["scaler"]       = joblib.load(os.path.join(SAVED_MODELS, "scaler.pkl"))

    # 2. Modèles entraînés
    _loaded["model_cnn"]  = keras.models.load_model(os.path.join(SAVED_MODELS, "best_cnn_model.keras"))
    _loaded["model_lstm"] = keras.models.load_model(os.path.join(SAVED_MODELS, "best_lstm_model.keras"))

    # 3. Métriques
    with open(os.path.join(SAVED_MODELS, "cnn_metrics.json"))  as f:
        _loaded["metrics_cnn"]  = json.load(f)
    with open(os.path.join(SAVED_MODELS, "lstm_metrics.json")) as f:
        _loaded["metrics_lstm"] = json.load(f)
    with open(os.path.join(SAVED_MODELS, "dt_metrics.json"))   as f:
        _loaded["metrics_dt"]   = json.load(f)
    with open(os.path.join(SAVED_MODELS, "model_comparison.json")) as f:
        _loaded["comparison"]   = json.load(f)

    # 4. Classe Benign
    classes = _loaded["encoder"].classes_
    benign_idx = [i for i, c in enumerate(classes) if "benign" in str(c).lower()]
    _loaded["benign_idx"] = benign_idx[0] if benign_idx else None

    return _loaded


def get_all():
    return _load()


def predict_single(features: dict, model_name: str = "cnn"):
    """Prédit UN SEUL flux."""
    data = _load()
    feature_cols = data["feature_cols"]
    scaler       = data["scaler"]
    encoder      = data["encoder"]
    model        = data["model_cnn"] if model_name == "cnn" else data["model_lstm"]

    missing = [c for c in feature_cols if c not in features]
    if missing:
        raise ValueError(f"Caractéristiques manquantes: {missing[:5]}...")

    x = np.array([float(features[c]) for c in feature_cols], dtype="float32").reshape(1, -1)
    x_scaled = scaler.transform(x)

    if model_name == "cnn":
        x_in = x_scaled.reshape(1, x_scaled.shape[1], 1) if len(model.input_shape) == 3 else x_scaled
    else:
        x_in = x_scaled.reshape(1, x_scaled.shape[1], 1)

    proba = model.predict(x_in, verbose=0)[0]
    class_id = int(np.argmax(proba))
    class_name = str(encoder.classes_[class_id])
    is_attack = 0 if class_id == data["benign_idx"] else 1

    return {
        "model": model_name,
        "class_id": class_id,
        "class_name": class_name,
        "is_attack": is_attack,
        "label_binary": "Attack" if is_attack else "Benign",
        "probability": float(proba[class_id]),
    }


def predict_batch(df, model_name: str = "cnn"):
    """Prédit PLUSIEURS flux (CSV)."""
    data = _load()
    feature_cols = data["feature_cols"]
    scaler       = data["scaler"]
    encoder      = data["encoder"]
    model        = data["model_cnn"] if model_name == "cnn" else data["model_lstm"]

    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Colonnes manquantes: {missing[:5]}...")

    X = df[feature_cols].values.astype("float32")
    X_scaled = scaler.transform(X)

    if model_name == "cnn" and len(model.input_shape) == 3:
        X_in = X_scaled.reshape(X_scaled.shape[0], X_scaled.shape[1], 1)
    elif model_name == "lstm":
        X_in = X_scaled.reshape(X_scaled.shape[0], X_scaled.shape[1], 1)
    else:
        X_in = X_scaled

    proba = model.predict(X_in, verbose=0)
    ids = np.argmax(proba, axis=1)
    names = encoder.classes_[ids]
    is_attack_arr = (ids != data["benign_idx"]).astype(int)

    return {
        "predictions_id": ids.tolist(),
        "predictions_name": [str(n) for n in names],
        "is_attack": is_attack_arr.tolist(),
        "probabilities_max": proba.max(axis=1).tolist(),
    }
