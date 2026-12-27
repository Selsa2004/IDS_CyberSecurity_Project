# %%
# %%
# ============================================================
# CELLULE 1 — Importation des bibliothèques
# Objectif :
# Charger les bibliothèques nécessaires à la comparaison
# des modèles CNN, LSTM et Decision Tree.
# ============================================================

import os
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from sklearn.tree import DecisionTreeClassifier

import tensorflow as tf
import keras

from IPython.display import display

warnings.filterwarnings("ignore")

print("Bibliothèques chargées avec succès.")
print("TensorFlow :", tf.__version__)
print("Keras      :", keras.__version__)
print("NumPy      :", np.__version__)
print("Pandas     :", pd.__version__)

# %%
# %%
# ============================================================
# CELLULE 2 — Configuration des chemins
# Objectif :
# Définir les chemins du projet Data_and_AI et vérifier
# la présence des fichiers nécessaires.
# ============================================================

CURRENT_DIR = Path.cwd()

# Recherche du dossier Data_and_AI
if CURRENT_DIR.name == "notebooks":
    DATA_AI_DIR = CURRENT_DIR.parent
elif CURRENT_DIR.name == "Data_and_AI":
    DATA_AI_DIR = CURRENT_DIR
elif (CURRENT_DIR / "Data_and_AI").exists():
    DATA_AI_DIR = CURRENT_DIR / "Data_and_AI"
else:
    raise FileNotFoundError(
        "Impossible de localiser le dossier Data_and_AI. "
        "Placez le notebook dans Data_and_AI/notebooks."
    )

DATA_DIR = DATA_AI_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed_data"
SAVED_MODELS_DIR = DATA_AI_DIR / "saved_models"
RESULTS_DIR = DATA_AI_DIR / "results"

CNN_RESULTS_DIR = RESULTS_DIR / "CNN"
LSTM_RESULTS_DIR = RESULTS_DIR / "LSTM"
DT_RESULTS_DIR = RESULTS_DIR / "Decision_Tree"

COMPARISON_DIR = RESULTS_DIR / "Model_Comparison"
COMPARISON_DIR.mkdir(parents=True, exist_ok=True)

TEST_PATH = PROCESSED_DIR / "test_processed.csv"

FEATURES_PATH = SAVED_MODELS_DIR / "feature_columns.pkl"
ENCODER_PATH = SAVED_MODELS_DIR / "encoder.pkl"

CNN_MODEL_PATH = SAVED_MODELS_DIR / "best_cnn_model.keras"
LSTM_MODEL_PATH = SAVED_MODELS_DIR / "best_lstm_model.keras"
DT_MODEL_PATH = SAVED_MODELS_DIR / "dt_model.pkl"

print("Data_and_AI :", DATA_AI_DIR)
print("Processed   :", PROCESSED_DIR)
print("Models      :", SAVED_MODELS_DIR)
print("Results     :", RESULTS_DIR)
print("Comparison  :", COMPARISON_DIR)

print("\nVérification des chemins :")

for name, path in {
    "Test dataset": TEST_PATH,
    "Feature columns": FEATURES_PATH,
    "Label encoder": ENCODER_PATH,
    "CNN model": CNN_MODEL_PATH,
    "LSTM model": LSTM_MODEL_PATH,
    "Decision Tree model": DT_MODEL_PATH,
}.items():
    print(f"{name:22s} : {'OK' if path.exists() else 'MISSING'}")

# %%
# %%
# ============================================================
# CELLULE 3 — Comparaison multiclasses des trois modèles
# Objectif :
# Comparer les performances finales sur le jeu de test.
#
# Les valeurs ci-dessous correspondent aux résultats
# expérimentaux déjà obtenus.
# ============================================================

test_metrics = {
    "CNN": {
        "Accuracy": 0.795247,
        "Macro Precision": 0.540575,
        "Macro Recall": 0.626222,
        "Macro F1": 0.529438,
        "Weighted Precision": 0.807602,
        "Weighted Recall": 0.795247,
        "Weighted F1": 0.782590,
    },

    "LSTM": {
        "Accuracy": 0.758895,
        "Macro Precision": 0.532875,
        "Macro Recall": 0.597771,
        "Macro F1": 0.500665,
        "Weighted Precision": 0.798345,
        "Weighted Recall": 0.758895,
        "Weighted F1": 0.730710,
    },

    "Decision Tree": {
        "Accuracy": 0.9862548445,
        "Macro Precision": 0.8267853572,
        "Macro Recall": 0.8535527363,
        "Macro F1": 0.8044882836,
        "Weighted Precision": 0.9949422501,
        "Weighted Recall": 0.9862548445,
        "Weighted F1": 0.9900231960,
    }
}

comparison_df = pd.DataFrame.from_dict(
    test_metrics,
    orient="index"
)

comparison_df.index.name = "Model"

print("=== Comparaison multiclasses — Test Set ===")
display(comparison_df.round(6))

# Identification du meilleur modèle selon Macro-F1
best_model_macro = comparison_df["Macro F1"].idxmax()

# Identification du meilleur modèle selon Weighted-F1
best_model_weighted = comparison_df["Weighted F1"].idxmax()

print("\nMeilleur modèle selon Macro-F1 :", best_model_macro)
print("Meilleur modèle selon Weighted-F1 :", best_model_weighted)

comparison_df.to_csv(
    COMPARISON_DIR / "multiclass_model_comparison.csv"
)

# %%
# %%
# ============================================================
# CELLULE 4 — Visualisation des performances multiclasses
# Objectif :
# Comparer visuellement les métriques des trois modèles.
# ============================================================

metrics_to_plot = [
    "Accuracy",
    "Macro Precision",
    "Macro Recall",
    "Macro F1",
    "Weighted F1"
]

plot_df = comparison_df[metrics_to_plot]

ax = plot_df.T.plot(
    kind="bar",
    figsize=(13, 6),
    width=0.8
)

ax.set_title(
    "Comparaison des performances des trois modèles",
    fontsize=14
)
ax.set_ylabel("Score")
ax.set_xlabel("Métriques")
ax.set_ylim(0, 1.05)
ax.grid(axis="y", linestyle="--", alpha=0.4)
ax.legend(title="Modèle")

plt.xticks(rotation=20, ha="right")
plt.tight_layout()

plt.savefig(
    COMPARISON_DIR / "multiclass_metrics_comparison.png",
    dpi=200,
    bbox_inches="tight"
)

plt.show()


# Comparaison spécifique des Macro-F1
plt.figure(figsize=(8, 5))

plt.bar(
    comparison_df.index,
    comparison_df["Macro F1"]
)

plt.title("Comparaison des Macro-F1")
plt.ylabel("Macro-F1")
plt.ylim(0, 1)
plt.grid(axis="y", linestyle="--", alpha=0.4)

for i, value in enumerate(comparison_df["Macro F1"]):
    plt.text(
        i,
        value + 0.015,
        f"{value:.4f}",
        ha="center"
    )

plt.tight_layout()

plt.savefig(
    COMPARISON_DIR / "macro_f1_comparison.png",
    dpi=200,
    bbox_inches="tight"
)

plt.show()

# %%
# %%
# ============================================================
# CELLULE 5 — Analyse détaillée par classe
# Objectif :
# Comparer Precision, Recall et F1-score pour les 34 classes.
# Les rapports sont lus depuis les résultats déjà sauvegardés.
# ============================================================

REPORT_PATHS = {
    "CNN": CNN_RESULTS_DIR / "cnn_test_classification_report.csv",
    "LSTM": LSTM_RESULTS_DIR / "lstm_test_classification_report.csv",
    "Decision Tree": DT_RESULTS_DIR / "dt_test_classification_report.csv",
}

class_reports = {}

for model_name, report_path in REPORT_PATHS.items():

    if report_path.exists():

        report_df = pd.read_csv(report_path, index_col=0)

        # Conservation uniquement des lignes correspondant aux classes.
        report_df = report_df[
            ~report_df.index.astype(str).isin(
                ["accuracy", "macro avg", "weighted avg"]
            )
        ]

        class_reports[model_name] = report_df

        print(f"{model_name}: rapport chargé.")
        print("Nombre de classes :", len(report_df))

    else:
        print(f"ATTENTION : rapport absent pour {model_name}")
        print("Chemin recherché :", report_path)


# Comparaison des F1-scores par classe
if class_reports:

    f1_comparison = pd.DataFrame()

    for model_name, report_df in class_reports.items():

        if "f1-score" in report_df.columns:
            f1_comparison[model_name] = report_df["f1-score"]

    print("\n=== Comparaison des F1-scores par classe ===")
    display(f1_comparison.round(4))

    f1_comparison.to_csv(
        COMPARISON_DIR / "per_class_f1_comparison.csv"
    )

    # Visualisation des 15 classes ayant le plus faible F1 moyen.
    mean_f1 = f1_comparison.mean(axis=1).sort_values()

    weakest_classes = mean_f1.head(15).index

    weakest_df = f1_comparison.loc[weakest_classes]

    ax = weakest_df.plot(
        kind="bar",
        figsize=(15, 6),
        width=0.8
    )

    ax.set_title("F1-score des 15 classes les plus difficiles")
    ax.set_ylabel("F1-score")
    ax.set_xlabel("Classe")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    plt.xticks(rotation=65, ha="right")
    plt.tight_layout()

    plt.savefig(
        COMPARISON_DIR / "weakest_classes_f1_comparison.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.show()

    print("\nClasses présentant les F1-scores moyens les plus faibles :")
    display(mean_f1.head(15).to_frame("Mean F1"))

else:
    print(
        "Aucun rapport de classification n'a été trouvé. "
        "Vérifiez les chemins des fichiers CSV."
    )

# %%
# %%
# ============================================================
# CELLULE 6 — Évaluation binaire Benign vs Attack
# Objectif :
# Transformer les prédictions multiclasses en prédictions
# binaires et comparer les trois modèles.
#
# Important :
# Il s'agit d'une évaluation binaire post-hoc.
# Aucun modèle binaire n'est entraîné ici.
# ============================================================

# ---------- 1. Chargement des données de test ----------

if not TEST_PATH.exists():
    raise FileNotFoundError(f"Dataset absent : {TEST_PATH}")

test_df = pd.read_csv(TEST_PATH)

feature_columns = joblib.load(FEATURES_PATH)
label_encoder = joblib.load(ENCODER_PATH)

X_test = test_df[feature_columns].to_numpy(dtype=np.float32)
y_test = test_df["label"].to_numpy(dtype=np.int32)

num_classes = len(label_encoder.classes_)

print("Nombre de lignes :", len(test_df))
print("Nombre de features :", X_test.shape[1])
print("Nombre de classes :", num_classes)

assert X_test.shape[1] == 46
assert num_classes == 34


# ---------- 2. Identification de BenignTraffic ----------

benign_indices = [
    i
    for i, class_name in enumerate(label_encoder.classes_)
    if str(class_name).lower() == "benigntraffic"
]

assert len(benign_indices) == 1, (
    f"Classe BenignTraffic introuvable ou ambiguë : {benign_indices}"
)

BENIGN_IDX = benign_indices[0]

print(
    "Classe BenignTraffic :",
    label_encoder.classes_[BENIGN_IDX],
    "-> index",
    BENIGN_IDX
)

# Conversion de la vérité terrain en binaire.
y_test_binary = (y_test != BENIGN_IDX).astype(np.int8)


# ---------- 3. Chargement des modèles ----------

for model_path in [
    CNN_MODEL_PATH,
    LSTM_MODEL_PATH,
    DT_MODEL_PATH
]:
    if not model_path.exists():
        raise FileNotFoundError(
            f"Modèle introuvable : {model_path}"
        )

model_cnn = keras.models.load_model(CNN_MODEL_PATH)
model_lstm = keras.models.load_model(LSTM_MODEL_PATH)
model_dt = joblib.load(DT_MODEL_PATH)

print("\nLes trois modèles ont été chargés.")


# ---------- 4. Préparation des entrées ----------

def prepare_deep_input(model, X):

    if len(model.input_shape) == 3:
        return X.reshape(X.shape[0], X.shape[1], 1)

    return X


# ---------- 5. Prédictions par lots ----------

BATCH_SIZE = 10000

binary_predictions = {}
inference_times = {}


def predict_deep_in_batches(model, X, batch_size=10000):

    predictions = []

    start_time = time.perf_counter()

    for start in range(0, len(X), batch_size):

        end = min(start + batch_size, len(X))

        X_batch = X[start:end]
        X_batch = prepare_deep_input(model, X_batch)

        probabilities = model.predict(
            X_batch,
            verbose=0,
            batch_size=batch_size
        )

        predictions.append(
            np.argmax(probabilities, axis=1)
        )

    elapsed = time.perf_counter() - start_time

    return np.concatenate(predictions), elapsed


# CNN
print("\nÉvaluation du CNN...")

cnn_predictions_34, cnn_time = predict_deep_in_batches(
    model_cnn,
    X_test,
    BATCH_SIZE
)

binary_predictions["CNN"] = (
    cnn_predictions_34 != BENIGN_IDX
).astype(np.int8)

inference_times["CNN"] = cnn_time


# LSTM
print("Évaluation du LSTM...")

lstm_predictions_34, lstm_time = predict_deep_in_batches(
    model_lstm,
    X_test,
    BATCH_SIZE
)

binary_predictions["LSTM"] = (
    lstm_predictions_34 != BENIGN_IDX
).astype(np.int8)

inference_times["LSTM"] = lstm_time


# Decision Tree
print("Évaluation du Decision Tree...")

dt_predictions_34 = []
start_time = time.perf_counter()

for start in range(0, len(X_test), BATCH_SIZE):

    end = min(start + BATCH_SIZE, len(X_test))

    dt_predictions_34.append(
        model_dt.predict(X_test[start:end])
    )

dt_predictions_34 = np.concatenate(dt_predictions_34)

dt_time = time.perf_counter() - start_time

binary_predictions["Decision Tree"] = (
    dt_predictions_34 != BENIGN_IDX
).astype(np.int8)

inference_times["Decision Tree"] = dt_time


# ---------- 6. Calcul des métriques binaires ----------

binary_results = []

for model_name, predictions in binary_predictions.items():

    binary_results.append({
        "Model": model_name,

        "Accuracy": accuracy_score(
            y_test_binary,
            predictions
        ),

        "Precision": precision_score(
            y_test_binary,
            predictions,
            zero_division=0
        ),

        "Recall": recall_score(
            y_test_binary,
            predictions,
            zero_division=0
        ),

        "F1-score": f1_score(
            y_test_binary,
            predictions,
            zero_division=0
        ),

        "Inference time (s)": inference_times[model_name]
    })


binary_df = pd.DataFrame(binary_results).set_index("Model")

print("\n=== Résultats de l'évaluation binaire ===")
display(binary_df.round(6))

binary_df.to_csv(
    COMPARISON_DIR / "binary_model_comparison.csv"
)

print("\nÉvaluation binaire terminée.")

# %%
# %%
# ============================================================
# CELLULE 7 — Matrices de confusion binaires
# Objectif :
# Comparer les vrais positifs, vrais négatifs,
# faux positifs et faux négatifs des trois modèles.
# ============================================================

fig, axes = plt.subplots(
    1,
    3,
    figsize=(17, 5)
)

for ax, (model_name, predictions) in zip(
    axes,
    binary_predictions.items()
):

    cm = confusion_matrix(
        y_test_binary,
        predictions,
        labels=[0, 1]
    )

    image = ax.imshow(
        cm,
        interpolation="nearest",
        cmap="Blues"
    )

    ax.set_title(model_name)
    ax.set_xlabel("Prédictions")
    ax.set_ylabel("Valeurs réelles")

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])

    ax.set_xticklabels(["Benign", "Attack"])
    ax.set_yticklabels(["Benign", "Attack"])

    # Affichage des effectifs dans les cases.
    threshold = cm.max() / 2

    for i in range(2):
        for j in range(2):

            ax.text(
                j,
                i,
                f"{cm[i, j]:,}",
                ha="center",
                va="center",
                color="white" if cm[i, j] > threshold else "black"
            )

    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)


plt.suptitle(
    "Matrices de confusion binaires — Benign vs Attack",
    fontsize=14
)

plt.tight_layout()

plt.savefig(
    COMPARISON_DIR / "binary_confusion_matrices.png",
    dpi=200,
    bbox_inches="tight"
)

plt.show()

# %%
# %%
# ============================================================
# CELLULE 8 — Visualisation des résultats graphiques
# Objectif :
# Afficher les courbes d'apprentissage et les matrices
# de confusion multiclasses déjà produites pendant
# l'entraînement des modèles.
#
# Aucune nouvelle évaluation n'est réalisée ici.
# ============================================================

from PIL import Image


IMAGE_GROUPS = {
    "Training Curves": {
        "CNN": CNN_RESULTS_DIR / "cnn_training_curves.png",
        "LSTM": LSTM_RESULTS_DIR / "lstm_training_curves.png",
    },

    "Multiclass Confusion Matrices": {
        "CNN": CNN_RESULTS_DIR / "cnn_test_confusion_matrix.png",
        "LSTM": LSTM_RESULTS_DIR / "lstm_test_confusion_matrix.png",
        "Decision Tree": DT_RESULTS_DIR / "dt_test_confusion_matrix.png",
    }
}


for group_title, images in IMAGE_GROUPS.items():

    print("\n" + "=" * 60)
    print(group_title)
    print("=" * 60)

    fig, axes = plt.subplots(
        1,
        len(images),
        figsize=(8 * len(images), 6)
    )

    if len(images) == 1:
        axes = [axes]

    for ax, (model_name, image_path) in zip(
        axes,
        images.items()
    ):

        if image_path.exists():

            img = Image.open(image_path)

            ax.imshow(img)
            ax.set_title(model_name)
            ax.axis("off")

        else:

            ax.text(
                0.5,
                0.5,
                f"Image manquante\n{image_path.name}",
                ha="center",
                va="center"
            )

            ax.set_title(model_name)
            ax.axis("off")

    plt.suptitle(group_title)
    plt.tight_layout()
    plt.show()

# %%
# %%
# ============================================================
# CELLULE 9 — Ablation : permutation de l'ordre des features
# Objectif :
# Étudier la sensibilité du LSTM à l'ordre des caractéristiques.
#
# Important :
# Cette expérience ne constitue pas une preuve de l'apprentissage
# de dépendances temporelles réelles.
# ============================================================

# ---------- 1. Ordre original ----------

def evaluate_lstm_order(model, X, y, batch_size=10000):

    predictions = []

    for start in range(0, len(X), batch_size):

        end = min(start + batch_size, len(X))

        X_batch = X[start:end].reshape(
            end - start,
            X.shape[1],
            1
        )

        probabilities = model.predict(
            X_batch,
            verbose=0,
            batch_size=batch_size
        )

        predictions.append(
            np.argmax(probabilities, axis=1)
        )

    predictions = np.concatenate(predictions)

    return {
        "accuracy": float(
            accuracy_score(y, predictions)
        ),

        "precision_weighted": float(
            precision_score(
                y,
                predictions,
                average="weighted",
                zero_division=0
            )
        ),

        "recall_weighted": float(
            recall_score(
                y,
                predictions,
                average="weighted",
                zero_division=0
            )
        ),

        "f1_weighted": float(
            f1_score(
                y,
                predictions,
                average="weighted",
                zero_division=0
            )
        ),

        "macro_f1": float(
            f1_score(
                y,
                predictions,
                average="macro",
                zero_division=0
            )
        )
    }


print("Évaluation avec l'ordre original...")

res_original = evaluate_lstm_order(
    model_lstm,
    X_test,
    y_test
)

print(res_original)


# ---------- 2. Permutation aléatoire ----------

rng = np.random.RandomState(42)

permutation = rng.permutation(
    len(feature_columns)
)

X_test_permuted = X_test[:, permutation]

print("\nÉvaluation avec l'ordre permuté...")

res_permuted = evaluate_lstm_order(
    model_lstm,
    X_test_permuted,
    y_test
)

print(res_permuted)


# ---------- 3. Comparaison ----------

ablation_df = pd.DataFrame([
    {
        "Feature order": "Original",
        **res_original
    },
    {
        "Feature order": "Random permutation",
        **res_permuted
    }
])

print("\n=== Ablation : ordre des caractéristiques ===")
display(ablation_df.round(6))


delta_accuracy = (
    res_original["accuracy"] -
    res_permuted["accuracy"]
)

delta_macro_f1 = (
    res_original["macro_f1"] -
    res_permuted["macro_f1"]
)

print("\nDifférence d'Accuracy :", round(delta_accuracy, 6))
print("Différence de Macro-F1 :", round(delta_macro_f1, 6))


# ---------- 4. Interprétation prudente ----------

if delta_accuracy > 0.05:

    interpretation = (
        "Le LSTM présente une forte sensibilité à la permutation "
        "de l'ordre des caractéristiques. Cela indique que les "
        "positions des features influencent ses prédictions. "
        "Ce résultat ne prouve toutefois pas l'apprentissage "
        "de dépendances temporelles réelles."
    )

elif delta_accuracy > 0:

    interpretation = (
        "Le LSTM présente une sensibilité modérée ou faible "
        "à la permutation des caractéristiques."
    )

else:

    interpretation = (
        "La permutation n'a pas entraîné de diminution "
        "de l'Accuracy dans cette expérience. "
        "Le résultat doit être interprété avec prudence."
    )


print("\nInterprétation :")
print(interpretation)


# ---------- 5. Sauvegarde ----------

ablation_out = {
    "experiment": "feature_order_permutation",
    "random_state": 42,
    "original_order": res_original,
    "permuted_order": res_permuted,
    "delta_accuracy": float(delta_accuracy),
    "delta_macro_f1": float(delta_macro_f1),
    "interpretation": interpretation
}

with open(
    COMPARISON_DIR / "lstm_ablation_feature_order.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        ablation_out,
        f,
        indent=4,
        ensure_ascii=False
    )

ablation_df.to_csv(
    COMPARISON_DIR / "lstm_ablation_feature_order.csv",
    index=False
)

print("\nRésultats de l'ablation sauvegardés.")

# %%
# %%
# ============================================================
# CELLULE 10 — Comparaison des temps d'inférence
# Objectif :
# Comparer le temps nécessaire à chaque modèle pour prédire
# les étiquettes du jeu de test.
#
# Les temps sont mesurés pendant l'évaluation binaire
# de la cellule 6, sur l'ensemble du test.
# ============================================================

inference_df = pd.DataFrame([
    {
        "Model": model_name,
        "Inference time (s)": elapsed,
        "Number of samples": len(X_test),
        "Time per 1000 samples (s)": (
            elapsed / len(X_test) * 1000
        )
    }

    for model_name, elapsed in inference_times.items()
]).set_index("Model")


print("=== Temps d'inférence ===")
display(inference_df.round(6))


# Graphique
plt.figure(figsize=(8, 5))

plt.bar(
    inference_df.index,
    inference_df["Inference time (s)"]
)

plt.title("Temps d'inférence sur le jeu de test")
plt.ylabel("Temps (secondes)")
plt.grid(axis="y", linestyle="--", alpha=0.4)

for i, value in enumerate(
    inference_df["Inference time (s)"]
):

    plt.text(
        i,
        value,
        f"{value:.2f}s",
        ha="center",
        va="bottom"
    )

plt.tight_layout()

plt.savefig(
    COMPARISON_DIR / "inference_time_comparison.png",
    dpi=200,
    bbox_inches="tight"
)

plt.show()

inference_df.to_csv(
    COMPARISON_DIR / "inference_time_comparison.csv"
)

# %%
# %%
# ============================================================
# CELLULE 11 — Discussion scientifique et limites
# Objectif :
# Résumer les observations principales de la comparaison
# et identifier les limites expérimentales.
# ============================================================

print("=" * 75)
print("DISCUSSION SCIENTIFIQUE")
print("=" * 75)


# ---------- 1. Classement selon Macro-F1 ----------

ranking = comparison_df["Macro F1"].sort_values(
    ascending=False
)

print("\n1. Classement selon Macro-F1 :")

for rank, (model_name, score) in enumerate(
    ranking.items(),
    start=1
):

    print(
        f"{rank}. {model_name}: {score:.6f}"
    )


# ---------- 2. Analyse des résultats ----------

print("\n2. Observations principales :")

print(
    "- Le Decision Tree obtient le meilleur Macro-F1 "
    "parmi les trois modèles évalués."
)

print(
    "- Le CNN obtient de meilleurs résultats que le LSTM "
    "sur les sept métriques globales du jeu de test."
)

print(
    "- Les performances Weighted peuvent être influencées "
    "par les classes majoritaires."
)

print(
    "- Le Macro-F1 donne une importance égale à chaque classe "
    "et permet donc de mieux observer les difficultés "
    "liées aux classes minoritaires."
)


# ---------- 3. Limites liées aux classes rares ----------

print("\n3. Limites liées au déséquilibre des classes :")

print(
    "- Certaines classes rares présentent des performances "
    "faibles, notamment Uploading_Attack, SqlInjection "
    "et XSS dans les résultats disponibles."
)

print(
    "- Une Accuracy élevée ne garantit pas une détection "
    "équilibrée de toutes les catégories d'attaques."
)


# ---------- 4. Limites architecturales ----------

print("\n4. Limites architecturales :")

print(
    "- Le CNN 1D traite les 46 caractéristiques comme "
    "un vecteur ordonné."
)

print(
    "- Le LSTM traite également les caractéristiques "
    "comme une pseudo-séquence."
)

print(
    "- Les 46 caractéristiques sont des variables tabulaires "
    "et ne représentent pas nécessairement des observations "
    "temporelles successives."
)


# ---------- 5. Limites de l'interprétation ----------

print("\n5. Précautions d'interprétation :")

print(
    "- Les résultats dépendent du prétraitement, "
    "de l'échantillonnage et de la distribution des classes."
)

print(
    "- Les temps d'inférence dépendent de l'environnement "
    "matériel et logiciel."
)

print(
    "- La supériorité du Decision Tree doit être interprétée "
    "en tenant compte des contrôles contre le Data Leakage."
)

print(
    "- Les performances sur le jeu de test ne doivent pas "
    "être utilisées pour choisir les hyperparamètres."
)


# ---------- 6. Vérification du choix du Decision Tree ----------

print("\n6. Sélection du Decision Tree :")

print(
    "Le max_depth = 20 a été sélectionné sur le jeu "
    "de validation selon le Macro-F1."
)

print(
    "Le jeu de test a ensuite été utilisé pour l'évaluation "
    "finale, sans sélectionner les hyperparamètres à partir "
    "de ses résultats."
)


# ---------- 7. Conclusion automatique ----------

print("\n7. Conclusion :")

print(
    f"Le meilleur modèle selon le Macro-F1 est : "
    f"{best_model_macro}."
)

print(
    "Cette conclusion concerne les résultats expérimentaux "
    "obtenus sur le jeu de test et ne remplace pas "
    "l'analyse détaillée des classes individuelles."
)

# %%
# %%
# ============================================================
# CELLULE 12 — Exportation finale
# Objectif :
# Sauvegarder les tableaux, les métriques et les conclusions
# dans les formats JSON, CSV et LaTeX.
# ============================================================

# ---------- 1. Tableau multiclasses ----------

multiclass_export = comparison_df.reset_index()

multiclass_export.to_csv(
    COMPARISON_DIR / "multiclass_model_comparison.csv",
    index=False
)


# ---------- 2. Tableau binaire ----------

binary_export = binary_df.reset_index()

binary_export.to_csv(
    COMPARISON_DIR / "binary_model_comparison.csv",
    index=False
)


# ---------- 3. Tableau des temps d'inférence ----------

inference_export = inference_df.reset_index()

inference_export.to_csv(
    COMPARISON_DIR / "inference_time_comparison.csv",
    index=False
)


# ---------- 4. Construction du fichier JSON principal ----------

comparison_output = {
    "project": "IoT Network Intrusion Detection",

    "dataset": {
        "name": "CICIoT2023",
        "test_samples": int(len(X_test)),
        "number_of_features": int(X_test.shape[1]),
        "number_of_classes": int(num_classes),
        "benign_class": str(
            label_encoder.classes_[BENIGN_IDX]
        )
    },

    "multiclass_results": {
        model_name: {
            metric: float(value)
            for metric, value in metrics.items()
        }

        for model_name, metrics in test_metrics.items()
    },

    "binary_results": {
        model_name: {
            metric: float(value)
            for metric, value in row.items()
        }

        for model_name, row in binary_df.iterrows()
    },

    "inference_times_seconds": {
        model_name: float(value)
        for model_name, value in inference_times.items()
    },

    "best_model": {
        "according_to_macro_f1": str(best_model_macro),
        "according_to_weighted_f1": str(best_model_weighted)
    },

    "ablation_lstm": ablation_out
}


with open(
    COMPARISON_DIR / "model_comparison_summary.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        comparison_output,
        f,
        indent=4,
        ensure_ascii=False
    )


# ---------- 5. Exportation LaTeX ----------

latex_multiclass = comparison_df.to_latex(
    index=True,
    float_format="%.4f"
)

latex_binary = binary_df.to_latex(
    index=True,
    float_format="%.4f"
)

latex_inference = inference_df.to_latex(
    index=True,
    float_format="%.4f"
)


with open(
    COMPARISON_DIR / "multiclass_comparison.tex",
    "w",
    encoding="utf-8"
) as f:

    f.write(latex_multiclass)


with open(
    COMPARISON_DIR / "binary_comparison.tex",
    "w",
    encoding="utf-8"
) as f:

    f.write(latex_binary)


with open(
    COMPARISON_DIR / "inference_comparison.tex",
    "w",
    encoding="utf-8"
) as f:

    f.write(latex_inference)


# ---------- 6. Résumé des fichiers générés ----------

print("=" * 70)
print("EXPORTATION TERMINÉE")
print("=" * 70)

for path in sorted(COMPARISON_DIR.iterdir()):

    if path.is_file():

        print(
            f"{path.name:50s} "
            f"{path.stat().st_size / 1024:.2f} KB"
        )


print("\nMeilleur modèle selon Macro-F1 :", best_model_macro)

print("\nTous les résultats ont été sauvegardés dans :")
print(COMPARISON_DIR)


