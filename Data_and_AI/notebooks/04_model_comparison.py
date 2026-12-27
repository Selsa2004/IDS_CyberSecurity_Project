# %%
# %%
# ============================================================
# CELLULE 1 — Importation des bibliothèques
# Objectif :
# Charger les bibliothèques nécessaires à la comparaison
# des modèles CNN, LSTM et Decision Tree.
# ============================================================

import os                          # Gestion des chemins et variables d'environnement
import json                        # Lecture/écriture des fichiers JSON de métriques et résumés
import time                        # Mesure du temps d'inférence / exécution lors de la comparaison
import warnings                    # Contrôle des avertissements non bloquants pendant l'évaluation
from pathlib import Path             # Manipulation orientée objet des chemins de dossiers/fichiers

import numpy as np                   # Calcul numérique, tenseurs et opérations sur les prédictions
import pandas as pd                  # Chargement des CSV prétraités et construction des tableaux comparatifs
import matplotlib.pyplot as plt    # Génération et exportation des graphiques comparatifs
import joblib                      # Rechargement des objets sérialisés (encodeur, colonnes, modèles sklearn)

# --- Métriques d'évaluation (scikit-learn) ---
from sklearn.metrics import (
    accuracy_score,                # Exactitude globale sur l'ensemble de test
    precision_score,               # Précision (macro ou pondérée selon le déséquilibre des classes)
    recall_score,                  # Rappel / sensibilité (macro ou pondérée)
    f1_score,                      # Score F1 (macro ou pondéré)
    confusion_matrix,              # Matrice de confusion multiclasse pour l'analyse d'erreurs
    classification_report          # Rapport détaillé précision / rappel / F1 par classe
)

# --- Modèle de référence (baseline) ---
from sklearn.tree import DecisionTreeClassifier  # Arbre de décision pour le typage/rechargement du baseline

# --- Frameworks Deep Learning (CNN & LSTM) ---
import tensorflow as tf            # Moteur d'exécution et chargement des modèles sauvegardés
import keras                       # API Keras 3.x (évite les ambiguïtés de tf.keras)

from IPython.display import display  # Affichage tabulaire enrichi des DataFrames dans Jupyter/PyCharm

# Ignore les avertissements mineurs (ex. dépréciations) pour garder les logs de comparaison lisibles
warnings.filterwarnings("ignore")

# --- Traçabilité de l'environnement d'exécution ---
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

# Répertoire courant d'exécution (ex. : Data_and_AI/notebooks dans Jupyter/PyCharm)
CURRENT_DIR = Path.cwd()

# Recherche du dossier racine Data_and_AI selon l'endroit d'où le script/notebook est lancé
if CURRENT_DIR.name == "notebooks":
    DATA_AI_DIR = CURRENT_DIR.parent               # Remonte de notebooks/ vers Data_and_AI/
elif CURRENT_DIR.name == "Data_and_AI":
    DATA_AI_DIR = CURRENT_DIR                      # Déjà positionné à la racine du projet
elif (CURRENT_DIR / "Data_and_AI").exists():
    DATA_AI_DIR = CURRENT_DIR / "Data_and_AI"      # Sous-dossier Data_and_AI détecté
else:
    raise FileNotFoundError(
        "Impossible de localiser le dossier Data_and_AI. "
        "Placez le notebook dans Data_and_AI/notebooks."
    )

# --- Sous-dossiers de données, modèles et résultats ---
DATA_DIR = DATA_AI_DIR / "data"                    # Données brutes et prétraitées
PROCESSED_DIR = DATA_DIR / "processed_data"        # Splits CSV générés par le prétraitement
SAVED_MODELS_DIR = DATA_AI_DIR / "saved_models"    # Modèles (.keras, .pkl) et contrats d'entrée
RESULTS_DIR = DATA_AI_DIR / "results"              # Rapports, matrices de confusion et résumés JSON

# Dossiers de résultats par modèle (alignés avec le pipeline de comparaison)
CNN_RESULTS_DIR = RESULTS_DIR / "CNN"
LSTM_RESULTS_DIR = RESULTS_DIR / "LSTM"
DT_RESULTS_DIR = RESULTS_DIR / "Decision_Tree"

# Dossier de sortie dédié à la synthèse comparative (créé automatiquement si absent)
COMPARISON_DIR = RESULTS_DIR / "Model_Comparison"
COMPARISON_DIR.mkdir(parents=True, exist_ok=True)

# --- Chemins des entrées communes d'évaluation ---
TEST_PATH = PROCESSED_DIR / "test_processed.csv"          # Jeu de test hors-SMOTE (34 classes)

FEATURES_PATH = SAVED_MODELS_DIR / "feature_columns.pkl"   # Ordre exact des 46 colonnes d'entrée
ENCODER_PATH = SAVED_MODELS_DIR / "encoder.pkl"            # Encodeur des 34 classes CICIoT23

# --- Chemins des modèles entraînés à comparer ---
CNN_MODEL_PATH = SAVED_MODELS_DIR / "best_cnn_model.keras"    # Meilleur checkpoint CNN
LSTM_MODEL_PATH = SAVED_MODELS_DIR / "best_lstm_model.keras"  # Meilleur checkpoint LSTM
DT_MODEL_PATH = SAVED_MODELS_DIR / "dt_model.pkl"             # Baseline Decision Tree (scikit-learn)

# --- Affichage récapitulatif de l'arborescence résolue ---
print("Data_and_AI :", DATA_AI_DIR)
print("Processed   :", PROCESSED_DIR)
print("Models      :", SAVED_MODELS_DIR)
print("Results     :", RESULTS_DIR)
print("Comparison  :", COMPARISON_DIR)

# --- Vérification d'existence des fichiers critiques avant chargement ---
print("\nVérification des chemins :")

for name, path in {
    "Test dataset": TEST_PATH,
    "Feature columns": FEATURES_PATH,
    "Label encoder": ENCODER_PATH,
    "CNN model": CNN_MODEL_PATH,
    "LSTM model": LSTM_MODEL_PATH,
    "Decision Tree model": DT_MODEL_PATH,
}.items():
    # Contrôle de présence uniquement (ajoutez path.stat().st_size > 0 si besoin de détecter les fichiers vides)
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

# Dictionnaire centralisant les métriques de test (34 classes, hors-SMOTE)
# pour les trois architectures évaluées : CNN, LSTM et Decision Tree.
# Les métriques "Macro" pondèrent chaque classe à égalité (sensibles aux attaques rares),
# tandis que les métriques "Weighted" reflètent le support réel de chaque classe.
test_metrics = {
    "CNN": {
        "Accuracy": 0.795247,            # Exactitude globale sur le jeu de test
        "Macro Precision": 0.540575,     # Précision moyenne non pondérée (34 classes)
        "Macro Recall": 0.626222,        # Rappel moyen non pondéré (sensibilité aux classes rares)
        "Macro F1": 0.529438,            # Score F1 macro (critère principal d'équité inter-classes)
        "Weighted Precision": 0.807602,  # Précision pondérée par le support
        "Weighted Recall": 0.795247,     # Rappel pondéré par le support
        "Weighted F1": 0.782590,         # Score F1 pondéré (dominé par les classes majoritaires)
    },

    "LSTM": {
        "Accuracy": 0.758895,            # Exactitude globale sur le jeu de test
        "Macro Precision": 0.532875,     # Précision moyenne non pondérée
        "Macro Recall": 0.597771,        # Rappel moyen non pondéré
        "Macro F1": 0.500665,            # Score F1 macro
        "Weighted Precision": 0.798345,  # Précision pondérée par le support
        "Weighted Recall": 0.758895,     # Rappel pondéré par le support
        "Weighted F1": 0.730710,         # Score F1 pondéré
    },

    "Decision Tree": {
        "Accuracy": 0.9862548445,            # Exactitude globale (baseline tabulaire)
        "Macro Precision": 0.8267853572,     # Précision macro
        "Macro Recall": 0.8535527363,        # Rappel macro
        "Macro F1": 0.8044882836,            # Score F1 macro
        "Weighted Precision": 0.9949422501,  # Précision pondérée
        "Weighted Recall": 0.9862548445,     # Rappel pondéré
        "Weighted F1": 0.9900231960,         # Score F1 pondéré
    }
}

# Conversion en DataFrame avec les noms de modèles en lignes (orient="index")
comparison_df = pd.DataFrame.from_dict(
    test_metrics,
    orient="index"
)

# Nomme l'index pour l'export CSV et l'affichage dans les tableaux/rapports
comparison_df.index.name = "Model"

# Affichage arrondi à 6 décimales pour préserver la précision des rapports LaTeX
print("=== Comparaison multiclasses — Test Set ===")
display(comparison_df.round(6))

# Identification du meilleur modèle selon Macro-F1 (robustesse face au déséquilibre)
best_model_macro = comparison_df["Macro F1"].idxmax()

# Identification du meilleur modèle selon Weighted-F1 (performance globale pondérée)
best_model_weighted = comparison_df["Weighted F1"].idxmax()

print("\nMeilleur modèle selon Macro-F1 :", best_model_macro)
print("Meilleur modèle selon Weighted-F1 :", best_model_weighted)

# Exportation du tableau comparatif vers results/Model_Comparison/ pour réutilisation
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

# Sous-ensemble des métriques clés pour éviter un graphique surchargé
# tout en couvrant l'exactitude globale, l'équité inter-classes (Macro) et le support (Weighted)
metrics_to_plot = [
    "Accuracy",
    "Macro Precision",
    "Macro Recall",
    "Macro F1",
    "Weighted F1"
]

# Extraction des colonnes sélectionnées depuis le DataFrame comparatif de la cellule 3
plot_df = comparison_df[metrics_to_plot]

# Transposition (.T) : place les métriques sur l'axe X et regroupe les 3 modèles en barres côte à côte
ax = plot_df.T.plot(
    kind="bar",
    figsize=(13, 6),
    width=0.8
)

# Titre, axes et marge haute (1.05) pour laisser de la place aux légendes/valeurs proches de 1.0
ax.set_title(
    "Comparaison des performances des trois modèles",
    fontsize=14
)
ax.set_ylabel("Score")
ax.set_xlabel("Métriques")
ax.set_ylim(0, 1.05)
ax.grid(axis="y", linestyle="--", alpha=0.4)  # Grille horizontale légère pour faciliter la lecture
ax.legend(title="Modèle")

plt.xticks(rotation=20, ha="right")  # Légère inclinaison pour éviter le chevauchement des noms de métriques
plt.tight_layout()

# Export haute résolution (200 DPI) avec bbox_inches="tight" pour ne pas couper les étiquettes externes
plt.savefig(
    COMPARISON_DIR / "multiclass_metrics_comparison.png",
    dpi=200,
    bbox_inches="tight"
)

plt.show()  # Affichage inline dans le notebook


# --- Comparaison spécifique des Macro-F1 ---
# Met en avant le critère le plus sensible aux classes rares/déséquilibrées de CICIoT23
plt.figure(figsize=(8, 5))

plt.bar(
    comparison_df.index,
    comparison_df["Macro F1"]
)

plt.title("Comparaison des Macro-F1")
plt.ylabel("Macro-F1")
plt.ylim(0, 1)
plt.grid(axis="y", linestyle="--", alpha=0.4)

# Annotation numérique au-dessus de chaque barre pour faciliter la citation dans le rapport
for i, value in enumerate(comparison_df["Macro F1"]):
    plt.text(
        i,
        value + 0.015,       # Petit décalage vertical au-dessus du sommet de la barre
        f"{value:.4f}",
        ha="center"
    )

plt.tight_layout()

# Sauvegarde du graphique dédié au Macro-F1 pour l'annexe ou la section résultats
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

# Dictionnaire centralisant les chemins des rapports CSV générés lors de l'évaluation
# de chaque modèle sur le jeu de test (34 classes CICIoT23).
REPORT_PATHS = {
    "CNN": CNN_RESULTS_DIR / "cnn_test_classification_report.csv",
    "LSTM": LSTM_RESULTS_DIR / "lstm_test_classification_report.csv",
    "Decision Tree": DT_RESULTS_DIR / "dt_test_classification_report.csv",
}

# Stocke les DataFrames nettoyés (une ligne par classe) indexés par le nom du modèle
class_reports = {}

for model_name, report_path in REPORT_PATHS.items():

    if report_path.exists():

        # Lecture du rapport exporté par sklearn (index_col=0 correspond aux noms de classes)
        report_df = pd.read_csv(report_path, index_col=0)

        # Conservation uniquement des lignes correspondant aux classes
        # (exclusion des lignes récapitulatives globales : accuracy, macro avg, weighted avg).
        report_df = report_df[
            ~report_df.index.astype(str).isin(
                ["accuracy", "macro avg", "weighted avg"]
            )
        ]

        class_reports[model_name] = report_df

        print(f"{model_name}: rapport chargé.")
        print("Nombre de classes :", len(report_df))

    else:
        # Signalement explicite si un modèle n'a pas encore exporté son rapport CSV
        print(f"ATTENTION : rapport absent pour {model_name}")
        print("Chemin recherché :", report_path)


# Comparaison des F1-scores par classe (uniquement si au moins un rapport est disponible)
if class_reports:

    # DataFrame aligné par nom de classe : colonnes = modèles, valeurs = f1-score
    f1_comparison = pd.DataFrame()

    for model_name, report_df in class_reports.items():

        if "f1-score" in report_df.columns:
            f1_comparison[model_name] = report_df["f1-score"]

    print("\n=== Comparaison des F1-scores par classe ===")
    display(f1_comparison.round(4))

    # Export CSV pour l'analyse statistique ou l'intégration dans le rapport/mémoire
    f1_comparison.to_csv(
        COMPARISON_DIR / "per_class_f1_comparison.csv"
    )

    # Visualisation des 15 classes ayant le plus faible F1 moyen
    # (permet de repérer les attaques rares, bruitées ou fortement recouvrantes).
    mean_f1 = f1_comparison.mean(axis=1).sort_values()

    weakest_classes = mean_f1.head(15).index

    weakest_df = f1_comparison.loc[weakest_classes]

    # Graphique en barres groupées pour comparer les 3 modèles sur ces 15 classes critiques
    ax = weakest_df.plot(
        kind="bar",
        figsize=(15, 6),
        width=0.8
    )

    ax.set_title("F1-score des 15 classes les plus difficiles")
    ax.set_ylabel("F1-score")
    ax.set_xlabel("Classe")
    ax.set_ylim(0, 1.05)                       # Marge haute pour préserver la lisibilité des sommets
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    plt.xticks(rotation=65, ha="right")        # Inclinaison des noms de classes pour éviter les collisions
    plt.tight_layout()

    # Sauvegarde haute résolution (200 DPI) avant affichage
    plt.savefig(
        COMPARISON_DIR / "weakest_classes_f1_comparison.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.show()

    # Tableau récapitulatif des moyennes F1 sur les 15 classes les plus faibles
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
# Transformer les prédictions multiclasses (34 classes) en
# prédictions binaires et comparer les trois modèles
# (CNN, LSTM, Decision Tree).
#
# Important :
# Il s'agit d'une évaluation binaire post-hoc (par regroupement
# des classes après inférence). Aucun modèle binaire n'est
# entraîné ici.
# ============================================================

# ---------- 1. Chargement des données de test ----------

# Vérifier l'existence du fichier de test avant de le charger
if not TEST_PATH.exists():
    raise FileNotFoundError(f"Dataset absent : {TEST_PATH}")

# Charger le jeu de test depuis le CSV
test_df = pd.read_csv(TEST_PATH)

# Charger la liste des colonnes de features et l'encodeur de labels
feature_columns = joblib.load(FEATURES_PATH)
label_encoder = joblib.load(ENCODER_PATH)

# Extraire la matrice d'entrée (float32) et les étiquettes réelles (int32)
X_test = test_df[feature_columns].to_numpy(dtype=np.float32)
y_test = test_df["label"].to_numpy(dtype=np.int32)

# Nombre total de classes dans la tâche multiclasse initiale
num_classes = len(label_encoder.classes_)

# Afficher un résumé des dimensions chargées
print("Nombre de lignes :", len(test_df))
print("Nombre de features :", X_test.shape[1])
print("Nombre de classes :", num_classes)

# Valider les dimensions attendues du jeu de données
assert X_test.shape[1] == 46
assert num_classes == 34


# ---------- 2. Identification de BenignTraffic ----------

# Rechercher l'index correspondant à "benigntraffic" (insensible à la casse)
benign_indices = [
    i
    for i, class_name in enumerate(label_encoder.classes_)
    if str(class_name).lower() == "benigntraffic"
]

# S'assurer qu'une seule classe correspond pour éviter toute ambiguïté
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

# Conversion de la vérité terrain en binaire : 0 = Benign, 1 = Attack
y_test_binary = (y_test != BENIGN_IDX).astype(np.int8)


# ---------- 3. Chargement des modèles ----------

# Vérifier que tous les fichiers modèles existent avant le chargement
for model_path in [
    CNN_MODEL_PATH,
    LSTM_MODEL_PATH,
    DT_MODEL_PATH
]:
    if not model_path.exists():
        raise FileNotFoundError(
            f"Modèle introuvable : {model_path}"
        )

# Charger les modèles Keras (CNN, LSTM) et l'arbre de décision (joblib)
model_cnn = keras.models.load_model(CNN_MODEL_PATH)
model_lstm = keras.models.load_model(LSTM_MODEL_PATH)
model_dt = joblib.load(DT_MODEL_PATH)

print("\nLes trois modèles ont été chargés.")


# ---------- 4. Préparation des entrées ----------

def prepare_deep_input(model, X):
    # Adapter la forme en 3D (échantillons, pas de temps, canaux) si le modèle l'exige
    if len(model.input_shape) == 3:
        return X.reshape(X.shape[0], X.shape[1], 1)

    # Sinon conserver la matrice 2D telle quelle
    return X


# ---------- 5. Prédictions par lots ----------

BATCH_SIZE = 10000  # Taille de lot pour limiter l'empreinte mémoire

binary_predictions = {}  # Prédictions binaires (0/1) par modèle
inference_times = {}     # Temps total d'inférence (en secondes) par modèle


def predict_deep_in_batches(model, X, batch_size=10000):
    predictions = []

    # Chronométrage haute précision de l'inférence
    start_time = time.perf_counter()

    # Parcourir X par tranches de taille batch_size
    for start in range(0, len(X), batch_size):
        end = min(start + batch_size, len(X))

        X_batch = X[start:end]
        X_batch = prepare_deep_input(model, X_batch)

        # Prédire les probabilités sur les 34 classes pour le lot courant
        probabilities = model.predict(
            X_batch,
            verbose=0,
            batch_size=batch_size
        )

        # Sélectionner la classe la plus probable pour chaque observation
        predictions.append(
            np.argmax(probabilities, axis=1)
        )

    elapsed = time.perf_counter() - start_time

    # Concaténer tous les lots et retourner le temps écoulé
    return np.concatenate(predictions), elapsed


# --- CNN ---
print("\nÉvaluation du CNN...")

cnn_predictions_34, cnn_time = predict_deep_in_batches(
    model_cnn,
    X_test,
    BATCH_SIZE
)

# Projeter les 34 classes vers le binaire (tout ce qui n'est pas Benign = Attack / 1)
binary_predictions["CNN"] = (
    cnn_predictions_34 != BENIGN_IDX
).astype(np.int8)

inference_times["CNN"] = cnn_time


# --- LSTM ---
print("Évaluation du LSTM...")

lstm_predictions_34, lstm_time = predict_deep_in_batches(
    model_lstm,
    X_test,
    BATCH_SIZE
)

# Projection binaire des prédictions LSTM
binary_predictions["LSTM"] = (
    lstm_predictions_34 != BENIGN_IDX
).astype(np.int8)

inference_times["LSTM"] = lstm_time


# --- Decision Tree ---
print("Évaluation du Decision Tree...")

dt_predictions_34 = []
start_time = time.perf_counter()

# Inférence par lots pour maintenir une mesure comparable aux modèles profonds
for start in range(0, len(X_test), BATCH_SIZE):
    end = min(start + BATCH_SIZE, len(X_test))

    dt_predictions_34.append(
        model_dt.predict(X_test[start:end])
    )

dt_predictions_34 = np.concatenate(dt_predictions_34)

dt_time = time.perf_counter() - start_time

# Projection binaire des prédictions de l'arbre de décision
binary_predictions["Decision Tree"] = (
    dt_predictions_34 != BENIGN_IDX
).astype(np.int8)

inference_times["Decision Tree"] = dt_time


# ---------- 6. Calcul des métriques binaires ----------

binary_results = []

for model_name, predictions in binary_predictions.items():
    binary_results.append({
        "Model": model_name,

        # Exactitude globale
        "Accuracy": accuracy_score(
            y_test_binary,
            predictions
        ),

        # Précision sur la classe positive (Attack)
        "Precision": precision_score(
            y_test_binary,
            predictions,
            zero_division=0
        ),

        # Rappel / sensibilité (taux de détection des attaques)
        "Recall": recall_score(
            y_test_binary,
            predictions,
            zero_division=0
        ),

        # Moyenne harmonique de la précision et du rappel
        "F1-score": f1_score(
            y_test_binary,
            predictions,
            zero_division=0
        ),

        # Temps d'inférence cumulé (secondes)
        "Inference time (s)": inference_times[model_name]
    })

# Construire le tableau comparatif indexé par modèle
binary_df = pd.DataFrame(binary_results).set_index("Model")

print("\n=== Résultats de l'évaluation binaire ===")
display(binary_df.round(6))

# Exporter les résultats vers un fichier CSV
binary_df.to_csv(
    COMPARISON_DIR / "binary_model_comparison.csv"
)

print("\nÉvaluation binaire terminée.")

# %%
# %%
# ============================================================
# CELLULE 7 — Matrices de confusion binaires
# Objectif :
# Comparer les vrais positifs (TP), vrais négatifs (TN),
# faux positifs (FP) et faux négatifs (FN) des trois modèles
# sur la classification binaire post-hoc (Benign vs Attack).
# ============================================================

# Créer une figure avec 3 sous-graphiques côte à côte (1 ligne, 3 colonnes)
fig, axes = plt.subplots(
    1,
    3,
    figsize=(17, 5)
)

# Associer chaque axe matplotlib au nom et aux prédictions binaires d'un modèle
for ax, (model_name, predictions) in zip(
    axes,
    binary_predictions.items()
):

    # Calculer la matrice de confusion 2x2 (0 = Benign, 1 = Attack)
    cm = confusion_matrix(
        y_test_binary,
        predictions,
        labels=[0, 1]
    )

    # Afficher la matrice sous forme de carte de chaleur (heatmap) en nuances de bleu
    image = ax.imshow(
        cm,
        interpolation="nearest",
        cmap="Blues"
    )

    # Configurer le titre et les noms des axes de chaque matrice
    ax.set_title(model_name)
    ax.set_xlabel("Prédictions")
    ax.set_ylabel("Valeurs réelles")

    # Définir la position et les étiquettes textuelles des classes sur les axes
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])

    ax.set_xticklabels(["Benign", "Attack"])
    ax.set_yticklabels(["Benign", "Attack"])

    # Seuil de luminosité pour choisir un texte blanc ou noir lisible dans chaque case
    threshold = cm.max() / 2

    # Parcourir les lignes (i = classe réelle) et colonnes (j = classe prédite)
    for i in range(2):
        for j in range(2):

            # Écrire l'effectif formaté avec séparateur de milliers au centre de la case
            ax.text(
                j,
                i,
                f"{cm[i, j]:,}",
                ha="center",
                va="center",
                color="white" if cm[i, j] > threshold else "black"
            )

    # Ajouter une barre d'échelle (colorbar) alignée sur la hauteur de l'axe
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)


# Titre global de la figure comparative
plt.suptitle(
    "Matrices de confusion binaires — Benign vs Attack",
    fontsize=14
)

# Ajuster automatiquement les espacements pour éviter les chevauchements
plt.tight_layout()

# Sauvegarder la figure en haute résolution (200 DPI) dans le dossier de comparaison
plt.savefig(
    COMPARISON_DIR / "binary_confusion_matrices.png",
    dpi=200,
    bbox_inches="tight"
)

# Afficher la figure dans la sortie de la cellule
plt.show()

# %%
# %%
# ============================================================
# CELLULE 8 — Visualisation des résultats graphiques
# Objectif :
# Afficher les courbes d'apprentissage et les matrices
# de confusion multiclasses déjà produites pendant
# l'entraînement ou l'évaluation initiale des modèles.
#
# Aucune nouvelle évaluation n'est réalisée ici : il s'agit
# uniquement d'un affichage de fichiers images existants.
# ============================================================

# Importation de Pillow pour charger les images PNG enregistrées sur disque
from PIL import Image


# Dictionnaire structurant les images à afficher par catégorie puis par modèle
IMAGE_GROUPS = {
    # Courbes d'apprentissage (uniquement pour les modèles neuronaux CNN et LSTM)
    "Training Curves": {
        "CNN": CNN_RESULTS_DIR / "cnn_training_curves.png",
        "LSTM": LSTM_RESULTS_DIR / "lstm_training_curves.png",
    },

    # Matrices de confusion multiclasses sur le jeu de test pour les 3 modèles
    "Multiclass Confusion Matrices": {
        "CNN": CNN_RESULTS_DIR / "cnn_test_confusion_matrix.png",
        "LSTM": LSTM_RESULTS_DIR / "lstm_test_confusion_matrix.png",
        "Decision Tree": DT_RESULTS_DIR / "dt_test_confusion_matrix.png",
    }
}


# Parcourir chaque groupe d'images (courbes puis matrices de confusion)
for group_title, images in IMAGE_GROUPS.items():

    # Afficher un séparateur textuel dans la sortie de la cellule
    print("\n" + "=" * 60)
    print(group_title)
    print("=" * 60)

    # Créer une ligne de sous-graphiques adaptée au nombre d'images du groupe
    fig, axes = plt.subplots(
        1,
        len(images),
        figsize=(8 * len(images), 6)
    )

    # Garantir que `axes` soit itérable même s'il n'y a qu'un seul sous-graphique
    if len(images) == 1:
        axes = [axes]

    # Associer chaque axe matplotlib au nom du modèle et au chemin de son image
    for ax, (model_name, image_path) in zip(
        axes,
        images.items()
    ):

        # Vérifier si le fichier image existe avant de tenter de l'ouvrir
        if image_path.exists():

            # Charger l'image et l'afficher sans axes ni graduations
            img = Image.open(image_path)

            ax.imshow(img)
            ax.set_title(model_name)
            ax.axis("off")

        else:

            # Afficher un message d'avertissement centré si le fichier est absent
            ax.text(
                0.5,
                0.5,
                f"Image manquante\n{image_path.name}",
                ha="center",
                va="center"
            )

            ax.set_title(model_name)
            ax.axis("off")

    # Ajouter le titre global du groupe, ajuster l'espacement et afficher la figure
    plt.suptitle(group_title)
    plt.tight_layout()
    plt.show()

# %%
# %%
# ============================================================
# CELLULE 9 — Ablation : permutation de l'ordre des features
# Objectif :
# Étudier la sensibilité du modèle LSTM à l'ordre des
# caractéristiques d'entrée.
#
# Important :
# Cette expérience ne constitue pas une preuve de l'apprentissage
# de dépendances temporelles réelles (l'axe des features n'est
# pas nécessairement une série chronologique).
# ============================================================

# ---------- 1. Ordre original ----------

def evaluate_lstm_order(model, X, y, batch_size=10000):
    # Stocker les classes prédites pour chaque lot
    predictions = []

    # Parcourir les données par lots pour limiter l'usage mémoire
    for start in range(0, len(X), batch_size):
        end = min(start + batch_size, len(X))

        # Mettre le lot au format 3D attendu par le LSTM : (échantillons, features, 1)
        X_batch = X[start:end].reshape(
            end - start,
            X.shape[1],
            1
        )

        # Prédire la distribution de probabilités sur toutes les classes
        probabilities = model.predict(
            X_batch,
            verbose=0,
            batch_size=batch_size
        )

        # Retenir l'indice de classe de probabilité maximale
        predictions.append(
            np.argmax(probabilities, axis=1)
        )

    # Concaténer les prédictions de tous les lots en un seul vecteur
    predictions = np.concatenate(predictions)

    # Calculer et retourner l'ensemble des métriques multiclasses
    return {
        # Exactitude globale
        "accuracy": float(
            accuracy_score(y, predictions)
        ),

        # Précision pondérée par le support de chaque classe
        "precision_weighted": float(
            precision_score(
                y,
                predictions,
                average="weighted",
                zero_division=0
            )
        ),

        # Rappel pondéré par le support de chaque classe
        "recall_weighted": float(
            recall_score(
                y,
                predictions,
                average="weighted",
                zero_division=0
            )
        ),

        # F1-score pondéré (sensible aux classes majoritaires)
        "f1_weighted": float(
            f1_score(
                y,
                predictions,
                average="weighted",
                zero_division=0
            )
        ),

        # Macro-F1 (moyenne non pondérée, sensible aux classes rares)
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

# Mesurer les performances de référence avec l'ordre d'origine des colonnes
res_original = evaluate_lstm_order(
    model_lstm,
    X_test,
    y_test
)

print(res_original)


# ---------- 2. Permutation aléatoire ----------

# Fixer une graine aléatoire pour rendre la permutation reproductible
rng = np.random.RandomState(42)

# Générer une permutation aléatoire des indices de features
permutation = rng.permutation(
    len(feature_columns)
)

# Réordonner les colonnes de X_test selon la permutation générée
X_test_permuted = X_test[:, permutation]

print("\nÉvaluation avec l'ordre permuté...")

# Réévaluer le même modèle sans réentraînement sur les données permutées
res_permuted = evaluate_lstm_order(
    model_lstm,
    X_test_permuted,
    y_test
)

print(res_permuted)


# ---------- 3. Comparaison ----------

# Construire un tableau comparatif côte à côte (Original vs Permuté)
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


# Écarts positifs = baisse de performance après permutation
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

# Classifier la sensibilité selon la chute d'Accuracy observée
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

# Structurer l'ensemble des résultats et métadonnées pour l'export JSON
ablation_out = {
    "experiment": "feature_order_permutation",
    "random_state": 42,
    "original_order": res_original,
    "permuted_order": res_permuted,
    "delta_accuracy": float(delta_accuracy),
    "delta_macro_f1": float(delta_macro_f1),
    "interpretation": interpretation
}

# Enregistrer le rapport JSON en UTF-8 (sans échapper les accents)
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

# Enregistrer également le tableau comparatif au format CSV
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
# les étiquettes de l'ensemble du jeu de test.
#
# Les valeurs de `inference_times` proviennent de la mesure
# effectuée lors de l'évaluation binaire (cellule 6) sur X_test.
# ============================================================

# Construire un DataFrame récapitulatif du temps total et normalisé par modèle
inference_df = pd.DataFrame([
    {
        "Model": model_name,
        # Temps total d'inférence mesuré en secondes
        "Inference time (s)": elapsed,
        # Taille totale du jeu de test évalué
        "Number of samples": len(X_test),
        # Temps normalisé pour 1 000 échantillons (utile pour comparer à taille différente)
        "Time per 1000 samples (s)": (
            elapsed / len(X_test) * 1000
        )
    }

    for model_name, elapsed in inference_times.items()
]).set_index("Model")


# Afficher le tableau arrondi à 6 décimales dans la sortie du notebook
print("=== Temps d'inférence ===")
display(inference_df.round(6))


# ---------- Graphique comparatif ----------

# Créer la figure avec une taille lisible pour un diagramme en barres simple
plt.figure(figsize=(8, 5))

# Tracer le temps total d'inférence pour chaque modèle
plt.bar(
    inference_df.index,
    inference_df["Inference time (s)"]
)

# Titre, étiquette de l'axe vertical et grille horizontale discrète
plt.title("Temps d'inférence sur le jeu de test")
plt.ylabel("Temps (secondes)")
plt.grid(axis="y", linestyle="--", alpha=0.4)

# Annoter chaque barre avec sa valeur exacte en secondes (2 décimales)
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

# Ajuster les marges pour éviter toute troncature des étiquettes
plt.tight_layout()

# Enregistrer le graphique en haute résolution dans le dossier de comparaison
plt.savefig(
    COMPARISON_DIR / "inference_time_comparison.png",
    dpi=200,
    bbox_inches="tight"
)

# Afficher la figure dans la cellule
plt.show()

# Exporter le tableau des temps d'inférence au format CSV
inference_df.to_csv(
    COMPARISON_DIR / "inference_time_comparison.csv"
)

# %%
# %%
# ============================================================
# CELLULE 11 — Discussion scientifique et limites
# Objectif :
# Résumer les observations principales de la comparaison
# multiclasse et identifier les limites expérimentales,
# architecturales et méthodologiques.
# ============================================================

# Afficher l'en-tête de la section de synthèse dans la sortie du notebook
print("=" * 75)
print("DISCUSSION SCIENTIFIQUE")
print("=" * 75)


# ---------- 1. Classement selon Macro-F1 ----------

# Trier les modèles du meilleur au moins bon selon le score Macro-F1
ranking = comparison_df["Macro F1"].sort_values(
    ascending=False
)

print("\n1. Classement selon Macro-F1 :")

# Parcourir le classement numéroté à partir de 1
for rank, (model_name, score) in enumerate(
    ranking.items(),
    start=1
):

    print(
        f"{rank}. {model_name}: {score:.6f}"
    )


# ---------- 2. Analyse des résultats ----------

print("\n2. Observations principales :")

# Comparaison globale et rôle des métriques pondérées vs non pondérées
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

# Illustration par des attaques peu représentées dans le jeu de données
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

# Biais inductif des réseaux 1D/récurrents sur des données tabulaires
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

# Dépendances expérimentales et validité méthodologique de l'évaluation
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

# Rappel de la séparation validation / test pour l'ajustement de `max_depth`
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

# `best_model_macro` est supposé défini dans une cellule précédente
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
# Centraliser et sauvegarder les tableaux comparatifs,
# les métriques, l'ablation et les conclusions dans les
# formats CSV, JSON et LaTeX (pour rapport ou article).
# ============================================================

# ---------- 1. Tableau multiclasses ----------

# Remettre l'index (nom du modèle) en colonne pour un export CSV plat
multiclass_export = comparison_df.reset_index()

multiclass_export.to_csv(
    COMPARISON_DIR / "multiclass_model_comparison.csv",
    index=False
)


# ---------- 2. Tableau binaire ----------

# Exporter les résultats d'évaluation binaire post-hoc (Benign vs Attack)
binary_export = binary_df.reset_index()

binary_export.to_csv(
    COMPARISON_DIR / "binary_model_comparison.csv",
    index=False
)


# ---------- 3. Tableau des temps d'inférence ----------

# Exporter les temps d'inférence globaux et normalisés
inference_export = inference_df.reset_index()

inference_export.to_csv(
    COMPARISON_DIR / "inference_time_comparison.csv",
    index=False
)


# ---------- 4. Construction du fichier JSON principal ----------

# Assembler un résumé structuré regroupant métadonnées, résultats et ablation
comparison_output = {
    "project": "IoT Network Intrusion Detection",

    # Métadonnées du jeu de test et conversion explicite en types natifs JSON
    "dataset": {
        "name": "CICIoT2023",
        "test_samples": int(len(X_test)),
        "number_of_features": int(X_test.shape[1]),
        "number_of_classes": int(num_classes),
        "benign_class": str(
            label_encoder.classes_[BENIGN_IDX]
        )
    },

    # Résultats multiclasses issus du dictionnaire `test_metrics` des cellules précédentes
    "multiclass_results": {
        model_name: {
            metric: float(value)
            for metric, value in metrics.items()
        }

        for model_name, metrics in test_metrics.items()
    },

    # Résultats binaires extraits ligne par ligne de `binary_df`
    "binary_results": {
        model_name: {
            metric: float(value)
            for metric, value in row.items()
        }

        for model_name, row in binary_df.iterrows()
    },

    # Temps d'inférence cumulés (en secondes) par modèle
    "inference_times_seconds": {
        model_name: float(value)
        for model_name, value in inference_times.items()
    },

    # Synthèse des meilleurs modèles selon deux critères complémentaires
    "best_model": {
        "according_to_macro_f1": str(best_model_macro),
        "according_to_weighted_f1": str(best_model_weighted)
    },

    # Résultats de l'expérience d'ablation sur l'ordre des features (cellule 9)
    "ablation_lstm": ablation_out
}


# Écrire le JSON principal en UTF-8 avec indentation lisible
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

# Générer les tableaux LaTeX formatés à 4 décimales pour intégration directe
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


# Sauvegarder chaque tableau LaTeX dans un fichier `.tex` distinct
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

# Lister les fichiers présents dans COMPARISON_DIR avec leur taille en Ko
for path in sorted(COMPARISON_DIR.iterdir()):

    if path.is_file():

        print(
            f"{path.name:50s} "
            f"{path.stat().st_size / 1024:.2f} KB"
        )


print("\nMeilleur modèle selon Macro-F1 :", best_model_macro)

print("\nTous les résultats ont été sauvegardés dans :")
print(COMPARISON_DIR)


