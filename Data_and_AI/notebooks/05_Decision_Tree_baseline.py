# %%
# ============================================
# 1. IMPORT LIBRARIES (Importation des bibliothèques)
# ============================================

# Modules standards pour l'environnement, la sérialisation JSON, le chronométrage et les chemins
import os
import json
import time
import warnings
from pathlib import Path

# Sérialisation / chargement des modèles et objets pré-entraînés (ex. Decision Tree, encoders)
import joblib

# Calcul numérique et manipulation de tableaux / DataFrames
import numpy as np
import pandas as pd

# Bibliothèques de visualisation graphique (courbes, heatmaps, matrices de confusion)
import matplotlib.pyplot as plt
import seaborn as sns

# Modèle d'arbre de décision et utilitaire d'export textuel des règles de décision
from sklearn.tree import DecisionTreeClassifier, export_text

# Métriques d'évaluation pour la classification (globale, par classe et matrice de confusion)
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# Masquer les avertissements non bloquants (ex. dépréciations ou divisions nulles) pour garder la sortie lisible
warnings.filterwarnings("ignore")

# Confirmation du bon chargement des dépendances
print("All libraries imported successfully!")

# %%
# ============================================
# 2. CONFIGURATION (Paramètres globaux)
# ============================================

# Graine aléatoire fixe pour garantir la reproductibilité des expériences
SEED = 42

# Initialiser le générateur pseudo-aléatoire de NumPy avec la graine définie
np.random.seed(SEED)

# Hyperparamètres de l'arbre de décision (Decision Tree)
# Liste des profondeurs maximales candidates à tester (de 2 inclus à 22 inclus)
DEPTH_VALUES = list(range(2, 23))

# Nombre minimal d'échantillons requis pour diviser un nœud interne
MIN_SAMPLES_SPLIT = 20

# Nombre minimal d'échantillons requis pour former une feuille terminale
MIN_SAMPLES_LEAF = 10

# Traitement des données
# Taille des blocs (chunks) pour la lecture ou le traitement incrémental des fichiers volumineux
CHUNK_SIZE = 100_000

# Configuration générale du jeu de données (ex. CICIoT2023)
# Nombre de caractéristiques (features) attendues en entrée
N_FEATURES = 46

# Nombre total de classes attendues dans le problème multiclasse
EXPECTED_CLASSES = 34

# Confirmation de l'initialisation des paramètres
print("Configuration initialized successfully!")

# Affichage récapitulatif de la configuration active
print("Random seed:", SEED)
print("Depth candidates:", DEPTH_VALUES)
print("Minimum samples split:", MIN_SAMPLES_SPLIT)
print("Minimum samples leaf:", MIN_SAMPLES_LEAF)
print("Chunk size:", CHUNK_SIZE)

# %%
# ============================================
# 3. DEFINE PROJECT PATHS (Chemins du projet)
# ============================================

# Dossier contenant les jeux de données déjà prétraités (CSV)
DATA_DIR = Path("../data/processed_data")

# Dossier où sont enregistrés les modèles entraînés et les artefacts de prétraitement
MODEL_DIR = Path("../saved_models")

# Dossier dédié aux sorties d'évaluation de l'arbre de décision (CSV, JSON, figures)
RESULTS_DIR = Path("../results/Decision_Tree")

# Créer les répertoires de sortie ainsi que leurs parents si absents (sans erreur s'ils existent déjà)
MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Chemins vers les partitions prétraitées du jeu de données
TRAIN_PATH = DATA_DIR / "train_processed.csv"

VAL_PATH = DATA_DIR / "validation_processed.csv"

TEST_PATH = DATA_DIR / "test_processed.csv"

# Artefacts de prétraitement (encodage des étiquettes et ordre exact des colonnes)
ENCODER_PATH = MODEL_DIR / "encoder.pkl"

FEATURES_PATH = MODEL_DIR / "feature_columns.pkl"

# Chemin de sauvegarde du meilleur modèle Decision Tree sélectionné
BEST_MODEL_PATH = MODEL_DIR / "dt_model.pkl"

# Fichiers de résultats : suivi par profondeur et résumé global des métriques
DEPTH_RESULTS_PATH = RESULTS_DIR / "dt_depth_results.csv"

SUMMARY_PATH = RESULTS_DIR / "dt_metrics.json"

# Confirmation de l'initialisation des chemins
print("Project paths configured successfully!")

# Affichage des chemins absolus résolus pour faciliter le débogage
print("Data directory:", DATA_DIR.resolve())
print("Model directory:", MODEL_DIR.resolve())
print("Results directory:", RESULTS_DIR.resolve())

# %%
# ============================================
# 4. VERIFY INPUT FILES (Vérification des fichiers d'entrée)
# ============================================

# Liste exhaustive des jeux de données et artefacts requis pour l'entraînement et l'évaluation
required_files = [
    TRAIN_PATH,
    VAL_PATH,
    TEST_PATH,
    ENCODER_PATH,
    FEATURES_PATH
]

# Afficher l'en-tête de contrôle avant de parcourir les chemins
print("Checking required files...")
print("=" * 50)

# Vérifier l'existence de chaque fichier requis et interrompre l'exécution si un élément manque
for file_path in required_files:

    if not file_path.exists():
        raise FileNotFoundError(
            f"Required file not found: {file_path.resolve()}"
        )

    # Confirmer la présence du fichier en affichant son nom
    print("OK:", file_path.name)

# Message final indiquant que toutes les dépendances sur disque sont prêtes
print("\nAll required files are available!")

# %%
# ============================================
# 5. LOAD PREPROCESSING ARTIFACTS (Chargement des artefacts de prétraitement)
# ============================================

# Charger l'encodeur d'étiquettes (LabelEncoder) utilisé lors du prétraitement
label_encoder = joblib.load(ENCODER_PATH)

# Charger la liste ordonnée des colonnes de caractéristiques (features)
feature_columns = joblib.load(FEATURES_PATH)

# Convertir les classes encodées en liste Python pour faciliter l'inspection
class_names = list(label_encoder.classes_)

# Compter le nombre total de classes et de caractéristiques chargées
n_classes = len(class_names)

n_features = len(feature_columns)

# Confirmer le chargement des artefacts
print("Artifacts loaded successfully!")

# Afficher les dimensions récupérées
print("Number of features:", n_features)
print("Number of classes:", n_classes)

# Aperçu des 5 premières classes pour vérifier l'encodage
print("\nFirst classes:")
print(class_names[:5])

# Vérifier que les dimensions correspondent à la configuration attendue
assert n_features == N_FEATURES
assert n_classes == EXPECTED_CLASSES

# Vérifier l'unicité des noms de classes (absence de doublons)
assert len(set(class_names)) == n_classes

# Confirmer que toutes les vérifications d'intégrité sont réussies
print("\nAll artifact checks passed successfully!")

# %%
# ============================================
# 6. LOAD TRAINING DATA (Chargement des données d'entraînement)
# ============================================

# Charger le fichier CSV des données d'entraînement prétraitées
train_df = pd.read_csv(TRAIN_PATH)

# Confirmer le chargement du jeu d'entraînement
print("Training dataset loaded successfully!")

# Afficher les dimensions du DataFrame (lignes, colonnes)
print("Training shape:", train_df.shape)

# Afficher un aperçu des 5 premières lignes pour contrôler les valeurs
print("\nFirst rows:")
display(train_df.head())

# Construire la liste attendue des colonnes (features dans l'ordre + colonne cible `label`)
expected_columns = feature_columns + ["label"]

# Vérifier que les colonnes du CSV correspondent exactement à l'ordre attendu
assert list(train_df.columns) == expected_columns

# Extraire la matrice des caractéristiques en float32 pour réduire l'empreinte mémoire
X_train = train_df[feature_columns].to_numpy(
    dtype=np.float32
)

# Extraire le vecteur des étiquettes déjà encodées en entiers 32 bits
y_train = train_df["label"].to_numpy(
    dtype=np.int32
)

# Afficher les formes des tableaux NumPy obtenus
print("\nTraining arrays:")
print("X_train:", X_train.shape)
print("y_train:", y_train.shape)

# Libérer le DataFrame d'origine de la mémoire vive une fois les tableaux extraits
del train_df

# Vérifier le nombre de caractéristiques et l'alignement des longueurs X / y
assert X_train.shape[1] == n_features

assert len(X_train) == len(y_train)

# Vérifier que tous les identifiants de classe sont dans l'intervalle valide [0, n_classes - 1]
assert y_train.min() >= 0
assert y_train.max() < n_classes

# S'assurer de l'absence de valeurs NaN ou infinies dans les caractéristiques
assert np.all(np.isfinite(X_train))

# Confirmer que toutes les vérifications sur les données d'entraînement ont réussi
print("\nTraining data verified successfully!")

# %%
# ============================================
# 7. TRAINING CLASS DISTRIBUTION (Distribution des classes d'entraînement)
# ============================================

# Compter le nombre d'occurrences de chaque identifiant de classe dans y_train, trié par ID
train_distribution = pd.Series(
    y_train
).value_counts().sort_index()

# Construire un DataFrame récapitulatif associant ID, nom de classe et effectif
train_distribution_df = pd.DataFrame({
    "Class_ID": np.arange(n_classes),
    "Class_Name": class_names,
    "Number_of_Samples": [
        train_distribution.get(i, 0)
        for i in range(n_classes)
    ]
})

# Calculer la proportion en pourcentage de chaque classe par rapport au total
train_distribution_df["Percentage"] = (
    train_distribution_df["Number_of_Samples"]
    / len(y_train)
) * 100

# Afficher le tableau trié du plus grand effectif au plus petit pour repérer le déséquilibre
display(
    train_distribution_df.sort_values(
        "Number_of_Samples",
        ascending=False
    )
)

# Afficher le nombre de classes effectivement représentées (au moins 1 échantillon)
print("\nNumber of training classes:",
      len(train_distribution_df[
          train_distribution_df["Number_of_Samples"] > 0
      ]))

# Vérifier qu'aucune classe n'est absente du jeu d'entraînement
assert train_distribution_df[
    "Number_of_Samples"
].gt(0).all()

# Confirmer que la distribution d'entraînement a été validée
print("\nTraining distribution verified!")

# %%
# ============================================
# 8. EVALUATION HELPER FUNCTIONS (Fonctions auxiliaires d'évaluation)
# ============================================

def metrics_from_confusion_matrix(cm):
    # Convertir la matrice de confusion en flottants 64 bits pour éviter les troncatures entières
    cm = np.asarray(cm, dtype=np.float64)

    # Vrais positifs par classe : diagonale principale de la matrice
    true_positive = np.diag(cm)

    # Effectif réel de chaque classe (somme par ligne)
    actual_count = cm.sum(axis=1)

    # Effectif prédit pour chaque classe (somme par colonne)
    predicted_count = cm.sum(axis=0)

    # Précision par classe : TP / (TP + FP), protégée contre la division par zéro
    precision = np.divide(
        true_positive,
        predicted_count,
        out=np.zeros_like(true_positive),
        where=predicted_count != 0
    )

    # Rappel (sensibilité) par classe : TP / (TP + FN), protégé contre la division par zéro
    recall = np.divide(
        true_positive,
        actual_count,
        out=np.zeros_like(true_positive),
        where=actual_count != 0
    )

    # F1-score par classe : moyenne harmonique de précision et rappel
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) != 0
    )

    # Nombre total d'observations évaluées
    total = cm.sum()

    # Exactitude globale (Accuracy)
    accuracy = (
        true_positive.sum() / total
        if total > 0 else 0.0
    )

    # Moyennes pondérées par l'effectif réel de chaque classe (weighted)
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

    # Retourner un dictionnaire standardisé des métriques globales (macro et weighted)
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
    # Accumulateur global de la matrice de confusion sur l'ensemble du fichier CSV
    cm = np.zeros(
        (n_classes, n_classes),
        dtype=np.int64
    )

    total_samples = 0

    # Chronométrer la phase d'inférence et d'accumulation
    start_time = time.time()

    # Lire le CSV par blocs (chunks) pour maîtriser l'empreinte mémoire
    for chunk_number, chunk in enumerate(
        pd.read_csv(csv_path, chunksize=chunk_size),
        start=1
    ):

        # Extraire les caractéristiques en float32 et les étiquettes en int32 pour le bloc courant
        X_chunk = chunk[feature_columns].to_numpy(
            dtype=np.float32
        )

        y_chunk = chunk["label"].to_numpy(
            dtype=np.int32
        )

        # Prédire les classes du bloc avec le modèle entraîné
        predictions = model.predict(X_chunk)

        # Mettre à jour la matrice de confusion globale en fixant l'ordre des labels
        cm += confusion_matrix(
            y_chunk,
            predictions,
            labels=np.arange(n_classes)
        )

        total_samples += len(y_chunk)

        # Afficher la progression après chaque bloc traité
        print(
            f"Processed chunk {chunk_number} "
            f"| Samples: {total_samples:,}"
        )

    elapsed_time = time.time() - start_time

    # Calculer les métriques finales à partir de la matrice cumulée
    metrics = metrics_from_confusion_matrix(cm)

    # Ajouter le volume total traité et le temps d'exécution mesuré
    metrics["samples"] = int(total_samples)

    metrics["inference_time_seconds"] = float(elapsed_time)

    return metrics, cm


# Confirmer que les fonctions auxiliaires sont prêtes à l'emploi
print("Evaluation helper functions created successfully!")

# %%
# ============================================
# 9. VERIFY VALIDATION DATA (Vérification des données de validation)
# ============================================

# Compteur cumulé du nombre total de lignes lues dans le jeu de validation
validation_rows = 0

# Ensemble des identifiants de classes distincts rencontrés sur l'ensemble du fichier
validation_classes = set()

# Parcourir le CSV de validation par blocs pour éviter de le charger entièrement en mémoire
for chunk in pd.read_csv(
    VAL_PATH,
    chunksize=CHUNK_SIZE
):

    # Extraire les caractéristiques en float32 et les étiquettes en int32 pour le bloc courant
    X_chunk = chunk[feature_columns].to_numpy(
        dtype=np.float32
    )

    y_chunk = chunk["label"].to_numpy(
        dtype=np.int32
    )

    # Vérifier le nombre de colonnes de caractéristiques
    assert X_chunk.shape[1] == n_features

    # S'assurer de l'absence de valeurs NaN ou infinies dans le bloc
    assert np.all(np.isfinite(X_chunk))

    # Vérifier que les étiquettes restent dans l'intervalle valide [0, n_classes - 1]
    assert y_chunk.min() >= 0
    assert y_chunk.max() < n_classes

    # Accumuler le nombre d'échantillons traités
    validation_rows += len(chunk)

    # Ajouter les classes présentes dans ce bloc à l'ensemble global
    validation_classes.update(
        np.unique(y_chunk).tolist()
    )

# Confirmer que toutes les vérifications sur la validation ont réussi
print("Validation data verified successfully!")

# Afficher le volume total et le nombre de classes couvertes
print("Validation samples:", f"{validation_rows:,}")

print("Validation classes:", len(validation_classes))

# S'assurer que toutes les classes attendues sont représentées dans la validation
assert len(validation_classes) == n_classes

# %%
# ============================================
# 10. DECISION TREE HYPERPARAMETER TUNING (Recherche d'hyperparamètres)
# ============================================

# Liste pour enregistrer les performances de chaque profondeur testée
depth_results = []

# Variables de suivi pour conserver le meilleur modèle et ses scores de validation
best_model = None

best_depth = None

best_macro_f1 = -1.0

best_validation_accuracy = -1.0

# Explorer toutes les profondeurs maximales candidates définies dans DEPTH_VALUES
for depth in DEPTH_VALUES:

    print("\n" + "=" * 60)
    print(f"Training Decision Tree with max_depth={depth}")
    print("=" * 60)

    # Instancier l'arbre de décision avec pondération équilibrée des classes
    dt_model = DecisionTreeClassifier(
        criterion="gini",
        max_depth=depth,
        min_samples_split=MIN_SAMPLES_SPLIT,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        class_weight="balanced",
        random_state=SEED
    )

    # Entraîner le modèle sur l'ensemble d'entraînement et mesurer le temps écoulé
    start_time = time.time()

    dt_model.fit(
        X_train,
        y_train
    )

    training_time = time.time() - start_time

    # Évaluer le modèle sur le jeu de validation par blocs pour maîtriser la mémoire
    val_metrics, val_cm = evaluate_in_chunks(
        dt_model,
        VAL_PATH,
        CHUNK_SIZE
    )

    # Compiler les métriques clés et les temps d'exécution pour cette profondeur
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

    # Afficher un résumé des scores de validation obtenus à cette profondeur
    print("\nValidation results:")
    print("Accuracy:", f"{val_metrics['accuracy']:.6f}")
    print("Macro-F1:", f"{val_metrics['macro_f1']:.6f}")
    print("Weighted-F1:", f"{val_metrics['weighted_f1']:.6f}")

    # Sélectionner le meilleur modèle selon le Macro-F1, avec l'Accuracy comme critère de départage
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

        # Mettre à jour les meilleurs scores et conserver la référence du modèle gagnant
        best_macro_f1 = val_metrics["macro_f1"]

        best_validation_accuracy = val_metrics["accuracy"]

        best_depth = depth

        best_model = dt_model

        print("\nNew best model found!")

    else:

        # Libérer immédiatement les modèles non retenus pour réduire l'empreinte mémoire
        del dt_model

    # Afficher l'état courant de la sélection
    print("\nCurrent best depth:", best_depth)
    print("Current best Macro-F1:", f"{best_macro_f1:.6f}")


# Récapitulatif final de la recherche d'hyperparamètres
print("\n" + "=" * 60)
print("HYPERPARAMETER TUNING COMPLETED")
print("=" * 60)

print("Best depth:", best_depth)

print("Best Validation Macro-F1:",
      f"{best_macro_f1:.6f}")

print("Best Validation Accuracy:",
      f"{best_validation_accuracy:.6f}")

# Garantir qu'au moins un modèle valide a bien été sélectionné
assert best_model is not None

# %%
# ============================================
# 11. SAVE HYPERPARAMETER RESULTS (Sauvegarde des résultats de recherche)
# ============================================

# Convertir la liste des dictionnaires `depth_results` en DataFrame pandas
depth_results_df = pd.DataFrame(depth_results)

# Trier les lignes par profondeur croissante (`max_depth`) et réinitialiser l'index
depth_results_df = depth_results_df.sort_values(
    "max_depth"
).reset_index(drop=True)

# Exporter le tableau complet des métriques par profondeur vers le fichier CSV configuré
depth_results_df.to_csv(
    DEPTH_RESULTS_PATH,
    index=False
)

# Confirmer l'enregistrement sur disque
print("Hyperparameter results saved successfully!")

# Afficher le tableau récapitulatif dans la sortie du notebook
display(depth_results_df)

# Rappeler la profondeur retenue à l'issue de la validation
print("\nSelected depth:", best_depth)

# %%
# ============================================
# 12. VISUALIZE DEPTH SELECTION (Visualisation du choix de profondeur)
# ============================================

# Créer une figure côte à côte (1 ligne, 2 colonnes) pour comparer deux courbes de validation
fig, axes = plt.subplots(
    1, 2,
    figsize=(15, 5)
)

# ---------- Courbe Macro-F1 ----------

# Tracer l'évolution du Macro-F1 de validation selon la profondeur maximale
axes[0].plot(
    depth_results_df["max_depth"],
    depth_results_df["macro_f1"],
    marker="o",
    label="Validation Macro-F1"
)

# Matérialiser la profondeur retenue lors de la recherche d'hyperparamètres
axes[0].axvline(
    best_depth,
    linestyle="--",
    label=f"Best depth = {best_depth}"
)

# Configurer titres, axes, graduations, légende et grille discrète
axes[0].set_title("Decision Tree - Macro-F1 vs Max Depth")
axes[0].set_xlabel("Maximum Depth")
axes[0].set_ylabel("Macro-F1")
axes[0].set_xticks(DEPTH_VALUES)
axes[0].legend()
axes[0].grid(alpha=0.3)

# ---------- Courbe Accuracy ----------

# Tracer l'évolution de l'Accuracy de validation selon la profondeur maximale
axes[1].plot(
    depth_results_df["max_depth"],
    depth_results_df["accuracy"],
    marker="o",
    label="Validation Accuracy"
)

# Repérer visuellement la même profondeur optimale sur le second graphe
axes[1].axvline(
    best_depth,
    linestyle="--",
    label=f"Best depth = {best_depth}"
)

# Configurer titres, axes, graduations, légende et grille discrète
axes[1].set_title("Decision Tree - Accuracy vs Max Depth")
axes[1].set_xlabel("Maximum Depth")
axes[1].set_ylabel("Accuracy")
axes[1].set_xticks(DEPTH_VALUES)
axes[1].legend()
axes[1].grid(alpha=0.3)

# Ajuster l'espacement entre les sous-graphiques pour éviter tout chevauchement
plt.tight_layout()

# Définir le chemin d'exportation haute résolution (300 DPI pour publication)
depth_plot_path = (
    RESULTS_DIR / "dt_depth_curve.png"
)

plt.savefig(
    depth_plot_path,
    dpi=300,
    bbox_inches="tight"
)

# Afficher la figure dans la sortie du notebook
plt.show()

# Confirmer l'enregistrement du graphique
print("Depth selection plot saved:", depth_plot_path)

# %%
# ============================================
# 13. SAVE BEST DECISION TREE MODEL (Sauvegarde du meilleur modèle Decision Tree)
# ============================================

# Vérifier qu'un modèle valide a bien été retenu lors de la recherche d'hyperparamètres
if best_model is None:
    raise RuntimeError("No valid Decision Tree model was selected.")

# Sérialiser l'estimateur retenu sur disque pour réutilisation et évaluation ultérieure
joblib.dump(
    best_model,
    BEST_MODEL_PATH
)

# Confirmer l'enregistrement et afficher le chemin absolu du fichier modèle
print("Best Decision Tree model saved successfully!")

print("Model path:", BEST_MODEL_PATH.resolve())

# Rappeler les hyperparamètres effectifs du modèle sauvegardé
print("\nSelected hyperparameters:")

print("Criterion:", best_model.criterion)

print("Max depth:", best_model.max_depth)

print("Min samples split:", best_model.min_samples_split)

print("Min samples leaf:", best_model.min_samples_leaf)

print("Class weight:", best_model.class_weight)

# Afficher des indicateurs structurels de l'arbre appris (nombre de nœuds et profondeur réelle)
print("\nNumber of tree nodes:", best_model.tree_.node_count)

print("Actual tree depth:", best_model.tree_.max_depth)

# %%
# ============================================
# 14. RELOAD AND VERIFY SAVED MODEL (Rechargement et vérification du modèle sauvegardé)
# ============================================

# Recharger l'arbre de décision depuis le disque afin de valider la sérialisation
loaded_dt_model = joblib.load(BEST_MODEL_PATH)

# Tester l'inférence sur les 10 premiers échantillons d'entraînement
sample_predictions = loaded_dt_model.predict(
    X_train[:10]
)

# Confirmer le chargement et afficher un aperçu comparatif prédictions / étiquettes réelles
print("Saved model loaded successfully!")

print("Sample predictions:", sample_predictions)

print("Expected labels:", y_train[:10])

# Vérifier la cohérence dimensionnelle des prédictions et des attributs appris
assert len(sample_predictions) == 10

assert loaded_dt_model.n_features_in_ == n_features

assert loaded_dt_model.n_classes_ == n_classes

# Confirmer que les contrôles d'intégrité post-chargement sont réussis
print("\nModel verification passed!")

# %%
# ============================================
# 15. FINAL VALIDATION EVALUATION (Évaluation finale sur la validation)
# ============================================

# Évaluer le modèle rechargé sur l'ensemble de validation par blocs pour obtenir
# les métriques globales et la matrice de confusion finale (cohérence post-sauvegarde)
validation_metrics, val_cm = evaluate_in_chunks(
    loaded_dt_model,
    VAL_PATH,
    CHUNK_SIZE
)

# Afficher l'en-tête du rapport de validation
print("\nDECISION TREE - VALIDATION RESULTS")
print("=" * 55)

# Formater chaque métrique : 6 décimales pour les flottants, séparateur de milliers pour les entiers
for metric, value in validation_metrics.items():

    if isinstance(value, float):

        print(f"{metric:30s}: {value:.6f}")

    else:

        print(f"{metric:30s}: {value:,}")

# %%
# ============================================
# 16. VALIDATION CLASSIFICATION REPORT (Rapport de classification - Validation)
# ============================================

# Bloc mort conservé tel quel (évalué à None via `if False`), sans impact sur le calcul
val_precision = precision_score(
    np.repeat(np.arange(n_classes), 0),
    np.array([], dtype=np.int32),
    average="macro",
    zero_division=0
) if False else None

# Reconstruire les métriques par classe à partir de la matrice de confusion cumulée `val_cm`
# Vrais positifs (diagonale), effectifs réels (lignes) et effectifs prédits (colonnes)
val_tp = np.diag(val_cm)

val_support = val_cm.sum(axis=1)

val_predicted = val_cm.sum(axis=0)

# Précision par classe : TP / (TP + FP), nulle si aucune prédiction pour la classe
val_precision_per_class = np.divide(
    val_tp,
    val_predicted,
    out=np.zeros(n_classes, dtype=float),
    where=val_predicted != 0
)

# Rappel par classe : TP / (TP + FN), nul si le support réel est nul
val_recall_per_class = np.divide(
    val_tp,
    val_support,
    out=np.zeros(n_classes, dtype=float),
    where=val_support != 0
)

# F1-score par classe : moyenne harmonique de la précision et du rappel
val_f1_per_class = np.divide(
    2 * val_precision_per_class * val_recall_per_class,
    val_precision_per_class + val_recall_per_class,
    out=np.zeros(n_classes, dtype=float),
    where=(
        val_precision_per_class + val_recall_per_class
    ) != 0
)

# Assembler le rapport détaillé indexé par les noms des classes du jeu de données
val_report_df = pd.DataFrame({
    "precision": val_precision_per_class,
    "recall": val_recall_per_class,
    "f1-score": val_f1_per_class,
    "support": val_support
}, index=class_names)

# Définir le chemin d'exportation CSV du rapport de validation
val_report_path = (
    RESULTS_DIR / "dt_validation_classification_report.csv"
)

# Sauvegarder le rapport complet sur disque (avec l'index des classes)
val_report_df.to_csv(val_report_path)

# Afficher le tableau dans le notebook pour inspection
display(val_report_df)

# Confirmer l'enregistrement du rapport
print("\nValidation report saved:", val_report_path)

# %%
# ============================================
# 17. VALIDATION CONFUSION MATRIX (Matrice de confusion normalisée - Validation)
# ============================================

# Normaliser chaque ligne de la matrice de confusion par son effectif réel (rappel par classe)
# afin de comparer visuellement les taux de classification sur les classes déséquilibrées
val_cm_normalized = np.divide(
    val_cm.astype(np.float64),
    val_cm.sum(axis=1, keepdims=True),
    out=np.zeros_like(val_cm, dtype=np.float64),
    where=val_cm.sum(axis=1, keepdims=True) != 0
)

# Dimensionner la figure pour préserver la lisibilité des 34 classes du jeu de données
plt.figure(figsize=(18, 15))

# Tracer la carte de chaleur avec les étiquettes textuelles des classes sur les deux axes
sns.heatmap(
    val_cm_normalized,
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

# Configurer le titre et les libellés des axes
plt.title(
    "Decision Tree - Validation Normalized Confusion Matrix"
)

plt.xlabel("Predicted Class")

plt.ylabel("True Class")

# Pivoter les étiquettes de l'axe horizontal pour éviter le chevauchement des noms de classes
plt.xticks(rotation=90)

plt.yticks(rotation=0)

# Ajuster les marges automatiquement avant l'exportation
plt.tight_layout()

# Définir le chemin d'exportation haute résolution (300 DPI) dans le dossier des résultats
val_cm_path = (
    RESULTS_DIR / "dt_validation_confusion_matrix.png"
)

plt.savefig(
    val_cm_path,
    dpi=300,
    bbox_inches="tight"
)

# Afficher la matrice dans la sortie du notebook
plt.show()

# Confirmer l'enregistrement de la figure
print("Validation confusion matrix saved:", val_cm_path)

# %%
# ============================================
# 18. FINAL TEST EVALUATION (Évaluation finale sur le jeu de test)
# ============================================

# Évaluer le modèle rechargé sur l'ensemble de test par blocs pour obtenir
# les métriques finales de généralisation et la matrice de confusion cumulée
test_metrics, test_cm = evaluate_in_chunks(
    loaded_dt_model,
    TEST_PATH,
    CHUNK_SIZE
)

# Afficher l'en-tête du rapport de test
print("\nDECISION TREE - TEST RESULTS")
print("=" * 55)

# Formater chaque métrique : 6 décimales pour les flottants, séparateur de milliers pour les entiers
for metric, value in test_metrics.items():

    if isinstance(value, float):

        print(f"{metric:30s}: {value:.6f}")

    else:

        print(f"{metric:30s}: {value:,}")

# %%
# ============================================
# 19. TEST CLASSIFICATION REPORT (Rapport de classification - Test)
# ============================================

# Reconstruire les métriques par classe à partir de la matrice de confusion cumulée `test_cm`
# Vrais positifs (diagonale), supports réels (lignes) et effectifs prédits (colonnes)
test_tp = np.diag(test_cm)

test_support = test_cm.sum(axis=1)

test_predicted = test_cm.sum(axis=0)

# Précision par classe : TP / (TP + FP), protégée contre les classes non prédites
test_precision_per_class = np.divide(
    test_tp,
    test_predicted,
    out=np.zeros(n_classes, dtype=float),
    where=test_predicted != 0
)

# Rappel par classe : TP / (TP + FN), protégé contre les supports nuls
test_recall_per_class = np.divide(
    test_tp,
    test_support,
    out=np.zeros(n_classes, dtype=float),
    where=test_support != 0
)

# F1-score par classe : moyenne harmonique de la précision et du rappel
test_f1_per_class = np.divide(
    2 * test_precision_per_class * test_recall_per_class,
    test_precision_per_class + test_recall_per_class,
    out=np.zeros(n_classes, dtype=float),
    where=(
        test_precision_per_class + test_recall_per_class
    ) != 0
)

# Assembler le DataFrame des performances par classe indexé par `class_names`
test_report_df = pd.DataFrame({
    "precision": test_precision_per_class,
    "recall": test_recall_per_class,
    "f1-score": test_f1_per_class,
    "support": test_support
}, index=class_names)

# Définir le chemin d'exportation CSV du rapport de test
test_report_path = (
    RESULTS_DIR / "dt_test_classification_report.csv"
)

# Exporter le rapport complet sur disque pour l'analyse et l'intégration académique
test_report_df.to_csv(test_report_path)

# Afficher le tableau récapitulatif dans le notebook
display(test_report_df)

# Confirmer l'enregistrement du rapport
print("\nTest report saved:", test_report_path)

# %%
# ============================================
# 20. TEST CONFUSION MATRIX (Matrice de confusion normalisée - Test)
# ============================================

# Normaliser chaque ligne de la matrice de confusion de test par son effectif réel (rappel par classe)
# afin de comparer équitablement les taux de reconnaissance sur les classes minoritaires
test_cm_normalized = np.divide(
    test_cm.astype(np.float64),
    test_cm.sum(axis=1, keepdims=True),
    out=np.zeros_like(test_cm, dtype=np.float64),
    where=test_cm.sum(axis=1, keepdims=True) != 0
)

# Dimensionner la figure pour préserver la lisibilité des étiquettes sur l'ensemble des classes
plt.figure(figsize=(18, 15))

# Tracer la carte de chaleur avec les noms de classes sur les axes réel et prédit
sns.heatmap(
    test_cm_normalized,
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

# Configurer le titre et les libellés des axes
plt.title(
    "Decision Tree - Test Normalized Confusion Matrix"
)

plt.xlabel("Predicted Class")

plt.ylabel("True Class")

# Pivoter les étiquettes horizontales pour éviter le chevauchement des noms de classes
plt.xticks(rotation=90)

plt.yticks(rotation=0)

# Ajuster l'espacement avant l'exportation graphique
plt.tight_layout()

# Définir le chemin d'exportation haute résolution (300 DPI) dans le dossier des résultats
test_cm_path = (
    RESULTS_DIR / "dt_test_confusion_matrix.png"
)

plt.savefig(
    test_cm_path,
    dpi=300,
    bbox_inches="tight"
)

# Afficher la matrice dans la sortie du notebook
plt.show()

# Confirmer l'enregistrement de la figure de test
print("Test confusion matrix saved:", test_cm_path)

# %%
# ============================================
# 21. FEATURE IMPORTANCE (Importance des caractéristiques)
# ============================================

# Associer chaque variable d'entrée à son score d'importance issu de l'arbre de décision rechargé
# (réduction moyenne pondérée de l'impureté de Gini sur l'ensemble des nœuds)
feature_importance_df = pd.DataFrame({
    "Feature": feature_columns,
    "Importance": loaded_dt_model.feature_importances_
})

# Trier les caractéristiques par importance décroissante et réinitialiser l'index
feature_importance_df = feature_importance_df.sort_values(
    by="Importance",
    ascending=False
).reset_index(drop=True)

# Afficher les 20 variables les plus discriminantes dans le notebook
print("Top 20 Important Features:")

display(feature_importance_df.head(20))

# Définir le chemin d'exportation CSV pour l'ensemble des scores d'importance
importance_csv_path = (
    RESULTS_DIR / "dt_feature_importance.csv"
)

# Enregistrer le classement complet sur disque sans la colonne d'index
feature_importance_df.to_csv(
    importance_csv_path,
    index=False
)

# Confirmer l'exportation du fichier
print("\nFeature importance saved:", importance_csv_path)

# %%
# ============================================
# 22. FEATURE IMPORTANCE VISUALIZATION (Visualisation de l'importance des caractéristiques)
# ============================================

# Extraire les 20 variables les plus influentes issues du classement trié par décroissance
top_features = feature_importance_df.head(20)

# Dimensionner la figure pour assurer une lecture confortable des noms de variables sur l'axe vertical
plt.figure(figsize=(12, 8))

# Tracer un diagramme en barres horizontales des scores d'importance (réduction de Gini)
sns.barplot(
    data=top_features,
    x="Importance",
    y="Feature"
)

# Configurer le titre et les libellés des axes
plt.title("Decision Tree - Top 20 Feature Importances")

plt.xlabel("Importance Score")

plt.ylabel("Feature")

# Ajuster l'espacement pour éviter toute troncature des étiquettes lors de l'exportation
plt.tight_layout()

# Définir le chemin d'enregistrement haute résolution (300 DPI) dans le dossier des résultats
importance_plot_path = (
    RESULTS_DIR / "dt_feature_importance.png"
)

plt.savefig(
    importance_plot_path,
    dpi=300,
    bbox_inches="tight"
)

# Afficher le graphique dans la sortie du notebook
plt.show()

# Confirmer l'enregistrement de la figure
print("Feature importance plot saved:", importance_plot_path)

# %%
# ============================================
# 23. EXPORT DECISION TREE RULES (Exportation des règles de l'arbre de décision)
# ============================================

# Générer une représentation textuelle des règles de décision jusqu'à une profondeur de 5
# afin de conserver un extrait lisible pour l'interprétation et l'annexe académique
tree_rules = export_text(
    loaded_dt_model,
    feature_names=feature_columns,
    max_depth=5
)

# Définir le chemin du fichier texte de sortie dans le répertoire des résultats
rules_path = RESULTS_DIR / "dt_tree_rules.txt"

# Écrire les règles extraites en UTF-8 pour préserver les caractères spéciaux
with open(
    rules_path,
    "w",
    encoding="utf-8"
) as file:

    file.write(tree_rules)

# Confirmer la sauvegarde du fichier de règles
print("Decision Tree rules saved successfully!")

# Afficher un aperçu limité aux 5 000 premiers caractères dans la sortie du notebook
print("\nFirst rules:")
print(tree_rules[:5000])

# Rappeler l'emplacement exact du fichier généré
print("\nRules file:", rules_path)

# %%
# ============================================
# 24. SAVE EXPERIMENT SUMMARY (Sauvegarde du résumé de l'expérience)
# ============================================

# Construire un dictionnaire structuré regroupant les métadonnées, la configuration,
# l'architecture de l'arbre, les métriques de validation/test et la note méthodologique
experiment_summary = {

    "model_name": "Decision Tree",

    "dataset": "CICIoT2023",

    # Dimensions du problème et volumes d'échantillons par partition
    "number_of_features": int(n_features),

    "number_of_classes": int(n_classes),

    "training_samples": int(len(y_train)),

    "validation_samples": int(validation_metrics["samples"]),

    "test_samples": int(test_metrics["samples"]),

    # Rappel du prétraitement et de la gestion du déséquilibre des classes
    "preprocessing": {
        "scaling": "Applied during preprocessing",
        "smote": False,
        "class_weighting": "balanced"
    },

    # Hyperparamètres effectifs du modèle rechargé et retenu par validation
    "hyperparameters": {

        "criterion": loaded_dt_model.criterion,

        "max_depth": int(best_depth),

        "min_samples_split": int(MIN_SAMPLES_SPLIT),

        "min_samples_leaf": int(MIN_SAMPLES_LEAF),

        "class_weight": "balanced",

        "random_state": int(SEED)
    },

    # Statistiques structurelles de l'arbre appris
    "tree_information": {

        "actual_depth": int(loaded_dt_model.tree_.max_depth),

        "number_of_nodes": int(loaded_dt_model.tree_.node_count),

        "number_of_leaves": int(loaded_dt_model.tree_.n_leaves)
    },

    # Filtrer les valeurs numériques pour garantir une sérialisation JSON propre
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

    # Justification méthodologique destinée à la traçabilité et à la rédaction académique
    "methodological_note": (
        "The Decision Tree model was trained using the sampled "
        "training dataset. Class weighting was used to address "
        "class imbalance. Hyperparameter selection was based "
        "on validation Macro-F1. The independent test dataset "
        "was used only for final evaluation."
    )
}

# Exporter le résumé JSON indenté en UTF-8 (`ensure_ascii=False` préserve les accents)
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

# Confirmer l'enregistrement et afficher le chemin absolu du fichier généré
print("Experiment summary saved successfully!")

print("Summary path:", SUMMARY_PATH.resolve())

# %%
# ============================================
# 25. VERIFY ALL DECISION TREE OUTPUT FILES (Vérification des fichiers de sortie)
# ============================================

# Regrouper l'ensemble des artefacts attendus (modèle, CSV, figures, règles et résumé JSON)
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

# Afficher l'en-tête du contrôle d'intégrité des sorties
print("DECISION TREE OUTPUT FILES")
print("=" * 60)

# Indicateur global confirmant la présence de tous les fichiers requis
all_files_exist = True

# Vérifier l'existence de chaque fichier sur disque et journaliser son statut
for file_path in expected_output_files:

    exists = file_path.exists()

    print(
        f"{'OK' if exists else 'MISSING'}: "
        f"{file_path.name}"
    )

    if not exists:
        all_files_exist = False

# Interrompre l'exécution si au moins un artefact attendu est absent
assert all_files_exist, (
    "Some Decision Tree output files are missing!"
)

# Confirmer que le module Decision Tree est complet et vérifié
print("\nAll Decision Tree output files verified successfully!")

# %%
from sklearn.tree import export_text

# Exporter les règles textuelles de l'arbre de décision jusqu'à une profondeur de 20
# (couvrant un périmètre plus large que l'extrait de la section 23 pour l'audit complet)
full_tree_rules = export_text(
    best_model,
    feature_names=feature_columns,
    max_depth=20
)

# Définir le chemin du fichier texte complet dans le répertoire des résultats
full_rules_path = RESULTS_DIR / "dt_tree_rules_full.txt"

# Écrire l'ensemble des règles en UTF-8 pour préserver la lisibilité et les caractères spéciaux
with open(full_rules_path, "w", encoding="utf-8") as f:
    f.write(full_tree_rules)

# Confirmer l'exportation et afficher l'emplacement ainsi que le volume de lignes générées
print("Full Decision Tree rules exported successfully!")
print("Saved to:", full_rules_path)
print("Number of lines:", len(full_tree_rules.splitlines()))


