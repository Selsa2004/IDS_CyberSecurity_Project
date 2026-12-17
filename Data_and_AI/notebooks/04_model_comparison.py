# %%
# ============================================================
# CELLULE 1 — Importation des bibliothèques pour la comparaison des modèles
# Rôle : charger les outils nécessaires pour relire les métriques
#        sauvegardées (JSON), charger les modèles entraînés, calculer
#        l'évaluation binaire post-hoc (Benign vs Attack) et tracer
#        les graphiques comparatifs (CNN / LSTM / Arbre de décision).
# ============================================================

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# --- Framework de deep learning ---
# Nécessaire pour recharger les modèles .keras (CNN, LSTM) lors
# de l'évaluation binaire post-hoc.
import tensorflow as tf
import keras

# --- Métriques d'évaluation ---
# accuracy/precision/recall/f1_score : métriques globales (pondérées ou non)
# confusion_matrix                   : matrice de confusion (binaire ou multiclasse)
# classification_report              : rapport détaillé par classe
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

# --- Affichage des versions pour traçabilité ---
# Objectif : reproductibilité — utile si les résultats doivent être
# comparés à ceux d'une autre machine ou d'une autre session.
print("TensorFlow:", tf.__version__)
print("Keras:", keras.__version__)

# %%
# ============================================================
# CELLULE 2 — Relecture des métriques sauvegardées (CNN et LSTM)
# Rôle : recharger les fichiers JSON produits par 02_CNN_model_training
#        et 03_LSTM_model_training, qui contiennent les quatre métriques
#        globales (accuracy, precision, recall, f1_score) de chaque modèle.
#        Aucun réentraînement n'est nécessaire : les valeurs sont relues
#        telles quelles pour construire les tableaux de comparaison.
# ============================================================

# --- 1. Relecture des métriques du CNN ---
# cnn_metrics.json a été écrit dans 02_CNN_model_training.ipynb (cellule 7/8).
# Le fichier contient : model, accuracy, precision, recall, f1_score.
with open("../saved_models/cnn_metrics.json", "r") as f:
    cnn_metrics = json.load(f)

# --- 2. Relecture des métriques du LSTM ---
# lstm_metrics.json a été écrit dans 03_LSTM_model_training.ipynb (cellule 7).
# Même structure que cnn_metrics.json pour permettre une comparaison directe.
with open("../saved_models/lstm_metrics.json", "r") as f:
    lstm_metrics = json.load(f)

# --- 3. Affichage de contrôle ---
# Objectif : vérifier que les valeurs relues correspondent bien à celles
# obtenues lors de l'évaluation (pas d'écrasement accidentel du fichier).
print("CNN  :", cnn_metrics)
print("LSTM :", lstm_metrics)

# %%
# ============================================================
# CELLULE 3 — Construction du tableau comparatif CNN vs LSTM (34 classes)
# Rôle : assembler les métriques relues dans un DataFrame pandas,
#        arrondir à 4 décimales pour l'affichage, identifier
#        automatiquement le meilleur modèle selon le F1 pondéré.
# ============================================================

# --- 1. Construction du DataFrame comparatif ---
# Chaque ligne correspond à un modèle, chaque colonne à une métrique.
# Les valeurs sont extraites des dictionnaires JSON relus dans la cellule 2.
comparison_df = pd.DataFrame([
    {
        "Model": "CNN (1D-Conv)",
        "Accuracy": cnn_metrics["accuracy"],
        "Precision (weighted)": cnn_metrics["precision"],
        "Recall (weighted)": cnn_metrics["recall"],
        "F1-Score (weighted)": cnn_metrics["f1_score"],
    },
    {
        "Model": "LSTM",
        "Accuracy": lstm_metrics["accuracy"],
        "Precision (weighted)": lstm_metrics["precision"],
        "Recall (weighted)": lstm_metrics["recall"],
        "F1-Score (weighted)": lstm_metrics["f1_score"],
    }
])

# --- 2. Arrondi à 4 décimales pour lisibilité ---
# Les valeurs JSON sont des float complets ; round(4) aligne l'affichage
# avec les chiffres présentés dans le rapport (ex. 0,7580 → 0.7580).
comparison_df = comparison_df.round(4)

# --- 3. Affichage du tableau dans le notebook ---
# display() force un rendu HTML propre (alignement, en-têtes).
print("=== Comparaison CNN vs LSTM (34 classes) ===")
display(comparison_df)

# --- 4. Identification automatique du meilleur modèle ---
# idxmax() renvoie l'index de la ligne où "F1-Score (weighted)" est maximal.
# .loc[..., "Model"] récupère le nom du modèle correspondant.
# Objectif : éviter un choix manuel et rendre la conclusion reproductible.
best_model = comparison_df.loc[comparison_df["F1-Score (weighted)"].idxmax(), "Model"]
print(f"\nMeilleur modèle (F1 weighted) : {best_model}")

# %%
# ============================================================
# CELLULE 4 — Diagramme en barres comparatif CNN vs LSTM (34 classes)
# Rôle : visualiser les quatre métriques côte à côte pour les deux modèles
#        (deux barres par métrique) et sauvegarder la figure pour le rapport.
# ============================================================

# --- 1. Préparation des positions des barres ---
# metrics_cols : les 4 métriques à afficher
# x            : positions [0, 1, 2, 3] pour les groupes de barres
# width        : largeur d'une barre (0.35 → deux barres côte à côte par groupe)
metrics_cols = ["Accuracy", "Precision (weighted)", "Recall (weighted)", "F1-Score (weighted)"]
x = np.arange(len(metrics_cols))
width = 0.35

# --- 2. Création de la figure ---
# figsize=(10, 5) : largeur suffisante pour lire les 4 groupes de barres.
fig, ax = plt.subplots(figsize=(10, 5))

# --- 3. Extraction des valeurs par modèle depuis le DataFrame ---
# comparison_df.loc[0, ...] : ligne CNN ; .loc[1, ...] : ligne LSTM.
cnn_vals  = [comparison_df.loc[0, c] for c in metrics_cols]
lstm_vals = [comparison_df.loc[1, c] for c in metrics_cols]

# --- 4. Tracé des barres groupées ---
# x - width/2 : barre CNN décalée à gauche du centre de la métrique
# x + width/2 : barre LSTM décalée à droite
# Couleurs distinctes : bleu (CNN), orange (LSTM) pour une lecture immédiate.
bars1 = ax.bar(x - width/2, cnn_vals,  width, label="CNN",  color="#2E86DE")
bars2 = ax.bar(x + width/2, lstm_vals, width, label="LSTM", color="#EE5A24")

# --- 5. Annotation de chaque barre avec sa valeur ---
# Affiche 3 décimales au-dessus de chaque barre pour lecture directe.
for bars in (bars1, bars2):
    for bar in bars:
        h = bar.get_height()
        ax.annotate(f"{h:.3f}",
                    xy=(bar.get_x() + bar.get_width()/2, h),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=9)

# --- 6. Habillage du graphique ---
ax.set_ylabel("Score")
ax.set_title("Comparaison CNN vs LSTM (34 classes)")
ax.set_xticks(x)
ax.set_xticklabels(metrics_cols, rotation=15)
ax.set_ylim(0, 1.0)          # échelle fixe pour comparer visuellement
ax.legend()                   # légende CNN / LSTM
ax.grid(axis='y', linestyle='--', alpha=0.4)

# --- 7. Sauvegarde et affichage ---
# dpi=150 : haute résolution pour le rapport LaTeX.
plt.tight_layout()
plt.savefig("../saved_models/cnn_vs_lstm_metrics.png", dpi=150)
plt.show()

# %%
# ============================================================
# CELLULE 5 — Évaluation binaire post-hoc (Benign vs Attack)
# Rôle : recharger les données de test et les deux modèles entraînés,
#        convertir les prédictions multiclasses (34 classes) en binaire
#        (0 = BenignTraffic, 1 = Attack), puis calculer les quatre
#        métriques binaires pour CNN et LSTM.
# ============================================================

# --- 1. Rechargement des données de test et du contrat d'entrée ---
# test_processed.csv contient 26 242 lignes × 47 colonnes (46 features + label).
# feature_cols et encoder assurent la cohérence avec l'entraînement.
X_test_df = pd.read_csv("../data/processed_data/test_processed.csv")
feature_cols = joblib.load("../saved_models/feature_columns.pkl")
encoder      = joblib.load("../saved_models/encoder.pkl")

X_test = X_test_df[feature_cols].values.astype('float32')
y_test = X_test_df['label'].values
num_classes = len(encoder.classes_)  # 34

# --- 2. Identification dynamique de la classe "Benign" ---
# On cherche la classe dont le nom contient "benign" (insensible à la casse),
# ce qui évite de coder en dur un indice (robuste si l'encodeur change).
# assert vérifie qu'il y en a exactement une : sinon, erreur explicite.
benign_indices = [i for i, c in enumerate(encoder.classes_) if "benign" in str(c).lower()]
assert len(benign_indices) == 1, f"Benign classes trouvées: {benign_indices}"
BENIGN_IDX = benign_indices[0]
print("Classe Benign:", encoder.classes_[BENIGN_IDX], "-> index", BENIGN_IDX)

# --- 3. Rechargement des modèles entraînés (CNN et LSTM) ---
# Les modèles .keras contiennent architecture + poids + état d'optimiseur.
# Aucun réentraînement : on ne fait que prédire sur X_test.
model_cnn  = keras.models.load_model("../saved_models/best_cnn_model.keras")
model_lstm = keras.models.load_model("../saved_models/best_lstm_model.keras")

# --- 4. Préparation dynamique des entrées selon la forme attendue ---
# CNN et LSTM attendent (N, 46, 1). On inspecte model.input_shape :
#   - len(shape) == 3 → reshape en (N, 46, 1)
#   - sinon → on garde X tel quel (pourrait servir à un modèle 2D)
# Cette fonction rend le code générique et évite les erreurs de forme.
def prepare_input(model, X):
    shape = model.input_shape
    if len(shape) == 3:
        return X.reshape((X.shape[0], X.shape[1], 1))
    return X

X_cnn_in  = prepare_input(model_cnn, X_test)
X_lstm_in = prepare_input(model_lstm, X_test)

# --- 5. Prédictions multiclasses (34 classes) pour chaque modèle ---
# predict() renvoie (N, 34) probabilités ; argmax(axis=1) → indices prédits.
# verbose=0 : pas d'affichage de la barre de progression (plus propre).
y_pred_cnn_34  = np.argmax(model_cnn.predict(X_cnn_in,  verbose=0), axis=1)
y_pred_lstm_34 = np.argmax(model_lstm.predict(X_lstm_in, verbose=0), axis=1)

# --- 6. Conversion des indices 34 classes en binaire (Benign vs Attack) ---
# Règle : tout ce qui n'est PAS l'indice Benign est considéré comme Attack.
#   - y_test_bin : vérité terrain binaire
#   - y_pred_cnn_bin / y_pred_lstm_bin : prédictions binaires des modèles
y_test_bin      = (y_test         != BENIGN_IDX).astype(int)
y_pred_cnn_bin  = (y_pred_cnn_34  != BENIGN_IDX).astype(int)
y_pred_lstm_bin = (y_pred_lstm_34 != BENIGN_IDX).astype(int)

# --- 7. Fonction utilitaire de calcul des métriques binaires ---
# La classe positive est 1 (Attack) par défaut → précision, rappel et F1
# portent sur la détection d'attaques, ce qui correspond au besoin d'un IDS.
# zero_division=0 : évite les avertissements si aucun positif prédit.
def binary_metrics(y_true, y_pred):
    return {
        "accuracy":  accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall":    recall_score(y_true, y_pred, zero_division=0),
        "f1_score":  f1_score(y_true, y_pred, zero_division=0)
    }

cnn_bin  = binary_metrics(y_test_bin, y_pred_cnn_bin)
lstm_bin = binary_metrics(y_test_bin, y_pred_lstm_bin)

# --- 8. Construction du tableau comparatif binaire ---
# Chaque ligne = un modèle ; colonnes = accuracy, precision, recall, f1_score.
# **cnn_bin et **lstm_bin décompactent les dictionnaires en colonnes.
binary_df = pd.DataFrame([
    {"Model": "CNN",  **cnn_bin},
    {"Model": "LSTM", **lstm_bin},
]).round(4)

# --- 9. Affichage du tableau binaire ---
print("=== Comparaison binaire (Benign vs Attack) ===")
display(binary_df)

# %%
# ============================================================
# CELLULE 6 — Graphique binaire + matrices de confusion binaires
# Rôle : visualiser les quatre métriques binaires de CNN et LSTM
#        (barres groupées), puis afficher côte à côte les matrices
#        de confusion binaires pour comparer la répartition
#        TP / TN / FP / FN.
# ============================================================

# ============================================================
# Partie 1 — Diagramme en barres comparatif binaire
# ============================================================
# x : positions [0, 1, 2, 3] pour les 4 métriques (Accuracy, Precision,
#     Recall, F1). "width" a été défini dans la cellule 4 (0.35).
x = np.arange(len(metrics_cols))
fig, ax = plt.subplots(figsize=(10, 5))

# Extraction des valeurs binaires par modèle depuis binary_df :
# binary_df.loc[0, ...] : ligne CNN ; .loc[1, ...] : ligne LSTM.
# Les clés sont en minuscules (accuracy, precision, recall, f1_score)
# car elles proviennent de la fonction binary_metrics().
cnn_b  = [binary_df.loc[0, m] for m in ["accuracy", "precision", "recall", "f1_score"]]
lstm_b = [binary_df.loc[1, m] for m in ["accuracy", "precision", "recall", "f1_score"]]

# Barres groupées : CNN décalé à gauche, LSTM décalé à droite.
b1 = ax.bar(x - width/2, cnn_b,  width, label="CNN (binary)",  color="#2E86DE")
b2 = ax.bar(x + width/2, lstm_b, width, label="LSTM (binary)", color="#EE5A24")

# Annotation de chaque barre avec sa valeur à 3 décimales.
for bars in (b1, b2):
    for bar in bars:
        ax.annotate(f"{bar.get_height():.3f}",
                    xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=9)

# Habillage du graphique.
ax.set_xticks(x)
ax.set_xticklabels(["Accuracy", "Precision", "Recall", "F1"])
ax.set_ylim(0, 1.0)                 # échelle fixe pour comparaison équitable
ax.set_ylabel("Score")
ax.set_title("Comparaison binaire (Benign vs Attack)")
ax.legend()
ax.grid(axis='y', linestyle='--', alpha=0.4)

# Sauvegarde de la figure (dpi=150 pour le rapport LaTeX) et affichage.
plt.tight_layout()
plt.savefig("../saved_models/cnn_vs_lstm_binary_metrics.png", dpi=150)
plt.show()

# ============================================================
# Partie 2 — Matrices de confusion binaires côte à côte
# ============================================================
# figsize=(12, 5) : deux heatmaps côte à côte pour comparaison visuelle.
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Boucle sur les deux modèles : (sous-graphique, prédictions, titre).
for ax, pred, title in [
    (axes[0], y_pred_cnn_bin,  "CNN — Binaire"),
    (axes[1], y_pred_lstm_bin, "LSTM — Binaire")
]:
    # confusion_matrix binaire (2 × 2) :
    #   ligne 0 = Benign, ligne 1 = Attack ; idem pour les colonnes.
    cm = confusion_matrix(y_test_bin, pred)
    # annot=True : affiche les effectifs dans chaque case (2 × 2 = lisible).
    # fmt='d'   : format entier (pas de décimales).
    # xticklabels / yticklabels : noms lisibles des 2 classes binaires.
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=["Benign", "Attack"], yticklabels=["Benign", "Attack"])
    ax.set_title(title)
    ax.set_xlabel("Prédictions")
    ax.set_ylabel("Vérités")

plt.tight_layout()
plt.savefig("../saved_models/binary_confusion_matrices.png", dpi=150)
plt.show()

# %%
# ============================================================
# CELLULE 7 — Affichage comparatif des figures déjà sauvegardées
# Rôle : regrouper côte à côte les images produites dans 02 (CNN)
#        et 03 (LSTM) — courbes d'apprentissage et matrices de
#        confusion 34 classes — pour une lecture comparative rapide
#        et pour vérifier que toutes les figures existent bien.
# ============================================================

# --- Import de PIL (Pillow) pour lire les PNG ---
# Image.open(path) charge une image depuis un fichier PNG.
# Utile pour afficher une image déjà sauvegardée dans un sous-graphique matplotlib.
from PIL import Image

# ============================================================
# Partie 1 — Courbes d'apprentissage côte à côte (CNN vs LSTM)
# ============================================================
# Liste de tuples (chemin, titre affiché) pour les deux modèles.
pairs = [
    ("../saved_models/cnn_training_curves.png",  "CNN Training Curves"),
    ("../saved_models/lstm_training_curves.png", "LSTM Training Curves"),
]

# figsize=(16, 5) : figure large, deux images côte à côte.
fig, axes = plt.subplots(1, 2, figsize=(16, 5))

# Boucle sur les deux sous-graphiques : (ax, (chemin, titre)).
for ax, (path, title) in zip(axes, pairs):
    # Si l'image existe, on l'affiche ; sinon on écrit "MANQUANT" au centre.
    # Cela évite un plantage si un fichier a été déplacé ou supprimé.
    if os.path.exists(path):
        ax.imshow(Image.open(path))   # charge et affiche le PNG
        ax.set_title(title)
        ax.axis("off")                # masque les axes matplotlib (inutiles ici)
    else:
        ax.text(0.5, 0.5, f"MANQUANT:\n{path}",
                ha='center', va='center')
        ax.axis("off")

plt.tight_layout()
plt.show()

# ============================================================
# Partie 2 — Matrices de confusion 34 classes côte à côte
# ============================================================
# Même principe, mais avec une figure plus grande car les matrices
# 34 × 34 sont denses (figsize=(20, 9)).
pairs_cm = [
    ("../saved_models/cnn_confusion_matrix.png",  "CNN Confusion Matrix (34)"),
    ("../saved_models/lstm_confusion_matrix.png", "LSTM Confusion Matrix (34)"),
]

fig, axes = plt.subplots(1, 2, figsize=(20, 9))

for ax, (path, title) in zip(axes, pairs_cm):
    if os.path.exists(path):
        ax.imshow(Image.open(path))
        ax.set_title(title)
        ax.axis("off")
    else:
        ax.text(0.5, 0.5, f"MANQUANT:\n{path}",
                ha='center', va='center')
        ax.axis("off")

plt.tight_layout()
plt.show()

# %%
# ============================================================
# CELLULE 8 — Sauvegarde finale des résultats de comparaison
# Rôle : regrouper tous les résultats (multiclasse + binaire + meilleur
#        modèle + classe Benign) dans un seul fichier JSON exploitable
#        par Django/React, exporter les tableaux en CSV, puis générer
#        les tableaux LaTeX prêts à coller dans le rapport.
# ============================================================

# --- 1. Construction du dictionnaire de synthèse ---
# structure pensée pour être consommée par :
#   - le backend Django (API /model-info/)
#   - le frontend React (tableau de bord)
#   - le rapport LaTeX (via les CSV/JSON)
# to_dict(orient="records") transforme chaque DataFrame en liste de
# dictionnaires (une entrée par modèle), format JSON naturel.
comparison_out = {
    "multiclass_34": comparison_df.to_dict(orient="records"),
    "binary_benign_vs_attack": binary_df.to_dict(orient="records"),
    "best_model_multiclass": best_model,
    # Pour le meilleur modèle binaire, on compare le F1 binaire :
    #   >= → CNN, sinon LSTM (règle simple, reproductible)
    "best_model_binary": "CNN" if cnn_bin["f1_score"] >= lstm_bin["f1_score"] else "LSTM",
    # Nom réel de la classe Benign (utile côté API pour étiqueter 0/1)
    "benign_class": encoder.classes_[BENIGN_IDX],
}

# --- 2. Écriture du JSON principal ---
# indent=4         : fichier lisible
# ensure_ascii=False : conserve les accents/caractères spéciaux tels quels
with open("../saved_models/model_comparison.json", "w") as f:
    json.dump(comparison_out, f, indent=4, ensure_ascii=False)

# --- 3. Export des tableaux en CSV ---
# Utiles pour l'annexe, un tableur, ou une analyse rapide.
# index=False : pas de colonne d'index pandas dans le fichier.
comparison_df.to_csv("../saved_models/model_comparison_multiclass.csv", index=False)
binary_df.to_csv("../saved_models/model_comparison_binary.csv", index=False)

# --- 4. Confirmation des fichiers produits ---
# Liste affichée pour vérification manuelle (cohérente avec le tableau
# des artefacts de l'annexe du rapport).
print("Fichiers sauvegardés :")
print(" - ../saved_models/model_comparison.json")
print(" - ../saved_models/model_comparison_multiclass.csv")
print(" - ../saved_models/model_comparison_binary.csv")
print(" - ../saved_models/cnn_vs_lstm_metrics.png")
print(" - ../saved_models/cnn_vs_lstm_binary_metrics.png")
print(" - ../saved_models/binary_confusion_matrices.png")

# --- 5. Génération des tableaux LaTeX (multiclasse + binaire) ---
# to_latex(index=False, float_format="%.4f") produit un tabular prêt
# à coller dans le rapport. float_format="%.4f" aligne les décimales.
# NOTE : pandas ≥ 2.x exige jinja2 pour to_latex() (déjà installé).
latex_multiclass = comparison_df.to_latex(index=False, float_format="%.4f")
latex_binary     = binary_df.to_latex(index=False, float_format="%.4f")
print("\n=== LaTeX — Multiclass (34) ===\n", latex_multiclass)
print("\n=== LaTeX — Binaire (Benign vs Attack) ===\n", latex_binary)

# %%
# ============================================================
# CELLULE 9 — Expérience d'ablation sur l'ordre des caractéristiques (LSTM)
# Rôle : mesurer expérimentalement si le LSTM exploite réellement
#        l'ordre des colonnes en entrée. On évalue le modèle entraîné
#        sur les mêmes données de test, d'abord dans l'ordre canonique,
#        puis avec une permutation aléatoire des colonnes (graine fixée).
#        Aucun réentraînement : seule l'ordre à l'entrée change.
# ============================================================

import json
import numpy as np
import pandas as pd
import joblib
import keras
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

# ---------- 1) Rechargement des données de test et du modèle LSTM ----------
# test_processed.csv contient les mêmes 26 242 flux que dans la cellule 5.
X_test_df    = pd.read_csv("../data/processed_data/test_processed.csv")
feature_cols = joblib.load("../saved_models/feature_columns.pkl")
X_test = X_test_df[feature_cols].values.astype('float32')
y_test = X_test_df['label'].values

# On recharge le modèle LSTM entraîné (poids + architecture).
model_lstm = keras.models.load_model("../saved_models/best_lstm_model.keras")

# ---------- 2) Fonction d'évaluation ----------
# Entrée : modèle, matrice X (N, 46), vecteur y (N,)
# Sortie  : dictionnaire {accuracy, precision, recall, f1_score} pondérés
# Le reshape en (N, 46, 1) est nécessaire car LSTM attend un tenseur 3D.
def eval_lstm(model, X, y):
    X3 = X.reshape((X.shape[0], X.shape[1], 1))
    pred = np.argmax(model.predict(X3, verbose=0), axis=1)
    return {
        "accuracy":  float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, average='weighted', zero_division=0)),
        "recall":    float(recall_score(y, pred, average='weighted', zero_division=0)),
        "f1_score":  float(f1_score(y, pred, average='weighted', zero_division=0)),
    }

# ---------- 3) Évaluation dans l'ordre canonique (référence) ----------
# C'est le même résultat que celui obtenu dans 03_LSTM_model_training.
res_orig = eval_lstm(model_lstm, X_test, y_test)
print("Original feature order :", res_orig)

# ---------- 4) Évaluation avec permutation aléatoire des colonnes ----------
# RandomState(42) : reproductibilité de la permutation.
# perm : vecteur d'indices permutés (longueur 46).
# X_test[:, perm] : réordonne les colonnes selon perm — mêmes valeurs,
#                   mais dans un ordre différent.
rng  = np.random.RandomState(42)
perm = rng.permutation(len(feature_cols))
X_test_perm = X_test[:, perm]

res_perm = eval_lstm(model_lstm, X_test_perm, y_test)
print("Permuted feature order :", res_perm)

# ---------- 5) Tableau comparatif des deux évaluations ----------
# Chaque ligne = un ordre (original / permuté) ; colonnes = les 4 métriques.
ablation_df = pd.DataFrame([
    {"Feature order": "Original (canonical)", **res_orig},
    {"Feature order": "Permuted (random)",    **res_perm},
]).round(4)

print("\n=== Ablation: effet de l'ordre des caractéristiques (LSTM) ===")
display(ablation_df)

# Calcul des deltas : chute de performance due à la permutation.
delta_acc = res_orig["accuracy"] - res_perm["accuracy"]
delta_f1  = res_orig["f1_score"] - res_perm["f1_score"]
print(f"\nΔ Accuracy : {delta_acc:+.4f}")
print(f"Δ F1-score : {delta_f1:+.4f}")

# ---------- 6) Interprétation automatique ----------
# Seuil arbitraire de 5 points d'accuracy :
#   - si Δ > 0.05 → le modèle est sensible à l'ordre → feature-sequence learning
#   - sinon      → le modèle se comporte comme un extracteur statistique
if delta_acc > 0.05:
    interpretation = ("LSTM est sensible à l'ordre des caractéristiques : "
                      "il apprend donc des dépendances entre positions successives "
                      "(feature-sequence learning). Cela confirme que le modèle "
                      "exploite la structure séquentielle du vecteur d'entrée.")
else:
    interpretation = ("LSTM est peu sensible à l'ordre des caractéristiques : "
                      "il se comporte davantage comme un extracteur de statistiques "
                      "globales que comme un modèle séquentiel.")
print("\nInterprétation:", interpretation)

# ---------- 7) Sauvegarde des résultats de l'ablation ----------
# JSON : résultats détaillés + interprétation (pour le rapport et l'API)
# CSV  : tableau réutilisable dans un tableur ou LaTeX
ablation_out = {
    "experiment": "feature_order_permutation",
    "original_order": res_orig,
    "permuted_order": res_perm,
    "delta_accuracy": float(delta_acc),
    "delta_f1": float(delta_f1),
    "interpretation": interpretation,
}
with open("../saved_models/lstm_ablation_feature_order.json", "w") as f:
    json.dump(ablation_out, f, indent=4, ensure_ascii=False)
ablation_df.to_csv("../saved_models/lstm_ablation_feature_order.csv", index=False)

print("\nSaved: lstm_ablation_feature_order.json / .csv")


