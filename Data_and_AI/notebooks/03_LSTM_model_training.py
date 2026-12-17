# %%
# ============================================================
# CELLULE 1 — Importation des bibliothèques pour l'entraînement LSTM
# Rôle : charger tous les outils nécessaires au pipeline LSTM
#        (données, métriques, couches Keras dédiées aux séquences,
#         callbacks, optimiseur) et afficher les versions pour traçabilité.
# ============================================================

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# --- Framework de deep learning ---
# tensorflow : moteur d'exécution (backend)
# keras      : API de haut niveau (couches, modèles, callbacks)
# On importe les deux car Keras 3.x est distribué comme paquet autonome,
# et l'import direct from keras... évite les avertissements de tf.keras.
import tensorflow as tf
import keras

# --- Métriques d'évaluation ---
# classification_report : rapport détaillé (précision, rappel, F1) par classe
# confusion_matrix      : matrice de confusion multiclasse
# precision/recall/f1/accuracy_score : métriques globales pondérées ou non
from sklearn.metrics import (
    classification_report, confusion_matrix,
    precision_score, recall_score, f1_score, accuracy_score
)

# --- Constructions du modèle LSTM avec l'API Sequential de Keras ---
from keras.models import Sequential

# --- Couches spécifiques au LSTM ---
# LSTM               : cellule récurrente à mémoire longue/courte durée
#                      (adaptée aux séquences : ici la séquence de 46 caractéristiques)
# Dense              : couche entièrement connectée (classification)
# Dropout            : désactive aléatoirement des neurones (évite le surapprentissage)
# BatchNormalization : normalise les activations (stabilité, convergence rapide)
# Input              : définit la forme d'entrée (46, 1)
from keras.layers import (
    LSTM, Dense, Dropout, BatchNormalization, Input
)

# --- Utilitaire pour convertir les étiquettes en one-hot ---
# Ex. : label 5 (sur 34 classes) → vecteur de 34 zéros avec un 1 en position 5
from keras.utils import to_categorical

# --- Callbacks de contrôle de l'entraînement ---
# ModelCheckpoint   : sauvegarde le meilleur modèle selon val_accuracy
# EarlyStopping     : arrête l'entraînement si val_loss stagne
# ReduceLROnPlateau : réduit le taux d'apprentissage si val_loss stagne
from keras.callbacks import (
    ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
)

# --- Optimiseur Adam ---
# Adam : SGD adaptatif (moyenne mobile des gradients + taux d'apprentissage adaptatif)
from keras.optimizers import Adam

# --- Affichage des versions pour traçabilité ---
# Objectif : reproductibilité — la version influence parfois le comportement
# de certaines couches ou le format de sauvegarde .keras.
print("TensorFlow:", tf.__version__)
print("Keras:", tf.keras.__version__)

# %%
# ============================================================
# CELLULE 2 — Chargement des données prétraitées et préparation pour le LSTM
# Rôle : lire les CSV produits par 01_data_preprocessing, séparer features
#        et labels, remodeler X en tenseur 3D (samples, timesteps=46, features=1)
#        et convertir les étiquettes en one-hot pour la perte categorical_crossentropy.
# ============================================================

# --- 1. Lecture des trois ensembles prétraités ---
# Ces fichiers ont été générés par 01_data_preprocessing.ipynb :
#   - train_processed.csv      : version après SMOTE (≈170 000 lignes)
#   - validation_processed.csv : version sans SMOTE
#   - test_processed.csv       : version sans SMOTE (≈26 242 lignes)
X_train_df = pd.read_csv("../data/processed_data/train_processed.csv")
X_val_df   = pd.read_csv("../data/processed_data/validation_processed.csv")
X_test_df  = pd.read_csv("../data/processed_data/test_processed.csv")

# --- 2. Rechargement du contrat d'entrée ---
# feature_cols : ordre exact des 46 colonnes attendues par le modèle
# encoder      : correspondance indice ↔ nom des 34 classes
feature_cols = joblib.load("../saved_models/feature_columns.pkl")
encoder      = joblib.load("../saved_models/encoder.pkl")

# --- 3. Extraction des matrices X (features) et vecteurs y (labels) ---
# [feature_cols] garantit que les colonnes sont disposées dans le MÊME
# ordre que lors de l'entraînement (contrat d'entrée).
# astype('float32') : format léger et natif pour TensorFlow.
X_train = X_train_df[feature_cols].values.astype('float32')
y_train = X_train_df['label'].values
X_val   = X_val_df[feature_cols].values.astype('float32')
y_val   = X_val_df['label'].values
X_test  = X_test_df[feature_cols].values.astype('float32')
y_test  = X_test_df['label'].values

# --- 4. Nombre de classes ---
# num_classes = 34 → nécessaire pour la couche de sortie Dense(34, softmax)
num_classes = len(encoder.classes_)

# --- 5. Reshape pour LSTM ---
# LSTM attend un tenseur 3D (samples, timesteps, features).
# Ici : timesteps = 46 (les 46 caractéristiques traitées comme une séquence),
#       features = 1 (un seul canal par pas de temps).
# Rappel : cette séquence est une "feature-sequence" (ordre des colonnes),
# pas une séquence temporelle réelle — l'expérience d'ablation du rapport
# le démontre expérimentalement.
X_train_lstm = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
X_val_lstm   = X_val.reshape((X_val.shape[0], X_val.shape[1], 1))
X_test_lstm  = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))

# --- 6. One-Hot Encoding des étiquettes ---
# La perte categorical_crossentropy attend des vecteurs de probabilité
# de taille num_classes. Ex. : label 5 → [0,0,0,0,0,1,0,…,0] (34 cases).
y_train_cat = to_categorical(y_train, num_classes=num_classes)
y_val_cat   = to_categorical(y_val,   num_classes=num_classes)
y_test_cat  = to_categorical(y_test,  num_classes=num_classes)

# --- 7. Vérification des formes finales ---
# Attendu : X_train_lstm = (170000, 46, 1) et num_classes = 34
print("X_train_lstm:", X_train_lstm.shape, "| Classes:", num_classes)

# %%
# ============================================================
# CELLULE 3 — Construction et compilation du modèle LSTM
# Rôle : définir une architecture à deux couches LSTM empilées
#        avec normalisation, dropout et classifieur dense, la compiler
#        avec Adam + categorical_crossentropy, puis afficher le résumé.
# ============================================================

model_lstm = Sequential([
    # --- 1. Couche d'entrée ---
    # Forme attendue : (46, 1) → 46 timesteps, 1 canal.
    # Rappel : ces 46 timesteps correspondent aux 46 caractéristiques
    # traitées comme une séquence (feature-sequence).
    Input(shape=(X_train.shape[1], 1)),

    # --- 2. Premier bloc LSTM ---
    # LSTM(64, return_sequences=True) :
    #   - 64 unités (mémoire) ; chaque unité maintient un état interne
    #   - return_sequences=True : renvoie la séquence complète
    #     (utile car la couche suivante est aussi un LSTM)
    # BatchNormalization : normalise les activations pour stabiliser
    #   l'apprentissage et accélérer la convergence.
    # Dropout(0.3) : désactive 30 % des neurones à chaque pas pour
    #   éviter le surapprentissage (le modèle n'apprend pas par cœur).
    LSTM(64, return_sequences=True),
    BatchNormalization(),
    Dropout(0.3),

    # --- 3. Deuxième bloc LSTM ---
    # LSTM(64, return_sequences=False) :
    #   - même nombre d'unités
    #   - return_sequences=False : ne renvoie QUE la dernière sortie
    #     (un vecteur de taille 64), car la couche suivante est Dense
    #     et attend un vecteur 2D, pas une séquence.
    LSTM(64, return_sequences=False),
    BatchNormalization(),
    Dropout(0.3),

    # --- 4. Classifieur dense ---
    # Dense(128, relu) + Dropout(0.3) : couche dense intermédiaire
    #   pour combiner les caractéristiques apprises par les LSTM.
    # Dense(num_classes, softmax) : sortie de probabilité sur 34 classes.
    Dense(128, activation='relu'),
    Dropout(0.3),
    Dense(num_classes, activation='softmax')
])

# --- 5. Compilation du modèle ---
# Adam(learning_rate=0.001) : taux d'apprentissage initial 10^-3 (standard).
# categorical_crossentropy : perte adaptée aux étiquettes one-hot (34 classes).
# metrics=['accuracy'] : on suit l'exactitude pendant l'entraînement.
model_lstm.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# --- 6. Résumé de l'architecture ---
# model_lstm.summary() affiche, couche par couche :
#   - le type de couche,
#   - la forme de sortie,
#   - le nombre de paramètres entraînables (63 138 dans notre cas).
# Objectif : vérifier la cohérence de l'architecture avant l'entraînement.
model_lstm.summary()

# %%
# ============================================================
# CELLULE 4 — Callbacks et entraînement du modèle LSTM
# Rôle : configurer les trois callbacks (checkpoint, early stopping,
#        réduction du taux d'apprentissage) et lancer l'entraînement
#        du LSTM sur l'ensemble d'entraînement avec validation
#        sur X_val_lstm.
# ============================================================

# --- 1. Liste des callbacks de contrôle d'entraînement ---
callbacks_lstm = [
    # --- 1.1 ModelCheckpoint : sauvegarde du meilleur modèle ---
    # Sauvegarde les poids à chaque amélioration de val_accuracy.
    # save_best_only=True : on ne conserve que le meilleur modèle.
    # verbose=1 : affiche un message à chaque sauvegarde.
    # Le fichier .keras contient architecture + poids + état d'optimiseur.
    ModelCheckpoint(
        "../saved_models/best_lstm_model.keras",
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    ),

    # --- 1.2 EarlyStopping : arrêt anticipé ---
    # Si val_loss ne s'améliore pas pendant 5 époques consécutives,
    # l'entraînement s'arrête et les meilleurs poids sont restaurés
    # (restore_best_weights=True). Objectif : éviter le surapprentissage
    # et économiser du temps de calcul (surtout sur CPU, ~1,5 min/époque).
    EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True
    ),

    # --- 1.3 ReduceLROnPlateau : réduction du taux d'apprentissage ---
    # Si val_loss stagne pendant 2 époques, le taux d'apprentissage est
    # multiplié par 0,5 (factor=0.5), jusqu'à un minimum de 10^-6 (min_lr).
    # Objectif : raffiner la convergence en fin d'entraînement.
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=2,
        min_lr=1e-6
    )
]

# --- 2. Entraînement du modèle LSTM ---
# X_train_lstm / y_train_cat : données d'entraînement (170 000 × 46 × 1)
#                              et étiquettes one-hot (170 000 × 34)
# validation_data            : suivi sur l'ensemble de validation à chaque époque
# epochs=20                  : nombre maximal d'époques (EarlyStopping peut arrêter avant)
# batch_size=256             : 256 exemples par mise à jour des poids
#                              (compromis mémoire / stabilité des gradients)
# callbacks=callbacks_lstm   : applique les trois callbacks définis ci-dessus
# verbose=1                  : affiche une barre de progression et les métriques par époque
history_lstm = model_lstm.fit(
    X_train_lstm, y_train_cat,
    validation_data=(X_val_lstm, y_val_cat),
    epochs=20,
    batch_size=256,
    callbacks=callbacks_lstm,
    verbose=1
)

# %%
# ============================================================
# CELLULE 5 — Évaluation du modèle LSTM sur l'ensemble de test
# Rôle : générer les prédictions sur les données de test non vues,
#        calculer les quatre métriques globales pondérées et afficher
#        le rapport de classification détaillé classe par classe.
# ============================================================

# --- 1. Prédiction des probabilités sur l'ensemble de test ---
# model_lstm.predict() renvoie un tableau (N_test, 34) de probabilités
# (grâce à la couche finale Dense(34, softmax)).
# X_test_lstm : tenseur (26242, 46, 1) — jamais utilisé à l'entraînement.
y_pred_prob_lstm = model_lstm.predict(X_test_lstm)

# --- 2. Conversion des probabilités en indices de classe prédits ---
# np.argmax(..., axis=1) sélectionne l'indice de la probabilité maximale
# pour chaque échantillon → vecteur d'entiers (0 à 33).
y_pred_lstm = np.argmax(y_pred_prob_lstm, axis=1)

# --- 3. Calcul des métriques globales (pondérées par le support) ---
# average='weighted' : chaque classe est pondérée par son nombre d'exemples
# dans y_test, reflétant l'importance réelle des classes fréquentes vs rares.
# zero_division=0 : évite les avertissements si une classe n'est jamais prédite.
acc_l  = accuracy_score(y_test, y_pred_lstm)
prec_l = precision_score(y_test, y_pred_lstm, average='weighted', zero_division=0)
rec_l  = recall_score(y_test, y_pred_lstm, average='weighted', zero_division=0)
f1_l   = f1_score(y_test, y_pred_lstm, average='weighted', zero_division=0)

# --- 4. Affichage des quatre métriques globales ---
print(f"Accuracy              : {acc_l:.4f}")
print(f"Precision (weighted)  : {prec_l:.4f}")
print(f"Recall (weighted)     : {rec_l:.4f}")
print(f"F1-Score (weighted)   : {f1_l:.4f}")

# --- 5. Rapport de classification détaillé (par classe) ---
# Pour chaque classe : précision, rappel, F1-score et support.
# Utile pour identifier les classes bien détectées (DDoS) vs rares
# ou recouvrantes (XSS, Backdoor, Recon-PingSweep…).
# target_names : noms réels des 34 classes issus de l'encodeur.
print("\nRapport de classification:\n")
print(classification_report(
    y_test, y_pred_lstm,
    target_names=encoder.classes_,
    zero_division=0
))

# %%
# ============================================================
# CELLULE 6 — Tracé des courbes d'apprentissage du LSTM
# Rôle : visualiser l'évolution de l'accuracy et de la loss, en
#        entraînement vs validation, pour diagnostiquer le comportement
#        du modèle (convergence, surapprentissage, instabilité) et
#        sauvegarder la figure dans saved_models/ pour le rapport.
# ============================================================

# --- 1. Création de la figure globale ---
# figsize=(12, 4) : deux graphiques côte à côte dans une figure large.
plt.figure(figsize=(12, 4))

# --- 2. Premier sous-graphique : Accuracy ---
# subplot(1, 2, 1) : grille de 1 ligne, 2 colonnes → position 1 (gauche).
plt.subplot(1, 2, 1)
# Courbes Train vs Validation de l'accuracy (récupérées depuis history_lstm)
plt.plot(history_lstm.history['accuracy'], label='Train')
plt.plot(history_lstm.history['val_accuracy'], label='Validation')
plt.title('LSTM Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

# --- 3. Second sous-graphique : Loss ---
# subplot(1, 2, 2) : position 2 (droite).
plt.subplot(1, 2, 2)
plt.plot(history_lstm.history['loss'], label='Train')
plt.plot(history_lstm.history['val_loss'], label='Validation')
plt.title('LSTM Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

# --- 4. Mise en page et sauvegarde ---
# tight_layout : ajuste les marges pour éviter les chevauchements.
# savefig(..., dpi=150) : enregistre l'image haute résolution pour le rapport LaTeX.
# show() : affiche la figure dans le notebook.
plt.tight_layout()
plt.savefig("../saved_models/lstm_training_curves.png", dpi=150)
plt.show()

# %%
# ============================================================
# CELLULE 7 — Matrice de confusion et sauvegarde des métriques LSTM
# Rôle : calculer et afficher la matrice de confusion multiclasse
#        (34 × 34) du LSTM, la sauvegarder en image, puis exporter
#        les quatre métriques globales dans lstm_metrics.json pour
#        la comparaison ultérieure avec CNN et l'arbre de décision.
# ============================================================

# --- 1. Import de la bibliothèque JSON ---
# Importé ici pour garantir que json.dump fonctionne même si l'import
# global a été oublié dans une cellule précédente (erreur NameError
# rencontrée dans 02_CNN_model_training.ipynb).
import json

# --- 2. Calcul de la matrice de confusion ---
# confusion_matrix(y_test, y_pred_lstm) renvoie une matrice 34 × 34 :
#   - ligne i    : classe réelle i
#   - colonne j  : classe prédite j
# Diagonale = classifications correctes ; hors diagonale = confusions.
cm_l = confusion_matrix(y_test, y_pred_lstm)

# --- 3. Tracé de la heatmap ---
# figsize=(16, 14) : grande figure pour rendre les 34 × 34 cellules lisibles.
# annot=False : pas de chiffres dans les cases (34 classes = trop dense).
# cmap='Blues' : palette monochrome ; diagonale sombre attendue.
# xticklabels / yticklabels : noms réels des 34 classes (issus de l'encodeur).
plt.figure(figsize=(16, 14))
sns.heatmap(
    cm_l, annot=False, cmap='Blues',
    xticklabels=encoder.classes_,
    yticklabels=encoder.classes_
)
plt.title("Matrice de confusion LSTM (34 classes)")
plt.xlabel("Prédictions")
plt.ylabel("Vérités")
plt.xticks(rotation=90)
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig("../saved_models/lstm_confusion_matrix.png", dpi=150)
plt.show()

# --- 4. Construction du dictionnaire de métriques ---
# float(...) convertit les scalaires numpy en float Python natif,
# ce qui garantit la sérialisation JSON sans erreur de type.
metrics_lstm = {
    "model": "LSTM",
    "accuracy": float(acc_l),
    "precision": float(prec_l),
    "recall": float(rec_l),
    "f1_score": float(f1_l)
}

# --- 5. Sauvegarde des métriques au format JSON ---
# indent=4 : fichier lisible (utile pour le rapport et le débogage).
# lstm_metrics.json sera relu par 04_model_comparison.ipynb.
with open("../saved_models/lstm_metrics.json", "w") as f:
    json.dump(metrics_lstm, f, indent=4)

# --- 6. Confirmation visuelle ---
# On affiche le contenu exact du fichier sauvegardé pour vérification.
print("LSTM sauvegardé avec succès :")
print(json.dumps(metrics_lstm, indent=4))

# %%
# ============================================================
# CELLULE 7 — Matrice de confusion et sauvegarde des métriques LSTM
# Rôle : calculer et afficher la matrice de confusion multiclasse
#        (34 × 34) du LSTM, la sauvegarder en image, puis exporter
#        les quatre métriques globales dans lstm_metrics.json pour
#        la comparaison ultérieure avec CNN et l'arbre de décision.
# ============================================================

# --- 1. Import de la bibliothèque JSON ---
# Nécessaire pour json.dump() : sérialisation des métriques au format
# lisible par d'autres notebooks, Django, React ou LaTeX.
import json

# --- 2. Calcul de la matrice de confusion ---
# confusion_matrix(y_test, y_pred_lstm) renvoie une matrice 34 × 34 :
#   - ligne i    : classe réelle i
#   - colonne j  : classe prédite j
# Diagonale = classifications correctes ; hors diagonale = confusions.
cm_l = confusion_matrix(y_test, y_pred_lstm)

# --- 3. Tracé de la heatmap ---
# figsize=(16, 14) : grande figure pour rendre les 34 × 34 cellules lisibles.
# annot=False : pas de chiffres dans les cases (34 classes = trop dense).
# cmap='Blues' : palette monochrome ; diagonale sombre attendue.
# xticklabels / yticklabels : noms réels des 34 classes (issus de l'encodeur).
plt.figure(figsize=(16, 14))
sns.heatmap(
    cm_l, annot=False, cmap='Blues',
    xticklabels=encoder.classes_,
    yticklabels=encoder.classes_
)
plt.title("Matrice de confusion LSTM (34 classes)")
plt.xlabel("Prédictions")
plt.ylabel("Vérités")
plt.xticks(rotation=90)
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig("../saved_models/lstm_confusion_matrix.png", dpi=150)
plt.show()

# --- 4. Construction du dictionnaire de métriques ---
# float(...) convertit les scalaires numpy (np.float64) en float Python
# natif : sans cela, json.dump lèverait une erreur TypeError.
metrics_lstm = {
    "model": "LSTM",
    "accuracy": float(acc_l),
    "precision": float(prec_l),
    "recall": float(rec_l),
    "f1_score": float(f1_l)
}

# --- 5. Sauvegarde des métriques au format JSON ---
# indent=4 : fichier indenté et lisible (débogage, rapport, revue).
# Ce fichier sera relu par 04_model_comparison.ipynb.
with open("../saved_models/lstm_metrics.json", "w") as f:
    json.dump(metrics_lstm, f, indent=4)

# --- 6. Confirmation visuelle ---
# On affiche le contenu exact du fichier sauvegardé pour vérification.
print("LSTM sauvegardé avec succès :")
print(json.dumps(metrics_lstm, indent=4))

# %%
# ============================================================
# CELLULE 8 — Vérification finale des artefacts sauvegardés pour le LSTM
# Rôle : s'assurer que les quatre fichiers produits par l'entraînement
#        et l'évaluation du LSTM existent bien dans saved_models/,
#        avant de passer au notebook suivant (arbre de décision puis
#        comparaison des trois modèles).
# ============================================================

import os

# --- Liste des artefacts attendus pour le LSTM ---
# best_lstm_model.keras      : modèle entraîné (meilleur val_accuracy)
# lstm_metrics.json          : les quatre métriques globales (accuracy,
#                              precision, recall, f1_score) exportées
#                              pour la comparaison finale
# lstm_confusion_matrix.png  : matrice de confusion 34 × 34 (pour le rapport)
# lstm_training_curves.png   : courbes accuracy/loss train vs validation
for f in ["best_lstm_model.keras", "lstm_metrics.json", "lstm_confusion_matrix.png", "lstm_training_curves.png"]:
    # Construction du chemin complet vers saved_models/<f>
    p = os.path.join("../saved_models", f)
    # os.path.exists(p) → True si présent, False sinon
    print(f, "->", "OK" if os.path.exists(p) else "MANQUANT")


