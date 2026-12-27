# %%
# ============================================================
# CELLULE 1 — Importation des bibliothèques pour l'entraînement LSTM
# Rôle : charger tous les outils nécessaires au pipeline LSTM
#        (données, métriques, couches Keras dédiées aux séquences,
#         callbacks, optimiseur) et afficher les versions pour traçabilité.
# ============================================================

import os                        # Gestion des chemins de fichiers et vérification des artefacts
import json                      # Lecture/écriture des manifestes et métriques au format JSON
import numpy as np                 # Calcul numérique, tenseurs et opérations vectorisées (argmax)
import pandas as pd                # Chargement et manipulation des jeux de données CSV
import matplotlib.pyplot as plt  # Création et exportation des courbes d'apprentissage (PNG)
import seaborn as sns             # Visualisation statistique (heatmap de la matrice de confusion)
import joblib                    # Chargement des objets sérialisés (feature_columns.pkl, encoder.pkl)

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
from keras.models import Sequential  # Empilement linéaire des couches du réseau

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
# ModelCheckpoint   : sauvegarde le meilleur modèle selon la métrique suivie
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
print("Keras:", keras.__version__)  # Plus sûr que tf.keras.__version__ avec Keras 3.x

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
#   - validation_processed.csv : version sans SMOTE (évaluation sans fuite de synthèse)
#   - test_processed.csv       : version sans SMOTE (≈26 242 lignes, test final)
X_train_df = pd.read_csv("../data/processed_data/train_processed.csv")
X_val_df   = pd.read_csv("../data/processed_data/validation_processed.csv")
X_test_df  = pd.read_csv("../data/processed_data/test_processed.csv")

# --- 2. Rechargement du contrat d'entrée ---
# feature_cols : ordre exact des 46 colonnes attendues par le modèle
# encoder      : correspondance indice ↔ nom des 34 classes (LabelEncoder / classes_)
feature_cols = joblib.load("../saved_models/feature_columns.pkl")
encoder      = joblib.load("../saved_models/encoder.pkl")

# --- 3. Extraction des matrices X (features) et vecteurs y (labels) ---
# [feature_cols] garantit que les colonnes sont disposées dans le MÊME
# ordre que lors de l'entraînement (contrat d'entrée).
# astype('float32') : format léger et natif pour TensorFlow (réduit la RAM).
X_train = X_train_df[feature_cols].values.astype('float32')
y_train = X_train_df['label'].values                         # Étiquettes entières d'entraînement (0..33)
X_val   = X_val_df[feature_cols].values.astype('float32')
y_val   = X_val_df['label'].values                           # Étiquettes entières de validation
X_test  = X_test_df[feature_cols].values.astype('float32')
y_test  = X_test_df['label'].values                          # Étiquettes entières de test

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
X_train_lstm = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))  # (N_train, 46, 1)
X_val_lstm   = X_val.reshape((X_val.shape[0], X_val.shape[1], 1))        # (N_val, 46, 1)
X_test_lstm  = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))      # (N_test, 46, 1)

# --- 6. One-Hot Encoding des étiquettes ---
# La perte categorical_crossentropy attend des vecteurs de probabilité
# de taille num_classes. Ex. : label 5 → [0,0,0,0,0,1,0,…,0] (34 cases).
y_train_cat = to_categorical(y_train, num_classes=num_classes)  # Cibles one-hot train
y_val_cat   = to_categorical(y_val,   num_classes=num_classes)  # Cibles one-hot validation
y_test_cat  = to_categorical(y_test,  num_classes=num_classes)  # Cibles one-hot test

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
    Input(shape=(X_train.shape[1], 1)),  # (batch, 46, 1) sans inclure la taille de lot

    # --- 2. Premier bloc LSTM ---
    # LSTM(64, return_sequences=True) :
    #   - 64 unités (mémoire) ; chaque unité maintient un état interne
    #   - return_sequences=True : renvoie la séquence complète
    #     (utile car la couche suivante est aussi un LSTM)
    # BatchNormalization : normalise les activations pour stabiliser
    #   l'apprentissage et accélérer la convergence.
    # Dropout(0.3) : désactive 30 % des neurones à chaque pas pour
    #   éviter le surapprentissage (le modèle n'apprend pas par cœur).
    LSTM(64, return_sequences=True),  # Sortie : (batch, 46, 64)
    BatchNormalization(),             # Normalise les activations par mini-lot
    Dropout(0.3),                     # Régularisation : éteint 30 % des unités à l'entraînement

    # --- 3. Deuxième bloc LSTM ---
    # LSTM(64, return_sequences=False) :
    #   - même nombre d'unités
    #   - return_sequences=False : ne renvoie QUE la dernière sortie
    #     (un vecteur de taille 64), car la couche suivante est Dense
    #     et attend un vecteur 2D, pas une séquence.
    LSTM(64, return_sequences=False), # Sortie : (batch, 64)
    BatchNormalization(),             # Stabilise l'échelle du vecteur de contexte final
    Dropout(0.3),                     # Réduit le surapprentissage avant la couche dense

    # --- 4. Classifieur dense ---
    # Dense(128, relu) + Dropout(0.3) : couche dense intermédiaire
    #   pour combiner les caractéristiques apprises par les LSTM.
    # Dense(num_classes, softmax) : sortie de probabilité sur 34 classes.
    Dense(128, activation='relu'),          # Combinaison non linéaire (max(0, x))
    Dropout(0.3),                          # Régularisation supplémentaire sur le classifieur
    Dense(num_classes, activation='softmax') # Probabilités normalisées sur 34 classes (somme = 1)
])

# --- 5. Compilation du modèle ---
# Adam(learning_rate=0.001) : taux d'apprentissage initial 10^-3 (standard).
# categorical_crossentropy : perte adaptée aux étiquettes one-hot (34 classes).
# metrics=['accuracy'] : on suit l'exactitude pendant l'entraînement.
model_lstm.compile(
    optimizer=Adam(learning_rate=0.001),  # Optimiseur adaptatif à pas initial 1e-3
    loss='categorical_crossentropy',      # Entropie croisée multiclasse sur vecteurs one-hot
    metrics=['accuracy']                  # Suivi de l'exactitude à chaque époque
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
    # Note méthodologique : aligner monitor='val_loss' avec EarlyStopping
    # évite d'enregistrer un checkpoint sur val_accuracy différent des poids restaurés.
    ModelCheckpoint(
        "../saved_models/best_lstm_model.keras",
        monitor='val_accuracy',               # Critère de sélection du checkpoint sur disque
        save_best_only=True,                  # N'écrase le fichier que si le score s'améliore
        verbose=1                             # Journalise chaque nouvelle sauvegarde
    ),

    # --- 1.2 EarlyStopping : arrêt anticipé ---
    # Si val_loss ne s'améliore pas pendant 5 époques consécutives,
    # l'entraînement s'arrête et les meilleurs poids sont restaurés
    # (restore_best_weights=True). Objectif : éviter le surapprentissage
    # et économiser du temps de calcul (surtout sur CPU, ~1,5 min/époque).
    EarlyStopping(
        monitor='val_loss',                   # Surveille la perte de validation (moins sensible aux seuils)
        patience=5,                           # Tolérance de 5 époques sans amélioration
        restore_best_weights=True             # Recharge en mémoire les poids de la meilleure époque
    ),

    # --- 1.3 ReduceLROnPlateau : réduction du taux d'apprentissage ---
    # Si val_loss stagne pendant 2 époques, le taux d'apprentissage est
    # multiplié par 0,5 (factor=0.5), jusqu'à un minimum de 10^-6 (min_lr).
    # Objectif : raffiner la convergence en fin d'entraînement.
    ReduceLROnPlateau(
        monitor='val_loss',                   # Détecte le plateau de convergence sur la validation
        factor=0.5,                           # Divise le learning rate par 2 à chaque palier
        patience=2,                           # Attend 2 époques consécutives sans baisse de val_loss
        min_lr=1e-6                           # Plancher pour éviter un pas d'apprentissage nul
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
    X_train_lstm, y_train_cat,                # Entrées séquentielles et cibles one-hot (SMOTE)
    validation_data=(X_val_lstm, y_val_cat),  # Évaluation hors-SMOTE à la fin de chaque époque
    epochs=20,                                # Budget maximal d'époques
    batch_size=256,                           # Taille des mini-lots pour la descente de gradient
    callbacks=callbacks_lstm,                 # Chaîne de contrôle (checkpoint, arrêt, LR)
    verbose=1                                 # Affichage détaillé de la progression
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
# Note : si vous souhaitez évaluer strictement le checkpoint disque,
# rechargez ../saved_models/best_lstm_model.keras avant predict().
y_pred_prob_lstm = model_lstm.predict(X_test_lstm)

# --- 2. Conversion des probabilités en indices de classe prédits ---
# np.argmax(..., axis=1) sélectionne l'indice de la probabilité maximale
# pour chaque échantillon → vecteur d'entiers (0 à 33).
y_pred_lstm = np.argmax(y_pred_prob_lstm, axis=1)

# --- 3. Calcul des métriques globales (pondérées par le support) ---
# average='weighted' : chaque classe est pondérée par son nombre d'exemples
# dans y_test, reflétant l'importance réelle des classes fréquentes vs rares.
# zero_division=0 : évite les avertissements si une classe n'est jamais prédite.
acc_l  = accuracy_score(y_test, y_pred_lstm)                                      # Exactitude globale (TP+TN)/N
prec_l = precision_score(y_test, y_pred_lstm, average='weighted', zero_division=0) # Précision pondérée par le support
rec_l  = recall_score(y_test, y_pred_lstm, average='weighted', zero_division=0)    # Rappel (sensibilité) pondéré
f1_l   = f1_score(y_test, y_pred_lstm, average='weighted', zero_division=0)        # Moyenne harmonique pondérée

# --- 4. Affichage des quatre métriques globales ---
print(f"Accuracy              : {acc_l:.4f}") # Formatage à 4 décimales pour lecture rapide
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
    target_names=encoder.classes_, # Alignement strict des indices 0..33 avec les libellés CICIoT23
    zero_division=0                # Retourne 0.0 si une classe n'a aucune prédiction positive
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
plt.plot(history_lstm.history['accuracy'], label='Train')          # Exactitude sur les lots d'entraînement (SMOTE)
plt.plot(history_lstm.history['val_accuracy'], label='Validation')  # Exactitude sur la validation (sans SMOTE)
plt.title('LSTM Accuracy')
plt.xlabel('Epoch')       # Indice d'époque (0-indexé dans l'historique Keras)
plt.ylabel('Accuracy')    # Proportion de prédictions correctes
plt.legend()              # Affiche la légende Train / Validation

# --- 3. Second sous-graphique : Loss ---
# subplot(1, 2, 2) : position 2 (droite).
plt.subplot(1, 2, 2)
plt.plot(history_lstm.history['loss'], label='Train')              # Perte categorical_crossentropy d'entraînement
plt.plot(history_lstm.history['val_loss'], label='Validation')      # Perte de validation (critère d'EarlyStopping)
plt.title('LSTM Loss')
plt.xlabel('Epoch')       # Indice d'époque
plt.ylabel('Loss')        # Valeur de la fonction de coût
plt.legend()              # Affiche la légende Train / Validation

# --- 4. Mise en page et sauvegarde ---
# tight_layout : ajuste les marges pour éviter les chevauchements.
# savefig(..., dpi=150) : enregistre l'image haute résolution pour le rapport LaTeX.
# show() : affiche la figure dans le notebook.
plt.tight_layout()                                              # Évite le recouvrement des titres et axes
plt.savefig("../saved_models/lstm_training_curves.png", dpi=150) # Export PNG avant plt.show() (évite une image vide)
plt.show()                                                      # Rendu inline de la figure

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
cm_l = confusion_matrix(y_test, y_pred_lstm)  # Matrice brute (effectifs absolus par paire vrai/prédit)

# --- 3. Tracé de la heatmap ---
# figsize=(16, 14) : grande figure pour rendre les 34 × 34 cellules lisibles.
# annot=False : pas de chiffres dans les cases (34 classes = trop dense).
# cmap='Blues' : palette monochrome ; diagonale sombre attendue.
# xticklabels / yticklabels : noms réels des 34 classes (issus de l'encodeur).
plt.figure(figsize=(16, 14))
sns.heatmap(
    cm_l, annot=False, cmap='Blues',
    xticklabels=encoder.classes_,              # Noms des 34 classes sur l'axe des prédictions
    yticklabels=encoder.classes_               # Noms des 34 classes sur l'axe des vérités
)
plt.title("Matrice de confusion LSTM (34 classes)")
plt.xlabel("Prédictions")                    # Classe prédite par le modèle
plt.ylabel("Vérités")                        # Classe réelle du jeu de test
plt.xticks(rotation=90)                      # Rotation verticale pour éviter le chevauchement des noms
plt.yticks(rotation=0)                       # Conservation des étiquettes horizontales sur Y
plt.tight_layout()                           # Ajustement automatique des marges
plt.savefig("../saved_models/lstm_confusion_matrix.png", dpi=150)  # Export PNG haute résolution
plt.show()                                   # Affichage inline dans le notebook

# --- 4. Construction du dictionnaire de métriques ---
# float(...) convertit les scalaires numpy en float Python natif,
# ce qui garantit la sérialisation JSON sans erreur de type.
metrics_lstm = {
    "model": "LSTM",          # Identifiant du modèle pour le script de comparaison
    "accuracy": float(acc_l), # Exactitude globale sur l'ensemble de test
    "precision": float(prec_l), # Précision pondérée par le support
    "recall": float(rec_l),   # Rappel pondéré par le support
    "f1_score": float(f1_l)   # F1-score pondéré par le support
}

# --- 5. Sauvegarde des métriques au format JSON ---
# indent=4 : fichier lisible (utile pour le rapport et le débogage).
# lstm_metrics.json sera relu par 04_model_comparison.ipynb.
with open("../saved_models/lstm_metrics.json", "w") as f:
    json.dump(metrics_lstm, f, indent=4)      # Écriture formatée sur disque

# --- 6. Confirmation visuelle ---
# On affiche le contenu exact du fichier sauvegardé pour vérification.
print("LSTM sauvegardé avec succès :")
print(json.dumps(metrics_lstm, indent=4))  # Réaffichage JSON pour contrôle rapide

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
cm_l = confusion_matrix(y_test, y_pred_lstm)  # Effectifs bruts (non normalisés) pour chaque couple (vrai, prédit)

# --- 3. Tracé de la heatmap ---
# figsize=(16, 14) : grande figure pour rendre les 34 × 34 cellules lisibles.
# annot=False : pas de chiffres dans les cases (34 classes = trop dense).
# cmap='Blues' : palette monochrome ; diagonale sombre attendue.
# xticklabels / yticklabels : noms réels des 34 classes (issus de l'encodeur).
plt.figure(figsize=(16, 14))  # Cadre large adapté aux 34 libellés de classes CICIoT23
sns.heatmap(
    cm_l, annot=False, cmap='Blues',
    xticklabels=encoder.classes_,              # Noms des classes sur l'axe des prédictions
    yticklabels=encoder.classes_               # Noms des classes sur l'axe des vérités
)
plt.title("Matrice de confusion LSTM (34 classes)")
plt.xlabel("Prédictions")                    # Classe prédite par argmax sur la sortie softmax
plt.ylabel("Vérités")                        # Classe réelle issue de y_test
plt.xticks(rotation=90)                      # Rotation à 90° pour éviter le chevauchement horizontal
plt.yticks(rotation=0)                       # Étiquettes horizontales pour une lecture directe
plt.tight_layout()                           # Recalcule les marges avant l'export
plt.savefig("../saved_models/lstm_confusion_matrix.png", dpi=150)  # Enregistre l'image avant plt.show()
plt.show()                                   # Affiche la figure dans le notebook

# --- 4. Construction du dictionnaire de métriques ---
# float(...) convertit les scalaires numpy (np.float64) en float Python
# natif : sans cela, json.dump lèverait une erreur TypeError.
metrics_lstm = {
    "model": "LSTM",                     # Nom du modèle pour l'agrégation multi-modèles
    "accuracy": float(acc_l),            # Exactitude globale sur l'ensemble de test
    "precision": float(prec_l),          # Précision pondérée par le support de chaque classe
    "recall": float(rec_l),              # Rappel pondéré par le support de chaque classe
    "f1_score": float(f1_l)              # F1-score pondéré par le support
}

# --- 5. Sauvegarde des métriques au format JSON ---
# indent=4 : fichier indenté et lisible (débogage, rapport, revue).
# Ce fichier sera relu par 04_model_comparison.ipynb.
with open("../saved_models/lstm_metrics.json", "w") as f:
    json.dump(metrics_lstm, f, indent=4)  # Écrit le JSON formaté (encodage par défaut du système)

# --- 6. Confirmation visuelle ---
# On affiche le contenu exact du fichier sauvegardé pour vérification.
print("LSTM sauvegardé avec succès :")
print(json.dumps(metrics_lstm, indent=4))  # Réaffichage formaté pour contrôle immédiat

# %%
# ============================================================
# CELLULE 8 — Vérification finale des artefacts sauvegardés pour le LSTM
# Rôle : s'assurer que les quatre fichiers produits par l'entraînement
#        et l'évaluation du LSTM existent bien dans saved_models/,
#        avant de passer au notebook suivant (arbre de décision puis
#        comparaison des trois modèles).
# ============================================================

import os  # Réimporté par sécurité pour permettre l'exécution isolée de la cellule

# --- Liste des artefacts attendus pour le LSTM ---
# best_lstm_model.keras      : modèle entraîné (meilleur val_accuracy)
# lstm_metrics.json          : les quatre métriques globales (accuracy,
#                              precision, recall, f1_score) exportées
#                              pour la comparaison finale
# lstm_confusion_matrix.png  : matrice de confusion 34 × 34 (pour le rapport)
# lstm_training_curves.png   : courbes accuracy/loss train vs validation
expected_artifacts = [
    "best_lstm_model.keras",
    "lstm_metrics.json",
    "lstm_confusion_matrix.png",
    "lstm_training_curves.png",
]

missing_or_empty = []  # Accumule les fichiers absents ou de taille nulle

for f in expected_artifacts:
    # Construction du chemin complet vers saved_models/<f>
    p = os.path.join("../saved_models", f)

    # Vérifie à la fois l'existence du fichier et qu'il n'est pas vide (évite les exports tronqués)
    exists = os.path.exists(p)
    size_bytes = os.path.getsize(p) if exists else 0
    is_valid = exists and size_bytes > 0

    status = "OK" if is_valid else ("VIDE" if exists else "MANQUANT")
    print(f"{f:28s} -> {status} ({size_bytes:,d} octets)")

    if not is_valid:
        missing_or_empty.append(f)

# Lève une erreur explicite si un artefact critique manque avant l'étape comparative
if missing_or_empty:
    raise FileNotFoundError(
        f"Artefacts LSTM invalides ou manquants dans ../saved_models : {', '.join(missing_or_empty)}"
    )


