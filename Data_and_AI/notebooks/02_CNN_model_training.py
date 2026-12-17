# %%
# ============================================================
# CELLULE 1 — Importation des bibliothèques pour l'entraînement CNN
# Rôle : charger tous les outils nécessaires au pipeline CNN
#        (données, métriques, couches Keras, callbacks, optimiseur)
#        et afficher la version de TensorFlow pour traçabilité.
# ============================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import json

# --- Métriques d'évaluation ---
# classification_report : rapport détaillé (précision, rappel, F1) par classe
# confusion_matrix      : matrice de confusion multiclasse
# precision/recall/f1/accuracy_score : métriques globales (pondérées ou non)
from sklearn.metrics import (classification_report, confusion_matrix,
                             precision_score, recall_score, f1_score, accuracy_score)

# --- Constructions du modèle CNN avec l'API Sequential de Keras ---
# Sequential : modèle linéaire couche par couche (empilement simple)
from tensorflow.keras.models import Sequential

# --- Couches spécifiques au CNN 1D ---
# Conv1D            : convolution sur l'axe des caractéristiques (longueur 46)
# MaxPooling1D      : sous-échantillonnage pour réduire la dimension
# Flatten           : aplatit la sortie convolutive avant les couches denses
# Dense             : couche entièrement connectée (classification)
# Dropout           : désactive aléatoirement des neurones (évite le surapprentissage)
# BatchNormalization: normalise les activations (stabilité, convergence rapide)
# Input             : définit la forme d'entrée (46, 1) sans couche séparée
from tensorflow.keras.layers import (Conv1D, MaxPooling1D, Flatten, Dense,
                                     Dropout, BatchNormalization, Input)

# --- Utilitaire pour convertir les étiquettes en one-hot ---
# Ex. : label 5 (sur 34 classes) → vecteur de 34 zéros avec un 1 en position 5
from tensorflow.keras.utils import to_categorical

# --- Callbacks de contrôle de l'entraînement ---
# ModelCheckpoint    : sauvegarde le meilleur modèle selon val_accuracy
# EarlyStopping      : arrête l'entraînement si val_loss stagne
# ReduceLROnPlateau  : réduit le taux d'apprentissage si val_loss stagne
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

# --- Optimiseur Adam ---
# Adam : SGD adaptatif (moyenne mobile des gradients + taux d'apprentissage adaptatif)
from tensorflow.keras.optimizers import Adam

# --- Affichage de la version de TensorFlow ---
# Objectif : traçabilité (reproductibilité) — la version influence parfois
# le comportement de certaines couches ou le format de sauvegarde .keras.
# On utilise __import__ pour éviter un import supplémentaire lourd en mémoire.
print("TensorFlow version:", __import__('tensorflow').__version__)

# %%
# ============================================================
# CELLULE 2 — Chargement des données prétraitées et préparation pour le CNN
# Rôle : lire les CSV produits par 01_data_preprocessing, séparer features
#        et labels, remodeler X en tenseur 3D (samples, 46, 1) et convertir
#        les étiquettes en one-hot pour la perte categorical_crossentropy.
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

# --- 4. Nombre de classes et affichage des dimensions ---
# num_classes = 34 → nécessaire pour la couche de sortie Dense(34, softmax)
num_classes = len(encoder.classes_)
print("X_train:", X_train.shape)
print("X_val  :", X_val.shape)
print("X_test :", X_test.shape)
print("Nombre de classes:", num_classes)

# --- 5. Reshape pour CNN 1D ---
# Conv1D attend un tenseur 3D (samples, timesteps, channels).
# Ici : timesteps = 46 (les 46 caractéristiques), channels = 1.
# On traite donc le vecteur de features comme une séquence de longueur 46
# avec un seul canal, ce qui permet aux convolutions d'extraire des motifs
# locaux le long de l'axe des caractéristiques.
X_train_cnn = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
X_val_cnn   = X_val.reshape((X_val.shape[0], X_val.shape[1], 1))
X_test_cnn  = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))

# --- 6. One-Hot Encoding des étiquettes ---
# La perte categorical_crossentropy attend des vecteurs de probabilité
# de taille num_classes. Ex. : label 5 → [0,0,0,0,0,1,0,…,0] (34 cases).
y_train_cat = to_categorical(y_train, num_classes=num_classes)
y_val_cat   = to_categorical(y_val,   num_classes=num_classes)
y_test_cat  = to_categorical(y_test,  num_classes=num_classes)

# --- 7. Vérification des formes finales ---
# Attendu :
#   X_train_cnn : (170000, 46, 1)
#   y_train_cat : (170000, 34)
print("X_train_cnn:", X_train_cnn.shape)
print("y_train_cat:", y_train_cat.shape)

# %%
# ============================================================
# CELLULE 3 — Construction et compilation du modèle CNN 1D
# Rôle : définir l'architecture convolutive (2 blocs Conv1D + classifieur dense),
#        la compiler avec Adam + categorical_crossentropy, puis afficher
#        le résumé des couches et du nombre de paramètres.
# ============================================================

model_cnn = Sequential([
    # --- 1. Couche d'entrée ---
    # Forme attendue : (46, 1) → 46 timesteps, 1 canal.
    # C'est le contrat d'entrée du CNN : toute inférence devra fournir
    # un vecteur de 46 caractéristiques dans cet ordre exact.
    Input(shape=(X_train.shape[1], 1)),

    # --- 2. Premier bloc convolutif ---
    # Conv1D(filters=64, kernel_size=3) : détecte 64 motifs locaux
    #   de longueur 3 le long de l'axe des caractéristiques.
    # padding='same' : préserve la longueur 46 en sortie.
    # BatchNormalization : normalise les activations (stabilité, convergence rapide).
    # MaxPooling1D(pool_size=2) : divise la longueur par 2 (46 → 23) et
    #   conserve l'activation maximale de chaque fenêtre.
    Conv1D(filters=64, kernel_size=3, activation='relu', padding='same'),
    BatchNormalization(),
    MaxPooling1D(pool_size=2),

    # --- 3. Deuxième bloc convolutif ---
    # On augmente le nombre de filtres (64 → 128) pour capturer des motifs
    # plus abstraits ; la longueur passe de 23 à 11 après le second pooling.
    Conv1D(filters=128, kernel_size=3, activation='relu', padding='same'),
    BatchNormalization(),
    MaxPooling1D(pool_size=2),

    # --- 4. Aplatissement avant le classifieur dense ---
    # Flatten transforme la sortie 3D (11 × 128) en un vecteur 1D.
    Flatten(),

    # --- 5. Classifieur dense ---
    # Dense(256, relu) + Dropout(0.4) : première couche dense avec
    #   un dropout élevé (40%) pour limiter le surapprentissage.
    # Dense(128, relu) + Dropout(0.3) : seconde couche dense plus petite.
    # Dense(num_classes, softmax) : sortie de probabilité sur 34 classes.
    Dense(256, activation='relu'),
    Dropout(0.4),
    Dense(128, activation='relu'),
    Dropout(0.3),
    Dense(num_classes, activation='softmax')
])

# --- 6. Compilation du modèle ---
# Adam(learning_rate=0.001) : taux d'apprentissage initial 10^-3 (valeur
#   standard pour les réseaux profonds sur données tabulaires).
# categorical_crossentropy : perte adaptée aux étiquettes one-hot (34 classes).
# metrics=['accuracy'] : on suit l'exactitude pendant l'entraînement.
model_cnn.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# --- 7. Résumé de l'architecture ---
# model_cnn.summary() affiche, couche par couche :
#   - le type de couche,
#   - la forme de sortie,
#   - le nombre de paramètres entraînables.
# Objectif : vérifier la cohérence de l'architecture avant l'entraînement.
model_cnn.summary()

# %%
# ============================================================
# CELLULE 4 — Callbacks et entraînement du modèle CNN
# Rôle : configurer trois callbacks (checkpoint, early stopping, réduction
#        du taux d'apprentissage) et lancer l'entraînement du CNN sur
#        l'ensemble d'entraînement avec validation sur X_val_cnn.
# ============================================================

# --- 1. Liste des callbacks de contrôle d'entraînement ---
callbacks = [
    # --- 1.1 ModelCheckpoint : sauvegarde du meilleur modèle ---
    # Sauvegarde les poids à chaque fois que val_accuracy s'améliore.
    # save_best_only=True : on ne conserve que le meilleur modèle (pas tous).
    # verbose=1 : affiche un message à chaque sauvegarde.
    # Le fichier .keras contient architecture + poids + état d'optimiseur.
    ModelCheckpoint(
        "../saved_models/best_cnn_model.keras",
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    ),

    # --- 1.2 EarlyStopping : arrêt anticipé ---
    # Si val_loss ne s'améliore pas pendant 5 époques consécutives,
    # l'entraînement s'arrête et les meilleurs poids sont restaurés
    # (restore_best_weights=True). Objectif : éviter le surapprentissage
    # et économiser du temps de calcul.
    EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True
    ),

    # --- 1.3 ReduceLROnPlateau : réduction du taux d'apprentissage ---
    # Si val_loss stagne pendant 2 époques, le taux d'apprentissage est
    # multiplié par 0,5 (factor=0.5), jusqu'à un minimum de 10^-6 (min_lr).
    # Objectif : permettre au modèle de sortir d'un plateau local et de
    # raffiner la convergence en fin d'entraînement.
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=2,
        min_lr=1e-6
    )
]

# --- 2. Entraînement du modèle CNN ---
# X_train_cnn / y_train_cat : données d'entraînement (170 000 × 46 × 1)
#                             et étiquettes one-hot (170 000 × 34)
# validation_data           : suivi sur l'ensemble de validation à chaque époque
# epochs=20                 : nombre maximal d'époques (EarlyStopping peut arrêter avant)
# batch_size=256            : 256 exemples par mise à jour des poids
#                             (compromis mémoire / stabilité des gradients)
# callbacks=callbacks       : applique les trois callbacks définis ci-dessus
# verbose=1                 : affiche une barre de progression et les métriques par époque
history = model_cnn.fit(
    X_train_cnn, y_train_cat,
    validation_data=(X_val_cnn, y_val_cat),
    epochs=20,
    batch_size=256,
    callbacks=callbacks,
    verbose=1
)

# %%
# ============================================================
# CELLULE 5 — Évaluation du modèle CNN sur l'ensemble de test
# Rôle : générer les prédictions sur les données de test non vues,
#        calculer les quatre métriques globales (accuracy, précision,
#        rappel, F1 pondérés) et afficher le rapport de classification
#        détaillé classe par classe.
# ============================================================

# --- 1. Prédiction des probabilités sur l'ensemble de test ---
# model_cnn.predict() renvoie un tableau (N_test, 34) de probabilités
# (grâce à la couche finale Dense(34, softmax)).
# X_test_cnn : tenseur (26242, 46, 1) — jamais utilisé à l'entraînement.
y_pred_prob = model_cnn.predict(X_test_cnn)

# --- 2. Conversion des probabilités en indices de classe prédits ---
# np.argmax(..., axis=1) sélectionne l'indice de la probabilité maximale
# pour chaque échantillon → vecteur d'entiers (0 à 33).
y_pred = np.argmax(y_pred_prob, axis=1)

# --- 3. Calcul des métriques globales (pondérées par le support) ---
# average='weighted' : chaque classe est pondérée par son nombre d'exemples
# dans y_test. Cela reflète l'importance réelle des classes fréquentes
# (DDoS-ICMP_Flood = 1000) vs rares (Uploading_Attack = 33).
# zero_division=0 : évite les avertissements si une classe n'est jamais prédite.
acc  = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
rec  = recall_score(y_test, y_pred, average='weighted', zero_division=0)
f1   = f1_score(y_test, y_pred, average='weighted', zero_division=0)

# --- 4. Affichage des quatre métriques globales ---
print(f"Accuracy              : {acc:.4f}")
print(f"Precision (weighted)  : {prec:.4f}")
print(f"Recall (weighted)     : {rec:.4f}")
print(f"F1-Score (weighted)   : {f1:.4f}")

# --- 5. Rapport de classification détaillé (par classe) ---
# Pour chaque classe, affiche : précision, rappel, F1-score et support
# (nombre d'exemples dans y_test). Utile pour identifier les classes
# bien détectées (DDoS) vs les classes rares ou recouvrantes (XSS, Backdoor…).
# target_names : remplace les indices numériques par les vrais noms de classes
# issus de l'encodeur (encoder.classes_).
print("\nRapport de classification:\n")
print(classification_report(
    y_test, y_pred,
    target_names=encoder.classes_,
    zero_division=0
))

# %%
# ============================================================
# CELLULE 6 — Tracé des courbes d'apprentissage du CNN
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
# Courbes Train vs Validation de l'accuracy, récupérées depuis history.history
plt.plot(history.history['accuracy'], label='Train')
plt.plot(history.history['val_accuracy'], label='Validation')
plt.title('CNN Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

# --- 3. Second sous-graphique : Loss ---
# subplot(1, 2, 2) : position 2 (droite).
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train')
plt.plot(history.history['val_loss'], label='Validation')
plt.title('CNN Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

# --- 4. Mise en page et sauvegarde ---
# tight_layout : ajuste automatiquement les marges pour éviter les chevauchements.
# savefig(..., dpi=150) : enregistre l'image haute résolution pour le rapport LaTeX.
# show() : affiche la figure dans le notebook.
plt.tight_layout()
plt.savefig("../saved_models/cnn_training_curves.png", dpi=150)
plt.show()

# %%
# ============================================================
# CELLULE 7 — Matrice de confusion et sauvegarde des métriques CNN
# Rôle : calculer et afficher la matrice de confusion multiclasse
#        (34 × 34) du CNN, la sauvegarder en image, puis exporter
#        les quatre métriques globales dans cnn_metrics.json pour
#        la comparaison ultérieure avec LSTM et l'arbre de décision.
# ============================================================

# --- 1. Calcul de la matrice de confusion ---
# confusion_matrix(y_test, y_pred) renvoie une matrice 34 × 34 :
#   - ligne i    : classe réelle i
#   - colonne j  : classe prédite j
# Diagonale = classifications correctes ; hors diagonale = confusions.
cm = confusion_matrix(y_test, y_pred)

# --- 2. Tracé de la heatmap ---
# figsize=(16, 14) : grande figure pour rendre les 34 × 34 cellules lisibles.
# annot=False : pas de chiffres dans les cases (trop denses sur 34 classes) ;
#               le rapport de classification (cellule 5) fournit déjà les chiffres.
# cmap='Blues' : palette monochrome du clair au foncé (diagonale sombre attendue).
# xticklabels / yticklabels : noms réels des 34 classes (issus de l'encodeur).
plt.figure(figsize=(16, 14))
sns.heatmap(
    cm, annot=False, cmap='Blues',
    xticklabels=encoder.classes_,
    yticklabels=encoder.classes_
)
plt.title("Matrice de confusion CNN (34 classes)")
plt.xlabel("Prédictions")
plt.ylabel("Vérités")
plt.xticks(rotation=90)
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig("../saved_models/cnn_confusion_matrix.png", dpi=150)
plt.show()

# --- 3. Construction du dictionnaire de métriques ---
# float(...) convertit les scalaires numpy (float64) en float Python natif,
# ce qui garantit la sérialisation JSON sans erreur de type.
metrics = {
    "model": "CNN",
    "accuracy": float(acc),
    "precision": float(prec),
    "recall": float(rec),
    "f1_score": float(f1)
}

# --- 4. Sauvegarde des métriques au format JSON ---
# indent=4 : fichier lisible (utile pour le rapport et le débogage).
# cnn_metrics.json sera relu par 04_model_comparison.ipynb.
with open("../saved_models/cnn_metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

# --- 5. Message de confirmation ---
print("Modèle CNN, courbes, matrice et métriques sauvegardés avec succès.")

# %%
# ============================================================
# CELLULE 8 — Sauvegarde finale des métriques CNN au format JSON
# Rôle : reprendre les quatre métriques globales calculées dans la cellule 5,
#        les convertir en types Python natifs pour la sérialisation JSON,
#        les écrire dans cnn_metrics.json et les afficher en confirmation.
# ============================================================

# --- 1. Import de la bibliothèque JSON ---
# json.dump() écrit un objet Python dans un fichier au format JSON,
# lisible par n'importe quel langage (utile pour Django, React, LaTeX).
import json

# --- 2. Construction du dictionnaire de métriques ---
# float(...) convertit les scalaires numpy (np.float64) en float Python natif.
# Sans cela, json.dump lèverait une erreur de sérialisation (TypeError).
metrics = {
    "model": "CNN",
    "accuracy": float(acc),
    "precision": float(prec),
    "recall": float(rec),
    "f1_score": float(f1)
}

# --- 3. Écriture du fichier JSON sur disque ---
# indent=4 : fichier indenté et lisible (débogage, revue, rapport).
# Le fichier cnn_metrics.json sera relu par 04_model_comparison.ipynb
# pour construire les tableaux de comparaison CNN / LSTM / Arbre de décision.
with open("../saved_models/cnn_metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

# --- 4. Confirmation visuelle ---
# On affiche le contenu exact du fichier sauvegardé pour vérification.
print("Métriques CNN sauvegardées avec succès :")
print(json.dumps(metrics, indent=4))

# %%
# ============================================================
# CELLULE 9 — Vérification finale des artefacts sauvegardés pour le CNN
# Rôle : s'assurer que les quatre fichiers produits par l'entraînement
#        et l'évaluation du CNN existent bien dans saved_models/, avant
#        de passer au notebook suivant (LSTM puis comparaison).
# ============================================================

import os

# --- Liste des artefacts attendus pour le CNN ---
# best_cnn_model.keras      : modèle entraîné (meilleur val_accuracy)
# cnn_metrics.json          : les quatre métriques globales (accuracy, precision,
#                             recall, f1_score) exportées pour la comparaison
# cnn_confusion_matrix.png  : matrice de confusion 34 × 34 (pour le rapport)
# cnn_training_curves.png   : courbes accuracy/loss train vs validation
for f in ["best_cnn_model.keras", "cnn_metrics.json", "cnn_confusion_matrix.png", "cnn_training_curves.png"]:
    # Construit le chemin complet vers saved_models/<f>
    path = os.path.join("../saved_models", f)
    # os.path.exists(path) → True si présent, False sinon
    print(f, "->", "OK" if os.path.exists(path) else "MANQUANT")

# %%
# ============================================================
# CELLULE 10 — Affichage lisible des quatre métriques globales du CNN
# Rôle : réafficher, sous forme compacte et alignée, les valeurs
#        d'accuracy, precision, recall et F1-score pondérés calculées
#        dans la cellule d'évaluation, pour vérification rapide
#        et pour faciliter la copie dans le rapport.
# ============================================================

# --- Format d'affichage : {valeur:.4f} → 4 décimales ---
# Les chaînes sont alignées sur 24 caractères pour un rendu propre.
# 'weighted' rappelle que chaque classe est pondérée par son support.
print(f"Accuracy              : {acc:.4f}")
print(f"Precision (weighted)  : {prec:.4f}")
print(f"Recall (weighted)     : {rec:.4f}")
print(f"F1-Score (weighted)   : {f1:.4f}")


