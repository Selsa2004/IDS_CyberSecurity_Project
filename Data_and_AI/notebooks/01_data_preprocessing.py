# %%
# ============================================================
# CELLULE 1 — Importation des bibliothèques nécessaires
# Rôle : charger les outils utilisés dans tout le notebook
#        (manipulation de données, calcul numérique, visualisation,
#         et gestion des chemins de fichiers).
# ============================================================

# --- Manipulation de données tabulaires ---
# pandas : lecture/écriture des CSV, filtrage, groupby, etc.
import pandas as pd

# --- Calcul numérique ---
# numpy : opérations vectorielles, tableaux, génération aléatoire
import numpy as np

# --- Visualisation ---
# matplotlib : graphiques de base (courbes, histogrammes, matrices)
import matplotlib.pyplot as plt
# seaborn : graphiques statistiques (heatmaps, distributions) construits sur matplotlib
import seaborn as sns

# --- Gestion des fichiers et des chemins ---
# os : vérifier l'existence d'un fichier, construire des chemins,
#      lister un répertoire, etc.
import os

# %%
# ============================================================
# CELLULE 2 — Définition et vérification des chemins des données brutes
# Rôle : localiser les trois fichiers CSV (train / test / validation)
#        du jeu de données CICIoT2023 et vérifier leur présence
#        avant toute lecture, pour éviter une erreur plus loin.
# ============================================================

# --- 1. Chemins des trois ensembles du jeu de données ---
# Les chemins sont relatifs au dossier du notebook (Data_and_AI/notebooks/).
# "../" remonte d'un niveau vers Data_and_AI/, puis "data/raw_data/CICIOT23/"
# pointe vers les fichiers bruts fournis par Neto et al. (2023).
train_path      = "../data/raw_data/CICIOT23/train/train.csv"
test_path       = "../data/raw_data/CICIOT23/test/test.csv"
validation_path = "../data/raw_data/CICIOT23/validation/validation.csv"

# --- 2. Vérification de l'existence des fichiers ---
# os.path.exists() renvoie True si le fichier est présent, False sinon.
# Cette étape sert de "sanity check" avant de charger plusieurs millions
# de lignes : on veut détecter immédiatement une erreur de chemin.
print(os.path.exists(train_path))       # attendu : True
print(os.path.exists(test_path))        # attendu : True
print(os.path.exists(validation_path))  # attendu : True

# %%
# ============================================================
# CELLULE 3 — Aperçu rapide du fichier d'entraînement
# Rôle : lire uniquement les 5 premières lignes de train.csv
#        pour inspecter la structure des colonnes et les types
#        de valeurs, sans charger tout le fichier (plusieurs Go).
# ============================================================

# --- 1. Lecture d'un échantillon (5 lignes) ---
# Le paramètre nrows=5 limite la lecture aux 5 premiers enregistrements :
# cela permet une inspection rapide et peu coûteuse en mémoire.
# Sans nrows, pandas chargerait l'intégralité de train.csv (≈5,5 M lignes).
train = pd.read_csv(train_path, nrows=5)

# --- 2. Affichage des 5 premières lignes ---
# head() montre les colonnes, les types apparents et les valeurs.
# Objectif : vérifier les noms de colonnes (46 features + 1 label),
#            repérer d'éventuelles colonnes non numériques,
#            et confirmer la présence de la colonne cible "label".
train.head()

# %%
# ============================================================
# CELLULE 4 — Aperçu étendu du fichier d'entraînement (10 lignes)
# Rôle : relire un échantillon légèrement plus grand (10 lignes)
#        de train.csv pour confirmer la structure des colonnes,
#        la nature des valeurs et la présence de la colonne cible.
# ============================================================

# --- 1. Lecture d'un échantillon de 10 lignes ---
# nrows=10 limite la lecture aux 10 premiers enregistrements :
# inspection rapide et peu coûteuse en mémoire (le fichier complet
# contient plusieurs millions de lignes).
train = pd.read_csv(train_path, nrows=10)

# --- 2. Affichage des 10 premières lignes ---
# head() permet de vérifier :
#   - les noms exacts des 46 caractéristiques + la colonne "label",
#   - les types de valeurs (numériques, entiers, flottants),
#   - la cohérence des étiquettes de classe (ex. DDoS-ACK_Fragmentation).
train.head()

# %%
# ============================================================
# CELLULE 5 — Configuration de l'affichage pandas et aperçu de 50 lignes
# Rôle : élargir les options d'affichage pour voir toutes les colonnes
#        et un nombre étendu de lignes sans troncature, puis afficher
#        un échantillon de 50 lignes de train.
# ============================================================

import pandas as pd

# --- 1. Configuration globale de l'affichage pandas ---
# display.max_columns = None → afficher TOUTES les colonnes (aucune troncature "…")
# display.max_rows    = 50   → autoriser jusqu'à 50 lignes affichées
# display.width       = 1000 → largeur totale du tableau en caractères
pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', 50)
pd.set_option('display.width', 1000)

# --- 2. Affichage des 50 premières lignes ---
# L'inspection visuelle vérifie :
#   - la cohérence des valeurs numériques,
#   - la présence de zéros / valeurs extrêmes,
#   - la distribution apparente des étiquettes de classe,
#   - l'ordre des colonnes avant prétraitement.
train.head(50)

# %%
# ============================================================
# CELLULE 6 — Chargement complet de train.csv et vérification des dimensions
# Rôle : charger l'intégralité du fichier d'entraînement, puis afficher
#        sa forme (lignes × colonnes), son nombre de lignes et la taille
#        du fichier sur le disque pour évaluer l'empreinte mémoire.
# ============================================================

# --- 1. Lecture complète du fichier d'entraînement ---
# Contrairement aux cellules précédentes (nrows=5 ou 10), on charge ici
# tout le fichier : opération coûteuse en mémoire et en temps.
# À exécuter une seule fois, puis réutiliser la variable "train".
train = pd.read_csv(train_path)  # sans nrows → lecture complète

# --- 2. Dimensions du DataFrame ---
# train.shape renvoie un tuple (nombre_de_lignes, nombre_de_colonnes).
# Attendu : (5491971, 47) → 46 caractéristiques + 1 colonne cible "label".
print("Shape de train:", train.shape)

# --- 3. Nombre exact de lignes ---
# len(train) équivaut à train.shape[0].
print("Nombre de lignes:", len(train))

# --- 4. Taille du fichier sur le disque ---
# os.path.getsize() renvoie la taille en octets.
# On divise par 1024² pour l'exprimer en méga-octets (Mo).
# Utile pour justifier les choix de traitement par lots ou d'échantillonnage.
import os
print("Taille du fichier (Mo):", os.path.getsize(train_path) / (1024*1024))

# %%
# ============================================================
# CELLULE 7 — Configuration d'affichage et aperçu étendu de train
# Rôle : ajuster les options d'affichage pandas pour visualiser
#        toutes les colonnes et jusqu'à 60 lignes sans troncature,
#        puis afficher proprement les 50 premières lignes via display().
# ============================================================

import pandas as pd

# --- 1. Options d'affichage pandas ---
# max_columns = None → aucune colonne tronquée (affiche les 47 colonnes)
# max_rows    = 60   → jusqu'à 60 lignes affichées
# width       = 1000 → largeur totale du tableau en caractères
pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', 60)
pd.set_option('display.width', 1000)

# --- 2. Affichage des 50 premières lignes ---
# Contrairement à train.head() seul (qui renvoie l'objet et l'affiche),
# display() force un rendu HTML propre dans Jupyter, plus lisible.
# Objectif : vérifier visuellement la cohérence des 46 caractéristiques
#            et de la colonne cible "label" avant prétraitement.
display(train.head(50))

# %%
# ============================================================
# CELLULE 8 — Contrôle de la qualité des données et distribution des classes
# Rôle : vérifier la forme du DataFrame, les types de colonnes, la présence
#        de valeurs manquantes (NaN) ou infinies (Inf) dans les features,
#        et inspecter la distribution des étiquettes dans train/test/validation.
# ============================================================

import numpy as np

# --- 1. Dimensions globales du DataFrame ---
# Attendu : (5491971, 47) → 5,5 M de lignes et 47 colonnes.
print("Shape de train:", train.shape)

# --- 2. Comptage des types de colonnes ---
# value_counts() sur train.dtypes résume le nombre de colonnes par type
# (float64, int64, object…). Objectif : vérifier que les 46 features sont
# bien numériques et qu'aucune colonne inattendue (texte) ne s'y glisse.
print("\nTypes:\n", train.dtypes.value_counts())

# --- 3. Distribution des classes dans l'ensemble d'entraînement ---
# value_counts() donne le nombre d'occurrences de chaque étiquette.
# Objectif : identifier le déséquilibre des classes (certaines attaques
# sont très rares), ce qui justifiera l'échantillonnage plafonné + SMOTE.
print("\n--- Distribution des classes dans TRAIN ---")
print(train['label'].value_counts())

# --- 4. Détection des valeurs manquantes et infinies ---
# On exclut la colonne cible "label" pour ne garder que les 46 features.
feature_cols = [c for c in train.columns if c != 'label']

# .isnull().sum().sum() : somme globale des NaN dans toutes les features.
# np.isinf(...).sum().sum() : somme globale des +∞ / -∞.
# Attendu : 0 pour les deux → données propres, aucun nettoyage nécessaire.
print("\nNaN dans features:", train[feature_cols].isnull().sum().sum())
print("Inf dans features:", np.isinf(train[feature_cols]).sum().sum())

# --- 5. Distribution des classes dans TEST et VALIDATION ---
# Astuce mémoire : usecols=['label'] ne lit QUE la colonne cible,
# au lieu de charger les 47 colonnes des fichiers complets (plusieurs Go).
# Cela suffit pour connaître le nombre de classes et leur répartition.
for name, path in [("TEST", test_path), ("VALIDATION", validation_path)]:
    tmp = pd.read_csv(path, usecols=['label'])
    print(f"\n--- Distribution des classes dans {name} ({tmp['label'].nunique()} classes) ---")
    print(tmp['label'].value_counts())
    # del tmp libère immédiatement la mémoire avant l'itération suivante.
    del tmp

# %%
# ============================================================
# CELLULE 9 — Création des dossiers d'artefacts et échantillonnage plafonné
# Rôle : préparer les dossiers de sortie (saved_models, processed_data),
#        définir la fonction d'échantillonnage par classe, puis réduire
#        train / test / validation à un nombre plafonné d'exemples par classe
#        pour rendre l'entraînement et l'évaluation faisables en mémoire.
# ============================================================

import os
import joblib
from sklearn.preprocessing import LabelEncoder, StandardScaler
from imblearn.over_sampling import SMOTE

# --- 1. Création des dossiers de sortie (idempotente) ---
# exist_ok=True : ne lève pas d'erreur si le dossier existe déjà.
#   - ../saved_models        : encodeur, scaler, ordre des colonnes, modèles
#   - ../data/processed_data : CSV prétraités (train/val/test)
os.makedirs("../saved_models", exist_ok=True)
os.makedirs("../data/processed_data", exist_ok=True)

# --- 2. Liste des 46 caractéristiques (toutes sauf la cible "label") ---
# L'ordre de cette liste constitue le "contrat d'entrée" du modèle :
# il sera sauvegardé dans feature_columns.pkl et devra être respecté
# à l'inférence (cf. expérience d'ablation du rapport).
feature_cols = [c for c in train.columns if c != 'label']

# --- 3. Fonction d'échantillonnage plafonné par classe ---
# Objectif : conserver au maximum "max_per_class" exemples par étiquette,
# pour équilibrer grossièrement les classes et limiter la taille mémoire.
#   - groupby('label', sort=False) : itère sur chaque classe
#   - sample(n=n, random_state=seed) : tirage aléatoire reproductible
#   - concat(..., ignore_index=True) : réassemble un DataFrame propre
def sample_per_class(df, max_per_class, seed=42):
    parts = []
    for label, group in df.groupby('label', sort=False):
        n = min(len(group), max_per_class)
        parts.append(group.sample(n=n, random_state=seed))
    return pd.concat(parts, ignore_index=True)

# --- 4. Échantillonnage de l'ensemble d'entraînement ---
# Plafond : 5 000 exemples par classe → 34 classes × 5 000 = 170 000 lignes
# (le SMOTE appliqué plus loin complètera les classes minoritaires).
train_s = sample_per_class(train, max_per_class=5000)
print("Train sampled shape:", train_s.shape)
print(train_s['label'].value_counts())

# --- 5. Chargement complet de test et validation, puis échantillonnage ---
# low_memory=False : évite les avertissements de type pendant la lecture.
# Plafond : 1 000 exemples par classe (test) → ~26 242 lignes au total.
test_full = pd.read_csv(test_path, low_memory=False)
val_full  = pd.read_csv(validation_path, low_memory=False)

test_s = sample_per_class(test_full, max_per_class=1000)
val_s  = sample_per_class(val_full,  max_per_class=1000)

# --- 6. Libération de la mémoire des DataFrames complets ---
# Les versions complètes ne sont plus nécessaires : on les supprime
# pour éviter de saturer la RAM avant l'étape SMOTE.
del test_full, val_full

print("Test sampled shape:", test_s.shape)
print("Validation sampled shape:", val_s.shape)

# %%
# ============================================================
# CELLULE 10 — Encodage des étiquettes et sauvegarde du contrat d'entrée
# Rôle : transformer les noms de classes (texte) en indices numériques
#        (0 à 33) via LabelEncoder, appliquer le même encodage aux trois
#        ensembles, puis sauvegarder l'encodeur et l'ordre des colonnes
#        comme artefacts réutilisables.
# ============================================================

# --- 1. Création de l'encodeur de classes ---
# LabelEncoder apprend la correspondance nom → indice à partir de train_s.
# L'ordre alphabétique est utilisé par défaut (Backdoor_Malware = 0,
# BenignTraffic = 1, …, XSS = 33).
encoder = LabelEncoder()

# --- 2. Ajustement sur train, puis transformation des trois ensembles ---
# fit_transform sur train : apprend le mapping ET transforme les étiquettes.
# transform sur test et validation : applique le MÊME mapping (aucun
# réapprentissage), ce qui garantit une cohérence stricte des indices
# entre les trois ensembles. Sans cela, une classe pourrait recevoir
# un indice différent selon le fichier.
# astype(str) : sécurité si certaines étiquettes sont lues comme non-texte.
train_s['label'] = encoder.fit_transform(train_s['label'].astype(str))
test_s['label']  = encoder.transform(test_s['label'].astype(str))
val_s['label']   = encoder.transform(val_s['label'].astype(str))

# --- 3. Sauvegarde des artefacts du contrat d'entrée ---
# encoder.pkl         : correspondance indice ↔ nom des 34 classes
# feature_columns.pkl : ordre exact des 46 colonnes attendues par le modèle
# Ces deux fichiers sont indispensables pour l'inférence en production
# (Django) et pour l'expérience d'ablation (permutation des colonnes).
joblib.dump(encoder, "../saved_models/encoder.pkl")
joblib.dump(feature_cols, "../saved_models/feature_columns.pkl")

# --- 4. Vérification du nombre de classes et affichage du mapping ---
# Objectif : confirmer que 34 classes ont été encodées et inspecter
# l'ordre exact des indices, utile pour interpréter les prédictions.
print("Nombre de classes:", len(encoder.classes_))
print("Mapping (index -> nom):")
for i, name in enumerate(encoder.classes_):
    print(i, "->", name)

# %%
# ============================================================
# CELLULE 11 — Normalisation des caractéristiques (StandardScaler)
# Rôle : centrer et réduire les 46 caractéristiques numériques pour
#        que toutes contribuent de manière équilibrée aux calculs des
#        modèles (CNN, LSTM), puis extraire les vecteurs y et sauvegarder
#        le scaler comme artefact d'inférence.
# ============================================================

# --- 1. Création du StandardScaler ---
# StandardScaler transforme chaque caractéristique x en (x - moyenne) / écart-type.
# Objectif : mettre toutes les variables sur la même échelle (moyenne 0, écart-type 1),
# ce qui stabilise les gradients et accélère la convergence des réseaux profonds.
scaler = StandardScaler()

# --- 2. Ajustement sur train et transformation des trois ensembles ---
# fit_transform sur train : calcule moyenne et écart-type sur l'entraînement
# ET transforme X_train.
# transform sur test et validation : applique les paramètres appris sur train
# (aucune fuite de données — data leakage évitée).
# astype('float32') : réduit la mémoire et accélère les calculs TensorFlow.
X_train = scaler.fit_transform(train_s[feature_cols]).astype('float32')
X_test  = scaler.transform(test_s[feature_cols]).astype('float32')
X_val   = scaler.transform(val_s[feature_cols]).astype('float32')

# --- 3. Extraction des vecteurs cibles (labels) ---
# y_train / y_test / y_val : tableaux 1D d'indices de classe (0 à 33).
# Ils seront convertis en one-hot (to_categorical) juste avant l'entraînement.
y_train = train_s['label'].values
y_test  = test_s['label'].values
y_val   = val_s['label'].values

# --- 4. Sauvegarde du scaler ---
# Indispensable pour l'inférence en production (Django) : toute nouvelle
# observation devra subir exactement la même transformation numérique.
# Sans ce fichier, les prédictions seraient invalides.
joblib.dump(scaler, "../saved_models/scaler.pkl")

# --- 5. Vérification de la forme des données transformées ---
# Attendu : X_train ≈ (170000, 46) → 170 000 lignes × 46 caractéristiques.
print("Scaling terminé. X_train:", X_train.shape)

# %%
# ============================================================
# CELLULE 12 — Sur-échantillonnage synthétique des classes minoritaires (SMOTE)
# Rôle : équilibrer l'ensemble d'entraînement en générant des exemples
#        synthétiques pour les classes rares, via SMOTE, afin d'éviter
#        que le modèle ne néglige les classes minoritaires.
# ============================================================

# --- 1. Création de l'objet SMOTE ---
# random_state=42 : reproductibilité (même résultat à chaque exécution)
# k_neighbors=5   : chaque exemple synthétique est interpolé entre un point
#                   et l'un de ses 5 plus proches voisins de la même classe.
smote = SMOTE(random_state=42, k_neighbors=5)

# --- 2. Application de SMOTE sur l'ensemble d'entraînement uniquement ---
# fit_resample renvoie deux tableaux rééquilibrés :
#   - X_train_res : caractéristiques après sur-échantillonnage
#   - y_train_res : étiquettes correspondantes
# IMPORTANT : SMOTE ne s'applique JAMAIS à test ni à validation,
# pour ne pas fausser l'évaluation sur données réelles.
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

# --- 3. Comparaison avant / après SMOTE ---
# Attendu : X_train (170 000, 46) → X_train_res (170 000, 46)
# (le plafond 5 000/classe est déjà atteint dans train_s, donc SMOTE
#  complète uniquement les classes qui n'avaient pas 5 000 exemples).
print("Avant SMOTE:", X_train.shape, "Après SMOTE:", X_train_res.shape)

# --- 4. Vérification de la distribution des classes après SMOTE ---
# np.unique(..., return_counts=True) renvoie les indices uniques et leurs
# effectifs ; encoder.inverse_transform reconvertit les indices en noms
# de classes lisibles (DDoS-ICMP_Flood, BenignTraffic, …).
print("Distribution après SMOTE:")
unique, counts = np.unique(y_train_res, return_counts=True)
print(dict(zip(encoder.inverse_transform(unique), counts)))

# %%
# ============================================================
# CELLULE 13 — Sauvegarde des ensembles prétraités en CSV
# Rôle : reconstruire des DataFrames propres (46 features + colonne label)
#        et les écrire sur disque pour être réutilisés par les notebooks
#        d'entraînement (02_CNN, 03_LSTM, 05_Decision_Tree).
# ============================================================

# --- 1. Fonction utilitaire de sauvegarde ---
# Entrées :
#   - X : matrice numpy des caractéristiques transformées (n_samples, 46)
#   - y : vecteur numpy des étiquettes encodées (0 à 33)
#   - filename : nom du fichier CSV à écrire
# Sortie :
#   - un CSV dans ../data/processed_data/<filename>
#   - un message de confirmation avec le chemin et la forme du DataFrame
def save_processed(X, y, filename):
    # Reconstruction d'un DataFrame en réassociant les noms de colonnes
    df_out = pd.DataFrame(X, columns=feature_cols)
    # Ajout de la colonne cible "label" en dernière position
    df_out['label'] = y
    # Construction du chemin complet vers processed_data/
    path_out = os.path.join("../data/processed_data", filename)
    # Écriture du CSV sans l'index pandas (pour alléger le fichier)
    df_out.to_csv(path_out, index=False)
    print("Sauvegardé:", path_out, df_out.shape)

# --- 2. Sauvegarde de l'ensemble d'entraînement (après SMOTE) ---
# X_train_res / y_train_res : version sur-échantillonnée équilibrée
# (≈170 000 lignes × 46 features). C'est ce fichier qui sera utilisé
# pour entraîner CNN, LSTM et l'arbre de décision.
save_processed(X_train_res, y_train_res, "train_processed.csv")

# --- 3. Sauvegarde de test et validation (SANS SMOTE) ---
# X_test / y_test et X_val / y_val : versions transformées uniquement
# par le StandardScaler, sans sur-échantillonnage synthétique.
# Objectif : évaluer les modèles sur des données réalistes reflétant
# la distribution originale des classes (déséquilibre inclus).
save_processed(X_test,  y_test,  "test_processed.csv")
save_processed(X_val,   y_val,   "validation_processed.csv")

# %%
# ============================================================
# CELLULE 14 — Réaffichage de l'aperçu de train (inspection visuelle)
# Rôle : réafficher les 50 premières lignes de train avec toutes
#        les colonnes visibles, pour une inspection visuelle finale
#        après les étapes de prétraitement et de sauvegarde.
# ============================================================

import pandas as pd

# --- 1. Options d'affichage pandas ---
# max_columns = None → aucune colonne tronquée (affiche les 47 colonnes)
# max_rows    = 60   → jusqu'à 60 lignes affichées
# width       = 1000 → largeur totale du tableau en caractères
pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', 60)
pd.set_option('display.width', 1000)

# --- 2. Affichage des 50 premières lignes ---
# display(...) force un rendu HTML lisible dans Jupyter.
# Objectif : vérifier visuellement que la structure des 46 features
#            et de la colonne cible "label" est cohérente avant
#            de passer aux notebooks d'entraînement (02, 03, 05).
display(train.head(50))

# %%
# ============================================================
# CELLULE 15 — Vérification finale des artefacts du contrat d'entrée
# Rôle : s'assurer que les fichiers indispensables à l'inférence
#        (ordre des colonnes, encodeur, scaler) sont bien présents
#        dans saved_models/ avant de passer à l'entraînement.
# ============================================================

import os, joblib

# --- Liste des artefacts attendus ---
# feature_columns.pkl : ordre exact des 46 colonnes (contrat d'entrée)
# encoder.pkl         : correspondance indice ↔ nom des 34 classes
# scaler.pkl          : StandardScaler ajusté sur l'entraînement
# standard_scaler.pkl / minmax_scaler.pkl : noms alternatifs possibles
#   (vides ici : seul scaler.pkl a été utilisé dans ce pipeline)
for f in ["feature_columns.pkl", "encoder.pkl", "scaler.pkl", "standard_scaler.pkl", "minmax_scaler.pkl"]:
    # Construction du chemin complet vers saved_models/<f>
    p = os.path.join("../saved_models", f)
    # os.path.exists(p) renvoie True si le fichier est présent, False sinon
    print(f, "->", "OK" if os.path.exists(p) else "MANQUANT")


