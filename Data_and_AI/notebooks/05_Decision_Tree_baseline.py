# %%
# ============================================================
# CELLULE 1 — Importations et chargement des données pour l'arbre de décision
# Rôle : charger tous les outils nécessaires au pipeline CART (arbre de
#        décision), lire les trois ensembles prétraités (train / validation
#        / test), séparer features et labels, et afficher les dimensions.
# ============================================================

# --- Bibliothèques générales ---
import os, json
import numpy as np, pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# --- Outils spécifiques à l'arbre de décision (scikit-learn) ---
# DecisionTreeClassifier : modèle CART (Classification and Regression Trees)
# plot_tree              : dessin graphique de la structure de l'arbre
# export_text            : export des règles if-then sous forme de texte
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text

# --- Métriques d'évaluation ---
# accuracy / precision / recall / f1 : métriques globales (pondérées ou non)
# classification_report              : rapport détaillé par classe
# confusion_matrix                   : matrice de confusion multiclasse
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, classification_report, confusion_matrix)

# --- 1. Lecture des trois ensembles prétraités ---
# Fichiers produits par 01_data_preprocessing.ipynb.
# Rappel : train est sur-échantillonné (SMOTE) ; val/test restent réalistes.
train_df = pd.read_csv("../data/processed_data/train_processed.csv")
val_df   = pd.read_csv("../data/processed_data/validation_processed.csv")
test_df  = pd.read_csv("../data/processed_data/test_processed.csv")

# --- 2. Rechargement du contrat d'entrée ---
# feature_cols : ordre exact des 46 colonnes attendues par le modèle
# encoder      : correspondance indice ↔ nom des 34 classes
feature_cols = joblib.load("../saved_models/feature_columns.pkl")
encoder      = joblib.load("../saved_models/encoder.pkl")

# --- 3. Extraction des matrices X et des vecteurs y ---
# [feature_cols] garantit que les colonnes sont disposées dans le MÊME
# ordre que lors de l'entraînement. astype('float32') : format léger
# cohérent avec celui utilisé par CNN et LSTM.
X_train = train_df[feature_cols].values.astype('float32')
y_train = train_df['label'].values
X_val   = val_df[feature_cols].values.astype('float32')
y_val   = val_df['label'].values
X_test  = test_df[feature_cols].values.astype('float32')
y_test  = test_df['label'].values

# --- 4. Nombre de classes et affichage des dimensions ---
# num_classes = 34 → taille de la sortie de l'arbre (classification multiclasse).
# Vérification visuelle rapide des dimensions : X_train attendu (170000, 46).
num_classes = len(encoder.classes_)
print("X_train:", X_train.shape, "| Classes:", num_classes)

# %%
# ============================================================
# CELLULE 2 — Balayage de la profondeur maximale (détection du surapprentissage)
# Rôle : entraîner plusieurs arbres de décision avec des profondeurs
#        croissantes (2, 4, 6, …, 22), mesurer l'accuracy en entraînement
#        et en validation, tracer la courbe Train vs Validation pour
#        visualiser le surapprentissage, puis choisir automatiquement
#        la profondeur qui maximise val_acc.
# ============================================================

# --- 1. Boucle sur les profondeurs paires de 2 à 22 ---
# range(2, 23, 2) → [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22].
# Pour chaque profondeur, on entraîne un arbre différent et on enregistre
# les accuracies train et validation.
rows = []
for d in range(2, 23, 2):
    # Régularisation : max_depth limite la profondeur ; min_samples_split
    # et min_samples_leaf empêchent les feuilles de mémoriser des cas isolés ;
    # class_weight='balanced' compense le déséquilibre des classes.
    m = DecisionTreeClassifier(
        max_depth=d, min_samples_split=20, min_samples_leaf=10,
        random_state=42, class_weight='balanced'
    )
    m.fit(X_train, y_train)
    rows.append({
        "max_depth": d,
        "train_acc": accuracy_score(y_train, m.predict(X_train)),
        "val_acc":   accuracy_score(y_val,   m.predict(X_val)),
    })

# --- 2. Tableau récapitulatif des résultats ---
# round(4) : affichage propre à 4 décimales.
depth_df = pd.DataFrame(rows)
print(depth_df.round(4))

# --- 3. Tracé de la courbe Train vs Validation ---
# Objectif : détecter visuellement un éventuel surapprentissage.
# - Train acc croît vers 1.00 (l'arbre mémorise les données d'entraînement).
# - Validation acc plafonne puis stagne : au-delà, l'arbre surapprend.
plt.figure(figsize=(8, 4))
plt.plot(depth_df["max_depth"], depth_df["train_acc"], marker='o', label="Train")
plt.plot(depth_df["max_depth"], depth_df["val_acc"],   marker='s', label="Validation")
# Ligne verticale rouge : profondeur 12 (repère visuel ; peut différer si
# le best_depth calculé plus bas n'est pas 12).
plt.axvline(12, color='red', linestyle='--', alpha=0.6, label="max_depth retenu = 12")
plt.xlabel("Profondeur maximale (max_depth)")
plt.ylabel("Accuracy")
plt.title("Arbre de décision : effet de la profondeur (détection du surapprentissage)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("../saved_models/dt_depth_curve.png", dpi=150)
plt.show()

# --- 4. Sélection automatique de la meilleure profondeur ---
# idxmax() renvoie l'index de la valeur maximale de val_acc.
# .loc[..., "max_depth"] extrait la profondeur correspondante.
# Cette profondeur sera utilisée pour entraîner l'arbre final (cellule 3).
best_depth = int(depth_df.loc[depth_df["val_acc"].idxmax(), "max_depth"])
print("Meilleure profondeur (validation) :", best_depth)

# %%
# ============================================================
# CELLULE 3 — Entraînement de l'arbre de décision final
# Rôle : construire et entraîner l'arbre de décision avec la profondeur
#        optimale identifiée dans la cellule 2 (best_depth), puis afficher
#        les accuracies train/validation ainsi que le nombre de feuilles
#        et la profondeur effective de l'arbre obtenu.
# ============================================================

# --- 1. Création de l'arbre avec la configuration retenue ---
# criterion='gini'         : impureté de Gini (critère standard de CART)
# max_depth=best_depth     : profondeur choisie automatiquement par validation
#                            (ici 22 dans notre expérience ; commentaire
#                             laissé pour rappel : "12 si vous voulez fixer")
# min_samples_split=20     : au moins 20 échantillons pour tenter un split
# min_samples_leaf=10      : au moins 10 échantillons dans toute feuille
# random_state=42          : reproductibilité
# class_weight='balanced'  : pondère les classes selon leur fréquence
#                            pour compenser le déséquilibre résiduel
dt = DecisionTreeClassifier(
    criterion='gini',
    max_depth=best_depth,
    min_samples_split=20,
    min_samples_leaf=10,
    random_state=42,
    class_weight='balanced'
)

# --- 2. Entraînement effectif ---
# fit() construit l'arbre sur l'ensemble d'entraînement (170 000 × 46).
dt.fit(X_train, y_train)

# --- 3. Évaluation sur train et validation ---
# Objectif : vérifier la généralisation.
# - Si train_acc ≈ 1.00 et val_acc très bas → surapprentissage
# - Si train_acc et val_acc proches → bon compromis biais/variance
train_acc = accuracy_score(y_train, dt.predict(X_train))
val_acc   = accuracy_score(y_val,   dt.predict(X_val))
print(f"Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")

# --- 4. Statistiques de l'arbre entraîné ---
# get_n_leaves() : nombre de feuilles (= nombre de règles de décision)
# get_depth()    : profondeur effective (= nombre max de splits sur un chemin)
# Objectif : documenter la complexité du modèle (utile pour le rapport et
#            pour apprécier la lisibilité des règles).
print("Nombre de feuilles :", dt.get_n_leaves(), "| Profondeur effective :", dt.get_depth())

# %%
# ============================================================
# CELLULE 4 — Évaluation de l'arbre de décision sur l'ensemble de test
# Rôle : prédire les classes sur X_test (26 242 flux non vus),
#        calculer les quatre métriques globales pondérées et afficher
#        le rapport de classification détaillé classe par classe.
# ============================================================

# --- 1. Prédiction des classes sur l'ensemble de test ---
# dt.predict(X_test) renvoie un vecteur d'indices de classe (0 à 33).
# Aucune conversion de probabilités n'est nécessaire : l'arbre sort
# directement la classe majoritaire de la feuille atteinte.
y_pred = dt.predict(X_test)

# --- 2. Calcul des métriques globales (pondérées par le support) ---
# average='weighted' : chaque classe est pondérée par son nombre d'exemples
# dans y_test (reflète la distribution réelle des 34 classes).
# zero_division=0 : évite les avertissements si une classe n'est jamais prédite.
acc  = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
rec  = recall_score(y_test, y_pred, average='weighted', zero_division=0)
f1   = f1_score(y_test, y_pred, average='weighted', zero_division=0)

# --- 3. Affichage compact des quatre métriques ---
print(f"Accuracy             : {acc:.4f}")
print(f"Precision (weighted) : {prec:.4f}")
print(f"Recall (weighted)    : {rec:.4f}")
print(f"F1-Score (weighted)  : {f1:.4f}")

# --- 4. Rapport de classification détaillé (par classe) ---
# Pour chaque classe : précision, rappel, F1-score et support (nombre
# d'exemples dans y_test). Utile pour identifier les classes bien
# détectées (DDoS) vs rares ou recouvrantes (XSS, Backdoor, Recon-*…).
# target_names : noms réels des 34 classes issus de l'encodeur.
print("\nRapport de classification :\n")
print(classification_report(y_test, y_pred,
      target_names=encoder.classes_, zero_division=0))

# %%
# ============================================================
# CELLULE 5 — Matrice de confusion et importance des caractéristiques (DT)
# Rôle : visualiser la matrice de confusion multiclasse de l'arbre
#        (34 × 34), puis calculer et afficher les 15 caractéristiques
#        les plus importantes selon l'importance de Gini. Les deux
#        figures sont sauvegardées pour le rapport.
# ============================================================

# ============================================================
# Partie 1 — Matrice de confusion multiclasse (34 × 34)
# ============================================================
# confusion_matrix(y_test, y_pred) renvoie une matrice 34 × 34 :
#   - ligne i    : classe réelle i
#   - colonne j  : classe prédite j
# Diagonale = classifications correctes ; hors diagonale = confusions.
cm = confusion_matrix(y_test, y_pred)

# figsize=(16, 14) : grande figure pour rendre les 34 × 34 cellules lisibles.
# annot=False : pas de chiffres dans les cases (34 classes = trop dense).
# cmap='Blues' : palette monochrome ; diagonale sombre attendue.
plt.figure(figsize=(16, 14))
sns.heatmap(cm, annot=False, cmap='Blues',
            xticklabels=encoder.classes_, yticklabels=encoder.classes_)
plt.title("Matrice de confusion — Arbre de décision (34 classes)")
plt.xlabel("Prédictions")
plt.ylabel("Vérités")
plt.xticks(rotation=90)
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig("../saved_models/dt_confusion_matrix.png", dpi=150)
plt.show()

# ============================================================
# Partie 2 — Importance des caractéristiques (Gini)
# ============================================================
# dt.feature_importances_ : vecteur de 46 valeurs (une par feature),
#   représentant la contribution totale de chaque variable à la réduction
#   d'impureté de Gini dans tout l'arbre.
# On associe chaque valeur à son nom de colonne (feature_cols), puis on
# trie par ordre décroissant pour identifier les variables clés.
imp = pd.Series(dt.feature_importances_, index=feature_cols).sort_values(ascending=False)

# On garde uniquement les 15 premières pour un graphique lisible.
top = imp.head(15)

# --- Tracé en barres horizontales ---
# barh : barres horizontales (les noms des features sont plus lisibles).
# top[::-1] : on inverse l'ordre pour que la plus importante soit en haut.
# color='steelblue' : teinte sobre, lisible en impression.
plt.figure(figsize=(9, 6))
top[::-1].plot(kind='barh', color='steelblue')
plt.title("Top 15 des caractéristiques les plus importantes (arbre de décision)")
plt.xlabel("Importance (Gini)")
plt.tight_layout()
plt.savefig("../saved_models/dt_feature_importance.png", dpi=150)
plt.show()

# --- Affichage numérique du top 10 ---
# Utile pour discuter dans le rapport : on attend typiquement IAT,
# Protocol Type, syn_count, Tot size, ICMP… en tête.
print("Top 10 features :\n", imp.head(10).round(4))

# %%
# ============================================================
# CELLULE 6 — Structure visuelle et règles textuelles de l'arbre
# Rôle : visualiser les premiers niveaux de l'arbre entraîné (les 3 premiers
#        niveaux suffisent à comprendre la logique de décision), puis
#        exporter les règles if-then des 4 premiers niveaux dans un fichier
#        texte pour l'annexe du rapport. L'arbre complet (profondeur 22,
#        496 feuilles) est trop dense pour être affiché intégralement.
# ============================================================

from sklearn.tree import plot_tree, export_text

# ============================================================
# Partie 1 — Visualisation graphique de la structure (3 premiers niveaux)
# ============================================================
# plot_tree affiche chaque nœud interne avec :
#   - la caractéristique testée + le seuil (ex. Protocol Type <= 0.542),
#   - l'indice de Gini (impureté),
#   - la proportion d'échantillons atteignant ce nœud,
#   - la classe majoritaire (colorée selon filled=True).
# max_depth=3 : on tronque l'affichage aux 3 premiers niveaux pour rester lisible.
plt.figure(figsize=(24, 12))               # grande figure (arbre dense)
plot_tree(
    dt,
    max_depth=3,                           # 3 premiers niveaux seulement
    feature_names=feature_cols,            # noms des 46 caractéristiques
    class_names=[str(c) for c in encoder.classes_],  # 34 classes lisibles
    filled=True,                           # coloration selon la classe majoritaire
    rounded=True,                          # coins arrondis (esthétique)
    proportion=True,                       # proportions plutôt que comptes bruts (170 000)
    impurity=True,                         # afficher l'indice de Gini
    fontsize=7                             # taille réduite car arbre large
)
plt.title("Structure de l'arbre de décision (3 premiers niveaux sur 22)", fontsize=14)
plt.tight_layout()
# bbox_inches='tight' : évite de couper les nœuds aux extrémités.
plt.savefig("../saved_models/dt_tree_structure.png", dpi=150, bbox_inches='tight')
plt.show()

# ============================================================
# Partie 2 — Export textuel des règles (4 premiers niveaux)
# ============================================================
# export_text produit un texte hiérarchique (|--- condition) qui lit
# l'arbre comme une suite de règles if-then.
# max_depth=4 : on limite à 4 niveaux pour l'annexe (lisibilité).
rules_text = export_text(dt, feature_names=feature_cols, max_depth=4)

# Écriture dans un fichier texte UTF-8 pour le rapport LaTeX.
with open("../saved_models/dt_rules_top4.txt", "w", encoding="utf-8") as f:
    f.write(rules_text)

# --- Affichage d'un extrait pour vérification ---
# On limite à 2500 caractères pour ne pas inonder le notebook.
print("Règles (4 premiers niveaux) :\n")
print(rules_text[:2500])
print("\nFichier sauvegardé : ../saved_models/dt_rules_top4.txt")

# %%
# ============================================================
# CELLULE 7 — Évaluation binaire post-hoc et sauvegarde des métriques DT
# Rôle : convertir les prédictions multiclasses de l'arbre en binaire
#        (Benign vs Attack), calculer les quatre métriques binaires,
#        décomposer la matrice de confusion en TP/TN/FP/FN, puis
#        sauvegarder toutes les métriques dans dt_metrics.json.
# ============================================================

# --- 1. Identification dynamique de la classe "Benign" ---
# On cherche la classe dont le nom contient "benign" (insensible à la casse),
# puis on prend son indice (ex. 1 = "BenignTraffic").
# Cette approche évite de coder en dur un indice, plus robuste.
benign_idx = [i for i, c in enumerate(encoder.classes_) if "benign" in str(c).lower()][0]

# --- 2. Conversion des étiquettes 34 classes en binaire ---
# Règle : 0 = BenignTraffic (classe saine), 1 = Attack (toute autre classe).
#   - y_test_bin : vérité terrain binaire
#   - y_pred_bin : prédictions binaires de l'arbre
y_test_bin = (y_test != benign_idx).astype(int)
y_pred_bin = (y_pred != benign_idx).astype(int)

# --- 3. Calcul des quatre métriques binaires ---
# La classe positive est 1 (Attack) par défaut → précision, rappel et F1
# portent sur la détection d'attaques (besoin d'un IDS).
# zero_division=0 : évite les avertissements si aucun positif prédit.
acc_b  = accuracy_score(y_test_bin, y_pred_bin)
prec_b = precision_score(y_test_bin, y_pred_bin, zero_division=0)
rec_b  = recall_score(y_test_bin, y_pred_bin, zero_division=0)
f1_b   = f1_score(y_test_bin, y_pred_bin, zero_division=0)

print(f"[Binaire] Accuracy={acc_b:.4f} Precision={prec_b:.4f} Recall={rec_b:.4f} F1={f1_b:.4f}")

# --- 4. Décomposition de la matrice de confusion binaire (2 × 2) ---
# confusion_matrix 2 × 2 : [[TN, FP], [FN, TP]].
# ravel() aplatit la matrice et renvoie (TN, FP, FN, TP) dans cet ordre.
cm_b = confusion_matrix(y_test_bin, y_pred_bin)
tn, fp, fn, tp = cm_b.ravel()
print(f"TP={tp} TN={tn} FP={fp} FN={fn}")

# --- 5. Construction du dictionnaire complet de métriques DT ---
# On regroupe dans un seul JSON :
#   - configuration de l'arbre (max_depth, n_leaves)
#   - accuracies train/validation
#   - métriques multiclasses (34 classes)
#   - métriques binaires + TP/TN/FP/FN
# float(...) et int(...) convertissent les scalaires numpy en types
# natifs Python (nécessaire pour la sérialisation JSON).
metrics = {
    "model": "DecisionTree",
    "max_depth": int(best_depth),
    "n_leaves": int(dt.get_n_leaves()),
    "train_accuracy": float(train_acc),
    "val_accuracy": float(val_acc),
    "multiclass_34": {
        "accuracy":  float(acc),
        "precision": float(prec),
        "recall":    float(rec),
        "f1_score":  float(f1)
    },
    "binary": {
        "accuracy":  float(acc_b),
        "precision": float(prec_b),
        "recall":    float(rec_b),
        "f1_score":  float(f1_b),
        "TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn)
    }
}

# --- 6. Écriture du fichier JSON ---
# indent=4 : fichier lisible pour débogage et rapport.
# dt_metrics.json sera relu par 04_model_comparison.ipynb (mise à jour
# avec le 3e modèle) et par l'API Django.
with open("../saved_models/dt_metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

# --- 7. Confirmation visuelle ---
print(json.dumps(metrics, indent=4))

# %%
# ============================================================
# CELLULE 8 — Graphiques comparatifs à trois modèles (CNN, LSTM, DT)
# Rôle : charger les trois fichiers de métriques (cnn_metrics.json,
#        lstm_metrics.json, dt_metrics.json) et tracer deux diagrammes
#        en barres groupées :
#          - partie 1 : comparaison multiclasse (34 classes)
#          - partie 2 : comparaison binaire (Benign vs Attack)
#        Chaque métrique affiche trois barres côte à côte.
# ============================================================

# --- 1. Relecture des trois fichiers de métriques ---
# cnn_metrics / lstm_metrics contiennent directement accuracy/precision/recall/f1.
# dt_metrics a une structure plus riche (multiclass_34 + binary + TP/TN/FP/FN).
with open("../saved_models/cnn_metrics.json")  as f: m_cnn  = json.load(f)
with open("../saved_models/lstm_metrics.json") as f: m_lstm = json.load(f)
with open("../saved_models/dt_metrics.json")   as f: m_dt   = json.load(f)

# ============================================================
# Partie 1 — Comparaison multiclasse (34 classes)
# ============================================================
# Étiquettes des quatre métriques affichées en abscisse.
labels = ["Accuracy", "Precision (weighted)", "Recall (weighted)", "F1 (weighted)"]

# Extraction des valeurs pour chaque modèle.
# Pour DT, les valeurs sont dans le sous-dictionnaire "multiclass_34".
cnn_v  = [m_cnn["accuracy"],  m_cnn["precision"],  m_cnn["recall"],  m_cnn["f1_score"]]
lstm_v = [m_lstm["accuracy"], m_lstm["precision"], m_lstm["recall"], m_lstm["f1_score"]]
dt_v   = [m_dt["multiclass_34"]["accuracy"],  m_dt["multiclass_34"]["precision"],
          m_dt["multiclass_34"]["recall"],    m_dt["multiclass_34"]["f1_score"]]

# --- Tracé des trois groupes de barres ---
# x : positions [0, 1, 2, 3] ; w=0.26 → largeur d'une barre (3 barres par groupe).
# Trois décalages : -w (CNN), 0 (LSTM), +w (DT).
x = np.arange(len(labels)); w = 0.26
plt.figure(figsize=(11, 5))
b1 = plt.bar(x - w, cnn_v,  w, label="CNN",              color="#2E86DE")
b2 = plt.bar(x,     lstm_v, w, label="LSTM",             color="#EE5A24")
b3 = plt.bar(x + w, dt_v,   w, label="Arbre de décision", color="#27AE60")

# Annotation de chaque barre avec sa valeur à 3 décimales.
for bars in (b1, b2, b3):
    for b in bars:
        plt.annotate(f"{b.get_height():.3f}",
                     xy=(b.get_x()+b.get_width()/2, b.get_height()),
                     xytext=(0,3), textcoords="offset points",
                     ha='center', fontsize=8)

# Habillage et sauvegarde.
plt.xticks(x, labels, rotation=15)
plt.ylim(0, 1.0)                  # échelle fixe pour comparaison équitable
plt.ylabel("Score")
plt.title("Comparaison CNN vs LSTM vs Arbre de décision (34 classes)")
plt.legend()
plt.grid(axis='y', linestyle='--', alpha=0.4)
plt.tight_layout()
plt.savefig("../saved_models/cnn_vs_lstm_dt_metrics.png", dpi=150)
plt.show()

# ============================================================
# Partie 2 — Comparaison binaire (Benign vs Attack)
# ============================================================
# ATTENTION : m_cnn / m_lstm ne contiennent QUE les métriques multiclasses.
# Les valeurs binaires de CNN et LSTM sont stockées dans model_comparison.json
# (écrit dans 04_model_comparison.ipynb). On les relit ici.
labels_b = ["Accuracy", "Precision", "Recall", "F1"]
cnn_b  = [m_cnn["accuracy"],  m_cnn["precision"],  m_cnn["recall"],  m_cnn["f1_score"]]
# ↑ ligne temporaire (écrasée juste après) : gardée pour la lisibilité.
# On relit les valeurs binaires réelles depuis model_comparison.json :
with open("../saved_models/model_comparison.json") as f:
    comp = json.load(f)
# bin_rows : dictionnaire {nom_modele: {accuracy, precision, recall, f1_score}}
bin_rows = {r["Model"]: r for r in comp["binary_benign_vs_attack"]}
cnn_b  = [bin_rows["CNN"]["accuracy"],  bin_rows["CNN"]["precision"],
          bin_rows["CNN"]["recall"],    bin_rows["CNN"]["f1_score"]]
lstm_b = [bin_rows["LSTM"]["accuracy"], bin_rows["LSTM"]["precision"],
          bin_rows["LSTM"]["recall"],   bin_rows["LSTM"]["f1_score"]]
# Pour DT, les métriques binaires sont dans dt_metrics.json (sous "binary").
dt_b   = [m_dt["binary"]["accuracy"],  m_dt["binary"]["precision"],
          m_dt["binary"]["recall"],    m_dt["binary"]["f1_score"]]

# --- Tracé des trois groupes de barres binaires ---
x = np.arange(len(labels_b))
plt.figure(figsize=(10, 5))
b1 = plt.bar(x - w, cnn_b,  w, label="CNN",              color="#2E86DE")
b2 = plt.bar(x,     lstm_b, w, label="LSTM",             color="#EE5A24")
b3 = plt.bar(x + w, dt_b,   w, label="Arbre de décision", color="#27AE60")

# Annotation des valeurs.
for bars in (b1, b2, b3):
    for b in bars:
        plt.annotate(f"{b.get_height():.3f}",
                     xy=(b.get_x()+b.get_width()/2, b.get_height()),
                     xytext=(0,3), textcoords="offset points",
                     ha='center', fontsize=8)

# Habillage et sauvegarde.
plt.xticks(x, labels_b)
plt.ylim(0, 1.0)
plt.ylabel("Score")
plt.title("Comparaison binaire (Benign vs Attack) — CNN vs LSTM vs Arbre de décision")
plt.legend()
plt.grid(axis='y', linestyle='--', alpha=0.4)
plt.tight_layout()
plt.savefig("../saved_models/cnn_vs_lstm_dt_binary_metrics.png", dpi=150)
plt.show()

# %%
# ============================================================
# Sauvegarde du modèle DecisionTree pour l'API Django
# ============================================================
import joblib
joblib.dump(dt, "../saved_models/dt_model.pkl")
print("✅ DecisionTree model saved: ../saved_models/dt_model.pkl")


