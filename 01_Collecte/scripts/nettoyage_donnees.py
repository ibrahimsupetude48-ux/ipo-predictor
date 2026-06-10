import pandas as pd
import numpy as np
from scipy import stats

print("🧼 [BINÔME 1] Début du nettoyage officiel (17 colonnes + hausse_j90)...")

# 1. Chargement du fichier brut
try:
    # On lit le fichier brut généré par la collecte
    df = pd.read_csv('donnees_brutes.csv')
    print(f"✅ Fichier brut chargé. Taille initiale : {df.shape[0]} lignes, {df.shape[1]} colonnes.")
except FileNotFoundError:
    print("❌ Erreur : Le fichier 'donnees_brutes.csv' est introuvable au bon emplacement.")
    exit()

# ---- RÈGLE 1 : Supprimer les lignes avec plus de 50% de données manquantes ----
seuil_colonnes = df.shape[1] / 2
df = df.dropna(thresh=int(seuil_colonnes))
print(f"📉 Après suppression des lignes vides à +50% : {df.shape[0]} lignes restantes.")

# ---- RÈGLE 2 : Remplacer les NaN restants par la médiane ----
# Pour le secteur (textuel)
if 'secteur' in df.columns:
    df['secteur'] = df['secteur'].fillna('Unknown')

# Pour toutes les colonnes numériques (incluant age et effectif issus de la nouvelle collecte)
colonnes_numeriques = df.select_dtypes(include=[np.number]).columns

for col in colonnes_numeriques:
    if col not in ['entreprise_id', 'introduction_bourse', 'hausse_j90']:
        mediane = df[col].median()
        # Si une colonne est totalement vide, la médiane peut être NaN, on met 0 par sécurité
        if pd.isna(mediane):
            mediane = 0
        df[col] = df[col].fillna(mediane)

print("✨ Remplacement de tous les NaN par la médiane terminé.")

# ---- RÈGLE 3 : Supprimer les outliers (Z-score > 3) Sécurisé ----
# On applique le Z-score sur les variables financières et métriques (pas sur les identifiants/cibles)
colonnes_pour_zscore = [c for c in colonnes_numeriques if c not in ['introduction_bourse', 'hausse_j90', 'cours_j90']]
colonnes_valides = [c for c in colonnes_pour_zscore if df[c].std() > 0]

if colonnes_valides:
    z_scores = np.abs(stats.zscore(df[colonnes_valides]))
    filtre_outliers = (z_scores < 3).all(axis=1)
    df = df[filtre_outliers]

print(f"🗑️ Après suppression des outliers (Z-score > 3) : {df.shape[0]} lignes restantes.")

# ---- RÈGLE 4 : Vérification finale ----
nb_nan_restants = df.isna().sum().sum()
print(f"📊 Nombre total de NaN restants dans le dataset : {nb_nan_restants}")
print(f"📋 Liste des colonnes conservées ({len(df.columns)}) : {list(df.columns)}")

# Sauvegarde dans le fichier final demandé par les corrections
df.to_csv('donnees_finales_propres.csv', index=False)
print("🎉 Succès ! Le fichier propre officiel 'donnees_finales_propres.csv' a été créé.")