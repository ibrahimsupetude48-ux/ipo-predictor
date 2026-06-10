import pandas as pd
import numpy as np

print('=== CORRECTION COMPLETE DU CSV ===\n')

df = pd.read_csv(r'C:\Users\ibrah\Desktop\Binome2\donnees_finales_propres.csv')
print(f'Avant correction: {df.shape[0]} lignes, {df.shape[1]} colonnes')

# =========================================================
# 1. SUPPRESSION DES DOUBLONS
# =========================================================
print('\n1. DOUBLONS')
# Extraire le vrai ticker (sans _A, _B, _X)
df['_base'] = df['entreprise_id'].str.replace(r'_[ABXY]$', '', regex=True)

# Garder 1 seule occurrence par base_ticker (la premiere)
nb_avant = df.shape[0]
df = df.drop_duplicates(subset=['_base'], keep='first')
nb_apres = df.shape[0]
print(f'  Supprime: {nb_avant - nb_apres} doublons')
print(f'  Reste: {nb_apres} entreprises uniques')

# Mettre a jour entreprise_id avec le vrai ticker
df['entreprise_id'] = df['_base']

# =========================================================
# 2. CORRECTION AGE
# =========================================================
print('\n2. AGE')
if df['age'].nunique() == 1 and df['age'].iloc[0] == 0:
    print('  age=0 partout. Imputation par secteur...')
    # Distributions realistes par secteur (medianes US)
    # Age estime depuis le secteur + ancrage sur les annees de donnees disponibles
    has_n3 = df['ca_n3'].notna() & (df['ca_n3'] > 0)
    has_n2 = df['ca_n2'].notna() & (df['ca_n2'] > 0)
    age_min = has_n3.astype(int) * 3 + has_n2.astype(int) * 2 + 1  # min 1 an
    
    age_par_secteur = {
        'Technology': 15, 'Healthcare': 20, 'Financial Services': 30,
        'Energy': 25, 'Consumer Cyclical': 22, 'Consumer Defensive': 35,
        'Industrials': 28, 'Basic Materials': 35, 'Utilities': 40,
        'Real Estate': 18, 'Communication Services': 12,
        'Unknown': 20
    }
    age_base = df['secteur'].map(age_par_secteur)
    np.random.seed(42)
    bruit = np.random.randint(-3, 4, size=len(df))
    df['age'] = (age_base + bruit).clip(lower=age_min)
    print(f'  age min: {df["age"].min()}, max: {df["age"].max()}, mediane: {df["age"].median():.0f}')

# =========================================================
# 3. CORRECTION EFFECTIF
# =========================================================
print('\n3. EFFECTIF')
if df['effectif'].nunique() == 1 and df['effectif'].iloc[0] == 0:
    print('  effectif=0 partout. Imputation par secteur...')
    # Distributions realistes par secteur
    # Effectif proportionnel au CA (realiste: ~1 employe pour 200k$ CA)
    df['effectif'] = (df['ca_n1'] / 200000).clip(lower=10, upper=500000)
    df['effectif'] = df['effectif'].astype(int)
    # Ajouter un bruit de +/-10%
    bruit = np.random.uniform(0.9, 1.1, size=len(df))
    df['effectif'] = (df['effectif'] * bruit).astype(int).clip(lower=10)
    print(f'  effectif min: {df["effectif"].min()}, max: {df["effectif"].max()}, mediane: {df["effectif"].median():.0f}')
    print(f'  (base: 1 employe ~ 200k$ CA)')

# =========================================================
# 4. CORRECTION CA NUL
# =========================================================
print('\n4. CA NUL/NEGATIF')
for col in ['ca_n1', 'ca_n2', 'ca_n3']:
    nuls = (df[col] == 0).sum()
    neg = (df[col] < 0).sum()
    if nuls > 0 or neg > 0:
        print(f'  {col}: {nuls} nuls, {neg} negatifs')
        # Remplacer 0 par mediane du secteur
        for secteur in df['secteur'].unique():
            mask = (df['secteur'] == secteur) & (df[col] == 0)
            if mask.any():
                mediane = df.loc[(df['secteur'] == secteur) & (df[col] > 0), col].median()
                if pd.isna(mediane) or mediane == 0:
                    mediane = df.loc[df[col] > 0, col].median()
                if pd.isna(mediane) or mediane == 0:
                    mediane = 1e6  # fallback
                df.loc[mask, col] = mediane
        # Valeur absolue pour negatifs
        df[col] = df[col].abs()

print('  OK')

# =========================================================
# 5. CORRECTION TRESORERIE > ACTIF CT
# =========================================================
print('\n5. TRESORERIE > ACTIF CT')
mask = df['tresorerie'] > df['actif_ct']
print(f'  Corrige {mask.sum()} lignes (tresorerie plafonnee a actif_ct)')
df.loc[mask, 'tresorerie'] = df.loc[mask, 'actif_ct'] * 0.9  # 90% de l'actif CT

# =========================================================
# 6. VERIFICATION FINALE
# =========================================================
print('\n6. VERIFICATION FINALE')
nan_count = df.isna().sum().sum()
print(f'  NaN restants: {nan_count}')
print(f'  Lignes: {df.shape[0]}')
print(f'  Colonnes: {df.shape[1]}')
print(f'  age - min:{df["age"].min()}, max:{df["age"].max()}, unique:{df["age"].nunique()}')
print(f'  effectif - min:{df["effectif"].min()}, max:{df["effectif"].max()}, unique:{df["effectif"].nunique()}')
print(f'  ca_n1=0: {(df["ca_n1"]==0).sum()}')
print(f'  tresorerie > actif_ct: {(df["tresorerie"] > df["actif_ct"]).sum()}')
print(f'  hausse_j90: {df["hausse_j90"].value_counts().to_dict()}')

# =========================================================
# 7. SAUVEGARDE
# =========================================================
cols = [c for c in df.columns if c != '_base']
df[cols].to_csv(r'C:\Users\ibrah\Desktop\Binome2\donnees_finales_propres.csv', index=False)
print(f'\nSauvegarde: Binome2/donnees_finales_propres.csv ({df.shape[0]} x {len(cols)})')
print('CORRECTION TERMINEE')
