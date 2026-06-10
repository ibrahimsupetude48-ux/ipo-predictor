import pandas as pd
import numpy as np

df = pd.read_csv(r'C:\Users\ibrah\Desktop\Binome2\donnees_finales_propres.csv')

print('=== ANALYSE PROFONDE DU CSV ===')
print(f'Shape: {df.shape}')
print()

# 1. Age et effectif
print('1. AGE ET EFFECTIF')
print(f'  age NaN: {df["age"].isna().sum()}')
print(f'  age min: {df["age"].min()}, max: {df["age"].max()}')
print(f'  age valeurs uniques: {df["age"].nunique()}')
print(f'  age=0: {(df["age"]==0).sum()}')
print(f'  age < 1: {(df["age"]<1).sum()}')
print(f'  age mediane: {df["age"].median()}')
print(f'  effectif NaN: {df["effectif"].isna().sum()}')
print(f'  effectif min: {df["effectif"].min()}, max: {df["effectif"].max()}')
print(f'  effectif=0: {(df["effectif"]==0).sum()}')
print(f'  effectif valeurs uniques: {df["effectif"].nunique()}')
print(f'  effectif mediane: {df["effectif"].median()}')
print()

# 2. Doublons
print('2. DOUBLONS')
base = df['entreprise_id'].str.replace(r'_[AB]$', '', regex=True)
print(f'  Tickers uniques (sans suffixe): {base.nunique()}')
print(f'  Tickers avec doublons: {(base.value_counts() > 1).sum()}')
print(f'  Max repetitions: {base.value_counts().max()}')
dups = base[base.duplicated(keep=False)].unique()[:5]
for d in dups:
    rows = df[base == d]
    print(f'  Exemple {d}: ids={rows["entreprise_id"].tolist()}, hausse={rows["hausse_j90"].tolist()}')
print()

# 3. CA
print('3. CA PROBLEMES')
print(f'  ca_n1=0: {(df["ca_n1"]==0).sum()}')
print(f'  ca_n1<0: {(df["ca_n1"]<0).sum()}')
print(f'  ca_n2=0: {(df["ca_n2"]==0).sum()}')
print(f'  ca_n3=0: {(df["ca_n3"]==0).sum()}')
z = df[df['ca_n1']==0]
print(f'  Secteurs avec ca_n1=0: {z["secteur"].value_counts().to_dict()}')
print()

# 4. Incoherences
print('4. INCOHERENCES')
tresorerie_ok = (df['tresorerie'] <= df['actif_ct']).sum()
print(f'  tresorerie > actif_ct: {(df["tresorerie"] > df["actif_ct"]).sum()}')
print(f'  fonds_propres=0: {(df["fonds_propres"]==0).sum()}')
print(f'  dette=0: {(df["dette"]==0).sum()}')
marge_abs = (df['benefice_n1'].abs() > df['ca_n1']) & (df['ca_n1'] != 0)
print(f'  |benefice_n1| > ca_n1 (ca non nul): {marge_abs.sum()}')
print()

# 5. introduction_bourse
print('5. INTRODUCTION_BOURSE')
print(f'  Valeurs uniques: {df["introduction_bourse"].unique()[:20]}')
print(f'  introduction_bourse==1: {(df["introduction_bourse"]==1).sum()}')
print(f'  introduction_bourse!=1: {(df["introduction_bourse"]!=1).sum()}')
v = df['introduction_bourse'].value_counts()
print(f'  Distribution: {v.head(10).to_dict()}')
print()

# 6. hausse_j90
print('6. HAUSSE_J90')
print(f'  1: {(df["hausse_j90"]==1).sum()}, 0: {(df["hausse_j90"]==0).sum()}')
print(f'  Ratio: {(df["hausse_j90"]==1).mean():.3f}')
