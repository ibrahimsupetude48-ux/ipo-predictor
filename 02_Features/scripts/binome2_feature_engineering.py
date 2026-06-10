import pandas as pd
import numpy as np
import yfinance as yf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

print('=== BINOME 2 - FEATURE ENGINEERING (17 features) ===\n')

# ---- 1. CHARGEMENT ----
df = pd.read_csv('donnees_finales_propres.csv')
print(f'Charge : {df.shape[0]} entreprises, {df.shape[1]} colonnes')

# ---- 2. CALCUL DES 7 FEATURES ORIGINALES ----
EPS = 1e-9
df['marge_nette'] = df['benefice_n1'] / (df['ca_n1'] + EPS)
df['cagr_ca'] = (df['ca_n1'] / df['ca_n3']) ** (1/3) - 1
df['ratio_liquidite'] = df['actif_ct'] / (df['passif_ct'] + EPS)
df['log_ca'] = np.log1p(df['ca_n1'])
df['roa'] = df['benefice_n1'] / (df['fonds_propres'] + EPS)
# age et effectif deja presents
print('7 features originales calculees')

# ---- 3. CALCUL DES 5 FEATURES MICRO ----
df['bfr'] = df['actif_ct'] - df['passif_ct']
df['var_ca_n1_n2'] = (df['ca_n1'] - df['ca_n2']) / (df['ca_n2'].abs() + EPS)
df['intensite_cap'] = df['actif_ct'] / (df['ca_n1'] + EPS)
df['ratio_dette_fp'] = df['dette'] / (df['fonds_propres'] + EPS)
df['tresorerie_ca'] = df['tresorerie'] / (df['ca_n1'] + EPS)
print('5 features micro calculees')

# ---- 4. CALCUL DES 5 FEATURES MACRO ----
print('Telechargement des donnees macro...')

# Mapping secteur -> ETF sectoriel
sector_to_etf = {
    'Technology': 'XLK',
    'Financial Services': 'XLF',
    'Healthcare': 'XLV',
    'Industrials': 'XLI',
    'Consumer Cyclical': 'XLY',
    'Consumer Defensive': 'XLP',
    'Basic Materials': 'XLB',
    'Energy': 'XLE',
    'Utilities': 'XLU',
    'Real Estate': 'XLRE',
    'Communication Services': 'XLC',
    'Unknown': 'SPY'
}

try:
    macro = yf.download(['^IRX', '^VIX', '^GSPC'], period='5d', progress=False)
    taux_fed = macro['Close']['^IRX'].dropna().iloc[-1] / 100.0
    vix = macro['Close']['^VIX'].dropna().iloc[-1]
    sp500 = macro['Close']['^GSPC'].dropna().iloc[-1]
    print(f'  taux_fed = {taux_fed:.4f} ({taux_fed*100:.2f}%)')
    print(f'  vix = {vix:.2f}')
    print(f'  sp500 = {sp500:.2f}')
except Exception as e:
    print(f'  Erreur macro: {e}')
    print('  Fallback: valeurs par defaut')
    taux_fed = 0.0425
    vix = 16.68
    sp500 = 7473.47

# PIB approximatif (valeur fixe recente)
pib = 0.025

# Indice sectoriel pour chaque entreprise
sector_etf_values = {}
for secteur, etf in sector_to_etf.items():
    try:
        d = yf.download(etf, period='5d', progress=False)
        if not d.empty:
            sector_etf_values[secteur] = d['Close'].dropna().iloc[-1].values[0]
        else:
            sector_etf_values[secteur] = sp500
    except:
        sector_etf_values[secteur] = sp500

df['indice_sectoriel'] = df['secteur'].map(sector_etf_values)
print(f'  indice_sectoriel: {df["indice_sectoriel"].notna().sum()} / {len(df)}')

df['taux_fed'] = taux_fed
df['vix'] = vix
df['sp500'] = sp500
df['pib'] = pib
print('5 features macro calculees')

# ---- 5. VERIFICATION ----
nan_count = df[[
    'marge_nette', 'cagr_ca', 'ratio_liquidite', 'log_ca', 'roa', 'age', 'effectif',
    'bfr', 'var_ca_n1_n2', 'intensite_cap', 'ratio_dette_fp', 'tresorerie_ca',
    'taux_fed', 'vix', 'sp500', 'pib', 'indice_sectoriel'
]].isna().sum().sum()
inf_count = np.isinf(df[[
    'marge_nette', 'cagr_ca', 'ratio_liquidite', 'log_ca', 'roa',
    'bfr', 'var_ca_n1_n2', 'intensite_cap', 'ratio_dette_fp', 'tresorerie_ca'
]].select_dtypes(include=[np.number])).sum().sum()
print(f'\nNaN dans les features: {nan_count}')
print(f'Inf dans les features: {inf_count}')

# Remplacer inf/NaN restants
feature_cols = [
    'marge_nette', 'cagr_ca', 'ratio_liquidite', 'log_ca', 'roa', 'age', 'effectif',
    'bfr', 'var_ca_n1_n2', 'intensite_cap', 'ratio_dette_fp', 'tresorerie_ca',
    'taux_fed', 'vix', 'sp500', 'pib', 'indice_sectoriel'
]
for col in feature_cols:
    df[col] = df[col].replace([np.inf, -np.inf], np.nan)
    if df[col].isna().sum() > 0:
        med = df[col].median()
        df[col] = df[col].fillna(med)
        print(f'  {col}: {df[col].isna().sum()} NaN remplaces par mediane {med:.4f}')

print(f'NaN restants: {df[feature_cols].isna().sum().sum()}')
print(f'Inf restants: {np.isinf(df[feature_cols]).sum().sum()}')

# ---- 6. ENCODAGE SECTEUR ----
df = pd.get_dummies(df, columns=['secteur'], prefix='sect')
print(f'One-hot encoding: {df.shape[1]} colonnes total')

# ---- 7. PREPARATION X/y ----
y = df['hausse_j90'].values
X_cols = [c for c in df.columns if c not in [
    'entreprise_id', 'hausse_j90', 'introduction_bourse', 'cours_j90',
    'ca_n3', 'ca_n2', 'ca_n1', 'benefice_n3', 'benefice_n2', 'benefice_n1',
    'dette', 'tresorerie', 'fonds_propres', 'actif_ct', 'passif_ct'
]]
X = df[X_cols].values
print(f'\nX shape: {X.shape}')
print(f'y shape: {y.shape}')
print(f'Features: {X_cols}')

# ---- 8. TRAIN/TEST SPLIT ----
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f'\nTrain: {X_train.shape[0]} | Test: {X_test.shape[0]}')
print(f'y_train: {np.bincount(y_train)} | y_test: {np.bincount(y_test)}')

# ---- 9. SCALING ----
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
print('StandardScaler applique')

# ---- 10. SAUVEGARDE ----
np.save('X_train.npy', X_train)
np.save('X_test.npy', X_test)
np.save('y_train.npy', y_train)
np.save('y_test.npy', y_test)
joblib.dump(scaler, 'scaler.pkl')
print('\nSauvegarde: X_train.npy, X_test.npy, y_train.npy, y_test.npy, scaler.pkl')
print('\n=== BINOME 2 TERMINE ===')
print(f'X_train shape: {X_train.shape}')
print(f'X_test shape: {X_test.shape}')
print(f'Fichiers prets pour Binome 3')
