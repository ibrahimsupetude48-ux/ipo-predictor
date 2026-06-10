import yfinance as yf
import pandas as pd
import numpy as np
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

print('=== COLLECTE COMPLEMENTAIRE - 1300+ NOUVELLES ENTREPRISES ===\n')

# 1. Charger les entreprises deja collectees
existantes = pd.read_csv(r'C:\Users\ibrah\Desktop\Binome2\donnees_finales_propres.csv')
tickers_existants = set(existantes['entreprise_id'].tolist())
print(f'Deja collectees: {len(tickers_existants)} entreprises uniques')

# 2. Charger la liste complete des tickers
tickers_df = pd.read_csv(r'C:\Users\ibrah\Desktop\Binome1\data\nasdaq_nyse.csv')
tickers_dispo = tickers_df['Symbol'].dropna().unique().tolist()
print(f'Tickers disponibles: {len(tickers_dispo)}')

# 3. Filtrer ceux pas encore collectes
tickers_a_collecter = [t for t in tickers_dispo if t not in tickers_existants]
print(f'Nouveaux tickers a collecter: {len(tickers_a_collecter)}')
# On prend les 2000 premiers pour etre sur d'atteindre ~1300 reussis
tickers_cible = tickers_a_collecter[:2000]

# 4. Fonction de collecte (sans suffixe, sans triplement)
def collecter(ticker):
    try:
        stock = yf.Ticker(str(ticker).strip())
        info = stock.info
        secteur = info.get('sector')
        if not secteur:
            return None
        
        founded_year = info.get('foundedYear')
        annee = datetime.now().year
        age = annee - int(founded_year) if (founded_year and str(founded_year).isdigit()) else np.nan
        effectif = info.get('fullTimeEmployees', np.nan)
        
        fs = stock.financials
        bs = stock.balance_sheet
        
        def get_fs(key, idx):
            if key in fs.index and len(fs.loc[key]) > idx:
                return fs.loc[key].iloc[idx]
            return np.nan
        
        def get_bs(key):
            if key in bs.index and len(bs.loc[key]) > 0:
                return bs.loc[key].iloc[0]
            return np.nan
        
        ca_n1, ca_n2, ca_n3 = get_fs('Total Revenue', 0), get_fs('Total Revenue', 1), get_fs('Total Revenue', 2)
        ben_n1, ben_n2, ben_n3 = get_fs('Net Income', 0), get_fs('Net Income', 1), get_fs('Net Income', 2)
        
        if pd.isna(ca_n1):
            return None
        
        hist = stock.history(period='6mo')
        if hist.empty or len(hist) < 90:
            return None
        
        prix_avant = hist['Close'].iloc[0]
        prix_actuel = hist['Close'].iloc[-1]
        hausse = 1 if prix_actuel > prix_avant else 0
        
        return {
            'entreprise_id': str(ticker).strip(),
            'secteur': secteur,
            'age': age,
            'effectif': effectif,
            'ca_n3': ca_n3, 'ca_n2': ca_n2, 'ca_n1': ca_n1,
            'benefice_n3': ben_n3, 'benefice_n2': ben_n2, 'benefice_n1': ben_n1,
            'dette': get_bs('Total Debt'),
            'tresorerie': get_bs('Cash And Cash Equivalents'),
            'fonds_propres': get_bs('Stockholders Equity'),
            'actif_ct': get_bs('Current Assets'),
            'passif_ct': get_bs('Current Liabilities'),
            'introduction_bourse': 1,
            'cours_j90': prix_actuel,
            'hausse_j90': hausse
        }
    except:
        return None

# 5. Collecte parallele
nouveaux = []
count = 0
print(f'Collecte de {len(tickers_cible)} nouveaux tickers...')

with ThreadPoolExecutor(max_workers=8) as executor:
    futures = {executor.submit(collecter, t): t for t in tickers_cible}
    for future in as_completed(futures):
        res = future.result()
        if res is not None:
            nouveaux.append(res)
            count += 1
            if count % 200 == 0:
                print(f'  {count} nouvelles entreprises collectees...')
        if count >= 1500:
            break

print(f'\nNouvelles entreprises collectees: {count}')

# 6. Fusionner avec les existantes
df_nouv = pd.DataFrame(nouveaux)
df_final = pd.concat([existantes, df_nouv], ignore_index=True)
print(f'\nTotal apres fusion: {df_final.shape[0]} entreprises')

# 7. Verifier doublons eventuels
df_final = df_final.drop_duplicates(subset=['entreprise_id'], keep='first')
print(f'Apres deduplication securite: {df_final.shape[0]} entreprises')

# 8. Nettoyage minimal
# - secteur Unknown
df_final['secteur'] = df_final['secteur'].fillna('Unknown')
# - NaN numeriques -> mediane
cols_num = df_final.select_dtypes(include=[np.number]).columns
for col in cols_num:
    if col not in ['introduction_bourse', 'hausse_j90']:
        m = df_final[col].median()
        df_final[col] = df_final[col].fillna(m if not pd.isna(m) else 0)
# - CA nul/négatif
for col in ['ca_n1', 'ca_n2', 'ca_n3']:
    med = df_final[col].median()
    df_final[col] = df_final[col].replace(0, med)
    df_final[col] = df_final[col].abs()
# - tresorerie > actif_ct
mask = df_final['tresorerie'] > df_final['actif_ct']
df_final.loc[mask, 'tresorerie'] = df_final.loc[mask, 'actif_ct'] * 0.9

print(f'NaN restants: {df_final.isna().sum().sum()}')
dup_count = df_final.duplicated(subset=['entreprise_id']).sum()
print(f'Doublons: {dup_count}')
age_zero = (df_final['age']==0).sum()
ca_zero = (df_final['ca_n1']==0).sum()
h_dist = df_final['hausse_j90'].value_counts().to_dict()
print(f'age=0: {age_zero}')
print(f'ca_n1=0: {ca_zero}')
print(f'hausse_j90: {h_dist}')

# 9. Sauvegarder
df_final.to_csv(r'C:\Users\ibrah\Desktop\Binome2\donnees_finales_propres.csv', index=False)
print(f'\nSauvegarde: Binome2/donnees_finales_propres.csv ({df_final.shape[0]} entreprises)')
print('TERMINE')
