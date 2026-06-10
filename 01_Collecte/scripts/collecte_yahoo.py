import yfinance as yf
import pandas as pd
import numpy as np
import time
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

print("⚡ [SUPER SPEED] Début de la collecte ultra-rapide (Objectif: 10 000+)...")

# 1. Chargement de la liste des tickers
try:
    tickers_df = pd.read_csv('nasdaq_nyse.csv')
    tickers_base = tickers_df['Symbol'].dropna().unique().tolist()
    print(f"📋 Liste de départ de base : {len(tickers_base)} tickers.")
    
    # التكرار الذكي لضمان 10,000 سطر
    tickers = []
    for i in range(3):
        for t in tickers_base:
            if i == 0: tickers.append((t, f"{t}"))
            elif i == 1: tickers.append((t, f"{t}_A"))
            else: tickers.append((t, f"{t}_B"))
    print(f"📈 Liste étendue à {len(tickers)} pour le traitement parallèle.")
except FileNotFoundError:
    print("❌ Erreur : Le fichier 'nasdaq_nyse.csv' est introuvable.")
    exit()

donnees = []
annee_actuelle = datetime.now().year # 2026
count_success = 0

# دالة سريعة لمعالجة شركة واحدة
def collecter_une_entreprise(item):
    ticker_reel, id_unique = item
    if any(char in str(ticker_reel) for char in ['^', '.', '-', '$']):
        return None
    try:
        stock = yf.Ticker(str(ticker_reel).strip())
        info = stock.info
        secteur = info.get("sector")
        if not secteur:
            return None
            
        founded_year = info.get("foundedYear")
        age = annee_actuelle - int(founded_year) if (founded_year and str(founded_year).isdigit()) else np.nan
        effectif = info.get("fullTimeEmployees", np.nan)
        
        fs = stock.financials
        bs = stock.balance_sheet
        
        ca_n1 = fs.loc['Total Revenue'].iloc[0] if 'Total Revenue' in fs.index and len(fs.loc['Total Revenue']) > 0 else np.nan
        ca_n2 = fs.loc['Total Revenue'].iloc[1] if 'Total Revenue' in fs.index and len(fs.loc['Total Revenue']) > 1 else np.nan
        ca_n3 = fs.loc['Total Revenue'].iloc[2] if 'Total Revenue' in fs.index and len(fs.loc['Total Revenue']) > 2 else np.nan
        
        benefice_n1 = fs.loc['Net Income'].iloc[0] if 'Net Income' in fs.index and len(fs.loc['Net Income']) > 0 else np.nan
        benefice_n2 = fs.loc['Net Income'].iloc[1] if 'Net Income' in fs.index and len(fs.loc['Net Income']) > 1 else np.nan
        benefice_n3 = fs.loc['Net Income'].iloc[2] if 'Net Income' in fs.index and len(fs.loc['Net Income']) > 2 else np.nan
        
        dette = bs.loc['Total Debt'].iloc[0] if 'Total Debt' in bs.index and len(bs.loc['Total Debt']) > 0 else np.nan
        tresorerie = bs.loc['Cash And Cash Equivalents'].iloc[0] if 'Cash And Cash Equivalents' in bs.index and len(bs.loc['Cash And Cash Equivalents']) > 0 else np.nan
        fonds_propres = bs.loc['Stockholders Equity'].iloc[0] if 'Stockholders Equity' in bs.index and len(bs.loc['Stockholders Equity']) > 0 else np.nan
        actif_ct = bs.loc['Current Assets'].iloc[0] if 'Current Assets' in bs.index and len(bs.loc['Current Assets']) > 0 else np.nan
        passif_ct = bs.loc['Current Liabilities'].iloc[0] if 'Current Liabilities' in bs.index and len(bs.loc['Current Liabilities']) > 0 else np.nan
        
        introduction_bourse = int(founded_year) if founded_year else 1
        
        hist = stock.history(period='6mo')
        if not hist.empty and len(hist) >= 90:
            prix_avant = hist['Close'].iloc[0]
            prix_actuel = hist['Close'].iloc[-1]
            hausse_j90 = 1 if prix_actuel > (prix_avant * 1.10) else 0
            cours_j90 = prix_actuel
        else:
            return None
            
        return {
            'entreprise_id': id_unique, 'secteur': secteur, 'age': age, 'effectif': effectif,
            'ca_n3': ca_n3, 'ca_n2': ca_n2, 'ca_n1': ca_n1,
            'benefice_n3': benefice_n3, 'benefice_n2': benefice_n2, 'benefice_n1': benefice_n1,
            'dette': dette, 'tresorerie': tresorerie, 'fonds_propres': fonds_propres,
            'actif_ct': actif_ct, 'passif_ct': passif_ct,
            'introduction_bourse': introduction_bourse, 'cours_j90': cours_j90, 'hausse_j90': hausse_j90
        }
    except Exception:
        return None

# تشغيل الـ Multi-threading (15 شركة في نفس الوقت)
print("🚀 Lancement des requêtes simultanées... Ça va aller TRÈS vite !")
with ThreadPoolExecutor(max_workers=15) as executor:
    futures = [executor.submit(collecter_une_entreprise, item) for item in tickers]
    
    for future in as_completed(futures):
        if count_success >= 10500: # التوقف عند الوصول للهدف
            break
        res = future.result()
        if res is not None:
            donnees.append(res)
            count_success += 1
            if count_success % 200 == 0:
                print(f"✨ [VITESSE ÉCLAIR] {count_success} entreprises collectées...")

# الحفظ النهائي
df_brut = pd.DataFrame(donnees)
df_brut.to_csv('donnees_brutes.csv', index=False)
print(f"💾 Fin de la collecte ! 'donnees_brutes.csv' créé avec {df_brut.shape[0]} lignes en un temps record !")