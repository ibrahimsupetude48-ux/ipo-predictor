# IPO Predictor

Pr\u00e9diction de la performance boursi\u00e8re \u00e0 6 mois \u2014 Architecture compl\u00e8te de Machine Learning

## Structure du projet

```
IPO_Predictor/
  |-- 01_Collecte/           # Collecte des donn\u00e9es (scripts + donn\u00e9es brutes/finales)
  |   |-- scripts/
  |   |-- data/
  |
  |-- 02_Features/           # Feature Engineering (6 scripts)
  |   |-- scripts/
  |
  |-- 03_Modeles/            # Entra\u00eenement et comparaison de 5 mod\u00e8les ML
  |   |-- livrable/
  |
  |-- 04_Interface/          # Application desktop CustomTkinter
      |-- app.py
      |-- modele_ipo_v22.pkl
      |-- scaler_v22.pkl
      |-- tests/
```

## Performances du mod\u00e8le final (XGBoost v22)

| M\u00e9trique | Avant optimisation | Apr\u00e8s optimisation |
|---|---|---|
| Macro F1 | 0.511 | **0.675** |
| Recall Baisse | 18.5% | **63.5%** |
| Recall Hausse | 93.7% | 71.6% |
| ROC-AUC | 0.624 | **0.742** |

- Architecture : XGBoost (1000 arbres, depth=6, lr=0.05, subsample=0.8)
- 22 features : 10 financi\u00e8res + 12 one-hot secteur
- Source : Yahoo Finance (yfinance), NASDAQ + NYSE
- Interface : CustomTkinter, th\u00e8me sombre

## D\u00e9marrage

```bash
cd 04_Interface
pip install -r requirements.txt
python app.py
```

## Fonctionnalit\u00e9s

- Pr\u00e9diction HAUSSE/BAISSE \u00e0 6 mois avec probabilit\u00e9 et niveau de confiance
- Jauge semi-circulaire, fl\u00e8che temporelle, comparaison secteur
- Graphiques SHAP (Top 6 facteurs + Waterfall)
- Rapport PDF individuel (3 pages)
- Mode batch CSV avec PDF comparatif et export CSV
