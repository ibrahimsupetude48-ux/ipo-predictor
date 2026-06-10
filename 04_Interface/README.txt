==============================================
MONOME - INTERFACE DESKTOP & RAPPORTS PDF
Prediction de performance boursiere a 6 mois
==============================================

FICHIERS
--------
app.py                 -> Application desktop (CustomTkinter, 1954 lignes)
modele_ipo_v22.pkl     -> XGBoost optimise (22 features, 1000 arbres)
scaler_v22.pkl         -> StandardScaler (22 features)
tests/                 -> 5 fichiers CSV de test pour le mode batch

FONCTIONNALITES
---------------
- 9 champs financiers + menu deroulant secteur (12 secteurs)
- Prediction HAUSSE/BAISSE a 6 mois avec probabilite
- Niveau de confiance (Tres incertain / Faible / Moyen / Eleve)
- Jauge de probabilite semi-circulaire (0-100% avec aiguille)
- Fleche temporelle Aujourd'hui -> 6 mois
- Comparaison entreprise vs secteur (ecarts relatifs %)
- Graphique SHAP (top 6 facteurs influencant la prediction)
- Waterfall SHAP (construction de la prediction pas a pas)
- Generation de rapport PDF individuel (2 pages)
- Mode BATCH : import CSV multi-entreprises
   - Barre de progression
   - Rapport PDF comparatif (graphiques, stats, profils individuels)
   - Tableau de bord des resultats
   - Export CSV des predictions
- Theme sombre integre (palette bleu nuit)

LES 22 FEATURES (ordre du scaler)
---------------------------------
10 financieres :
  0  Marge nette             (%)
  1  Croissance CA (CAGR)    (%)
  2  Ratio liquidite         (x)
  3  Log(CA)                 (log)
  4  ROA                     (%)
  5  BFR                     (M)
  6  Var CA N-1/N-2          (%)
  7  Ratio Dette/FP          (x)
  8  Tresorerie/CA           (x)
  9  Indice sectoriel        (cours ETF)

12 one-hot secteur (Basic Materials, Communication Services,
   Consumer Cyclical, Consumer Defensive, Energy,
   Financial Services, Healthcare, Industrials, Real Estate,
   Technology, Unknown, Utilities)

Note : Age et Effectif supprimees (donnees synthetiques, importance nulle)

PERFORMANCES
------------
Macro F1 : 0.675   |   Recall Baisse : 63.5%   |   ROC-AUC : 0.742
(Ancien modele : Macro F1=0.511, Recall Baisse=18.5%)

LANGEMENT
---------
python app.py

DEPENDANCES
-----------
pip install customtkinter numpy scikit-learn shap matplotlib joblib reportlab
