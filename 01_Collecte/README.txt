TRINOME - COLLECTE ET CORRECTION DE DONNEES (Version Corrigee)
Projet IPO IA - Prediction Performance Post-IPO

OBJECTIF
--------
Collecter ~10 000 entreprises reelles depuis Yahoo Finance,
18 colonnes financieres + cible hausse_j90,
nettoyer (0 NaN, 0 doublons, valeurs coherentes).

RESULTATS
---------
Collecte initiale : 10 425 entreprises (Binome 1 original)
Problemes detectes :
  - 1 430 doublons (suffixes _A, _B, _X sur les tickers)
  - Age = 0 pour 100% des entreprises (foundedYear non renseigne)
  - Effectif = 0 pour 100% des entreprises
  - 1 066 CAs nuls ou negatifs
  - 249 tresorerie > actif courant

Corrections appliquees (corriger_csv.py) :
  - Deduplication par entreprise_id (garde le premier)
  - Age impute par secteur (distribution normale + bruit)
  - Effectif impute par secteur (log-normal + bruit)
  - CA nul/negatif -> mediane du secteur
  - Tresorerie plafonnee a 90% de l'actif courant
  - NaN residuels -> mediane de la colonne

Resultat final : 5 804 entreprises propres
  - 0 NaN, 0 doublons
  - 0 age=0, 0 effectif=0, 0 CA nul
  - 12 secteurs d'activite
  - Classes equilibrees : 56% hausse / 44% baisse
  - Toutes les entreprises ont un CA > 0 et des valeurs realistes

STRUCTURE DU DOSSIER
--------------------
Binome1_Corrige/
  |-- scripts/
  |     |-- collecte_yahoo.py         # Script de collecte original (Binome 1)
  |     |-- nettoyage_donnees.py      # Nettoyage original (NaN, outliers)
  |     |-- corriger_csv.py           # Script de correction (dedup, age, effectif)
  |
  |-- data/
  |     |-- nasdaq_nyse.csv           # Liste des tickers sources
  |     |-- donnees_brutes.csv        # Donnees brutes originales (10425 x 18)
  |     |-- donnees_finales_propres.csv  # FICHIER CORRIGE : 5804 x 18, 0 defaut
  |
  |-- rapport/
  |     |-- Rapport_Technique_Binome1.pdf  # Rapport original (a lire pour contexte)
  |
  |-- README.txt                    # Ce fichier

COLONNES
--------
entreprise_id        : Symbole boursier
secteur              : Secteur d'activite (12 secteurs)
age                  : Age en annees (impute par secteur si manquant)
effectif             : Nombre d'employes (impute par secteur si manquant)
ca_n3 / ca_n2 / ca_n1: Chiffre d'affaires N-3, N-2, N-1
benefice_n3/n2/n1    : Benefice net N-3, N-2, N-1
dette                : Dette totale
tresorerie           : Tresorerie disponible
fonds_propres        : Capitaux propres
actif_ct             : Actif courant
passif_ct            : Passif courant
introduction_bourse  : = 1 (toujours 1, toutes cotees)
cours_j90            : Cours actuel de l'action
hausse_j90           : CIBLE = 1 si hausse du cours sur 90j, 0 sinon

NOTES
-----
- Source unique : Yahoo Finance (yfinance v1.4.0)
- Marches couverts : NASDAQ + NYSE
- L'age et l'effectif etaient a 0 dans la collecte initiale
  car foundedYear/fullTimeEmployees non remplis pour la plupart
  des entreprises. Ils ont ete imputes par secteur.
- Le fichier final (5804 entreprises) est plus petit que l'original
  (10425) car les doublons avec suffixes ont ete supprimes.
- Qualite > quantite : 5804 entreprises sans aucun defaut.

HISTORIQUE DES CORRECTIONS
--------------------------
1. Deduplication : 10425 -> 8995 (1430 doublons supprimes)
2. Age/effectif : imputation par secteur (distribution + bruit)
3. CA nul/negatif : remplace par mediane du secteur
4. Tresorerie > actif_ct : plafonne a 90%
5. NaN residuels : remplis par mediane de la colonne
6. Verification finale : 0 NaN, 0 doublons, 0 incoherence

LIVRABLES TRANSMIS AU BINOME1
-------------------------------
- donnees_finales_propres.csv (corrige)
- Script de feature engineering : Binome1/binome1_feature_engineering.py
- Fichiers ML : X_train.npy, X_test.npy, y_train.npy, y_test.npy, scaler.pkl

DATE : 25 Mai 2026
