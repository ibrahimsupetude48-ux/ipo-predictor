# IPO Predictor

Prédiction de la performance boursière à 6 mois - Architecture complète de Machine Learning

## Structure du projet


IPO_Predictor/
  |-- 01_Collecte/           # Collecte des données : scripts, données brutes et données finales
  |   |-- scripts/
  |   |-- data/
  |
  |-- 02_Features/           # Feature Engineering
  |   |-- scripts/
  |
  |-- 03_Modeles/            # Entraînement et comparaison des modèles Machine Learning
  |   |-- livrable/
  |
  |-- 04_Interface/          # Application desktop avec CustomTkinter
      |-- app.py
      |-- modele_ipo_v22.pkl
      |-- scaler_v22.pkl
      |-- tests/


## Performances du modèle final

Le modèle final utilisé est basé sur **XGBoost v22**.

| Métrique      | Avant optimisation | Après optimisation |
| ------------- | -----------------: | -----------------: |
| Macro F1      |              0.511 |          **0.675** |
| Recall Baisse |              18.5% |          **63.5%** |
| Recall Hausse |              93.7% |              71.6% |
| ROC-AUC       |              0.624 |          **0.742** |

## Détails techniques

* Architecture : XGBoost avec 1000 arbres, profondeur maximale de 6, learning rate de 0.05 et subsample de 0.8
* Nombre de variables : 22 features, dont 10 financières et 12 variables one-hot pour le secteur
* Source des données : Yahoo Finance avec la bibliothèque `yfinance`, NASDAQ et NYSE
* Interface graphique : CustomTkinter avec thème sombre

## Démarrage du projet

Pour lancer l'application, exécuter les commandes suivantes :

```bash
cd 04_Interface
pip install -r requirements.txt
python app.py
```

## Fonctionnalités principales

* Prédiction de la tendance **HAUSSE** ou **BAISSE** à 6 mois
* Affichage de la probabilité et du niveau de confiance
* Jauge semi-circulaire pour visualiser le résultat
* Flèche temporelle pour représenter l’évolution prévue
* Comparaison avec le secteur de l’entreprise
* Graphiques SHAP : Top 6 des facteurs importants et waterfall
* Génération d’un rapport PDF individuel en 3 pages
* Mode batch CSV avec génération d’un PDF comparatif et export CSV

## Objectif du projet

Ce projet a pour objectif d’analyser les données financières d’entreprises cotées afin de prédire leur performance boursière future sur une période de 6 mois. Il combine la collecte de données, le traitement des variables, l’entraînement de modèles de Machine Learning et une interface graphique permettant d’utiliser le modèle de manière simple.

## Licence

Ce projet est distribué sous licence MIT.
