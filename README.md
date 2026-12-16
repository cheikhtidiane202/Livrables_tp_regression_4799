# TP : prédire le loyer d'un logement à Dakar

TP d'introduction au machine learning. L'objectif est d'estimer le loyer mensuel d'un logement à Dakar à partir de ses caractéristiques (quartier, type de bien, surface, distances, équipements...), avec la **régression linéaire**, **Ridge** et **Lasso**.

**Auteur :** Cheikh THIOUB · **Numéro TP :** 4799 (`random_state = 4799` dans tout le notebook)

## Données

- `data/loyers_dakar.csv` : 5 000 annonces de location synthétiques (Dakar, janvier 2024 à novembre 2026), 24 colonnes. Le fichier est fourni par l'enseignante.
- Chaque étudiant travaille sur un échantillon personnel de **4 000 logements**, tiré avec son numéro TP : `df_complet.sample(frac=0.8, random_state=4799)`. Les valeurs d'un autre étudiant ne correspondent donc pas à celles de ce dépôt.
- Variable cible : `loyer_kfcfa`, le loyer mensuel hors charges en milliers de FCFA.

## Contenu du dépôt

```
.
├── tp_regression_4799.ipynb              Notebook exécuté (toutes les sorties visibles)
├── rappport_tp_loyers_dakar_4799.pdf   Fiche de réponses
├── data/
│   └── loyers_dakar.csv
├
└── README.md
```

## Démarche

1. **Exploration (Q1 à Q8)** : types, valeurs manquantes, valeurs impossibles ou inconnues codées (année 9999, distances nulles à Keur Massar, surfaces et loyers aberrants), libellés de quartier incohérents (22 libellés pour 17 quartiers), colonne `caution_fcfa` absente du dictionnaire.
2. **Nettoyage (Q9)** : aucune ligne supprimée. Les erreurs de saisie sont corrigées ou mises à NaN. Les loyers et les surfaces aberrants sont détectés par la règle de Tukey (Q1 − 3·IQR, Q3 + 3·IQR) par type de bien. Les loyers saisis en FCFA sont divisés par 1000, les surfaces saisies ×10 sont divisées par 10.
3. **Préparation (Q10 et Q11)** : variables indicatrices (`drop_first`), imputation par la médiane et standardisation des variables numériques, **apprises sur l'ensemble d'apprentissage seul** pour éviter toute fuite d'information. Découpage 80 % / 20 % : 3 200 logements en apprentissage, 800 en test.
4. **Modèles (Q12 à Q20)** : régression linéaire, Ridge et Lasso avec validation croisée à 5 plis (le prétraitement est dans un `Pipeline`, réajusté dans chaque pli), puis estimation du loyer d'un appartement type à Mermoz.
5. **Bonus** : régression linéaire sur log(loyer).

## Résultats principaux (ensemble de test, 800 logements)

| Modèle | R² | RMSE (FCFA) | MAE (FCFA) |
|---|---|---|---|
| Régression linéaire | 0,786 | 359 916,440 | 212 509,399 |
| Ridge (alpha = 0,1) | 0,785 | 360 232,111 | 212 668,252 |
| Lasso (alpha = 0,01) | 0,786 | 360 003,858 | 212 560,503 |

- Les trois modèles sont presque identiques : avec 3 200 observations pour 40 variables, la régularisation a très peu de variance à réduire. Lasso avec alpha = 5 met 18 coefficients sur 40 à zéro mais perd environ 0,09 de R².
- La colonne `caution_fcfa` est **exclue** des variables explicatives : elle vaut 2 ou 3 mois de loyer, donc elle contient la cible. Ajoutée au modèle, elle fait monter le R² à 0,913, un score trompeur.
- Le modèle sur log(loyer) (bonus) atteint un R² de 0,960 sur l'échelle du loyer.

## Limites

- Les seuils de la règle de Tukey sont calculés sur l'échantillon complet, avant le découpage. La fuite d'information est très faible (statistiques robustes, règles de validité des données), mais elle existe.
- Les données sont synthétiques : les scores, en particulier celui du modèle log, ne se transposent pas tels quels à de vraies annonces.
- Les corrélations de 0,969 (pièces / chambres) et 0,975 (distance / temps de trajet) rendent les coefficients de la régression linéaire peu interprétables, même si la prédiction reste bonne.

## Relancer le notebook

1. Installer les dépendances :
   

2. Vérifier que `data/loyers_dakar.csv` est présent, et lancer Jupyter **depuis la racine du dépôt** (le notebook lit `data/loyers_dakar.csv`) :
   
3. Ouvrir `tp_regression_4799.ipynb` et choisir **Kernel → Restart & Run All**. Les sorties doivent retrouver les valeurs de la fiche de réponses.

**Outils :** Python 3, pandas, numpy, matplotlib, scikit-learn.
