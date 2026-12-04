# Rapport de Projet : Analyse de Sentiments sur IMDb

## 1. Problème et objectif
L'objectif est de prédire la polarité (positive ou négative) de critiques de films issues d'IMDb et de comparer deux architectures PyTorch : GloVe + BiLSTM (Modèle A) et BERT fine-tuné (Modèle B).

## 2. Dataset et prétraitement
Voir [dataset.md](dataset.md). Les deux modèles partagent exactement le même découpage stratifié (`20k / 5k / 25k`, `seed = 42`) et la même longueur maximale (`256` tokens).

## 3. Modèles et hyperparamètres
Voir [methodology.md](methodology.md).

## 4. Résultats et comparaison
Les métriques, matrices de confusion, courbes d'entraînement et analyses d'erreurs sont générées automatiquement après exécution sur Google Colab GPU dans `results/`:
- Modèle A : `results/lstm_results.md`
- Modèle B : `results/bert_results.md`
- Comparaison globale : `results/comparison.md`

## 5. Conclusion
À compléter après exécution sur Google Colab avec les résultats observés (compromis entre score F1/accuracy et temps d'entraînement).
