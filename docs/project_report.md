# Rapport de Projet : Analyse de Sentiments sur IMDb

## 1. Problème et objectif
L'objectif est de prédire la polarité (positive ou négative) de critiques de films issues d'IMDb et de comparer deux architectures PyTorch : GloVe + BiLSTM (Modèle A) et BERT fine-tuné (Modèle B).

## 2. Dataset et prétraitement
Voir [dataset.md](dataset.md). Les deux modèles partagent exactement le même découpage stratifié (`20k / 5k / 25k`, `seed = 42`) et la même longueur maximale (`256` tokens).

## 3. Modèles et hyperparamètres
Voir [methodology.md](methodology.md).

## 4. Résultats et comparaison

| Métrique | GloVe + LSTM | BERT (`bert-base-uncased`) |
| --- | --- | --- |
| Accuracy | 0.8692 | 0.9225 |
| Précision | 0.8696 | 0.9173 |
| Rappel | 0.8686 | 0.9287 |
| F1-score | 0.8691 | 0.9230 |
| Temps d'entraînement (s) | 166.84 | 2875.88 |
| Paramètres entraînables | 3,131,298 | 109,483,778 |

- **Matrice de confusion (GloVe + LSTM)** : TN = 10,872, FP = 1,628, FN = 1,642, TP = 10,858 (3,270 erreurs au total).
- **Matrice de confusion (BERT)** : TN = 11,454, FP = 1,046, FN = 891, TP = 11,609 (1,937 erreurs au total, soit environ 41% d'erreurs en moins).
- Détails complets et graphiques : [lstm_results.md](../results/lstm_results.md), [bert_results.md](../results/bert_results.md), [comparison.md](../results/comparison.md).

## 5. Analyse des erreurs
- **GloVe + LSTM** : Les erreurs les plus confiantes sont majoritairement des faux positifs liés au sarcasme (ex. *« Masterpiece... 10/10... don't miss this instant classic »* pour un film mal noté), à des citations de critiques positives suivies d'un avis négatif, ou à un début descriptif positif avant le retournement.
- **BERT** : Les erreurs les plus confiantes sont des faux négatifs sur des critiques au ton ambigu ou « nanar » (vocabulaire très négatif comme *« junk »* ou *« utter filth »* pour un film finalement recommandé), ainsi que sur des critiques longues où la conclusion positive dépasse la limite de 256 tokens.

## 6. Conclusion
- **Meilleure performance** : BERT (`bert-base-uncased`) surpasse nettement GloVe + LSTM sur toutes les métriques (+5.33 points d'accuracy et +5.39 points de F1), grâce à ses représentations contextuelles pré-entraînées capables de mieux gérer la syntaxe et les nuances.
- **Compromis coût / performance** : GloVe + LSTM reste environ 17 fois plus rapide à entraîner (166.84 s contre 2875.88 s sur GPU T4) avec environ 35 fois moins de paramètres.
- **Choix final** : Retenir **BERT** si la priorité est la précision maximale, et **GloVe + LSTM** si les ressources de calcul ou la latence d'entraînement sont contraintes.
