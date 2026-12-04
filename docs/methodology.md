# Méthodologie

## Problème et objectif
Classer automatiquement des critiques de films (IMDb) en sentiment positif (`1`) ou négatif (`0`), et comparer une approche récurrente classique (GloVe + LSTM) à un modèle Transformer pré-entraîné (BERT) sur les mêmes données et métriques.

## Modèle A : GloVe + LSTM (`models/glove_lstm.py`)
- **Embeddings**: `glove.6B.100d` alignés sur le vocabulaire du train (initialisation normale `N(0, 0.1)` pour les mots hors vocabulaire, vecteurs nuls pour `<pad>`), affinés pendant l'entraînement (`freeze_embeddings = False`).
- **Architecture**: Dropout (`0.5`) -> BiLSTM à 2 couches (`hidden_dim = 128`, `dropout = 0.5`, séquences packées pour ignorer le padding) -> concaténation des derniers états cachés avant/arrière -> Dropout (`0.5`) -> couche linéaire (2 classes).
- **Hyperparamètres**: Adam (`lr = 1e-3`), `batch_size = 64`, `epochs = 10`, `CrossEntropyLoss`, gradient clipping (`1.0`).

## Modèle B : BERT (`models/bert_classifier.py`)
- **Architecture**: `AutoModelForSequenceClassification` basé sur `bert-base-uncased` (2 classes).
- **Hyperparamètres**: AdamW (`lr = 2e-5`, `weight_decay = 0.01`), scheduler linéaire avec warmup (`warmup_ratio = 0.1`), `batch_size = 16`, `epochs = 3`, `CrossEntropyLoss`, gradient clipping (`1.0`).

## Protocole d'évaluation (`evaluation/`)
- Sélection du meilleur checkpoint sur la validation (`val_acc`).
- Évaluation finale sur le même jeu de test (25,000 critiques):
  - Accuracy, Précision, Rappel, F1-score, Matrice de confusion 2x2.
  - Temps d'entraînement total en secondes et nombre de paramètres entraînables.
  - Analyse des erreurs sur les prédictions les plus confiantes mais incorrectes.
