# Dataset: IMDb Movie Reviews

## Source
- Loaded via Hugging Face `datasets` (`load_dataset("stanfordnlp/imdb")`).
- Task: Binary sentiment classification (`0` = negative, `1` = positive).

## Taille et répartition des classes
- Total: 50,000 critiques (25,000 train officiels, 25,000 test officiels), parfaitement équilibrées (50% positives, 50% négatives).
- Découpage fixe (`seed = 42`, stratifié via `train_test_split`):
  - **Train**: 20,000 critiques (10,000 négatives, 10,000 positives)
  - **Validation**: 5,000 critiques (2,500 négatives, 2,500 positives)
  - **Test**: 25,000 critiques (12,500 négatives, 12,500 positives)

## Prétraitement
- **Commun**: Suppression des balises HTML (`<br />` etc.) et normalisation des espaces (`clean_text_basic`). Longueur maximale fixée à `256` tokens.
- **Modèle A (GloVe + LSTM)**: Passage en minuscules, suppression de la ponctuation (`clean_text_lstm`), tokenisation par espace, vocabulaire construit uniquement sur le train (max 25,000 mots, fréquence minimale `2`, tokens spéciaux `<pad>` et `<unk>`).
- **Modèle B (BERT)**: Tokenisation WordPiece via `AutoTokenizer.from_pretrained("bert-base-uncased")` avec troncature et padding à `256` tokens.
