# Movie Sentiment Analysis (IMDb)

Binary sentiment classification (positive vs negative) on IMDb movie reviews, comparing two PyTorch approaches:

- **Model A**: Pre-trained GloVe embeddings + Bidirectional LSTM
- **Model B**: Fine-tuned BERT (`bert-base-uncased`)

## Project Structure

```text
.
├── preprocessing/   # IMDb loading, fixed split, text cleaning, PyTorch datasets
├── models/          # GloVe + LSTM and BERT architectures and configs
├── training/        # Shared trainer, CLI scripts for LSTM, BERT, and comparison
├── evaluation/      # Metrics, confusion matrix, plots, error analysis
├── results/         # Generated metrics, plots, and markdown reports
├── docs/            # Dataset, methodology, and project report notes
└── requirements.txt
```

## Dataset

- **Source**: IMDb (`datasets.load_dataset("stanfordnlp/imdb")`), 50,000 balanced reviews (50% positive, 50% negative)
- **Fixed split (`seed=42`)**: 20,000 train / 5,000 validation (stratified) / 25,000 official test
- **Max sequence length**: 256 tokens for both models

## Quick Start (Google Colab GPU)

### Option 1: Open the Colab Notebook (Recommended)

Open [movie-sentiment-analysis.ipynb](movie-sentiment-analysis.ipynb) directly in Google Colab (select `Runtime -> Change runtime type -> T4 GPU`) and run all cells:

- Direct link: `https://colab.research.google.com/github/abd-mjahdi/movie-sentiment-analysis/blob/main/movie-sentiment-analysis.ipynb`
- Or in Colab: `File -> Upload notebook` and select `movie-sentiment-analysis.ipynb`.

### Option 2: Run Commands Manually

1. Clone the repository and install dependencies:

```bash
git clone <your-repo-url>
cd movie-sentiment-analysis
pip install -r requirements.txt
```

2. Prepare the fixed split and vocabulary (optional, also runs automatically during training):

```bash
python -m preprocessing.prepare_data
```

3. Train and evaluate Model A (GloVe + LSTM):

```bash
python -m training.train_lstm
```

4. Train and evaluate Model B (BERT):

```bash
python -m training.train_bert
```

5. Generate the side-by-side comparison report:

```bash
python -m training.compare_models
```

## Hyperparameters

| Parameter | Model A (GloVe + LSTM) | Model B (BERT) |
| --- | --- | --- |
| Backbone / Embeddings | `glove.6B.100d` | `bert-base-uncased` |
| Architecture | 2-layer BiLSTM (`hidden=128`, `dropout=0.5`) | `AutoModelForSequenceClassification` |
| Max length | 256 | 256 |
| Batch size | 64 | 16 |
| Optimizer | Adam (`lr=1e-3`) | AdamW (`lr=2e-5`, `weight_decay=0.01`) |
| Epochs | 10 | 3 (linear warmup `0.1`) |
| Seed | 42 | 42 |

## Results

After running the training scripts on Colab, check the generated outputs in `results/`:

- [results/lstm_results.md](results/lstm_results.md): Model A metrics, confusion matrix, training curves, error analysis
- [results/bert_results.md](results/bert_results.md): Model B metrics, confusion matrix, training curves, error analysis
- [results/comparison.md](results/comparison.md): Side-by-side comparison table and bar chart (`results/model_comparison.png`)
