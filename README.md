# Movie Sentiment Analysis (IMDb)

**Authors**: Abdelouahab Mjahdi, Youness Sahraoui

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
git clone https://github.com/abd-mjahdi/movie-sentiment-analysis.git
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

## Demo App (Streamlit)

A standalone Streamlit app ([app.py](app.py)) is included to demonstrate both trained models side by side on custom movie reviews, alongside the benchmark results and plots.

### Required Files
The demo does not require the training scripts or full dataset—only:
- `app.py` and `requirements-app.txt`
- `models/` and `preprocessing/text_cleaning.py`
- `imdb_checkpoints/bert_best.pt` and `imdb_checkpoints/lstm_best.pt` (gitignored)
- `data/vocab.json` (generated via `python -m preprocessing.prepare_data` or copied from training)
- `results/` *(optional, used for the Model Comparison & Results tab)*

### Run Locally in a Virtual Environment

1. Create and activate a virtual environment:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

*(On macOS/Linux: `source venv/bin/activate`)*

2. Install the demo dependencies:

```bash
pip install -r requirements-app.txt
```

3. Launch the app:

```bash
streamlit run app.py
```

> **Note:** On the first launch, `transformers` downloads and caches `bert-base-uncased` (~440 MB) from Hugging Face. Subsequent launches reuse the local cache and start in a few seconds.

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

## Results (IMDb Test Set, 25,000 Reviews)

| Metric | Model A (GloVe + LSTM) | Model B (BERT) |
| --- | --- | --- |
| Accuracy | 0.8692 | 0.9225 |
| Precision | 0.8696 | 0.9173 |
| Recall | 0.8686 | 0.9287 |
| F1 Score | 0.8691 | 0.9230 |
| Training Time (s) | 166.84 | 2875.88 |
| Trainable Params | 3,131,298 | 109,483,778 |

- **Takeaway**: BERT achieves +5.33% higher accuracy and +5.39% higher F1, while GloVe + LSTM trains ~17x faster with ~35x fewer parameters.
- Detailed reports and plots:
  - [results/lstm_results.md](results/lstm_results.md): Model A metrics, confusion matrix, training curves, error analysis
  - [results/bert_results.md](results/bert_results.md): Model B metrics, confusion matrix, training curves, error analysis
  - [results/comparison.md](results/comparison.md): Side-by-side comparison and bar chart ([results/model_comparison.png](results/model_comparison.png))
  - [docs/project_report.md](docs/project_report.md): Full project report and conclusion
