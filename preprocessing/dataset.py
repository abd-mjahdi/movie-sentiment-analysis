from collections import Counter
import json
from pathlib import Path

from datasets import load_dataset
import pandas as pd
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import Dataset

from preprocessing.text_cleaning import clean_text_basic, tokenize_lstm

SEED = 42
MAX_LENGTH = 256
PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"


def load_and_split_imdb(
    seed: int = SEED,
    data_dir: str = "data",
    force: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load IMDb and create a fixed 20k/5k/25k train/val/test split."""
    out_dir = Path(data_dir)
    train_path = out_dir / "train.csv"
    val_path = out_dir / "val.csv"
    test_path = out_dir / "test.csv"

    if not force and train_path.exists() and val_path.exists() and test_path.exists():
        return (
            pd.read_csv(train_path),
            pd.read_csv(val_path),
            pd.read_csv(test_path),
        )

    dataset = load_dataset("stanfordnlp/imdb")
    full_train_df = pd.DataFrame(dataset["train"])[["text", "label"]]
    test_df = pd.DataFrame(dataset["test"])[["text", "label"]]

    train_df, val_df = train_test_split(
        full_train_df,
        test_size=0.2,
        random_state=seed,
        stratify=full_train_df["label"],
    )

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)

    return train_df, val_df, test_df


def build_vocab(
    texts: list[str],
    max_vocab_size: int = 25000,
    min_freq: int = 2,
) -> dict[str, int]:
    """Build word-to-index mapping from training texts."""
    counter: Counter[str] = Counter()
    for text in texts:
        counter.update(tokenize_lstm(text))

    vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    for word, freq in counter.most_common():
        if freq < min_freq:
            break
        if len(vocab) >= max_vocab_size:
            break
        vocab[word] = len(vocab)
    return vocab


def save_vocab(vocab: dict[str, int], path: str = "data/vocab.json") -> None:
    """Save vocabulary mapping to JSON."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(vocab, f)


def load_vocab(path: str = "data/vocab.json") -> dict[str, int]:
    """Load vocabulary mapping from JSON."""
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def encode_lstm(
    text: str,
    vocab: dict[str, int],
    max_length: int = MAX_LENGTH,
) -> list[int]:
    """Tokenize, map to vocabulary IDs, and pad/truncate to max_length."""
    unk_id = vocab[UNK_TOKEN]
    pad_id = vocab[PAD_TOKEN]
    tokens = tokenize_lstm(text)[:max_length]
    ids = [vocab.get(tok, unk_id) for tok in tokens]
    if len(ids) < max_length:
        ids.extend([pad_id] * (max_length - len(ids)))
    return ids


class IMDbLSTMDataset(Dataset):
    """PyTorch Dataset for GloVe + LSTM model."""

    def __init__(
        self,
        texts: list[str],
        labels: list[int],
        vocab: dict[str, int],
        max_length: int = MAX_LENGTH,
    ) -> None:
        self.encoded = [encode_lstm(t, vocab, max_length) for t in texts]
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.tensor(self.encoded[idx], dtype=torch.long),
            torch.tensor(self.labels[idx], dtype=torch.long),
        )


class IMDbBERTDataset(Dataset):
    """PyTorch Dataset for BERT fine-tuning."""

    def __init__(
        self,
        texts: list[str],
        labels: list[int],
        tokenizer,
        max_length: int = MAX_LENGTH,
    ) -> None:
        cleaned = [clean_text_basic(t) for t in texts]
        self.encodings = tokenizer(
            cleaned,
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "labels": self.labels[idx],
        }
