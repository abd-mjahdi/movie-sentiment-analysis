from dataclasses import asdict, dataclass
from pathlib import Path
import urllib.request
import zipfile

import numpy as np
import torch
import torch.nn as nn

GLOVE_URLS = (
    "https://huggingface.co/stanfordnlp/glove/resolve/main/glove.6B.zip",
    "https://nlp.stanford.edu/data/glove.6B.zip",
)


@dataclass
class LSTMConfig:
    """Architecture and training hyperparameters for GloVe + LSTM."""

    embedding_dim: int = 100
    hidden_dim: int = 128
    num_layers: int = 2
    bidirectional: bool = True
    dropout: float = 0.5
    num_classes: int = 2
    freeze_embeddings: bool = False
    pad_idx: int = 0
    glove_dim: int = 100
    batch_size: int = 64
    learning_rate: float = 1e-3
    epochs: int = 10
    max_length: int = 256
    seed: int = 42

    def to_dict(self) -> dict:
        return asdict(self)


def download_glove(glove_dir: str = "data/glove", dim: int = 100) -> Path:
    """Download and extract GloVe 6B embeddings if not already present."""
    if dim not in (50, 100, 200, 300):
        raise ValueError(f"Unsupported GloVe 6B dimension: {dim}")

    target_dir = Path(glove_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    txt_filename = f"glove.6B.{dim}d.txt"
    txt_path = target_dir / txt_filename

    if txt_path.exists():
        return txt_path

    zip_path = target_dir / "glove.6B.zip"
    if not zip_path.exists():
        last_err = None
        for url in GLOVE_URLS:
            try:
                print(f"Downloading GloVe embeddings from {url}...")
                urllib.request.urlretrieve(url, zip_path)
                break
            except Exception as exc:
                last_err = exc
                zip_path.unlink(missing_ok=True)
        else:
            raise RuntimeError(f"Failed to download GloVe from all mirrors: {last_err}")

    print(f"Extracting {txt_filename}...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extract(txt_filename, path=target_dir)

    zip_path.unlink(missing_ok=True)
    return txt_path


def load_glove_embeddings(
    vocab: dict[str, int],
    glove_path: str | Path,
    embedding_dim: int = 100,
    pad_idx: int = 0,
    seed: int = 42,
) -> tuple[torch.Tensor, int]:
    """Build an embedding matrix aligned with vocab from a GloVe text file."""
    rng = np.random.default_rng(seed)
    matrix = rng.normal(loc=0.0, scale=0.1, size=(len(vocab), embedding_dim)).astype(np.float32)
    matrix[pad_idx] = 0.0

    matched = 0
    with Path(glove_path).open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip().split(" ")
            word = parts[0]
            if word in vocab and len(parts) - 1 == embedding_dim:
                matrix[vocab[word]] = np.asarray(parts[1:], dtype=np.float32)
                matched += 1

    return torch.from_numpy(matrix), matched


class GloVeLSTMClassifier(nn.Module):
    """Bidirectional LSTM classifier initialized with pre-trained GloVe embeddings."""

    def __init__(
        self,
        vocab_size: int,
        config: LSTMConfig,
        pretrained_embeddings: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.pad_idx = config.pad_idx

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=config.embedding_dim,
            padding_idx=config.pad_idx,
        )
        if pretrained_embeddings is not None:
            if pretrained_embeddings.shape != (vocab_size, config.embedding_dim):
                raise ValueError(
                    f"Expected embeddings shape {(vocab_size, config.embedding_dim)}, "
                    f"got {tuple(pretrained_embeddings.shape)}"
                )
            self.embedding.weight.data.copy_(pretrained_embeddings)

        if config.freeze_embeddings:
            self.embedding.weight.requires_grad = False

        self.emb_dropout = nn.Dropout(config.dropout)
        self.lstm = nn.LSTM(
            input_size=config.embedding_dim,
            hidden_size=config.hidden_dim,
            num_layers=config.num_layers,
            bidirectional=config.bidirectional,
            dropout=config.dropout if config.num_layers > 1 else 0.0,
            batch_first=True,
        )

        fc_in_dim = config.hidden_dim * (2 if config.bidirectional else 1)
        self.fc_dropout = nn.Dropout(config.dropout)
        self.fc = nn.Linear(fc_in_dim, config.num_classes)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        embedded = self.emb_dropout(self.embedding(input_ids))
        lengths = (input_ids != self.pad_idx).sum(dim=1).clamp(min=1).cpu()

        packed = nn.utils.rnn.pack_padded_sequence(
            embedded,
            lengths,
            batch_first=True,
            enforce_sorted=False,
        )
        _, (hidden, _) = self.lstm(packed)

        if self.config.bidirectional:
            features = torch.cat((hidden[-2], hidden[-1]), dim=1)
        else:
            features = hidden[-1]

        return self.fc(self.fc_dropout(features))


def count_trainable_parameters(model: nn.Module) -> int:
    """Return total number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    cfg = LSTMConfig()
    dummy_model = GloVeLSTMClassifier(vocab_size=25000, config=cfg)
    print("LSTMConfig:", cfg.to_dict())
    print("Trainable parameters (vocab=25000):", count_trainable_parameters(dummy_model))
