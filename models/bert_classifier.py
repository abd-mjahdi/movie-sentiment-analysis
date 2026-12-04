from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from models.glove_lstm import count_trainable_parameters


@dataclass
class BERTConfig:
    """Model and fine-tuning hyperparameters for BERT."""

    model_name: str = "bert-base-uncased"
    num_classes: int = 2
    max_length: int = 256
    batch_size: int = 16
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    epochs: int = 3
    seed: int = 42

    def to_dict(self) -> dict:
        return asdict(self)


def load_bert_tokenizer(model_name: str = "bert-base-uncased"):
    """Load the Hugging Face tokenizer matching the BERT backbone."""
    return AutoTokenizer.from_pretrained(model_name)


class BERTClassifier(nn.Module):
    """BERT sequence classifier returning logits for binary sentiment."""

    def __init__(self, config: BERTConfig) -> None:
        super().__init__()
        self.config = config
        self.model = AutoModelForSequenceClassification.from_pretrained(
            config.model_name,
            num_labels=config.num_classes,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        return outputs.logits


if __name__ == "__main__":
    cfg = BERTConfig()
    print("BERTConfig:", cfg.to_dict())
    print("Use count_trainable_parameters(BERTClassifier(cfg)) to inspect weights.")
    _ = count_trainable_parameters
