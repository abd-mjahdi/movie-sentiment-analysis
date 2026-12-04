import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

from evaluation import (
    evaluate_model,
    extract_misclassified_examples,
    format_metrics_summary,
    plot_confusion_matrix,
    plot_training_curves,
    save_evaluation_report,
)
from models import (
    BERTClassifier,
    BERTConfig,
    count_trainable_parameters,
    load_bert_tokenizer,
)
from preprocessing import IMDbBERTDataset, load_and_split_imdb
from training.trainer import fit_model, get_device, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune and evaluate BERT on IMDb.")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument("--model-name", type=str, default="bert-base-uncased")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = BERTConfig(
        model_name=args.model_name,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        seed=args.seed,
    )

    set_seed(config.seed)
    device = get_device()
    print(f"Using device: {device}")

    train_df, val_df, test_df = load_and_split_imdb(
        seed=config.seed,
        data_dir=args.data_dir,
    )

    tokenizer = load_bert_tokenizer(config.model_name)
    train_ds = IMDbBERTDataset(
        train_df["text"].tolist(), train_df["label"].tolist(), tokenizer, config.max_length
    )
    val_ds = IMDbBERTDataset(
        val_df["text"].tolist(), val_df["label"].tolist(), tokenizer, config.max_length
    )
    test_ds = IMDbBERTDataset(
        test_df["text"].tolist(), test_df["label"].tolist(), tokenizer, config.max_length
    )

    loader_gen = torch.Generator().manual_seed(config.seed)
    train_loader = DataLoader(
        train_ds, batch_size=config.batch_size, shuffle=True, generator=loader_gen
    )
    val_loader = DataLoader(val_ds, batch_size=config.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=config.batch_size, shuffle=False)

    model = BERTClassifier(config).to(device)
    trainable_params = count_trainable_parameters(model)
    print(f"Trainable parameters: {trainable_params:,}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    total_steps = len(train_loader) * config.epochs
    warmup_steps = int(total_steps * config.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    criterion = nn.CrossEntropyLoss()
    ckpt_path = Path(args.checkpoint_dir) / "bert_best.pt"

    history, training_time_sec = fit_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
        epochs=config.epochs,
        checkpoint_path=ckpt_path,
        scheduler=scheduler,
    )

    metrics, y_true, y_pred, y_probs = evaluate_model(model, test_loader, device)
    print(f"Test Results | {format_metrics_summary(metrics)}")
    print(f"Training time: {training_time_sec:.2f}s")

    results_dir = Path(args.results_dir)
    cm_name = "bert_confusion_matrix.png"
    curves_name = "bert_training_curves.png"

    plot_confusion_matrix(metrics["confusion_matrix"], "BERT", results_dir / cm_name)
    plot_training_curves(history, "BERT", results_dir / curves_name)

    error_examples = extract_misclassified_examples(
        test_df["text"].tolist(), y_true, y_pred, y_probs
    )
    save_evaluation_report(
        model_name="BERT (bert-base-uncased)",
        metrics=metrics,
        training_time_sec=training_time_sec,
        hyperparams=config.to_dict(),
        trainable_params=trainable_params,
        error_examples=error_examples,
        json_path=results_dir / "bert_metrics.json",
        md_path=results_dir / "bert_results.md",
        cm_image_name=cm_name,
        curves_image_name=curves_name,
    )


if __name__ == "__main__":
    main()
