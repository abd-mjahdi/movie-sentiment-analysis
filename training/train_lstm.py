import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from evaluation import (
    evaluate_model,
    extract_misclassified_examples,
    format_metrics_summary,
    plot_confusion_matrix,
    plot_training_curves,
    save_evaluation_report,
)
from models import (
    GloVeLSTMClassifier,
    LSTMConfig,
    count_trainable_parameters,
    download_glove,
    load_glove_embeddings,
)
from preprocessing import (
    IMDbLSTMDataset,
    build_vocab,
    load_and_split_imdb,
    load_vocab,
    save_vocab,
)
from training.trainer import fit_model, get_device, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate GloVe + LSTM on IMDb.")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--glove-dim", type=int, default=100)
    parser.add_argument("--freeze-embeddings", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = LSTMConfig(
        embedding_dim=args.glove_dim,
        glove_dim=args.glove_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
        freeze_embeddings=args.freeze_embeddings,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        epochs=args.epochs,
        seed=args.seed,
    )

    set_seed(config.seed)
    device = get_device()
    print(f"Using device: {device}")

    train_df, val_df, test_df = load_and_split_imdb(
        seed=config.seed,
        data_dir=args.data_dir,
    )

    vocab_path = Path(args.data_dir) / "vocab.json"
    if vocab_path.exists():
        vocab = load_vocab(str(vocab_path))
    else:
        vocab = build_vocab(train_df["text"].tolist())
        save_vocab(vocab, str(vocab_path))

    glove_path = download_glove(
        glove_dir=str(Path(args.data_dir) / "glove"),
        dim=config.glove_dim,
    )
    embeddings, matched = load_glove_embeddings(
        vocab=vocab,
        glove_path=glove_path,
        embedding_dim=config.embedding_dim,
        pad_idx=config.pad_idx,
        seed=config.seed,
    )
    print(f"Vocab size: {len(vocab)} | GloVe matched: {matched}")

    train_ds = IMDbLSTMDataset(
        train_df["text"].tolist(), train_df["label"].tolist(), vocab, config.max_length
    )
    val_ds = IMDbLSTMDataset(
        val_df["text"].tolist(), val_df["label"].tolist(), vocab, config.max_length
    )
    test_ds = IMDbLSTMDataset(
        test_df["text"].tolist(), test_df["label"].tolist(), vocab, config.max_length
    )

    loader_gen = torch.Generator().manual_seed(config.seed)
    train_loader = DataLoader(
        train_ds, batch_size=config.batch_size, shuffle=True, generator=loader_gen
    )
    val_loader = DataLoader(val_ds, batch_size=config.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=config.batch_size, shuffle=False)

    model = GloVeLSTMClassifier(
        vocab_size=len(vocab),
        config=config,
        pretrained_embeddings=embeddings,
    ).to(device)
    trainable_params = count_trainable_parameters(model)
    print(f"Trainable parameters: {trainable_params:,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    criterion = nn.CrossEntropyLoss()
    ckpt_path = Path(args.checkpoint_dir) / "lstm_best.pt"

    history, training_time_sec = fit_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
        epochs=config.epochs,
        checkpoint_path=ckpt_path,
    )

    metrics, y_true, y_pred, y_probs = evaluate_model(model, test_loader, device)
    print(f"Test Results | {format_metrics_summary(metrics)}")
    print(f"Training time: {training_time_sec:.2f}s")

    results_dir = Path(args.results_dir)
    cm_name = "lstm_confusion_matrix.png"
    curves_name = "lstm_training_curves.png"

    plot_confusion_matrix(metrics["confusion_matrix"], "GloVe + LSTM", results_dir / cm_name)
    plot_training_curves(history, "GloVe + LSTM", results_dir / curves_name)

    error_examples = extract_misclassified_examples(
        test_df["text"].tolist(), y_true, y_pred, y_probs
    )
    save_evaluation_report(
        model_name="GloVe + LSTM",
        metrics=metrics,
        training_time_sec=training_time_sec,
        hyperparams=config.to_dict(),
        trainable_params=trainable_params,
        error_examples=error_examples,
        json_path=results_dir / "lstm_metrics.json",
        md_path=results_dir / "lstm_results.md",
        cm_image_name=cm_name,
        curves_image_name=curves_name,
    )


if __name__ == "__main__":
    main()
