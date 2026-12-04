import argparse

from preprocessing.dataset import (
    SEED,
    build_vocab,
    load_and_split_imdb,
    save_vocab,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare IMDb train/val/test splits and vocabulary.")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--max-vocab-size", type=int, default=25000)
    parser.add_argument("--min-freq", type=int, default=2)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    train_df, val_df, test_df = load_and_split_imdb(
        seed=args.seed,
        data_dir=args.data_dir,
        force=args.force,
    )

    vocab = build_vocab(
        train_df["text"].tolist(),
        max_vocab_size=args.max_vocab_size,
        min_freq=args.min_freq,
    )
    save_vocab(vocab, f"{args.data_dir}/vocab.json")

    for name, df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        counts = df["label"].value_counts().sort_index().to_dict()
        print(f"{name}: {len(df)} samples | class counts: {counts}")
    print(f"vocab size: {len(vocab)}")


if __name__ == "__main__":
    main()
