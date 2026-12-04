import argparse
from pathlib import Path

from evaluation import generate_comparison_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Model A vs Model B comparison report.")
    parser.add_argument("--results-dir", type=str, default="results")
    args = parser.parse_args()

    res_dir = Path(args.results_dir)
    lstm_json = res_dir / "lstm_metrics.json"
    bert_json = res_dir / "bert_metrics.json"

    if not lstm_json.exists() or not bert_json.exists():
        raise FileNotFoundError(
            "Both lstm_metrics.json and bert_metrics.json must exist in results/."
        )

    generate_comparison_report(
        lstm_json_path=lstm_json,
        bert_json_path=bert_json,
        md_path=res_dir / "comparison.md",
        plot_path=res_dir / "model_comparison.png",
    )
    print(f"Saved comparison report to {res_dir / 'comparison.md'}")


if __name__ == "__main__":
    main()
