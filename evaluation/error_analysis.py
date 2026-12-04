import json
from pathlib import Path

from evaluation.plots import plot_model_comparison

LABEL_NAMES = {0: "Negative", 1: "Positive"}


def extract_misclassified_examples(
    texts: list[str],
    y_true: list[int],
    y_pred: list[int],
    y_probs: list[float],
    max_examples: int = 10,
    snippet_chars: int = 240,
) -> list[dict]:
    """Return top confident misclassified snippets for error analysis."""
    errors = []
    for idx, (text, true_lbl, pred_lbl, prob_pos) in enumerate(
        zip(texts, y_true, y_pred, y_probs)
    ):
        if true_lbl == pred_lbl:
            continue
        confidence = prob_pos if pred_lbl == 1 else (1.0 - prob_pos)
        snippet = " ".join(text.split())[:snippet_chars]
        errors.append(
            {
                "index": idx,
                "true_label": LABEL_NAMES[true_lbl],
                "pred_label": LABEL_NAMES[pred_lbl],
                "confidence": round(float(confidence), 4),
                "prob_pos": round(float(prob_pos), 4),
                "snippet": snippet,
            }
        )

    errors.sort(key=lambda item: item["confidence"], reverse=True)
    return errors[:max_examples]


def save_evaluation_report(
    model_name: str,
    metrics: dict,
    training_time_sec: float,
    hyperparams: dict,
    trainable_params: int,
    error_examples: list[dict],
    json_path: str | Path,
    md_path: str | Path,
    cm_image_name: str,
    curves_image_name: str,
) -> None:
    """Save metrics JSON and a Markdown summary report for one model."""
    payload = {
        "model_name": model_name,
        "metrics": metrics,
        "training_time_sec": round(float(training_time_sec), 2),
        "trainable_params": int(trainable_params),
        "hyperparams": hyperparams,
        "error_examples": error_examples,
    }

    j_path = Path(json_path)
    j_path.parent.mkdir(parents=True, exist_ok=True)
    with j_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    cm = metrics["confusion_matrix"]
    lines = [
        f"# {model_name} Results",
        "",
        "## Test Set Metrics",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Accuracy | {metrics['accuracy']:.4f} |",
        f"| Precision | {metrics['precision']:.4f} |",
        f"| Recall | {metrics['recall']:.4f} |",
        f"| F1 Score | {metrics['f1']:.4f} |",
        f"| Training Time (s) | {training_time_sec:.2f} |",
        f"| Trainable Parameters | {trainable_params:,} |",
        "",
        "## Confusion Matrix",
        "",
        "| Actual \\ Predicted | Negative (0) | Positive (1) |",
        "| --- | --- | --- |",
        f"| Negative (0) | {cm[0][0]} | {cm[0][1]} |",
        f"| Positive (1) | {cm[1][0]} | {cm[1][1]} |",
        "",
        f"![Confusion Matrix]({cm_image_name})",
        "",
        f"![Training Curves]({curves_image_name})",
        "",
        "## Hyperparameters",
        "",
        "```json",
        json.dumps(hyperparams, indent=2),
        "```",
        "",
        "## Top Confident Misclassifications",
        "",
    ]

    for i, err in enumerate(error_examples, start=1):
        lines.append(
            f"{i}. **True: {err['true_label']} | Pred: {err['pred_label']} "
            f"(conf: {err['confidence']:.4f})**: \"{err['snippet']}...\""
        )

    m_path = Path(md_path)
    m_path.parent.mkdir(parents=True, exist_ok=True)
    m_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate_comparison_report(
    lstm_json_path: str | Path = "results/lstm_metrics.json",
    bert_json_path: str | Path = "results/bert_metrics.json",
    md_path: str | Path = "results/comparison.md",
    plot_path: str | Path = "results/model_comparison.png",
) -> None:
    """Compare Model A and Model B JSON reports and write comparison markdown + plot."""
    with Path(lstm_json_path).open("r", encoding="utf-8") as f:
        lstm_data = json.load(f)
    with Path(bert_json_path).open("r", encoding="utf-8") as f:
        bert_data = json.load(f)

    results = {
        lstm_data["model_name"]: lstm_data,
        bert_data["model_name"]: bert_data,
    }
    plot_model_comparison(results, plot_path)

    lm = lstm_data["metrics"]
    bm = bert_data["metrics"]
    lines = [
        "# Model Comparison (IMDb Test Set)",
        "",
        "| Metric | " + lstm_data["model_name"] + " | " + bert_data["model_name"] + " |",
        "| --- | --- | --- |",
        f"| Accuracy | {lm['accuracy']:.4f} | {bm['accuracy']:.4f} |",
        f"| Precision | {lm['precision']:.4f} | {bm['precision']:.4f} |",
        f"| Recall | {lm['recall']:.4f} | {bm['recall']:.4f} |",
        f"| F1 Score | {lm['f1']:.4f} | {bm['f1']:.4f} |",
        f"| Training Time (s) | {lstm_data['training_time_sec']:.2f} | {bert_data['training_time_sec']:.2f} |",
        f"| Trainable Params | {lstm_data['trainable_params']:,} | {bert_data['trainable_params']:,} |",
        "",
        f"![Model Comparison]({Path(plot_path).name})",
    ]

    out_md = Path(md_path)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
