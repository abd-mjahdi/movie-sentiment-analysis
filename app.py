import importlib.util
import json
import time
from pathlib import Path

import streamlit as st
import torch

from models.bert_classifier import BERTClassifier, BERTConfig, load_bert_tokenizer
from models.glove_lstm import GloVeLSTMClassifier, LSTMConfig

ROOT_DIR = Path(__file__).resolve().parent


def _load_text_cleaning():
    """Load preprocessing/text_cleaning.py directly without triggering preprocessing/__init__.py."""
    spec = importlib.util.spec_from_file_location(
        "text_cleaning",
        ROOT_DIR / "preprocessing" / "text_cleaning.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_text_cleaning = _load_text_cleaning()
clean_text_basic = _text_cleaning.clean_text_basic
tokenize_lstm = _text_cleaning.tokenize_lstm
CHECKPOINT_DIR = ROOT_DIR / "imdb_checkpoints"
VOCAB_PATH = ROOT_DIR / "data" / "vocab.json"
RESULTS_DIR = ROOT_DIR / "results"

SAMPLE_REVIEWS = {
    "Custom review": "",
    "Positive — Classic praise": (
        "An unforgettable masterpiece. The cinematography is breathtaking, the pacing "
        "never drags, and the lead performance carries every single scene with genuine "
        "emotion. Easily one of the best films I have seen this decade."
    ),
    "Negative — Harsh criticism": (
        "What a complete waste of two hours. The plot makes zero sense, the dialogue "
        "feels like it was written by a committee, and even a talented cast cannot "
        "save this dull, predictable mess."
    ),
    "Nuanced / Tricky — Sarcasm & contrast": (
        "I wanted to love this movie because the trailer looked brilliant and the "
        "soundtrack is genuinely great. Unfortunately, once the novelty wears off in "
        "the first twenty minutes, the story collapses into clichés and lazy writing."
    ),
}


def encode_lstm_text(text: str, vocab: dict[str, int], max_length: int) -> list[int]:
    """Tokenize and pad/truncate text to match IMDbLSTMDataset encoding."""
    unk_id = vocab.get("<unk>", 1)
    pad_id = vocab.get("<pad>", 0)
    tokens = tokenize_lstm(text)[:max_length]
    ids = [vocab.get(tok, unk_id) for tok in tokens]
    if len(ids) < max_length:
        ids.extend([pad_id] * (max_length - len(ids)))
    return ids


@st.cache_resource(show_spinner="Loading BERT and GloVe+LSTM checkpoints...")
def load_models():
    """Load both trained checkpoints and tokenizers once per session."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bert_cfg = BERTConfig()
    bert_tokenizer = load_bert_tokenizer(bert_cfg.model_name)
    bert_model = BERTClassifier(bert_cfg)
    bert_state = torch.load(
        CHECKPOINT_DIR / "bert_best.pt",
        map_location=device,
        weights_only=True,
    )
    bert_model.load_state_dict(bert_state)
    bert_model.to(device).eval()

    with VOCAB_PATH.open("r", encoding="utf-8") as f:
        vocab: dict[str, int] = json.load(f)

    lstm_cfg = LSTMConfig()
    lstm_model = GloVeLSTMClassifier(vocab_size=len(vocab), config=lstm_cfg)
    lstm_state = torch.load(
        CHECKPOINT_DIR / "lstm_best.pt",
        map_location=device,
        weights_only=True,
    )
    lstm_model.load_state_dict(lstm_state)
    lstm_model.to(device).eval()

    return {
        "device": device,
        "bert_cfg": bert_cfg,
        "bert_tokenizer": bert_tokenizer,
        "bert_model": bert_model,
        "lstm_cfg": lstm_cfg,
        "lstm_model": lstm_model,
        "vocab": vocab,
    }


def predict_bert(text: str, bundle: dict) -> tuple[str, float, float, float]:
    """Run BERT inference and return (label, confidence, prob_pos, latency_ms)."""
    device = bundle["device"]
    cfg: BERTConfig = bundle["bert_cfg"]
    tokenizer = bundle["bert_tokenizer"]
    model: BERTClassifier = bundle["bert_model"]

    cleaned = clean_text_basic(text)
    encoded = tokenizer(
        cleaned,
        truncation=True,
        max_length=cfg.max_length,
        padding="max_length",
        return_tensors="pt",
    )
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)

    start = time.perf_counter()
    with torch.no_grad():
        logits = model(input_ids=input_ids, attention_mask=attention_mask)
        probs = torch.softmax(logits, dim=-1)[0]
    latency_ms = (time.perf_counter() - start) * 1000.0

    prob_neg = float(probs[0].item())
    prob_pos = float(probs[1].item())
    label = "Positive" if prob_pos >= 0.5 else "Negative"
    confidence = max(prob_pos, prob_neg)
    return label, confidence, prob_pos, latency_ms


def predict_lstm(text: str, bundle: dict) -> tuple[str, float, float, float]:
    """Run GloVe+LSTM inference and return (label, confidence, prob_pos, latency_ms)."""
    device = bundle["device"]
    cfg: LSTMConfig = bundle["lstm_cfg"]
    model: GloVeLSTMClassifier = bundle["lstm_model"]
    vocab: dict[str, int] = bundle["vocab"]

    ids = encode_lstm_text(text, vocab, cfg.max_length)
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)

    start = time.perf_counter()
    with torch.no_grad():
        logits = model(input_ids=input_ids)
        probs = torch.softmax(logits, dim=-1)[0]
    latency_ms = (time.perf_counter() - start) * 1000.0

    prob_neg = float(probs[0].item())
    prob_pos = float(probs[1].item())
    label = "Positive" if prob_pos >= 0.5 else "Negative"
    confidence = max(prob_pos, prob_neg)
    return label, confidence, prob_pos, latency_ms


def render_prediction_card(
    title: str,
    subtitle: str,
    label: str,
    confidence: float,
    prob_pos: float,
    latency_ms: float,
) -> None:
    """Render a clean prediction card for one model."""
    with st.container(border=True):
        st.subheader(title)
        st.caption(subtitle)
        if label == "Positive":
            st.success(f"**{label}** ({confidence * 100:.1f}% confidence)")
        else:
            st.error(f"**{label}** ({confidence * 100:.1f}% confidence)")

        st.progress(prob_pos, text=f"Positive probability: {prob_pos * 100:.1f}%")
        st.metric("Inference Latency", f"{latency_ms:.1f} ms")


def load_json_if_exists(path: Path) -> dict | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    st.set_page_config(
        page_title="IMDb Movie Sentiment Analysis",
        page_icon="🎬",
        layout="wide",
    )

    st.title("🎬 IMDb Movie Sentiment Analysis")
    st.markdown(
        "Side-by-side demonstration of **Fine-Tuned BERT (`bert-base-uncased`)** "
        "vs. **GloVe + Bidirectional LSTM** trained on 50,000 IMDb movie reviews."
    )

    missing = [
        p for p in (CHECKPOINT_DIR / "bert_best.pt", CHECKPOINT_DIR / "lstm_best.pt", VOCAB_PATH)
        if not p.exists()
    ]
    if missing:
        st.error(
            "Missing required files:\n" + "\n".join(f"- `{p}`" for p in missing)
        )
        st.stop()

    bundle = load_models()
    st.sidebar.header("Runtime Info")
    st.sidebar.write(f"**Device:** `{bundle['device']}`")
    st.sidebar.write(f"**LSTM Vocab Size:** `{len(bundle['vocab']):,}`")
    st.sidebar.write(f"**Max Sequence Length:** `{bundle['bert_cfg'].max_length}` tokens")

    tab_demo, tab_results = st.tabs(["🔍 Live Sentiment Demo", "📊 Model Comparison & Results"])

    with tab_demo:
        preset = st.selectbox("Choose a sample review or write your own:", list(SAMPLE_REVIEWS.keys()))
        review_text = st.text_area(
            "Movie Review",
            value=SAMPLE_REVIEWS[preset],
            height=160,
            placeholder="Type or paste a movie review here...",
        )

        analyze_clicked = st.button("Analyze Sentiment", type="primary", width="stretch")

        if analyze_clicked:
            if not review_text.strip():
                st.warning("Please enter a movie review first.")
            else:
                bert_res = predict_bert(review_text, bundle)
                lstm_res = predict_lstm(review_text, bundle)

                col1, col2 = st.columns(2)
                with col1:
                    render_prediction_card(
                        title="Model B: Fine-Tuned BERT",
                        subtitle="bert-base-uncased (~109.5M params)",
                        label=bert_res[0],
                        confidence=bert_res[1],
                        prob_pos=bert_res[2],
                        latency_ms=bert_res[3],
                    )
                with col2:
                    render_prediction_card(
                        title="Model A: GloVe + BiLSTM",
                        subtitle="2-layer BiLSTM + GloVe 100d (~3.1M params)",
                        label=lstm_res[0],
                        confidence=lstm_res[1],
                        prob_pos=lstm_res[2],
                        latency_ms=lstm_res[3],
                    )

                if bert_res[0] != lstm_res[0]:
                    st.info(
                        f"**Models disagree!** BERT predicted **{bert_res[0]}** "
                        f"while GloVe + BiLSTM predicted **{lstm_res[0]}**."
                    )

    with tab_results:
        bert_metrics = load_json_if_exists(RESULTS_DIR / "bert_metrics.json")
        lstm_metrics = load_json_if_exists(RESULTS_DIR / "lstm_metrics.json")

        if bert_metrics and lstm_metrics:
            st.subheader("IMDb Test Set Evaluation (25,000 Reviews)")
            bm = bert_metrics["metrics"]
            lm = lstm_metrics["metrics"]

            c1, c2, c3, c4 = st.columns(4)
            c1.metric(
                "BERT Accuracy",
                f"{bm['accuracy'] * 100:.2f}%",
                delta=f"+{(bm['accuracy'] - lm['accuracy']) * 100:.2f}% vs LSTM",
            )
            c2.metric(
                "BERT F1 Score",
                f"{bm['f1'] * 100:.2f}%",
                delta=f"+{(bm['f1'] - lm['f1']) * 100:.2f}% vs LSTM",
            )
            c3.metric("LSTM Accuracy", f"{lm['accuracy'] * 100:.2f}%")
            c4.metric("LSTM F1 Score", f"{lm['f1'] * 100:.2f}%")

            st.table(
                [
                    {
                        "Model": "GloVe + BiLSTM",
                        "Accuracy": f"{lm['accuracy']:.4f}",
                        "Precision": f"{lm['precision']:.4f}",
                        "Recall": f"{lm['recall']:.4f}",
                        "F1 Score": f"{lm['f1']:.4f}",
                        "Trainable Params": f"{lstm_metrics['trainable_params']:,}",
                        "Training Time (s)": f"{lstm_metrics['training_time_sec']:.2f}",
                    },
                    {
                        "Model": "BERT (bert-base-uncased)",
                        "Accuracy": f"{bm['accuracy']:.4f}",
                        "Precision": f"{bm['precision']:.4f}",
                        "Recall": f"{bm['recall']:.4f}",
                        "F1 Score": f"{bm['f1']:.4f}",
                        "Trainable Params": f"{bert_metrics['trainable_params']:,}",
                        "Training Time (s)": f"{bert_metrics['training_time_sec']:.2f}",
                    },
                ]
            )

        comp_img = RESULTS_DIR / "model_comparison.png"
        if comp_img.exists():
            st.image(str(comp_img), caption="Model Comparison on IMDb Test Set", width="stretch")

        p1, p2 = st.columns(2)
        with p1:
            bert_cm = RESULTS_DIR / "bert_confusion_matrix.png"
            if bert_cm.exists():
                st.image(str(bert_cm), caption="BERT Confusion Matrix", width="stretch")
            bert_curves = RESULTS_DIR / "bert_training_curves.png"
            if bert_curves.exists():
                st.image(str(bert_curves), caption="BERT Training Curves", width="stretch")
        with p2:
            lstm_cm = RESULTS_DIR / "lstm_confusion_matrix.png"
            if lstm_cm.exists():
                st.image(str(lstm_cm), caption="GloVe + LSTM Confusion Matrix", width="stretch")
            lstm_curves = RESULTS_DIR / "lstm_training_curves.png"
            if lstm_curves.exists():
                st.image(str(lstm_curves), caption="GloVe + LSTM Training Curves", width="stretch")


if __name__ == "__main__":
    main()
