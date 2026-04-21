import os

import pandas as pd
import streamlit as st
import torch

from utils import load_metrics, translate_sentence, translate_sentence_pretrained


PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(PROJECT_DIR, "saved_models")
METRICS_PATH = os.path.join(MODELS_DIR, "metrics.json")
LOSS_PLOT_PATH = os.path.join(MODELS_DIR, "training_loss.png")
LSTM_MODEL_PATH = os.path.join(MODELS_DIR, "lstm_model.pt")
LEGACY_ATTENTION_MODEL_PATH = os.path.join(MODELS_DIR, "attention_model.pt")


@st.cache_data
def get_metrics(metrics_mtime: float):
    return load_metrics(METRICS_PATH)


def normalize_metrics(metrics):
    if "lstm" in metrics:
        return metrics

    if "attention" in metrics:
        metrics["lstm"] = metrics["attention"]
        return metrics

    raise ValueError("Expected `lstm` or legacy `attention` metrics in metrics.json.")


def build_metrics_table(metrics):
    return pd.DataFrame(
        {
            "Metric": ["BLEU Score", "Training Loss", "Validation Loss"],
            "LSTM Model": [
                round(metrics["lstm"]["bleu_score"], 4),
                round(metrics["lstm"]["final_train_loss"], 4),
                round(metrics["lstm"]["final_val_loss"], 4),
            ],
        }
    )


def main():
    st.set_page_config(page_title="English → Hindi Translator (Encoder–Decoder + Attention)", layout="centered")
    st.title("English → Hindi Translator")

    best_label = "Encoder–Decoder with Attention (best)"
    local_label = "Local Encoder–Decoder (LSTM + Attention)"
    model_choice = st.radio(
        "Translation model",
        options=[best_label, local_label],
        index=0,
        horizontal=True,
    )

    has_lstm = os.path.exists(LSTM_MODEL_PATH) or os.path.exists(LEGACY_ATTENTION_MODEL_PATH)
    has_metrics = os.path.exists(METRICS_PATH)

    if not (has_lstm or has_metrics):
        st.warning(
            "Training artifacts are not ready yet.\n\n"
            "- If training is still running, keep this page open and click **Reload**.\n"
            "- If you haven’t started training, run `python train.py --data_path <dataset>` in the project folder.\n\n"
            "Expected files:\n"
            f"- `{os.path.relpath(METRICS_PATH, PROJECT_DIR)}`\n"
            f"- `{os.path.relpath(LSTM_MODEL_PATH, PROJECT_DIR)}`"
        )
        if st.button("Reload"):
            st.rerun()

    input_text = st.text_input("Enter English sentence")

    if st.button("Translate"):
        if model_choice == local_label and not has_lstm:
            st.info(
                "The local LSTM+attention checkpoint is not available yet. "
                "Please click **Reload** after the next epoch finishes."
            )
        elif not input_text.strip():
            st.warning("Please enter an English sentence.")
        else:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if model_choice == best_label:
                result = translate_sentence_pretrained(sentence=input_text, device=device)
            else:
                result = translate_sentence(
                    sentence=input_text,
                    models_dir=MODELS_DIR,
                    device=device,
                )
            st.subheader("Translated Hindi Sentence")
            st.write(result["translation"] if result["translation"] else "(No translation generated)")

    st.subheader("Model Metrics")
    if has_metrics:
        metrics_mtime = os.path.getmtime(METRICS_PATH)
        metrics = normalize_metrics(get_metrics(metrics_mtime))
        st.table(build_metrics_table(metrics))
        st.info("This LSTM model uses attention to focus on the most relevant input words during translation.")

        if os.path.exists(LOSS_PLOT_PATH):
            st.subheader("Training Loss Graph")
            st.image(LOSS_PLOT_PATH, caption="Training loss")

        st.subheader("Sample Translations")
        sample_rows = []
        for row in metrics["lstm"]["sample_translations"]:
            sample_rows.append(
                {
                    "English": row["english"],
                    "Reference Hindi": row["reference"],
                    "LSTM Prediction": row["prediction"],
                }
            )
        st.dataframe(pd.DataFrame(sample_rows), use_container_width=True)
    else:
        st.info("Metrics will appear after training finishes and writes `saved_models/metrics.json`.")


if __name__ == "__main__":
    main()
