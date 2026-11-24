"""Streamlit demonstration of the saved Korean sentiment inference paths."""

from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np
import streamlit as st
import torch


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "Source/src"))

from sentiment_project.inference.adapters import LSTMAdapter, TransformerAdapter, check_weights
from sentiment_project.inference.charts import (attention_heatmap, embedding_heatmap,
                                                 hidden_norm_chart, hidden_state_heatmap,
                                                 probability_chart)


st.set_page_config(page_title="Korean Sentiment · Inference Lab", page_icon="🎬", layout="wide")


@st.cache_resource(show_spinner="Loading LSTM checkpoint…", scope="session")
def load_lstm(path, device):
    return LSTMAdapter(path, device)


@st.cache_resource(show_spinner="Loading Transformer checkpoint…", scope="session")
def load_transformer(path, max_length, device):
    return TransformerAdapter(path, max_length, device)


def runs():
    found = {}
    for path in sorted((ROOT / "Source/results").glob("*/manifest.json"), reverse=True):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest.get("status") == "complete_validation_only" and manifest.get("transformer", {}).get("pretrained"):
            found[path.parent.name] = (path.parent, manifest)
    return found


def ready(run, seed):
    try:
        check_weights(run / "checkpoints" / f"lstm_seed_{seed}.pt")
        check_weights(run / "checkpoints" / f"transformer_seed_{seed}" / "model.safetensors")
        return True
    except FileNotFoundError:
        return False


def device_name(choice):
    if choice == "CPU":
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def shape(tensor):
    return " × ".join(str(n) for n in tensor.shape)


def tensor_preview(tensor, rows=5, columns=8):
    values = tensor.numpy()
    while values.ndim > 2:
        values = values[0]
    if values.ndim == 1:
        values = values.reshape(1, -1)
    return np.round(values[:rows, :columns], 4)


def prediction_card(trace):
    st.metric(trace.model, trace.label)
    st.caption(f"Confidence {trace.confidence:.1%} · Negative {trace.probabilities[0]:.4f} · Positive {trace.probabilities[1]:.4f} · "
               f"{trace.latency_ms:.1f} ms · {len(trace.tokens)} tokens/characters")
    if trace.model == "LSTM":
        st.caption(f"{trace.details['layers']} layer(s) · {trace.details['hidden_size']} hidden values · "
                   f"{trace.details['embedding_size']} embedding values")
    else:
        st.caption(f"{trace.details['layers']} encoder layers · {trace.details['heads']} attention heads · "
                   f"{trace.details['hidden_size']} hidden values")


def preprocessing_stage(trace):
    with st.expander("1 · Text preprocessing and token IDs", expanded=True):
        st.write("**Original sentence:**", trace.text)
        st.write("**Text passed to the model:**", trace.text)
        if trace.model == "LSTM":
            st.caption("No normalization, morphology step, or truncation. Each Python character gets a training-vocabulary ID; unknown characters use UNK=1.")
        else:
            st.caption(f"Saved pretrained tokenizer; [CLS]/[SEP] are added. Maximum length {trace.details['max_length']} tokens, including special tokens.")
        st.dataframe([{"position": i, "token": token, "ID": token_id}
                      for i, (token, token_id) in enumerate(zip(trace.tokens, trace.token_ids))],
                     hide_index=True, width="stretch")
        if trace.model == "LSTM":
            st.write(f"Sequence length **{trace.details['length']}**; padding **0** in this one-review batch; "
                     f"UNK characters **{trace.details['unknown_count']}**. Input IDs shape **{shape(trace.tensors['Input IDs'])}**.")
        else:
            st.write(f"Original token count **{trace.details['full_token_count']}**; retained **{trace.details['length']}**; "
                     f"truncated **{trace.details['truncated']}**; padding **{trace.details['padding']}**. "
                     f"Input IDs and attention mask shapes **{shape(trace.tensors['Input IDs'])}**.")
            st.code(trace.tensors["Attention mask"].tolist(), language="text")


def embedding_stage(trace):
    name = "Embedding output" if trace.model == "LSTM" else "Combined embeddings"
    with st.expander("2 · Token embedding", expanded=True):
        st.write(f"**{name} shape:** {shape(trace.tensors[name])}")
        st.caption("Each ID looks up a learned dense vector. The LSTM vectors were learned from NSMC training text; BERT's word, position, and token-type embeddings began from pretraining and were fine-tuned.")
        if trace.model == "Transformer":
            for part in ("Word embeddings", "Position embeddings", "Token-type embeddings"):
                if part in trace.tensors:
                    st.write(f"{part}: **{shape(trace.tensors[part])}**")
        st.write("First token, first eight values:", np.round(trace.tensors[name][0, 0, :8].numpy(), 4).tolist())
        st.plotly_chart(embedding_heatmap(trace, name), width="stretch", key=f"{trace.model}_embedding")
        st.caption("Heatmap shows the first 35 tokens and 40 dimensions; the full tensor is available below.")


def model_stage(trace):
    with st.expander(f"3 · {trace.model} processing", expanded=True):
        if trace.model == "Transformer":
            st.write(f"The encoder returned **{trace.details['hidden_state_count']}** hidden-state tensors "
                     f"(embedding output plus {trace.details['layers']} encoder layers).")
            st.dataframe([{"layer": name, "shape": shape(value)}
                          for name, value in trace.tensors.items()
                          if name.startswith("Encoder hidden state")], hide_index=True)
            if trace.details["attention_available"]:
                layer = st.slider("Encoder layer", 1, trace.details["layers"],
                                  trace.details["layers"], key="attention_layer")
                head = st.slider("Attention head", 1, trace.details["heads"], 1, key="attention_head")
                st.plotly_chart(attention_heatmap(trace, layer, head), width="stretch", key="attention_stage")
                st.caption("Rows are query tokens; columns are tokens receiving attention. The heatmap shows up to 45 tokens.")
            else:
                st.info("This checkpoint did not expose attention weights; no attention map is shown.")
            final_hidden = trace.tensors[f"Encoder hidden state {trace.details['layers']}"]
            st.write("Final [CLS] token vector shape:", shape(final_hidden[:, 0, :]))
            st.write("Pooled classifier input shape:", shape(trace.tensors["Classifier input"]))
        else:
            st.write(f"Packed processing uses the true length **{trace.details['length']}**; the single-review input has no pad steps. "
                     f"The model has **{trace.details['layers']}** layer(s) and **{trace.details['directions']}** direction(s).")
            st.write("Last-layer hidden outputs by character:", shape(trace.tensors["Hidden states by character"]))
            st.plotly_chart(hidden_state_heatmap(trace), width="stretch", key="lstm_hidden_stage")
            st.plotly_chart(hidden_norm_chart(trace), width="stretch", key="lstm_norm_stage")
            st.write("Final hidden states:", shape(trace.tensors["Final hidden states"]),
                     "· Final cell states:", shape(trace.tensors["Final cell states"]))
            st.info(trace.details["cell_state_note"])


def classifier_stage(trace):
    with st.expander("4 · Classification head and softmax", expanded=True):
        st.write("**Classifier input:**", shape(trace.tensors["Classifier input"]))
        st.write("First eight feature values:", np.round(trace.tensors["Classifier input"][0, :8].numpy(), 4).tolist())
        st.write("**Raw logits [negative, positive]:**", [round(value, 4) for value in trace.logits])
        st.write("**Softmax probabilities [negative, positive]:**", [round(value, 4) for value in trace.probabilities])
        st.write(f"**Predicted sentiment:** {trace.label} (class {1 if trace.label == 'Positive' else 0})")
        st.caption("The linear head produces two unnormalized scores. Softmax converts them to probabilities; the larger probability selects the label.")


def tensor_inspector(traces):
    with st.expander("Inspect or download a full tensor"):
        selected_model = st.selectbox("Model", list(traces), key="tensor_model")
        trace = traces[selected_model]
        name = st.selectbox("Tensor", list(trace.tensors), key="tensor_name")
        tensor = trace.tensors[name]
        st.write(f"Shape **{shape(tensor)}** · dtype **{tensor.dtype}**")
        st.dataframe(tensor_preview(tensor), width="stretch")
        st.caption("The table shows a small slice. Download the full tensor as a NumPy .npy file.")
        buffer = BytesIO()
        np.save(buffer, tensor.numpy())
        st.download_button("Download full tensor", buffer.getvalue(),
                           file_name=f"{selected_model.lower()}_{name.lower().replace(' ', '_')}.npy",
                           mime="application/octet-stream")


def main():
    st.title("Korean sentiment · inference lab")
    st.caption("Trace a real NSMC sentiment checkpoint from Korean text to its prediction.")
    found = runs()
    if not found:
        st.error("No completed pretrained run manifest was found under Source/results.")
        st.stop()

    with st.sidebar:
        st.header("Model settings")
        mode = st.selectbox("Inference model", ("Transformer", "LSTM", "Compare Both"))
        names = list(found)
        preferred = next((i for i, name in enumerate(names)
                          if ready(found[name][0], found[name][1]["config"]["seeds"][0])), 0)
        run_name = st.selectbox("Saved run", names, index=preferred)
        run, manifest = found[run_name]
        seed = st.selectbox("Checkpoint seed", manifest["config"]["seeds"])
        device = device_name(st.selectbox("Device", ("CPU", "Auto")))
        custom_lstm = st.text_input("Optional LSTM checkpoint path", help="Use a local tuned .pt file when available.")
        st.caption(f"Run type: {manifest['mode']} · BERT max tokens: {manifest['config']['transformer_max_length']} · device: {device}")
        if custom_lstm:
            st.warning("A custom LSTM may come from a different training run; Compare Both is descriptive unless the checkpoints share the intended protocol.")
        if not ready(run, seed):
            st.warning("This run has missing or Git LFS pointer weights. Select a loadable run or download its weights.")
        if manifest["mode"] == "quick":
            st.info("Quick-run checkpoint: this is an inference preview, not a final research result.")

    with st.form("review_form"):
        review = st.text_area("Korean movie review", value="정말 재미있고 감동적인 영화였어요.", height=110,
                              help="Try: 지루하고 재미없어서 다시는 안 볼래요.")
        checked = st.form_submit_button("Check", type="primary")
    if checked:
        try:
            traces = {}
            if mode in ("LSTM", "Compare Both"):
                lstm_path = Path(custom_lstm).expanduser() if custom_lstm else run / "checkpoints" / f"lstm_seed_{seed}.pt"
                traces["LSTM"] = load_lstm(str(lstm_path), device).predict(review)
            if mode in ("Transformer", "Compare Both"):
                bert_path = run / "checkpoints" / f"transformer_seed_{seed}"
                traces["Transformer"] = load_transformer(str(bert_path),
                    manifest["config"]["transformer_max_length"], device).predict(review)
            st.session_state["checked_result"] = {"text": review, "mode": mode, "run": run_name,
                                                   "seed": seed, "traces": traces}
        except (FileNotFoundError, ValueError, RuntimeError, OSError) as error:
            st.error(str(error))
            st.stop()

    result = st.session_state.get("checked_result")
    if result is None:
        st.info("Enter a review, choose a model, and press Check to inspect its inference path.")
        return
    if (review, mode, run_name, seed) != (result["text"], result["mode"], result["run"], result["seed"]):
        st.warning("Showing the previous checked result. Press Check to run the current selection.")
    traces = result["traces"]
    st.subheader("Prediction")
    columns = st.columns(len(traces))
    for column, trace in zip(columns, traces.values()):
        with column:
            prediction_card(trace)
    st.plotly_chart(probability_chart(list(traces.values())), width="stretch", key="probabilities")
    st.caption("Latency includes tokenization and the traced forward pass, but excludes first-time checkpoint loading. GPU timing is synchronized. Probabilities are not calibrated certainty.")

    if len(traces) == 2:
        st.subheader("Compare both")
        a, b = traces["Transformer"], traces["LSTM"]
        st.success("The models agree." if a.label == b.label else "The models disagree.")
        st.dataframe([{"Metric": "Predicted sentiment", "Transformer": a.label, "LSTM": b.label},
                      {"Metric": "Positive probability", "Transformer": f"{a.probabilities[1]:.4f}", "LSTM": f"{b.probabilities[1]:.4f}"},
                      {"Metric": "Negative probability", "Transformer": f"{a.probabilities[0]:.4f}", "LSTM": f"{b.probabilities[0]:.4f}"},
                      {"Metric": "Confidence", "Transformer": f"{a.confidence:.4f}", "LSTM": f"{b.confidence:.4f}"},
                      {"Metric": "Latency (ms)", "Transformer": f"{a.latency_ms:.1f}", "LSTM": f"{b.latency_ms:.1f}"},
                      {"Metric": "Token count", "Transformer": str(len(a.tokens)), "LSTM": str(len(b.tokens))}],
                     hide_index=True, width="stretch")
        left, right = st.columns(2)
        with left:
            st.write("**Transformer: final-layer attention, head 1**")
            if a.details["attention_available"]:
                st.plotly_chart(attention_heatmap(a, a.details["layers"], 1), width="stretch", key="compare_attention")
            else:
                st.info("This checkpoint did not expose attention weights.")
        with right:
            st.write("**LSTM: hidden-state evolution**")
            st.plotly_chart(hidden_state_heatmap(b), width="stretch", key="compare_lstm_hidden")
        st.caption("These show different mechanisms on the same text. Their hidden-vector coordinates are not directly comparable.")

    st.subheader("Inference pipeline")
    tabs = st.tabs(list(traces)) if len(traces) > 1 else [st.container()]
    for tab, trace in zip(tabs, traces.values()):
        with tab:
            preprocessing_stage(trace)
            embedding_stage(trace)
            model_stage(trace)
            classifier_stage(trace)
    tensor_inspector(traces)


if __name__ == "__main__":
    main()
