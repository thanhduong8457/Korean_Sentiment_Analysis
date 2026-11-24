"""Run saved models and capture the tensors used for one prediction."""

from dataclasses import dataclass
from pathlib import Path
import time

import torch
from torch.nn.utils.rnn import pad_packed_sequence
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from ..models import lstm


LABELS = ("Negative", "Positive")
MAX_DEMO_CHARACTERS = 2000


@dataclass
class Trace:
    model: str
    checkpoint: str
    text: str
    tokens: list[str]
    token_ids: list[int]
    tensors: dict[str, torch.Tensor]
    logits: list[float]
    probabilities: list[float]
    latency_ms: float
    details: dict

    @property
    def label(self):
        return LABELS[max(range(2), key=self.probabilities.__getitem__)]

    @property
    def confidence(self):
        return max(self.probabilities)


def check_text(text):
    if not text.strip():
        raise ValueError("Enter a nonempty Korean review.")
    if len(text) > MAX_DEMO_CHARACTERS:
        raise ValueError(f"The demo accepts at most {MAX_DEMO_CHARACTERS} characters. The LSTM itself does not truncate text.")


def check_weights(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint weights are missing: {path}")
    with path.open("rb") as file:
        header = file.read(64)
    if header.startswith(b"version https://git-lfs.github.com/spec/v1"):
        raise FileNotFoundError(f"{path} is a Git LFS pointer. Download the actual checkpoint weights before inference.")


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def cpu(tensor):
    return tensor.detach().float().cpu()


class LSTMAdapter:
    def __init__(self, checkpoint, device="cpu"):
        check_weights(checkpoint)
        self.checkpoint = str(Path(checkpoint).resolve())
        self.device = torch.device(device)
        self.model, self.saved = lstm.load_checkpoint(self.checkpoint)
        self.model.to(self.device).eval()

    def predict(self, text):
        check_text(text)
        captured = {}

        def embedding_hook(_module, _inputs, output):
            captured["Embedding output"] = cpu(output)

        def lstm_hook(_module, _inputs, output):
            packed, (hidden, cell) = output
            sequence, _ = pad_packed_sequence(packed, batch_first=True)
            captured["Hidden states by character"] = cpu(sequence)
            captured["Final hidden states"] = cpu(hidden)
            captured["Final cell states"] = cpu(cell)

        def classifier_hook(_module, inputs):
            captured["Classifier input"] = cpu(inputs[0])

        handles = [self.model.embedding.register_forward_hook(embedding_hook),
                   self.model.lstm.register_forward_hook(lstm_hook),
                   self.model.classifier.register_forward_pre_hook(classifier_hook)]
        try:
            synchronize(self.device)
            started = time.perf_counter()
            ids = lstm.encode(text, self.saved["vocab"])
            tokens, lengths, _ = lstm.collate([{"document": text, "label": "0"}], self.saved["vocab"])
            with torch.inference_mode():
                logits = self.model(tokens.to(self.device), lengths)
                probabilities = logits.softmax(dim=1)
            synchronize(self.device)
            latency_ms = (time.perf_counter() - started) * 1000
        finally:
            for handle in handles:
                handle.remove()

        captured.update({"Input IDs": tokens, "Sequence lengths": lengths,
                         "Logits": cpu(logits), "Probabilities": cpu(probabilities)})
        return Trace("LSTM", self.checkpoint, text, list(text), ids, captured,
                     cpu(logits)[0].tolist(), cpu(probabilities)[0].tolist(), latency_ms,
                     {"length": len(text), "padding": 0, "truncated": 0,
                      "unknown_count": ids.count(lstm.UNK),
                      "embedding_size": self.model.embedding.embedding_dim,
                      "hidden_size": self.model.lstm.hidden_size,
                      "layers": self.model.lstm.num_layers,
                      "directions": 2 if self.model.lstm.bidirectional else 1,
                      "cell_state_note": "PyTorch nn.LSTM exposes the final cell state for each layer. This model does not return cell states at every character."})


class TransformerAdapter:
    def __init__(self, checkpoint, max_length, device="cpu"):
        checkpoint = Path(checkpoint)
        check_weights(checkpoint / "model.safetensors")
        if not (checkpoint / "tokenizer.json").is_file():
            raise FileNotFoundError(f"Tokenizer is missing from {checkpoint}")
        self.checkpoint = str(checkpoint.resolve())
        self.device = torch.device(device)
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(self.checkpoint, local_files_only=True)
        # Eager attention exposes the probabilities used in this forward pass.
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.checkpoint, local_files_only=True, attn_implementation="eager"
        ).to(self.device).eval()

    def predict(self, text):
        check_text(text)
        captured = {}
        embeddings = self.model.bert.embeddings

        def save(name):
            def hook(_module, _inputs, output):
                captured[name] = cpu(output)
            return hook

        def classifier_hook(_module, inputs):
            captured["Classifier input"] = cpu(inputs[0])

        handles = [embeddings.word_embeddings.register_forward_hook(save("Word embeddings")),
                   embeddings.position_embeddings.register_forward_hook(save("Position embeddings")),
                   embeddings.token_type_embeddings.register_forward_hook(save("Token-type embeddings")),
                   embeddings.register_forward_hook(save("Combined embeddings")),
                   self.model.classifier.register_forward_pre_hook(classifier_hook)]
        try:
            synchronize(self.device)
            started = time.perf_counter()
            full_ids = self.tokenizer(text, add_special_tokens=True, truncation=False)["input_ids"]
            inputs = self.tokenizer(text, padding=True, truncation=True,
                                    max_length=self.max_length, return_tensors="pt")
            with torch.inference_mode():
                output = self.model(**{key: value.to(self.device) for key, value in inputs.items()},
                                    output_attentions=True, output_hidden_states=True, return_dict=True)
                probabilities = output.logits.softmax(dim=1)
            synchronize(self.device)
            latency_ms = (time.perf_counter() - started) * 1000
        finally:
            for handle in handles:
                handle.remove()

        ids = inputs["input_ids"][0].tolist()
        captured.update({"Input IDs": inputs["input_ids"],
                         "Attention mask": inputs["attention_mask"],
                         "Logits": cpu(output.logits), "Probabilities": cpu(probabilities)})
        if "token_type_ids" in inputs:
            captured["Token type IDs"] = inputs["token_type_ids"]
        if output.hidden_states:
            for layer, hidden in enumerate(output.hidden_states):
                captured[f"Encoder hidden state {layer}"] = cpu(hidden)
        if output.attentions:
            for layer, attention in enumerate(output.attentions, 1):
                captured[f"Attention layer {layer}"] = cpu(attention)

        return Trace("Transformer", self.checkpoint, text,
                     self.tokenizer.convert_ids_to_tokens(ids), ids, captured,
                     cpu(output.logits)[0].tolist(), cpu(probabilities)[0].tolist(), latency_ms,
                     {"length": len(ids), "padding": int((inputs["attention_mask"] == 0).sum()),
                      "truncated": max(0, len(full_ids) - len(ids)), "full_token_count": len(full_ids),
                      "max_length": self.max_length, "attention_available": bool(output.attentions),
                      "layers": self.model.config.num_hidden_layers,
                      "heads": self.model.config.num_attention_heads,
                      "hidden_size": self.model.config.hidden_size,
                      "hidden_state_count": len(output.hidden_states) if output.hidden_states else 0})
