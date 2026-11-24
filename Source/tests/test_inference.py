"""Check that captured traces agree with the existing inference functions."""

import tempfile
import unittest
from pathlib import Path

import torch
from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast

from sentiment_project.inference.adapters import LSTMAdapter, TransformerAdapter, check_weights
from sentiment_project.models import lstm, transformer


class InferenceTraceChecks(unittest.TestCase):
    def test_lstm_trace_matches_project_prediction(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "lstm.pt"
            text = "좋아!"
            vocab = lstm.build_vocab([{"document": text}])
            model = lstm.SentimentLSTM(len(vocab) + 2, embedding_size=8, hidden_size=6,
                                       num_layers=2, dropout=0.3).eval()
            torch.save({"state_dict": model.state_dict(), "vocab": vocab,
                        "embedding_size": 8, "hidden_size": 6, "num_layers": 2,
                        "dropout": 0.3}, checkpoint)
            trace = LSTMAdapter(checkpoint).predict(text)
            expected_label, expected_confidence = lstm.predict(model, vocab, [text])[0]
            self.assertEqual(trace.label, ("Negative", "Positive")[expected_label])
            self.assertAlmostEqual(trace.confidence, expected_confidence)
            self.assertEqual(tuple(trace.tensors["Hidden states by character"].shape), (1, 3, 6))
            with torch.inference_mode():
                reconstructed = model.classifier(trace.tensors["Classifier input"])
            torch.testing.assert_close(reconstructed, trace.tensors["Logits"])

    def test_transformer_trace_matches_project_prediction(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory)
            (checkpoint / "vocab.txt").write_text(
                "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\n좋\n아\n싫\n어\n영\n화\n", encoding="utf-8")
            tokenizer = BertTokenizerFast(vocab_file=str(checkpoint / "vocab.txt"), do_lower_case=False)
            tokenizer.save_pretrained(checkpoint)
            BertForSequenceClassification(BertConfig(
                vocab_size=11, hidden_size=24, num_hidden_layers=1,
                num_attention_heads=2, intermediate_size=48, num_labels=2
            )).save_pretrained(checkpoint)
            trace = TransformerAdapter(checkpoint, max_length=16).predict("좋아")
            expected_label, expected_confidence = transformer.predict(checkpoint, ["좋아"], max_length=16)[0]
            self.assertEqual(trace.label, ("Negative", "Positive")[expected_label])
            self.assertAlmostEqual(trace.confidence, expected_confidence, places=5)
            self.assertEqual(len(trace.tensors["Attention layer 1"].shape), 4)
            torch.testing.assert_close(trace.tensors["Combined embeddings"],
                                       trace.tensors["Encoder hidden state 0"])
            torch.testing.assert_close(trace.tensors["Attention layer 1"].sum(dim=-1),
                                       torch.ones_like(trace.tensors["Attention layer 1"].sum(dim=-1)),
                                       atol=1e-5, rtol=1e-5)

    def test_git_lfs_pointer_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            pointer = Path(directory) / "weights.pt"
            pointer.write_text("version https://git-lfs.github.com/spec/v1\noid sha256:000\n")
            with self.assertRaisesRegex(FileNotFoundError, "Git LFS pointer"):
                check_weights(pointer)


if __name__ == "__main__":
    unittest.main()
