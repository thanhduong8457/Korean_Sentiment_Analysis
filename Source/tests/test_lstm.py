"""Small checks for the LSTM pilot; run after training."""

import unittest
import os

import torch

from sentiment_project.models.baseline import load
from sentiment_project.evaluation.learning_curve import nested_subsets
from sentiment_project.models.lstm import (CHECKPOINT, PAD, UNK, SentimentLSTM, build_vocab,
                                           collate, encode, load_checkpoint, scores)


class LSTMChecks(unittest.TestCase):
    def test_nested_samples_vary_by_seed(self):
        rows = [{"id": str(i), "label": str(i % 2)} for i in range(20)]
        first = nested_subsets(rows, (4, 8, 20), 1)
        second = nested_subsets(rows, (4, 8, 20), 2)
        for sample in (first, second):
            self.assertLessEqual({r["id"] for r in sample[4]}, {r["id"] for r in sample[8]})
            self.assertLessEqual({r["id"] for r in sample[8]}, {r["id"] for r in sample[20]})
            self.assertTrue(all(sum(r["label"] == "0" for r in sample[n]) == n // 2 for n in sample))
        self.assertNotEqual({r["id"] for r in first[4]}, {r["id"] for r in second[4]})

    def test_train_only_vocabulary_and_unknown(self):
        vocab = build_vocab([{"document": "안 좋아!"}])
        self.assertEqual(encode("새", vocab), [UNK])
        self.assertIn(" ", vocab)
        self.assertIn("!", vocab)
        self.assertNotIn(PAD, vocab.values())

    def test_padding_lengths_and_labels(self):
        vocab = build_vocab([{"document": "좋아!"}, {"document": "별로"}])
        tokens, lengths, labels = collate([{"document": "좋아!", "label": "1"},
                                           {"document": "별로", "label": "0"}], vocab)
        self.assertEqual(tokens.shape, (2, 3))
        self.assertEqual(lengths.tolist(), [3, 2])
        self.assertEqual(tokens[1, 2].item(), PAD)
        self.assertEqual(labels.tolist(), [1, 0])

    def test_metrics(self):
        accuracy, macro_f1 = scores([0, 0, 1, 1], [0, 1, 1, 1])
        self.assertAlmostEqual(accuracy, 0.75)
        self.assertAlmostEqual(macro_f1, (2 / 3 + 0.8) / 2)

    def test_tunable_lstm_shapes(self):
        tokens = torch.tensor([[2, 3, 4], [2, 3, PAD]])
        lengths = torch.tensor([3, 2])
        for layers, bidirectional, dropout in ((1, False, 0.0), (1, True, 0.2), (2, True, 0.3)):
            model = SentimentLSTM(10, embedding_size=8, hidden_size=6, num_layers=layers,
                                  bidirectional=bidirectional, dropout=dropout)
            self.assertEqual(model(tokens, lengths).shape, (2, 2))
            self.assertEqual(model.classifier.in_features, 12 if bidirectional else 6)

    def test_saved_model_ignores_extra_padding(self):
        model, saved = load_checkpoint(os.environ.get("SENTIMENT_CHECKPOINT", CHECKPOINT))
        training_rows = {row["id"]: row for row in load("train")}
        validation_rows = {row["id"]: row for row in load("validation")}
        self.assertEqual(len(saved["train_ids"]), 1000)
        self.assertEqual(len(saved["validation_ids"]), 200)
        self.assertEqual({training_rows[row_id]["label"] for row_id in saved["train_ids"]}, {"0", "1"})
        self.assertTrue(all(row_id in validation_rows for row_id in saved["validation_ids"]))
        self.assertEqual(saved["vocab"], build_vocab([training_rows[row_id] for row_id in saved["train_ids"]]))
        tokens, lengths, _ = collate([{"document": "재미있어요!", "label": "1"}], saved["vocab"])
        with torch.no_grad():
            original = model(tokens, lengths)
            padded = model(torch.nn.functional.pad(tokens, (0, 5)), lengths)
        torch.testing.assert_close(original, padded)
        self.assertEqual(original.shape, (1, 2))
        self.assertEqual(saved["seed"], 2028)


if __name__ == "__main__":
    unittest.main()
