import tempfile
import unittest
from pathlib import Path

import torch

from sentiment_project.evaluation.learning_curve import train_once
from sentiment_project.models import gru, lstm


class GRUChecks(unittest.TestCase):
    def test_training_checkpoint_and_padding(self):
        rows = [{"id": str(i), "document": text, "label": label} for i, (text, label) in enumerate(
            (("좋아요", "1"), ("재미있어요", "1"), ("별로", "0"), ("싫어요", "0")))]
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "gru.pt"
            epoch, accuracy, macro_f1, _ = train_once(rows, rows, 2028, epochs=1,
                                                        checkpoint=checkpoint, model_class=gru.SentimentGRU)
            self.assertEqual(epoch, 1)
            self.assertTrue(0 <= accuracy <= 1 and 0 <= macro_f1 <= 1)
            model, saved = gru.load_checkpoint(checkpoint)
            self.assertEqual(saved["train_ids"], [row["id"] for row in rows])
            tokens, lengths, _ = lstm.collate(rows[:2], saved["vocab"])
            with torch.no_grad():
                original = model(tokens, lengths)
                padded = model(torch.nn.functional.pad(tokens, (0, 4)), lengths)
            torch.testing.assert_close(original, padded)
            self.assertEqual(original.shape, (2, 2))
