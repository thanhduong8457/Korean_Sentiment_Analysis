import tempfile
import unittest
from pathlib import Path

from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast

from sentiment_project.models.transformer import learning_curve, predict, train_once


class TransformerChecks(unittest.TestCase):
    def test_local_synthetic_model_wires_training_and_prediction(self):
        with tempfile.TemporaryDirectory() as directory:
            model_dir = Path(directory) / "synthetic"
            model_dir.mkdir()
            (model_dir / "vocab.txt").write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\n좋\n아\n싫\n어\n영\n화\n", encoding="utf-8")
            tokenizer = BertTokenizerFast(vocab_file=str(model_dir / "vocab.txt"), do_lower_case=False)
            tokenizer.save_pretrained(model_dir)
            BertForSequenceClassification(BertConfig(vocab_size=11, hidden_size=24, num_hidden_layers=1,
                                                       num_attention_heads=2, intermediate_size=48,
                                                       num_labels=2)).save_pretrained(model_dir)
            train = [{"document": text, "label": label} for text, label in
                     (("좋아", "1"), ("좋은 영화", "1"), ("싫어", "0"), ("싫은 영화", "0"))]
            checkpoint = Path(directory) / "checkpoint"
            result = train_once(train, train, tokenizer, str(model_dir), None, 2028, 1, 2,
                                2e-4, 16, "cpu", checkpoint)
            self.assertEqual(result[0], 1)
            self.assertTrue(0 <= result[2] <= 1)
            self.assertEqual(len(predict(checkpoint, ["좋아", "싫어"])), 2)
            output = Path(directory) / "curve"
            learning_curve(str(model_dir), None, (2028, 2029), (4,), 1, 64, 2e-4, 16,
                           "cpu", output, save_full_checkpoints=True)
            self.assertTrue((output / "transformer_summary.csv").is_file())
            self.assertTrue((output / "checkpoints" / "transformer_seed_2028" / "config.json").is_file())


if __name__ == "__main__":
    unittest.main()
