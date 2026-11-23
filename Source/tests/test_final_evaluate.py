import json
import tempfile
import unittest
from pathlib import Path

from sentiment_project.evaluation.final_evaluate import record, validate_full_run


class FinalEvaluationChecks(unittest.TestCase):
    def test_quick_run_cannot_open_test_gate(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "manifest.json").write_text(json.dumps({"mode": "quick", "status": "complete_validation_only"}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "completed full run"):
                validate_full_run(Path(directory))

    def test_changed_dataset_manifest_blocks_final_test(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "manifest.json").write_text(json.dumps({
                "mode": "full", "status": "complete_validation_only", "transformer": {"pretrained": True},
                "split_sha256": {}, "dataset_manifest_sha256": "0" * 64}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Dataset manifest changed"):
                validate_full_run(Path(directory))

    def test_changed_nested_model_code_blocks_final_test(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "manifest.json").write_text(json.dumps({
                "mode": "full", "status": "complete_validation_only", "transformer": {"pretrained": True},
                "split_sha256": {}, "code_sha256": {"models/lstm.py": "0" * 64}}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "changed after training"):
                validate_full_run(Path(directory))

    def test_gru_run_requires_its_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "manifest.json").write_text(json.dumps({
                "mode": "full", "status": "complete_validation_only", "transformer": {"pretrained": True},
                "stages": ["baseline", "lstm", "gru", "transformer"],
                "split_sha256": {}, "code_sha256": {},
                "config": {"seeds": [2028], "train_sizes": [500]},
            }), encoding="utf-8")
            for name in ("lstm_learning_curve_runs.csv", "gru_learning_curve_runs.csv", "transformer_runs.csv"):
                (root / name).write_text("seed,train_size\n2028,500\n", encoding="utf-8")
            (root / "checkpoints").mkdir()
            (root / "checkpoints" / "lstm_seed_2028.pt").touch()
            with self.assertRaisesRegex(ValueError, "Missing GRU checkpoint"):
                validate_full_run(root)

    def test_confusion_counts(self):
        rows = [{"label": label} for label in ("0", "0", "1", "1")]
        result = record("LSTM", 1, rows, [0, 1, 1, 1], 2.0, 0.1)
        self.assertEqual((result["tn"], result["fp"], result["fn"], result["tp"]), (1, 1, 0, 2))
        self.assertEqual(result["accuracy"], 0.75)


if __name__ == "__main__":
    unittest.main()
