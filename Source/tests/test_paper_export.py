import json
import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from sentiment_project.reporting import paper_export
from sentiment_project.reporting.paper_export import export


class PaperExportTests(unittest.TestCase):
    def test_incomplete_run_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "manifest.json").write_text(json.dumps({"status": "running"}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "completed validation"):
                export(directory)

    def test_full_export_uses_only_completed_test_results(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run, submission = root / "full_fixture", root / "submission"
            submission.mkdir()
            run.mkdir()
            import hashlib
            hashes = {name: hashlib.sha256((paper_export.SOURCE / "data" / f"{name}.tsv").read_bytes()).hexdigest()
                      for name in ("train", "validation", "test")}
            (run / "manifest.json").write_text(json.dumps({"status": "complete_validation_only", "mode": "full",
                "device": "cpu", "split_sha256": hashes, "config": {"seeds": [1, 2], "train_sizes": [4],
                "epochs": 1, "transformer_epochs": 1}, "transformer": {"pretrained": True},
                "stages": ["baseline", "lstm", "gru", "transformer"]}), encoding="utf-8")
            (run / "baseline.json").write_text('{"val_accuracy": 0.5, "val_macro_f1": 0.5}')
            (run / "pilot.json").write_text('{"seed": 1, "val_accuracy": 0.5, "val_macro_f1": 0.5, "best_epoch": 1}')
            def write(name, fields, rows):
                with (run / name).open("w", newline="") as file:
                    writer = csv.DictWriter(file, fieldnames=fields)
                    writer.writeheader()
                    writer.writerows(rows)
            for prefix in ("lstm_learning_curve", "gru_learning_curve", "transformer"):
                run_name = prefix + "_runs.csv"
                summary_name = prefix + "_summary.csv"
                write(run_name, ["seed", "train_size", "val_accuracy", "val_macro_f1"],
                      [{"seed": seed, "train_size": 4, "val_accuracy": 0.5, "val_macro_f1": 0.5} for seed in (1, 2)])
                write(summary_name, ["train_size", "mean_val_accuracy", "sd_val_accuracy", "mean_val_macro_f1", "sd_val_macro_f1"],
                      [{"train_size": 4, "mean_val_accuracy": 0.5, "sd_val_accuracy": 0, "mean_val_macro_f1": 0.5, "sd_val_macro_f1": 0}])
            final = run / "final_test"
            final.mkdir()
            (final / "manifest.json").write_text('{"status": "complete"}')
            with (final / "summary.csv").open("w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=["model", "mean_accuracy", "sd_accuracy", "mean_macro_f1", "sd_macro_f1", "mean_train_seconds", "mean_test_infer_seconds"])
                writer.writeheader()
                for model in ("Naive Bayes", "LSTM", "GRU", "Transformer"):
                    writer.writerow(dict(model=model, mean_accuracy=.5, sd_accuracy="", mean_macro_f1=.5,
                                         sd_macro_f1="", mean_train_seconds=1, mean_test_infer_seconds=.1))
            with (final / "metrics.csv").open("w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=["model", "seed", "tn", "fp", "fn", "tp"])
                writer.writeheader()
                for model in ("LSTM", "GRU", "Transformer"):
                    writer.writerow(dict(model=model, seed=1, tn=1, fp=0, fn=0, tp=1))
            with (final / "subgroups.csv").open("w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=["model", "group", "n", "macro_f1"])
                writer.writeheader()
            with patch.object(paper_export, "SUBMISSION", submission):
                export(run)
            self.assertIn("KLUE BERT", (submission / "tables/validation_results.tex").read_text())
            self.assertIn("Character GRU", (submission / "tables/validation_results.tex").read_text())
            self.assertIn("Held-out test", (submission / "tables/test_results.tex").read_text())
            self.assertIn("GRU", (submission / "tables/test_results.tex").read_text())
            manifest = json.loads((run / "manifest.json").read_text())
            manifest["mode"] = "quick"
            (run / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with patch.object(paper_export, "SUBMISSION", submission):
                export(run)
            self.assertIn("KLUE BERT", (submission / "tables/validation_results.tex").read_text())


if __name__ == "__main__":
    unittest.main()
