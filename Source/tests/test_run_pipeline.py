import unittest
import json
import shutil
import tempfile
from pathlib import Path
from unittest.mock import patch

from sentiment_project import run_pipeline
from sentiment_project.run_pipeline import config_for


class ConfigChecks(unittest.TestCase):
    def test_separate_stage_records_completion_and_refuses_repeat(self):
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(run_pipeline, "ensure_splits"), \
             patch.object(run_pipeline, "audit_splits", return_value={"train": "a", "validation": "b", "test": "c"}), \
             patch.object(run_pipeline.baseline, "load", return_value=[]), \
             patch.object(run_pipeline.baseline, "fit", return_value=object()), \
             patch.object(run_pipeline.baseline, "evaluate", return_value=(0.5, 0.5, [])):
            run_dir = Path(directory) / "run"
            run_pipeline.run_stage("quick", "baseline", run_dir)
            manifest = json.loads((run_dir / "manifest.json").read_text())
            self.assertEqual(manifest["stages"], ["baseline"])
            self.assertEqual(manifest["status"], "running")
            with self.assertRaisesRegex(ValueError, "already completed"):
                run_pipeline.run_stage("quick", "baseline", run_dir)
            manifest["stages"] = ["baseline", "lstm", "transformer"]
            (run_dir / "manifest.json").write_text(json.dumps(manifest))
            with patch.object(run_pipeline.paper_export, "export") as export:
                run_pipeline.run_stage("quick", "report", run_dir)
                export.assert_called_once_with(run_dir)
            self.assertEqual(json.loads((run_dir / "manifest.json").read_text())["status"], "complete_validation_only")

    def test_frozen_code_paths_exist(self):
        package = Path(run_pipeline.__file__).parent
        self.assertTrue(all((package / name).is_file() for name in run_pipeline.FROZEN_FILES))

    def test_quick_mode_has_small_pretrained_cpu_budget(self):
        config = config_for("quick")
        self.assertEqual(config["device"], "cpu")
        self.assertEqual(config["transformer_model"], "klue/bert-base")
        self.assertEqual(config["mixed_precision"], "auto")
        self.assertEqual(config["train_sizes"], [500, 1000])
        self.assertEqual(len(config["seeds"]), 2)
        with self.assertRaisesRegex(ValueError, "quick or full"):
            config_for("local")

    def test_missing_pretrained_model_stops_before_split_audit(self):
        with patch("huggingface_hub.model_info", side_effect=OSError("offline")), \
             patch.object(run_pipeline, "audit_splits") as audit:
            with self.assertRaisesRegex(RuntimeError, "Cannot access pretrained"):
                run_pipeline.main("quick")
            audit.assert_not_called()

    def test_split_audit_rejects_manifest_hash_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory) / "data"
            data.mkdir()
            for name in ("train", "validation", "test"):
                shutil.copy2(run_pipeline.SOURCE / "data" / f"{name}.tsv", data)
            manifest = json.loads((run_pipeline.SOURCE / "data/dataset_manifest.json").read_text())
            manifest["splits"]["train"]["sha256"] = "0" * 64
            (data / "dataset_manifest.json").write_text(json.dumps(manifest))
            with patch.object(run_pipeline, "SOURCE", Path(directory)):
                with self.assertRaisesRegex(ValueError, "differ from dataset_manifest"):
                    run_pipeline.audit_splits()

    def test_split_audit_explains_incomplete_data(self):
        with patch.object(run_pipeline.baseline, "load", return_value=[]):
            with self.assertRaisesRegex(ValueError, "train split has 0 rows; expected 8000"):
                run_pipeline.audit_splits()


if __name__ == "__main__":
    unittest.main()
