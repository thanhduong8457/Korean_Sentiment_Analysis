import unittest
import json
import shutil
import tempfile
from pathlib import Path
from unittest.mock import patch

from sentiment_project import run_pipeline
from sentiment_project.run_pipeline import config_for


class ConfigChecks(unittest.TestCase):
    def test_frozen_code_paths_exist(self):
        package = Path(run_pipeline.__file__).parent
        self.assertTrue(all((package / name).is_file() for name in run_pipeline.FROZEN_FILES))

    def test_local_mode_has_small_pretrained_cpu_budget(self):
        config = config_for("local")
        self.assertEqual(config["device"], "cpu")
        self.assertEqual(config["transformer_model"], "klue/bert-base")
        self.assertEqual(config["train_sizes"], [500])
        self.assertEqual(len(config["seeds"]), 2)

    def test_missing_pretrained_model_stops_before_split_audit(self):
        with patch("huggingface_hub.model_info", side_effect=OSError("offline")), \
             patch.object(run_pipeline, "audit_splits") as audit:
            with self.assertRaisesRegex(RuntimeError, "Cannot access pretrained"):
                run_pipeline.main("local")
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


if __name__ == "__main__":
    unittest.main()
