import unittest
from unittest.mock import patch

from sentiment_project import run_pipeline
from sentiment_project.run_pipeline import config_for


class ConfigChecks(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
