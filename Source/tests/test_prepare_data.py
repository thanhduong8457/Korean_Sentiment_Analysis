import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from sentiment_project import prepare_data, run_pipeline


class DatasetSetupChecks(unittest.TestCase):
    def test_missing_dataset_is_cloned_at_frozen_revision(self):
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(prepare_data, "ROOT", Path(directory)), \
             patch.object(prepare_data, "OUT", Path(directory) / "Source/data"), \
             patch.object(prepare_data.subprocess, "run") as run, \
             patch.object(prepare_data.subprocess, "check_output", return_value=prepare_data.NSMC_REVISION):
            repo = Path(directory) / "Source/data/nsmc"

            def create_sources(*args, **kwargs):
                repo.mkdir(parents=True, exist_ok=True)
                for name in ("ratings_train.txt", "ratings_test.txt"):
                    (repo / name).touch()

            run.side_effect = create_sources
            prepare_data.ensure_nsmc()
            self.assertEqual(run.call_args_list[0].args[0][:3], ["git", "clone", prepare_data.NSMC_URL])
            self.assertEqual(run.call_args_list[1].args[0][-1], prepare_data.NSMC_REVISION)

    def test_partial_splits_are_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(run_pipeline, "SOURCE", Path(directory)), \
             patch.object(run_pipeline.prepare_data, "main") as prepare:
            data = Path(directory) / "data"
            data.mkdir()
            (data / "train.tsv").touch()
            with self.assertRaisesRegex(FileNotFoundError, "Only some fixed splits"):
                run_pipeline.ensure_splits()
            prepare.assert_not_called()

    def test_git_checkout_initializes_submodule(self):
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(prepare_data, "ROOT", Path(directory)), \
             patch.object(prepare_data, "OUT", Path(directory) / "Source/data"), \
             patch.object(prepare_data.subprocess, "run") as run, \
             patch.object(prepare_data.subprocess, "check_output", return_value=prepare_data.NSMC_REVISION):
            (Path(directory) / ".git").mkdir()
            repo = Path(directory) / "Source/data/nsmc"
            repo.mkdir(parents=True)

            def create_sources(*args, **kwargs):
                for name in ("ratings_train.txt", "ratings_test.txt"):
                    (repo / name).touch()

            run.side_effect = create_sources
            prepare_data.ensure_nsmc()
            self.assertEqual(run.call_args.args[0], ["git", "submodule", "update", "--init", "--", "Source/data/nsmc"])

    def test_missing_splits_trigger_preparation(self):
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(run_pipeline, "SOURCE", Path(directory)), \
             patch.object(run_pipeline.prepare_data, "main") as prepare:
            run_pipeline.ensure_splits()
            prepare.assert_called_once()


if __name__ == "__main__":
    unittest.main()
