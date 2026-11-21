import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import json
import shutil

from sentiment_project import run_pipeline
from sentiment_project.data import prepare_data


class DatasetSetupChecks(unittest.TestCase):
    def test_manifest_records_current_sources_and_splits(self):
        project = prepare_data.ROOT
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "Source/data"
            data.mkdir(parents=True)
            (data / "nsmc").symlink_to(project / "Source/data/nsmc", target_is_directory=True)
            for name in ("train", "validation", "test"):
                shutil.copy2(project / "Source/data" / f"{name}.tsv", data)
            with patch.object(prepare_data, "ROOT", root), \
                 patch.object(prepare_data, "OUT", data), \
                 patch.object(prepare_data, "MANIFEST", data / "dataset_manifest.json"):
                manifest = prepare_data.write_manifest()
            self.assertEqual(manifest["source"]["git_revision"], prepare_data.NSMC_REVISION)
            self.assertEqual(manifest["preparation"]["script"], "Source/src/sentiment_project/data/prepare_data.py")
            self.assertEqual(manifest["splits"]["train"]["labels"], {"0": 4000, "1": 4000})
            self.assertEqual(json.loads((data / "dataset_manifest.json").read_text()), manifest)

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
