# Repository Guidelines

## Architecture & Project Layout

`Source/src/sentiment_project/` contains split preparation, a character n-gram baseline, the LSTM, pretrained Transformer fine-tuning, subgroup tagging, final evaluation, demo, and paper export. `Source/tests/` holds `unittest` checks; `Source/configs/` defines quick, local, and full budgets; `Source/results/` holds isolated runs. `Source/data/` holds generated NSMC splits, `dataset_manifest.json`, and the `nsmc/` submodule. `submission/` contains the LaTeX paper and presentation. Do not edit upstream NSMC files.

## Dependencies & Commands

Run from the project root. Use `PYTHONPATH=Source/src` for direct Python modules. The local `LSTM` Conda environment has PyTorch, Transformers, Tokenizers, and Hugging Face Hub. On the remote machine, install a PyTorch build for its accelerator and enable Hugging Face access to `klue/bert-base`.

- `MODE=quick bash Source/run_everything.sh`: audit splits, run baseline/LSTM validation and unit tests, then export an interim paper table. The Transformer test uses synthetic random weights only.
- `PYTHONPATH=Source/src python3 -m sentiment_project.prepare_data`: initialize the pinned NSMC checkout if missing, then regenerate all three splits intentionally. A pipeline run calls this only when all splits are absent.
- `MODE=local bash Source/run_everything.sh`: fine-tune real `klue/bert-base` with a small CPU budget on this Mac after restoring Hugging Face access; validation only.
- `MODE=full bash Source/run_everything.sh`: train 25 LSTM and 25 pretrained Transformer configurations, save full-size checkpoints, and export validation results. Run on the stronger machine.
- `PYTHONPATH=Source/src python -m sentiment_project.final_evaluate Source/results/<full-run>`: after freezing settings, score held-out test once and export final paper tables.
- `PYTHONPATH=Source/src python -m sentiment_project.demo Source/results/<full-run> '영화가 좋았어요'`: display both predictions.
- `bash submission/scripts/build.sh`: compile the paper PDF.
- `PYTHONPATH=Source/src python -m unittest discover -s Source/tests -v`: run focused unit tests.

## Coding & Testing

Use four spaces, `snake_case` functions and files, `UPPER_CASE` constants, and `main()` guards for scripts. Tests use `unittest` and `test_*` methods. Add a small check for new sampling, scoring, checkpoint, or export logic. No formatter or linter is configured.

## Experiment Integrity

Do not regenerate fixed splits during ordinary runs. The pipeline checks their hashes against `Source/data/dataset_manifest.json`. Fit vocabularies and tokenizers only as their model protocol requires; select checkpoints on validation. Keep seed, row ID, split hash, code hash, and pretrained model revision in run provenance. Never treat the synthetic Transformer fixture as a research result. The final evaluator refuses incomplete runs or a repeat test pass. Manually annotate the 40 sampled errors; negation and contrast flags are lexical cues, and small subgroups support descriptive claims only. Report mean and standard deviation, confusion counts, and time on the same hardware.

## Commits & Pull Requests

The project root has no Git history, so no commit convention is confirmed. Use a short imperative subject. PRs should describe the change, tests, and any altered split, seed, checkpoint, dependency, or result file.
