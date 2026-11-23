# Source layout

Run `csh scripts/run_all.csh quick` or `csh scripts/run_all.csh full` from the project root. `scripts/setup.csh` sets paths and selects Python; the model scripts invoke stages of `sentiment_project.run_pipeline`, and `run_all.csh` exports the validation report. `run_everything.sh` remains a compatible Bash entry point for the same Python pipeline.

| Path | Responsibility |
| --- | --- |
| `src/sentiment_project/data/` | Acquire the pinned NSMC submodule, prepare balanced splits, and write `data/dataset_manifest.json`. |
| `src/sentiment_project/models/` | Character n-gram baseline, character LSTM and GRU, and pretrained Transformer. |
| `src/sentiment_project/evaluation/` | Nested learning curves, lexical review groups, and one held-out test pass. |
| `src/sentiment_project/reporting/` | Validate completed runs and export LaTeX result tables. |
| `src/sentiment_project/run_pipeline.py` | Audit inputs, run the configured stages, and write run manifests. |
| `../scripts/*.csh` | Set up the environment, run each model stage, and export the completed report. |
| `configs/`, `tests/`, `data/`, `results/` | Run budgets, unit checks, NSMC and split provenance, and ignored experiment outputs. |

Run `PYTHONPATH=Source/src python -m unittest discover -s Source/tests -v` after code changes. Preserve `data/{train,validation,test}.tsv` during routine development; the dataset manifest records their hashes.

The LSTM and GRU stages use the same fixed train and validation splits, nested balanced subsets, seeds, 32-dimensional character embeddings, 64-unit hidden states, Adam learning rate 0.001, batch size 32, and configured epoch budget. Both select the best validation macro-F1 checkpoint at the largest training size for each seed. Compare `lstm_learning_curve_summary.csv` with `gru_learning_curve_summary.csv` in the same run directory; each contains validation accuracy and macro-F1 means and standard deviations by training size. Quick runs check the pipeline with two seeds and one epoch; use a full run for research conclusions.
