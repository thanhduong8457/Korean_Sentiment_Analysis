# Source layout

Run `bash scripts/run_all.sh quick` or `bash scripts/run_all.sh full` from the project root. The Bash runner is portable across macOS and Linux/WSL, auto-selects CUDA, MPS, or CPU, and exports the validation report. The C-shell scripts remain as legacy entry points.

| Path | Responsibility |
| --- | --- |
| `src/sentiment_project/data/` | Acquire the pinned NSMC submodule, prepare balanced splits, and write `data/dataset_manifest.json`. |
| `src/sentiment_project/models/` | Character n-gram baseline, character LSTM, and pretrained Transformer. |
| `src/sentiment_project/evaluation/` | Nested learning curves, lexical review groups, and one held-out test pass. |
| `src/sentiment_project/reporting/` | Validate completed runs and export LaTeX result tables. |
| `src/sentiment_project/run_pipeline.py` | Audit inputs, run the configured stages, and write run manifests. |
| `../scripts/*.csh` | Set up the environment, run each model stage, and export the completed report. |
| `configs/`, `tests/`, `data/`, `results/` | Run budgets, unit checks, NSMC and split provenance, and ignored experiment outputs. |

Run `PYTHONPATH=Source/src python -m unittest discover -s Source/tests -v` after code changes. Preserve `data/{train,validation,test}.tsv` during routine development; the dataset manifest records their hashes.
