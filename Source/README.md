# Source layout

Run `bash scripts/run_all.sh quick` or `bash scripts/run_all.sh full` from the project root. The Bash runner selects CUDA, MPS, or CPU and exports validation results. The C-shell scripts remain as legacy entry points.

| Path | Responsibility |
| --- | --- |
| `src/sentiment_project/data/` | Acquire the pinned NSMC submodule, prepare balanced splits, and write `data/dataset_manifest.json`. |
| `src/sentiment_project/models/` | Character n-gram baseline, character LSTM, and pretrained Transformer. |
| `src/sentiment_project/evaluation/` | Nested learning curves, lexical review groups, and one held-out test pass. |
| `src/sentiment_project/reporting/` | Validate completed runs and export LaTeX result tables. |
| `src/sentiment_project/run_pipeline.py` | Audit inputs, run the configured stages, and write run manifests. |
| `../submission/scripts/generate_submission.py` | Regenerate figures, tables, and a separate 15-slide validation draft from saved artifacts. |
| `../scripts/*.csh` | Legacy stage-by-stage entry points. |
| `configs/`, `tests/`, `data/`, `results/` | Run budgets, unit checks, NSMC and split provenance, and saved experiment outputs. |

Run `PYTHONPATH=Source/src .sentiment-env/bin/python -m unittest discover -s Source/tests -v` after code changes. Preserve `data/{train,validation,test}.tsv` during routine development; the dataset manifest records their hashes. Model and evaluation source hashes are also stored in each run manifest, so changing those files invalidates an existing run for final test scoring.
