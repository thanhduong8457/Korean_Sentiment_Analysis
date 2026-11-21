# Source layout

Run commands from the repository root. `run_everything.sh` is the supported quick, local, and full entry point; it sets `PYTHONPATH=Source/src` and calls `sentiment_project.run_pipeline`.

| Path | Responsibility |
| --- | --- |
| `src/sentiment_project/data/` | Acquire the pinned NSMC submodule, prepare balanced splits, and write `data/dataset_manifest.json`. |
| `src/sentiment_project/models/` | Character n-gram baseline, character LSTM, and pretrained Transformer. |
| `src/sentiment_project/evaluation/` | Nested learning curves, lexical review groups, and one held-out test pass. |
| `src/sentiment_project/reporting/` | Validate completed runs and export LaTeX result tables. |
| `src/sentiment_project/run_pipeline.py` | Audit inputs, run the configured stages, and write run manifests. |
| `configs/`, `tests/`, `data/`, `results/` | Run budgets, unit checks, NSMC and split provenance, and ignored experiment outputs. |

`scripts/embedding.py` is a separate embedding example; it is not part of the sentiment pipeline. Run `PYTHONPATH=Source/src python -m unittest discover -s Source/tests -v` after code changes. Preserve `data/{train,validation,test}.tsv` during routine development; the dataset manifest records their hashes.
