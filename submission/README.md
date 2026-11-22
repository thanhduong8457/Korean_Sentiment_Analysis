# Paper and presentation

`main.tex` is the project paper. Its validation and test tables are generated from completed run artifacts; quick-mode tables are explicitly interim. `RESULTS_PROVENANCE.md` records the source run and split hashes. `presentation.md` is a slide-by-slide presentation draft with explicit pending results.

From the project root, `csh scripts/run_all.csh quick` or `csh scripts/run_all.csh full` exports the completed validation run automatically. To export an existing completed run manually:

```bash
PYTHONPATH=Source/src python -m sentiment_project.reporting.paper_export Source/results/<run-id>
bash submission/scripts/build.sh
```

The exporter rejects incomplete grids and changed splits. After a completed full pretrained run, `sentiment_project.evaluation.final_evaluate` scores the held-out test once and re-exports test metrics, confusion counts, times, and subgroup scores. Fill in manual notes for the 40 selected errors and revise the discussion and presentation before submission.

The current paper combines the completed five-seed, 20-epoch LSTM learning curve (`lstm_validation_20261118`) with the two-seed, one-epoch local neural comparison (`local_20261113T143936521553Z`). It includes real pretrained KLUE BERT validation results at 500 training reviews, validation confusion matrices, and training-time plots. No held-out test results or epoch-level loss histories are available. The earlier quick and pilot results are labeled execution checks.

To reproduce this combined validation report from the saved artifacts and checkpoints:

```bash
conda activate LSTM
python submission/scripts/update_results.py
bash submission/scripts/build.sh
```

The script verifies split hashes and the LSTM learning-curve source hashes, re-evaluates saved checkpoints on validation only, and checks that predictions reproduce the recorded metrics. It writes figures as LaTeX plots, CSV metrics and predictions, and a provenance manifest under `result_artifacts/`. It neither retrains neural models nor opens the held-out test file. Run it after a single-run `paper_export` if retaining this combined report, because that exporter replaces the main validation table.
