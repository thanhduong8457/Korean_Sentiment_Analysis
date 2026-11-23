# Paper and presentation

`main.tex` is the project paper. Its validation and test tables are generated from completed run artifacts. `RESULTS_PROVENANCE.md` records the source run and split hashes. `presentation.md` documents the current 14-slide deck, `full_pipeline_presentation_2026-11-23.pptx`.

From the project root, `csh scripts/run_all.csh quick` or `csh scripts/run_all.csh full` exports the completed validation run automatically. To export an existing completed run manually:

```bash
PYTHONPATH=Source/src python -m sentiment_project.reporting.paper_export Source/results/<run-id>
bash submission/scripts/build.sh
```

The exporter rejects incomplete grids and changed splits. After a completed full pretrained run, `sentiment_project.evaluation.final_evaluate` scores the held-out test once and re-exports test metrics, confusion counts, times, and subgroup scores. Fill in manual notes for the 40 selected errors and revise the discussion and presentation before submission.

The current paper and deck use the completed full run `full_20261123T020815435404Z`: five seeds, five nested sizes, and 25 configurations for each neural model. They include dual learning curves, paired BERT-minus-LSTM gaps, speed-quality plots, and five-seed averaged validation confusion matrices. No held-out test, subgroup, or manually reviewed error result is claimed.

To regenerate the figures, appendix table, and presentation from the saved artifacts and checkpoints:

```bash
pip install -r submission/requirements.txt
PYTHONPATH=Source/src .sentiment-env/bin/python submission/scripts/generate_submission.py \
  Source/results/full_20261123T020815435404Z --device auto
bash submission/scripts/build.sh
```

The generator reads the completed grid, re-evaluates saved 8,000-review checkpoints on validation only, and writes vector/PDF paper figures, PNG slide figures, a paired seed appendix, and the PPTX deck. It neither retrains models nor opens the held-out test file.
