# Paper and presentation

`main.tex` is the project paper. Its validation and test tables come from completed run artifacts. `RESULTS_PROVENANCE.md` records the source runs and split hashes. [`full_presentation_20_slides_with_appendix_architecture_verified_2026-11-30.pptx`](full_presentation_20_slides_with_appendix_architecture_verified_2026-11-30.pptx) is the current 20-slide main presentation with a 20-slide technical appendix. Slides 9 and 10 explain the tuned LSTM and KLUE BERT architectures. All slides have speaker notes, also available in [`speaker_transcript_architecture_2026-11-30.md`](speaker_transcript_architecture_2026-11-30.md). See the [current slide outline](presentation_20_slide_outline.md).

From the project root, `csh scripts/run_all.csh quick` or `csh scripts/run_all.csh full` exports the completed validation run automatically. To export an existing completed run manually:

```bash
PYTHONPATH=Source/src .sentiment-env/bin/python -m sentiment_project.reporting.paper_export Source/results/<run-id>
bash submission/scripts/build.sh
```

The exporter rejects incomplete grids and changed splits. After a completed full pretrained run, `sentiment_project.evaluation.final_evaluate` scores the held-out test once and re-exports test metrics, confusion counts, times, and subgroup scores. Fill in manual notes for the 40 selected errors and revise the discussion and presentation before submission.

The current paper and deck use completed full run `full_20261123T074630772593Z` and validation-only LSTM tuning run `lstm_tuning_20261123T141858186204Z`. The full run has five seeds, five nested sizes, and 25 configurations for each neural model. The tuning run screens 12 LSTM settings and verifies three finalists over five seeds. No held-out test, subgroup, or manually reviewed error result is claimed.

The exported figures and tables are available in this checkout. The two source run directories named above are **not** available locally, so regeneration requires restoring them first. Then regenerate the figures, appendix table, and a separate 15-slide validation draft:

```bash
bash scripts/setup_env.sh
PYTHONPATH=Source/src .sentiment-env/bin/python submission/scripts/generate_submission.py \
  Source/results/full_20261123T074630772593Z \
  --tuning-dir Source/results/lstm_tuning_20261123T141858186204Z --device auto
bash submission/scripts/build.sh
```

The generator reads the completed grid, re-evaluates saved 8,000-review checkpoints on validation only, and writes paper figures, PNG slide figures, a paired seed appendix, and `validation_results_generated.pptx`. It does not overwrite the reviewed 39-slide deck, retrain models, or open the held-out test file.
