# Paper and presentation

`main.tex` is the project paper. Its validation and test tables come from completed run artifacts. `RESULTS_PROVENANCE.md` records the source runs and split hashes. [`full_presentation_20_slides_with_appendix_architecture_verified_2026-11-30.pptx`](full_presentation_20_slides_with_appendix_architecture_verified_2026-11-30.pptx) is the current 20-slide main presentation with a 20-slide technical appendix. Slides 9 and 10 explain the tuned LSTM and KLUE BERT architectures. All slides have speaker notes, also available in [`speaker_transcript_architecture_2026-11-30.md`](speaker_transcript_architecture_2026-11-30.md). See the [current slide outline](presentation_20_slide_outline.md).

From the project root, `csh scripts/run_all.csh quick` or `csh scripts/run_all.csh full` exports the completed validation run automatically. To export an existing completed run manually:

```bash
PYTHONPATH=Source/src .sentiment-env/bin/python -m sentiment_project.reporting.paper_export Source/results/<run-id>
bash submission/scripts/build.sh
```

The exporter rejects incomplete grids and changed splits. The one-time evaluator has completed for `full_20261124T081245844929Z`; do not rerun it. Its `final_test/` directory contains test metrics, confusion counts, times, subgroup scores, and 40 error candidates. Fill in their manual notes before qualitative interpretation or submission.

The paper's one-time held-out table uses completed full run `full_20261124T081245844929Z` and its original full-grid LSTM, Naive Bayes, and KLUE BERT checkpoints. Its validation figures were generated earlier from `full_20261123T074630772593Z`; the recorded validation scores match the chosen final run. Separate tuning results come from `lstm_tuning_20261123T141858186204Z` and `lstm_verify_all_20261201T004247959561Z` and have no held-out score. The 40 sampled errors await manual review. The existing presentation has not been updated with held-out results.

The source runs are available locally. To regenerate the validation figures, appendix table, and a separate 15-slide validation draft:

```bash
bash scripts/setup_env.sh
PYTHONPATH=Source/src .sentiment-env/bin/python submission/scripts/generate_submission.py \
  Source/results/full_20261123T074630772593Z \
  --tuning-dir Source/results/lstm_tuning_20261123T141858186204Z --device auto
bash submission/scripts/build.sh
```

The generator reads the completed grid, re-evaluates saved 8,000-review checkpoints on validation only, and writes paper figures, PNG slide figures, a paired seed appendix, and `validation_results_generated.pptx`. It does not overwrite the reviewed 39-slide deck, retrain models, or open the held-out test file.
