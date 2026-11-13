# Paper and presentation

`main.tex` is the project paper. Its validation and test tables are generated from completed run artifacts; quick-mode tables are explicitly interim. `RESULTS_PROVENANCE.md` records the source run and split hashes. `presentation.md` is a slide-by-slide presentation draft with explicit pending results.

From the project root, after `MODE=quick` or `MODE=full` completes:

```bash
PYTHONPATH=Source/src python -m sentiment_project.paper_export Source/results/<run-id>
bash submission/scripts/build.sh
```

The exporter rejects incomplete grids and changed splits. After a completed full pretrained run, `sentiment_project.final_evaluate` scores the held-out test once and re-exports test metrics, confusion counts, times, and subgroup scores. Fill in manual notes for the 40 selected errors and revise the discussion and presentation before submission. The current PDF contains only local quick-mode validation evidence; it does not contain a pretrained Transformer or held-out result.
