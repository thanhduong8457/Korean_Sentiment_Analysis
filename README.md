# Korean Sentiment Analysis Term Project

Project layout: `Source/src/sentiment_project/` groups data preparation, models, evaluation, reporting, and the pipeline; `Source/tests/` contains unit tests. `Source/data/` holds generated splits and the NSMC submodule, while `submission/` holds the proposal and LaTeX paper. `scripts/` contains C-shell entry points. See [Source/README.md](Source/README.md) for the module map.

Ask your own question, and answer it by combining the techniques you learned in this course
Topic proposal template (Word format):
1. Research question 
2. Why this question is interesting 
3. Data source and how you will obtain it
Source: [URL or dataset name]
Expected data size: about N items
Availability confirmed: yes / no
4. Techniques to use (at least 2)
Technique 1: [name] - why this technique
Technique 2: [name] - why this technique
5. Expected output (how you will present the results)

## Logistics and schedule

- Submission deadline: Tuesday, November 24, 2026 (Week 13), by 11:59 PM.
- Presentations: Weeks 14 and 15, 20 minutes per team.

## Experimental guidelines

- Results must directly answer the proposed research questions.
- Core methodology must rely on techniques covered in class.
- Explain label definitions and how ground truth was verified. Keep train, validation, and test splits separate; do not use the test set for model selection or tuning.
- Compare models on identical test data and metrics. State relevant differences, including pretrained weights. Run multiple random seeds and report the mean and standard deviation.
- Go beyond accuracy: analyze errors, limitations, and the factors driving the results.

## Evaluation rubric

| Criterion | Weight | Key requirement |
| --- | ---: | --- |
| Creativity of question | 30% | Originality and interest of the research topic |
| Appropriate use of techniques | 30% | Correct application of course methods and experimental setup |
| Interpretation of results | 25% | Meaningful analysis, error discussion, and limitations |
| Presentation and delivery | 15% | Clear, structured, easy-to-follow delivery |

## Lecturer feedback on the proposal

> Your proposal is well structured, and the research question is appropriate for the term project. Your current experimental design is already sufficient, but I would like to suggest one additional experiment. The performance difference between LSTM and pretrained Transformer models may vary depending on the amount of training data available. I think it would be very interesting to investigate how the performance gap between the two models changes as you vary the size of the training dataset.

Suggested extension: train both models at several training-set sizes, evaluate each on the same fixed test set, and plot the difference in performance against training-set size. The lecturer described this as an addition to an already sufficient design.

## Reproducible workflow

Run commands from this directory. Keep `Source/data/{train,validation,test}.tsv` unchanged; the runner checks their counts, balance, and SHA-256 hashes. Python dependencies are PyTorch, Transformers, Hugging Face Hub, and Tokenizers. Use the portable setup below to install a PyTorch build suited to the machine's accelerator and verify Hugging Face access to `klue/bert-base`.

### Portable setup (macOS and Linux/WSL)

The Bash setup creates an ignored project-local environment (using standard `venv`, or Conda when the OS Python lacks `venv`). It installs CUDA-enabled PyTorch on an NVIDIA Linux/WSL host, Apple-compatible PyTorch on macOS, and CPU PyTorch on Linux without NVIDIA. Override `PYTHON_BOOTSTRAP` if `python3` is not the interpreter to use.

```bash
bash scripts/setup_env.sh
bash scripts/run_all.sh quick
bash scripts/run_all.sh full
```

The runner selects CUDA first, then Apple MPS, then CPU when full mode uses `device: auto`. On CUDA, Transformer training and evaluation use automatic mixed precision, Tensor Core-friendly padding, and all detected logical CPU threads unless `OMP_NUM_THREADS` is set. The run manifest records the resolved device, accelerator, memory, CUDA runtime, and thread count. To force a backend, pass `--device cuda`, `--device mps`, or `--device cpu` to `scripts/run_all.sh`.

### NSMC checkout and split preparation

`Source/data/nsmc/` is pinned to upstream commit `cc0670e872d4ac27bfe36c87456783004b39ef6c`. A new Git checkout can initialize it with `git submodule update --init Source/data/nsmc`. If all three split TSVs are absent, `Source/run_everything.sh` calls `data.prepare_data`, which initializes the submodule or clones that pinned revision when project Git metadata is unavailable. A partial split set stops with an error rather than replacing existing files. Direct `PYTHONPATH=Source/src python3 -m sentiment_project.data.prepare_data` deliberately regenerates all three splits after ensuring NSMC is present. This requires Git and GitHub access only when the dataset checkout is missing.

`Source/data/dataset_manifest.json` records the NSMC URL, license note, pinned revision, source-file hashes and usable row counts, preparation rules and seed, and each split's size, label counts, and SHA-256. Preparation writes it after the splits; an ordinary pipeline run creates it from existing splits if absent, without rewriting the TSVs. The runner checks split hashes against the manifest before training.

The Git repository tracks NSMC as a submodule. `.gitignore` excludes generated splits, checkpoints, run directories, and exported paper tables, so a fresh clone prepares the fixed splits on its first pipeline run.

```sh
csh scripts/run_all.csh quick
# On the Hugging Face-enabled machine, with the same project and fixed TSV files:
csh scripts/run_all.csh full
```

`run_all.csh` checks access to pretrained `klue/bert-base`, then runs `baseline.csh`, `lstm.csh`, and `transformer.csh` in order. It stops on the first failure and exports the completed run's validation table to `submission/tables/validation_results.tex` with provenance in `submission/RESULTS_PROVENANCE.md`. It does not compile the PDF or score the held-out test set. Each model script accepts `quick` or `full`, for example `csh scripts/lstm.csh quick`; standalone runs get their own directory and do not export a paper table. Pass `--device cpu|auto|cuda|mps` after the mode to override the configured device. A shared `SENTIMENT_RUN_DIR` lets separate invocations write to the same run; run the stages in order before exporting.

`scripts/run_all.sh` and `Source/run_everything.sh` are the portable entry points. The legacy C-shell scripts remain available for an existing macOS setup with `csh`. Set `PYTHON` to override the selected interpreter or `OMP_NUM_THREADS` to cap CPU use.

Quick mode uses CPU, one LSTM epoch, two seeds, and 500/1,000-review subsets. It audits splits, runs the baseline and LSTM, executes the unit tests, then fine-tunes real pretrained `klue/bert-base` for one epoch on the same subsets with batch size 4 and 96-token truncation. It saves LSTM and Transformer checkpoints and exports an interim validation table. The synthetic Transformer unit test still checks code paths, but its random weights supply no research result. Quick scores do not complete the full comparison or open the held-out test gate. The runner checks Hugging Face model metadata, tokenizer, and weights before training; access to `klue/bert-base` is required.

Full mode trains the LSTM for 20 epochs and fine-tunes pretrained `klue/bert-base` for three epochs on balanced nested sizes 500, 1,000, 2,000, 4,000, and 8,000 under seeds 2028–2032. Both use the same fixed 2,000-review validation set. It records the resolved Hugging Face revision, split and code hashes, checkpoints, per-run CSVs, and a generated paper table in `Source/results/full_<timestamp>/`. Expect 25 runs per neural model, substantial compute, and several gigabytes for model cache and checkpoints. The full runner never scores the held-out test.

After checking the full manifest says `complete_validation_only` and freezing the settings, score the held-out split once:

```bash
PYTHONPATH=Source/src python -m sentiment_project.evaluation.final_evaluate Source/results/<full-run>
bash submission/scripts/build.sh
```

`final_evaluate` requires a completed pretrained run and unchanged split/code hashes. It writes mean and standard deviation, confusion counts, training/inference times, lexical negation/contrast subgroup counts and scores, and 40 error candidates. It refuses a second evaluation in the same run directory. Manually annotate those candidates before interpreting failure types; subgroup flags are heuristics and overlapping groups are descriptive. The paper exporter fills the LaTeX tables only from completed runs. Review `submission/RESULTS_PROVENANCE.md` and `submission/README.md` before sharing results. A presentation draft is in `submission/` and must be updated with full-run measurements and reviewed examples.

## Data and model details

`data/prepare_data.py` (run only if deliberately regenerating the frozen splits) removes empty reviews, conflicting labels, and exact cross-split duplicates; seed 2027 yields balanced 8,000/2,000/2,000 files. NSMC labels 0/1 derive from negative/positive ratings. Rating-derived labels can disagree with the text. The standard-library baseline is a character n-gram Naive Bayes classifier. The LSTM uses train-only character vocabulary, 32-dimensional learned embeddings, a 64-unit hidden state, and validation macro-F1 checkpoint selection. The Transformer uses its own tokenizer and pretrained Korean encoder. Compare complete systems, including the advantage and cost of pretraining.

Run focused tests with `PYTHONPATH=Source/src python -m unittest discover -s Source/tests -v`. Python uses four-space indentation and `snake_case`; no formatter or linter is configured.
