# Korean movie review sentiment project

This project compares a character LSTM trained from scratch with pretrained KLUE BERT on the Naver Sentiment Movie Corpus (NSMC). It asks how their validation macro-F1 gap changes as labeled training data grows from 500 to 8,000 reviews. A character n-gram Naive Bayes model provides a reference score.

## Start here

| Location | What to read |
| --- | --- |
| [`Source/README.md`](Source/README.md) | Code map and entry points |
| [`Source/configs/`](Source/configs/) | Quick and full experiment budgets |
| [`docs/lstm_pipeline_walkthrough.md`](docs/lstm_pipeline_walkthrough.md) | Character LSTM path through one review |
| [`docs/transformer_pipeline_walkthrough.md`](docs/transformer_pipeline_walkthrough.md) | KLUE BERT path through the same review |
| [`docs/inference_app.md`](docs/inference_app.md) | Run the interactive local inference app |
| [`submission/README.md`](submission/README.md) | Paper, figures, presentation, and result provenance |

## Run

Run from the project root. The setup script creates `.sentiment-env` and installs PyTorch for the detected accelerator.

```bash
bash scripts/setup_env.sh
bash scripts/run_all.sh quick
bash scripts/run_all.sh full
PYTHONPATH=Source/src .sentiment-env/bin/python -m unittest discover -s Source/tests -v
```

`quick` checks the pipeline with a small budget; `full` trains the five-size, five-seed validation grid. Both require access to pretrained `klue/bert-base`. The older `scripts/*.csh` commands remain available for the established C-shell setup. See [`Source/README.md`](Source/README.md) for direct module commands.

## Data and evidence boundary

The balanced, frozen splits contain 8,000 training, 2,000 validation, and 2,000 held-out test reviews. Ordinary runs verify hashes in [`Source/data/dataset_manifest.json`](Source/data/dataset_manifest.json); they do not regenerate existing splits. Do not edit the upstream NSMC submodule.

The submission uses a completed validation grid plus a separate LSTM tuning run. The original 32/64 LSTM supplies the five-size curve; the tuned 128/128 two-layer model was verified at 8,000 reviews. Neither set of validation scores is a held-out test result. Final test scoring is a separate, one-time command after settings are frozen; see [`submission/README.md`](submission/README.md).
