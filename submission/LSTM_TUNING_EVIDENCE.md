# LSTM tuning evidence (validation only)

The completed tuning run is `Source/results/lstm_tuning_20261123T141858186204Z/`. Its raw [manifest](../Source/results/lstm_tuning_20261123T141858186204Z/manifest.json), [screening CSV](../Source/results/lstm_tuning_20261123T141858186204Z/screening.csv), [verification CSV](../Source/results/lstm_tuning_20261123T141858186204Z/verification_runs.csv), and [summary CSV](../Source/results/lstm_tuning_20261123T141858186204Z/verification_summary.csv) are kept together. The invocation used for this saved run was:

```bash
PYTHONPATH=Source/src .sentiment-env/bin/python -m sentiment_project.evaluation.lstm_tuning --device auto
```

It selected CUDA on an NVIDIA GeForce RTX 5060 Ti (CUDA 13.2, PyTorch 2.14.1+cu132, Python 3.12.16). The run used the frozen 8,000 training and 2,000 validation reviews, batch size 32, at most 20 epochs, seed 2028 for screening, and seeds 2028–2032 for the three finalists. Validation macro-F1 selected the best epoch. The run manifest reports `complete_validation_only` and `test_scored: false`. Its train and validation hashes match `Source/data/dataset_manifest.json` and the local split files; the test hash matches the frozen manifest without reading test examples.

The manifest's `code_sha256_post_run` values match the current tuning runner (`8505316a7f6401cd75db5de987d25fa1c2210a2448f4fff5ae1ddaa17e64ac8b`) and LSTM model (`9db381c0db57eea0af72948cf5db501bba0944096ef4bbf9448cc860ca862afe`). These were added immediately after training, so they are **not contemporaneous proof** of the exact source bytes used at run start. The manifest explains that the subsequent runner edit added provenance fields only. Every one of the 15 saved finalist checkpoints reproduces its recorded macro-F1 and accuracy when evaluated on CUDA with the current model code. This is strong artifact consistency evidence, with the source-hash timing limitation retained.

## All screened configurations

Every screening score below uses seed 2028 and the same fixed validation set. Rank is descending macro-F1, with no ties. “Not verified” means the configuration has no five-seed result; its screening score must not be compared as a five-seed mean.

| Rank | Configuration | Embedding | Hidden | Layers | Direction | Dropout | Learning rate | Screen macro-F1 | Finalist / five-seed status |
| ---: | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |
| 1 | `emb64` | 64 | 64 | 1 | forward | 0.0 | 0.001 | 0.7813 | Finalist; verified |
| 2 | `stacked128` | 128 | 128 | 2 | forward | 0.3 | 0.001 | 0.7795 | Finalist; verified |
| 3 | `bilstm128_lr_high` | 128 | 128 | 1 | bidirectional | 0.2 | 0.002 | 0.7790 | Finalist; verified |
| 4 | `stacked_bilstm128` | 128 | 128 | 2 | bidirectional | 0.3 | 0.001 | 0.7769 | Not verified |
| 5 | `hidden128` | 64 | 128 | 1 | forward | 0.0 | 0.001 | 0.7765 | Not verified |
| 6 | `bilstm128_drop` | 128 | 128 | 1 | bidirectional | 0.3 | 0.001 | 0.7755 | Not verified |
| 7 | `hidden256` | 128 | 256 | 1 | forward | 0.0 | 0.001 | 0.7729 | Not verified |
| 8 | `emb128` | 128 | 64 | 1 | forward | 0.0 | 0.001 | 0.7725 | Not verified |
| 9 | `bilstm128_lr_low` | 128 | 128 | 1 | bidirectional | 0.2 | 0.0005 | 0.7710 | Not verified |
| 10 | `bilstm128` | 128 | 128 | 1 | bidirectional | 0.0 | 0.001 | 0.7700 | Not verified |
| 11 | `bilstm64` | 64 | 64 | 1 | bidirectional | 0.0 | 0.001 | 0.7684 | Not verified |
| 12 | `original` | 32 | 64 | 1 | forward | 0.0 | 0.001 | 0.7640 | Not verified in this tuning run; original five-seed grid below |

## Five-seed verification

The five entries in each score and epoch cell follow seed order **2028, 2029, 2030, 2031, 2032**. Standard deviations are sample standard deviations (`n-1`). Time is mean training plus epoch-by-epoch validation per run on the RTX 5060 Ti.

| Finalist | Validation macro-F1 by seed | Selected epochs by seed | Macro-F1 mean ± SD | Accuracy mean ± SD | Mean time (s) |
| --- | --- | --- | ---: | ---: | ---: |
| `stacked128` | 0.7795, 0.7787, 0.7793, 0.7745, 0.7829 | 15, 6, 6, 5, 6 | 0.7790 ± 0.0030 | 0.7792 ± 0.0031 | 79.3 |
| `emb64` | 0.7813, 0.7695, 0.7690, 0.7828, 0.7735 | 7, 5, 6, 12, 6 | 0.7752 ± 0.0065 | 0.7755 ± 0.0065 | 45.5 |
| `bilstm128_lr_high` | 0.7790, 0.7765, 0.7745, 0.7695, 0.7715 | 11, 7, 17, 10, 5 | 0.7742 ± 0.0038 | 0.7742 ± 0.0038 | 72.7 |

`stacked128` wins by the workflow's highest **five-seed mean validation macro-F1** rule. The single-seed screen ranked `emb64` first (0.7813 versus 0.7795), but its later seed scores varied more, lowering its five-seed mean to 0.7752. The winning two-layer forward LSTM uses a 128-dimensional embedding, 128 hidden units, dropout 0.3, and Adam learning rate 0.001.

The original 32/64 one-layer LSTM in the [completed full grid](../Source/results/full_20261123T074630772593Z/lstm_learning_curve_runs.csv) scored **0.7684 ± 0.0090** at 8,000 reviews, so tuning gained **0.0106** macro-F1. Its mean time was **47.3 s** on the same RTX 5060 Ti; the tuned winner took **79.3 s**. The deterministic [Naive Bayes baseline](../Source/results/full_20261123T074630772593Z/baseline.json) scored **0.8180**, leaving the tuned LSTM **0.0390** behind. Both reference scores use the same frozen train and validation splits. These are separate full-grid and tuning runs; they are combined here only for that clearly labeled comparison. No timing from another machine enters the comparison.

Audit: **12** screening rows, **3 × 5 = 15** verification rows with exactly seeds 2028–2032 for each finalist, and **3** summary rows. The summary means and sample standard deviations recompute from the verification CSV, the finalists are the top three screening rows, and the manifest winner matches the highest summary mean. The paper's existing tuning table agrees with these values and was left unchanged. Screening, checkpoint selection, and reporting all use validation; these are not held-out performance estimates.
