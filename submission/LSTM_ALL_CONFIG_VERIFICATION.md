# All-configuration LSTM verification (validation only)

This new experiment trained **all 12 configurations across seeds 2028–2032** on the frozen 8,000-review training split and selected epochs on the fixed 2,000-review validation split. It did not use the held-out test examples. Raw results are in [the run directory](../Source/results/lstm_verify_all_20261201T004247959561Z/): `manifest.json`, `verification_runs.csv`, `verification_summary.csv`, and 60 saved checkpoints.

```bash
PYTHONPATH=Source/src .sentiment-env/bin/python -m sentiment_project.evaluation.lstm_verify_all
```

The command ran on host `Daniel` (Linux under WSL2), NVIDIA GeForce RTX 5060 Ti, CUDA 13.2, PyTorch 2.14.1+cu132, Python 3.12.16. It took **4,139.9 seconds** (69.0 minutes). Each run used batch size 32, Adam with the listed learning rate, and a 20-epoch budget. Times include epoch-by-epoch validation on this GPU. The run manifest records the source hashes at run start and the frozen train/validation split hashes.

| Rank | Configuration | Embedding | Hidden | Layers | Direction | Dropout | LR | F1 by seed (2028, 2029, 2030, 2031, 2032) | F1 mean ± sample SD | Accuracy mean ± sample SD | Mean time (s) |
| ---: | --- | ---: | ---: | ---: | --- | ---: | ---: | --- | ---: | ---: | ---: |
| 1 | `emb128` | 128 | 64 | 1 | forward | 0.0 | 0.001 | .7725, .7870, .7845, .7745, .7885 | **.7814 ± .0074** | .7814 ± .0074 | 47.1 |
| 2 | `stacked128` | 128 | 128 | 2 | forward | 0.3 | 0.001 | .7795, .7787, .7793, .7745, .7829 | .7790 ± .0030 | .7792 ± .0031 | 81.8 |
| 3 | `hidden256` | 128 | 256 | 1 | forward | 0.0 | 0.001 | .7729, .7825, .7745, .7730, .7850 | .7776 ± .0057 | .7776 ± .0057 | 46.1 |
| 4 | `bilstm128_lr_low` | 128 | 128 | 1 | bidirectional | 0.2 | .0005 | .7710, .7934, .7752, .7703, .7738 | .7767 ± .0095 | .7769 ± .0095 | 75.2 |
| 5 | `stacked_bilstm128` | 128 | 128 | 2 | bidirectional | 0.3 | .001 | .7769, .7795, .7791, .7678, .7759 | .7758 ± .0047 | .7762 ± .0043 | 134.7 |
| 6 | `emb64` | 64 | 64 | 1 | forward | 0.0 | .001 | .7813, .7695, .7690, .7828, .7735 | .7752 ± .0065 | .7755 ± .0065 | 46.7 |
| 7 | `bilstm128_drop` | 128 | 128 | 1 | bidirectional | 0.3 | .001 | .7755, .7855, .7739, .7679, .7712 | .7748 ± .0066 | .7749 ± .0066 | 75.8 |
| 8 | `bilstm128` | 128 | 128 | 1 | bidirectional | 0.0 | .001 | .7700, .7885, .7820, .7675, .7658 | .7748 ± .0100 | .7748 ± .0099 | 74.9 |
| 9 | `bilstm128_lr_high` | 128 | 128 | 1 | bidirectional | 0.2 | .002 | .7790, .7765, .7745, .7695, .7715 | .7742 ± .0038 | .7742 ± .0038 | 75.8 |
| 10 | `hidden128` | 64 | 128 | 1 | forward | 0.0 | .001 | .7765, .7685, .7768, .7739, .7705 | .7732 ± .0037 | .7736 ± .0036 | 46.8 |
| 11 | `bilstm64` | 64 | 64 | 1 | bidirectional | 0.0 | .001 | .7684, .7676, .7695, .7770, .7754 | .7716 ± .0043 | .7718 ± .0043 | 75.6 |
| 12 | `original` | 32 | 64 | 1 | forward | 0.0 | .001 | .7640, .7770, .7855, .7660, .7639 | .7713 ± .0096 | .7713 ± .0096 | 47.1 |

The winner by highest five-seed mean validation macro-F1 is **`emb128`**, a one-layer forward LSTM with 128-dimensional embeddings and 64 hidden units. It ranked only eighth in the earlier seed-2028 screen (.7725), so the previous top-three-only verification never evaluated it across five seeds. That workflow selected `stacked128` at .7790 ± .0030. The full grid raises the observed best mean to **.7814 ± .0074**, a .0024 increase over `stacked128`, with greater seed variability. This is a post-hoc comparison on the same validation data, so the small difference is not independent confirmation of superiority.

The original LSTM in this same new run scores **.7713 ± .0096**, an improvement of **.0101** for `emb128`. The prior [full learning-curve run](../Source/results/full_20261123T074630772593Z/lstm_learning_curve_runs.csv) reported .7684 ± .0090 for its original LSTM; it used a different training-loop shuffle protocol, so its score is labeled separately rather than used as the within-run control. Naive Bayes scores **.8180** on the same frozen train/validation split, leaving `emb128` **.0366** below it. The baseline and both LSTM runs used the RTX 5060 Ti; only the within-run 47.1-second versus 47.1-second LSTM timing comparison is treated as a controlled timing comparison.

Audit: `verification_runs.csv` has exactly **60** rows, with each configuration represented at seeds 2028, 2029, 2030, 2031, and 2032. `verification_summary.csv` has **12** rows; all means and sample standard deviations recompute from the run CSV. The manifest status is `complete_validation_only`, `completed_runs` is 60, and its winner is the first summary row. The recorded source hashes and frozen train/validation hashes match the files on this machine. Checkpoints are saved for every configuration and seed. Every score above is validation-only; screening, epoch selection, and reporting reuse the validation set.
