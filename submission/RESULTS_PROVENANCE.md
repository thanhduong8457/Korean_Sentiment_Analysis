# Results provenance

Source run: `Source/results/full_20261124T081245844929Z/`

Status: `complete_validation_only`; mode: `full`; device: `cuda`.
Configuration: 20 epochs; sizes [500, 1000, 2000, 4000, 8000]; seeds [2028, 2029, 2030, 2031, 2032].
Dataset manifest SHA-256: `6d3618bfc4dd61803245b8e6f0abe9b2cc47ab88c1fbcc98f754dec0c2ecb8db`.
The table comes from `baseline.json`, `pilot.json`, `lstm_learning_curve_runs.csv`, and `lstm_learning_curve_summary.csv` in that run.
Validation includes pretrained KLUE BERT; held-out test scoring is separate.

Final test: `final_test/` contains metrics, confusion counts, timings, subgroup scores, and 40 error candidates. Manual review pending.

Final comparison protocol: the original full-grid LSTM, KLUE BERT, and Naive Bayes from `full_20261124T081245844929Z`. The separately tuned LSTM has validation results only. Validation figures were previously generated from `full_20261123T074630772593Z`; its validation scores match the chosen run, but its source manifest differs. Do not attribute its figures to the held-out evaluation.

## Split SHA-256

- `train.tsv`: `5e4acf323e8d3c970a81da4fae23efa137b41da680bb49aecf33f81beb922beb`
- `validation.tsv`: `fc1ea0baef43e600fda3ef414efffefddd1a557dbbc4e45031563e2602920710`
- `test.tsv`: `55f1bcc4c62fd10553cc77961ec8ef09330c6b2df3118142f6ab64b42725ee53`
