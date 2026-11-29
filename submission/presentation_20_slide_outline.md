# 20-slide main presentation and detailed appendix

Source deck: `full_presentation_2.pptx`. Revised deck: `full_presentation_20_slides_with_appendix_humanized_2026-11-29.pptx`. The main presentation ends at slide 20; slides 21–40 are a detailed implementation appendix. The outline is also shown on slide 2.

| Slide | Main story | Source slide |
|---|---|---:|
| 1 | Korean movie-review sentiment analysis | 1 |
| 2 | Presentation outline | new |
| 3 | Research question and pretrained head start | 2 |
| 4 | Example review and text preservation | 8 |
| 5 | Balanced NSMC splits and label integrity | 3 |
| 6 | Train, validation, and held-out test flow | 4 |
| 7 | Five nested sizes, five seeds, and shared validation | 6 |
| 8 | Baseline, original/tuned LSTM, and pretrained KLUE BERT | 5 |
| 9 | Character LSTM input-to-prediction path | 7 |
| 10 | Transformer input-to-prediction path | 19 |
| 11 | Full validation learning curves | 31 |
| 12 | Paired BERT–LSTM gap by data size | 32 |
| 13 | Data efficiency including Naive Bayes | 33 |
| 14 | LSTM tuning protocol | 17 |
| 15 | Tuned LSTM versus original and baseline | 34 |
| 16 | Validation quality versus run time | 35 |
| 17 | Validation confusion patterns | 36 |
| 18 | Answers supported by validation evidence | 37 |
| 19 | Held-out test and interpretation still pending | 38 |
| 20 | Conclusion | 39 |

The appendix retains every other original slide in its original relative order: character IDs, padding, embeddings, LSTM gates and tensor shapes; Transformer tokens, masks, attention, encoder layers and tensor shapes; illustrative checkpoint predictions; and the full-grid protocol. The slide numbers were updated to the new order.

**Evidence boundary:** The five-seed, five-size full grid and LSTM tuning are completed validation studies. The held-out test has not been scored. Negation/contrast subgroup scores and the manual review of 40 errors are not available. The illustrative predictions in the appendix are single checkpoints, not held-out findings.

**Provenance:** `result_artifacts/manifest.json`, `result_artifacts/learning_curve.tex`, `result_artifacts/full_validation_confusions.csv`, `sections/results.tex`, and `sections/abstract.tex`. The corrected 8,000-review mean times are 48.0 seconds for the original LSTM and 82.2 seconds for KLUE BERT; these include validation and exclude BERT pretraining.
