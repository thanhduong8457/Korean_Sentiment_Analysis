# Korean Movie Review Sentiment Analysis — completed validation presentation

Current deck: full_pipeline_presentation_2026-11-23.pptx

## 1. Title
Full five-seed validation results comparing a from-scratch character LSTM with pretrained KLUE BERT.

## 2. Research question
Use the race analogy: the LSTM starts from scratch; BERT starts with Korean language knowledge. Ask whether increasing labeled data from 500 to 8,000 reviews erases that head start.

## 3. Data and label integrity
Show the balanced 8,000/2,000/2,000 train/validation/test split. Explain deduplication, frozen hashes, rating-derived labels, and the unopened held-out test.

## 4. Evidence flow
Explain the train → validation selection → freeze → one-time test sequence. State that this presentation contains completed validation evidence only.

## 5. Complete systems
Contrast the character n-gram Naive Bayes baseline, train-only character LSTM, and pretrained KLUE BERT. Emphasize that pretraining is part of BERT's system advantage.

## 6. Full experiment
Five nested sizes × five seeds × two neural systems = 50 configurations. Hardware: RTX 5060 Ti, CUDA 13.2, mixed precision, 16 CPU threads.

## 7. Learning curves
Show means and sample standard deviations. LSTM rises from 0.6229 to 0.7684 macro-F1; BERT rises from 0.8262 to 0.8657. The baseline is 0.8180 at 8,000 reviews.

## 8. Paired gap
Show the within-seed BERT-minus-LSTM gap. It narrows monotonically from 20.33 to 9.73 points, a 10.60-point reduction, but remains positive for every seed and size.

## 9. Data efficiency
Compare LSTM at 8,000 (0.768), Naive Bayes at 8,000 (0.818), and BERT at 500 (0.826). Interpret this as complete-system data efficiency, not architecture alone.

## 10. Quality versus time
At 8,000 reviews, mean time is 48.0 seconds for LSTM and 82.2 seconds for BERT on this GPU. BERT pretraining time is excluded.

## 11. Validation confusion patterns
At 8,000 reviews, the five-seed average LSTM error rates are 20.6% for true negatives and 25.7% for true positives. BERT reduces them to 10.7% and 16.1%. These are validation-selected checkpoints, not held-out estimates.

## 12. Answers from the grid
Data helps both; BERT stays ahead; BERT is more stable at 8,000 reviews (SD 0.0023 versus 0.0090).

## 13. Remaining test gate
Held-out metrics, negation/contrast subgroup results, and the manual review of 40 errors remain pending until the settings are frozen and the one-time evaluator is intentionally run.

## 14. Conclusion
Pretraining behaves like a strong head start. More labels let the LSTM catch up partially, but the 8,000-review experiment does not close the gap.
