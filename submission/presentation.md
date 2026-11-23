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

## 10. LSTM tuning
Twelve configurations were screened on seed 2028 and the top three were verified over five seeds. The selected two-layer 128/128 model with dropout 0.3 reaches 0.7790 ± 0.0030, improving on the original 0.7684 ± 0.0090 but remaining below Naive Bayes at 0.8180.

## 11. Quality versus time
At 8,000 reviews, mean time is 48.0 seconds for LSTM and 82.2 seconds for BERT on this GPU. BERT pretraining time is excluded.

## 12. Validation confusion patterns
At 8,000 reviews, the five-seed average LSTM error rates are 20.6% for true negatives and 25.7% for true positives. BERT reduces them to 10.7% and 16.1%. These are validation-selected checkpoints, not held-out estimates.

## 13. Answers from the validation evidence
Data helps both; BERT stays ahead; LSTM tuning yields a modest 1.06-point improvement but does not reverse the Naive Bayes comparison.

## 14. Remaining test gate
Held-out metrics, negation/contrast subgroup results, and the manual review of 40 errors remain pending until the settings are frozen and the one-time evaluator is intentionally run.

## 15. Conclusion
Pretraining behaves like a strong head start. More labels and LSTM tuning help, but neither closes the observed gap. The tuning result remains validation-only.
