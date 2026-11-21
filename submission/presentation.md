# Korean Movie Review Sentiment Analysis — presentation draft

## 1. Research question
How do a from-scratch character LSTM and pretrained KLUE BERT compare on positive and negative Korean movie reviews, especially negation and contrasting opinions?

## 2. Why it matters
A review can praise acting while criticizing the movie overall. Report both classification quality and computational cost. State that the comparison is between complete systems, because BERT has pretrained weights.

## 3. Data and labels
NSMC ratings provide binary labels. Use balanced fixed splits: 8,000 train, 2,000 validation, 2,000 held-out test. Show deduplication, exclusions, and fixed split hashes. Note that rating labels can disagree with expressed text.

## 4. Methods
Naive Bayes character n-gram sanity baseline; character embedding and LSTM; `klue/bert-base` tokenizer and pretrained encoder fine-tuned with a two-class head. Explain validation checkpoint selection.

## 5. Learning curves
Plot validation macro-F1 versus 500, 1,000, 2,000, 4,000, and 8,000 training reviews for each neural model, with mean and standard deviation across seeds 2028–2032. **Pending remote full run.** Local one-epoch quick scores are pipeline checks only.

## 6. Held-out comparison
Show same 2,000 test reviews, accuracy, macro-F1, 2×2 confusion matrices, mean training time, and test inference time on the same hardware. **Pending remote final evaluation.**

## 7. Negation and contrast
Define lexical cue flags, give reviewed examples, and show each subgroup's sample count and macro-F1. Groups can overlap and small groups are descriptive. **Pending real outputs and manual review.**

## 8. Error analysis
Read the 40 selected error candidates and annotate failure type, ambiguous wording, and possible label mismatch. Present a few short, anonymized contextual examples. **Pending manual annotation.**

## 9. Demo and conclusion
Plan a short prediction demo using the saved full-run checkpoints; the demo CLI is not currently in this checkout. Conclude from the actual full-run measurements, including the cost of pretraining and inference; do not infer a winner from quick mode.
