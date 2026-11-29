# Proposed 20-minute presentation outline

**Source of the research question:** `Korean_Sentiment_Analysis_Project_Proposals.docx`.
**Evidence boundary:** The completed five-size, five-seed comparison and the separate LSTM tuning study are validation-only. The held-out test, language subgroups, and 40 manually reviewed errors are pending.

| Slide | Main point | Evidence or visual | Time |
|---|---|---|---:|
| 1 | Korean movie-review sentiment analysis | Title and systems compared | 0:30 |
| 2 | Research question: how does the pretrained BERT advantage change with more labeled reviews? | Original proposal question and lecturer's data-size extension | 1:00 |
| 3 | Why negation and contrast make sentiment difficult | One Korean review with translation; avoid claiming subgroup results | 1:00 |
| 4 | NSMC data and label integrity | 8k/2k/2k fixed split, rating-derived labels, cleaning and hashes | 1:15 |
| 5 | Experimental design | Nested 500–8k subsets, five seeds, shared IDs and validation set | 1:15 |
| 6 | Three complete systems | Naive Bayes; original character LSTM; pretrained KLUE BERT | 1:15 |
| 7 | Text-to-prediction pipeline | Concise character-vocabulary/embedding/LSTM path versus subword/encoder path | 1:15 |
| 8 | Selection and final-test gate | Validation macro-F1 chooses checkpoints; test remains unopened | 0:45 |
| 9 | Full validation learning curves | Both models' mean ± SD macro-F1 across all five sizes | 1:30 |
| 10 | Paired performance gap | BERT-minus-LSTM gap from 20.33 to 9.73 points across sizes | 1:15 |
| 11 | Data efficiency and baseline | BERT at 500, Naive Bayes at 8k, original LSTM at 8k; label pretraining as a system difference | 1:00 |
| 12 | LSTM tuning | Twelve screened, top three across five seeds, selected 128/128 two-layer model | 1:00 |
| 13 | Tuning result | Original LSTM 0.7684 ± 0.0090; tuned 0.7790 ± 0.0030; Naive Bayes 0.8180 | 1:00 |
| 14 | Quality versus computation | Same-hardware 8k times: original LSTM 47.3 s, BERT 82.0 s; BERT pretraining excluded | 1:00 |
| 15 | Error patterns and difficult language | Validation confusion patterns; explicitly mark negation/contrast subgroups and manual review pending | 1:15 |
| 16 | What the evidence answers | Data helps both, BERT stays ahead, LSTM tuning helps modestly | 1:00 |
| 17 | Limitations and next step | Rating-derived labels, pretraining confound, validation selection, one-time held-out test | 1:00 |
| 18 | Conclusion and questions | Three evidence-supported takeaways; optional brief demo preview clearly labeled | 0:45 |

**Total speaking time:** about 19 minutes, leaving roughly 1 minute for transitions. A live demo should replace part of slide 18's speaking time; do not present the current illustrative LSTM and BERT predictions as a matched test comparison.

**Suggested appendix:** Current slides 9–16 (detailed character IDs, padding, embedding, packed LSTM, gates, tensor shapes), 20–30 (token IDs, masks, embeddings, attention, encoder shapes), and provenance or detailed result tables. These explain implementation when questions arise but would crowd the 20-minute main story.

**Decision needed before editing:** Whether to make this 18-slide main deck with the detailed slides retained as an appendix, or keep the current 39-slide main deck. The choice changes slide order and pacing substantially.
