# Review subgroup policy

`sentiment_project.evaluation.subgroups` flags Korean lexical cues before test scoring. Negation cues include standalone `안`/`못` and `않`, `없`, `아니`, `별로`, `싫`; contrast cues include `하지만`, `그러나`, `그런데`, `그렇지만`, `그치만`, `반면`, and `지만`. The groups overlap: `both` means both flags; `neither` means neither flag.

A pre-test spot check of 25 validation candidates per cue identified false matches such as `안타까운` and `극장 안은`; the pattern was refined before full evaluation. On the fixed validation split after refinement, 542 reviews carry a negation cue, 131 a contrast cue, and 71 both. These are lexical flags, not verified linguistic annotations. A cue can occur without affecting the overall review sentiment, and negation can be missed when expressed differently.

Do not tune these rules on test labels. Report test subgroup sample counts, accuracy, and macro-F1 alongside the main results. Treat small groups as descriptive. After the remote final run, manually inspect the 40 selected model errors, record brief notes in `final_test/error_review_candidates.csv`, and use only reviewed examples to explain failure modes.
