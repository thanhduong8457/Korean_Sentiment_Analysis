# Speaker transcript — 20-slide presentation and detailed appendix

The numbered sections follow the revised deck. Slides 1–20 are the main talk. Slides 21–40 are available for questions. The spoken text below reports validation results only.

## Slide 1 — Korean movie-review sentiment analysis

Today I’ll compare two ways to classify Korean movie reviews: a character LSTM trained from scratch and a pretrained KLUE BERT model. The question is whether giving the LSTM more labeled reviews reduces BERT’s advantage. We have completed the five-seed validation experiments and a separate LSTM tuning study. The final test set is still reserved, so the findings I show today are validation findings.

## Slide 2 — Presentation outline

I’ll start with the research question and the NSMC data. Then I’ll show how the models read the same reviews and how we evaluate them. Most of the talk focuses on the results: what happens as training data grows, whether tuning helps the LSTM, and what the extra computation buys us. I’ll finish with the errors we can already describe and the work that still needs the held-out test. The detailed model walkthrough is in the appendix.

## Slide 3 — Research question

The LSTM learns its character representations from our labeled movie reviews. KLUE BERT comes with Korean language representations learned before this project. We train both systems on nested subsets from 500 to 8,000 reviews and ask how their performance gap changes. We also look at variation across random seeds and the time each run takes. Because the systems differ in pretraining and several other design choices, this comparison tells us how the complete systems perform.

## Slide 4 — Example review and text preparation

This review says, “The acting was good, but the story was disappointing,” followed by an emoticon. The contrast matters: a positive phrase appears before the negative judgment. During data preparation we strip whitespace at the edges and remove invalid or duplicate records. We keep the review’s internal spaces, punctuation, character order, and emoticons. The character LSTM reads that stored text directly, without a morphology step or lowercase conversion.

## Slide 5 — Data and labels

We use 8,000 training reviews, 2,000 validation reviews, and 2,000 held-out test reviews. The splits are balanced by sentiment, and their hashes are recorded so later runs use the same examples. We removed empty reviews, conflicting labels, and exact duplicates before sampling. The labels come from ratings, which means a review’s wording can occasionally seem at odds with its label. Every model sees the same validation set. The test set waits until we freeze the settings.

## Slide 6 — Evidence flow

For each seed, we take balanced nested subsets from the frozen training pool. At a given size and seed, the LSTM and BERT use the same review IDs. We select each model’s best epoch by validation macro-F1, then compare those selected checkpoints on the fixed validation set. That is the evidence in this talk. Once the choices are fixed, the separate final evaluator can score the held-out reviews once.

## Slide 7 — Completed experiment

The full comparison uses five training sizes and five random seeds. That gives 25 configurations for the original LSTM and 25 for BERT, all evaluated against the same 2,000 validation reviews. The LSTM curve uses the original model with 32-dimensional embeddings and 64 hidden units. Later, we tested a larger LSTM separately at 8,000 reviews. The main grid ran on an RTX 5060 Ti with mixed precision for BERT.

## Slide 8 — Three systems

Naive Bayes is our character n-gram reference. The original LSTM builds a vocabulary from its training subset and learns character embeddings along with the classifier. KLUE BERT uses a pretrained Korean tokenizer and encoder, then fine-tunes them for sentiment. The tuned LSTM shown here is a later experiment: it uses 128-dimensional embeddings, 128 hidden units, two layers, and dropout. Keeping the original and tuned LSTMs distinct is important when we read the results.

## Slide 9 — Character LSTM path

This slide follows one review through the tuned character LSTM. A vocabulary built from its training data turns each character into an ID, and a trainable embedding gives each ID 128 values. We pack the real sequence before it enters two forward LSTM layers, each with 128 hidden units. Dropout of 0.3 applies between the layers during training. The classifier takes the final hidden state from the second layer, applies output dropout, and produces two sentiment logits. The original learning-curve LSTM is smaller: it has 32-dimensional embeddings, 64 hidden units, and one layer.

## Slide 10 — Transformer path

KLUE BERT reads the same review with its pretrained subword tokenizer. It adds token, position, and token-type embeddings, each 768 values wide. The sequence passes through twelve bidirectional encoder layers. Each layer has twelve attention heads of 64 values and a feed-forward block that expands from 768 to 3,072 and back. BERT pools the final CLS representation, then dropout and a linear head produce two sentiment logits. The encoder and head are fine-tuned together. The appendix shows the token IDs, attention shapes, and one checkpoint prediction.

## Slide 11 — Learning curves

Now to the full validation results. At 500 training reviews, the original LSTM averages 0.6229 macro-F1 across five seeds, while BERT averages 0.8262. At 8,000 reviews, those means rise to 0.7684 and 0.8657. The error bars show one sample standard deviation. Both models benefit from more labeled data, and the LSTM’s increase is larger. This curve uses the original 32/64 LSTM; the tuned model was checked separately at the largest size.

## Slide 12 — Paired gap

This chart subtracts the original LSTM score from the BERT score within each seed and training size. Averaging those paired differences, BERT leads by 20.33 macro-F1 points at 500 reviews and by 9.73 points at 8,000. The gap shrinks at every step, but it stays positive for every seed and size we tested. The tuned LSTM has only an 8,000-review verification, so it does not appear in this learning-curve gap.

## Slide 13 — Data efficiency

The tuned LSTM reaches 0.7790 macro-F1 using 8,000 labeled reviews. Naive Bayes reaches 0.8180 with the same training size. BERT reaches 0.8262 with just 500 labeled reviews. This is a striking result for the complete systems, especially given BERT’s prior language pretraining. It does not tell us that architecture alone caused the difference. The tuned LSTM value comes from its separate five-seed verification.

## Slide 14 — LSTM tuning process

After the original LSTM run, we screened twelve LSTM settings on seed 2028. We then checked the three strongest candidates across all five seeds. The winner uses 128-dimensional embeddings, 128 hidden units, two forward layers, and dropout of 0.3. Its mean validation macro-F1 is 0.7790, with a sample standard deviation of 0.0030. That is an improvement over the original model, though the held-out test played no role in selecting it.

## Slide 15 — Tuning result

The original LSTM’s mean validation macro-F1 at 8,000 reviews is 0.7684. Tuning raises that to 0.7790, a gain of 1.06 points, and the standard deviation falls from 0.0090 to 0.0030. Naive Bayes still scores higher at 0.8180. The result shows that tuning helped this recurrent model, but the validation evidence does not support claiming that it overtook the baseline.

## Slide 16 — Quality and time

This chart compares BERT with the original LSTM grid. At 8,000 reviews, an LSTM run averages 48.0 seconds for training and validation, and a BERT run averages 82.2 seconds on the RTX 5060 Ti. BERT gives a higher validation score, with more run time on this machine. Its earlier language pretraining is outside this timing. The tuned two-layer LSTM has a separate budget, so its time should not be read from the original LSTM curve.

## Slide 17 — Confusion patterns

The confusion matrices summarize the original LSTM and BERT checkpoints at 8,000 reviews across five seeds. For true negative reviews, the original LSTM’s error rate is 20.6 percent and BERT’s is 10.7 percent. For true positive reviews, the rates are 25.7 and 16.1 percent. BERT makes fewer errors in both classes on this validation set. These matrices do not include the tuned LSTM or the held-out test.

## Slide 18 — Answers so far

Three findings emerge from the validation experiments. First, more labeled data helps both models; the original LSTM gains about 14.6 macro-F1 points, while BERT gains about 4.0. Second, BERT stays ahead, although its paired lead falls from 20.3 to 9.7 points. Third, the separate tuning study improves the LSTM by 1.06 points at 8,000 reviews. Even then, its mean remains 3.90 points below Naive Bayes.

## Slide 19 — Remaining test gate

The next step is to freeze the settings and score the 2,000 held-out reviews once. That will give us final accuracy, macro-F1, confusion counts, and inference time on unseen data. We also plan to report the sizes and descriptive scores of lexical negation and contrast groups. Finally, we need to read 40 sampled errors and distinguish missed context from ambiguous wording or possible rating-label mismatch. Those results are still pending.

## Slide 20 — Conclusion

More labeled reviews help the original LSTM catch up, but BERT still leads at 8,000. Tuning the LSTM improves its mean validation macro-F1 to 0.7790. At that size, BERT scores 0.8657 and Naive Bayes 0.8180. BERT’s pretraining is part of this advantage, alongside differences in tokenization, capacity, and training. We have answered the data-size question on validation data. The final claim about unseen reviews depends on the held-out test.

## Slide 21 — Character IDs

For this checkpoint, the vocabulary starts with PAD at zero and UNK at one. The remaining IDs come from the training characters, sorted into a fixed mapping. The review has 22 characters; the first, “연,” maps to 1053 here. A different training subset can produce a different vocabulary and different IDs. Every character in this example is known to the checkpoint, and the LSTM does not impose a fixed truncation length.

## Slide 22 — Batch padding

The collate step encodes each review and records its real length. Here one review has 22 characters and the other has 17. We pad the shorter one with five zero IDs so the batch has shape two by 22. The lengths tensor contains 22 and 17, and the labels tensor has two entries. For a single review, the batch dimension would be one. Padding makes the tensor rectangular without adding real characters.

## Slide 23 — Embedding lookup

In this tuned checkpoint, the embedding table has 1,632 rows, each 128 values wide. Character ID 1053 selects the row for “연.” For two reviews padded to 22 positions, the embedding output has shape two by 22 by 128. These values are learned during sentiment training; we did not load pretrained embeddings into this LSTM. The PAD row remains zero and is excluded from updates.

## Slide 24 — Packed sequences

Before the LSTM runs, we pack the embedded sequences using their true lengths. The two reviews contribute 22 and 17 real steps, so the packed data contains 39 rows of 128 values. The five padding positions never enter the recurrent computation. That lets the final hidden state for each review correspond to its final actual character.

## Slide 25 — LSTM gates

At each character, the LSTM combines the current embedding with its previous hidden and cell states. The forget gate controls what stays in memory. The input gate controls what new candidate content enters, and the output gate controls what part of the updated memory becomes visible as the hidden state. The equations on the slide show the standard gate calculations used by PyTorch’s LSTM layer.

## Slide 26 — Two-layer LSTM

The tuned model stacks two forward LSTM layers, each 128 values wide. Dropout of 0.3 applies between the layers during training. With two reviews, the packed output has 39 rows by 128 values. The hidden and cell tensors each have the shape layers by batch by features: two by two by 128. We take the final hidden state from the second layer for classification.

## Slide 27 — LSTM scores

A linear layer turns the final 128-value state into two logits, one for each sentiment class. For this saved seed-2028 checkpoint, the logits are about 3.4157 and negative 3.2785. Softmax converts them to approximately 0.9988 for negative and 0.0012 for positive. The predicted class is negative. This is one review from one checkpoint, so it should not be read as an aggregate score.

## Slide 28 — LSTM training

The best tuned configuration trains on the fixed 8,000-review split. It builds the character vocabulary from training text, uses batches of 32, and updates the model with Adam at a learning rate of 0.001. Cross-entropy compares the raw logits with the labels. After each epoch, validation macro-F1 determines whether to save a new best checkpoint. The checkpoint keeps the weights, vocabulary, architecture settings, seed, and review IDs.

## Slide 29 — LSTM tensor shapes

This table follows the two-review example. The padded ID batch is two by 22, and embedding lookup adds a 128-value dimension. Packing leaves 39 real character steps. Hidden and cell states are each two layers by two reviews by 128 values. Selecting the final layer gives two by 128, and the classifier produces two logits per review. A one-review prediction uses a batch dimension of one.

## Slide 30 — Transformer input

The Transformer receives the stored NSMC review after split preparation has removed outer whitespace and invalid or duplicate records. We load the pretrained tokenizer at the pinned KLUE BERT revision, rather than fitting a new tokenizer on our training split. The model sees 8,000 training reviews and the fixed 2,000-review validation set. The separate 2,000-review test set is still reserved for final evaluation.

## Slide 31 — Transformer tokens

The saved tokenizer splits this 22-character review into 13 tokens, including CLS at the start and SEP at the end. A double hash marks a continuation piece inside a word. The IDs on the slide come from the saved tokenizer and agree across the checked quick and full tokenizers. The full run allows up to 192 tokens, so this short review is not truncated.

## Slide 32 — Transformer padding and masks

The first review has 13 tokens and the second has 10. On CPU, padding gives a two-by-13 batch. On CUDA, the training collator pads to a multiple of eight, giving two by 16. The attention mask marks real tokens with one and padding with zero. Because each input is a single review, token-type IDs are zero. The label tensor has two entries. One-review prediction uses ordinary dynamic padding.

## Slide 33 — Pretrained embeddings

BERT looks up a word vector, a position vector, and a token-type vector for each token. The saved model has 32,000 word rows, 512 position rows, and two token-type rows, all 768 values wide. It adds those vectors, applies layer normalization, and uses dropout during training. For this single 13-token review, the result has shape one by 13 by 768. These weights begin from pretrained KLUE BERT and are updated during fine-tuning.

## Slide 34 — Self-attention

Each encoder layer projects the 768-value token sequence into queries, keys, and values. Twelve attention heads divide that width into 64 values per head. For one 13-token review, each projection has shape one by 12 by 13 by 64, and the attention scores have shape one by 12 by 13 by 13. The mask keeps padding out of the calculation. Since BERT is bidirectional, a token can use context on either side.

## Slide 35 — Twelve encoder layers

The saved BERT model has twelve encoder layers. Each layer combines attention with a feed-forward block that widens from 768 to 3,072 values and returns to 768. Residual connections and layer normalization help carry information through the stack. The outer shape stays one by 13 by 768 for this review, while the token vectors become contextual. The classifier later uses the pooled representation of the first token.

## Slide 36 — CLS classification

At the end of the encoder, BERT takes the final vector at position zero, the CLS token. A dense layer and tanh produce a 768-value pooled representation. Dropout and a linear classification head then produce two logits. This path uses the pooled CLS state, rather than averaging all thirteen token vectors. Both the pretrained encoder and the sentiment head are fine-tuned.

## Slide 37 — One quick checkpoint

This example comes from a local quick-run checkpoint trained for one epoch on 1,000 reviews with seed 2028. Its logits are about 0.8081 and negative 0.8982. Softmax gives approximately 0.8464 for negative and 0.1536 for positive, so the prediction is negative. This example helps explain the inference path. It is neither a full-grid result nor a held-out estimate, and the probability is not a calibration claim.

## Slide 38 — Transformer fine-tuning

Each full-run configuration starts from the pinned pretrained KLUE BERT model with a two-class head. Training uses AdamW with a learning rate of two times ten to the minus five, batches of 16, a 192-token limit, and up to three epochs. We shuffle training rows by seed, compute cross-entropy from the labels, and update the model. CUDA training uses mixed precision. Validation macro-F1 selects the best epoch.

## Slide 39 — Full Transformer grid

For each of the five seeds, we train fresh BERT configurations on nested sets of 500, 1,000, 2,000, 4,000, and 8,000 reviews. The tokenizer is the same pinned pretrained tokenizer, and every run uses the same validation set. The pipeline records scores, checkpoint information, model revision, split hashes, and run status. The held-out test belongs to a separate evaluator, which has not been run for these results.

## Slide 40 — Transformer tensor shapes

This table compares a two-review CUDA training batch with a one-review prediction. The two training reviews have 13 and 10 tokens, then CUDA padding makes the sequence length 16. A single-review prediction keeps 13 positions. The attention projections and score matrices are internal shapes that explain the model; the ordinary classifier call returns logits rather than those intermediate tensors. The main takeaway is how batch size and padding change the dimensions.
