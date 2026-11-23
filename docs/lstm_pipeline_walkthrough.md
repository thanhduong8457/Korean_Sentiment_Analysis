# Character LSTM pipeline: one review from text to prediction

This walkthrough follows the implemented LSTM, using the example already printed by [`lstm.main()`](../Source/src/sentiment_project/models/lstm.py#L161):

> 연기는 좋았지만 이야기는 별로였어요 ㅠㅠ

It roughly means “The acting was good, but the story was disappointing ㅠㅠ.” The measured IDs and output below come from the available [`Source/data/lstm_pilot.pt`](../Source/data/lstm_pilot.pt) checkpoint (seed 2028, best epoch 10). That checkpoint is the **1,000-training-review / 200-validation-review pilot**, not the completed five-seed full study or a held-out test result. The same model, encoding, and batching functions are reused by the full LSTM learning curve.

```mermaid
flowchart LR
    A[NSMC review text] --> B[read_reviews: strip outer whitespace when preparing splits]
    B --> C[build_vocab: sorted training characters]
    C --> D[encode: character IDs]
    D --> E[collate: batch padding and true lengths]
    E --> F[Embedding: 32 values per character]
    F --> G[pack_padded_sequence]
    G --> H[One-layer, forward LSTM: 64 hidden values]
    H --> I[Final hidden state h_n at each review's real end]
    I --> J[Linear: 2 logits]
    J --> K[softmax + argmax: label and confidence]
```

## 1. Preparation, tokenization, and batching

1. **Fixed data.** [`prepare_data.read_reviews()`](../Source/src/sentiment_project/data/prepare_data.py#L36) reads NSMC TSV rows, calls `document.strip()`, and drops empty text or invalid labels. Preparation also removes conflicting labels and exact duplicate texts before writing the balanced train, validation, and test splits. [`baseline.load()`](../Source/src/sentiment_project/models/baseline.py#L13) later reads those frozen TSV rows as dictionaries. The ordinary pipeline verifies split hashes before training; it does not regenerate existing splits. Our example has no outer whitespace, so the stored text is unchanged. The LSTM itself applies **no lowercasing, punctuation removal, morphological tokenizer, or additional cleaning**. At inference, [`predict()`](../Source/src/sentiment_project/models/lstm.py#L98) rejects empty strings but otherwise passes the supplied text to `collate()` as given.
2. **Vocabulary.** [`build_vocab(train)`](../Source/src/sentiment_project/models/lstm.py#L34) takes the sorted set of individual Python characters in the selected **training subset only**. It assigns character IDs starting at 2; `PAD = 0` and `UNK = 1`. This pilot checkpoint contains 1,074 learned characters, so `vocab_size = 1,076`. A character absent from that training vocabulary becomes `UNK`, including at validation or inference. Spaces and `ㅠ` are ordinary characters if seen in training.
3. **Character IDs.** [`encode(text, vocab)`](../Source/src/sentiment_project/models/lstm.py#L39) iterates over the string character by character. For this checkpoint the 22-character review becomes:

   ```text
   Characters: 연 기 는   좋 았 지 만   이 야 기 는   별 로 였 어 요   ㅠ ㅠ
   IDs:        696 172 264 2 802 660 823 425 2 752 667 172 264 2 515 393 700 673 719 2 97 97
   ```

   The spaces have ID 2 and `ㅠ` has ID 97. This particular sentence has no unknown characters. These numeric IDs are **checkpoint-specific**: a different seed or training size can build a different vocabulary.
4. **Batch padding, with no truncation.** [`collate(rows, vocab)`](../Source/src/sentiment_project/models/lstm.py#L43) makes one `torch.long` vector per review, records its unpadded length, and uses `pad_sequence(..., batch_first=True, padding_value=0)`. The code has **no fixed maximum length and no truncation**. The time dimension is the longest text in the *current batch*. Pairing our 22-character review with the 17-character code example `정말 재미있고 또 보고 싶어요!` gives `tokens.shape = [2, 22]`, `lengths = [22, 17]`, and `labels.shape = [2]`. The shorter row ends with five zeros. A single-review call to `predict()` instead has `tokens.shape = [1, 22]` and `lengths = [22]`. In prediction, `collate()` constructs a dummy label `0`; the model ignores it.

## 2. Learned embedding vectors

[`SentimentLSTM.__init__()`](../Source/src/sentiment_project/models/lstm.py#L51) creates `nn.Embedding(vocab_size, 32, padding_idx=0)`. For this pilot, its weight matrix is `[1,076, 32]`. Each token ID indexes one 32-number row: the first `696` selects the learned vector for `연`, the `2` positions select the vector for a space, and so on. `PAD` has a zero vector and does not receive embedding updates; `UNK` has its own learnable vector. These vectors start from PyTorch's random initialization and are learned by backpropagation on the selected NSMC training rows. **No pretrained embedding weights are loaded into this LSTM.** KLUE BERT's pretrained encoder is a separate model in this project.

With the two-review batch, `self.embedding(tokens)` transforms `[2, 22]` integer IDs into `[2, 22, 32]` floating-point values. For the review alone, the shape is `[1, 22, 32]`. The actual 32 coordinates depend on the saved weights, so the ID list above is reproducible without pretending that a readable word has a fixed semantic vector.

## 3. LSTM time steps and state shapes

[`SentimentLSTM.forward()`](../Source/src/sentiment_project/models/lstm.py#L58) calls `pack_padded_sequence(embedded, lengths.cpu(), batch_first=True, enforce_sorted=False)` before `self.lstm(packed)`. Packing removes pad time steps from the recurrent computation. In the two-review example, the packed input stores **39 real character steps** (`22 + 17`) and has `packed.data.shape = [39, 32]`; its packed LSTM output has `[39, 64]`. The full packed output is discarded by this classifier.

The model defines `nn.LSTM(32, 64, batch_first=True)` with PyTorch defaults: **one layer, one forward direction, no bidirectionality**, and zero inter-layer dropout. For each real character at time `t`, its embedding `x_t` has 32 values, while the previous hidden and cell states `h_(t-1)` and `c_(t-1)` each have 64. PyTorch learns input-to-hidden weights of shape `[256, 32]` and hidden-to-hidden weights of shape `[256, 64]`: four sets of 64 gate values are computed together. Conceptually, the step is:

```text
i_t = sigmoid(W_ii x_t + b_ii + W_hi h_(t-1) + b_hi)   input gate
f_t = sigmoid(W_if x_t + b_if + W_hf h_(t-1) + b_hf)   forget gate
g_t = tanh(   W_ig x_t + b_ig + W_hg h_(t-1) + b_hg)   candidate content
o_t = sigmoid(W_io x_t + b_io + W_ho h_(t-1) + b_ho)   output gate
c_t = f_t ⊙ c_(t-1) + i_t ⊙ g_t
h_t = o_t ⊙ tanh(c_t)
```

Here `⊙` means elementwise multiplication. The forget gate decides what prior cell information to retain, the input gate controls new candidate content, and the output gate controls what the updated cell exposes as `h_t`. Starting from zero initial states, the LSTM repeats this over the review's characters in order. The contrast marker `만` and later negative phrase can therefore influence the final state through the sequence, although the model is not guaranteed to interpret them correctly.

PyTorch returns `hidden` (`h_n`) and `cell` (`c_n`) with shape `[layers × directions, batch, hidden_size] = [1, 2, 64]`. Because the sequence is packed, `hidden[0]` is the last **real** character state for each review, even when that review was padded in the original batch. [`hidden[-1]`](../Source/src/sentiment_project/models/lstm.py#L62) therefore has shape `[2, 64]`; for a single review, `[1, 64]`. No mean/max pooling or attention is used.

## 4. Classifier, training, and inference

`self.classifier` is `nn.Linear(64, 2)`. It maps each final hidden state to two **logits** in label order `0 = negative`, `1 = positive`; the result is `[2, 2]` for our two-review batch or `[1, 2]` for one review. Training passes these raw logits to `nn.CrossEntropyLoss()` with integer labels. The [`learning_curve.train_once()`](../Source/src/sentiment_project/evaluation/learning_curve.py#L34) loop calls `zero_grad()`, forward pass, `loss.backward()`, and `Adam.step()` with learning rate `0.001`. It uses batches of 32, shuffles training rows, and evaluates the fixed validation rows after every epoch. The best validation **macro-F1** epoch is saved, together with model weights, vocabulary, seed, training IDs, and dimensions. The pilot path [`lstm.main()`](../Source/src/sentiment_project/models/lstm.py#L108) separately samples 500 rows per class and 100 validation rows per class; the full learning curve uses nested sizes 500, 1,000, 2,000, 4,000, and 8,000 across seeds 2028–2032, with up to 20 epochs. Only the 8,000-row learning-curve checkpoints are saved for final evaluation.

For the available pilot checkpoint, a direct forward pass on our example produced logits approximately `[-1.0276, 0.9345]`. [`predict()`](../Source/src/sentiment_project/models/lstm.py#L98) applies `softmax(dim=1)`, giving `[0.1232, 0.8768]`, then returns `(1, 0.8768)`: **positive, 87.68% model probability**. This is an actual pilot prediction for an illustrative sentence, not a measured accuracy result or a calibrated certainty about the sentence's meaning. Its mixed opinion makes the output useful to inspect, but without a dataset label it is not an identified error. [`load_checkpoint()`](../Source/src/sentiment_project/models/lstm.py#L90) restores the saved vocabulary and weights on CPU; [`demo.main()`](../Source/src/sentiment_project/demo.py#L10) uses a completed run's saved full-size LSTM checkpoint and calls the same `predict()` function.

| Stage | Function or layer | Two-review example shape | One-review inference shape |
| --- | --- | ---: | ---: |
| Raw text | `row["document"]` | 22 and 17 characters | 22 characters |
| IDs | `encode()` then `collate()` | `tokens [2, 22]`, `lengths [2]`, `labels [2]` | `tokens [1, 22]`, `lengths [1]` |
| Dense vectors | `nn.Embedding(1076, 32)` | `[2, 22, 32]` | `[1, 22, 32]` |
| Packed real steps | `pack_padded_sequence()` | `packed.data [39, 32]` | `packed.data [22, 32]` |
| Packed LSTM outputs | `nn.LSTM(32, 64)` | `packed.data [39, 64]` | `packed.data [22, 64]` |
| Final states | `(hidden, cell)` | each `[1, 2, 64]` | each `[1, 1, 64]` |
| Selected hidden state | `hidden[-1]` | `[2, 64]` | `[1, 64]` |
| Class scores | `nn.Linear(64, 2)` | logits `[2, 2]` | logits `[1, 2]` |
| Prediction | `softmax()`, `argmax()` | probabilities `[2, 2]` | label `1`, probability `0.8768` |

The pipeline entry point is [`Source/run_everything.sh`](../Source/run_everything.sh): it sets `PYTHONPATH` and invokes [`run_pipeline.py`](../Source/src/sentiment_project/run_pipeline.py#L127). That orchestrator audits the fixed split hashes, runs the baseline, LSTM pilot and learning curve, Transformer comparison, and validation report in an isolated run directory. [`final_evaluate.py`](../Source/src/sentiment_project/evaluation/final_evaluate.py#L30) is a separate, gated path for the one-time held-out test; this walkthrough does not use that test.
