# KLUE BERT Transformer pipeline: one review from text to prediction

This is the implemented Transformer path in [`transformer.py`](../Source/src/sentiment_project/models/transformer.py). It follows the same illustrative review as the [LSTM walkthrough](lstm_pipeline_walkthrough.md):

> 연기는 좋았지만 이야기는 별로였어요 ㅠㅠ

The numeric tokenization and example prediction below were checked with the locally available `Source/results/quick_73798/checkpoints/transformer_seed_2028` checkpoint. That is a **quick, one-epoch validation run**. The completed full grid uses the same pretrained model and tokenizer revision, but its weight files are Git LFS pointers in this checkout, so no full-checkpoint prediction is claimed here. Neither example is a held-out test result.

```mermaid
flowchart LR
  A[NSMC review] --> B[KLUE BERT tokenizer]
  B --> C[Subword IDs plus CLS and SEP]
  C --> D[Dynamic padding, attention mask, token types]
  D --> E[Pretrained token, position, type embeddings]
  E --> F[12 bidirectional self-attention encoder layers]
  F --> G[Final CLS state and BERT pooler]
  G --> H[Dropout and two-class linear head]
  H --> I[Logits, then softmax and argmax]
```

## 1. Data, subwords, and padding

The frozen NSMC split preparation in [`prepare_data.read_reviews()`](../Source/src/sentiment_project/data/prepare_data.py#L36) strips outer whitespace and filters empty or invalid-label rows. The Transformer receives the stored review string. [`learning_curve()`](../Source/src/sentiment_project/models/transformer.py#L91) loads `AutoTokenizer.from_pretrained("klue/bert-base", revision=...)`, using the pretrained model's matching vocabulary rather than fitting a new tokenizer to the NSMC subset. The full-run manifest pins revision `77c8b3d707df785034b4e50f2da5d37be5f0f546`.

[`batches()`](../Source/src/sentiment_project/models/transformer.py#L23) tokenizes all row documents with `truncation=True, max_length=max_length`. The full config sets `max_length=192` including special tokens; quick sets 96. Our short review is 13 tokens under either limit, so nothing is truncated. Its exact pieces and IDs from the saved tokenizer are:

| Position | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Token | `[CLS]` | `연기` | `##는` | `좋` | `##았` | `##지만` | `이야기` | `##는` | `별로` | `##였` | `##어요` | `ㅠㅠ` | `[SEP]` |
| ID | 2 | 4483 | 2259 | 1560 | 2886 | 3683 | 3758 | 2259 | 5429 | 2507 | 10283 | 6516 | 3 |

`##` marks a continuation subword. `[CLS]` is the classification position and `[SEP]` closes the single review. The tokenizer also yields `attention_mask=[1]×13` and `token_type_ids=[0]×13`. The latter are all zero because this input is one sequence, not a sentence pair.

The nested `collate()` in `batches()` calls `tokenizer.pad(..., return_tensors="pt")` and adds integer `labels`. With a second review, `정말 재미있고 또 보고 싶어요!`, which tokenizes to 10 positions, a **CPU** two-review batch is `input_ids`, `attention_mask`, and `token_type_ids` of shape **[2, 13]**, with three pad positions for the shorter row. On **CUDA**, `pad_to_multiple_of=8` rounds the same batch to **[2, 16]**, with attention-mask zeroes at pads. `labels` is **[2]**. This is batch padding after tokenization, distinct from the 192-token truncation limit. [`predict()`](../Source/src/sentiment_project/models/transformer.py#L132) tokenizes a one-review input with `padding=True` but no multiple-of-eight rule, so this example is **[1, 13]** at inference.

## 2. Pretrained embeddings and encoder

[`train_once()`](../Source/src/sentiment_project/models/transformer.py#L56) loads `AutoModelForSequenceClassification.from_pretrained(model_id, revision=revision, num_labels=2)`. The saved `BertForSequenceClassification` config has vocabulary 32,000, hidden size 768, 12 encoder layers, 12 attention heads, feed-forward width 3,072, and dropout 0.1. The pretrained encoder weights are the material difference from the from-scratch LSTM. The added two-class head is fine-tuned with the encoder.

The BERT embedding module looks up **token** embeddings `[32,000, 768]`, **position** embeddings `[512, 768]`, and **token-type** embeddings `[2, 768]`. It adds the three vectors at each position, then applies layer normalization and dropout. For the single review, the sequence entering the encoder is **[1, 13, 768]**; for the two-review CUDA training batch, **[2, 16, 768]**. The `attention_mask` tells attention which positions are pads.

Each encoder layer projects the input into query, key, and value vectors. With 12 heads, each head receives `768/12=64` values per token: `Q,K,V` each have conceptual shape **[batch, 12, time, 64]**. Each head computes scaled token-to-token scores `QKᵀ/√64`, applies the pad mask and softmax, then forms weighted values. For this single review, an attention score matrix has shape **[1, 12, 13, 13]**. Attention is **bidirectional**, so a token can use context on both sides. The heads are combined back to 768 values per position, then the layer's 3,072-wide feed-forward block, residual connections, and layer normalization update the sequence. Twelve layers preserve the outer shape **[1, 13, 768]** while changing its contextual values. The output is contextual: the same subword ID can have a different final vector in another sentence.

## 3. Classification and the measured quick-run output

The BERT pooler takes the last layer's `[CLS]` vector `last_hidden_state[:,0]`, passes it through a `Linear(768,768)` and `tanh`, producing **[1, 768]**. `BertForSequenceClassification` applies dropout and its `Linear(768,2)` classifier. The two **logits** represent label 0 (negative) and label 1 (positive). The available quick checkpoint produced:

```text
logits       [ 0.8081, -0.8982]
softmax      [ 0.8464,  0.1536]
predict()    (0, 0.8464)  → negative
```

[`predict()`](../Source/src/sentiment_project/models/transformer.py#L132) returns only the top label and its softmax value. The full probability pair and logits above were obtained by directly loading the same checkpoint and calling the model. This is one illustrative quick-run prediction, not a calibrated certainty, an identified error, or a research score.

## 4. Training, validation, and the test boundary

The full run uses five balanced nested training sizes (500, 1,000, 2,000, 4,000, 8,000) and seeds 2028–2032, giving 25 Transformer configurations. [`train_once()`](../Source/src/sentiment_project/models/transformer.py#L56) sets the seed, creates a fresh pretrained sequence classifier for each condition, uses `AdamW(lr=2e-5)`, batch size 16, and up to three epochs. Each batch calls `zero_grad`, forward with labels, backpropagation, optimizer step, and scaler update. The model computes cross-entropy internally for two-class integer labels. On CUDA, `mixed_precision="auto"` enables float16 autocast and a gradient scaler. The quick run instead uses CPU, batch size 4, and one epoch.

After each epoch, [`evaluate()`](../Source/src/sentiment_project/models/transformer.py#L38) predicts the fixed validation set, and the best validation macro-F1 checkpoint is saved with `model.save_pretrained()` and `tokenizer.save_pretrained()` for the largest training size. The run records scores, timing, model revision, split hashes, and code hashes. [`run_pipeline.py`](../Source/src/sentiment_project/run_pipeline.py#L127) orchestrates validation; [`final_evaluate.py`](../Source/src/sentiment_project/evaluation/final_evaluate.py#L30) separately gates the one-time held-out test.

| Stage | Two-review CUDA training batch | One-review inference |
| --- | ---: | ---: |
| Character text | 22 and 17 characters | 22 characters |
| Token IDs + masks + types | each `[2, 16]` | each `[1, 13]` |
| Labels | `[2]` | none |
| Sum of pretrained embeddings | `[2, 16, 768]` | `[1, 13, 768]` |
| Q/K/V per attention head group | each `[2, 12, 16, 64]` | each `[1, 12, 13, 64]` |
| Attention scores per layer | `[2, 12, 16, 16]` | `[1, 12, 13, 13]` |
| Final contextual sequence | `[2, 16, 768]` | `[1, 13, 768]` |
| Pooled `[CLS]` | `[2, 768]` | `[1, 768]` |
| Class logits / probabilities | `[2, 2]` | `[1, 2]` |

The token IDs and quick prediction were reproduced locally. The full-run model weights were not loaded because this checkout contains Git LFS pointers for them.
