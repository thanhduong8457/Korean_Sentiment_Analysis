# Local inference visualization

Use the project's working `LSTM` Conda environment, which already has PyTorch and Transformers. From the project root:

```bash
conda activate LSTM
python -m pip install -r requirements-app.txt
PYTHONPATH=Source/src python -m streamlit run app.py
```

For a fresh environment, first run `PYTHON_BOOTSTRAP=python3.12 bash scripts/setup_env.sh` (or use another Python 3.11+ interpreter supported by the pinned project dependencies), then install `requirements-app.txt` into `.sentiment-env` and run `.sentiment-env/bin/python -m streamlit run app.py` with `PYTHONPATH=Source/src`.

The app loads checkpoint files from `Source/results/` and performs inference locally. It makes no model or inference API calls. The sidebar selects a completed run and seed. `quick_90054` has locally loadable LSTM and Transformer weights in this checkout and is the default demonstration run. Its predictions are a **quick-run preview**, not final test results. The full-run `.pt` and `.safetensors` files currently present here are Git LFS pointers; download the actual weights before selecting those runs. A local tuned LSTM checkpoint can be entered as an optional path. When comparing it with a Transformer from a different run, treat the comparison as descriptive.

Enter a Korean review, choose **Transformer**, **LSTM**, or **Compare Both**, then press **Check**. Changing an input or sidebar choice does not run inference. The interface shows the checked text, class probabilities, confidence, measured latency, token IDs, tensor shapes, embedding values, and the model-specific trace. It provides interactive attention maps for BERT and hidden-state evolution for the LSTM. Open the tensor inspector to view a small slice or download the entire selected tensor as a NumPy `.npy` file.

Try these sentences:

- Positive example: `정말 재미있고 감동적인 영화였어요.`
- Negative example: `지루하고 재미없어서 다시는 안 볼래요.`
- Mixed example: `연기는 좋았지만 이야기는 별로였어요 ㅠㅠ`

These are input examples, not fixed expected predictions. The app always displays the loaded checkpoint's actual output.

## What each trace means

**LSTM.** The original review text is passed unchanged to the checkpoint-specific character vocabulary. `encode()` maps unknown characters to `UNK=1`; `collate()` produces integer IDs and the true length. The saved `SentimentLSTM` looks up learned embeddings and packs the sequence before its LSTM. Forward hooks capture its actual embedding output, last-layer hidden state at every character, final hidden and cell states, and the vector passed to the classifier. PyTorch's `nn.LSTM` does not expose a cell state for every character in this implementation, so the app shows only final cell states. There is no truncation in the model; the interface rejects reviews above 2,000 characters to keep a live demonstration responsive.

**Transformer.** The checkpoint's saved tokenizer adds special tokens and truncates to the selected run's `transformer_max_length` (96 for quick, 192 for full). A single review receives no padding; the attention mask records real token positions. Hooks capture actual word, position, token-type, and combined embeddings, plus the pooled classifier input. The model returns its encoder hidden states and attention matrices from an eager-attention forward pass. Layer and head selectors display those actual attention weights. The returned logits pass through softmax to produce the two displayed probabilities.

The class order is `0 = Negative`, `1 = Positive`. Timing starts before tokenization and ends after the traced forward pass, with GPU synchronization when applicable; checkpoint loading is excluded. The traces add capture overhead, so these times are for the visualization path rather than a production serving benchmark. Models are cached per Streamlit session in evaluation mode, and inference runs under `torch.inference_mode()`.

The app does not modify training code, saved weights, vocabularies, tokenizers, or the held-out test split. Its adapters live in `Source/src/sentiment_project/inference/adapters.py`, its charts in `inference/charts.py`, and the UI in `app.py`. Run `PYTHONPATH=Source/src python -m unittest Source.tests.test_inference -v` in the same environment to check the adapter contract against the project's original `predict()` functions.
