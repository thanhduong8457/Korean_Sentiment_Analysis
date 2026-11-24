# Presentation review map

The reviewed [`full_pipeline_presentation_2026-11-23.pptx`](full_pipeline_presentation_2026-11-23.pptx) has 39 slides. Its speaker notes contain the transcript.

| Slides | Content |
| --- | --- |
| 1–6 | Research question, fixed NSMC data, evidence flow, systems, and experiment budget |
| 7–18 | Tuned two-layer character LSTM, from raw review to logits and training |
| 19–30 | Pretrained KLUE BERT, from tokenizer to attention, classifier, and training |
| 31–39 | Validation results, tuning comparison, remaining test gate, and conclusion |

The five-size curves, timing, and confusion charts use the **original 32/64 LSTM**. The walkthrough and 8,000-review tuning result use the **128/128 two-layer LSTM**. Tuning was not repeated at the other four sizes. Both result sets are validation-only.

`scripts/generate_submission.py` produces a separate 15-slide validation draft named `validation_results_generated.pptx`; it does not regenerate this reviewed deck.
