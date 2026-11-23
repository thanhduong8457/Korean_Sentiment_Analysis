# LSTM training flow

Run from the project root with `csh scripts/run_all.csh quick`; change `quick` to `full` for the full budget. `run_all.csh` runs the model scripts in sequence and exports the report only after all stages succeed. The LSTM script trains a small pilot and then the configured learning curve.

```mermaid
flowchart TD
    A[run_all.csh quick or full] --> B[setup.csh: paths, Python, device]
    B --> C[Preflight: pretrained model access]
    C --> D[baseline.csh: split audit and Naive Bayes]
    D --> E[lstm.csh: pilot, tests, learning curve]
    E --> F[gru.csh: matched character GRU learning curve]
    F --> G[transformer.csh: pretrained learning curve]
    G --> H[run_pipeline report: validate and export paper table]
    H --> I[submission/tables and RESULTS_PROVENANCE.md]
```

```mermaid
sequenceDiagram
    autonumber
    participant User
    participant Shell as scripts/run_all.csh
    participant Runner as run_pipeline.run_stage
    participant Prep as data.prepare_data
    participant Load as models.baseline.load
    participant Pilot as models.lstm.main
    participant Curve as evaluation.learning_curve.main
    participant Batch as models.lstm.collate
    participant Model as SentimentLSTM.forward
    participant GRU as SentimentGRU.forward
    participant Eval as models.lstm.evaluate
    participant Bert as models.transformer.learning_curve
    participant Files as Source/results/run_dir

    User->>Shell: csh scripts/run_all.csh quick (or full)
    Shell->>Shell: source setup.csh; preflight pretrained model
    Shell->>Runner: baseline.csh MODE baseline
    Runner->>Runner: config_for(MODE), resolve_device(config.device)
    Note over Runner: all stages share SENTIMENT_RUN_DIR and its manifest
    Runner->>Runner: ensure_splits()
    opt All three split TSVs are absent
        Runner->>Prep: main(): read pinned NSMC, clean, deduplicate, sample
        Prep-->>Runner: train 8000, validation 2000, test 2000, manifest
    end
    Runner->>Runner: audit_splits(): balance, disjoint IDs/texts, SHA-256
    Runner->>Files: create run directory and running manifest
    Runner->>Load: load(train), load(validation) for baseline
    Runner->>Files: baseline.json

    Shell->>Runner: lstm.csh MODE lstm
    Runner->>Pilot: main(epochs, first seed, device, lstm_pilot.pt)
    Pilot->>Load: load(train), load(validation)
    Load-->>Pilot: row dictionaries: id, document, label
    Pilot->>Pilot: balanced_pilot(): 1000 train, 200 validation
        Pilot->>Pilot: build_vocab(train) gives character IDs, PAD=0, UNK=1
    loop Pilot epochs
        Pilot->>Batch: DataLoader batch, B up to 32
        Batch-->>Pilot: tokens (B,T), lengths (B), labels (B)
        Pilot->>Model: tokens, lengths
        Model->>Model: embed (B,T,32), pack by lengths, LSTM hidden (1,B,64)
        Model-->>Pilot: classifier(hidden[-1]) logits (B,2)
        Pilot->>Pilot: CrossEntropyLoss, backward, Adam step
        Pilot->>Eval: evaluate on 200 sampled validation reviews
        Eval-->>Pilot: accuracy, macro-F1
        opt Macro-F1 improves
            Pilot->>Files: save lstm_pilot.pt
        end
    end
    Pilot-->>Runner: best epoch and validation metrics
    Runner->>Files: pilot.json and tests.log
    Runner->>Runner: run unit tests against lstm_pilot.pt

    Runner->>Curve: main(seeds, train_sizes, epochs, device)
    Curve->>Load: load(train), load(validation)
    Load-->>Curve: 8000 train rows, all 2000 validation rows
    loop Each seed and balanced nested training size
        Curve->>Curve: nested_subsets() and build_vocab(current train subset)
        loop Each epoch
            Curve->>Batch: training DataLoader batches, B up to 32
            Batch-->>Curve: tokens (B,T), lengths (B), labels (B)
            Curve->>Model: forward and train with CrossEntropyLoss and Adam
            Model-->>Curve: logits (B,2)
            Curve->>Eval: evaluate on all 2000 validation reviews
            Eval-->>Curve: accuracy, macro-F1
            opt Improved macro-F1 at largest size
                Curve->>Files: checkpoints/lstm_seed_{seed}.pt
            end
        end
        Curve->>Files: append lstm_learning_curve_runs.csv
    end
    Curve->>Files: lstm_learning_curve_summary.csv (mean and sample SD)
    Shell->>Runner: gru.csh MODE gru
    Runner->>Curve: main(same seeds, sizes, epochs, SentimentGRU)
    Curve->>Load: load(train), load(validation)
    Note over Curve: Same nested row IDs per seed and size as LSTM
    loop Each seed and balanced nested training size
        Curve->>Batch: collate character batches, tokens (B,T), lengths (B)
        Curve->>GRU: embed (B,T,32), pack, GRU hidden (1,B,64)
        GRU-->>Curve: classifier(hidden[-1]) logits (B,2)
        Curve->>Eval: train with Adam and cross entropy; validate macro-F1
        opt Improved macro-F1 at largest size
            Curve->>Files: checkpoints/gru_seed_{seed}.pt
        end
    end
    Curve->>Files: gru_learning_curve_runs.csv and summary.csv
    Shell->>Runner: transformer.csh MODE transformer
    Runner->>Bert: train pretrained klue/bert-base at the same seeds and sizes
    Bert->>Files: Transformer CSVs and largest-size checkpoints
    Shell->>Runner: MODE report
    Runner->>Files: complete_validation_only manifest and paper export
```

`T` is the longest character sequence in the current batch. `collate()` pads each review to `T`; `pack_padded_sequence()` uses `lengths` so the LSTM ignores padding. This is one label per review, with no sliding window; the model discards the LSTM's sequence outputs. The pilot logs average training loss each epoch; the learning-curve CSV records only the best epoch, validation scores, and total time for each seed and size.

| Mode | LSTM and GRU epochs | Learning-curve sizes | Seeds | Learning-curve checkpoints |
| --- | ---: | --- | --- | --- |
| `quick` | 1 | 500, 1000 | 2028, 2029 | Largest size per seed |
| `full` | 20 | 500, 1000, 2000, 4000, 8000 | 2028–2032 | Largest size per seed |

Quick-mode BERT uses one epoch, CPU, batch size 4, learning rate `0.00002`, and a 96-token maximum length. Full-mode BERT uses its separate settings in `configs/full.json`.

Code: [`run_all.csh`](../scripts/run_all.csh), [`setup.csh`](../scripts/setup.csh), [`run_pipeline.py`](src/sentiment_project/run_pipeline.py), [`prepare_data.py`](src/sentiment_project/data/prepare_data.py), [`baseline.load()`](src/sentiment_project/models/baseline.py), [`SentimentLSTM` and `lstm.main()`](src/sentiment_project/models/lstm.py), [`SentimentGRU`](src/sentiment_project/models/gru.py), [`learning_curve.main()`](src/sentiment_project/evaluation/learning_curve.py). Mode values come from [`configs/`](configs/). The runner audits the test split but does not train on or score it; held-out scoring is a separate command.
