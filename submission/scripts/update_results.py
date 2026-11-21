"""Reproduce validation figures and tables from the saved project runs.

Run with the LSTM environment. This script never loads the held-out test set
and never retrains a neural model. Per-epoch histories were not saved.
"""

import csv
import hashlib
import json
import statistics
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer


PROJECT = Path(__file__).resolve().parents[2]
SOURCE = PROJECT / "Source"
SUBMISSION = PROJECT / "submission"
sys.path.insert(0, str(SOURCE / "src"))

from sentiment_project.models import baseline, lstm, transformer


LOCAL = SOURCE / "results/local_20261113T143936521553Z"
CURVE = SOURCE / "results/lstm_validation_20261118"
QUICK = SOURCE / "results/quick_20261114T133924029647Z"
OUTPUT = SUBMISSION / "result_artifacts"


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pm(values):
    return f"{statistics.mean(values):.4f}$\\pm${statistics.stdev(values):.4f}"


def table(caption, label, columns, header, rows):
    return "\n".join([
        r"\begin{table}[t]", "\\caption{" + caption + "}",
        "\\label{" + label + "}", r"\centering\footnotesize",
        r"\setlength{\tabcolsep}{3pt}", "\\begin{tabular}{" + columns + "}",
        r"\toprule", header + r" \\", r"\midrule",
        *[" & ".join(map(str, row)) + r" \\" for row in rows],
        r"\bottomrule", r"\end{tabular}", r"\end{table}", "",
    ])


def main():
    torch.set_num_threads(2)
    OUTPUT.mkdir(exist_ok=True)
    tables = SUBMISSION / "tables"
    manifests = {}
    inputs = {}
    for run in (LOCAL, CURVE, QUICK):
        manifest = json.loads((run / "manifest.json").read_text())
        assert manifest["status"] == "complete_validation_only"
        manifests[run.name] = manifest
        for split in ("train", "validation"):
            path = SOURCE / "data" / f"{split}.tsv"
            assert digest(path) == manifest["split_sha256"][split], split
            inputs[str(path.relative_to(PROJECT))] = digest(path)
        for path in (run / "manifest.json", *run.glob("*.csv")):
            inputs[str(path.relative_to(PROJECT))] = digest(path)
    for name, expected in manifests[CURVE.name]["code_sha256"].items():
        assert digest(SOURCE / "src/sentiment_project" / name) == expected
    full_runs = read_csv(CURVE / "lstm_learning_curve_runs.csv")
    expected = {(str(s), str(n)) for s in range(2028, 2033)
                for n in (500, 1000, 2000, 4000, 8000)}
    assert len(full_runs) == 25
    assert {(r["seed"], r["train_size"]) for r in full_runs} == expected
    local_lstm = read_csv(LOCAL / "lstm_learning_curve_runs.csv")
    local_bert = read_csv(LOCAL / "transformer_runs.csv")
    validation = baseline.load("validation")
    gold = [int(row["label"]) for row in validation]
    results, predictions = [], []

    def record(name, protocol, seed, train_size, predicted, expected_row):
        accuracy, macro_f1 = lstm.scores(gold, predicted)
        assert abs(accuracy - float(expected_row["val_accuracy"])) < 0.00011
        assert abs(macro_f1 - float(expected_row["val_macro_f1"])) < 0.00011
        counts = [[sum(y == a and p == b for y, p in zip(gold, predicted))
                   for b in (0, 1)] for a in (0, 1)]
        assert all(sum(row) == 1000 for row in counts)
        results.append(dict(model=name, protocol=protocol, seed=seed,
                            train_size=train_size, accuracy=accuracy, macro_f1=macro_f1,
                            tn=counts[0][0], fp=counts[0][1], fn=counts[1][0], tp=counts[1][1]))
        predictions.extend(dict(model=name, protocol=protocol, seed=seed,
                                review_id=row["id"], gold=y, predicted=p)
                           for row, y, p in zip(validation, gold, predicted))
        print(f"Verified {name} {protocol} seed={seed}: accuracy={accuracy:.4f}, macro-F1={macro_f1:.4f}", flush=True)

    classifier = baseline.fit(baseline.load("train"))
    record("Naive Bayes", "baseline", "--", 8000,
           [int(classifier(row["document"])) for row in validation],
           json.loads((LOCAL / "baseline.json").read_text()))
    for run, protocol, rows in ((CURVE, "20-epoch", full_runs), (LOCAL, "1-epoch", local_lstm)):
        largest = max(int(row["train_size"]) for row in rows)
        for row in rows:
            if int(row["train_size"]) != largest:
                continue
            path = run / "checkpoints" / f"lstm_seed_{row['seed']}.pt"
            inputs[str(path.relative_to(PROJECT))] = digest(path)
            model, saved = lstm.load_checkpoint(path)
            assert saved["epoch"] == int(row["best_epoch"])
            assert len(saved["train_ids"]) == largest
            loader = DataLoader(validation, batch_size=32,
                                collate_fn=lambda batch: lstm.collate(batch, saved["vocab"]))
            predicted = []
            with torch.no_grad():
                for tokens, lengths, _ in loader:
                    predicted.extend(model(tokens, lengths).argmax(1).tolist())
            record("LSTM", protocol, row["seed"], largest, predicted, row)
    for row in local_bert:
        checkpoint = LOCAL / "checkpoints" / f"transformer_seed_{row['seed']}"
        for path in checkpoint.iterdir():
            if path.is_file():
                inputs[str(path.relative_to(PROJECT))] = digest(path)
        tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(checkpoint, local_files_only=True)
        loader = transformer.batches(validation, tokenizer, 4, max_length=96)
        _, _, _, predicted = transformer.evaluate(model, loader, "cpu")
        record("KLUE BERT", "1-epoch", row["seed"], 500, predicted, row)
    for name, rows in (("validation_metrics.csv", results), ("validation_predictions.csv", predictions)):
        with (OUTPUT / name).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    # Summaries are recomputed from seed-level rows rather than copied blindly.
    rows = [["NB", "8,000", "--", "1", "0.8180", "0.8180"]]
    for name, budget, seeds, runs in (("LSTM", "1", "2", local_lstm),
                                     ("BERT", "1", "2", local_bert),
                                     ("LSTM", "20", "5", full_runs)):
        for size in sorted({int(r["train_size"]) for r in runs}):
            group = [r for r in runs if int(r["train_size"]) == size]
            rows.append([name, f"{size:,}", budget, seeds,
                         pm([float(r["val_accuracy"]) for r in group]),
                         pm([float(r["val_macro_f1"]) for r in group])])
    (tables / "validation_results.tex").write_text(table(
        "Validation accuracy and macro-F1 on 2,000 fixed reviews. Neural scores are mean $\\pm$ sample SD. Epochs denote maximum budget; each checkpoint is selected by validation macro-F1. NB is deterministic.",
        "tab:validation", "lrrrll", "Model & Train $n$ & Epochs & Seeds & Accuracy & Macro-F1", rows))

    confusion_rows = [[r["model"].replace("Naive Bayes", "NB").replace("KLUE BERT", "BERT"),
                       r["train_size"], r["protocol"].replace("-epoch", "").replace("baseline", "--"), r["seed"],
                       r["tn"], r["fp"], r["fn"], r["tp"]] for r in results]
    (tables / "confusion_results.tex").write_text(table(
        "Validation confusion counts for every saved main-run checkpoint. Rows are true classes and columns are predictions: TN/FP for negative, FN/TP for positive. Every row evaluates the same 1,000 negative and 1,000 positive reviews. E denotes epoch budget.",
        "tab:confusion", "lrrlrrrr", "Model & $n$ & E & Seed & TN & FP & FN & TP", confusion_rows))

    plot = [r"\begin{figure}[t]", r"\centering", r"\begin{tikzpicture}",
            r"\begin{axis}[width=\columnwidth,height=5.2cm,xmode=log,log basis x=2,",
            r"xmin=450,xmax=9000,ymin=0.55,ymax=0.86,xtick={500,1000,2000,4000,8000},",
            r"xticklabels={500,1000,2000,4000,8000},tick label style={font=\scriptsize},",
            r"label style={font=\small},xlabel={Labeled training reviews},ylabel={Validation score},",
            r"legend style={font=\tiny,at={(0.98,0.02)},anchor=south east},grid=major]"]
    for metric, style, label in (("val_macro_f1", "blue,mark=*", "LSTM macro-F1 (20 epochs)"),
                                 ("val_accuracy", "orange,dashed,mark=square*", "LSTM accuracy (20 epochs)")):
        coords = []
        for n in (500, 1000, 2000, 4000, 8000):
            values = [float(r[metric]) for r in full_runs if int(r["train_size"]) == n]
            coords.append(f"({n},{statistics.mean(values):.6f}) +- (0,{statistics.stdev(values):.6f})")
        plot += ["\\addplot+[" + style + ",error bars/.cd,y dir=both,y explicit] coordinates {" + " ".join(coords) + "};",
                 "\\addlegendentry{" + label + "}"]
    values = [float(r["val_macro_f1"]) for r in local_bert]
    plot += ["\\addplot+[red,only marks,mark=triangle*,error bars/.cd,y dir=both,y explicit] coordinates {(500," +
             f"{statistics.mean(values):.6f}) +- (0,{statistics.stdev(values):.6f})" + "};",
             r"\addlegendentry{BERT macro-F1 (1 epoch, local)}",
             r"\addplot[black,dotted,domain=450:9000] {0.8179883513};",
             r"\addlegendentry{NB macro-F1 (8,000 training reviews)}",
             r"\end{axis}", r"\end{tikzpicture}",
             r"\caption{LSTM data-size learning curve: mean and sample SD over five seeds. The BERT point uses two seeds, a one-epoch budget and 96-token truncation; the NB reference is trained at 8,000 only. They are contextual references, not matched-budget curves.}",
             r"\label{fig:learning}", r"\end{figure}"]
    plot.insert(-1, r"\Description{Validation macro-F1 and accuracy increase as LSTM training size grows from 500 to 8000; the separate local BERT point and baseline reference have different training protocols.}")
    (OUTPUT / "learning_curve.tex").write_text("\n".join(plot) + "\n")

    timing = [r"\begin{figure}[t]", r"\centering", r"\begin{tikzpicture}",
              r"\begin{axis}[width=\columnwidth,height=4.6cm,xmode=log,log basis x=2,",
              r"xtick={500,1000,2000,4000,8000},xticklabels={500,1000,2000,4000,8000},",
              r"tick label style={font=\scriptsize},label style={font=\small},",
              r"xlabel={Labeled training reviews},ylabel={Training time (seconds)},grid=major]",
              r"\addplot+[blue,mark=*,error bars/.cd,y dir=both,y explicit] coordinates {"]
    for n in (500, 1000, 2000, 4000, 8000):
        values = [float(r["train_seconds"]) for r in full_runs if int(r["train_size"]) == n]
        timing.append(f"({n},{statistics.mean(values):.4f}) +- (0,{statistics.stdev(values):.4f})")
    timing += [r"};\end{axis}\end{tikzpicture}",
               r"\caption{Recorded LSTM training time for the full 20-epoch budget, including validation, versus training-set size (five-seed mean and sample SD). This is a runtime curve, not a loss-versus-epoch history.}",
               r"\label{fig:runtime}", r"\end{figure}"]
    timing.insert(-1, r"\Description{Mean recorded LSTM training time increases from approximately 10 seconds at 500 reviews to 101 seconds at 8000 reviews, with error bars across five seeds.}")
    (OUTPUT / "training_time.tex").write_text("\n".join(timing) + "\n")
    cells = [r"\begin{figure}[t]", r"\centering\footnotesize"]
    for name, protocol, seed, title in (("Naive Bayes", "baseline", "--", "NB: 8,000 reviews"),
                                      ("LSTM", "20-epoch", "2028", "LSTM: 8,000 reviews, seed 2028"),
                                      ("KLUE BERT", "1-epoch", "2028", "BERT: 500 reviews, seed 2028")):
        row = next(r for r in results if (r["model"], r["protocol"], r["seed"]) == (name, protocol, seed))
        cells += ["\\textbf{" + title + r"}\par\smallskip", r"\begin{tabular}{lcc}",
                  r" & Predicted negative & Predicted positive \\"]
        for label, keys in (("True negative", ("tn", "fp")), ("True positive", ("fn", "tp"))):
            cells.append(label + " & " + " & ".join(
                f"\\cellcolor{{blue!{int(row[k] / 1000 * 55)}}}{row[k]} ({row[k]/10:.1f}\\%)" for k in keys) + r" \\")
        cells += [r"\end{tabular}\par\medskip"]
    cells += [r"\caption{Validation confusion matrices. Counts and row percentages are shown; darker cells indicate larger percentages. Neural panels use the first predefined seed, not the best seed. Protocols differ; all seed-level counts appear in Table~\ref{tab:confusion}.}",
              r"\label{fig:confusion}", r"\end{figure}"]
    cells.insert(-1, r"\Description{Three two-by-two validation confusion matrices show the baseline and seed 2028 for the 8000-review LSTM and 500-review local BERT. Exact counts and row percentages appear in each cell.}")
    (OUTPUT / "confusion_matrices.tex").write_text("\n".join(cells) + "\n")

    seed_rows = [[r["seed"], f"{int(r['train_size']):,}", r["best_epoch"],
                  f"{float(r['val_accuracy']):.4f}", f"{float(r['val_macro_f1']):.4f}",
                  f"{float(r['train_seconds']):.1f}"] for r in full_runs]
    (tables / "seed_results.tex").write_text(table(
        "All 25 completed LSTM learning-curve runs (20-epoch budget). Best epoch is selected on validation macro-F1. Times are recorded training seconds including validation.",
        "tab:seed-results", "rrrrrr", "Seed & Train $n$ & Best epoch & Accuracy & Macro-F1 & Time (s)", seed_rows).replace(r"\begin{table}[t]", r"\begin{table}[htbp]"))
    gap = [float(t["val_macro_f1"]) - float(l["val_macro_f1"])
           for l, t in zip(sorted(local_lstm, key=lambda r: r["seed"]), sorted(local_bert, key=lambda r: r["seed"]))]
    (OUTPUT / "local_gap.tex").write_text(pm(gap).replace("$", "") + "\n")
    (OUTPUT / "manifest.json").write_text(json.dumps({
        "status": "complete_validation_only", "generator_sha256": digest(Path(__file__)),
        "input_sha256": inputs, "validation_reviews": 2000,
        "test_scored": False, "epoch_history_available": False,
        "check": "Checkpoint predictions reproduce recorded validation accuracy and macro-F1 within 0.00011",
    }, indent=2) + "\n")
    print("Updated validation tables, learning/runtime curves, and confusion matrices.", flush=True)


if __name__ == "__main__":
    main()
