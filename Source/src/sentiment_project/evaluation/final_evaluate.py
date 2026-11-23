"""Score a completed, frozen full run on the held-out NSMC test split once."""

import csv
import hashlib
import json
import random
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from ..models import baseline, gru, lstm, transformer
from ..reporting import paper_export
from . import subgroups


SOURCE = Path(__file__).resolve().parents[3]


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def validate_full_run(run_dir):
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest["mode"] != "full" or manifest["status"] != "complete_validation_only" or not manifest.get("transformer", {}).get("pretrained"):
        raise ValueError("Final evaluation requires a completed full run with pretrained Transformer results")
    for name, expected in manifest["split_sha256"].items():
        if hashlib.sha256((SOURCE / "data" / f"{name}.tsv").read_bytes()).hexdigest() != expected:
            raise ValueError(f"{name} split changed after training")
    if manifest.get("dataset_manifest_sha256") and hashlib.sha256((SOURCE / "data/dataset_manifest.json").read_bytes()).hexdigest() != manifest["dataset_manifest_sha256"]:
        raise ValueError("Dataset manifest changed after training")
    for name, expected in manifest["code_sha256"].items():
        if hashlib.sha256((Path(__file__).parents[1] / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"{name} changed after training; freeze a new run before testing")
    seeds = manifest["config"]["seeds"]
    size = max(manifest["config"]["train_sizes"])
    has_gru = "gru" in manifest.get("stages", [])
    for name in (("lstm_learning_curve_runs.csv", "gru_learning_curve_runs.csv", "transformer_runs.csv")
                 if has_gru else ("lstm_learning_curve_runs.csv", "transformer_runs.csv")):
        rows = read_csv(run_dir / name)
        if {(int(row["seed"]), int(row["train_size"])) for row in rows} != {(seed, n) for seed in seeds for n in manifest["config"]["train_sizes"]}:
            raise ValueError(f"Incomplete {name}")
    for seed in seeds:
        if not (run_dir / "checkpoints" / f"lstm_seed_{seed}.pt").is_file():
            raise ValueError(f"Missing LSTM checkpoint for seed {seed}")
        if has_gru and not (run_dir / "checkpoints" / f"gru_seed_{seed}.pt").is_file():
            raise ValueError(f"Missing GRU checkpoint for seed {seed}")
        if not (run_dir / "checkpoints" / f"transformer_seed_{seed}" / "config.json").is_file():
            raise ValueError(f"Missing Transformer checkpoint for seed {seed}")
    return manifest, size


@torch.no_grad()
def recurrent_predictions(checkpoint, rows, device, load_model=lstm.load_checkpoint):
    model, saved = load_model(checkpoint)
    model.to(device).eval()
    loader = DataLoader(rows, batch_size=32, collate_fn=lambda batch: lstm.collate(batch, saved["vocab"]))
    predictions = []
    started = time.perf_counter()
    for tokens, lengths, _ in loader:
        predictions.extend(model(tokens.to(device), lengths).argmax(dim=1).cpu().tolist())
    return predictions, time.perf_counter() - started


@torch.no_grad()
def transformer_predictions(checkpoint, rows, batch_size, max_length, device):
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint).to(device)
    loader = transformer.batches(rows, tokenizer, batch_size, max_length=max_length)
    _, _, seconds, predictions = transformer.evaluate(model, loader, device)
    return predictions, seconds


def record(model_name, seed, rows, predictions, training_seconds, inference_seconds):
    gold = [int(row["label"]) for row in rows]
    accuracy, macro_f1 = lstm.scores(gold, predictions)
    counts = Counter(zip(gold, predictions))
    return {"model": model_name, "seed": seed, "n": len(rows), "accuracy": accuracy,
            "macro_f1": macro_f1, "tn": counts[0, 0], "fp": counts[0, 1],
            "fn": counts[1, 0], "tp": counts[1, 1],
            "train_seconds": training_seconds, "test_infer_seconds": inference_seconds}


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main(run_dir):
    run_dir = Path(run_dir).resolve()
    manifest, size = validate_full_run(run_dir)
    output = run_dir / "final_test"
    if output.exists():
        raise FileExistsError("Final test output already exists; do not rerun or tune on test results")
    output.mkdir()
    status = {"status": "running", "run": run_dir.name, "split_sha256": manifest["split_sha256"],
              "code_sha256": manifest["code_sha256"], "device": manifest["device"]}
    (output / "manifest.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    try:
        rows = baseline.load("test")
        gold = [int(row["label"]) for row in rows]
        device = manifest["device"]
        seeds = manifest["config"]["seeds"]
        training = {}
        training_files = [("lstm_learning_curve_runs.csv", "LSTM"), ("transformer_runs.csv", "Transformer")]
        if "gru" in manifest.get("stages", []):
            training_files.append(("gru_learning_curve_runs.csv", "GRU"))
        for name, model_name in training_files:
            training.update({(model_name, int(row["seed"])): float(row["train_seconds"])
                             for row in read_csv(run_dir / name) if int(row["train_size"]) == size})
        started = time.perf_counter()
        predictor = baseline.fit(baseline.load("train"))
        baseline_train = time.perf_counter() - started
        started = time.perf_counter()
        baseline_pred = [int(predictor(row["document"])) for row in rows]
        baseline_infer = time.perf_counter() - started
        results = [record("Naive Bayes", "deterministic", rows, baseline_pred, baseline_train, baseline_infer)]
        subgroup_rows = []
        predictions_rows = []
        for seed in seeds:
            outputs = {
                "LSTM": recurrent_predictions(run_dir / "checkpoints" / f"lstm_seed_{seed}.pt", rows, device),
                "Transformer": transformer_predictions(run_dir / "checkpoints" / f"transformer_seed_{seed}", rows,
                                                       manifest["config"]["transformer_batch_size"],
                                                       manifest["config"]["transformer_max_length"], device),
            }
            if "gru" in manifest.get("stages", []):
                outputs["GRU"] = recurrent_predictions(run_dir / "checkpoints" / f"gru_seed_{seed}.pt",
                                                        rows, device, gru.load_checkpoint)
            for name, (predictions, seconds) in outputs.items():
                results.append(record(name, seed, rows, predictions, training[name, seed], seconds))
                for group in ("negation", "contrast", "both", "neither"):
                    selected = [i for i, row in enumerate(rows) if group in subgroups.groups(row["document"])]
                    if selected:
                        accuracy, f1 = lstm.scores([gold[i] for i in selected], [predictions[i] for i in selected])
                        subgroup_rows.append({"model": name, "seed": seed, "group": group,
                                              "n": len(selected), "accuracy": accuracy, "macro_f1": f1})
            for index, row in enumerate(rows):
                tag = subgroups.flags(row["document"])
                prediction_row = {"seed": seed, "id": row["id"], "document": row["document"],
                                  "label": row["label"], "lstm_pred": outputs["LSTM"][0][index],
                                  "transformer_pred": outputs["Transformer"][0][index],
                                  "negation": int(tag["negation"]), "contrast": int(tag["contrast"])}
                if "GRU" in outputs:
                    prediction_row["gru_pred"] = outputs["GRU"][0][index]
                predictions_rows.append(prediction_row)
        write_csv(output / "metrics.csv", results)
        write_csv(output / "subgroups.csv", subgroup_rows)
        write_csv(output / "predictions.csv", predictions_rows)
        first_seed = [row for row in predictions_rows if row["seed"] == seeds[0] and
                      any(row[f"{name}_pred"] != int(row["label"]) for name in
                          (("lstm", "gru", "transformer") if "gru_pred" in row else ("lstm", "transformer")))]
        random.Random(2028).shuffle(first_seed)
        candidates = [dict(row, human_note="") for row in first_seed[:40]]
        if candidates:
            write_csv(output / "error_review_candidates.csv", candidates)
        summary = []
        for name in (("Naive Bayes", "LSTM", "GRU", "Transformer")
                     if "gru" in manifest.get("stages", []) else ("Naive Bayes", "LSTM", "Transformer")):
            group = [row for row in results if row["model"] == name]
            summary.append({"model": name, "seeds": len(group),
                            "mean_accuracy": statistics.mean(row["accuracy"] for row in group),
                            "sd_accuracy": statistics.stdev(row["accuracy"] for row in group) if len(group) > 1 else "",
                            "mean_macro_f1": statistics.mean(row["macro_f1"] for row in group),
                            "sd_macro_f1": statistics.stdev(row["macro_f1"] for row in group) if len(group) > 1 else "",
                            "mean_train_seconds": statistics.mean(row["train_seconds"] for row in group),
                            "mean_test_infer_seconds": statistics.mean(row["test_infer_seconds"] for row in group)})
        write_csv(output / "summary.csv", summary)
        status["status"] = "complete"
        status["review_status"] = "40 candidate errors selected; manual annotation pending"
    except Exception as exc:
        status["status"] = "failed"
        status["error"] = str(exc)
        raise
    finally:
        (output / "manifest.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    paper_export.export(run_dir)
    print(f"Saved held-out results: {output}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python -m sentiment_project.evaluation.final_evaluate Source/results/<completed-full-run>")
    main(sys.argv[1])
