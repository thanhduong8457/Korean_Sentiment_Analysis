"""Validation-only staged hyperparameter search for the character LSTM."""

import argparse
import csv
import hashlib
import json
import random
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from .learning_curve import nested_subsets
from ..models.baseline import evaluate as evaluate_baseline
from ..models.baseline import fit as fit_baseline
from ..models.baseline import load
from ..models.lstm import SentimentLSTM, build_vocab, collate, evaluate


ROOT = Path(__file__).resolve().parents[3]
SEEDS = (2028, 2029, 2030, 2031, 2032)
SCREEN_SEED = SEEDS[0]
EPOCHS = 20
BATCH_SIZE = 32
FINALISTS = 3

# This deliberately varies one or two factors at a time before trying larger
# combinations. The original 32/64 model is included as a reproducibility anchor.
SEARCH_CONFIGS = (
    {"name": "original", "embedding_size": 32, "hidden_size": 64, "num_layers": 1,
     "bidirectional": False, "dropout": 0.0, "learning_rate": 1e-3},
    {"name": "emb64", "embedding_size": 64, "hidden_size": 64, "num_layers": 1,
     "bidirectional": False, "dropout": 0.0, "learning_rate": 1e-3},
    {"name": "emb128", "embedding_size": 128, "hidden_size": 64, "num_layers": 1,
     "bidirectional": False, "dropout": 0.0, "learning_rate": 1e-3},
    {"name": "hidden128", "embedding_size": 64, "hidden_size": 128, "num_layers": 1,
     "bidirectional": False, "dropout": 0.0, "learning_rate": 1e-3},
    {"name": "hidden256", "embedding_size": 128, "hidden_size": 256, "num_layers": 1,
     "bidirectional": False, "dropout": 0.0, "learning_rate": 1e-3},
    {"name": "bilstm64", "embedding_size": 64, "hidden_size": 64, "num_layers": 1,
     "bidirectional": True, "dropout": 0.0, "learning_rate": 1e-3},
    {"name": "bilstm128", "embedding_size": 128, "hidden_size": 128, "num_layers": 1,
     "bidirectional": True, "dropout": 0.0, "learning_rate": 1e-3},
    {"name": "bilstm128_drop", "embedding_size": 128, "hidden_size": 128, "num_layers": 1,
     "bidirectional": True, "dropout": 0.3, "learning_rate": 1e-3},
    {"name": "bilstm128_lr_low", "embedding_size": 128, "hidden_size": 128, "num_layers": 1,
     "bidirectional": True, "dropout": 0.2, "learning_rate": 5e-4},
    {"name": "bilstm128_lr_high", "embedding_size": 128, "hidden_size": 128, "num_layers": 1,
     "bidirectional": True, "dropout": 0.2, "learning_rate": 2e-3},
    {"name": "stacked128", "embedding_size": 128, "hidden_size": 128, "num_layers": 2,
     "bidirectional": False, "dropout": 0.3, "learning_rate": 1e-3},
    {"name": "stacked_bilstm128", "embedding_size": 128, "hidden_size": 128, "num_layers": 2,
     "bidirectional": True, "dropout": 0.3, "learning_rate": 1e-3},
)

FIELDS = ("name", "embedding_size", "hidden_size", "num_layers", "bidirectional", "dropout",
          "learning_rate", "seed", "best_epoch", "val_accuracy", "val_macro_f1", "train_seconds")


def train_once(train, validation, config, seed, epochs=EPOCHS, device="cpu", checkpoint=None):
    random.seed(seed)
    torch.manual_seed(seed)
    vocab = build_vocab(train)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train, batch_size=BATCH_SIZE, shuffle=True, generator=generator,
                              collate_fn=lambda rows: collate(rows, vocab))
    validation_loader = DataLoader(validation, batch_size=BATCH_SIZE,
                                   collate_fn=lambda rows: collate(rows, vocab))
    model = SentimentLSTM(
        len(vocab) + 2, config["embedding_size"], config["hidden_size"],
        config["num_layers"], config["bidirectional"], config["dropout"],
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    loss_fn = nn.CrossEntropyLoss()
    best = (0, 0.0, -1.0)
    best_state = None
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        for tokens, lengths, labels in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(tokens.to(device), lengths), labels.to(device))
            loss.backward()
            optimizer.step()
        accuracy, macro_f1 = evaluate(model, validation_loader)
        if macro_f1 > best[2]:
            best = (epoch, accuracy, macro_f1)
            if checkpoint is not None:
                best_state = {key: value.cpu().clone() for key, value in model.state_dict().items()}
    seconds = time.perf_counter() - started
    if checkpoint is not None:
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": best_state, "vocab": vocab,
                    "embedding_size": config["embedding_size"], "hidden_size": config["hidden_size"],
                    "num_layers": config["num_layers"], "bidirectional": config["bidirectional"],
                    "dropout": config["dropout"], "learning_rate": config["learning_rate"],
                    "seed": seed, "train_size": len(train), "epoch": best[0],
                    "train_ids": [row["id"] for row in train]}, checkpoint)
    return (*best, seconds)


def result_row(config, seed, result):
    epoch, accuracy, macro_f1, seconds = result
    return {**config, "seed": seed, "best_epoch": epoch,
            "val_accuracy": round(accuracy, 4), "val_macro_f1": round(macro_f1, 4),
            "train_seconds": round(seconds, 1)}


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def split_hashes():
    return {name: hashlib.sha256((ROOT / "data" / f"{name}.tsv").read_bytes()).hexdigest()
            for name in ("train", "validation", "test")}


def main(output=None, device="cpu", epochs=EPOCHS):
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    output = Path(output) if output else ROOT / "results" / f"lstm_tuning_{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}"
    output.mkdir(parents=True, exist_ok=False)
    train_pool, validation = load("train"), load("validation")
    if len(train_pool) != 8000 or len(validation) != 2000:
        raise ValueError("Tuning requires the fixed 8,000/2,000 train/validation split")
    baseline_predict = fit_baseline(train_pool)
    baseline_accuracy, baseline_f1, _ = evaluate_baseline(validation, baseline_predict)
    source_files = (Path(__file__), ROOT / "src" / "sentiment_project" / "models" / "lstm.py")
    runtime = {"accelerator": torch.cuda.get_device_name(0) if device == "cuda" else device,
               "cuda_runtime": torch.version.cuda if device == "cuda" else None}
    manifest = {
        "status": "running", "scope": "validation-only LSTM tuning; held-out test not scored",
        "device": device, "torch": torch.__version__, "python": sys.version.split()[0], "runtime": runtime,
        "epochs": epochs, "batch_size": BATCH_SIZE,
        "screen_seed": SCREEN_SEED, "verification_seeds": list(SEEDS), "finalist_count": FINALISTS,
        "baseline_val_accuracy": baseline_accuracy, "baseline_val_macro_f1": baseline_f1,
        "split_sha256": split_hashes(),
        "code_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                        for path in source_files},
        "search_configs": list(SEARCH_CONFIGS),
    }
    manifest_path = output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    try:
        screen_train = nested_subsets(train_pool, (8000,), SCREEN_SEED)[8000]
        screen_rows = []
        for index, config in enumerate(SEARCH_CONFIGS, 1):
            result = train_once(screen_train, validation, config, SCREEN_SEED, epochs, device)
            row = result_row(config, SCREEN_SEED, result)
            screen_rows.append(row)
            write_rows(output / "screening.csv", screen_rows)
            print(f"screen {index}/{len(SEARCH_CONFIGS)} {config['name']}: "
                  f"epoch={row['best_epoch']} val_macro_f1={row['val_macro_f1']:.4f} "
                  f"seconds={row['train_seconds']:.1f}", flush=True)
        finalists = sorted(screen_rows, key=lambda row: row["val_macro_f1"], reverse=True)[:FINALISTS]
        finalist_configs = [next(config for config in SEARCH_CONFIGS if config["name"] == row["name"])
                            for row in finalists]
        verification_rows = []
        for config in finalist_configs:
            for seed in SEEDS:
                train = nested_subsets(train_pool, (8000,), seed)[8000]
                checkpoint = output / "checkpoints" / f"{config['name']}_seed_{seed}.pt"
                result = train_once(train, validation, config, seed, epochs, device, checkpoint)
                row = result_row(config, seed, result)
                verification_rows.append(row)
                write_rows(output / "verification_runs.csv", verification_rows)
                print(f"verify {config['name']} seed={seed}: epoch={row['best_epoch']} "
                      f"val_macro_f1={row['val_macro_f1']:.4f} seconds={row['train_seconds']:.1f}", flush=True)
        summaries = []
        for config in finalist_configs:
            group = [row for row in verification_rows if row["name"] == config["name"]]
            summaries.append({**config, "mean_val_accuracy": statistics.mean(row["val_accuracy"] for row in group),
                              "sd_val_accuracy": statistics.stdev(row["val_accuracy"] for row in group),
                              "mean_val_macro_f1": statistics.mean(row["val_macro_f1"] for row in group),
                              "sd_val_macro_f1": statistics.stdev(row["val_macro_f1"] for row in group),
                              "mean_train_seconds": statistics.mean(row["train_seconds"] for row in group)})
        summaries.sort(key=lambda row: row["mean_val_macro_f1"], reverse=True)
        summary_fields = tuple(finalist_configs[0]) + ("mean_val_accuracy", "sd_val_accuracy",
                                                       "mean_val_macro_f1", "sd_val_macro_f1",
                                                       "mean_train_seconds")
        with (output / "verification_summary.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=summary_fields)
            writer.writeheader()
            writer.writerows(summaries)
        winner = summaries[0]
        manifest.update({"status": "complete_validation_only", "finalists": [row["name"] for row in finalists],
                         "winner": winner, "winner_beats_baseline_mean":
                         winner["mean_val_macro_f1"] > baseline_f1, "test_scored": False})
        print(f"winner={winner['name']} mean_val_macro_f1={winner['mean_val_macro_f1']:.4f} "
              f"sd={winner['sd_val_macro_f1']:.4f} baseline={baseline_f1:.4f}", flush=True)
    except Exception as exc:
        manifest.update({"status": "failed", "error": str(exc)})
        raise
    finally:
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps", "auto"), default="auto")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args()
    print(main(args.output, args.device, args.epochs))
