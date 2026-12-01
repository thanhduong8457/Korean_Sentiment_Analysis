"""Verify every tuning candidate across five seeds on frozen validation data."""

import argparse
import csv
import hashlib
import json
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

from . import lstm_tuning
from .learning_curve import nested_subsets
from ..models.baseline import load


ROOT = Path(__file__).resolve().parents[3]
SUMMARY_FIELDS = tuple(lstm_tuning.SEARCH_CONFIGS[0]) + (
    "mean_val_accuracy", "sd_val_accuracy", "mean_val_macro_f1",
    "sd_val_macro_f1", "mean_train_seconds",
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(output=None):
    if not torch.cuda.is_available():
        raise RuntimeError("The five-seed comparison requires the available CUDA accelerator")
    output = Path(output) if output else ROOT / "results" / f"lstm_verify_all_{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}"
    output.mkdir(parents=True, exist_ok=False)
    frozen = json.loads((ROOT / "data/dataset_manifest.json").read_text(encoding="utf-8"))
    split_hashes = {}
    for name in ("train", "validation"):
        split_hashes[name] = digest(ROOT / "data" / f"{name}.tsv")
        if split_hashes[name] != frozen["splits"][name]["sha256"]:
            raise ValueError(f"Frozen {name} split hash mismatch")
    train_pool, validation = load("train"), load("validation")
    if len(train_pool) != 8000 or len(validation) != 2000:
        raise ValueError("Expected frozen 8,000/2,000 train/validation split")
    sources = (Path(__file__), Path(lstm_tuning.__file__),
               ROOT / "src" / "sentiment_project" / "models" / "lstm.py",
               ROOT / "src" / "sentiment_project" / "evaluation" / "learning_curve.py")
    manifest = {
        "status": "running", "scope": "all 12 configurations x five seeds; validation only",
        "command": "PYTHONPATH=Source/src .sentiment-env/bin/python -m sentiment_project.evaluation.lstm_verify_all",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "host": platform.node(), "platform": platform.platform(),
        "accelerator": torch.cuda.get_device_name(0), "cuda_runtime": torch.version.cuda,
        "torch": torch.__version__, "python": sys.version.split()[0],
        "epochs": lstm_tuning.EPOCHS, "batch_size": lstm_tuning.BATCH_SIZE,
        "seeds": list(lstm_tuning.SEEDS), "train_reviews": 8000, "validation_reviews": 2000,
        "split_sha256": split_hashes, "dataset_manifest_sha256": digest(ROOT / "data/dataset_manifest.json"),
        "code_sha256": {str(path.relative_to(ROOT)): digest(path) for path in sources},
        "configs": list(lstm_tuning.SEARCH_CONFIGS), "test_scored": False,
    }
    path = output / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    rows = []
    started = time.perf_counter()
    try:
        for config in lstm_tuning.SEARCH_CONFIGS:
            for seed in lstm_tuning.SEEDS:
                train = nested_subsets(train_pool, (8000,), seed)[8000]
                checkpoint = output / "checkpoints" / f"{config['name']}_seed_{seed}.pt"
                result = lstm_tuning.train_once(train, validation, config, seed,
                                                 lstm_tuning.EPOCHS, "cuda", checkpoint)
                row = lstm_tuning.result_row(config, seed, result)
                rows.append(row)
                lstm_tuning.write_rows(output / "verification_runs.csv", rows)
                print(f"{len(rows):02d}/60 {config['name']} seed={seed} "
                      f"f1={row['val_macro_f1']:.4f} epoch={row['best_epoch']} "
                      f"seconds={row['train_seconds']:.1f}", flush=True)
        summary = []
        for config in lstm_tuning.SEARCH_CONFIGS:
            group = [row for row in rows if row["name"] == config["name"]]
            summary.append({**config,
                "mean_val_accuracy": statistics.mean(row["val_accuracy"] for row in group),
                "sd_val_accuracy": statistics.stdev(row["val_accuracy"] for row in group),
                "mean_val_macro_f1": statistics.mean(row["val_macro_f1"] for row in group),
                "sd_val_macro_f1": statistics.stdev(row["val_macro_f1"] for row in group),
                "mean_train_seconds": statistics.mean(row["train_seconds"] for row in group)})
        summary.sort(key=lambda row: row["mean_val_macro_f1"], reverse=True)
        with (output / "verification_summary.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=SUMMARY_FIELDS)
            writer.writeheader()
            writer.writerows(summary)
        manifest.update(status="complete_validation_only", winner=summary[0])
        print(f"winner={summary[0]['name']} mean_f1={summary[0]['mean_val_macro_f1']:.4f}", flush=True)
    except Exception as exc:
        manifest.update(status="failed", error=str(exc))
        raise
    finally:
        manifest.update(finished_utc=datetime.now(timezone.utc).isoformat(),
                        elapsed_seconds=time.perf_counter() - started,
                        completed_runs=len(rows))
        path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    print(main(args.output))
