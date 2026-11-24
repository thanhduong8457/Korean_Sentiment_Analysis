"""Run the implemented validation pipeline with isolated quick or full outputs."""

import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

from .data import prepare_data
from .evaluation import learning_curve
from .models import baseline, lstm, transformer
from .reporting import paper_export


SOURCE = Path(__file__).resolve().parents[2]
FROZEN_FILES = ("models/baseline.py", "evaluation/learning_curve.py", "models/lstm.py",
                "models/transformer.py", "evaluation/subgroups.py")


def config_for(mode):
    if mode not in ("quick", "full"):
        raise ValueError("MODE must be quick or full")
    config = json.loads((SOURCE / "configs" / f"{mode}.json").read_text(encoding="utf-8"))
    valid_training = (
        isinstance(config["epochs"], int) and config["epochs"] > 0
        and len(config["seeds"]) >= 2
        and all(isinstance(seed, int) for seed in config["seeds"])
        and len(set(config["seeds"])) == len(config["seeds"])
        and config["train_sizes"] == sorted(set(config["train_sizes"]))
        and all(isinstance(size, int) and 0 < size <= 8000 and size % 2 == 0
                for size in config["train_sizes"])
        and config["device"] in ("cpu", "auto", "cuda", "mps")
    )
    if not valid_training:
        raise ValueError(f"Invalid {mode} configuration")
    valid_transformer = (
        config.get("transformer_model") == "klue/bert-base"
        and isinstance(config.get("transformer_epochs"), int) and config["transformer_epochs"] > 0
        and isinstance(config.get("transformer_batch_size"), int) and config["transformer_batch_size"] > 0
        and 0 < config.get("transformer_learning_rate", 0) < 1
        and isinstance(config.get("transformer_max_length"), int) and config["transformer_max_length"] > 0
        and config.get("mixed_precision", "auto") in ("auto", True, False)
    )
    if not valid_transformer:
        raise ValueError("Invalid Transformer configuration")
    return config


def audit_splits():
    rows = {name: baseline.load(name) for name in ("train", "validation", "test")}
    expected_sizes = {"train": 8000, "validation": 2000, "test": 2000}
    for name, group in rows.items():
        if len(group) != expected_sizes[name]:
            raise ValueError(f"{name} split has {len(group)} rows; expected {expected_sizes[name]}")
        if {row["label"] for row in group} != {"0", "1"} or sum(
            row["label"] == "0" for row in group
        ) != len(group) // 2:
            raise ValueError(f"{name} split is not balanced across labels 0 and 1")
    all_rows = [row for group in rows.values() for row in group]
    for field in ("document", "id"):
        if len({row[field] for row in all_rows}) != len(all_rows):
            raise ValueError(f"Split {field} values are not disjoint")
    hashes = {name: hashlib.sha256((SOURCE / "data" / f"{name}.tsv").read_bytes()).hexdigest() for name in rows}
    manifest = json.loads((SOURCE / "data/dataset_manifest.json").read_text(encoding="utf-8"))
    if any(manifest["splits"][name]["sha256"] != digest for name, digest in hashes.items()):
        raise ValueError("Split files differ from dataset_manifest.json")
    return hashes


def ensure_splits():
    present = [(SOURCE / "data" / f"{name}.tsv").is_file() for name in ("train", "validation", "test")]
    if any(present) and not all(present):
        raise FileNotFoundError("Only some fixed splits exist; restore the missing TSV files or remove all three before regeneration")
    if not any(present):
        prepare_data.main()
    elif not (SOURCE / "data/dataset_manifest.json").is_file():
        prepare_data.write_manifest()


def resolve_device(requested):
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is unavailable")
    return requested


def configure_runtime(device):
    """Use available host resources while keeping user overrides authoritative."""
    logical_cpus = os.cpu_count() or 1
    threads = int(os.environ.get("OMP_NUM_THREADS", logical_cpus))
    threads = max(1, min(threads, logical_cpus))
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(max(1, min(4, threads)))
    except RuntimeError:
        # PyTorch only allows changing this before parallel work starts.
        pass
    details = {
        "platform": platform.platform(),
        "logical_cpus": logical_cpus,
        "torch_threads": torch.get_num_threads(),
        "device": device,
    }
    if device == "cuda":
        torch.set_float32_matmul_precision("high")
        details.update({
            "accelerator": torch.cuda.get_device_name(0),
            "accelerator_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
            "cuda_runtime": torch.version.cuda,
        })
    elif device == "mps":
        details["accelerator"] = "Apple Metal Performance Shaders"
    else:
        details["accelerator"] = "CPU"
    return details


def check_pretrained(config, mode):
    from huggingface_hub import model_info
    try:
        revision = model_info(config["transformer_model"]).sha
        transformer.AutoTokenizer.from_pretrained(config["transformer_model"], revision=revision)
        pretrained = transformer.AutoModelForSequenceClassification.from_pretrained(
            config["transformer_model"], revision=revision, num_labels=2)
        del pretrained
        return revision
    except Exception as exc:
        raise RuntimeError(f"Cannot access pretrained {config['transformer_model']}; check Hugging Face connectivity before {mode} training") from exc


def run_stage(mode, stage, run_dir=None, device_override=None, revision=None):
    config = config_for(mode)
    if stage not in ("preflight", "baseline", "lstm", "transformer", "report"):
        raise ValueError(f"Unknown stage: {stage}")
    if stage == "preflight":
        check_pretrained(config, mode)
        return
    if stage == "transformer" and revision is None:
        revision = check_pretrained(config, mode)
    device = resolve_device(device_override or config["device"])
    runtime = configure_runtime(device)
    run_dir = Path(run_dir) if run_dir else SOURCE / "results" / f"{mode}_{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}"
    path = run_dir / "manifest.json"
    if path.exists():
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest["mode"] != mode or manifest["config"] != config or manifest["device"] != device:
            raise ValueError("Run mode, configuration, or device differs from the existing manifest")
        if manifest["status"] != "running":
            raise ValueError(f"Run is already {manifest['status']}")
        if stage in manifest.get("stages", []):
            raise ValueError(f"Stage already completed: {stage}")
    elif stage == "report":
        raise ValueError("Cannot export a run without a manifest")
    ensure_splits()
    split_hashes = audit_splits()
    if path.exists():
        if manifest["split_sha256"] != split_hashes:
            raise ValueError("Split hashes differ from the existing run")
        if any(manifest["code_sha256"][name] != hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
               for name in FROZEN_FILES):
            raise ValueError("Model or evaluation code changed during the run")
    else:
        run_dir.mkdir(parents=True)
        manifest = {"mode": mode, "config": config, "device": device, "split_sha256": split_hashes,
                    "dataset_manifest_sha256": hashlib.sha256((SOURCE / "data/dataset_manifest.json").read_bytes()).hexdigest(),
                    "torch": torch.__version__, "python": sys.version.split()[0], "runtime": runtime,
                    "status": "running", "stages": [],
                    "scope": "quick and full fine-tune klue/bert-base; no held-out test evaluation"}
        manifest["code_sha256"] = {name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
                                   for name in FROZEN_FILES}
        path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Run directory: {run_dir}", flush=True)
    try:
        if stage == "baseline":
            predictor = baseline.fit(baseline.load("train"))
            accuracy, macro_f1, _ = baseline.evaluate(baseline.load("validation"), predictor)
            (run_dir / "baseline.json").write_text(json.dumps({"val_accuracy": accuracy, "val_macro_f1": macro_f1}, indent=2) + "\n", encoding="utf-8")
            print(f"baseline val_macro_f1={macro_f1:.4f}", flush=True)
        elif stage == "lstm":
            pilot = lstm.main(epochs=config["epochs"], checkpoint=run_dir / "lstm_pilot.pt",
                              seed=config["seeds"][0], device=device)
            (run_dir / "pilot.json").write_text(json.dumps(pilot, indent=2) + "\n", encoding="utf-8")
            test_env = dict(os.environ, SENTIMENT_CHECKPOINT=str(run_dir / "lstm_pilot.pt"))
            tests = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", str(SOURCE / "tests"), "-v"],
                                   capture_output=True, text=True, env=test_env)
            (run_dir / "tests.log").write_text(tests.stdout + tests.stderr, encoding="utf-8")
            print(tests.stdout + tests.stderr, flush=True)
            tests.check_returncode()
            learning_curve.main(seeds=config["seeds"], sizes=config["train_sizes"], epochs=config["epochs"],
                                runs=run_dir / "lstm_learning_curve_runs.csv",
                                summary=run_dir / "lstm_learning_curve_summary.csv", device=device,
                                checkpoints=run_dir / "checkpoints")
            with (run_dir / "lstm_learning_curve_runs.csv").open(encoding="utf-8", newline="") as file:
                if len(list(csv.DictReader(file))) != len(config["seeds"]) * len(config["train_sizes"]):
                    raise ValueError("LSTM learning-curve grid is incomplete")
        elif stage == "transformer":
            manifest["transformer"] = transformer.learning_curve(
                config["transformer_model"], revision, config["seeds"], config["train_sizes"],
                config["transformer_epochs"], config["transformer_batch_size"],
                config["transformer_learning_rate"], config["transformer_max_length"], device, run_dir,
                save_full_checkpoints=True, mixed_precision=config.get("mixed_precision", "auto"))
        else:
            if manifest.get("stages") != ["baseline", "lstm", "transformer"]:
                raise ValueError("Baseline, LSTM, and Transformer must finish before report export")
            manifest["status"] = "complete_validation_only"
            path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            paper_export.export(run_dir)
            print(f"Completed {mode} validation pipeline: {run_dir}", flush=True)
            return
        manifest["stages"].append(stage)
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["error"] = str(exc)
        raise
    finally:
        path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main(mode, device_override=None):
    config = config_for(mode)
    revision = check_pretrained(config, mode)
    run_dir = SOURCE / "results" / f"{mode}_{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}"
    for stage in ("baseline", "lstm", "transformer", "report"):
        run_stage(mode, stage, run_dir, device_override=device_override, revision=revision)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("quick", "full"))
    parser.add_argument("stage", nargs="?", choices=("preflight", "baseline", "lstm", "transformer", "report"))
    parser.add_argument("--device", choices=("cpu", "auto", "cuda", "mps"))
    args = parser.parse_args()
    if args.stage:
        run_stage(args.mode, args.stage, os.environ.get("SENTIMENT_RUN_DIR"),
                  args.device or os.environ.get("SENTIMENT_DEVICE"))
    else:
        main(args.mode, args.device or os.environ.get("SENTIMENT_DEVICE"))
