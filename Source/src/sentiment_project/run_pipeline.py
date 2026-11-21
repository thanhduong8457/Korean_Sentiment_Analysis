"""Run the implemented validation pipeline with isolated quick or full outputs."""

import csv
import hashlib
import json
import os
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
    if mode not in ("quick", "local", "full"):
        raise ValueError("MODE must be quick, local, or full")
    config = json.loads((SOURCE / "configs" / f"{mode}.json").read_text(encoding="utf-8"))
    if not (isinstance(config["epochs"], int) and config["epochs"] > 0
            and len(config["seeds"]) >= 2 and len(set(config["seeds"])) == len(config["seeds"])
            and all(isinstance(seed, int) for seed in config["seeds"])
            and config["train_sizes"] == sorted(set(config["train_sizes"]))
            and all(isinstance(size, int) and 0 < size <= 8000 and size % 2 == 0 for size in config["train_sizes"])
            and config["device"] in ("cpu", "auto", "cuda", "mps")):
        raise ValueError(f"Invalid {mode} configuration")
    if mode in ("local", "full") and not (config.get("transformer_model") == "klue/bert-base"
                                and isinstance(config.get("transformer_epochs"), int) and config["transformer_epochs"] > 0
                                and isinstance(config.get("transformer_batch_size"), int) and config["transformer_batch_size"] > 0
                                and 0 < config.get("transformer_learning_rate", 0) < 1
                                and isinstance(config.get("transformer_max_length"), int) and config["transformer_max_length"] > 0):
        raise ValueError("Invalid full Transformer configuration")
    return config


def audit_splits():
    rows = {name: baseline.load(name) for name in ("train", "validation", "test")}
    assert [len(rows[name]) for name in rows] == [8000, 2000, 2000]
    for name, group in rows.items():
        assert {row["label"] for row in group} == {"0", "1"}
        assert sum(row["label"] == "0" for row in group) == len(group) // 2
    assert len({row["document"] for group in rows.values() for row in group}) == 12000
    assert len({row["id"] for group in rows.values() for row in group}) == 12000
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


def main(mode):
    config = config_for(mode)
    device = resolve_device(config["device"])
    if mode in ("local", "full"):
        from huggingface_hub import model_info
        try:
            revision = model_info(config["transformer_model"]).sha
            # Check that weights and tokenizer can be downloaded before starting LSTM training.
            transformer.AutoTokenizer.from_pretrained(config["transformer_model"], revision=revision)
            pretrained = transformer.AutoModelForSequenceClassification.from_pretrained(
                config["transformer_model"], revision=revision, num_labels=2)
            del pretrained
        except Exception as exc:
            raise RuntimeError(f"Cannot access pretrained {config['transformer_model']}; check Hugging Face connectivity before {mode} training") from exc
    ensure_splits()
    split_hashes = audit_splits()
    run_dir = SOURCE / "results" / f"{mode}_{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}"
    run_dir.mkdir(parents=True)
    manifest = {"mode": mode, "config": config, "device": device, "split_sha256": split_hashes,
                "dataset_manifest_sha256": hashlib.sha256((SOURCE / "data/dataset_manifest.json").read_bytes()).hexdigest(),
                "torch": torch.__version__, "python": sys.version.split()[0], "status": "running",
                "scope": "quick tests a synthetic Transformer; local and full fine-tune klue/bert-base; no held-out test evaluation"}
    manifest["code_sha256"] = {name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
                               for name in FROZEN_FILES}
    path = run_dir / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Run directory: {run_dir}", flush=True)
    try:
        predictor = baseline.fit(baseline.load("train"))
        accuracy, macro_f1, _ = baseline.evaluate(baseline.load("validation"), predictor)
        baseline_result = {"val_accuracy": accuracy, "val_macro_f1": macro_f1}
        (run_dir / "baseline.json").write_text(json.dumps(baseline_result, indent=2) + "\n", encoding="utf-8")
        print(f"baseline val_macro_f1={macro_f1:.4f}", flush=True)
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
                            checkpoints=run_dir / "checkpoints" if mode in ("local", "full") else None)
        with (run_dir / "lstm_learning_curve_runs.csv").open(encoding="utf-8", newline="") as file:
            assert len(list(csv.DictReader(file))) == len(config["seeds"]) * len(config["train_sizes"])
        if mode in ("local", "full"):
            manifest["transformer"] = transformer.learning_curve(
                config["transformer_model"], revision, config["seeds"], config["train_sizes"],
                config["transformer_epochs"], config["transformer_batch_size"],
                config["transformer_learning_rate"], config["transformer_max_length"], device, run_dir,
                save_full_checkpoints=True)
        else:
            manifest["transformer"] = {"status": "synthetic_unit_test_only"}
        manifest["status"] = "complete_validation_only"
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["error"] = str(exc)
        raise
    finally:
        path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    export_status = SOURCE.parent / "submission" / "export_status.json"
    previous = json.loads(export_status.read_text(encoding="utf-8")).get("mode") if export_status.is_file() else None
    priority = {None: -1, "quick": 0, "local": 1, "full": 2}
    if priority[mode] >= priority[previous]:
        paper_export.export(run_dir)
    print(f"Completed {mode} validation pipeline: {run_dir}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) == 2 else "quick")
