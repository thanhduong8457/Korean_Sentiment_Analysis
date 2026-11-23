"""Fine-tune a pretrained Korean encoder for binary NSMC classification."""

import csv
import gc
import random
import statistics
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .baseline import load
from ..evaluation.learning_curve import nested_subsets
from .lstm import scores


def _is_cuda(device):
    return str(device).startswith("cuda")


def batches(rows, tokenizer, batch_size, shuffle=False, seed=0, max_length=192, device="cpu"):
    encoded = tokenizer([row["document"] for row in rows], truncation=True, max_length=max_length)
    examples = [({key: value[i] for key, value in encoded.items()}, int(row["label"]))
                for i, row in enumerate(rows)]

    def collate(items):
        tokens = tokenizer.pad([item[0] for item in items], return_tensors="pt",
                               pad_to_multiple_of=8 if _is_cuda(device) else None)
        tokens["labels"] = torch.tensor([item[1] for item in items])
        return tokens

    return DataLoader(examples, batch_size=batch_size, shuffle=shuffle,
                      generator=torch.Generator().manual_seed(seed) if shuffle else None, collate_fn=collate)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    gold, predicted = [], []
    started = time.perf_counter()
    use_amp = _is_cuda(device)
    for batch in loader:
        labels = batch.pop("labels")
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            logits = model(**{key: value.to(device, non_blocking=use_amp)
                              for key, value in batch.items()}).logits
        gold.extend(labels.tolist())
        predicted.extend(logits.argmax(dim=1).cpu().tolist())
    seconds = time.perf_counter() - started
    accuracy, macro_f1 = scores(gold, predicted)
    return accuracy, macro_f1, seconds, predicted


def train_once(train, validation, tokenizer, model_id, revision, seed, epochs, batch_size,
               learning_rate, max_length, device, checkpoint=None, mixed_precision="auto"):
    random.seed(seed)
    torch.manual_seed(seed)
    if _is_cuda(device):
        torch.cuda.manual_seed_all(seed)
    model = AutoModelForSequenceClassification.from_pretrained(model_id, revision=revision, num_labels=2).to(device)
    train_loader = batches(train, tokenizer, batch_size, shuffle=True, seed=seed,
                           max_length=max_length, device=device)
    val_loader = batches(validation, tokenizer, batch_size, max_length=max_length, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    use_amp = _is_cuda(device) and mixed_precision in ("auto", True)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best = (0, 0.0, -1.0, 0.0)
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                loss = model(**{key: value.to(device, non_blocking=use_amp)
                                for key, value in batch.items()}).loss
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        accuracy, macro_f1, inference_seconds, _ = evaluate(model, val_loader, device)
        if macro_f1 > best[2]:
            best = (epoch, accuracy, macro_f1, inference_seconds)
            if checkpoint is not None:
                checkpoint.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(checkpoint)
                tokenizer.save_pretrained(checkpoint)
    return (*best, time.perf_counter() - started)


def learning_curve(model_id, revision, seeds, sizes, epochs, batch_size, learning_rate,
                   max_length, device, output, save_full_checkpoints=False, mixed_precision="auto"):
    train_pool, validation = load("train"), load("validation")
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    runs = []
    output.mkdir(parents=True, exist_ok=True)
    with (output / "transformer_runs.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("seed", "train_size", "best_epoch", "val_accuracy", "val_macro_f1",
                         "val_infer_seconds", "train_seconds"))
        for seed in seeds:
            for size, subset in nested_subsets(train_pool, sizes, seed).items():
                checkpoint = output / "checkpoints" / f"transformer_seed_{seed}" if save_full_checkpoints and size == max(sizes) else None
                result = train_once(subset, validation, tokenizer, model_id, revision, seed, epochs,
                                    batch_size, learning_rate, max_length, device, checkpoint, mixed_precision)
                row = (seed, size, *result)
                writer.writerow(row)
                file.flush()
                runs.append(row)
                print(f"transformer seed={seed} n={size} val_macro_f1={result[2]:.4f} seconds={result[4]:.1f}", flush=True)
                gc.collect()
                if _is_cuda(device):
                    torch.cuda.empty_cache()
    with (output / "transformer_summary.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("train_size", "mean_val_accuracy", "sd_val_accuracy",
                         "mean_val_macro_f1", "sd_val_macro_f1", "mean_train_seconds", "mean_val_infer_seconds"))
        for size in sizes:
            group = [row for row in runs if row[1] == size]
            accuracy = [row[3] for row in group]
            f1 = [row[4] for row in group]
            writer.writerow((size, f"{statistics.mean(accuracy):.4f}", f"{statistics.stdev(accuracy):.4f}",
                             f"{statistics.mean(f1):.4f}", f"{statistics.stdev(f1):.4f}",
                             f"{statistics.mean(row[6] for row in group):.1f}",
                             f"{statistics.mean(row[5] for row in group):.3f}"))
    return {"model_id": model_id, "revision": revision, "tokenizer": tokenizer.__class__.__name__,
            "pretrained": True, "epochs": epochs, "batch_size": batch_size,
            "learning_rate": learning_rate, "max_length": max_length,
            "mixed_precision": _is_cuda(device) and mixed_precision in ("auto", True)}


def predict(checkpoint, texts, device="cpu", max_length=192):
    checkpoint = Path(checkpoint)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint).to(device).eval()
    inputs = tokenizer(texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
    with torch.no_grad():
        probabilities = model(**{key: value.to(device) for key, value in inputs.items()}).logits.softmax(dim=1).cpu()
    return [(int(row.argmax()), float(row.max())) for row in probabilities]
