"""Shared LSTM and GRU learning curves on nested balanced samples."""

import csv
import random
import statistics
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from ..models.baseline import load
from ..models.lstm import BATCH_SIZE, EPOCHS, SentimentLSTM, build_vocab, collate, evaluate


ROOT = Path(__file__).resolve().parents[3]
SIZES = (500, 1000, 2000, 4000, 8000)
SEEDS = (2028, 2029, 2030, 2031, 2032)
RUNS = ROOT / "data/lstm_learning_curve_runs.csv"
SUMMARY = ROOT / "data/lstm_learning_curve_summary.csv"


def nested_subsets(rows, sizes, seed):
    rng = random.Random(seed)
    groups = {label: [row for row in rows if row["label"] == label] for label in ("0", "1")}
    for group in groups.values():
        rng.shuffle(group)
    if any(size % 2 or size <= 0 or size // 2 > min(map(len, groups.values())) for size in sizes):
        raise ValueError("Each size must be positive, even, and available in both classes")
    return {size: groups["0"][: size // 2] + groups["1"][: size // 2] for size in sizes}


def train_once(train, validation, seed, epochs=EPOCHS, device="cpu", checkpoint=None,
               model_class=SentimentLSTM):
    torch.manual_seed(seed)
    vocab = build_vocab(train)
    train_loader = DataLoader(train, batch_size=BATCH_SIZE, shuffle=True,
                              collate_fn=lambda rows: collate(rows, vocab))
    validation_loader = DataLoader(validation, batch_size=BATCH_SIZE,
                                   collate_fn=lambda rows: collate(rows, vocab))
    model = model_class(len(vocab) + 2).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss()
    best = (0, 0.0, -1.0)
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
                torch.save({"state_dict": {key: value.cpu() for key, value in model.state_dict().items()},
                            "vocab": vocab, "embedding_size": model.embedding.embedding_dim,
                            "hidden_size": model.classifier.in_features, "seed": seed,
                            "train_size": len(train), "epoch": epoch,
                            "train_ids": [row["id"] for row in train]}, checkpoint)
    return (*best, time.perf_counter() - started)


def main(seeds=SEEDS, sizes=SIZES, epochs=EPOCHS, runs=RUNS, summary=SUMMARY, device="cpu",
         checkpoints=None, model_class=SentimentLSTM, model_name="lstm"):
    train_pool = load("train")
    validation = load("validation")
    assert len(train_pool) == 8000 and len(validation) == 2000
    if checkpoints is not None:
        checkpoints.mkdir(parents=True, exist_ok=True)
    rows = []
    with runs.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("seed", "train_size", "best_epoch", "val_accuracy", "val_macro_f1", "train_seconds"))
        for seed in seeds:
            for size, train in nested_subsets(train_pool, sizes, seed).items():
                checkpoint = checkpoints / f"{model_name}_seed_{seed}.pt" if checkpoints is not None and size == max(sizes) else None
                epoch, accuracy, macro_f1, seconds = train_once(train, validation, seed, epochs, device,
                                                                  checkpoint, model_class)
                row = (seed, size, epoch, round(accuracy, 4), round(macro_f1, 4), round(seconds, 1))
                writer.writerow(row)
                file.flush()
                rows.append(row)
                print(f"{model_name} seed={seed} n={size} best_epoch={epoch} val_macro_f1={macro_f1:.4f} seconds={seconds:.1f}", flush=True)
    with summary.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("train_size", "mean_val_macro_f1", "sd_val_macro_f1", "mean_val_accuracy", "sd_val_accuracy"))
        for size in sizes:
            group = [row for row in rows if row[1] == size]
            f1 = [row[4] for row in group]
            accuracy = [row[3] for row in group]
            writer.writerow((size, f"{statistics.mean(f1):.4f}", f"{statistics.stdev(f1):.4f}",
                             f"{statistics.mean(accuracy):.4f}", f"{statistics.stdev(accuracy):.4f}"))
    print(f"Saved {runs} and {summary}")


if __name__ == "__main__":
    main()
