"""Reproducible character-level LSTM pilot on the existing NSMC splits."""

import random
import statistics
import time
from collections import Counter
from pathlib import Path

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence
from torch.utils.data import DataLoader

from .baseline import load


ROOT = Path(__file__).resolve().parents[3]
CHECKPOINT = ROOT / "data" / "lstm_pilot.pt"
SEED = 2028
PAD, UNK = 0, 1
EMBEDDING_SIZE, HIDDEN_SIZE = 32, 64
BATCH_SIZE, EPOCHS = 32, 20


def balanced_pilot(rows, per_class, rng):
    groups = {label: [row for row in rows if row["label"] == label] for label in ("0", "1")}
    if any(len(group) < per_class for group in groups.values()):
        raise ValueError("Not enough rows for a balanced pilot")
    selected = rng.sample(groups["0"], per_class) + rng.sample(groups["1"], per_class)
    rng.shuffle(selected)
    return selected


def build_vocab(rows):
    chars = sorted({char for row in rows for char in row["document"]})
    return {char: index + 2 for index, char in enumerate(chars)}


def encode(text, vocab):
    return [vocab.get(char, UNK) for char in text]


def collate(rows, vocab):
    sequences = [torch.tensor(encode(row["document"], vocab), dtype=torch.long) for row in rows]
    lengths = torch.tensor([len(sequence) for sequence in sequences], dtype=torch.long)
    tokens = pad_sequence(sequences, batch_first=True, padding_value=PAD)
    labels = torch.tensor([int(row["label"]) for row in rows], dtype=torch.long)
    return tokens, lengths, labels


class SentimentLSTM(nn.Module):
    def __init__(self, vocab_size, embedding_size=EMBEDDING_SIZE, hidden_size=HIDDEN_SIZE,
                 num_layers=1, bidirectional=False, dropout=0.0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_size, padding_idx=PAD)
        self.lstm = nn.LSTM(embedding_size, hidden_size, num_layers=num_layers,
                            batch_first=True, bidirectional=bidirectional,
                            dropout=dropout if num_layers > 1 else 0.0)
        self.output_dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size * (2 if bidirectional else 1), 2)

    def forward(self, tokens, lengths):
        embedded = self.embedding(tokens)
        packed = pack_padded_sequence(embedded, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (hidden, _) = self.lstm(packed)
        if self.lstm.bidirectional:
            representation = torch.cat((hidden[-2], hidden[-1]), dim=1)
        else:
            representation = hidden[-1]
        return self.classifier(self.output_dropout(representation))


def scores(gold, predicted):
    if len(gold) != len(predicted) or not gold:
        raise ValueError("Expected nonempty, equally sized label lists")
    confusion = Counter(zip(gold, predicted))
    accuracy = sum(confusion[label, label] for label in (0, 1)) / len(gold)
    f1 = []
    for label in (0, 1):
        tp = confusion[label, label]
        fp = confusion[1 - label, label]
        fn = confusion[label, 1 - label]
        f1.append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0)
    return accuracy, sum(f1) / 2


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    gold, predicted = [], []
    device = next(model.parameters()).device
    for tokens, lengths, labels in loader:
        gold.extend(labels.tolist())
        predicted.extend(model(tokens.to(device), lengths).argmax(dim=1).cpu().tolist())
    return scores(gold, predicted)


def load_checkpoint(path=CHECKPOINT):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = SentimentLSTM(len(saved["vocab"]) + 2, saved["embedding_size"], saved["hidden_size"],
                          saved.get("num_layers", 1), saved.get("bidirectional", False),
                          saved.get("dropout", 0.0))
    model.load_state_dict(saved["state_dict"])
    model.eval()
    return model, saved


@torch.no_grad()
def predict(model, vocab, texts):
    if not texts or any(not text for text in texts):
        raise ValueError("Provide at least one nonempty review")
    rows = [{"document": text, "label": "0"} for text in texts]
    tokens, lengths, _ = collate(rows, vocab)
    probabilities = model(tokens.to(next(model.parameters()).device), lengths).softmax(dim=1).cpu()
    return [(int(row.argmax()), float(row.max())) for row in probabilities]


def main(epochs=EPOCHS, checkpoint=CHECKPOINT, seed=SEED, device="cpu"):
    started = time.perf_counter()
    random.seed(seed)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    train = balanced_pilot(load("train"), 500, rng)
    validation = balanced_pilot(load("validation"), 100, rng)
    vocab = build_vocab(train)
    lengths = sorted(len(row["document"]) for row in train)
    print(f"seed={seed}; training={len(train)} (500/class); validation={len(validation)} (100/class)")
    print(f"training lengths: min={lengths[0]}, median={statistics.median(lengths):g}, "
          f"p95={lengths[int(0.95 * len(lengths))]}, max={lengths[-1]}")
    print(f"vocabulary={len(vocab)} characters + PAD=0, UNK=1")
    samples = [
        ("ordinary", train[0]),
        ("negation/contrast", next(r for r in train if len(r["document"]) <= 30 and any(w in r["document"] for w in ("안", "못", "하지만", "그런데")))),
        ("emoticon", next(r for r in train if len(r["document"]) <= 30 and any(w in r["document"] for w in ("ㅋㅋ", "ㅎㅎ", "ㅠㅠ")))),
    ]
    for label, row in samples:
        print(f"{label}: {row['document']!r} (label={row['label']})")
        print(f"  tokens={list(row['document'])!r}")
        print(f"  ids={encode(row['document'], vocab)}")
    train_loader = DataLoader(train, batch_size=BATCH_SIZE, shuffle=True,
                              collate_fn=lambda rows: collate(rows, vocab))
    validation_loader = DataLoader(validation, batch_size=BATCH_SIZE,
                                   collate_fn=lambda rows: collate(rows, vocab))
    model = SentimentLSTM(len(vocab) + 2).to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    best_f1 = -1.0
    best_accuracy = 0.0
    print(f"optimizer=Adam(lr=0.001); loss=CrossEntropyLoss; batch_size={BATCH_SIZE}; epochs={epochs}; device={device}")
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for tokens, lengths, labels in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(tokens.to(device), lengths), labels.to(device))
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(labels)
        accuracy, macro_f1 = evaluate(model, validation_loader)
        print(f"epoch={epoch} train_loss={total_loss / len(train):.4f} val_accuracy={accuracy:.4f} val_macro_f1={macro_f1:.4f}")
        if macro_f1 > best_f1:
            best_f1 = macro_f1
            best_accuracy = accuracy
            torch.save({"state_dict": {key: value.cpu() for key, value in model.state_dict().items()}, "vocab": vocab,
                        "embedding_size": EMBEDDING_SIZE, "hidden_size": HIDDEN_SIZE,
                        "seed": seed, "epoch": epoch,
                        "train_ids": [row["id"] for row in train],
                        "validation_ids": [row["id"] for row in validation]}, checkpoint)
    best_model, saved = load_checkpoint(checkpoint)
    print(f"best_checkpoint={checkpoint} epoch={saved['epoch']} val_macro_f1={best_f1:.4f}")
    examples = ["정말 재미있고 또 보고 싶어요!", "지루하고 재미없어서 다시는 안 볼래요.", "연기는 좋았지만 이야기는 별로였어요 ㅠㅠ"]
    for text, (label, confidence) in zip(examples, predict(best_model, saved["vocab"], examples)):
        print(f"prediction={label} ({'positive' if label else 'negative'}, p={confidence:.3f}) text={text!r}")
    print(f"runtime_seconds={time.perf_counter() - started:.1f}")
    return {"seed": seed, "epochs": epochs, "best_epoch": saved["epoch"],
            "val_accuracy": best_accuracy, "val_macro_f1": best_f1}


if __name__ == "__main__":
    main()
