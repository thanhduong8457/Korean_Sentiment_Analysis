"""Dependency-free character n-gram Naive Bayes sanity baseline."""

import csv
import math
import sys
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]


def load(name):
    with (ROOT / "data" / f"{name}.tsv").open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file, delimiter="\t"))


def features(text):
    text = text.strip()
    return Counter(text[i : i + n] for n in (2, 3) for i in range(len(text) - n + 1))


def fit(rows):
    counts = {"0": Counter(), "1": Counter()}
    documents = Counter()
    for row in rows:
        counts[row["label"]].update(features(row["document"]))
        documents[row["label"]] += 1
    vocabulary_size = len(counts["0"] | counts["1"])
    totals = {label: sum(counts[label].values()) + vocabulary_size for label in counts}

    def predict(text):
        grams = features(text)
        scores = {
            label: math.log(documents[label] / len(rows))
            + sum(freq * math.log((counts[label][gram] + 1) / totals[label]) for gram, freq in grams.items())
            for label in counts
        }
        return max(scores, key=scores.get)

    return predict


def evaluate(rows, predict):
    confusion = Counter((row["label"], predict(row["document"])) for row in rows)
    accuracy = sum(confusion[label, label] for label in ("0", "1")) / len(rows)
    f1 = []
    for label in ("0", "1"):
        tp = confusion[label, label]
        fp = sum(confusion[other, label] for other in ("0", "1") if other != label)
        fn = sum(confusion[label, other] for other in ("0", "1") if other != label)
        f1.append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0)
    return accuracy, sum(f1) / 2, confusion


def main():
    if sys.argv[1:] not in ([], ["--test"]):
        raise SystemExit("Usage: python -m sentiment_project.models.baseline [--test]")
    train = load("train")
    predict = fit(train)
    for name in (["test"] if sys.argv[1:] else ["validation"]):
        accuracy, macro_f1, confusion = evaluate(load(name), predict)
        print(f"{name}: accuracy={accuracy:.4f}, macro-F1={macro_f1:.4f}")
        print(f"  true 0: predicted 0={confusion['0', '0']}, predicted 1={confusion['0', '1']}")
        print(f"  true 1: predicted 0={confusion['1', '0']}, predicted 1={confusion['1', '1']}")


if __name__ == "__main__":
    main()
