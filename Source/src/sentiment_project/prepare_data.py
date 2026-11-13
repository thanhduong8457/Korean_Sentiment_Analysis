"""Create fixed, balanced NSMC splits for all project models."""

import csv
import random
import subprocess
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "Source" / "data"
SEED = 2027
NSMC_URL = "https://github.com/e9t/nsmc.git"
NSMC_REVISION = "cc0670e872d4ac27bfe36c87456783004b39ef6c"


def ensure_nsmc():
    repo = OUT / "nsmc"
    sources = (repo / "ratings_train.txt", repo / "ratings_test.txt")
    if not all(path.is_file() for path in sources):
        if (ROOT / ".git").exists():
            subprocess.run(["git", "submodule", "update", "--init", "--", "Source/data/nsmc"], cwd=ROOT, check=True)
        if not repo.exists():
            subprocess.run(["git", "clone", NSMC_URL, str(repo)], check=True)
            subprocess.run(["git", "-C", str(repo), "checkout", "--detach", NSMC_REVISION], check=True)
    if not all(path.is_file() for path in sources):
        raise FileNotFoundError("NSMC source files are missing; initialize the nsmc submodule before preparing splits")
    revision = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if revision != NSMC_REVISION:
        raise ValueError(f"NSMC revision {revision} differs from frozen split source {NSMC_REVISION}")


def read_reviews(path):
    rows = []
    with path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file, delimiter="\t"):
            text = row["document"].strip()
            if text and row["label"] in ("0", "1"):
                rows.append((row["id"], text, row["label"]))
    return rows


def sample(rows, per_class, rng):
    groups = {label: [row for row in rows if row[2] == label] for label in ("0", "1")}
    for group in groups.values():
        assert len(group) >= per_class
        rng.shuffle(group)
    selected = groups["0"][:per_class] + groups["1"][:per_class]
    rng.shuffle(selected)
    return selected


def write_split(name, rows):
    with (OUT / f"{name}.tsv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, delimiter="\t")
        writer.writerow(("id", "document", "label"))
        writer.writerows(rows)


def main():
    ensure_nsmc()
    train_source = read_reviews(OUT / "nsmc/ratings_train.txt")
    test_source = read_reviews(OUT / "nsmc/ratings_test.txt")

    # shortcut: exact-text matching misses near duplicates; extend if a manual audit finds leakage.
    labels = defaultdict(set)
    for _, text, label in train_source + test_source:
        labels[text].add(label)
    test_texts = {text for _, text, _ in test_source}
    seen = set()
    train_pool = []
    for row in train_source:
        if len(labels[row[1]]) == 1 and row[1] not in test_texts and row[1] not in seen:
            train_pool.append(row)
            seen.add(row[1])
    seen.clear()
    test_pool = []
    for row in test_source:
        if len(labels[row[1]]) == 1 and row[1] not in seen:
            test_pool.append(row)
            seen.add(row[1])

    rng = random.Random(SEED)
    development = sample(train_pool, 5000, rng)
    train = sample(development, 4000, rng)
    train_texts = {row[1] for row in train}
    validation = [row for row in development if row[1] not in train_texts]
    test = sample(test_pool, 1000, rng)
    assert (len(train), len(validation), len(test)) == (8000, 2000, 2000)
    assert len({row[1] for row in train + validation + test}) == 12000
    for name, rows in (("train", train), ("validation", validation), ("test", test)):
        assert sum(row[2] == "0" for row in rows) == len(rows) // 2
    OUT.mkdir(exist_ok=True)
    for name, rows in (("train", train), ("validation", validation), ("test", test)):
        write_split(name, rows)
        print(f"{name}: {len(rows)} reviews ({len(rows) // 2} per class)")


if __name__ == "__main__":
    main()
