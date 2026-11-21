"""Create fixed, balanced NSMC splits for all project models."""

import csv
import hashlib
import json
import random
import subprocess
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "Source" / "data"
SEED = 2027
NSMC_URL = "https://github.com/e9t/nsmc.git"
NSMC_REVISION = "cc0670e872d4ac27bfe36c87456783004b39ef6c"
MANIFEST = OUT / "dataset_manifest.json"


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


def file_record(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return {"bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def tsv_record(path):
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file, delimiter="\t")
        rows = sum(1 for _ in reader)
        columns = reader.fieldnames
    return {**file_record(path), "rows": rows, "columns": columns, "encoding": "utf-8"}


def write_manifest():
    ensure_nsmc()
    source = {name: read_reviews(OUT / "nsmc" / name)
              for name in ("ratings_train.txt", "ratings_test.txt")}
    splits = {name: read_reviews(OUT / f"{name}.tsv") for name in ("train", "validation", "test")}
    split_records = {name: tsv_record(OUT / f"{name}.tsv") for name in splits}
    expected = {"train": 8000, "validation": 2000, "test": 2000}
    train_keys = set(source["ratings_train.txt"])
    test_keys = set(source["ratings_test.txt"])
    for name, rows in splits.items():
        upstream = test_keys if name == "test" else train_keys
        if len(rows) != expected[name] or split_records[name]["rows"] != len(rows) or not set(rows) <= upstream:
            raise ValueError(f"{name} split does not match its NSMC source or expected size")
        if sum(row[2] == "0" for row in rows) != len(rows) // 2:
            raise ValueError(f"{name} split is not label-balanced")
    if len({row[0] for rows in splits.values() for row in rows}) != 12000:
        raise ValueError("Split IDs are not disjoint")
    if len({row[1] for rows in splits.values() for row in rows}) != 12000:
        raise ValueError("Split review texts are not disjoint")
    manifest = {
        "dataset": "Naver Sentiment Movie Corpus (NSMC)",
        "citation": "https://github.com/e9t/nsmc",
        "license_note": "Upstream README declares CC0 1.0",
        "source": {
            "git_url": NSMC_URL, "git_revision": NSMC_REVISION,
            "checkout_path": "Source/data/nsmc", "acquisition": "git submodule or pinned clone",
            "files": {name: {**tsv_record(OUT / "nsmc" / name), "usable_rows": len(rows)}
                      for name, rows in source.items()},
        },
        "preparation": {
            "script": "Source/src/sentiment_project/data/prepare_data.py",
            "script_sha256": file_record(Path(__file__))["sha256"],
            "seed": SEED,
            "rules": ["drop empty or invalid-label reviews", "exclude conflicting labels",
                      "exclude exact cross-source duplicate text from development",
                      "deduplicate exact text", "sample balanced disjoint 8000/2000/2000 splits"],
        },
        "splits": {name: {**split_records[name],
                          "labels": {label: sum(row[2] == label for row in rows) for label in ("0", "1")},
                          "upstream_file": "ratings_test.txt" if name == "test" else "ratings_train.txt"}
                   for name, rows in splits.items()},
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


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
    write_manifest()


if __name__ == "__main__":
    main()
