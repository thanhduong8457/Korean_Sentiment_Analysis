#!/usr/bin/env python3
"""Compatibility entry point for regenerating the current submission artifacts."""

import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "Source" / "results"
GENERATOR = Path(__file__).with_name("generate_submission.py")


def latest_complete_full_run():
    for candidate in sorted(RESULTS.glob("full_*"), reverse=True):
        manifest_path = candidate / "manifest.json"
        if not manifest_path.exists():
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("mode") == "full" and manifest.get("status") == "complete_validation_only":
            return candidate
    raise FileNotFoundError("No completed full validation run was found")


def main():
    command = [sys.executable, str(GENERATOR), str(latest_complete_full_run()), "--device", "auto"]
    subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
