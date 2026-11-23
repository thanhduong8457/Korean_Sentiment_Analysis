#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mode="${1:-full}"
if [[ "$mode" != "quick" && "$mode" != "full" ]]; then
    echo "Usage: bash scripts/run_all.sh [quick|full] [--device cpu|auto|cuda|mps]" >&2
    exit 2
fi
shift || true

export MODE="$mode"
if [[ $# -gt 0 ]]; then
    if [[ $# -ne 2 || "$1" != "--device" ]]; then
        echo "Usage: bash scripts/run_all.sh [quick|full] [--device cpu|auto|cuda|mps]" >&2
        exit 2
    fi
    export SENTIMENT_DEVICE="$2"
fi

exec bash "$project_root/Source/run_everything.sh"
