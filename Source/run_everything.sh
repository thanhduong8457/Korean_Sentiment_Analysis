#!/usr/bin/env bash
set -euo pipefail
SOURCE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SOURCE_DIR/.." && pwd)"
export PYTHONPATH="$SOURCE_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
if [[ -z "${OMP_NUM_THREADS:-}" ]]; then
    if command -v nproc >/dev/null 2>&1; then
        OMP_NUM_THREADS="$(nproc)"
    else
        OMP_NUM_THREADS="$(sysctl -n hw.logicalcpu 2>/dev/null || echo 4)"
    fi
fi
export OMP_NUM_THREADS
if [[ -z "${PYTHON:-}" ]]; then
    if [[ -x "$PROJECT_ROOT/.sentiment-env/bin/python" ]]; then
        PYTHON="$PROJECT_ROOT/.sentiment-env/bin/python"
    elif [[ -x "$PROJECT_ROOT/.venv/bin/python" ]]; then
        PYTHON="$PROJECT_ROOT/.venv/bin/python"
    elif command -v python3 >/dev/null 2>&1; then
        PYTHON="$(command -v python3)"
    else
        PYTHON="$(command -v python)"
    fi
fi
"$PYTHON" -c 'import torch' >/dev/null 2>&1 || { echo "PyTorch is unavailable in $PYTHON; activate the LSTM environment or set PYTHON." >&2; exit 2; }
exec "$PYTHON" -m sentiment_project.run_pipeline "${MODE:-quick}"
