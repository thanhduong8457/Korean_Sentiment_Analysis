#!/usr/bin/env bash
set -euo pipefail
SOURCE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="$SOURCE_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
PYTHON="${PYTHON:-python}"
"$PYTHON" -c 'import torch' >/dev/null 2>&1 || { echo "PyTorch is unavailable in $PYTHON; activate the LSTM environment or set PYTHON." >&2; exit 2; }
exec "$PYTHON" -m sentiment_project.run_pipeline "${MODE:-quick}"
