#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if command -v latexmk >/dev/null 2>&1; then
    latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
elif [[ -x ../.sentiment-env/bin/tectonic ]]; then
    export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/tmp/tectonic-sentiment}"
    ../.sentiment-env/bin/tectonic main.tex --keep-logs
else
    echo "Install latexmk or Tectonic to build submission/main.pdf" >&2
    exit 2
fi
