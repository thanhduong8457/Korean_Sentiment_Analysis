#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
venv="$project_root/.sentiment-env"
python_command="${PYTHON_BOOTSTRAP:-python3}"
torch_version="${TORCH_VERSION:-2.14.1}"

if [[ ! -x "$venv/bin/python" ]]; then
    if "$python_command" -c 'import ensurepip' >/dev/null 2>&1; then
        "$python_command" -m venv "$venv"
    elif command -v conda >/dev/null 2>&1; then
        conda create --prefix "$venv" --override-channels --channel conda-forge python=3.12 pip --yes
    else
        echo "Python venv support or Conda is required to create $venv" >&2
        exit 2
    fi
fi

python="$venv/bin/python"
"$python" -m pip install --upgrade pip

case "$(uname -s)" in
    Darwin)
        "$python" -m pip install "torch==$torch_version"
        ;;
    Linux)
        if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
            "$python" -m pip install "torch==$torch_version" --index-url https://download.pytorch.org/whl/cu132
        else
            "$python" -m pip install "torch==$torch_version" --index-url https://download.pytorch.org/whl/cpu
        fi
        ;;
    *)
        echo "Unsupported OS: $(uname -s). Install PyTorch manually, then use requirements.txt." >&2
        exit 2
        ;;
esac

"$python" -m pip install -r "$project_root/requirements.txt"
"$python" -m pip install -r "$project_root/submission/requirements.txt"
"$python" - <<'PY'
import torch
print(f"torch={torch.__version__}")
print(f"cuda_available={torch.cuda.is_available()}")
print(f"mps_available={torch.backends.mps.is_available()}")
if torch.cuda.is_available():
    print(f"gpu={torch.cuda.get_device_name(0)}")
PY
