#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../positive-nn-experiments"

if command -v uv >/dev/null 2>&1; then
    if [[ ! -x .venv/bin/python ]]; then
        uv venv --python 3.12 .venv
    fi
    install=(uv pip install --python .venv/bin/python)
    cpu_index=(--index https://download.pytorch.org/whl/cpu)
else
    if [[ ! -x .venv/bin/python ]]; then
        python3 -m venv .venv
    fi
    install=(.venv/bin/python -m pip install --no-input)
    cpu_index=(--extra-index-url https://download.pytorch.org/whl/cpu)
fi

# Avoid the CUDA download on CPU-only Linux hosts. macOS uses the standard wheel.
if [[ "$(uname -s)" == Linux ]] && ! nvidia-smi >/dev/null 2>&1; then
    "${install[@]}" 'torch==2.8.0+cpu' "${cpu_index[@]}"
fi
"${install[@]}" -r positive_lab/requirements.txt huggingface_hub
