#!/usr/bin/env bash
set -euo pipefail

# Install the complete NRIC-Net Python/CUDA environment in the active Python
# environment. System CUDA, the NVIDIA driver and the C/C++ compiler must
# already be installed; see README.md.

NRIC_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${NRIC_ROOT}"

python - <<'PY'
import sys

if sys.version_info[:2] not in {(3, 10), (3, 11)}:
    raise SystemExit(
        "NRIC-Net requires Python 3.10 or 3.11 for this locked environment; "
        f"current interpreter is {sys.version.split()[0]}."
    )
print(f"[NRIC-Net] Python: {sys.version.split()[0]}")
PY

if ! command -v nvcc >/dev/null 2>&1; then
    echo "[NRIC-Net] ERROR: nvcc was not found. Install CUDA Toolkit 11.8 first." >&2
    exit 1
fi

CUDA_RELEASE="$(nvcc --version | sed -n 's/.*release \([0-9][0-9.]*\).*/\1/p' | head -n 1)"
if [[ "${CUDA_RELEASE}" != 11.8* ]]; then
    echo "[NRIC-Net] ERROR: CUDA Toolkit 11.8 is required; nvcc reports ${CUDA_RELEASE:-unknown}." >&2
    exit 1
fi
echo "[NRIC-Net] CUDA toolkit: ${CUDA_RELEASE}"

# PyTorch is preinstalled in the target environment. Verify it before pip
# resolves torchvision/torchaudio or attempts to compile the local extension.
python - <<'PY'
import torch

if torch.__version__.split("+", 1)[0] != "2.2.2":
    raise SystemExit(f"Expected preinstalled torch 2.2.2, got {torch.__version__}")
if torch.version.cuda != "11.8":
    raise SystemExit(f"Expected PyTorch CUDA runtime 11.8, got {torch.version.cuda}")
if not torch.cuda.is_available():
    raise SystemExit("PyTorch cannot access CUDA in the active environment")
print(f"[NRIC-Net] preinstalled torch={torch.__version__}, CUDA runtime={torch.version.cuda}")
PY

python -m pip install --upgrade "pip>=24.3,<26.0"
python -m pip install -r requirements-linux.txt

# setup.py imports torch while constructing the extension. It must therefore
# run only after the pinned PyTorch stack above is present.
python -m pip install --force-reinstall --no-build-isolation --no-deps ./kernels/selective_scan

python - <<'PY'
import cv2
import einops
import fvcore
import numpy
import pandas
import scipy
import timm
import torch
import torchaudio
import triton
import torchvision
import yaml

if torch.__version__.split("+", 1)[0] != "2.2.2":
    raise SystemExit(f"Unexpected torch version: {torch.__version__}")
if torchvision.__version__ != "0.17.2+cu118":
    raise SystemExit(f"Unexpected torchvision version: {torchvision.__version__}")
if torchaudio.__version__ != "2.2.2+cu118":
    raise SystemExit(f"Unexpected torchaudio version: {torchaudio.__version__}")
if triton.__version__ != "2.2.0":
    raise SystemExit(f"Unexpected triton version: {triton.__version__}")
if torch.version.cuda != "11.8":
    raise SystemExit(f"Unexpected PyTorch CUDA runtime: {torch.version.cuda}")

import selective_scan_cuda_core
import selective_scan_cuda_ndstate
import selective_scan_cuda_oflex

print(f"[NRIC-Net] torch={torch.__version__}, CUDA runtime={torch.version.cuda}")
print(f"[NRIC-Net] CUDA available={torch.cuda.is_available()}")
print("[NRIC-Net] Python dependencies and selective-scan extensions are ready.")
PY
