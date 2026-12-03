#!/usr/bin/env bash
# Project-local Linux Python, package caches and relocatable environment archive.
set -euo pipefail

NRIC_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
env_prefix="${NRIC_ROOT}/.python-env"
env_cache="${NRIC_ROOT}/.python-env-cache"
env_archive="${env_cache}/nric-net-linux-x86_64.tar.gz"

fail() { printf '[project-env] %s\n' "$*" >&2; exit 1; }

usage() {
    printf '%s\n' \
        'Usage: bash project_env.sh create|install|check|pack|restore|run COMMAND [ARGS...]' \
        '  create   Create .python-env with Python 3.11 and install project packages.' \
        '  install  Retry installation in this script-created environment.' \
        '  check    Check imports, versions and GPU availability once.' \
        '  pack     Save the working environment inside .python-env-cache.' \
        '  restore  Restore the saved archive after moving this project.' \
        '  run      Run a command using the project-local environment.' \
        'Python shortcut: bash project_python.sh SCRIPT.py [ARGS...]' \
        'CUDA toolkit override: NRIC_CUDA_HOME=/path/to/cuda-11.8'
}

configure_environment() {
    [[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]] || \
        fail 'This environment targets Linux x86_64, not Windows/macOS.'
    cd -- "${NRIC_ROOT}"
    # Changes are confined to this process and its children, not the caller's shell.
    unset PYTHONHOME PYTHONPATH PIP_TARGET PIP_PREFIX PIP_USER
    export NRIC_ROOT PYTHONNOUSERSITE=1
    export PATH="${env_prefix}/bin:${PATH}"
    export PIP_CONFIG_FILE=/dev/null
    export PIP_CONSTRAINT="${NRIC_ROOT}/requirements-project-torch.txt"
    export PIP_CACHE_DIR="${env_cache}/pip"
    export CONDA_PKGS_DIRS="${env_cache}/conda"
    export TORCH_HOME="${env_cache}/torch"
    export TORCH_EXTENSIONS_DIR="${env_cache}/torch_extensions"
    export TRITON_CACHE_DIR="${env_cache}/triton"
    export XDG_CACHE_HOME="${env_cache}/xdg"
    export TMPDIR="${env_cache}/tmp"
    mkdir -p -- "${TMPDIR}"
    local toolkit="${NRIC_CUDA_HOME:-/usr/local/cuda-11.8}"
    if [[ -d "${toolkit}" ]]; then
        export CUDA_HOME="${toolkit}" CUDACXX="${toolkit}/bin/nvcc"
        export PATH="${toolkit}/bin:${PATH}"
        export LD_LIBRARY_PATH="${env_prefix}/lib:${toolkit}/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
    else
        unset CUDA_HOME CUDACXX
        export LD_LIBRARY_PATH="${env_prefix}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
    fi
}

require_environment() {
    [[ -f "${env_prefix}/.nric-installed-prefix" ]] || \
        fail 'No managed environment. Run: bash project_env.sh create (or restore after moving).'
    [[ "$(<"${env_prefix}/.nric-installed-prefix")" == "${env_prefix}" ]] || \
        fail 'The project path changed. Run: bash project_env.sh restore. Do not run the moved Python directly.'
    [[ -x "${env_prefix}/bin/python" ]] || fail 'The project Python executable is missing.'
}

check_environment() {
    require_environment
    "${env_prefix}/bin/python" - <<'PY'
import importlib
import os
import sys
from importlib.metadata import version
from pathlib import Path

prefix = Path(os.environ['NRIC_ROOT']) / '.python-env'
if Path(sys.prefix).resolve() != prefix.resolve():
    raise SystemExit(f'Wrong Python prefix: {sys.prefix}')
expected = {
    'torch': '2.2.2+cu118', 'torchvision': '0.17.2+cu118',
    'torchaudio': '2.2.2+cu118', 'triton': '2.2.0',
    'numpy': '1.26.4', 'timm': '0.4.12',
}
for name, wanted in expected.items():
    actual = version(name)
    if actual != wanted:
        raise SystemExit(f'{name}: expected {wanted}, got {actual}')
for name in (
    'torch', 'torchvision', 'torchaudio', 'triton', 'numpy', 'timm',
    'cv2', 'scipy', 'pandas', 'einops', 'fvcore', 'yaml',
    'selective_scan_cuda_core', 'selective_scan_cuda_ndstate',
    'selective_scan_cuda_oflex',
):
    module = importlib.import_module(name)
    location = Path(module.__file__).resolve()
    if not location.is_relative_to(prefix.resolve()):
        raise SystemExit(f'{name} was imported outside the project: {location}')
import torch
if torch.version.cuda != '11.8' or not torch.cuda.is_available():
    raise SystemExit('PyTorch CUDA 11.8 / NVIDIA GPU is unavailable on this host.')
print(f'[project-env] Python: {sys.executable}')
print(f'[project-env] Torch: {torch.__version__}; GPU: {torch.cuda.get_device_name(0)}')
print('[project-env] Project-local imports and CUDA extension imports passed.')
PY
}

install_environment() {
    require_environment
    [[ -x "${CUDACXX:-/nonexistent}" ]] || fail 'Install CUDA Toolkit 11.8 or set NRIC_CUDA_HOME first.'
    "${CUDACXX}" --version | grep -q 'release 11\.8,' || fail 'CUDA Toolkit must be 11.8.'
    "${env_prefix}/bin/python" -m pip install -r requirements-project-torch.txt
    # Reuse the existing installer and its one final import check.
    # Torch/vision/audio and Conda-owned packaging tools are now constrained.
    MAX_JOBS="${MAX_JOBS:-4}" bash "${NRIC_ROOT}/install_nric_linux.sh"
    "${env_prefix}/bin/python" -m pip freeze --all > "${env_cache}/installed-requirements.txt"
    : > "${env_prefix}/.nric-ready"
    printf '[project-env] Ready. Use: bash project_python.sh SCRIPT.py [ARGS...]\n'
}

create_environment() {
    [[ ! -e "${env_prefix}" && ! -L "${env_prefix}" ]] || \
        fail '.python-env already exists; use install to retry, or check/run. Nothing was overwritten.'
    [[ -x "${CUDACXX:-/nonexistent}" ]] || fail 'Install CUDA Toolkit 11.8 or set NRIC_CUDA_HOME first.'
    "${CUDACXX}" --version | grep -q 'release 11\.8,' || fail 'CUDA Toolkit must be 11.8.'
    local conda_command="${CONDA_EXE:-}"
    if [[ -z "${conda_command}" ]]; then
        conda_command="$(command -v conda || true)"
    fi
    [[ -n "${conda_command}" ]] || fail 'Conda is required only for initial creation; install Miniconda/Miniforge first.'
    "${conda_command}" create --yes --copy --prefix "${env_prefix}" \
        --override-channels --channel conda-forge \
        python=3.11 pip=25.3 setuptools=75.8.0 wheel=0.45.1
    printf '%s\n' "${env_prefix}" > "${env_prefix}/.nric-installed-prefix"
    install_environment
}

pack_environment() {
    require_environment
    [[ -f "${env_prefix}/.nric-ready" ]] || fail 'Installation is incomplete. Run: bash project_env.sh install'
    [[ ! -f "${env_prefix}/.nric-restored" ]] || \
        fail 'Use the original archive for another move. Repacking an unpacked Conda environment is not supported; recreate to archive changed dependencies.'
    local temporary="${env_archive}.new.$$.tar.gz"
    "${env_prefix}/bin/python" "${env_prefix}/bin/conda-pack" \
        --prefix "${env_prefix}" --output "${temporary}" \
        --format tar.gz --compress-level 1
    if [[ -f "${env_archive}" ]]; then
        mv -- "${env_archive}" "${env_archive}.backup.$(date +%Y%m%d-%H%M%S-%N)"
    fi
    mv -- "${temporary}" "${env_archive}"
    printf '[project-env] Archive saved: %s\nKeep this archive for every future restore.\n' "${env_archive}"
}

restore_environment() {
    [[ -f "${env_archive}" ]] || fail 'Archive missing. Run pack on the original working project before moving it.'
    [[ ! -L "${env_prefix}" ]] || fail 'Refusing to replace a symlink at .python-env.'
    if [[ -e "${env_prefix}" ]]; then
        [[ -f "${env_prefix}/.nric-installed-prefix" ]] || fail 'Existing .python-env is not managed by this script; leave it untouched.'
        local backup="${env_prefix}.before-restore.$(date +%Y%m%d-%H%M%S-%N)"
        mv -- "${env_prefix}" "${backup}"
        printf '[project-env] Previous environment preserved: %s\n' "${backup}"
    fi
    mkdir -p -- "${env_prefix}"
    tar --extract --gzip --file "${env_archive}" --directory "${env_prefix}" --no-same-owner
    # Invoke the extracted Python explicitly; conda-unpack's shebang still
    # points to the old prefix until the relocation pass is complete.
    "${env_prefix}/bin/python" "${env_prefix}/bin/conda-unpack"
    printf '%s\n' "${env_prefix}" > "${env_prefix}/.nric-installed-prefix"
    : > "${env_prefix}/.nric-restored"
    check_environment
    : > "${env_prefix}/.nric-ready"
    printf '[project-env] Restored at: %s\n' "${env_prefix}"
}

main() {
    local action="${1:-help}"
    if [[ $# -gt 0 ]]; then shift; fi
    case "${action}" in
        help|-h|--help) usage; return ;;
        create|install|check|pack|restore|run) ;;
        *) usage >&2; fail "Unknown action: ${action}" ;;
    esac
    configure_environment
    case "${action}" in
        create) create_environment ;;
        install) install_environment ;;
        check) check_environment ;;
        pack) pack_environment ;;
        restore) restore_environment ;;
        run)
            require_environment
            [[ -f "${env_prefix}/.nric-ready" ]] || fail 'Installation is incomplete. Run: bash project_env.sh install'
            [[ $# -gt 0 ]] || fail 'run requires a command.'
            export CONDA_PREFIX="${env_prefix}" CONDA_DEFAULT_ENV="${env_prefix}"
            exec "$@"
            ;;
    esac
}

main "$@"
