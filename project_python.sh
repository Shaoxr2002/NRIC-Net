#!/usr/bin/env bash
# Use only NRIC-Net's project-local Python; no shell activation is required.
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
exec bash "${project_root}/project_env.sh" run \
    "${project_root}/.python-env/bin/python" "$@"
