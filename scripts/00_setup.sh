#!/usr/bin/env bash
# Bootstraps the conversion pipeline. Idempotent.
# Creates a uv-managed virtual env at scripts/.venv and installs pinned deps.
set -euo pipefail

cd "$(dirname "$0")"
SCRIPT_DIR="$(pwd)"

if ! command -v uv >/dev/null 2>&1; then
    echo "uv not found. Install with: brew install uv" >&2
    exit 1
fi

if [[ ! -d ".venv" ]]; then
    uv venv --python 3.11 .venv
fi

# shellcheck disable=SC1091
source .venv/bin/activate
uv pip install -r requirements.txt

mkdir -p "${SCRIPT_DIR}/../artifacts"

cat <<EOF

Setup complete.
Next:    source scripts/.venv/bin/activate
         python scripts/01_download_hf.py
EOF
