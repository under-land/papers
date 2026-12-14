#!/usr/bin/env sh
set -eu

PROJECT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
VENV_DIR="${PROJECT_DIR}/.venv"
PYTHON_BIN="${PYTHON:-python3}"

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    echo "Python interpreter not found: ${PYTHON_BIN}" >&2
    echo "Install Python 3, or set PYTHON=/path/to/python before running this script." >&2
    exit 1
fi

if ! "$PYTHON_BIN" -c 'import sys; raise SystemExit(sys.version_info < (3, 11))'; then
    echo "Alice requires Python 3.11 or newer (selected: $($PYTHON_BIN --version 2>&1))." >&2
    echo "Set PYTHON=/path/to/python3.11-or-newer and run setup.sh again." >&2
    exit 1
fi

echo "Creating virtual environment at ${VENV_DIR}"
"$PYTHON_BIN" -m venv "$VENV_DIR"

VENV_PYTHON="${VENV_DIR}/bin/python"

echo "Upgrading pip, setuptools, and wheel"
"$VENV_PYTHON" -m pip install --upgrade pip setuptools wheel

echo "Installing project requirements"
"$VENV_PYTHON" -m pip install -r "${PROJECT_DIR}/requirements.txt"

echo "Running a lightweight smoke check"
"$VENV_PYTHON" "${PROJECT_DIR}/go.py" --list-problems >/dev/null
"$VENV_PYTHON" "${PROJECT_DIR}/go.py" --list-solvers >/dev/null

cat <<EOF

Setup complete.

Activate the environment with:
  source .venv/bin/activate

Run the main study with:
  ./go.py ./exp/emo_study_adv2_2/
EOF
