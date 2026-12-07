#!/bin/bash
# Double-click to start the DDA-SGD demo (opens Chrome at http://127.0.0.1:8765).
# Everything runs locally; no internet connection is used.
cd "$(dirname "$0")" || exit 1
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
exec ./.venv/bin/python -B -W ignore server/app.py --open "$@"
