#!/usr/bin/env bash
# Run Streamlit with the project root on PYTHONPATH so `app` is importable.
set -e
cd "$(dirname "$0")"
export PYTHONPATH="$(pwd)"
exec .venv/bin/streamlit run app/ui_streamlit.py "$@"
