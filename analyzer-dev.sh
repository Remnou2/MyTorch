#!/bin/bash
cd "$(dirname "$0")"
PYTHONPATH="$(pwd)" ./.venv/bin/python3 analyzer/main.py "$@"
