#!/usr/bin/env bash
# Sets up a local virtualenv (first run only) and builds+opens the atlas.
set -e
cd "$(dirname "$0")"

if [ ! -d venv ]; then
    echo "Setting up virtual environment (first run only)..."
    python3 -m venv venv
    ./venv/bin/pip install -q --upgrade pip
    ./venv/bin/pip install -q -r requirements.txt
fi

./venv/bin/python build_atlas.py "$@"
