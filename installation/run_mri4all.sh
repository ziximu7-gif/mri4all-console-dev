#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

sudo -v

exec uv run --locked python run_ui.py
