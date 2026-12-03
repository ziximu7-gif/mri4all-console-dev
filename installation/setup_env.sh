#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

echo "Setting up Python environment..."
uv sync --locked

echo "Setting up Julia environment..."
julia --project=simulation/koma \
    -e 'using Pkg; Pkg.instantiate()'

echo "Environment setup completed."
