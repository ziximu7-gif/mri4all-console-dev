#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

echo "Setting up Python environment..."
uv sync --locked

JULIA_VERSION=$(sed -n \
    's/^julia_version = "\(.*\)"/\1/p' \
    simulation/koma/Manifest.toml)

test -n "$JULIA_VERSION"

echo "Setting up Julia $JULIA_VERSION..."

juliaup add "$JULIA_VERSION"

julia +"$JULIA_VERSION" \
    --project=simulation/koma \
    -e 'using Pkg; Pkg.instantiate()'

echo "Environment setup completed."
