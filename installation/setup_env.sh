#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

# Resolve runtime tools without relying on .bashrc.
export PATH="$HOME/.local/bin:$HOME/.juliaup/bin:$PATH"

# Install uv if missing.
if ! command -v uv >/dev/null 2>&1; then
    echo "Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi

echo "Setting up Python environment..."
uv sync --locked

# Read the required Julia version from Manifest.toml.
JULIA_VERSION=$(sed -n \
    's/^julia_version = "\(.*\)"/\1/p' \
    simulation/koma/Manifest.toml)

test -n "$JULIA_VERSION"

# Install Juliaup if missing.
if ! command -v juliaup >/dev/null 2>&1; then
    echo "Installing Juliaup..."
    curl -fsSL https://install.julialang.org | \
        sh -s -- --yes --default-channel="$JULIA_VERSION"
fi

echo "Setting up Julia $JULIA_VERSION..."
juliaup add "$JULIA_VERSION"

julia +"$JULIA_VERSION" \
    --project=simulation/koma \
    -e 'using Pkg; Pkg.instantiate()'

echo "Environment setup completed."
