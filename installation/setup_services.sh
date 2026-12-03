#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

BASE=/opt/mri4all
PROJECT="$BASE/console"
SERVICE_USER="$(id -un)"

if [[ "$(id -u)" -eq 0 ]]; then
    echo "Run this script as the normal development user."
    exit 1
fi

if [[ "$(pwd -P)" != "$PROJECT" ]]; then
    echo "MRI4ALL must be installed at $PROJECT"
    exit 1
fi

test -x "$PROJECT/.venv/bin/python"

sudo -v

for dir in data config logs; do
    if [[ ! -d "$BASE/$dir" ]]; then
        sudo install -d \
            -o "$SERVICE_USER" \
            -g "$(id -gn)" \
            "$BASE/$dir"
    fi

    if [[ ! -w "$BASE/$dir" ]]; then
        echo "Directory is not writable: $BASE/$dir"
        exit 1
    fi
done

if [[ ! -f external/marcos_client/local_config.py ]]; then
    cp external/marcos_client/local_config.py.example \
       external/marcos_client/local_config.py
fi

for service in acq recon; do
    if systemctl is-active --quiet "mri4all_${service}"; then
        echo "Stop MRI4ALL services before installing units."
        exit 1
    fi
done

for service in acq recon; do
    sed "s/^User=.*/User=$SERVICE_USER/" \
        "installation/mri4all_${service}.service" |
        sudo tee \
        "/etc/systemd/system/mri4all_${service}.service" \
        > /dev/null
done

sudo systemctl daemon-reload

echo "MRI4ALL systemd services installed."
