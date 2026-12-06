#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"

case "${1:-rf-scope}" in
  rf-scope) timing=() ;;
  rf-scope-timing) timing=(--scope-gradient-timing) ;;
  *) echo "Usage: bash start.sh [rf-scope|rf-scope-timing] [MRI4ALL computer IPv4]" >&2; exit 2 ;;
esac
[[ $# -le 2 ]] || { echo "Expected one client IPv4 address." >&2; exit 2; }
client=${2:-${CLIENT_IP:-}}
if [[ -z "$client" ]]; then
    read -r -p "MRI4ALL computer IPv4: " client
fi
python=/usr/local/share/pynq-venv/bin/python3
[[ -x "$python" ]] || { echo "Missing T510 PYNQ interpreter: $python" >&2; exit 1; }
"$python" -c 'import ipaddress, sys; ipaddress.IPv4Address(sys.argv[1])' "$client"
if command -v ss >/dev/null && [[ -n "$(ss -H -ltn 'sport = :11111')" ]]; then
    echo "Port 11111 is in use. Let the current scan finish and stop the old service in its own terminal." >&2
    exit 1
fi
sha256sum --quiet --check SHA256SUMS
[[ -c /dev/gpiochip1 ]] || { echo "Missing T510 PS GPIO: /dev/gpiochip1" >&2; exit 1; }
if [[ ! -c /dev/spidev1.0 ]]; then
    dev=/sys/bus/spi/devices/spi1.0
    node=$(readlink -f "$dev/of_node" || true)
    if [[ "$node" != */spi@ff050000/spidev@0 || ! -r "$dev/of_node/compatible" ]] ||
       ! tr '\000' '\n' < "$dev/of_node/compatible" | grep -Fxq 'ti,lmk04828'; then
        echo "Expected the onboard LMK04828 at PS SPI1 chip select 0." >&2
        exit 1
    fi
    [[ -d /sys/bus/spi/drivers/spidev ]] || sudo modprobe spidev
    if [[ ! -L "$dev/driver" ]]; then
        echo spidev | sudo tee "$dev/driver_override" >/dev/null
        echo spi1.0 | sudo tee /sys/bus/spi/drivers/spidev/bind >/dev/null
    fi
    for attempt in 1 2 3 4 5; do
        [[ -c /dev/spidev1.0 ]] && break
        sleep 0.2
    done
    [[ -c /dev/spidev1.0 ]] || { echo "Onboard clock SPI device is unavailable: $node" >&2; exit 1; }
fi
mkdir -p logs
sudo modprobe uio_pdrv_genirq of_id=generic-uio
echo "RF/ADC bench | J24 disconnected | DAC0/DAC1 to scope or load | external PA, coils and gradients disconnected"
echo "Log: $PWD/logs/rf-scope.log"
exec sudo -E "$python" -u -B -m host.alpha_server \
    --rf-scope "${timing[@]}" --listen "${BOARD_IP:-192.168.2.99}" --client "$client" --port 11111 \
    --bit "$PWD/firmware/t510_alpha_tx01_bench_only.bit" --vendor-clock-source "$PWD/lmk04828.c" \
    --center-hz 400228300 --gpio-chip /dev/gpiochip1 --spi /dev/spidev1.0 \
    --max-windows "${MAX_WINDOWS:-256}" --max-bytes "${MAX_RX_BYTES:-8388608}" --scan-timeout "${SCAN_TIMEOUT_S:-30}" \
    --log-file "$PWD/logs/rf-scope.log"
