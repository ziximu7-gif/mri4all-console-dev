"""Run a short MRI4ALL a29cf45 Experiment on an offline wire or a general T510.

Default: a socket pair, real server parsing/compilation, synthetic RX samples.
Board mode requires an explicit address AND --fire, a matched general image
and server, and DAC outputs connected to the intended bench loads. The stock
run_seq response exposes RX0. Its 64-sample readout begins after TX ends.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import logging
from pathlib import Path
import socket
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from host.alpha_bench_rx import command
from host.alpha_server import serve_connection
from host.mri4all_compat import run_shared_rx8
import msgpack


CLOCK_MHZ = 122.88
RX_PERIOD = 125 / CLOCK_MHZ
SAMPLES = 64


def load_client(group):
    if not (group / "external/marcos_client/experiment.py").is_file():
        raise ValueError("--group must point to the MRI4ALL checkout")
    sys.path.insert(0, str(group.resolve()))
    from common import config, logger
    # Suppress standalone console log/config writes. Experiment receives an
    # explicit connected socket and does not use the group's default IP.
    with patch.object(config.Configuration, "load_from_file",
                      return_value=config.Configuration(scanner_ip="127.0.0.1")), \
         patch.object(logger, "get_logger", return_value=logging.getLogger("mri4all.client")):
        from external.marcos_client import local_config
        # Both the compiler and Experiment import this value by name.
        local_config.grad_board = "ocra1"
        from external.marcos_client import experiment
        if experiment.grad_board != "ocra1" or experiment.fc.grad_board != "ocra1":
            raise RuntimeError("Start a fresh process with the OCRA1 group client configuration")
    if experiment.fpga_clk_freq_MHz != CLOCK_MHZ:
        raise ValueError("the compiled sequence requires a 122.88 MHz sequencer")
    return experiment.Experiment


def make_experiment(client, wire):
    exp = client(prev_socket=wire, lo_freq=0, rx_t=RX_PERIOD, set_cic_shift=True,
                 auto_leds=False, init_gpa=False)
    # Standard client quantizes each component as round(32767 * value).
    # TX0 is a two-step real envelope; TX1 is in quadrature and lower amplitude.
    gate = np.array([20.0, 21.75])
    times = np.array([20.25, 20.75, 21.25])
    rx_window = np.array([45.0, 45.0 + SAMPLES * RX_PERIOD])
    exp.add_flodict({
        "tx_gate": (gate, np.array([1, 0])),
        "tx0": (times, np.array([1024, 2048, 0], dtype=complex) / 32767),
        "tx1": (times, 1j * np.array([1024, 512, 0]) / 32767),
        "rx_gate": (rx_window, np.array([1, 0])),
        "rx0_en": (rx_window, np.array([1, 0])),
    })
    return exp


def run_once(exp, rx8=False):
    if rx8:
        channels, _ = run_shared_rx8(exp)
        if channels.shape != (8, SAMPLES):
            raise RuntimeError(f"Unexpected shared RX8 capture: {channels.shape}")
        return channels
    data, messages = exp.run()
    if messages.get("errors") or "rx0" not in data or data["rx0"].shape != (SAMPLES,):
        raise RuntimeError(f"run_seq returned {messages}, RX shapes: "
                           f"{[(k, v.shape) for k, v in data.items()]}")
    return data["rx0"]


def offline(client, rx8=False):
    raw = np.zeros((SAMPLES, 8, 2), dtype=np.int32)
    sample = np.arange(SAMPLES)[:, None]
    channel = np.arange(8)[None, :]
    raw[:, :, 0] = sample + 1 + 64 * channel
    raw[:, :, 1] = -2 * sample - 1 - channel
    recorded = []

    def acquire(program, *, cancelled):
        if cancelled():
            raise RuntimeError("unexpected cancellation")
        recorded.append(program)
        return raw

    read_end, write_end = socket.socketpair()
    with ThreadPoolExecutor(max_workers=1) as worker, read_end, write_end:
        read_end.settimeout(5)
        service = worker.submit(serve_connection, write_end, acquire, idle_s=5)
        exp = make_experiment(client, read_end)
        received = run_once(exp, rx8)
        read_end.shutdown(socket.SHUT_RDWR)
        service.result(timeout=5)
    expected = (raw[:, :, 0] + 1j * raw[:, :, 1]) * (exp._rx0_cic_factor / (1 << 24))
    np.testing.assert_array_equal(received, expected.T if rx8 else expected[:, 0])
    if len(recorded) != 1:
        raise RuntimeError("expected exactly one compiled run_seq on the offline wire")
    words = np.frombuffer(recorded[0], dtype="<u4")
    # Read the actual timed buffer instructions delivered through MessagePack.
    for buf, expected_steps in ((5, [1024, 2048]), (6, []), (7, []), (8, [1024, 512])):
        values = (words[words >> 24 == (0x80 | buf)] & 0xffff).tolist()
        if [v for v in values if v] != expected_steps or (expected_steps and values[-1] != 0):
            raise RuntimeError(f"TX buffer {buf}: expected {expected_steps} then zero, got {values}")
    gates = (words[words >> 24 == 0x8f] & 3).tolist()
    if [v for v in gates if v] != [1, 2] or gates[-1] != 0 or 0 not in gates[gates.index(1)+1:gates.index(2)]:
        raise RuntimeError(f"invalid compiled TX then RX gate order: {gates}")
    print(f"OFFLINE: {len(words)} compiled words, SHA256 {hashlib.sha256(recorded[0]).hexdigest()}")
    print(f"TX0 I 1024/2048/0, TX1 Q 1024/512/0; delayed receive array {received.shape} verified")
    return recorded[0]


def board(client, address, port, output, rx8):
    with socket.create_connection((address, port), timeout=10) as wire:
        wire.settimeout(45)
        unpacker = msgpack.Unpacker(raw=False)
        identity = command(wire, unpacker, 0, "are_you_real", 0)
        before = command(wire, unpacker, 1, "t510_status", 0)
        image = before.get("startup_clocks", {}).get("image")
        if (identity != "hardware" or image != "t510_alpha_ocra1_stream.bit"
                or before["abi"] != 0x20000 or before["faults"]
                or before["armed_request"] or before["status"] & 0x98 != 0x98):
            raise RuntimeError(f"expected the initialized OCRA1 general ABI 2 service: {identity}, {before}")
        center = command(wire, unpacker, 2, "rf_center_hz", 0)
        print(f"RFDC center {center} Hz, digital LO offset 0 Hz")
        with output.open("xb") as out:
            try:
                received = run_once(make_experiment(client, wire), rx8)
                after = command(wire, unpacker, 3, "t510_status", 0)
                if after["armed_request"] or after["faults"] or after["status"] & 0x98 != 0x98:
                    raise RuntimeError(f"unexpected final state: {after}")
                np.save(out, received, allow_pickle=False)
            except BaseException:
                out.close()
                output.unlink()
                raise
        print(f"Saved complex receive array {received.shape} to {output}; disarmed, zero faults")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", type=Path, required=True)
    parser.add_argument("--board", help="general T510 board address (omit for offline mode)")
    parser.add_argument("--port", type=int, default=11111)
    parser.add_argument("--fire", action="store_true", help="send this sequence once to --board")
    parser.add_argument("--rx8", action="store_true", help="read all eight channels in this single shot")
    parser.add_argument("--output", type=Path, help="new .npy path for the complex board readout")
    args = parser.parse_args()
    if bool(args.board) != args.fire or bool(args.output) != args.fire:
        parser.error("board measurement requires --board, --fire and --output together")
    if args.output and (args.output.suffix != ".npy" or args.output.exists()):
        parser.error("choose a new .npy file for --output")
    client = load_client(args.group)
    if args.board:
        board(client, args.board, args.port, args.output, args.rx8)
    else:
        offline(client, args.rx8)


if __name__ == "__main__":
    main()
