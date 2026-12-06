"""Probe a T510 MaRCoS server or capture a short, RX-only eight-channel record."""

import argparse
import json
from pathlib import Path
import socket
import struct

import msgpack
import numpy as np

from host.mri4all_compat import RX8_COMMAND, RX8_FORMAT, VERSION
from host.alpha_dma_session import PROGRAM_STREAM


RX_RATE = 125
RX_SAMPLES = 1024


def receive_only_program(*, long_program=False):
    # MaRGA buffer 0 disables gradients, 5..8 clear TX and 15 clears gates.
    # Reset both RX chains first so the same short window can be run again.
    words = [0x80000000, 0x8f000000, 0x90000000, 0x02000018]
    if long_program:
        # Exercise two full physical address wraps. Give the board time to
        # refill between bursts before attempting the same short RX capture.
        block = [0x02000000 | 1228800] + [0] * 4095
        words.extend(block * 32)
    words.extend(0x80000000 | (buffer << 24) for buffer in (5, 6, 7, 8, 9, 10, 11, 12, 13, 14))
    words.extend((
        0x90000040, 0x02000018,  # RX0 reset release, DDS0 at zero offset
        0x8300101e, 0x90000050, 0x02000018,  # CIC pre-shift 30 at R=125
        0x83000000 | RX_RATE, 0x02000018,
        0x90000040, 0x02000040,
        0x8f000002, 0x90000140,  # RX gate and start window
        0x02000000 | (RX_RATE * RX_SAMPLES - 2),
        0x90000040, 0x8f000000, 0x02000600,  # finish DMA before RX reset
        0x90000000, 0x02000040, 0x01000000,
    ))
    return struct.pack(f"<{len(words)}I", *words)


def command(connection, unpacker, index, name, argument):
    connection.sendall(msgpack.packb([0, index, 0, VERSION, {name: argument}], use_bin_type=True))
    while True:
        for reply in unpacker:
            if (not isinstance(reply, list) or len(reply) != 6 or
                    reply[:4] != [128, index + 1, 0, VERSION]):
                raise RuntimeError("Invalid MaRCoS response header")
            if reply[5].get("errors"):
                raise RuntimeError(", ".join(reply[5]["errors"]))
            return reply[4][name]
        data = connection.recv(8192)
        if not data:
            raise ConnectionError("T510 closed the connection")
        unpacker.feed(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("address")
    parser.add_argument("--port", type=int, default=11111)
    parser.add_argument("--capture", type=Path, help="Save [sample, 8, I/Q] int32 NumPy data to a new .npy file")
    parser.add_argument("--long", action="store_true", help="Exercise the program ring before the RX-only capture")
    args = parser.parse_args()
    if args.capture and (args.capture.suffix != ".npy" or args.capture.exists()):
        parser.error("--capture must name a new .npy file")
    if args.long and not args.capture:
        parser.error("--long requires --capture")
    with socket.create_connection((args.address, args.port), timeout=10) as connection:
        unpacker = msgpack.Unpacker(raw=False, max_buffer_size=512 * 1024)
        status = command(connection, unpacker, 0, "t510_status", 0)
        center = command(connection, unpacker, 1, "rf_center_hz", 0)
        print(json.dumps({"rf_center_hz": center, **status}, indent=2))
        if args.capture:
            if status["faults"] or status["armed_request"] or status["status"] & 0x98 != 0x98:
                raise RuntimeError("T510 is not idle with RFDC ready and the physical interlock valid")
            if args.long and not status["capabilities"] & PROGRAM_STREAM:
                raise RuntimeError("This bitstream does not support guarded program refill")
            program = receive_only_program(long_program=args.long)
            # The board's default scan deadline is 30 s, plus setup and cleanup.
            connection.settimeout(45)
            reply = command(connection, unpacker, 2, RX8_COMMAND, program)
            data = reply["iq"]
            if (reply["format"] != RX8_FORMAT or reply["samples"] != RX_SAMPLES or
                    len(data) != RX_SAMPLES * 64 or reply.get("rx1_iq")):
                raise RuntimeError("Unexpected RX8 sample count, format, or RX1 data")
            raw = np.frombuffer(data, dtype="<i4").reshape(RX_SAMPLES, 8, 2)
            if args.long:
                recorded = command(connection, unpacker, 3, "t510_status", 0)["program_words_loaded"]
                if recorded != len(program) // 4:
                    raise RuntimeError("Unexpected programmed word count after the RX capture")
            with args.capture.open("xb") as output:
                np.save(output, raw, allow_pickle=False)
            print(f"{raw.shape} I/Q saved. Rate: {122.88e6 / RX_RATE:g} samples/s per channel.")


if __name__ == "__main__":
    main()
