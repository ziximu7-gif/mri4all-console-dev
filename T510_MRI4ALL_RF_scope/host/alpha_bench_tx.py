"""Check a T510 bench transmitter or send its fixed carrier burst."""

import argparse
import json
import socket
import struct
import time

import msgpack

from host.alpha_bench_rx import command
from host.mri4all_compat import RX8_COMMAND, RX8_FORMAT


TX0_BENCH_BITSTREAM = "t510_alpha_tx0_bench_only.bit"
TX0_BENCH_IDENTITY = "t510-alpha-tx0-bench"
TX0_BENCH_CENTER_HZ = 400_228_300
TX0_I = 1024
TX01_I = 4096
TX01_LOW_I = TX01_I // 2
TX07_IQ_IDENTITY = "t510-alpha-tx07-iq-v1"
# MaRGA buffers 7 and 8 are TX1 I and Q. The sequence clears both before
# writing the selected component, so every setting uses the same timing.
PAIR_IQ_SETTINGS = {"reference": (7, TX01_I), "phase90": (8, TX01_I), "half": (7, TX01_I // 2)}


def pair_profile(partner, amplitude=TX01_I):
    if type(partner) is not int or not 1 <= partner <= 7:
        raise ValueError("DAC0 needs a partner from DAC1 through DAC7")
    if amplitude != TX01_I and (partner != 1 or amplitude != TX01_LOW_I):
        raise ValueError("The reduced-amplitude profile requires DAC0 + DAC1")
    return f"t510_alpha_tx0{partner}_bench_only.bit", f"t510-alpha-tx0{partner}-bench-{amplitude}"


TX01_BENCH_BITSTREAM, TX01_BENCH_IDENTITY = pair_profile(1)


def transmit_once_program(*, paired=False, setting="reference", pair_amplitude=TX01_I):
    if setting not in PAIR_IQ_SETTINGS or (not paired and setting != "reference"):
        raise ValueError("This I/Q setting requires a supported paired sequence")
    if pair_amplitude != TX01_I and (pair_amplitude != TX01_LOW_I or not paired or setting != "reference"):
        raise ValueError("Reduced amplitude applies to the equal, in-phase pair only")
    # Disable gradients, close the gates and hold the two receivers in reset.
    words = [0x80000000, 0x8F000000, 0x90000000, 0x02000020]
    # Clear TX0/TX1 envelopes and use zero digital frequency offset for both.
    words.extend(0x80000000 | (buffer << 24) for buffer in range(5, 15))
    words.append(0x02000040)
    if paired:
        # Zero both digital oscillator phases while the shared gate is closed.
        words.extend((0x8A008000, 0x8C008000, 0x02000010, 0x8A000000, 0x8C000000))
        partner_buffer, partner_value = PAIR_IQ_SETTINGS[setting]
        if setting == "reference":
            partner_value = pair_amplitude
        partner_write = 0x80000000 | (partner_buffer << 24)
        words.extend((0x85000000 | pair_amplitude, partner_write | partner_value))
    else:
        words.append(0x85000000 | TX0_I)
    words.extend((
        0x02000020,
        0x8F000001,  # TX gate on, RX and trigger gates off.
        0x02000B80 if paired else 0x020000F0,  # About 24 us or 2 us at 122.88 MHz.
        0x8F000000,
        0x02000010,
        0x85000000,
    ))
    if paired:
        words.append(partner_write)
    words.extend((
        0x02000080,  # Drain the TX stream before FINISH.
        0x01000000,
    ))
    return struct.pack(f"<{len(words)}I", *words)


def run_once(address, port, *, paired, fire, partner=1, iq_setting=None, pair_amplitude=TX01_I):
    if pair_amplitude != TX01_I and (not paired or iq_setting is not None):
        raise ValueError("The reduced-amplitude client requires the DAC0 + DAC1 profile")
    if iq_setting is not None:
        if not paired or partner != 7 or iq_setting not in PAIR_IQ_SETTINGS:
            raise ValueError("I/Q comparison requires the DAC0 + DAC7 profile")
        expected = TX07_IQ_IDENTITY
    else:
        expected = pair_profile(partner, pair_amplitude)[1] if paired else TX0_BENCH_IDENTITY
    channels = f"DAC0 + DAC{partner}" if paired else "DAC0"
    with socket.create_connection((address, port), timeout=10) as connection:
        unpacker = msgpack.Unpacker(raw=False, max_buffer_size=8192)
        identity = command(connection, unpacker, 0, "are_you_real", 0)
        if identity != expected:
            raise RuntimeError(f"Expected {expected!r}, found {identity!r}")
        status = command(connection, unpacker, 1, "t510_status", 0)
        center = command(connection, unpacker, 2, "rf_center_hz", 0)
        print(json.dumps({"identity": identity, "rf_center_hz": center, **status}, indent=2))
        if not fire:
            return
        if (center != TX0_BENCH_CENTER_HZ or status["faults"] or status["armed_request"]
                or status["status"] & 0x98 != 0x98 or status["digital_io"] & 0x100):
            raise RuntimeError(f"T510 {channels} bench is not idle at the expected center frequency")
        connection.settimeout(45)
        program = transmit_once_program(paired=paired, setting=iq_setting or "reference",
                                        pair_amplitude=pair_amplitude)
        if iq_setting is not None:
            print(f"DAC0 + DAC7 I/Q setting: {iq_setting}", flush=True)
        reply = command(connection, unpacker, 3, RX8_COMMAND, program)
        if (reply["format"] != RX8_FORMAT or reply["samples"] != 0 or reply["iq"]
                or reply.get("rx1_iq")):
            raise RuntimeError("Unexpected receive data during the dedicated TX sequence")
        final = command(connection, unpacker, 4, "t510_status", 0)
        if final["faults"] or final["armed_request"] or final["digital_io"] & 0x100:
            raise RuntimeError("The burst did not return to the idle, TX-off state")
        print(f"One {channels} burst completed. TX gate off, no FPGA faults.")


def iq_main():
    parser = argparse.ArgumentParser(description="Single-shot DAC0/DAC7 amplitude and phase comparison")
    parser.add_argument("address")
    parser.add_argument("--port", type=int, default=11111)
    parser.add_argument("--setting", choices=PAIR_IQ_SETTINGS,
                        help="DAC7: reference (4096,0), phase90 (0,4096), or half (2048,0)")
    parser.add_argument("--fire", action="store_true", help="Send the selected burst once")
    args = parser.parse_args()
    if args.fire and args.setting is None:
        parser.error("Choose --setting reference, phase90 or half for this shot")
    run_once(args.address, args.port, paired=True, fire=args.fire, partner=7,
             iq_setting=args.setting or "reference")


def main(*, paired=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("address")
    parser.add_argument("--port", type=int, default=11111)
    parser.add_argument("--pair", action="store_true", default=paired, help="Use the DAC0 + DAC1 bench profile")
    parser.add_argument("--partner", type=int, choices=range(1, 8),
                        help="Physical DAC paired with DAC0 on the loaded scope image")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fire", action="store_true", help="Send one burst")
    mode.add_argument("--train", action="store_true", help="Send ten paired bursts a second apart")
    args = parser.parse_args()
    is_pair = args.pair or args.partner is not None
    partner = args.partner or 1
    if args.train and not is_pair:
        parser.error("--train requires a paired DAC bench profile")
    count = 10 if args.train else 1
    for shot in range(1, count + 1):
        if args.train:
            print(f"DAC0 + DAC{partner} burst {shot}/{count}", flush=True)
        run_once(args.address, args.port, paired=is_pair, fire=args.fire or args.train, partner=partner)
        if shot < count:
            time.sleep(1)


if __name__ == "__main__":
    main()
