"""Single rectangular pulses on the two TX streams of a T510 paired scope image."""

import argparse
import json
import math
import socket
import struct

from host.alpha_bench_tx import TX0_BENCH_CENTER_HZ, TX01_I, pair_profile
from host.alpha_bench_rx import command


TICKS_PER_US = 122.88
MIN_TICKS = round(TICKS_PER_US)
# The measured scope demo held its gate for a WAIT(0xb80) between two writes.
MAX_TICKS = 0xb80 + 4
WAIT = 0x02000000
GATE_ON = 0x8f000001
GATE_OFF = 0x8f000000


def _write(buffer, value=0, delay=0):
    return (0x80 | buffer) << 24 | delay << 16 | (value & 0xffff)


# Match the scope sequence's gradient disable, RX reset, zero offsets, and
# oscillator phase reset. Program both complex envelopes while the gate is off.
_PREAMBLE = (
    _write(0), GATE_OFF, _write(16), WAIT | 32,
    *(_write(buffer) for buffer in range(5, 15)), WAIT | 64,
    _write(10, 0x8000), _write(12, 0x8000), WAIT | 16, _write(10), _write(12),
)
_FINISH = (
    GATE_OFF, WAIT | 16, *(_write(buffer) for buffer in range(5, 9)),
    WAIT | 128, 0x01000000,
)
# Four amplitude writes, settle wait, gate-on, two waits and two zero writes.
_PROGRAM = struct.Struct(f"<{len(_PREAMBLE) + 10 + len(_FINISH)}I")


def identity(partner):
    pair_profile(partner)
    return f"t510-alpha-tx0{partner}-param-v1"


def iq_codes(amplitude, phase_deg):
    """Convert a peak code and a phase in degrees to a signed I/Q vector."""
    if type(amplitude) is not int or not 0 <= amplitude <= TX01_I:
        raise ValueError(f"Peak amplitude must be an integer from 0 to {TX01_I}")
    if not math.isfinite(phase_deg):
        raise ValueError("Phase must be finite")
    phase = math.radians(phase_deg % 360)
    i, q = round(amplitude * math.cos(phase)), round(amplitude * math.sin(phase))
    # Rounding near the outside of the allowed disk can cross its boundary.
    if i * i + q * q > TX01_I * TX01_I:
        if abs(i) >= abs(q):
            i -= 1 if i > 0 else -1
        else:
            q -= 1 if q > 0 else -1
    return i, q


def width_ticks(width_us):
    if not math.isfinite(width_us) or not 1 <= width_us <= 24:
        raise ValueError("Pulse width must be between 1 and 24 microseconds")
    return min(round(width_us * TICKS_PER_US), MAX_TICKS)


def pulse_program(iq0, iq1, ticks0, ticks1):
    for i, q in (iq0, iq1):
        if type(i) is not int or type(q) is not int or i*i + q*q > TX01_I**2:
            raise ValueError("Each I/Q vector must be inside the 4096-code amplitude limit")
    if any(type(t) is not int or not MIN_TICKS <= t <= MAX_TICKS for t in (ticks0, ticks1)):
        raise ValueError("Width is outside the paired-pulse timing range")

    short, long = sorted((ticks0, ticks1))
    first_buffer = 5 if ticks0 <= ticks1 else 7
    # At tick zero, open the common gate. Schedule zero I/Q for the channel
    # that ends first at exactly 'short' ticks, using the two buffer delays.
    # Each WAIT occupies (argument + 3) issue clocks, each data write one.
    # The second WAIT ends exactly at 'long', when the common gate closes.
    return _PROGRAM.pack(
        *_PREAMBLE, *(_write(b, value) for b, value in enumerate((*iq0, *iq1), 5)),
        WAIT | 32, GATE_ON, WAIT | (short - 9),
        _write(first_buffer, delay=5), _write(first_buffer + 1, delay=4),
        WAIT | (long - short), *_FINISH,
    )


def permits_program(program):
    """Reconstruct and compare every instruction before passing it to hardware."""
    if not isinstance(program, bytes) or len(program) != _PROGRAM.size:
        return False
    words = _PROGRAM.unpack(program)
    start = len(_PREAMBLE)
    iq = tuple((word & 0xffff) - (0x10000 if word & 0x8000 else 0)
               for word in words[start:start + 4])
    short = (words[start + 6] & 0xffffff) + 9
    long = short + (words[start + 9] & 0xffffff)
    ticks = (short, long) if words[start + 7] >> 24 == 0x85 else (long, short)
    try:
        return pulse_program(iq[:2], iq[2:], *ticks) == program
    except ValueError:
        return False


def _check_idle(status):
    if (status["faults"] != 0 or status["armed_request"] or status["status"] & 0x98 != 0x98
            or status["digital_io"] & 0x100):
        raise RuntimeError("T510 is not idle and ready with its TX gate off")


def run(address, port, partner, program, fire):
    import msgpack

    with socket.create_connection((address, port), timeout=10) as connection:
        unpacker = msgpack.Unpacker(raw=False, max_buffer_size=8192)
        name = command(connection, unpacker, 0, "are_you_real", 0)
        if name != identity(partner):
            raise RuntimeError(f"Expected {identity(partner)}, received {name!r}")
        center = command(connection, unpacker, 1, "rf_center_hz", 0)
        status = command(connection, unpacker, 2, "t510_status", 0)
        if not fire:
            return {"identity": name, "center_hz": center, "status": status}
        if center != TX0_BENCH_CENTER_HZ:
            raise RuntimeError(f"Expected RF center {TX0_BENCH_CENTER_HZ} Hz, received {center}")
        _check_idle(status)
        connection.settimeout(45)
        reply = command(connection, unpacker, 3, "run_seq", program)
        if reply is not None:
            raise RuntimeError("TX-only run returned unexpected receive data")
        final = command(connection, unpacker, 4, "t510_status", 0)
        _check_idle(final)
        return {"identity": name, "center_hz": center, "completed": 1, "status": final}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("address", nargs="?", help="Omit for an offline preview")
    parser.add_argument("--port", type=int, default=11111)
    parser.add_argument("--partner", type=int, choices=range(1, 8), default=1)
    parser.add_argument("--amp0", type=int, default=2048, help="DAC0 peak code (0..4096)")
    parser.add_argument("--amp1", type=int, default=2048, help="Partner peak code (0..4096)")
    parser.add_argument("--phase0", type=float, default=0, help="DAC0 baseband phase in degrees")
    parser.add_argument("--phase1", type=float, default=0, help="Partner baseband phase in degrees")
    parser.add_argument("--width-us", type=float, default=24, help="Width for both channels (1..24 us)")
    parser.add_argument("--width0-us", type=float, help="Override DAC0 width")
    parser.add_argument("--width1-us", type=float, help="Override partner width")
    parser.add_argument("--fire", action="store_true", help="Send one pulse after checking the profile")
    args = parser.parse_args(argv)
    if args.fire and not args.address:
        parser.error("--fire requires a board address")
    try:
        iq0 = iq_codes(args.amp0, args.phase0)
        iq1 = iq_codes(args.amp1, args.phase1)
        common = width_ticks(args.width_us)
        ticks0 = common if args.width0_us is None else width_ticks(args.width0_us)
        ticks1 = common if args.width1_us is None else width_ticks(args.width1_us)
        program = pulse_program(iq0, iq1, ticks0, ticks1)
    except ValueError as error:
        parser.error(str(error))
    result = {"profile": identity(args.partner), "center_hz": TX0_BENCH_CENTER_HZ,
              "iq0": iq0, "iq_partner": iq1, "width_ticks": [ticks0, ticks1],
              "programmed_width_us": [ticks0 / TICKS_PER_US, ticks1 / TICKS_PER_US]}
    if args.address:
        result.update(run(args.address, args.port, args.partner, program, args.fire))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
