"""Validate RF/ADC bench sequences for the connector-isolated DAC0/DAC1 image."""

from dataclasses import dataclass
from heapq import merge
from itertools import groupby
from math import isfinite
from struct import iter_unpack, pack_into

from host.alpha_fid_scope import IMAGE, check_image


PROFILE = "rf-scope"
CLOCK_HZ = 122_880_000
GENERAL_MAX_TX_TICKS = 4096
FINISH = 0x01000000


def _gate_edges(program, op, mask, latency, name):
    """Each buffer's scheduled events are already in time order."""
    cycle = 0
    previous = -1
    state = False
    for (word,) in iter_unpack("<I", program):
        code = word >> 24
        if code == op:
            previous = max(cycle, previous + 1) + ((word >> 16) & 127)
            level = bool(word & mask)
            if level != state:
                yield previous + latency, name, level
                state = level
        cycle += (word & 0xffffff) + 3 if code == 2 else 1


def verify_gate_timing(program, *, require_rx_off=False):
    """Apply MaRGA output FIFO delays and the extra TX pipeline register."""
    cycle = 0
    for (word,) in iter_unpack("<I", program):
        op = word >> 24
        if op >= 0x80 and word & 0x00800000:
            raise ValueError("Compiled buffer delay exceeds the seven-bit MaRGA field")
        if op in (3, 4):
            raise ValueError("External wait/trigger instructions cannot be timed in this profile")
        cycle += (word & 0xffffff) + 3 if op == 2 else 1

    events = merge(_gate_edges(program, 0x8f, 1, 1, "tx"),
                   _gate_edges(program, 0x8f, 2, 0, "gate"),
                   _gate_edges(program, 0x90, 0x300, 0, "rx"))
    state = dict(tx=False, rx=False, gate=False)
    start = None
    longest = 0
    for tick, edges in groupby(events, key=lambda edge: edge[0]):
        for _, name, level in edges:
            state[name] = level
        if state["tx"] and (state["rx"] or state["gate"]):
            raise ValueError(f"Compiled TX and RX gates overlap at sequencer tick {tick}")
        if state["tx"] and start is None:
            start = tick
        elif not state["tx"] and start is not None:
            longest = max(longest, tick - start)
            start = None
    if start is not None:
        raise ValueError("Compiled TX gate is still on at the end of the sequence")
    if longest > GENERAL_MAX_TX_TICKS:
        raise ValueError(f"TX gate lasts {longest} ticks ({longest * 1e6 / CLOCK_HZ:.2f} us). "
                         f"The limit is {GENERAL_MAX_TX_TICKS} ticks (33.33 us), including warmup")
    if require_rx_off and (state["rx"] or state["gate"]):
        raise ValueError("RX gate or enable is still on at the end of the sequence")
    return longest, cycle


@dataclass(frozen=True)
class Prepared:
    program: bytes
    gradient_words_masked: int
    has_gradient_transactions: bool
    longest_tx_ticks: int
    sequence_ticks: int


def prepare_program(program, *, timeout_s, gradient_timing=False):
    if not isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("Expected a finite positive scan timeout")
    if not program or len(program) % 4 or program[-4:] != FINISH.to_bytes(4, "little"):
        raise ValueError("Expected a complete MaRGA program ending with FINISH")
    last_index = len(program) // 4 - 1
    stock_preamble = len(program) >= 17 * 4 and all(
        word >> 16 == (((0x90 - index) << 8) | index)
        for index, (word,) in enumerate(iter_unpack("<I", program[:17 * 4])))
    edited = None
    masked = 0
    has_gradient = False
    for index, (word,) in enumerate(iter_unpack("<I", program)):
        op = word >> 24
        if op in (3, 4):
            raise ValueError(f"Word {index} waits for an external trigger; select an internally timed sequence")
        if op not in (0, 1, 2) and not 0x80 <= op <= 0x90:
            raise ValueError(f"Unsupported instruction 0x{op:02x} at word {index}; "
                             "rf-scope supports internally timed RF/ADC programs")
        if op == 1 and index != last_index:
            raise ValueError(f"FINISH before end of program at word {index}")
        if op >= 0x80 and word & 0x00800000:
            raise ValueError(f"Invalid MaRGA buffer delay at word {index}")
        if op not in (0x80, 0x81, 0x82):
            continue
        value = word & 0xffff
        if op == 0x80 and value == 0:
            continue
        # Stock MRI4ALL initializes all 17 buffers in reverse order. Its initial
        # gradient control setting and zero data writes are not a gradient pulse.
        preamble = stock_preamble and index < 17 and (op == 0x80 or value == 0)
        if not preamble:
            has_gradient = True
            if not gradient_timing:
                raise ValueError(f"Gradient transaction at word {index}; use an RF/ADC sequence, "
                                 "or explicitly select bench gradient timing without physical gradients")
        if edited is None:
            edited = bytearray(program)
        # One NOP consumes the same issue slot. Explicitly leave GRAD_CTRL off.
        pack_into("<I", edited, index * 4, word & 0xffff0000 if op == 0x80 else 0)
        masked += 1
    prepared = bytes(edited) if edited is not None else program
    longest, ticks = verify_gate_timing(prepared, require_rx_off=True)
    if ticks > timeout_s * CLOCK_HZ:
        raise ValueError(f"Sequence duration exceeds the configured {timeout_s:g} second timeout")
    return Prepared(prepared, masked, has_gradient, longest, ticks)
