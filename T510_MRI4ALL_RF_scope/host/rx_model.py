"""Independent integer reference: three moving sums, NOT HDL integrator/comb code."""
from collections import deque
import math


def cic3_reference(pairs, log2_r):
    if type(log2_r) is not int or not 1 <= log2_r <= 12:
        raise ValueError('log2_r must be an integer in 1..12')
    r = 1 << log2_r
    history = [[deque(), deque(), deque()] for _ in range(2)]
    totals = [[0, 0, 0] for _ in range(2)]
    result = []
    for index, pair in enumerate(pairs):
        if len(pair) != 2 or any(type(v) is not int or not -32768 <= v <= 32767 for v in pair):
            raise ValueError('Expected signed IQ16 pairs')
        filtered = []
        for channel, value in enumerate(pair):
            for stage in range(3):
                queue = history[channel][stage]
                queue.append(value)
                totals[channel][stage] += value
                if len(queue) > r:
                    totals[channel][stage] -= queue.popleft()
                value = totals[channel][stage]
            filtered.append(value // r**3)
        if (index + 1) % r == 0:
            result.append((index, *filtered))
    return result


def cic_magnitude(frequency_hz, input_rate_hz, r, stages=3):
    """Analytical amplitude only; not a complete analog/RFDC noise/alias budget."""
    if input_rate_hz <= 0 or r < 2 or stages < 1:
        raise ValueError('Invalid CIC parameters')
    f = float(frequency_hz) / input_rate_hz
    if abs(f) < 1e-16:
        return 1.0
    return abs(math.sin(math.pi*r*f) / (r*math.sin(math.pi*f)))**stages
