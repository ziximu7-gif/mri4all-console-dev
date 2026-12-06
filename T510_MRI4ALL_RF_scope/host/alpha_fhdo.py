"""GPA-FHDO initialization and single ADC read using guarded MaRGA programs."""

import struct


# Corresponds to MaRCoS GPAFHDO.init_hw. DAC outputs start at their midpoint.
INITIALIZATION_FRAMES = (
    0x0005000a, 0x00030100,
    0x40850000,
    0x400b0600, 0x400d0600, 0x400f0600, 0x40110600,
    0x00088000, 0x00098000, 0x000a8000, 0x000b8000,
)


def _program(frames, divider):
    if type(divider) is not int or not 7 <= divider <= 63:
        raise ValueError("GPA-FHDO SPI divider must be between 7 and 63")
    words = [0x80000000 | (divider << 2) | 2, 0x02000020]
    for frame in frames:
        words.extend((
            0x82000000 | (frame >> 16), 0x02000008,
            0x81000000 | (frame & 0xffff), 0x02000000 | (38 * (divider + 1)),
        ))
    words.extend((0x80000000, 0x01000000))
    return struct.pack(f"<{len(words)}I", *words)


def initialization_program(divider):
    return _program(INITIALIZATION_FRAMES, divider)


def adc_program(channel, divider):
    if type(channel) is not int or not 0 <= channel <= 3:
        raise ValueError("GPA-FHDO channel must be between 0 and 3")
    return _program((0x40c00000 | (channel << 18),), divider)
