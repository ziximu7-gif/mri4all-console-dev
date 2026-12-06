"""A guarded MaRGA startup sequence for the MaRCoS OCRA1 DACs."""

import struct


def initialization_program(divider):
    if type(divider) is not int or not 7 <= divider <= 63:
        raise ValueError("OCRA1 SPI divider must be between 7 and 63")
    words = [0x80000000 | (1 << 8) | (divider << 2) | 1, 0x02000020]
    # Three broadcasts. Prepare X, Y and Z with the same operation, then
    # prepare Z2 and broadcast. This follows MaRCoS OCRA1.init_hw.
    for operation in (0x400004, 0x200002, 0x100000):
        for channel in range(4):
            frame = operation | (channel << 25) | (int(channel == 3) << 24)
            words.extend((0x82000000 | (frame >> 16), 0x02000008,
                          0x81000000 | (frame & 0xffff), 0x02000000 | (32 * (divider + 1))))
    words.append(0x01000000)
    return struct.pack(f"<{len(words)}I", *words)
