"""Translate legacy immediate gradient writes into complete guarded sequences."""

import struct


class LegacyGradient:
    def __init__(self):
        self.control = 0
        self.payload = 0

    def stage(self, command, *, fhdo):
        if type(command) is not int or not 0 <= command <= 0x02ffffff or command & 0x00ff0000:
            raise ValueError("Only gradient buffers 0, 1 and 2 support immediate writes")
        index, value = command >> 24, command & 0xffff
        if index == 0:
            selected = value & 3
            divider = (value >> 2) & 63
            if value & ~0x3ff or selected not in (0, 2 if fhdo else 1) or (selected and divider < 7):
                raise ValueError("Immediate gradient setup mismatches the loaded FPGA profile")
            self.control = value
            if not fhdo and not value & 0x100:
                # Reset OCRA1's staged channels before another client can
                # broadcast a partly assembled frame left by an earlier call.
                return struct.pack("<3I", 0x80000000 | value, 0x02000020, 0x01000000)
            return None

        if index == 2:
            self.payload = (self.payload & 0xffff) | (value << 16)
            if not self.control & 0x200:
                return None
        else:
            self.payload = (self.payload & 0xffff0000) | value
        if not self.control & 3:
            return None

        divider = (self.control >> 2) & 63
        # Use the low-word strobe to launch one atomic 32-bit frame,
        # regardless of which legacy command triggered the transaction.
        return struct.pack(
            "<7I", 0x80000000 | (self.control & ~0x200), 0x02000020,
            0x82000000 | (self.payload >> 16), 0x02000008,
            0x81000000 | (self.payload & 0xffff), 0x02000000 | (38 * (divider + 1)),
            0x01000000,
        )
