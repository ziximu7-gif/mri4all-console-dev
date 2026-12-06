"""Bounded, single-scan AXI DMA receive ring for the Alpha ABI 2 design."""

import time


BEAT = 64
DESCRIPTOR_BYTES = 64
DDR_END = 0x80000000
CONTROL = 0x30
STATUS = 0x34
CURRENT = 0x38
TAIL = 0x40
RUN = 1
RESET = 4
HALTED = 1
SCATTER_GATHER = 8
CHANNEL_ERRORS = 0x770
DESCRIPTOR_ERRORS = 0x70000000
COMPLETE = 1 << 31
SOF = 1 << 27
EOF = 1 << 26
LENGTH_MASK = (1 << 26) - 1


class AlphaS2mm:
    """Receive into a reserved, uncached pool that survives process exit.

    Registers expose read32/write32. The pool exposes the same methods and
    read_bytes(offset, count), plus its physical base and byte size. Holding
    an exclusive device lease is the caller's responsibility.
    """

    def __init__(self, registers, pool, *, max_windows, chunk_bytes=65536,
                 monotonic=time.monotonic, sleep=time.sleep):
        if (type(max_windows) is not int or not 1 <= max_windows <= 16384
                or type(chunk_bytes) is not int or not BEAT <= chunk_bytes <= LENGTH_MASK
                or chunk_bytes % BEAT):
            raise ValueError("Invalid receive window or descriptor budget")
        if pool.base < 0 or pool.base % BEAT or pool.size < 3 * BEAT or pool.base + pool.size > DDR_END:
            raise ValueError("DMA pool must be aligned and within HP0 low DDR")
        self.registers = registers
        self.pool = pool
        self.max_windows = max_windows
        self.chunk_bytes = chunk_bytes
        self.monotonic = monotonic
        self.sleep = sleep
        self.active = False
        self.poisoned = False

    def _wait(self, predicate, message):
        deadline = self.monotonic() + 0.25
        while not predicate():
            if self.monotonic() >= deadline:
                raise TimeoutError(message)
            self.sleep(0.0001)

    def _reset(self):
        self.registers.write32(CONTROL, RESET)
        self._wait(
            lambda: not self.registers.read32(CONTROL) & RESET and self.registers.read32(STATUS) & HALTED,
            "AXI DMA S2MM failed to reset and halt",
        )

    def begin(self, max_bytes):
        if self.active or self.poisoned:
            raise RuntimeError("S2MM is busy or quarantined after a failed reset")
        if type(max_bytes) is not int or max_bytes < BEAT or max_bytes % BEAT:
            raise ValueError("Receive budget must contain whole RX8 beats")
        chunk = min(max_bytes, self.chunk_bytes)
        windows = min(self.max_windows, max_bytes // BEAT)
        # The final descriptor of each TLAST frame may be partially occupied.
        # One additional invalid descriptor is outside the submitted chain.
        count = (max_bytes + chunk - 1) // chunk + windows - 1
        payload_start = (count + 1) * DESCRIPTOR_BYTES
        if payload_start + count * chunk > self.pool.size:
            raise ValueError("Receive budget exceeds the reserved DMA pool")

        self.active = True
        self._reset()
        if not self.registers.read32(STATUS) & SCATTER_GATHER:
            raise RuntimeError("Unexpected AXI DMA mode")
        self.budget, self.chunk, self.count = max_bytes, chunk, count
        self.payload_start, self.index, self.total = payload_start, 0, 0
        self.window_count, self.packet = 0, bytearray()
        for index in range(count + 1):
            descriptor = index * DESCRIPTOR_BYTES
            for word in range(0, DESCRIPTOR_BYTES, 4):
                self.pool.write32(descriptor + word, 0)
            if index == count:
                break
            self.pool.write32(descriptor, self.pool.base + descriptor + DESCRIPTOR_BYTES)
            self.pool.write32(descriptor + 8, self.pool.base + payload_start + index * chunk)
            self.pool.write32(descriptor + 0x18, chunk)
        self.registers.write32(CURRENT, self.pool.base)
        self.registers.write32(CONTROL, RUN)
        self._wait(lambda: not self.registers.read32(STATUS) & HALTED, "AXI DMA S2MM did not start")
        self.registers.write32(TAIL, self.pool.base + (count - 1) * DESCRIPTOR_BYTES)

    def poll(self):
        if not self.active or self.poisoned:
            raise RuntimeError("S2MM needs an active receive lease")
        if self.registers.read32(STATUS) & (HALTED | CHANNEL_ERRORS):
            raise RuntimeError("AXI DMA S2MM halted or reported a bus error")

        frames = []
        while self.index < self.count:
            descriptor = self.index * DESCRIPTOR_BYTES
            status = self.pool.read32(descriptor + 0x1c)
            if status & DESCRIPTOR_ERRORS:
                raise RuntimeError("AXI DMA receive descriptor error")
            if not status & COMPLETE:
                break
            size = status & LENGTH_MASK
            if (not BEAT <= size <= self.chunk or size % BEAT or self.total + size > self.budget
                    or bool(status & SOF) != (not self.packet) or (not status & EOF and size != self.chunk)):
                raise RuntimeError("Invalid AXI DMA packet boundary or byte count")
            offset = self.payload_start + self.index * self.chunk
            self.packet.extend(self.pool.read_bytes(offset, size))
            self.index += 1
            self.total += size
            if status & EOF:
                self.window_count += 1
                if self.window_count > self.max_windows:
                    raise RuntimeError("AXI DMA window budget exhausted")
                frames.append(bytes(self.packet))
                self.packet.clear()
        if self.index == self.count and self.packet:
            raise RuntimeError("AXI DMA descriptor chain ended inside a frame")
        return frames

    def end(self, *, abort):
        if not self.active:
            return
        incomplete = not abort and bool(self.packet)
        try:
            self._reset()
        except BaseException:
            self.poisoned = True
            raise
        finally:
            self.active = False
        if incomplete:
            raise RuntimeError("AXI DMA ended with a partial frame")
