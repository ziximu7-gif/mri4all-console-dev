"""Linux board mapping for Alpha ABI 2. No mapping is opened at import time."""

from contextlib import ExitStack, contextmanager
import ctypes
from functools import lru_cache
import logging
import mmap
import os
from pathlib import Path
import struct
import sys
import time

from host.alpha_dma_session import AlphaDmaSession
from host.alpha_sg import AlphaS2mm


DMA_BASE = 0x70000000
DMA_SIZE = 0x04000000
BOARD_INIT = 1
BOARD_PERMIT = 2
BOARD_STATUS = 8
MMCM_LOCKED = 2
CENTER_FILE = Path("/run/t510-rf-center-hz")
MAPS = (
    ("t510-marga", 0x80100000, 0x80000),
    ("t510-control", 0x80180000, 0x1000),
    ("t510-board", 0x80190000, 0x10000),
    ("t510-rx-sg", 0x801b0000, 0x10000),
    ("t510-rx-ddr", DMA_BASE, DMA_SIZE),
)

@lru_cache(maxsize=1)
def _native_library():
    library = Path(__file__).with_name("libt510_mmio.so")
    if sys.platform != "linux" or os.uname().machine != "aarch64" or not library.is_file():
        return None
    try:
        return ctypes.CDLL(str(library))
    except OSError as error:
        logging.getLogger(__name__).warning("AArch64 MMIO helper unavailable; using Python access: %s", error)
        return None


@lru_cache(maxsize=1)
def _native_writer():
    write = getattr(_native_library(), "t510_write_words", None)
    if write is None:
        return None
    write.argtypes = (ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t)
    write.restype = None
    return write


@lru_cache(maxsize=1)
def _native_reader():
    # Older field libraries export only the 32-bit write function.
    read = getattr(_native_library(), "t510_read_words", None)
    if read is not None:
        read.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t)
        read.restype = None
    return read


class UioRegion:
    def __init__(self, mapping, base, size):
        self.mapping = mapping
        self.base = base
        self.size = size
        self.ptr = ctypes.addressof(ctypes.c_char.from_buffer(mapping))

    def _check(self, offset, size, alignment):
        if offset < 0 or size < 0 or offset % alignment or offset + size > self.size:
            raise ValueError("Invalid UIO access")

    def read32(self, offset):
        self._check(offset, 4, 4)
        return ctypes.c_uint32.from_address(self.ptr + offset).value

    def write32(self, offset, value):
        self._check(offset, 4, 4)
        if not 0 <= value <= 0xffffffff:
            raise ValueError("UIO writes must be unsigned 32-bit words")
        ctypes.c_uint32.from_address(self.ptr + offset).value = value

    def write_words(self, offset, data):
        data = memoryview(data).cast("B")
        size = len(data)
        self._check(offset, size, 4)
        if size % 4:
            raise ValueError("MMIO requires whole 32-bit words")
        write = _native_writer()
        if write is not None:
            write(self.ptr + offset, bytes(data), size // 4)
        else:
            for (word,) in struct.iter_unpack("<I", data):
                self.write32(offset, word)
                offset += 4

    def read_bytes(self, offset, count):
        self._check(offset, count, 8)
        if count % 8 or (self.ptr + offset) % 8:
            raise ValueError("DMA copy must contain whole aligned words")
        # ARM64 UIO maps physical ranges as device memory. Use only aligned
        # scalar loads instead of a libc memcpy with wider/unaligned accesses.
        data = bytearray(count)
        if not count:
            return data
        read = _native_reader()
        if read is not None:
            dst = ctypes.c_char.from_buffer(data)
            read(self.ptr + offset, ctypes.addressof(dst), count // 8)
            return data
        for index in range(0, count, 8):
            word = ctypes.c_uint64.from_address(self.ptr + offset + index).value
            struct.pack_into("<Q", data, index, word)
        return data


def _open_region(stack, sysfs, dev, name, base, size):
    candidates = [node for node in sysfs.glob("uio[0-9]*")
                  if (node / "name").read_text().strip() == name]
    if len(candidates) != 1:
        raise RuntimeError(f"Expected exactly one UIO device named {name}")
    node = candidates[0]
    config = node / "maps/map0"
    mapping = tuple(int((config / field).read_text(), 0) for field in ("addr", "size", "offset"))
    if mapping != (base, size, 0):
        raise RuntimeError(f"Unexpected physical mapping for {name}: {mapping}")
    fd = os.open(dev / node.name, os.O_RDWR | os.O_SYNC | os.O_CLOEXEC)
    stack.callback(os.close, fd)
    memory = stack.enter_context(mmap.mmap(fd, size, flags=mmap.MAP_SHARED,
                                          prot=mmap.PROT_READ | mmap.PROT_WRITE))
    return UioRegion(memory, base, size)


def _check_reservation(fdt):
    pool = fdt / "reserved-memory/t510-dma@70000000"
    if (pool / "reg").read_bytes() != struct.pack(">QQ", DMA_BASE, DMA_SIZE) or not (pool / "no-map").exists():
        raise RuntimeError("T510 DMA pool must be statically reserved with no-map at boot")


@contextmanager
def linux_alpha(*, max_windows, sysfs=Path("/sys/class/uio"), dev=Path("/dev"),
                fdt=Path("/sys/firmware/devicetree/base"), lock=Path("/run/lock/t510-mri.lock"),
                initialize=None):
    """Take exclusive ownership of the configured board and its reserved DDR."""
    if sys.platform != "linux" or sys.byteorder != "little":
        raise RuntimeError("The Alpha UIO backend requires little-endian Linux")
    import fcntl

    _check_reservation(fdt)
    with ExitStack() as stack:
        lease = stack.enter_context(lock.open("a"))
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        startup_clocks = initialize(stack) if initialize is not None else None
        marga, control, gpio, registers, ddr = [
            _open_region(stack, sysfs, dev, *resource) for resource in MAPS
        ]
        command = gpio.read32(0)
        if command & BOARD_PERMIT:
            # Clear any stale owner permission before probing this image.
            gpio.write32(0, command & ~BOARD_PERMIT)
        if not command & BOARD_INIT:
            raise RuntimeError("Initialize the board clocks, RFDC and board GPIO before opening Alpha")
        # The board GPIO is on the PS clock. Access sequence-clocked registers
        # only after the mailbox has reported stable lock.
        for _ in range(4):
            if not gpio.read32(BOARD_STATUS) & MMCM_LOCKED:
                raise RuntimeError("The Alpha sequence clock is not locked")
            time.sleep(0.002)
        dma = AlphaS2mm(registers, ddr, max_windows=max_windows)
        session = AlphaDmaSession(marga, control, dma, startup_clocks=startup_clocks)
        session.control.probe()
        stack.callback(gpio.write32, 0, command & ~BOARD_PERMIT)
        gpio.write32(0, command | BOARD_PERMIT)
        yield session
