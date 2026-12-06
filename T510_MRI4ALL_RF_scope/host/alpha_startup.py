"""Prepare the T510 Alpha RFDC and clocks on the vendor Linux/PYNQ image."""

import argparse
from contextlib import ExitStack
import ctypes as ct
import hashlib
from pathlib import Path
import re
import struct
import time

from host.alpha_uio import BOARD_INIT, BOARD_STATUS, CENTER_FILE, MAPS, MMCM_LOCKED, _check_reservation, _open_region


LMK_SYSREF_REQUEST = (0x0143D1, 0x014400, 0x0143F1, 0x0143D1, 0x0144FF,
                      0x014351, 0x014350, 0x013902, 0x016A60)
LMK_PINS = (29, 33, 34, 78)  # reset, TCXO select 0/1, SYSREF request (EMIO0)
SPI_SPEED = 200000
FACTORY_RFDC_SHA256 = "80deec787c95da6c910dfad4baae83d7878e7798c0e9b638f4ad0a8521b823b6"


def lmk_registers(vendor_source):
    source = vendor_source.read_text(encoding="gb18030", errors="replace")
    match = re.search(r"lmk04828_init_data_245p76\[\]\s*=\s*\{\s*// CLK0=10Mhz[^\n]*\n(.*?)\};",
                      source, re.S)
    if match is None:
        raise ValueError("Missing T510 factory CLK0 10 MHz to 245.76 MHz configuration")
    code = re.sub(r"//[^\n]*|/\*.*?\*/", "", match[1], flags=re.S)
    words = tuple(int(word, 16) for word in re.findall(r"0x[0-9a-fA-F]+", code))
    if not 80 <= len(words) <= 160 or words[:2] != (0x90, 0x10) or any(w > 0xffffff for w in words):
        raise ValueError("Unexpected T510 LMK04828 register table")
    return words


def configure_lmk(transfer, set_pins, words, *, sleep=time.sleep):
    set_pins(1, 0, 1, 0)
    sleep(1)
    set_pins(0, 0, 1, 0)
    sleep(1)
    history = []
    for _ in range(3):
        for word in words:
            transfer(word)
            sleep(0.01)
        sleep(2)
        # Let both loops settle before programming the whole table again.
        for poll in range(11):
            pll1, pll2 = transfer(0x818200), transfer(0x818300)
            if pll1 & 2 and pll2 & 2:
                break
            if poll < 10:
                sleep(0.1)
        history.append((pll1, pll2))
        if pll1 & 2 and pll2 & 2:
            break
    else:
        values = ", ".join(f"0x{a:02x}/0x{b:02x}" for a, b in history)
        raise RuntimeError(f"The T510 LMK04828 PLLs failed to lock (R0x182/R0x183: {values})")
    for word in LMK_SYSREF_REQUEST:
        sleep(0.01)
        transfer(word)
    return {"register_0x182": pll1, "register_0x183": pll2,
            "programming_attempts": len(history), "pll1_locked": True, "pll2_locked": True}


def wait_sequence_clock(read_status, *, sleep=time.sleep):
    """Match the vendor-board probe: ten consecutive locked samples in at most five seconds."""
    stable = 0
    for _ in range(500):
        status = read_status(BOARD_STATUS)
        stable = stable + 1 if status & MMCM_LOCKED else 0
        if stable == 10:
            return
        sleep(0.01)
    raise RuntimeError(f"Alpha sequence clock did not stably lock (board status 0x{status:08x})")


def tile_clocks(tiles):
    """Read the factory PYNQ RFdcTile properties after MTS. Bypassed tiles have no local PLL lock."""
    result = []
    for index, tile in enumerate(tiles):
        source = int(tile.ClockSource)
        if source not in (0, 1):
            raise RuntimeError(f"Unexpected clock source {source} on tile {index}")
        locked = None
        if source == 1:
            lock_status = int(tile.PLLLockStatus)
            if lock_status != 2:
                raise RuntimeError(f"Tile {index} internal PLL is not locked (status {lock_status})")
            locked = True
        result.append({"tile": index, "local_pll_enabled": bool(source), "local_pll_locked": locked})
    return result


class MtsDtc(ct.Structure):
    _fields_ = [("RefTile", ct.c_uint32), ("IsPLL", ct.c_uint32), ("Target", ct.c_int32 * 4),
                ("Scan_Mode", ct.c_int32), ("DTC_Code", ct.c_int32 * 4),
                ("Num_Windows", ct.c_int32 * 4), ("Max_Gap", ct.c_int32 * 4),
                ("Min_Gap", ct.c_int32 * 4), ("Max_Overlap", ct.c_int32 * 4)]


class MtsConfig(ct.Structure):
    _fields_ = [("RefTile", ct.c_uint32), ("Tiles", ct.c_uint32), ("Target_Latency", ct.c_int32),
                ("Offset", ct.c_int32 * 4), ("Latency", ct.c_int32 * 4),
                ("Marker_Delay", ct.c_int32), ("SysRef_Enable", ct.c_int32),
                ("DTC_Set_PLL", MtsDtc), ("DTC_Set_T1", MtsDtc)]


def attach_mts(binding, rfdc, library):
    # Both the factory library's DWARF and the vendor BSP agree on this layout.
    # Limit this bridge to that library because PYNQ omits the MTS CFFI declarations.
    if hashlib.sha256(library.read_bytes()).hexdigest() != FACTORY_RFDC_SHA256:
        raise RuntimeError("RFDC MTS bridge requires the checked T510 vendor PYNQ library")
    if ct.sizeof(MtsDtc) != 108 or ct.sizeof(MtsConfig) != 268:
        raise RuntimeError("Unexpected RFDC MTS structure layout")
    api = ct.CDLL(str(library))
    pointer = ct.POINTER(MtsConfig)
    # The factory PYNQ library uses the three-argument, void initializer.
    # The Vitis 2022.1 BSP uses a different signature for the same symbol.
    for name, args, result in (
        ("XRFdc_MultiConverter_Init", [pointer, ct.POINTER(ct.c_int), ct.POINTER(ct.c_int)], None),
        ("XRFdc_MultiConverter_Sync", [ct.c_void_p, ct.c_uint32, pointer], ct.c_uint32),
        ("XRFdc_MTS_Sysref_Config", [ct.c_void_p, pointer, pointer, ct.c_uint32], ct.c_uint32),
    ):
        method = getattr(api, name)
        method.argtypes, method.restype = args, result
    return api, ct.c_void_p(int(binding._ffi.cast("uintptr_t", rfdc._instance)))


def configure_rf40(rfdc, api, instance, set_sysref, center_hz, *, sleep=time.sleep):
    if not 1e6 <= center_hz < 2457.6e6:
        raise ValueError("RFDC center must be in the first supported Nyquist zone")
    dac, adc = MtsConfig(), MtsConfig()
    blocks = []
    for kind, tiles, config, indices, rate, mode, sign in (
        (1, rfdc.dac_tiles, dac, (0, 2), "InterpolationFactor", 2, 1),
        (0, rfdc.adc_tiles, adc, (0, 1), "DecimationFactor", 3, -1),
    ):
        api.XRFdc_MultiConverter_Init(ct.byref(config), None, None)
        config.RefTile, config.Tiles, config.Target_Latency = 0, 0xf, -1
        for tile in tiles:
            tile.Reset()
            for index in indices:
                block = tile.blocks[index]
                if getattr(block, rate) != 40:
                    raise RuntimeError("T510 RFDC configuration is not x40")
                blocks.append((block, mode, sign * center_hz / 1e6))

    def sysref_enabled(enable):
        result = api.XRFdc_MTS_Sysref_Config(instance, ct.byref(dac), ct.byref(adc), int(enable))
        if result:
            raise RuntimeError(f"RFDC SYSREF configuration failed: 0x{result:x}")

    latency = {}
    try:
        for kind, config in ((1, dac), (0, adc)):
            for _ in range(3):
                set_sysref(True)
                try:
                    sleep(1)
                    result = api.XRFdc_MultiConverter_Sync(instance, kind, ct.byref(config))
                finally:
                    set_sysref(False)
                if result == 0 and len(set(config.Latency)) == 1:
                    latency[kind] = list(config.Latency)
                    break
            else:
                raise RuntimeError(
                    f"RFDC tile synchronization failed for converter type {kind}: "
                    f"status=0x{result:x}, latency={list(config.Latency)}"
                )
        sysref_enabled(False)
        for block, mode, frequency in blocks:
            settings = dict(block.MixerSettings)
            settings.update(Freq=frequency, PhaseOffset=0, EventSource=3, MixerType=2, MixerMode=mode)
            block.NyquistZone = 1
            block.MixerSettings = settings
            block.ResetNCOPhase()
        sysref_enabled(True)
        set_sysref(True)
        sleep(1)
    finally:
        try:
            set_sysref(False)
        finally:
            sysref_enabled(False)
    for block, mode, frequency in blocks:
        settings = block.MixerSettings
        if (block.NyquistZone != 1 or settings["MixerType"] != 2 or settings["MixerMode"] != mode
                or settings["EventSource"] != 3 or settings["PhaseOffset"] != 0
                or not abs(settings["Freq"] - frequency) < 1e-6):
            raise RuntimeError("RFDC mixer readback mismatch")
    return latency


def _gpio_request(stack, path):
    import fcntl
    import os

    chip = stack.enter_context(path.open("rb", buffering=0))
    chip_info = bytearray(68)
    fcntl.ioctl(chip, 0x8044b401, chip_info, True)
    label = bytes(chip_info[32:64]).split(b"\0", 1)[0]
    if label not in (b"ff0a0000.gpio", b"zynqmp_gpio") or struct.unpack_from("=I", chip_info, 64)[0] <= 78:
        raise RuntimeError("GPIO device is not the T510 ZynqMP PS controller")
    request = bytearray(struct.pack("=64II64s32sIi", *LMK_PINS, *([0] * 60), 2,
                                   bytes([1, 0, 1, 0]), b"t510-lmk", 4, -1))
    fcntl.ioctl(chip, 0xc16cb403, request, True)
    handle = struct.unpack_from("=i", request, 360)[0]
    if handle < 0:
        raise RuntimeError("Linux GPIO handle was not created")
    stack.callback(os.close, handle)

    def set_pins(*values):
        fcntl.ioctl(handle, 0xc040b409, bytes(values).ljust(64, b"\0"))

    return set_pins


def _spi_transfer(stack, path):
    import fcntl

    node = Path("/sys/class/spidev") / path.resolve().name / "device/of_node"
    if ("spi@ff050000" not in node.resolve().parts or
            b"ti,lmk04828" not in (node / "compatible").read_bytes().split(b"\0") or
            (node / "reg").read_bytes() != struct.pack(">I", 0)):
        raise RuntimeError("SPI device is not T510 PS SPI1 chip select 0")
    device = stack.enter_context(path.open("r+b", buffering=0))
    fcntl.ioctl(device, 0x40016b01, bytes([0]))  # SPI mode 0

    def transfer(word):
        tx = ct.create_string_buffer(word.to_bytes(3, "big"))
        rx = ct.create_string_buffer(3)
        command = bytearray(struct.pack("=QQIIH6B", ct.addressof(tx), ct.addressof(rx),
                                        3, SPI_SPEED, 0, 8, 0, 0, 0, 0, 0))
        if fcntl.ioctl(device, 0x40206b00, command, True) != 3:
            raise RuntimeError("Incomplete LMK04828 SPI transaction")
        return rx.raw[2]

    return transfer


def initialize_board(stack, bit, vendor_clock_source, center_hz, gpio_chip, spi):
    import pynq
    import xrfdc

    if not 1e6 <= center_hz < 2457.6e6:
        raise ValueError("center-hz must be a first-zone RF frequency in Hz")
    words = lmk_registers(vendor_clock_source)
    fdt = Path("/sys/firmware/devicetree/base")
    if (fdt / "chosen/pynq_board").read_bytes() != b"T510\0":
        raise RuntimeError("Expected the T510 factory PYNQ board")
    _check_reservation(fdt)
    CENTER_FILE.unlink(missing_ok=True)
    overlay = pynq.Overlay(str(bit.resolve()), download=False)
    for name, address in (("usp_rf_data_converter_0", 0x80000000), ("mri_board_gpio", 0x80190000),
                          ("mri_rx8_dma", 0x801b0000)):
        if overlay.ip_dict.get(name, {}).get("phys_addr") != address:
            raise RuntimeError(f"Unexpected T510 hardware handoff for {name}")
    overlay.download()
    gpio = _open_region(stack, Path("/sys/class/uio"), Path("/dev"), *MAPS[2])
    gpio.write32(0, 0)
    set_pins = _gpio_request(stack, gpio_chip)
    transfer = _spi_transfer(stack, spi)
    lmk = configure_lmk(transfer, set_pins, words)
    wait_sequence_clock(gpio.read32)
    rfdc = overlay.usp_rf_data_converter_0
    api, instance = attach_mts(xrfdc, rfdc, Path(xrfdc.__file__).parent / "libxrfdc.so")
    latency = configure_rf40(rfdc, api, instance, lambda flag: set_pins(0, 0, 1, int(flag)), center_hz)
    clocks = {"image": bit.name, "center_hz": center_hz, "lmk04828": lmk,
              "sequence_mmcm_locked": True, "mts_ref_tile": 0, "mts_tile_mask": 15}
    for name, kind, tiles in (("adc", 0, rfdc.adc_tiles), ("dac", 1, rfdc.dac_tiles)):
        try:
            clocks[name] = {"tiles": tile_clocks(tiles), "mts_latency": latency[kind]}
        except RuntimeError as error:
            raise RuntimeError(f"{name.upper()} clock readback: {error}") from error
    gpio.write32(0, BOARD_INIT)
    CENTER_FILE.write_text(f"{center_hz:.17g}\n", encoding="ascii")
    print(f"T510 RFDC prepared at {center_hz:g} Hz with TX permission off. MTS {latency}", flush=True)
    return clocks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bit", type=Path)
    parser.add_argument("vendor_clock_source", type=Path)
    parser.add_argument("--center-hz", type=float, required=True)
    parser.add_argument("--gpio-chip", type=Path, required=True)
    parser.add_argument("--spi", type=Path, required=True)
    args = parser.parse_args()
    import fcntl

    with ExitStack() as stack:
        lease = stack.enter_context(Path("/run/lock/t510-mri.lock").open("a"))
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        initialize_board(stack, args.bit, args.vendor_clock_source, args.center_hz, args.gpio_chip, args.spi)


if __name__ == "__main__":
    main()
