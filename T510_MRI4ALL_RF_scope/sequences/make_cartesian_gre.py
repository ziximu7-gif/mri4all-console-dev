"""Generate both non-slice-selective, gradient-spoiled T510 projection GRE scans.

Gradient samples are zero-order holds at 10 us. Spatial units are nominal
and require calibrated gradient gains and receiver timing on the scanner.
"""

from itertools import groupby
from pathlib import Path
import argparse


FOV_M = 0.24
GRAD_RASTER_US = 10
RF_HZ = 250
RAMP = [0.125, 0.375, 0.625, 0.875]
ADC_DELAY_US = 50


def timing(n):
    # Dwell, prep plateau samples, read+spoiler plateau samples, read block (us).
    if n == 8:
        return 12.5, 4, 26, 360
    if n == 32:
        return 25, 28, 204, 4200
    raise ValueError("supported Cartesian matrix sizes are 8 and 32")


def gradient_area(shape, end_us):
    """Integral of the unit-amplitude raster up to the specified time, in us."""
    return sum(v * min(GRAD_RASTER_US, max(end_us - i * GRAD_RASTER_US, 0))
               for i, v in enumerate(shape))


def encoded_shape(shape_id, samples):
    increments = [v - prev for v, prev in zip(samples, [0] + samples[:-1])]
    lines = [f"shape_id {shape_id}", f"num_samples {len(samples)}"]
    for value, run in groupby(increments):
        count = sum(1 for _ in run)
        lines.append(f"{value:g}")
        if count >= 2:
            lines.extend([f"{value:g}", str(count - 2)])
    return lines


def generate(n=8):
    dwell, prep_plateau, read_plateau, read_block = timing(n)
    prep = RAMP + [1.0] * prep_plateau + RAMP[::-1]
    read = RAMP + [1.0] * read_plateau + RAMP[::-1]
    prep_block = len(prep) * GRAD_RASTER_US + 20
    read_hz_m = 1e6 / (FOV_M * dwell)
    prep_area_us = gradient_area(prep, len(prep) * GRAD_RASTER_US)
    first_center_us = ADC_DELAY_US + dwell / 2
    kx_before_read = -n / (2 * FOV_M) - read_hz_m * gradient_area(read, first_center_us) * 1e-6
    xprep_hz_m = kx_before_read * 1e6 / prep_area_us
    lines = [
        f"# T510 Cartesian projection GRE. {n} ky lines, {n} increasing kx samples.",
        "# Nonselective RF. Nominal FOV assumes calibrated Hz/m and ADC timing.",
        "# 10 us held gradient samples; read gradient continues for spoiling.",
        "[VERSION]", "major 1", "minor 3", "revision 0", "",
        "[DEFINITIONS]", "Name CartesianProjectionGRE", f"Nx {n}", f"Ny {n}",
        f"FOVm {FOV_M}", "tx_t 1", "grad_t 10", "tx_warmup 0", "",
        "[BLOCKS]", "1 1 0 0 0 0 0 0",
    ]
    for row in range(n):
        block = 2 + 4 * row
        # Serialize the two preparation axes, including a return-to-zero gap.
        lines.extend([f"{block} 2 1 0 0 0 0 0",
                      f"{block + 1} 3 0 0 {3+row if row != n//2 else 0} 0 0 0",
                      f"{block + 2} 3 0 1 0 0 0 0",
                      f"{block + 3} 4 0 2 0 0 1 0"])
    lines.extend(["", "[RF]", f"1 {RF_HZ} 1 2 10 0 0", "",
                  "[GRADIENTS]", f"1 {xprep_hz_m:.12g} 3 0", f"2 {read_hz_m:.12g} 4 0"])
    for row in range(n):
        ky = (row - n // 2) / FOV_M
        if ky:
            lines.append(f"{3 + row} {ky * 1e6 / prep_area_us:.12g} 3 0")
    lines.extend(["", "[ADC]", f"1 {n} {dwell * 1000:g} {ADC_DELAY_US} 0 0", "",
                  "[DELAYS]", "1 50", "2 40", f"3 {prep_block}", f"4 {read_block}", "", "[SHAPES]"])
    for number, shape in enumerate(([1.0] * 20, [0.0] * 20, prep, read), 1):
        lines.extend([""] + encoded_shape(number, shape))
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, choices=(8, 32), help="default writes both bundled sizes")
    args = parser.parse_args()
    for n in [args.size] if args.size else (8, 32):
        name = "cartesian_gre.seq" if n == 8 else "cartesian_gre_32.seq"
        Path(__file__).with_name(name).write_bytes(generate(n).encode("ascii"))
