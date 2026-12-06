"""The released full FID on the T510 connector-isolated oscilloscope image."""

from hashlib import sha256


IDENTITY = "t510-alpha-fid-scope-v1"
IMAGE = "t510_alpha_tx01_bench_only.bit"
# The 47-word program from sequences/fid.seq checked in the FPGA simulation.
PROGRAM_SHA256 = "3bdbf5405937d401b4eab99775644488cf3e0ac8574cbb5d7e2ddc0f49850f1c"
IMAGE_SHA256 = "f2f5a21efeb849627d9d6d87ec9d8beaf6d12b35e04f08a75448c72f0dfcc2fd"
HANDOFF_SHA256 = "15b6665d62c02cf06eb0f0b9c548e452a4948548ed37353519bda64c43a9dd10"


def check_image(bit):
    if bit is None or bit.name != IMAGE:
        raise ValueError(f"The isolated DAC0/DAC1 profile requires {IMAGE}")
    for path, expected in ((bit, IMAGE_SHA256), (bit.with_suffix(".hwh"), HANDOFF_SHA256)):
        with path.open("rb") as stream:
            digest = sha256()
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"Isolated DAC0/DAC1 firmware mismatch: {path.name}")


def permits_program(program):
    return len(program) == 47 * 4 and sha256(program).hexdigest() == PROGRAM_SHA256
