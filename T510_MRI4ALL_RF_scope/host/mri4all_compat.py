"""MaRCoS 1.0.5 run_seq compatibility for the T510 shared RX0 acquisition.

The caller supplies a complete acquisition and a MessagePack transport.
No device access, network listener or RF/gradient permission is provided.
"""

import logging

import numpy as np

from host.alpha_dma_session import AlphaCapture, ProgramStarvation
from host.marga_access import MAX_SEQUENCE_BYTES


VERSION = 0x010005
RX8_COMMAND = "run_seq_rx8"
RX8_FORMAT = "i32le-sample-channel-iq"


class SequenceRejected(ValueError):
    """Preflight declined the program before the acquisition backend ran."""


def reply_header(request):
    if (
        not isinstance(request, (list, tuple)) or len(request) != 5
        or any(type(value) is not int for value in request[:4])
        or request[0] not in (0, 1, 2) or not 0 <= request[1] < 0xffffffff
        or request[2] != 0 or request[3] != VERSION
        or not isinstance(request[4], dict) or len(request[4]) != (1 if request[0] == 0 else 0)
        or any(not isinstance(key, str) for key in request[4])
    ):
        raise ValueError("Invalid MaRCoS 1.0.5 request")

    return [128, request[1] + 1, 0, VERSION, {}, {}]


def sequence_reply(request, acquire):
    """Reply to a decoded request using acquire(program) -> signed [sample, 8, I/Q]."""
    reply = reply_header(request)
    if request[0] != 0:
        raise ValueError("Control packets belong to the transport")
    command, program = next(iter(request[4].items()))
    if command not in ("run_seq", RX8_COMMAND):
        reply[5]["errors"] = ["Unsupported T510 sequence command"]
        return reply
    reply[4][command] = None
    if not isinstance(program, bytes) or not 0 < len(program) <= MAX_SEQUENCE_BYTES or len(program) % 4:
        reply[5]["errors"] = ["Invalid MaRGA program byte count"]
        return reply

    try:
        result = acquire(program)
        if isinstance(result, AlphaCapture):
            samples, rx1 = result.rx8, result.rx1
            if rx1.ndim != 2 or rx1.shape[1] != 2 or rx1.dtype.kind != "i" or rx1.dtype.itemsize > 4:
                raise ValueError("Acquisition must return signed [sample, I/Q] RX1 data")
        else:
            samples, rx1 = np.asarray(result), None
    except SequenceRejected as error:
        reply[5]["errors"] = [str(error)]
        return reply
    except ProgramStarvation:
        reply[5]["errors"] = ["T510 instruction refill ran out before sequence finished"]
        return reply
    except (RuntimeError, OSError) as error:
        logging.getLogger(__name__).warning("T510 acquisition failed: %s", error)
        reply[5]["errors"] = ["T510 acquisition failed"]
        return reply
    if (
        samples.ndim != 3 or samples.shape[1:] != (8, 2)
        or samples.dtype.kind != "i" or samples.dtype.itemsize > 4
    ):
        raise ValueError("Acquisition must return signed 32-bit-compatible [sample, 8, I/Q] data")
    if command == "run_seq":
        channels = {}
        if len(samples):
            channels.update(rx0_i=samples[:, 0, 0].tolist(), rx0_q=samples[:, 0, 1].tolist())
        if rx1 is not None and len(rx1):
            channels.update(rx1_i=rx1[:, 0].tolist(), rx1_q=rx1[:, 1].tolist())
        reply[4][command] = channels or None
    else:
        reply[4][command] = {
            "format": RX8_FORMAT,
            "samples": len(samples),
            "iq": samples.astype("<i4", copy=False).tobytes(order="C"),
        }
        if rx1 is not None and len(rx1):
            reply[4][command]["rx1_iq"] = rx1.astype("<i4", copy=False).tobytes(order="C")
        if isinstance(result, AlphaCapture) and result.window_samples is not None:
            reply[4][command]["window_samples"] = list(result.window_samples)
    return reply


def run_shared_rx8(experiment, *, expected_windows=None):
    """MRI4ALL client extension returning complex128 [channel, sample], plus status."""
    if experiment._set_cic_shift is not True:
        raise ValueError("T510 shared RX8 requires Experiment(set_cic_shift=True)")
    if experiment._flush_old_rx:
        raise ValueError("T510 shared RX8 has no legacy read_rx flush")
    if not experiment._seq_compiled:
        experiment.compile()
    program = experiment._machine_code.astype("<u4", copy=False).tobytes()
    reply, status = experiment.server_command({RX8_COMMAND: program})
    if status.get("errors"):
        raise RuntimeError("T510 RX8 acquisition failed: " + ", ".join(status["errors"]))
    if not isinstance(reply[4], dict):
        raise ValueError("Invalid MaRCoS reply payload")
    payload = reply[4].get(RX8_COMMAND)
    if not isinstance(payload, dict) or payload.get("format") != RX8_FORMAT:
        raise ValueError("Missing T510 shared RX8 result")
    count, data = payload.get("samples"), payload.get("iq")
    if type(count) is not int or count < 0 or not isinstance(data, bytes) or len(data) != 64 * count:
        raise ValueError("Invalid T510 shared RX8 record length")
    if expected_windows is not None:
        actual = payload.get("window_samples")
        if (not isinstance(actual, list) or any(type(n) is not int or n <= 0 for n in actual)
                or sum(actual) != count or actual != list(expected_windows)):
            raise ValueError(f"RX8 DMA window mismatch: expected {list(expected_windows)}, received {actual}")

    raw = np.frombuffer(data, dtype="<i4").reshape(count, 8, 2)
    iq = raw[:, :, 0].astype(float) + 1j * raw[:, :, 1].astype(float)
    return (iq * (experiment._rx0_cic_factor / (1 << 24))).T, status
