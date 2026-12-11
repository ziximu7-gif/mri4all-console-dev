"""Compile an immutable modern Pulseq execution with the existing MaRCoS client.

Preparation is offline. The one-shot executor requires an independently
commissioned, authorized session. This module never opens a device connection
and does not grant hardware admission.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import warnings

import numpy as np

from .marcos_pulseq import (CHANNELS, GRAD_CHANNELS, LegacyProfile,
                            NominalProgram, compile_snapshot, require, unpack_legacy_rx0)


def sha(data):
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class LegacySettings:
    profile: LegacyProfile
    shim: tuple[float, float, float]
    config_sha256: str

    @classmethod
    def read(cls, path):
        path = Path(path)
        require(path.is_file() and not path.is_symlink(), 'Existing config_acq.json required')
        data = path.read_bytes()
        d = json.loads(data)
        profile = LegacyProfile.from_legacy_json(path)
        require(path.read_bytes() == data, 'Acquisition configuration changed while reading')
        raw = d['shim_parameters']
        values = tuple(raw['shim_' + a] for a in 'xyz')
        require(all(type(v) in (float, int) and np.isfinite(v) and abs(v) <= 1 for v in values),
                'Invalid normalized legacy XYZ shim')
        return cls(profile, tuple(map(float, values)), sha(data))


def legacy_updates(program, shim):
    """Use the original MRI4ALL shim convention, without changing the source."""
    require(isinstance(program, NominalProgram) and tuple(program.flodict) == CHANNELS,
            'Expected nominal MaRCoS program')
    require(len(shim) == 3 and all(type(v) in (float, int) and np.isfinite(v) and abs(v) <= 1
                                   for v in shim), 'Invalid shim')
    fd = {key: (t.copy(), v.copy()) for key, (t, v) in program.flodict.items()}
    for key, (t, v) in fd.items():
        require(t.ndim == v.ndim == 1 and len(t) == len(v) >= 2 and t[0] == 0
                and np.all(np.diff(t) > 0) and np.all(np.isfinite(t))
                and np.all(np.isfinite(v)) and v[-1] == 0, 'Invalid nominal updates: ' + key)
        require(t[-1] == (program.sequence_origin_ns + program.duration_ns)/1000,
                'Nominal channel end mismatch: ' + key)
        if key in ('rx0_en', 'tx_gate'):
            require(np.all((v == 0) | (v == 1)), 'Invalid gate: ' + key)
        else:
            require(np.all(np.abs(v) <= 1), 'Nominal output exceeds scale: ' + key)
    for key, value in zip(GRAD_CHANNELS, shim):
        fd[key][1][:-1] += value
        require(np.all(np.abs(fd[key][1]) <= 1), 'Legacy shim exceeds gradient scale: ' + key)
    return fd


class _PacketGate:
    """Socket-shaped, closed by default. Allow only the exact compiled run_seq.

    No socket creation, connection, retry, reset, gradient calibration, or
    secondary commands. Only run_prepared arms this gate. A device session owner
    must independently establish and authorize the supplied transport.
    """
    def __init__(self):
        self.transport = None
        self.expected = None
        self.sent = False
        self.reply = None
        self.decoder = None

    def arm(self, transport, code, samples):
        import msgpack
        require(self.transport is None and not self.sent, 'Execution is one-shot')
        require(callable(getattr(transport, 'sendall', None)) and callable(getattr(transport, 'recv', None)),
                'A caller-owned connected transport is required')
        self.transport, self.expected, self.samples = transport, code, samples
        self.decoder = msgpack.Unpacker(raw=False, max_buffer_size=100*1024*1024)

    def sendall(self, packet):
        import msgpack
        require(self.transport is not None and not self.sent, 'Transport is closed or already used')
        p = msgpack.unpackb(packet, raw=False)
        require(isinstance(p, list) and len(p) == 5 and p[0] == 0
                and p[4] == {'run_seq': self.expected}, 'Only the reviewed run_seq packet is permitted')
        self.sent = True  # never retry an ambiguous or partially sent execution
        self.transport.sendall(packet)

    def recv(self, size):
        require(self.transport is not None and self.sent and self.reply is None,
                'Unexpected receive outside the run_seq response')
        data = self.transport.recv(size)
        require(isinstance(data, bytes) and data, 'Incomplete run_seq response')
        self.decoder.feed(data)
        for p in self.decoder:
            require(self.reply is None and isinstance(p, list) and len(p) == 6 and p[0] == 128
                    and isinstance(p[4], dict) and isinstance(p[5], dict), 'Invalid MaRCoS reply envelope')
            require(not p[5].get('errors'), 'Server reported run_seq error: ' + str(p[5].get('errors')))
            r = p[4].get('run_seq')
            require(isinstance(r, dict), 'Missing run_seq data')
            for k in ('rx0_i', 'rx0_q'):
                v = r.get(k)
                require(isinstance(v, list) and len(v) == self.samples,
                        'Legacy raw I/Q sample count mismatch: ' + k)
                require(all(type(x) is int and -(1<<31) <= x < (1<<32) for x in v),
                        'Invalid integer I/Q values: ' + k)
            require(not r.get('rx1_i') and not r.get('rx1_q'), 'Unexpected RX1 data in RX0-only profile')
            self.reply = p
        return data

    def disarm(self):
        self.transport = None
        self.expected = None
        self.decoder = None
        self.reply = None


@dataclass
class PreparedClient:
    program: NominalProgram
    machine_code: bytes
    report: dict
    updates: dict
    _client: object
    _gate: _PacketGate
    _counts: tuple[int, ...]
    _used: bool = False
    adc_events: object | None = None


def _native_client():
    # local_config imports the scanner configuration. Never create its defaults
    # as a side effect of this offline path.
    from common import config
    require(Path(config.mri4_all_config_path).is_file(), 'Existing MRI4ALL configuration required')
    from external.marcos_client import experiment
    return (experiment.Experiment, experiment.fpga_clk_freq_MHz, experiment.grad_board,
            (experiment.fc.CIC_FASTEST_RATE, experiment.fc.CIC_SLOWEST_RATE))


def legacy_rx_divider(dwell_us, clock_mhz, cic_limits):
    """Match Experiment's rounded CIC divider, without changing Pulseq timing."""
    lo, hi = cic_limits
    require(isinstance(lo, (int, np.integer)) and isinstance(hi, (int, np.integer))
            and 0 < lo <= hi, 'Invalid native CIC divider limits')
    require(np.isfinite(dwell_us) and dwell_us > 0 and np.isfinite(clock_mhz)
            and clock_mhz > 0, 'Invalid native RX dwell/clock')
    rounded = np.round(dwell_us * clock_mhz)
    require(np.isfinite(rounded), 'Invalid native RX divider')
    divider = int(rounded)
    require(lo <= divider <= hi,
            f'Unsupported legacy RX dwell {dwell_us:g} us: rounded CIC divider {divider} '
            f'outside [{lo}, {hi}] at {clock_mhz:g} MHz. '
            f'Nominal divider dwell range {lo/clock_mhz:.6g}..{hi/clock_mhz:.6g} us. '
            'Regenerate a compatible Pulseq sequence; no automatic retiming.')
    return divider


def prepare_client(program, settings, *, client_factory=None):
    """Invoke the real client's flo2int/compile with an unarmed packet gate."""
    require(isinstance(settings, LegacySettings) and program.profile == settings.profile,
            'Program/config profile mismatch')
    require(sys.byteorder == 'little', 'Legacy client ABI requires little-endian host')
    require(0 < program.profile.larmor_mhz < program.profile.clock_mhz/2,
            'LO outside nominal legacy clock Nyquist range')
    require(0 < program.readout_number <= 8_000_000, 'RX0 sample budget exceeded')
    factory, clock, board, cic_limits = (client_factory or _native_client)()
    require(clock == program.profile.clock_mhz and board in ('gpa-fhdo', 'ocra1'),
            'Legacy client clock or gradient board differs from candidate profile')
    rx_divider = legacy_rx_divider(program.rx_t_us, clock, cic_limits)
    fd = legacy_updates(program, settings.shim)
    gate = _PacketGate()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        client = factory(lo_freq=program.profile.larmor_mhz, rx_t=program.rx_t_us,
                         grad_max_update_rate=0.125, gpa_fhdo_offset_time=10/3,
                         init_gpa=False, halt_and_reset=False, flush_old_rx=False,
                         auto_leds=False, prev_socket=gate, assert_errors=True,
                         print_infos=False)
        client.add_flodict({k: (t.copy(), v.copy()) for k, (t,v) in fd.items()})
        client.compile()
    code = np.asarray(client._machine_code)
    require(client._seq_compiled and code.dtype == np.uint32 and code.ndim == 1 and code.size > 0,
            'Legacy client did not compile a uint32 machine program')
    actual = np.asarray(client.get_rx_ts(), dtype=float)
    require(actual.shape == (2,) and np.all(np.isfinite(actual)) and np.all(actual > 0),
            'Invalid client RX periods')
    require(np.all(actual == actual[0]), 'Legacy RX periods disagree')
    require(actual[0] == rx_divider/clock, 'Native client RX divider differs from preflight')
    machine = code.tobytes()
    report = program.report()
    report.update(schema_version=2, status='legacy_machine_code_prepared_offline',
                  hardware_ready=False, transport_attempted=False, shim_applied=True,
                  normalized_xyz_shim=list(settings.shim), config_sha256=settings.config_sha256,
                  client_clock_mhz=float(clock), client_gradient_board=board,
                  client_actual_rx_t_us=float(actual[0]),
                  client_rx_divider=rx_divider,
                  client_cic_divider_limits=list(map(int, cic_limits)),
                  client_dwell_error_ns=float((actual[0]-program.rx_t_us)*1000),
                  machine_code_words=int(code.size), machine_code_sha256=sha(machine),
                  machine_code_endianness='little', expected_rx0_samples=program.readout_number,
                  client_compile_warnings=[str(w.message) for w in caught],
                  auto_leds=False, hardware_initialization=False,
                  blockers=['Physical scanner clock and calibrated RF/gradient output not verified',
                            'Staircase, compiler latencies, quantized timing/trajectory not physically audited',
                            'ADC phase/frequency and sample-centre receiver convention not verified',
                            'Device initialization, limits/interlocks and live execution not authorized'])
    return PreparedClient(program, machine, report, fd, client, gate, tuple(map(int, program.adc_counts)))


def run_prepared(prepared, *, transport, expected_machine_sha256):
    """Call original Experiment.run once on a caller-owned authorized session.

    Hash equality is identity, NOT safety approval. The live queue requires a
    separately commissioned session owner. The caller must commission the
    exact timing, physical waveforms, receiver and hardware safety first.
    Do not use nominal metadata as measured trajectory or demodulated MRD.
    """
    require(isinstance(prepared, PreparedClient) and not prepared._used, 'Execution is one-shot')
    require(expected_machine_sha256 == sha(prepared.machine_code)
            == prepared.report['machine_code_sha256'], 'Machine code identity mismatch')
    client = prepared._client
    require(client._seq_compiled and np.asarray(client._machine_code).tobytes() == prepared.machine_code,
            'Prepared client machine code changed')
    prepared._used = True
    gate = prepared._gate
    try:
        gate.arm(transport, prepared.machine_code, sum(prepared._counts))
        rxd, msgs = client.run()
        require(gate.sent and gate.reply is not None, 'No complete run_seq exchange')
        require(isinstance(msgs, dict) and not msgs.get('errors'), 'Invalid run_seq status')
        signal = unpack_legacy_rx0(rxd, prepared._counts)
        require(not np.size(rxd.get('rx1', [])), 'Unexpected RX1 data')
        return signal, msgs
    finally:
        gate.disarm()


def export_client_snapshot(folder, config_path, output, *, stop_path=None, client_factory=None):
    """Publish an offline machine-code candidate, no ADC data or reconstruction."""
    _, report = prepare_client_snapshot(folder, config_path, output,
                                        stop_path=stop_path, client_factory=client_factory)
    return report


def prepare_client_snapshot(folder, config_path, output, *, stop_path=None, client_factory=None):
    """Compile and publish the candidate once; retain the exact in-memory client.

    This function is offline only. Publication is not authorization.
    """
    from sequence_backend.snapshot import read_snapshot
    folder, config_path, output = Path(folder), Path(config_path), Path(output).absolute()
    def check_stop():
        require(stop_path is None or not Path(stop_path).exists(), 'Hardware preparation cancelled')
    check_stop()
    require(output.parent.is_dir() and not output.parent.is_symlink() and not output.exists()
            and not output.is_symlink() and not output.resolve().is_relative_to(folder.resolve()),
            'Choose a new candidate directory outside the snapshot')
    settings = LegacySettings.read(config_path)
    program, events, snapshot = compile_snapshot(folder, settings.profile)
    prepared = prepare_client(program, settings, client_factory=client_factory)
    prepared.adc_events = events
    check_stop()
    report = dict(prepared.report, execution_sha256=snapshot['execution_sha256'],
                  template_id=snapshot['template_id'], protocol_id=snapshot['protocol_id'],
                  adc_block_ids=program.adc_block_ids.tolist(), adc_counts=program.adc_counts.tolist(),
                  adc_frequency_hz=program.adc_frequency_hz.tolist(), adc_phase_rad=program.adc_phase_rad.tolist())
    with tempfile.TemporaryDirectory(prefix='.marcos-client-', dir=output.parent) as tmp:
        stage = Path(tmp)/'candidate'; stage.mkdir()
        (stage/'machine_code.bin').write_bytes(prepared.machine_code)
        arrays = {k+s: v[i] for k,v in prepared.updates.items()
                  for i,s in enumerate(('_time_us','_value'))}
        np.savez(stage/'client_flodict.npz', **arrays)
        np.savez(stage/'nominal_adc.npz', block_ids=events.block_ids, counts=events.counts,
                 dwell_s=events.dwell_s, frequency_hz=events.frequency_hz, phase_rad=events.phase_rad,
                 sample_times_s=events.sample_times_s, trajectory_cycles_m=events.trajectory_cycles_m,
                 **{'label_'+k:v for k,v in events.labels.items()})
        report['files_sha256'] = {p.name: sha(p.read_bytes()) for p in stage.iterdir()}
        (stage/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n', encoding='utf-8')
        check_stop()
        require(sha(config_path.read_bytes()) == settings.config_sha256 and read_snapshot(folder) == snapshot,
                'Configuration or snapshot changed during hardware preparation')
        require(not output.exists() and not output.is_symlink(), 'Candidate directory already exists')
        stage.rename(output)
    return prepared, report
