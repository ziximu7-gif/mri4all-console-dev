"""Offline bridge from a verified Pulseq 1.5 snapshot to the legacy MaRCoS ABI.

This module does NOT open a socket, construct Experiment, send instructions,
apply scanner shims, or authorize hardware. The candidate is an offline
representation of nominal waveforms, not a validated physical execution.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np

CHANNELS = ('tx0', 'grad_vx', 'grad_vy', 'grad_vz', 'grad_vz2', 'rx0_en', 'tx_gate')
GRAD_CHANNELS = ('grad_vx', 'grad_vy', 'grad_vz')
MAX_UPDATES = 5_000_000


class BridgeError(ValueError):
    pass


def require(ok, message):
    if not ok:
        raise BridgeError(message)


def _ns(value, name):
    """Integer nanoseconds, without silently retiming a Pulseq event."""
    v = float(value) * 1e9
    require(np.isfinite(v) and v >= 0 and v <= 1e15, f'Invalid {name}')
    n = round(v)
    require(abs(v-n) <= 1e-3, f'{name} is not representable in integer ns')
    return int(n)


def _positive(value, name):
    require(isinstance(value, (int, float, np.integer, np.floating))
            and not isinstance(value, (bool, np.bool_))
            and np.isfinite(value) and value > 0, f'Invalid {name}')
    return float(value)


@dataclass(frozen=True)
class LegacyProfile:
    rf_max_hz: float
    grad_max_hz_m: tuple[float, float, float]
    larmor_mhz: float
    clock_mhz: float = 122.88  # legacy MaRCoS reference, NOT a measured T510 clock
    tx_warmup_us: float = 100.0

    def __post_init__(self):
        for name in ('rf_max_hz', 'larmor_mhz', 'clock_mhz', 'tx_warmup_us'):
            _positive(getattr(self, name), name)
        require(len(self.grad_max_hz_m) == 3, 'Expected XYZ gradient scales')
        for value in self.grad_max_hz_m:
            _positive(value, 'gradient scale')

    @classmethod
    def from_legacy_json(cls, path):
        """Read existing config only; never import hardware or create defaults."""
        d = json.loads(Path(path).read_text(encoding='utf-8'))
        rf, gr = d['rf_parameters'], d['gradients_parameters']
        return cls(rf['rf_maximum_amplitude_Hze'],
                   tuple(gr[f'{a}_maximum'] for a in ('gx','gy','gz')),
                   rf['larmor_frequency_MHz'])


@dataclass(frozen=True)
class NominalProgram:
    flodict: dict[str, tuple[np.ndarray, np.ndarray]]
    adc_block_ids: np.ndarray
    adc_counts: np.ndarray
    adc_delay_ns: np.ndarray
    adc_dwell_ns: np.ndarray
    adc_frequency_hz: np.ndarray
    adc_phase_rad: np.ndarray
    rf_rows: tuple[dict, ...]
    duration_ns: int
    sequence_origin_ns: int
    profile: LegacyProfile

    @property
    def rx_t_us(self):
        return float(self.adc_dwell_ns[0]) / 1000

    @property
    def readout_number(self):
        return int(self.adc_counts.sum())

    def report(self):
        actual = round(self.rx_t_us*self.profile.clock_mhz)/self.profile.clock_mhz
        return dict(schema_version=1, status='nominal_flodict_offline',
                    hardware_ready=False, transport_attempted=False,
                    duration_s=self.duration_ns/1e9,
                    sequence_origin_us=self.sequence_origin_ns/1000,
                    hardware_channel_updates={k:len(v[0]) for k,v in self.flodict.items()},
                    readout_number=self.readout_number, readouts=len(self.adc_counts),
                    requested_rx_t_us=self.rx_t_us,
                    legacy_clock_reference_mhz=self.profile.clock_mhz,
                    legacy_clock_rounded_rx_t_us=actual,
                    legacy_clock_dwell_error_ns=(actual-self.rx_t_us)*1000,
                    rf_max_hz=self.profile.rf_max_hz,
                    grad_max_hz_m=list(self.profile.grad_max_hz_m),
                    larmor_mhz=self.profile.larmor_mhz,
                    shim_applied=False,
                    adc_receiver_offsets_applied=False,
                    rf_events=list(self.rf_rows),
                    blockers=['T510 clock and physical output calibration not verified',
                              'Legacy staircase and quantized hardware timing/trajectory not audited',
                              'Receiver I/Q, ADC phase/frequency and sample-centre convention not verified',
                              'No hardware initialization, shim, limits/interlock or execution admission'])


def compile_nominal(seq, profile):
    """Build legacy channel update arrays from decoded, fixed-duration blocks.

    RF samples use the Pulseq nominal complex envelope and scalar offsets;
    traps use the existing legacy leading-edge staircase convention. ADC gate
    times are nominal (not rounded to the old FPGA clock). The ADC offsets
    are retained separately, NOT implemented by the legacy rx0_en channel.
    Integer ns keep block boundaries exact; the ABI converts to microseconds.
    """
    require(isinstance(profile, LegacyProfile), 'Explicit legacy scale profile required')
    tx_ns = _ns(seq.rf_raster_time, 'RF raster')
    gr_ns = _ns(seq.grad_raster_time, 'gradient raster')
    require(tx_ns == 1000 and gr_ns == 10000,
            'Initial legacy ABI profile requires 1 us RF and 10 us gradient rasters')
    warm = _ns(profile.tx_warmup_us*1e-6, 'TX warmup')
    # Explicit common prelude; all RF, gradient and ADC event times retain
    # their exact relative Pulseq timing. Never modify the source file.
    origin = warm + 10000
    updates = {k: [(0, 0)] for k in CHANNELS}
    rf_rows, adc_rows, tx_intervals, rx_intervals = [], [], [], []
    cursor = 0
    update_count = len(CHANNELS)

    def add(key, times, vals):
        nonlocal update_count
        require(len(times) == len(vals), 'Mismatched hardware update lengths')
        update_count += len(times)
        require(update_count <= MAX_UPDATES, 'Candidate exceeds offline update budget')
        updates[key].extend(zip(times, vals))

    for block_id in seq.block_events:
        b = seq.get_block(block_id)
        duration = _ns(seq.block_durations[block_id], 'block duration')
        require(duration > 0, f'Zero duration block {block_id}')
        require(getattr(b, 'soft_delay', None) is None and not getattr(b, 'trigger', None),
                f'Unresolved delay or trigger in block {block_id}')
        base = origin + cursor
        rf = b.rf
        if rf is not None:
            require(float(rf.freq_ppm) == float(rf.phase_ppm) == 0, 'RF ppm offsets not enabled')
            delay = _ns(rf.delay, 'RF delay')
            length = _ns(rf.shape_dur, 'RF shape duration')
            require(length > 0 and length % tx_ns == 0 and delay+length <= duration,
                    'RF event/raster exceeds block')
            n = length//tx_ns
            require(n <= MAX_UPDATES, 'RF event too large')
            sig = np.asarray(rf.signal, dtype=np.complex128)
            t = np.asarray(rf.t, dtype=float)
            require(sig.ndim == 1 and sig.shape == t.shape and np.all(np.isfinite(sig))
                    and np.all(np.isfinite(t)), 'Invalid RF envelope')
            centres = (np.arange(n, dtype=float)+0.5)*tx_ns*1e-9
            if len(t) == 2 and np.allclose(t, [0, length*1e-9], rtol=0, atol=1e-12) and sig[0] == sig[1]:
                sig = np.full(n, sig[0], dtype=np.complex128)
            else:
                require(len(t) == n and np.allclose(t, centres, rtol=0, atol=1e-12),
                        'Nonuniform RF time shape not enabled')
            f, p = float(rf.freq_offset), float(rf.phase_offset)
            require(np.isfinite(f) and np.isfinite(p), 'Invalid RF offsets')
            # Nominal Pulseq positive TX phase, like legacy exp(+i*phase).
            # Physical T510 LO/sign convention still needs its own audit.
            vals = sig*np.exp(1j*(p+2*np.pi*f*centres))/profile.rf_max_hz
            require(np.all(np.isfinite(vals)) and np.max(np.abs(vals)) <= 1.0,
                    'RF exceeds legacy amplitude scale')
            start, end = base+delay, base+delay+length
            add('tx0', start+np.arange(n+1,dtype=np.int64)*tx_ns, np.r_[vals, 0j])
            tx_intervals.append((start-warm, end))
            rf_rows.append(dict(block_id=int(block_id), start_ns=cursor+delay,
                                duration_ns=length, frequency_hz=f, phase_rad=p))
        for axis, key, scale in zip(('gx','gy','gz'), GRAD_CHANNELS, profile.grad_max_hz_m):
            g = getattr(b, axis)
            if g is None:
                continue
            require(g.type == 'trap', f'Only trapezoid gradients enabled: block {block_id} {axis}')
            delay = _ns(g.delay, 'gradient delay')
            rise, flat, fall = (_ns(getattr(g,a), f'gradient {a}') for a in ('rise_time','flat_time','fall_time'))
            require(rise > 0 and fall > 0 and all(x%gr_ns == 0 for x in (rise,flat,fall))
                    and delay+rise+flat+fall <= duration, 'Gradient event/raster exceeds block')
            a = float(g.amplitude)/scale
            require(np.isfinite(a) and abs(a) <= 1, 'Gradient exceeds legacy amplitude scale')
            nr, nf = rise//gr_ns, fall//gr_ns
            require(nr+nf+1 <= MAX_UPDATES, 'Gradient event too large')
            start = base+delay
            # Same leading-edge rise/fall staircase as legacy _compile_grad_data.
            tr = start+np.arange(nr,dtype=np.int64)*gr_ns
            tf = start+rise+flat+np.arange(nf,dtype=np.int64)*gr_ns
            vr = a*np.arange(1,nr+1,dtype=float)/nr
            vf = a*np.arange(nf-1,-1,-1,dtype=float)/nf
            add(key, np.r_[tr,tf,start+rise+flat+fall], np.r_[vr,vf,0.])
        adc = b.adc
        if adc is not None:
            require(float(adc.freq_ppm) == float(adc.phase_ppm) == 0
                    and (adc.phase_modulation is None or np.size(adc.phase_modulation) == 0),
                    'ADC ppm or phase modulation shape not enabled')
            delay, dwell = _ns(adc.delay, 'ADC delay'), _ns(adc.dwell, 'ADC dwell')
            n = int(adc.num_samples)
            require(n == adc.num_samples and n > 0 and dwell > 0 and delay+n*dwell <= duration,
                    'Invalid ADC timing/sample count')
            f,p = float(adc.freq_offset),float(adc.phase_offset)
            require(np.isfinite(f) and np.isfinite(p), 'Invalid ADC offsets')
            rx_intervals.append((base+delay,base+delay+n*dwell))
            adc_rows.append((int(block_id),n,cursor+delay,dwell,f,p))
        cursor += duration
    require(adc_rows, 'No ADC events')
    require(len({x[3] for x in adc_rows}) == 1, 'Legacy rx0 requires constant ADC dwell')
    require(all(b[0]>a[1] for a,b in zip(rx_intervals,rx_intervals[1:])),
            'ADC events must have separate non-touching gates')
    # A continuous TX gate is allowed for adjacent RF preparations, but a
    # gate may never overlap an ADC interval in this initial profile.
    merged=[]
    for start,end in sorted(tx_intervals):
        require(start >= 0 and end>start, 'Invalid TX gate')
        if merged and start <= merged[-1][1]:
            merged[-1]=(merged[-1][0],max(end,merged[-1][1]))
        else:
            merged.append((start,end))
    i=j=0
    while i<len(merged) and j<len(rx_intervals):
        a,b=merged[i],rx_intervals[j]
        if a[1]<=b[0]: i+=1
        elif b[1]<=a[0]: j+=1
        else: raise BridgeError('TX warmup/RF gate overlaps ADC')
    for key,intervals in (('tx_gate',merged),('rx0_en',rx_intervals)):
        for start,end in intervals:
            add(key,[start,end],[1,0])
    # Stable last-write semantics, like the original compiler. Keep the
    # terminal all-zero point even if the value is already zero.
    finish = origin+cursor
    fd={}
    for key, pairs in updates.items():
        last={int(t):v for t,v in pairs}
        require(all(0<=t<=finish for t in last), 'Update outside nominal timeline')
        last[finish]=0
        times=np.array(sorted(last),dtype=np.int64)
        vals=np.asarray([last[t] for t in times],dtype=np.complex128 if key=='tx0' else float)
        require(np.all(np.isfinite(vals)), 'Nonfinite hardware update')
        keep=np.r_[True,vals[1:]!=vals[:-1]]
        keep[-1]=True
        fd[key]=(times[keep].astype(float)/1000,vals[keep])
    ids,counts,delays,dwells,freqs,phases=zip(*adc_rows)
    return NominalProgram(fd,np.array(ids,dtype=np.int64),np.array(counts,dtype=np.int64),
                          np.array(delays,dtype=np.int64),np.array(dwells,dtype=np.int64),
                          np.array(freqs,dtype=float),np.array(phases,dtype=float),
                          tuple(rf_rows),cursor,origin,profile)


def unpack_legacy_rx0(rxd, counts):
    """Validate the legacy Experiment.run() raw rx0 array, preserve complex IQ.

    No phase/frequency correction, no inferred channel order and no MRD
    publication. Result axes match AcquisitionData [readout,channel,sample].
    """
    c=np.asarray(counts)
    require(c.ndim==1 and c.size>0 and c.dtype.kind in 'iu' and np.all(c>0)
            and np.all(c==c[0]), 'Expected equal positive integral ADC counts')
    require(isinstance(rxd,dict) and 'rx0' in rxd, 'Missing legacy rx0')
    raw=np.asarray(rxd['rx0'])
    require(raw.ndim==1 and raw.dtype.kind=='c' and raw.size==sum(map(int,c))
            and np.all(np.isfinite(raw)), 'Legacy rx0 complex sample count/data mismatch')
    return raw.reshape(len(c),1,int(c[0])).copy()


def compile_snapshot(folder, profile):
    """Read exact signed snapshot using the project's official reader and ADC audit."""
    from sequence_backend.snapshot import read_snapshot
    from sequence_backend.registry import RASTERS, official_pypulseq, preflight, read_bytes
    from sequence_backend.adc_events import load_adc_events
    folder=Path(folder)
    snapshot=read_snapshot(folder)
    path=folder/'execution.seq'
    data=read_bytes(path)
    digest=hashlib.sha256(data).hexdigest()
    require(digest==snapshot['execution_sha256'], 'Execution identity mismatch')
    version,rasters=preflight(data)
    require(version==(1,5,0), 'Expected materialized Pulseq 1.5.0')
    pp=official_pypulseq()
    seq=pp.Sequence(pp.Opts(**{RASTERS[k]:v for k,v in rasters.items()},
                            rf_dead_time=0,rf_ringdown_time=0,adc_dead_time=0),use_block_cache=False)
    seq.read(str(path),detect_rf_use=False,remove_duplicates=False)
    ok,errors=seq.check_timing()
    require(ok, f'Pulseq timing failed: {errors[:5]}')
    program=compile_nominal(seq,profile)
    events=load_adc_events(path,snapshot)
    np.testing.assert_array_equal(program.adc_block_ids,events.block_ids)
    np.testing.assert_array_equal(program.adc_counts,events.counts)
    np.testing.assert_allclose(program.adc_dwell_ns*1e-9,events.dwell_s,rtol=0,atol=1e-12)
    np.testing.assert_array_equal(program.adc_frequency_hz,events.frequency_hz)
    np.testing.assert_array_equal(program.adc_phase_rad,events.phase_rad)
    centres=np.concatenate([(s+(np.arange(n)+0.5)*d)*1e-9 for s,n,d in
                            zip(program.adc_delay_ns,program.adc_counts,program.adc_dwell_ns)])
    np.testing.assert_allclose(centres,events.sample_times_s,rtol=0,atol=1e-9)
    require(abs(program.duration_ns*1e-9-events.duration_s)<=1e-9,'Duration mismatch')
    require(hashlib.sha256(read_bytes(path)).hexdigest()==digest and read_snapshot(folder)==snapshot,
            'Snapshot changed during offline compilation')
    return program,events,snapshot


def export_snapshot(folder,profile,output):
    program,events,snapshot=compile_snapshot(folder,profile)
    output=Path(output).absolute()
    require(output.parent.is_dir() and not output.exists() and not output.is_symlink(),
            'Choose a new output directory outside the task snapshot')
    source=Path(folder).resolve()
    require(not output.resolve().is_relative_to(source),'Do not modify the source snapshot')
    report=program.report()
    report.update(execution_sha256=snapshot['execution_sha256'],template_id=snapshot['template_id'],
                  protocol_id=snapshot['protocol_id'],adc_block_ids=program.adc_block_ids.tolist(),
                  adc_counts=program.adc_counts.tolist(),adc_frequency_hz=program.adc_frequency_hz.tolist(),
                  adc_phase_rad=program.adc_phase_rad.tolist())
    channels={}
    for key,(t,v) in program.flodict.items():
        channels[key+'_time_us']=t
        channels[key+'_value']=v
    with tempfile.TemporaryDirectory(prefix='.marcos-nominal-',dir=output.parent) as tmp:
        p=Path(tmp)/'candidate'; p.mkdir()
        np.savez(p/'nominal_flodict.npz',**channels)
        np.savez(p/'nominal_adc.npz',block_ids=events.block_ids,counts=events.counts,dwell_s=events.dwell_s,
                 frequency_hz=events.frequency_hz,phase_rad=events.phase_rad,
                 sample_times_s=events.sample_times_s,trajectory_cycles_m=events.trajectory_cycles_m,
                 **{'label_'+k:v for k,v in events.labels.items()})
        report['files_sha256']={x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in p.iterdir()}
        (p/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        require(not output.exists() and not output.is_symlink(),'Output already exists')
        p.rename(output)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot',required=True,type=Path,help='GUI task seq/ directory, not template.seq')
    parser.add_argument('--config',required=True,type=Path,help='Existing config_acq.json')
    parser.add_argument('--output',required=True,type=Path,help='New offline output directory')
    args=parser.parse_args()
    report=export_snapshot(args.snapshot,LegacyProfile.from_legacy_json(args.config),args.output)
    print(json.dumps({k:report[k] for k in ('status','hardware_ready','execution_sha256','readout_number',
                    'readouts','requested_rx_t_us','legacy_clock_rounded_rx_t_us','legacy_clock_dwell_error_ns',
                    'hardware_channel_updates','blockers')},indent=2))


if __name__=='__main__':
    main()
