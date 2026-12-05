"""Phase 4.3b: verify ADC receiver execution, not infer MRD geometry.

Actual Bloch pairs use the production worker and identical signed sequence
waveforms/phantom. Only the serialized ADC phase/frequency events differ.
No test defines its expected result from Koma's compensation implementation.
"""
from copy import deepcopy
import hashlib
import os
from types import SimpleNamespace

import numpy as np
import pytest

from sequence_backend.adc_events import check_supported_adc_offsets
from sequence_backend.registry import ImportRejected


def test_supported_scalar_offsets():
    # Existing zero-offset events and new scalar offsets are supported.
    for frequency, phase in [(0., 0.), (1250., -.6), (-750., 1.2)]:
        adc = SimpleNamespace(freq_ppm=0., phase_ppm=0., phase_modulation=None,
                              freq_offset=frequency, phase_offset=phase)
        check_supported_adc_offsets(adc)
    check_supported_adc_offsets(SimpleNamespace(freq_ppm=0., phase_ppm=0.,
        phase_modulation=np.array([]), freq_offset=0., phase_offset=0.))


@pytest.mark.parametrize('change', [dict(freq_ppm=1.), dict(phase_ppm=1.),
    dict(phase_modulation=np.array([0., .1])), dict(freq_offset=np.inf),
    dict(phase_offset=np.nan)])
def test_reject_unsupported_adc_fields(change):
    fields = dict(freq_ppm=0., phase_ppm=0., phase_modulation=None,
                  freq_offset=0., phase_offset=0.)
    fields.update(change)
    with pytest.raises(ImportRejected):
        check_supported_adc_offsets(SimpleNamespace(**fields))


def receiver_ramp(events):
    """Independent reference from final parsed file: ADC onset, dwell centres."""
    return np.concatenate([np.exp(-1j*(p + 2*np.pi*f*(np.arange(n)+.5)*d))
        for n,d,f,p in zip(events.counts, events.dwell_s, events.frequency_hz,
                           events.phase_rad)])


def nrmse(actual, expected):
    return float(np.linalg.norm(actual-expected)/np.linalg.norm(expected))


def materialized(root, template, library, name):
    from sequence_backend.snapshot import prepare_snapshot
    from services.acq.pulseq_backend import load_execution
    entry = library.import_template(template)
    defaults = {row['hint']: row['default_s'] for row in entry['parameters']}
    requested = dict(TE=defaults['TE']+100e-6, TR=defaults['TR']+1e-3)
    preset = library.save_protocol(entry['id'], name, requested)
    folder = root/name
    snapshot = prepare_snapshot(library,entry['id'],preset['id'],folder)
    assert snapshot['parameters_s'] == requested
    path = folder/'execution.seq'
    return SimpleNamespace(path=path, snapshot=snapshot, plan=load_execution(path,snapshot))


def write_offset_template(source, target, frequency, phase):
    from sequence_backend.registry import official_pypulseq
    from sequence_backend.slice_position import _read_sequence
    pp = official_pypulseq()
    seq = _read_sequence(source, template=True)
    adc_ids = [i for i in seq.block_events if seq.get_block(i).adc is not None]
    assert len(adc_ids) == len(frequency) == len(phase)
    for i,f,p in zip(adc_ids,frequency,phase):
        block = seq.get_block(i)
        assert block.rf is None and block.soft_delay is None and not getattr(block,'trigger',None)
        adc = deepcopy(block.adc)
        if hasattr(adc,'id'):
            delattr(adc,'id')
        adc.freq_offset, adc.phase_offset = float(f), float(p)
        events = [adc] + [getattr(block,key) for key in ('gx','gy','gz')
                          if getattr(block,key) is not None]
        if block.label:
            events.extend(block.label.values())
        seq.set_block(i,*events,pp.make_delay(float(seq.block_durations[i])))
    assert seq.check_timing()[0]
    seq.write(str(target),create_signature=True,remove_duplicates=False)
    # Verify the actually written template rather than assuming writer precision.
    written = _read_sequence(target,template=True)
    rows = [written.get_block(i).adc for i in adc_ids]
    return np.array([a.freq_offset for a in rows]), np.array([a.phase_offset for a in rows])


@pytest.fixture(scope='module')
def executions(tmp_path_factory):
    from sequence_backend.library import SequenceLibrary
    from test_koma_multiplane import write_template
    root = tmp_path_factory.mktemp('adc_receiver')
    library = SequenceLibrary(root/'library')
    source = root/'source.seq'
    write_template(source,'axial')  # 16x16, 64 mm FOV, 40 us dwell, 100 us ADC delay
    original = source.read_bytes()
    base = materialized(root,source,library,'base')
    ev = base.plan['events']
    assert np.all(ev.frequency_hz == 0) and np.all(ev.phase_rad == 0)
    count = len(ev.block_ids)
    assert count == 16 and np.all(ev.counts == 16)
    # Mixed signs, phase-only, frequency-only, both and zero, independently of LIN order.
    mixed_f = np.resize([0., 750., -1125., 0.], count)
    mixed_p = np.resize([.37, 0., -.61, 0.], count)
    # FOV diagnostic: known +8 mm read / -4 mm phase displacement in scanner XY.
    # Fit the requested geometric phase at the first and last actual sample of
    # each straight readout. This is TEST FIXTURE generation only, not a new
    # production FOV compiler. The physical shift is checked at every sample.
    shift = np.array([.008,-.004,0.])
    k = ev.trajectory_cycles_m.reshape(count,16,3)
    cycles = k @ shift
    f = -(cycles[:,-1]-cycles[:,0])/(15*ev.dwell_s)
    p = -2*np.pi*(cycles[:,0]+f*ev.dwell_s/2)
    p = (p+np.pi)%(2*np.pi)-np.pi
    variants = {}
    for name,freq,phase in [('mixed',mixed_f,mixed_p),('fov',f,p)]:
        template = root/f'{name}.seq'
        written = write_offset_template(source,template,freq,phase)
        item = materialized(root,template,library,name)
        item.written = written
        variants[name] = item
    assert source.read_bytes() == original
    return SimpleNamespace(root=root,base=base,variants=variants,shift=shift)


@pytest.mark.parametrize('kind',['mixed','fov'])
def test_offsets_survive_soft_delay_and_physics(executions,kind):
    base = executions.base.plan['events']
    item = executions.variants[kind]
    ev = item.plan['events']
    assert ev.execution_sha256 == hashlib.sha256(item.path.read_bytes()).hexdigest()
    assert ev.execution_sha256 != base.execution_sha256
    np.testing.assert_array_equal(ev.frequency_hz,item.written[0])
    np.testing.assert_array_equal(ev.phase_rad,item.written[1])
    for key in ('block_ids','counts','rf_block_ids','dwell_s'):
        np.testing.assert_array_equal(getattr(ev,key),getattr(base,key))
    for key in ('sample_times_s','excitation_times_s','trajectory_cycles_m'):
        np.testing.assert_allclose(getattr(ev,key),getattr(base,key),rtol=0,atol=1e-9)
    assert ev.labels.keys() == base.labels.keys()
    for key in ev.labels:
        np.testing.assert_array_equal(ev.labels[key],base.labels[key])
    assert item.snapshot['validation']['metadata'] == executions.base.snapshot['validation']['metadata']
    # Reuse the production event checker on the fixed files: every other RF,
    # gradient, ADC, label and block timing field must remain unchanged.
    from sequence_backend.slice_position import _read_sequence
    from sequence_backend.soft_delay import check_events
    before_seq = _read_sequence(executions.base.path)
    after_seq = _read_sequence(item.path)
    before = {}
    for i in before_seq.block_events:
        a, b = before_seq.get_block(i), after_seq.get_block(i)
        a = deepcopy(a)
        if a.adc is not None:
            a.adc.freq_offset = b.adc.freq_offset
            a.adc.phase_offset = b.adc.phase_offset
        before[i] = a
    check_events(SimpleNamespace(block_events=before_seq.block_events,
                                 get_block=before.__getitem__), after_seq)
    np.testing.assert_allclose(list(before_seq.block_durations.values()),
                               list(after_seq.block_durations.values()),rtol=0,atol=1e-12)
    if kind == 'fov':
        expected = np.exp(2j*np.pi*(base.trajectory_cycles_m @ executions.shift))
        np.testing.assert_allclose(receiver_ramp(ev),expected,rtol=0,atol=3e-5)


def test_nonzero_frequency_does_not_publish_unverified_mrd(executions, tmp_path, monkeypatch):
    from services.acq import pulseq_backend as backend
    item = executions.variants['fov']
    raw = tmp_path/'rawdata'
    raw.mkdir()
    def unexpected(*args,**kwargs):
        pytest.fail('Unverified image centre reached the Koma worker')
    monkeypatch.setattr(backend,'run_koma',unexpected)
    with pytest.raises(ImportRejected,match='ADC frequency offsets.*MRD'):
        backend.acquire(item.path.parent,raw,threads=1,slice_prescription=((0.,0.,1.),.004))
    assert not list(raw.iterdir())


def test_shared_queue_retains_geometry_gate(executions):
    from common.koma_preview import SharedWaterPreviewOptions, check_preview_request
    item = executions.variants['fov']
    options = SharedWaterPreviewOptions(sampling='shared_water', threads=1,
                                      normal_axis='z',offset_mm=4.)
    with pytest.raises(ImportRejected,match='ADC frequency offset'):
        check_preview_request(item.snapshot,item.path,options)


def run_worker(executions,item,name):
    from common.koma_preview import available_cpu_count
    from services.acq.pulseq_backend import run_koma, compare_interpreters
    output = executions.root/f'worker_{name}'
    output.mkdir()
    before = item.path.read_bytes()
    info = run_koma(item.path,output,item.snapshot['execution_sha256'],
                    threads=min(4,available_cpu_count()),sampling='shared_water')
    samples = np.loadtxt(output/'adc_samples.tsv',ndmin=2)
    adc = np.loadtxt(output/'adc_events.tsv',ndmin=2)
    rf = np.loadtxt(output/'rf_centers.tsv',ndmin=2)
    compare_interpreters(item.plan,samples,adc,rf,info['duration_s'])
    assert item.path.read_bytes() == before
    signal = samples[:,4]+1j*samples[:,5]
    phantom_hash = hashlib.sha256((output/'phantom_spins.tsv').read_bytes()).hexdigest()
    return SimpleNamespace(samples=samples,signal=signal,phantom_hash=phantom_hash,output=output)


@pytest.fixture(scope='module')
def baseline_bloch(executions):
    if os.environ.get('MRI4ALL_TEST_KOMA') != '1':
        pytest.skip('Enable MRI4ALL_TEST_KOMA=1 to run actual Bloch receiver pairs')
    return run_worker(executions,executions.base,'base')


@pytest.mark.parametrize('kind',['mixed','fov'])
def test_real_adc_receiver(executions,baseline_bloch,kind):
    item = executions.variants[kind]
    got = run_worker(executions,item,kind)
    base = baseline_bloch
    assert got.phantom_hash == base.phantom_hash
    np.testing.assert_allclose(got.samples[:,:4],base.samples[:,:4],rtol=0,atol=1e-9)
    events = item.plan['events']
    ramp = receiver_ramp(events)
    expected = base.signal*ramp
    error = nrmse(got.signal,expected)
    # Native constant phase is ComplexF32; keep a strict tolerance relative to
    # signal peak, and do not rescale, rotate, conjugate, or fit observed data.
    assert error < 2e-6, error
    np.testing.assert_allclose(got.signal,expected,rtol=0,
                               atol=2e-6*np.max(np.abs(base.signal)))
    # A regression with the PR's block-relative time, first-sample-zero time,
    # missing frequency term, or duplicate frequency correction must be visible.
    delay = 100e-6  # known nonzero delay of write_template fixture
    phase_only = np.repeat(np.exp(-1j*events.phase_rad),events.counts)
    freq = np.repeat(events.frequency_hz,events.counts)
    dwell = np.repeat(events.dwell_s,events.counts)
    wrong = {'block_start':ramp*np.exp(-2j*np.pi*freq*delay),
             'first_sample':ramp*np.exp(1j*np.pi*freq*dwell),
             'missing_frequency':phase_only,
             'duplicate_frequency':ramp*ramp/phase_only}
    for name,bad in wrong.items():
        assert nrmse(base.signal*bad,expected)>1e-3, name
    if kind == 'mixed':
        # Also prove constant phase is neither omitted nor applied twice.
        for bad in (ramp/phase_only,ramp*phase_only):
            assert nrmse(base.signal*bad,expected)>1e-3
    else:
        geometry_expected = base.signal*np.exp(2j*np.pi*(base.samples[:,1:4] @ executions.shift))
        assert nrmse(got.signal,geometry_expected) < 3e-5
        # No additional geometric phase is applied to observed data. Evaluate
        # an independent Fourier adjoint of the two received signals.
        from test_koma_multiplane import fourier_matrix
        traj = base.samples[:,1:4]*np.array([.064,.064,.01])
        adj = fourier_matrix(traj).conj().T
        assert nrmse(adj@got.signal,adj@geometry_expected)<3e-5
    print(f'{kind}: receiver complex NRMSE={error:.3g}; phantom={got.phantom_hash}')
    print('KOMA ADC RECEIVER LOG:', got.output/'koma.log')
