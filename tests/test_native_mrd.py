"""C3.2 cached ADC conversion: no Julia process or actual MRI hardware."""
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from common.acquisition_data import validate_acquisition
from sequence_backend.registry import ImportRejected
from services.acq import native_mrd as adapter, mrd, pulseq_backend as backend


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


@pytest.fixture
def cached(tmp_path, monkeypatch):
    """Analytic grid only; use real converter/Writer without Bloch simulation."""
    n, nx = 128, 256
    bundle_dir = tmp_path / 'bundle'; bundle_dir.mkdir()
    raw_dir = tmp_path / 'raw'; raw_dir.mkdir()
    execution = bundle_dir / 'execution.seq'
    execution.write_text('[DEFINITIONS]\nFOV 0.22 0.22 0.005\nMatrix 128 128 1\n'
                         'SlicePositions 0\nSliceThickness 0.005\nTE 0.008\nTR 0.251\n'
                         'kSpaceCenterLine 64\nkSpaceCenterSample 128\n[BLOCKS]\n')
    execution_sha = _sha(execution)
    params = dict(n_x=128, n_y=128, n_slices=1, readout_oversampling=2., ry=1,
                  partial_fourier_x=1., partial_fourier_y=1., fov_x=.22, fov_y=.22,
                  slice_thickness=.005, te=.008, tr=.251)
    bundle = dict(bundle_id='b'*64, parameter_values=params)
    # Native ordering is not necessarily sorted LIN. The first 24 are ACS.
    lin = np.r_[np.arange(52, 76), np.arange(52), np.arange(76, 128)]
    ima = np.r_[np.ones(24, dtype=int), np.zeros(104, dtype=int)]
    labels = dict(LIN=lin, SLC=np.zeros(n, dtype=int), SEG=1-ima,
                  IMA=ima, ONCE=np.zeros(n, dtype=int))
    k = np.zeros((n, nx, 3), dtype=float)
    k[:, :, 0] = (np.arange(nx) - (nx-1)/2) / .44
    k[:, :, 1] = -(lin[:, None]-64) / .22  # infer signed Y; don't reorder
    times = (np.arange(n)[:, None]+25)*.251+.007 + np.arange(nx)*4e-6
    signal = np.arange(n*nx, dtype=float).reshape(n,nx)/100 + 1j
    adc = np.column_stack((6*np.arange(n)+154, np.full(n,nx), np.full(n,4e-6),
                           np.zeros(n), np.zeros(n), lin))
    rf = np.column_stack((6*np.arange(153)+1, np.arange(153)*.251))
    reference = dict(source=execution, execution_sha256=execution_sha, duration_s=38.403,
                     timing={'TE':.008, 'TR':.251}, t=times.ravel(), k=k.reshape(-1,3),
                     adc=adc, rf=rf, labels=labels)
    monkeypatch.setattr(adapter, 'read_native_bundle', lambda _: deepcopy(bundle))
    monkeypatch.setattr(adapter, 'load_reference', lambda *args: reference)
    def no_julia(*args, **kwargs):
        pytest.fail('C3.2 must not launch Julia')
    monkeypatch.setattr(backend, 'run_koma', no_julia)
    np.savetxt(raw_dir/'adc_samples.tsv', np.column_stack((times.ravel(), k.reshape(-1,3),
                                                           signal.real.ravel(), signal.imag.ravel())))
    np.savetxt(raw_dir/'adc_events.tsv', adc)
    np.savetxt(raw_dir/'rf_centers.tsv', rf)
    np.savetxt(raw_dir/'adc_slices.tsv', np.column_stack((adc[:,0], labels['SLC'])))
    # Spin table is bound by the C3.1 manifest; C3.2 does not simulate spins.
    (raw_dir/'phantom_spins.tsv').write_text('Synthetic fixture only\n')
    (raw_dir/'koma.log').write_text('Synthetic fixture, no worker launch\n')
    (raw_dir/'koma_info.txt').write_text(execution_sha+'\n26\n1\n38.403\n'+backend.KOMA_PHANTOM_MODEL+'\n')
    np.save(raw_dir/'raw.npy', signal, allow_pickle=False)
    np.save(raw_dir/'trajectory.npy', k, allow_pickle=False)
    np.save(raw_dir/'sample_times.npy', times, allow_pickle=False)
    _json(raw_dir/'reference_labels.json', dict(source='pypulseqpp_execution_adc_evolution',
        koma_cross_checked=['LIN','SLC'], labels={key: v.tolist() for key,v in labels.items()}))
    report = dict(schema_version=1, profile=adapter.RAW_PROFILE, status='acquired_raw_only',
                  bundle_id=bundle['bundle_id'], execution_sha256=execution_sha,
                  backend='KomaMRI 0.15.0 / Julia 1.13.4 CPU',
                  options=dict(sampling='lattice',threads=1,timeout_s=900), duration_s=38.403,
                  measured_timing_s=reference['timing'], rf_excitations=153, dummy_excitations=25,
                  adc_readouts=128, samples_per_readout=256, total_adc_samples=32768,
                  raw_shape=[128,256], raw_dtype='complex128', signal_max_abs=float(np.max(np.abs(signal))),
                  trajectory_units='cycles/m, scanner XYZ', sample_time_units='seconds',
                  phantom=dict(spin_count=26), phantom_model=backend.KOMA_PHANTOM_MODEL,
                  reconstruction='not_checked', hardware='not_checked', verified_labels=['LIN','SLC'],
                  files={p.name:_sha(p) for p in raw_dir.iterdir()})
    _json(raw_dir/'acquisition.json', report)
    return bundle_dir, raw_dir, tmp_path/'mrd', reference, bundle, report


def test_cached_encoding_and_segments(cached):
    source, raw, _, reference, _, _ = cached
    _, _, _, ctx, acq, labels, errors = adapter.load_cached_acquisition(source,raw)
    metadata = ctx['validation']['metadata']
    assert metadata['encoded_matrix'] == [256,128,1]
    assert metadata['recon_matrix'] == [128,128,1]
    assert metadata['encoded_fov_m'] == [.44,.22,.005]
    assert metadata['recon_fov_m'] == [.22,.22,.005]
    assert metadata['center_sample'] == 128
    assert ctx['validation']['grid']['readout_center_convention'] == 'symmetric_center'
    np.testing.assert_array_equal(acq.logical_to_scanner, np.diag([1.,-1.,-1.]))
    np.testing.assert_array_equal(acq.signal[:,0,:], np.load(raw/'raw.npy'))
    rows = mrd.prepare_mrd_groups(((ctx,acq),))
    assert len(rows)==1 and rows[0]['data'].shape==(128,1,256)
    np.testing.assert_array_equal(rows[0]['seg'], reference['labels']['SEG'])
    np.testing.assert_array_equal(rows[0]['ima'], reference['labels']['IMA'])
    np.testing.assert_array_equal(rows[0]['lin'], reference['labels']['LIN'])
    assert max(errors.values()) < 1e-8
    legacy=deepcopy(ctx); legacy['validation'].pop('native_mrd_profile')
    with pytest.raises(ImportRejected, match='Unsupported active ADC label SEG'):
        validate_acquisition(acq,legacy)
    legacy_labels={key: v for key,v in acq.labels.items() if key != 'SEG'}
    assert 'seg' not in mrd.prepare_mrd_groups(((legacy,replace(acq,labels=legacy_labels)),))[0]


@pytest.mark.parametrize('bad', ['hash','signal','labels','bundle','metadata','grid','segment'])
def test_cache_rejects_invalid_input(cached,bad):
    source, raw, output, ref, bundle, report = cached
    if bad == 'hash':
        (raw/'koma.log').write_text('changed')
    elif bad == 'signal':
        path=raw/'raw.npy'; a=np.load(path); a[0,0]+=1; np.save(path,a)
        report['files'][path.name]=_sha(path)
    elif bad == 'labels':
        path=raw/'reference_labels.json'; a=json.loads(path.read_text()); a['labels']['SEG'][0]=1
        _json(path,a); report['files'][path.name]=_sha(path)
    elif bad == 'bundle':
        report['bundle_id']='c'*64
    elif bad == 'metadata':
        bundle['parameter_values']['fov_x']=.21
    elif bad == 'grid':
        # Even with matching report and independent reference, non-Cartesian
        # ADC coordinates must not be coerced into a Cartesian MRD.
        path=raw/'adc_samples.tsv'; a=np.loadtxt(path); a[0,1]+=.1; np.savetxt(path,a)
        ref['k'][0,0]+=.1
        np.save(raw/'trajectory.npy',a[:,1:4].reshape(128,256,3))
        for name in ('adc_samples.tsv','trajectory.npy'): report['files'][name]=_sha(raw/name)
    elif bad == 'segment':
        ref['labels']['SEG'][0]=2
        path=raw/'reference_labels.json'; a=json.loads(path.read_text()); a['labels']['SEG'][0]=2
        _json(path,a); report['files'][path.name]=_sha(path)
    _json(raw/'acquisition.json',report)
    with pytest.raises((ImportRejected, AssertionError, ValueError)):
        adapter.prepare_native_mrd(source,raw,output)
    assert not output.exists()


def test_failed_writer_does_not_publish(cached,monkeypatch):
    source, raw, output, _, _, _=cached
    def fail(path,*args):
        Path(path).write_bytes(b'incomplete')
        raise RuntimeError('writer failed')
    monkeypatch.setattr(adapter,'write_mrd',fail)
    with pytest.raises(RuntimeError,match='writer failed'):
        adapter.prepare_native_mrd(source,raw,output)
    assert not output.exists()


def test_cached_real_mrd_roundtrip(cached):
    # Actual ISMRMRD I/O in the locked VM; no PyPulseqPP/Julia simulation here.
    import ismrmrd
    source,raw,output,ref,_,report=cached
    result=adapter.prepare_native_mrd(source,raw,output)
    assert result['status']=='offline_native_mrd'
    assert result['simulation']=='reused_verified_cache'
    assert result['mrd']['native_labels_roundtrip']=='passed'
    assert result['mrd']['segment_counts']=={'0':24,'1':104}
    assert result['mrd']['sha256']==_sha(output/'acquisition.mrd')
    assert result['source_acquisition_sha256']==_sha(raw/'acquisition.json')
    assert result['labels_sha256']==_sha(raw/'reference_labels.json')
    assert {p.name for p in output.iterdir()}=={'acquisition.mrd','reference_labels.json','mrd_report.json'}
    with ismrmrd.Dataset(str(output/'acquisition.mrd'),'dataset',create_if_needed=False) as ds:
        header=ismrmrd.xsd.CreateFromDocument(ds.read_xml_header())
        assert ds.number_of_acquisitions()==128
        assert header.encoding[0].encodingLimits.segment.maximum==1
        for i in range(128):
            a=ds.read_acquisition(i)
            assert a.idx.segment==int(ref['labels']['SEG'][i])
            assert a.user_int[0]==int(ref['labels']['IMA'][i])
            assert a.idx.kspace_encode_step_1==int(ref['labels']['LIN'][i])
    with pytest.raises(ImportRejected,match='new MRD output'):
        adapter.prepare_native_mrd(source,raw,output)
    for name,digest in report['files'].items(): assert _sha(raw/name)==digest


def test_publish_and_detect_input_change(cached,monkeypatch):
    source,raw,output,_,_,report=cached
    def fake_writer(path,ctx,acq):
        rows=mrd.prepare_mrd_groups(((ctx,acq),))
        assert len(rows)==1 and rows[0]['data'].shape==(128,1,256)
        Path(path).write_bytes(b'fake writer result for publication test only')
        return dict(roundtrip='passed',native_labels_roundtrip='passed',sha256=_sha(path))
    monkeypatch.setattr(adapter,'write_mrd',fake_writer)
    before=_sha(raw/'acquisition.json')
    result=adapter.prepare_native_mrd(source,raw,output)
    assert result['source_acquisition_sha256']==before
    assert result==json.loads((output/'mrd_report.json').read_text())
    assert _sha(raw/'acquisition.json')==before
    for name,digest in report['files'].items(): assert _sha(raw/name)==digest
    def mutate(path,ctx,acq):
        result=fake_writer(path,ctx,acq)
        (raw/'koma.log').write_text('input changed during publication')
        return result
    monkeypatch.setattr(adapter,'write_mrd',mutate)
    other=output.with_name('mrd2')
    with pytest.raises(ImportRejected,match='hash mismatch'):
        adapter.prepare_native_mrd(source,raw,other)
    assert not other.exists()

# C3.3 Native GRE 2D offline MRpro reconstruction regressions.
from services.recon.native_gre2d import reconstruct_native_gre2d


@pytest.mark.parametrize('single_segment', [False, True])
def test_native_gre2d_mrpro_reconstruction(cached, tmp_path, single_segment):
    source, raw, mrd_dir, reference, _, raw_report = cached

    if single_segment:
        reference['labels']['SEG'][:] = 1
        reference['labels']['IMA'][:] = 0
        _json(raw/'reference_labels.json', dict(
            source='pypulseqpp_execution_adc_evolution',
            koma_cross_checked=['LIN', 'SLC'],
            labels={key: values.astype(int).tolist()
                    for key, values in reference['labels'].items()},
        ))
        raw_report['files']['reference_labels.json'] = _sha(raw/'reference_labels.json')
        _json(raw/'acquisition.json', raw_report)

    mrd_result = adapter.prepare_native_mrd(source, raw, mrd_dir)
    mrd_before = _sha(mrd_dir/'acquisition.mrd')
    output = tmp_path/'native-gre2d-recon'
    result = reconstruct_native_gre2d(source, raw, mrd_dir, output)

    assert result['status'] == 'reconstructed_offline_native_gre2d'
    assert result['simulation'] == 'reused_verified_cache'
    assert result['hardware'] == 'not_checked'
    assert result['acquisition'] == 'not_authorized'
    assert result['mrd_sha256'] == mrd_result['mrd']['sha256'] == mrd_before
    assert result['image_shape'] == [128, 128]
    assert result['lin_complete'] is True
    if single_segment:
        assert result['segment_counts'] == {'1': 128}
        assert result['ima_counts'] == {'0': 128}
    else:
        assert result['segment_counts'] == {'0': 24, '1': 104}
        assert result['ima_counts'] == {'0': 104, '1': 24}

    image = np.load(output/'image_complex.npy', allow_pickle=False)
    magnitude = np.load(output/'image_magnitude.npy', allow_pickle=False)
    assert image.shape == magnitude.shape == (128, 128)
    assert image.dtype.kind == 'c'
    assert np.isfinite(image).all() and np.isfinite(magnitude).all()
    assert magnitude.max() > 0
    report = json.loads((output/'reconstruction.json').read_text())
    assert report == result
    assert {path.name for path in output.iterdir()} == {
        'image_complex.npy', 'image_magnitude.npy', 'preview.png', 'reconstruction.json'
    }
    assert _sha(mrd_dir/'acquisition.mrd') == mrd_before


def test_native_gre2d_mrpro_rejects_changed_label_sidecar(cached):
    source, raw, mrd_dir, _, _, _ = cached
    adapter.prepare_native_mrd(source, raw, mrd_dir)
    path = mrd_dir/'reference_labels.json'
    record = json.loads(path.read_text())
    record['labels']['SEG'][0] = 1
    _json(path, record)
    output = mrd_dir.parent/'must-not-publish'
    with pytest.raises(ImportRejected, match='label sidecar'):
        reconstruct_native_gre2d(source, raw, mrd_dir, output)
    assert not output.exists()
