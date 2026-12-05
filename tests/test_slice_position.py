"""Orthogonal RF carrier translation; no mutation of templates or scan snapshots."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from common.koma_preview import SharedWaterPreviewOptions, check_preview_request
from sequence_backend.registry import ImportRejected
from sequence_backend.slice_position import (signed_axis, shifted_rf_offsets, wrap_phase,
    derive_slice_template, CENTER_PHASE_ATOL_RAD, _phase_error, _frequency_rounding_bound)


@pytest.mark.parametrize('axis', ['x','y','z'])
@pytest.mark.parametrize('polarity', [-1,1])
def test_rf_shift_preserves_center_phase(axis, polarity):
    n, target = signed_axis(axis, 7.25)
    g = polarity*231457. * n
    old_frequency = -float(g@n)*.0037
    old_phase = 1.234567
    center = .00135
    f,p = shifted_rf_offsets(old_frequency,old_phase,center,g,n,target)
    assert f == pytest.approx(float(g@n)*target, rel=0, abs=1e-10)
    assert -np.pi <= p < np.pi
    assert abs(wrap_phase(p-old_phase+2*np.pi*(f-old_frequency)*center)) < 1e-12
    assert abs(np.exp(1j*(p+2*np.pi*f*center))
               - np.exp(1j*(old_phase+2*np.pi*old_frequency*center))) < 1e-12


@pytest.mark.parametrize('axis,offset', [('x',21),('y',19),('z',17),('z',float('nan')),
                                          ('z',True),('z','4'),('oblique',0)])
def test_invalid_target(axis,offset):
    with pytest.raises(ImportRejected):
        signed_axis(axis,offset)


@pytest.mark.parametrize('bad', ['gradient','normal','center','frequency'])
def test_reject_invalid_rf(bad):
    f,p,c,g,n,d = 500.,.2,.001,np.array([0.,0.,200000.]),np.array([0.,0.,1.]),.005
    if bad == 'gradient': g = np.array([200000.,0.,0.])
    if bad == 'normal': n = np.array([0.,0.,-1.])
    if bad == 'center': c = 0.
    if bad == 'frequency': f = float('inf')
    with pytest.raises(ImportRejected):
        shifted_rf_offsets(f,p,c,g,n,d)


def test_serialized_phase_budget():
    before = SimpleNamespace(freq_offset=617.245,phase_offset=.512345,center=.001)
    f,p = shifted_rf_offsets(before.freq_offset,before.phase_offset,before.center,
                             [0.,0.,234567.],[0.,0.,1.],.007321)
    after = SimpleNamespace(freq_offset=float(format(f,'g')),phase_offset=float(format(p,'g')))
    assert abs(after.freq_offset-f) <= _frequency_rounding_bound(f)
    assert _phase_error(before,after) <= CENTER_PHASE_ATOL_RAD
    after.phase_offset += .01
    assert _phase_error(before,after) > CENTER_PHASE_ATOL_RAD


TARGETS = [('axial','z',-8.),('coronal','y',8.),('sagittal','x',8.)]


def make_derived(root,plane,axis,target):
    from test_koma_multiplane import write_template
    from sequence_backend.library import SequenceLibrary
    from sequence_backend.snapshot import prepare_snapshot
    source = root/'source.seq'
    write_template(source,plane)
    original = source.read_bytes()
    output = root/'derived'
    report = derive_slice_template(source,output,axis,target)
    assert source.read_bytes() == original
    assert json.loads((output/'derivation.json').read_text()) == report
    assert report['source_template_sha256'] == hashlib.sha256(original).hexdigest()
    assert report['derived_template_sha256'] == hashlib.sha256((output/'template.seq').read_bytes()).hexdigest()
    assert report['source_template_sha256'] != report['derived_template_sha256']
    assert report['target_offset_mm'] == target
    assert report['max_center_phase_error_rad'] <= CENTER_PHASE_ATOL_RAD
    assert report['hardware']=='not_checked' and not report['adc_phase_changed']
    # Test the normal import -> preset -> immutable execution -> queue gate,
    # including non-default TE/TR to prove Soft Delay still works.
    library = SequenceLibrary(root/'library')
    entry = library.import_template(output/'template.seq')
    old_entry = library.import_template(source)
    assert entry['id'] == report['derived_template_sha256']
    assert old_entry['id'] == report['source_template_sha256']
    assert entry['parameters'] == old_entry['parameters']
    assert entry['metadata'] == old_entry['metadata']
    defaults = {row['hint']: row['default_s'] for row in entry['parameters']}
    requested = dict(TE=defaults['TE']+100e-6, TR=defaults['TR']+1e-3)
    preset = library.save_protocol(entry['id'],'Shifted selective GRE',requested)
    folder = root/'snapshot'
    snapshot = prepare_snapshot(library,entry['id'],preset['id'],folder)
    assert snapshot['parameters_s'] == requested
    options = SharedWaterPreviewOptions(sampling='shared_water', threads=1,
                                       normal_axis=axis, offset_mm=target)
    geometry = check_preview_request(snapshot, folder/'execution.seq', options)
    assert geometry['status']=='passed_offline_rf_geometry'
    assert geometry['prescribed_plane_offset_m'] == pytest.approx(target*1e-3)
    # The source template and historical fixed execution remain immutable.
    assert library.template_path(old_entry['id']).read_bytes() == original
    with pytest.raises(ImportRejected,match='output|directory|Output'):
        derive_slice_template(source,output,axis,target)
    return source,folder,snapshot,geometry


@pytest.mark.parametrize('plane,axis,target',TARGETS)
def test_derived_template_import_and_materialize(tmp_path,plane,axis,target):
    make_derived(tmp_path,plane,axis,target)


@pytest.mark.parametrize('case',['nonselective','wrong_axis','same_position','unknown_definition'])
def test_reject_unsupported_source(tmp_path,case):
    from test_koma_multiplane import write_template
    from sequence_backend.slice_position import _read_sequence
    from sequence_backend.soft_delay import provider
    path = tmp_path/'source.seq'
    axis,target = 'z',-8.
    write_template(path,'axial')
    if case=='wrong_axis': axis='x'
    if case=='same_position': target=4.
    if case in ('nonselective','unknown_definition'):
        provider()
        seq = _read_sequence(path,template=True)
        if case=='nonselective':
            from sequence_backend.registry import official_pypulseq
            pp = official_pypulseq()
            # This fixture has a separate slice rephaser immediately after RF.
            # Remove both gradients without changing durations or ADC encoding.
            ids = [i for i in seq.block_events if seq.get_block(i).rf is not None]
            for i in ids:
                rf = seq.get_block(i).rf
                rf.freq_offset = 0.
                if hasattr(rf,'id'): delattr(rf,'id')
                seq.set_block(i,rf,pp.make_delay(float(seq.block_durations[i])))
                seq.set_block(i+1,pp.make_delay(float(seq.block_durations[i+1])))
        else:
            seq.set_definition('UnverifiedSlicePosition',.004)
        seq.write(str(path),create_signature=True,remove_duplicates=False)
    before=path.read_bytes()
    out=tmp_path/'rejected'
    with pytest.raises((ImportRejected,AssertionError,ValueError)):
        derive_slice_template(path,out,axis,target)
    assert not out.exists() and path.read_bytes()==before


def test_real_shifted_slice_profiles(tmp_path):
    if os.environ.get('MRI4ALL_TEST_KOMA')!='1':
        pytest.skip('Enable MRI4ALL_TEST_KOMA=1 to run actual Bloch profiles')
    from common.koma_preview import available_cpu_count
    from sequence_backend.slice_position import _read_sequence
    from sequence_backend.slice_geometry import rf_envelope
    from test_koma_slice_profile import validate_profile, check_phantom, PHANTOM_NAME
    output=tmp_path/'profiles'
    output.mkdir()
    fixtures=[]
    for plane,axis,target in TARGETS:
        root=tmp_path/plane
        root.mkdir()
        _,folder,snapshot,geometry=make_derived(root,plane,axis,target)
        execution=folder/'execution.seq'
        seq=_read_sequence(execution)
        row=geometry['excitations'][0]
        block=row['rf_block_id']
        envelope,dt=rf_envelope(seq.get_block(block).rf)
        fixtures.append((plane,execution,snapshot['execution_sha256'],block,
            float(seq.block_durations[block]),geometry['prescribed_normal'],target*1e-3,
            row['gradient_hz_m'],row['rf_frequency_hz'],envelope,dt))
    root=Path(__file__).resolve().parents[1]
    project=root/'simulation/koma'
    launcher=(os.environ.get('MRI4ALL_JULIA') or shutil.which('julia') or
              str(Path.home()/'.juliaup/bin/julia'))
    threads=min(4,available_cpu_count())
    command=[launcher,'+1.13.4','--startup-file=no',f'--threads={threads}',
             f'--project={project}',str(project/'check_slice_profile.jl'),str(output)]
    for _,path,sha,*_ in fixtures:
        command.extend((str(path),sha))
    log=tmp_path/'shifted_slice_profiles.log'
    try:
        with log.open('w') as stream:
            subprocess.run(command,cwd=root,env=dict(os.environ,JULIA_PKG_OFFLINE='true'),
                           stdout=stream,stderr=subprocess.STDOUT,timeout=900,check=True)
    except (OSError,subprocess.SubprocessError):
        print(log.read_text(errors='replace')[-10000:] if log.exists() else 'No Julia log')
        raise
    spins_path=output/'phantom_spins.tsv'
    spins=np.loadtxt(spins_path,ndmin=2)
    check_phantom(spins)
    phantom_hash=hashlib.sha256(spins_path.read_bytes()).hexdigest()
    for i,(plane,path,sha,b,duration,normal,offset,gradient,freq,envelope,dt) in enumerate(fixtures,1):
        assert hashlib.sha256(path.read_bytes()).hexdigest()==sha
        info=(output/f'profile_{i}.info').read_text().splitlines()
        assert len(info)==6 and info[0]==sha and int(info[1])==b and int(info[2])==threads
        assert float(info[3])==pytest.approx(duration,abs=1e-9,rel=0)
        assert info[4:]==[PHANTOM_NAME,phantom_hash]
        state=np.loadtxt(output/f'profile_{i}.tsv',ndmin=2)
        result=validate_profile(spins,state,normal,offset,gradient,freq,envelope,dt,duration)
        print(f'{plane}: {result}')
    assert hashlib.sha256(spins_path.read_bytes()).hexdigest()==phantom_hash
    print('SHIFTED THREE BLOCH RF PROFILES PASSED')
