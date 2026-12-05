"""One signed Pulseq file, three physical Localizer groups; offline only."""
from copy import deepcopy
import hashlib
from types import SimpleNamespace

import numpy as np
import pytest

from sequence_backend.registry import ImportRejected
from sequence_backend import localizer as loc

NX, NY = 8, 4
MATRIX = [NX, NY, 1]
FOV = [.064,.064,.01]
LIN = np.array([2,0,3,1])


def labels():
    return {'SLC':np.repeat(np.arange(3),NY), 'LIN':np.tile(LIN,3), 'PAR':np.zeros(3*NY,dtype=int)}


def grid(frame):
    # Independent Cartesian grid; neither a production trajectory generator
    # nor a phase correction is used as the expected answer.
    k = np.column_stack((np.tile((np.arange(NX)-(NX-1)/2)/FOV[0],NY),
                         np.repeat((LIN-NY//2)/FOV[1],NX), np.zeros(NX*NY)))
    return k @ frame.T


def test_group_partition_preserves_chronology():
    counts=np.full(3*NY,NX); l=labels()
    saved={k:v.copy() for k,v in l.items()}
    groups=loc.partition_readouts(counts,l,MATRIX)
    assert [g.name for g in groups]==list(loc.PLANES)
    assert [(g.first_readout,g.readout_count,g.first_sample,g.sample_count) for g in groups] == [
        (i*NY,NY,i*NY*NX,NY*NX) for i in range(3)]
    for key in l: np.testing.assert_array_equal(l[key],saved[key])
    all_samples=np.arange(3*NY*NX)
    np.testing.assert_array_equal(np.concatenate([all_samples[g.samples] for g in groups]),all_samples)


@pytest.mark.parametrize('bad',['missing_slc','missing_lin','slc_order','slc_range','slc_interleave',
    'duplicate_lin','lin_range','fraction','nan','count','missing_readout','par','rev','ima','echo','3d','size'])
def test_invalid_partition(bad):
    counts=np.full(3*NY,NX); l=labels(); m=list(MATRIX)
    if bad=='missing_slc': l.pop('SLC')
    if bad=='missing_lin': l.pop('LIN')
    if bad=='slc_order': l['SLC']=2-l['SLC']
    if bad=='slc_range': l['SLC'][-1]=3
    if bad=='slc_interleave': l['SLC']=np.tile(np.arange(3),NY)
    if bad=='duplicate_lin': l['LIN'][NY+1]=l['LIN'][NY]
    if bad=='lin_range': l['LIN'][NY+1]=NY
    if bad=='fraction': l['LIN']=l['LIN'].astype(float); l['LIN'][0]=.5
    if bad=='nan': l['LIN']=l['LIN'].astype(float); l['LIN'][0]=np.nan
    if bad=='count': counts[0]-=1
    if bad=='missing_readout': counts=counts[:-1]
    if bad=='par': l['PAR'][0]=1
    if bad=='rev': l['REV']=np.ones(3*NY)
    if bad=='ima': l['IMA']=np.ones(3*NY)
    if bad=='echo': l['ECO']=np.ones(3*NY)
    if bad=='3d': m[2]=3
    if bad=='size': m[0]=257
    with pytest.raises(ImportRejected): loc.partition_readouts(counts,l,m)


@pytest.mark.parametrize('slc',range(3),ids=loc.PLANES)
def test_plane_grid_matches_actual_normal(slc):
    group=loc.partition_readouts([NX]*(3*NY),labels(),MATRIX)[slc]
    k=grid(loc.FRAMES[slc]); saved=k.copy()
    report,frame=loc.audit_plane_grid(k,[NX]*NY,{'LIN':LIN},MATRIX,FOV,group)
    assert report['status']=='passed_grid_only'
    np.testing.assert_array_equal(frame,loc.FRAMES[slc])
    np.testing.assert_array_equal(k,saved)
    wrong=grid(loc.FRAMES[(slc+1)%3])
    with pytest.raises(ImportRejected,match='normal'):
        loc.audit_plane_grid(wrong,[NX]*NY,{'LIN':LIN},MATRIX,FOV,group)


def test_plane_grid_reject_corruption():
    group=loc.partition_readouts([NX]*(3*NY),labels(),MATRIX)[1]
    k=grid(loc.FRAMES[1]); k[2,0]+=.5
    with pytest.raises(ImportRejected):
        loc.audit_plane_grid(k,[NX]*NY,{'LIN':LIN},MATRIX,FOV,group)


def fake_sequence():
    # Exercise chronological RF/ADC grouping with independently constructed
    # times and trajectory. No real MRI interpreter is claimed by this test.
    counts=3*NY; tr=.04; te=.006; dt=40e-6
    k=np.concatenate([grid(r) for r in loc.FRAMES]).T
    exc=np.arange(counts)*tr+.001
    t=(exc[:,None]+te+(np.arange(NX)-(NX-1)/2)*dt).ravel()
    blocks={}
    for i,(slc,lin) in enumerate(zip(labels()['SLC'],labels()['LIN'])):
        blocks[2*i+1]=SimpleNamespace(rf=SimpleNamespace(use='excitation'),adc=None,label=None,gx=None,gy=None,gz=None)
        blocks[2*i+2]=SimpleNamespace(rf=None,adc=SimpleNamespace(num_samples=NX,dwell=dt),
            label={0:SimpleNamespace(label='LIN',type='labelset',value=int(lin)),
                   1:SimpleNamespace(label='SLC',type='labelset',value=int(slc))},gx=None,gy=None,gz=None)
    seq=SimpleNamespace(definitions={loc.PROFILE_KEY:loc.PROFILE},block_events=blocks,get_block=blocks.__getitem__,
        evaluate_labels=lambda evolution='adc':labels(),calculate_kspace=lambda:(k,None,exc,np.array([]),t))
    return seq,blocks,exc,t


@pytest.mark.parametrize('label_container', ['dict', 'list'])
@pytest.mark.parametrize('count_type', [int, float], ids=['int_count', 'float_count'])
def test_timing_dispatch_preserves_full_physics(monkeypatch, label_container, count_type):
    from sequence_backend.soft_delay import measure_gre
    monkeypatch.setattr(loc,'_metadata',lambda seq:{'encoded_matrix':MATRIX})
    seq,blocks,exc,t=fake_sequence()
    if label_container == 'list':
        for block in blocks.values():
            block.label = list((block.label or {}).values())
    for block in blocks.values():
        if block.adc is not None:
            block.adc.num_samples = count_type(block.adc.num_samples)
    timing,physics=measure_gre(seq)
    # The reader objects themselves must remain unchanged by the audit.
    assert all(type(b.adc.num_samples) is count_type
               for b in blocks.values() if b.adc is not None)
    assert timing['TE']==pytest.approx(.006,abs=1e-9)
    assert timing['TR']==pytest.approx(.04,abs=1e-9)
    np.testing.assert_array_equal(physics[1],exc)
    np.testing.assert_array_equal(physics[3],t)
    assert physics[0].shape==(3,3*NY*NX)


@pytest.mark.parametrize('bad',['missing_init','rf_pair','dwell','te','tr','short_gap','profile'])
def test_timing_or_order_rejected(monkeypatch,bad):
    from sequence_backend.soft_delay import measure_gre
    monkeypatch.setattr(loc,'_metadata',lambda seq:{'encoded_matrix':MATRIX})
    seq,blocks,exc,t=fake_sequence()
    if bad=='missing_init': blocks[2].label.pop(1)
    if bad=='rf_pair': blocks[1].rf=None
    if bad=='dwell': blocks[2].adc.dwell*=2
    if bad=='te': t[NY*NX:2*NY*NX]+=.001
    if bad=='tr':
        exc[NY+1]+=.001; t[(NY+1)*NX:(NY+2)*NX]+=.001
    if bad=='short_gap': exc[NY:]-=.001; t[NY*NX:]-=.001
    if bad=='profile': seq.definitions[loc.PROFILE_KEY]='unverified'
    with pytest.raises(ImportRejected): measure_gre(seq)


def test_list_labels_still_require_explicit_initialization():
    seq,blocks,_,_=fake_sequence()
    for block in blocks.values():
        block.label = list((block.label or {}).values())
    # evaluate_labels still reports SLC=0 at the first ADC, but that
    # implicit default is not a substitute for an explicit LABELSET.
    blocks[2].label = [label for label in blocks[2].label if label.label != 'SLC']
    with pytest.raises(ImportRejected, match='explicit LIN/SLC initialization'):
        loc._layout(seq, {'encoded_matrix': MATRIX})


@pytest.mark.parametrize('bad_count', [
    pytest.param(NX + .5, id='fractional'),
    pytest.param(float('nan'), id='nan'),
    pytest.param(float('inf'), id='inf'),
    pytest.param(-1., id='negative'),
    pytest.param(0., id='zero'),
    pytest.param(float(NX + 1), id='wrong_integer'),
    pytest.param(str(NX), id='string'),
])
def test_invalid_adc_count_not_truncated(bad_count):
    seq,blocks,_,_=fake_sequence()
    for block in blocks.values():
        if block.adc is not None:
            block.adc.num_samples = float(block.adc.num_samples)
    blocks[2].adc.num_samples = bad_count
    with pytest.raises(ImportRejected, match='ADC (counts|sample count)'):
        loc._layout(seq, {'encoded_matrix': MATRIX})


@pytest.fixture(scope='module')
def compiled(tmp_path_factory):
    from test_koma_multiplane import write_template
    from sequence_backend.slice_position import derive_slice_template
    root=tmp_path_factory.mktemp('three_plane_localizer')
    raw=root/'offset_axial.seq'; write_template(raw,'axial')
    # Existing verified RF compiler supplies the centred axial source.
    centred=root/'centred'; derive_slice_template(raw,centred,'z',0.)
    source=centred/'template.seq'; old=source.read_bytes()
    out=root/'localizer'; result=loc.build_localizer(source,out)
    assert source.read_bytes()==old
    assert result['source_template_sha256']==hashlib.sha256(old).hexdigest()
    return root,source,out,result


def test_pulseq_localizer_roundtrip(compiled):
    root,source,out,result=compiled
    from sequence_backend.slice_position import _read_sequence, _soft_delay_rows
    from sequence_backend.adc_events import load_adc_events
    assert result['status']=='passed_localizer_offline'
    assert result['simulation']==result['hardware']=='not_checked'
    assert len(result['groups'])==3
    assert result['total_readouts']==48 and result['total_adc_samples']==768
    seq=_read_sequence(out/'localizer.seq',template=True)
    assert len(_soft_delay_rows(seq))==3*len(_soft_delay_rows(_read_sequence(source,template=True)))
    final=load_adc_events(out/'execution.seq',{'execution_sha256':result['execution_sha256']})
    np.testing.assert_array_equal(final.labels['SLC'],np.repeat(np.arange(3),16))
    for i,g in enumerate(result['groups']):
        np.testing.assert_array_equal(g['logical_to_scanner'],loc.FRAMES[i])
        assert g['center_scanner_m']==[0.,0.,0.]
        assert len(g['rf_geometry']['excitations'])==16
    assert loc.audit_localizer_execution(out/'execution.seq')['groups']==result['groups']
    assert result['reference_fov_mm']==[64.]*3


def test_pulseq_soft_delay_applies_to_all_planes(compiled):
    root,source,out,result=compiled
    te=result['physical_timing_s']['TE']; tr=result['physical_timing_s']['TR']
    requested={'TE':round(te+.0002,6),'TR':round(tr+.001,6)}
    target=root/'edited'
    edited=loc.materialize_localizer(out/'localizer.seq',target,requested)
    assert edited['execution_sha256']!=result['execution_sha256']
    assert edited['total_adc_samples']==result['total_adc_samples']
    for key in ('TE','TR'):
        assert edited['physical_timing_s'][key]==pytest.approx(requested[key],abs=1e-6,rel=0)
    for new,old in zip(edited['groups'],result['groups']):
        assert new['lin']==old['lin'] and new['logical_to_scanner']==old['logical_to_scanner']
    with pytest.raises(ImportRejected): loc.materialize_localizer(out/'localizer.seq',target,{})


def test_localizer_library_explicit_profile(compiled):
    from sequence_backend.library import SequenceLibrary
    root,_,out,_=compiled
    record=SequenceLibrary(root/'library').import_template(out/'localizer.seq')
    assert record['default_grid']['profile']==loc.PROFILE
    assert record['default_grid']['group_count']==3
    assert record['verification']['hardware']=='not_checked'


@pytest.mark.parametrize('bad',['slc','lin','rf','adc','declared_te','profile'])
def test_pulseq_invalid_execution(compiled,tmp_path,bad):
    from sequence_backend.slice_position import _read_sequence
    from sequence_backend.registry import official_pypulseq
    root,_,out,report=compiled
    pp=official_pypulseq(); seq=_read_sequence(out/'execution.seq')
    if bad=='declared_te': seq.set_definition('TE',report['physical_timing_s']['TE']+.001)
    elif bad=='profile': seq.set_definition(loc.PROFILE_KEY,'unverified')
    else:
        g=report['groups'][0]
        i=g['rf_block_ids'][0] if bad=='rf' else g['adc_block_ids'][0]
        b=seq.get_block(i)
        events=[deepcopy(e) for e in (b.rf,b.gx,b.gy,b.gz,b.adc) if e is not None]
        labels=[deepcopy(e) for e in (b.label or {}).values()]
        if bad=='slc':
            next(e for e in labels if e.label=='SLC').value=1
        if bad=='lin':
            next(e for e in labels if e.label=='LIN').value=int(g['lin'][1])
        if bad=='rf': next(e for e in events if e.type=='rf').freq_offset+=1000
        if bad=='adc': next(e for e in events if e.type=='adc').freq_offset+=1000
        for e in events+labels:
            if hasattr(e,'id'): delattr(e,'id')
        seq.set_block(i,*events,*labels,pp.make_delay(float(seq.block_durations[i])))
    target=tmp_path/'bad.seq'; seq.write(str(target),create_signature=True,remove_duplicates=False)
    with pytest.raises((ImportRejected,AssertionError)): loc.audit_localizer_execution(target)


def test_pulseq_reject_wrong_input_without_output(compiled,tmp_path):
    root,_,out,_=compiled
    target=tmp_path/'not_created'
    with pytest.raises(ImportRejected): loc.build_localizer(out/'localizer.seq',target)
    assert not target.exists()


def test_legacy_timing_route_unchanged(monkeypatch):
    from sequence_backend.soft_delay import measure_gre, _measure_single_plane_gre
    seq,_,_,_=fake_sequence()
    groups,views,_=loc._layout(seq,{'encoded_matrix':MATRIX})
    assert len(groups)==3
    for view in views:
        view.definitions={}
        expected,physics=_measure_single_plane_gre(view)
        observed,actual=measure_gre(view)
        assert observed==expected
        for a,b in zip(actual,physics): np.testing.assert_array_equal(a,b)
