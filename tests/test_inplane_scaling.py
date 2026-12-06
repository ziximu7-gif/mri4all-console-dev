"""Independent numerical/serialization checks + two real pinned Pulseq cases.

The `test_real_*` cases use the existing spoiled GRE fixture, real library,
real soft-delay provider and native physical validators. No Koma or Qt needed.
Synthetic sequences below are explicitly test doubles for the native parser.
"""
from copy import deepcopy
import hashlib
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from sequence_backend import inplane_scaling as scale


def metadata():
    return dict(recon_fov_m=[.06,.04,.008], encoded_fov_m=[.12,.04,.008],
                recon_matrix=[12,10,1], encoded_matrix=[24,10,1])


def spec(frame=None):
    return scale.prescribe_scale(metadata(), np.eye(3) if frame is None else frame, [.075,.032])


@pytest.mark.parametrize('frame,expected', [
    (np.eye(3), [.8,1.25,1.]),
    (np.diag([1.,-1.,-1.]), [.8,1.25,1.]),
    ([[0,0,1],[1,0,0],[0,1,0]], [1.,.8,1.25]),
    ([[0,1,0],[0,0,-1],[-1,0,0]], [1.25,1.,.8]),
])
def test_signed_native_frames(frame, expected):
    result=spec(frame)
    np.testing.assert_allclose(result.logical_scale,[.8,1.25,1.],rtol=0,atol=1e-14)
    np.testing.assert_allclose(result.scanner_scale,expected,rtol=0,atol=1e-14)
    np.testing.assert_allclose(result.target_recon_fov_m,[.075,.032,.008],rtol=0,atol=1e-14)
    np.testing.assert_allclose(result.target_encoded_fov_m,[.15,.032,.008],rtol=0,atol=1e-14)
    np.testing.assert_allclose(np.array(result.target_encoded_fov_m)/result.target_recon_fov_m,[2,1,1],rtol=0,atol=1e-14)


@pytest.mark.parametrize('target', [[0,.04],[-.06,.04],[float('nan'),.04], [float('inf'),.04],
                                    [.06], [.06,.04,.008], ['.06','.04'], [True,False], [5e-324,.04]])
def test_reject_bad_targets(target):
    with pytest.raises(ValueError):
        scale.prescribe_scale(metadata(),np.eye(3),target)


@pytest.mark.parametrize('frame', [np.diag([1,1,-1]),np.diag([2,1,1]), [[1,0,0],[0,.8,-.6],[0,.6,.8]],
                                  np.zeros((3,3)), np.eye(2), np.full((3,3),float('nan'))])
def test_reject_non_native_frame(frame):
    with pytest.raises(ValueError): spec(frame)


@pytest.mark.parametrize('key,value', [('recon_matrix',[12,10,2]), ('encoded_matrix',[24,10,2]),
                                      ('recon_matrix',[12.5,10,1]), ('encoded_fov_m',[.12,0,.008])])
def test_reject_wrong_dimensions(key,value):
    m=metadata(); m[key]=value
    with pytest.raises(ValueError): scale.prescribe_scale(m,np.eye(3),[.075,.032])


# Deliberately minimal serialized fixture. This is NOT a complete executable
# Pulseq sequence; tests of actual parsing/materialization are below.
RAW=b'''# immutable source
[VERSION]
major 1
minor 5
revision 0

[DEFINITIONS]
Name selective
FOV 0.06 0.04 0.008
ReconFOV 0.06 0.04 0.008
EncodedFOV 0.12 0.04 0.008
ReconMatrix 12 10 1
EncodedMatrix 24 10 1

[BLOCKS]
1 100 1 7 7 7 0 1
2 100 0 7 0 0 1 2
3 100 0 8 8 0 0 3
4 100 0 0 0 9 0 4

[RF]
1 unchanged-rf

[TRAP]
7 120000 100 400 100 0 # shared
8 -35000 100 300 200 0
9 2000 100 100 100 0

[ADC]
1 unchanged-adc

[EXTENSIONS]
1 2 3 0
extension LABELSET 1
1 0 LIN
extension SOFTDELAY 2
3 1 -0.003 1 TE

[SHAPES]
shape_id 1
num_samples 4
0
1
0
-1

[SIGNATURE]
Type md5
Hash stale
'''


def records(raw,name):
    body=raw.decode().split('['+name+']\n',1)[1].split('\n[',1)[0]
    return [s.split('#',1)[0].split() for s in body.splitlines() if s.split('#',1)[0].strip()]


def assert_valid_signature(raw):
    # Independent byte check following Pulseq specification section 2.4:
    # the separator newline belongs to the signature, not the hashed payload.
    assert raw.count(b'\n[SIGNATURE]\n') == 1
    body, signature = raw.rsplit(b'\n[SIGNATURE]\n', 1)
    assert body.endswith(b'\n') and b'\r' not in raw
    digest = hashlib.md5(body, usedforsecurity=False).hexdigest().encode('ascii')
    assert signature == b'Type md5\nHash ' + digest + b'\n'
    assert hashlib.md5(body + b'\n', usedforsecurity=False).hexdigest().encode('ascii') != digest
    return body


_UNSIGNED = RAW.split(b'\n[SIGNATURE]\n', 1)[0]


@pytest.mark.parametrize('raw', [RAW, _UNSIGNED, _UNSIGNED.rstrip(b'\n'),
                                RAW.replace(b'\n', b'\r\n'),
                                RAW.rstrip(b'\n'), _UNSIGNED + b'\n\n'],
                         ids=['replace_stale', 'unsigned', 'no_final_lf', 'crlf',
                              'signature_no_final_lf', 'extra_trailing_lf'])
def test_scaled_template_signature_exact_bytes(raw):
    derived = scale.scale_template_bytes(raw, spec())
    assert_valid_signature(derived)
    assert derived == scale.scale_template_bytes(RAW, spec())
    assert b'Hash stale' not in derived
    for key in ('RF', 'ADC', 'EXTENSIONS', 'SHAPES'):
        assert records(derived, key) == records(RAW, key)


@pytest.mark.parametrize('changed', [b'FOV', b'unchanged-rf'], ids=['definition', 'event'])
def test_scaled_template_signature_detects_content_change(changed):
    derived = scale.scale_template_bytes(RAW, spec())
    assert_valid_signature(derived)
    tampered = derived.replace(changed, changed + b'x', 1)
    assert tampered != derived
    with pytest.raises(AssertionError):
        assert_valid_signature(tampered)


def test_scaled_template_signature_tracks_new_prescription():
    first = scale.scale_template_bytes(RAW, spec())
    second = scale.scale_template_bytes(RAW, scale.prescribe_scale(metadata(), np.eye(3), [.06, .04]))
    assert_valid_signature(first); assert_valid_signature(second)
    assert records(first, 'SIGNATURE') != records(second, 'SIGNATURE')
    # The low-level transform may also be used with an already signed source.
    # Identity scaling must not accumulate extra signature sections/newlines.
    assert scale.scale_template_bytes(second, scale.prescribe_scale(metadata(), np.eye(3), [.06, .04])) == second


@pytest.mark.parametrize('value,expected', [
    (.064 * 1.125, .072), (.064 * 1.25, .08), (.128 * 1.125, .144),
    (.0750000000006, .075), (.008000000000000002, .008), (1e-8, 1e-8),
], ids=['vm_phase_product', 'read_product', 'oversampled_product',
        'within_existing_bound', 'binary_tail', 'small_extent'])
def test_fov_definition_is_writer_stable(value, expected):
    token = scale._serialized_fov_component(value)
    represented = float(token)
    assert represented == expected
    # Independent model of the existing numeric definition writer.
    assert float(format(represented, '0.9g')) == represented
    assert abs(represented - value) <= 1e-12


@pytest.mark.parametrize('value', [.075123456789, 0., -1., float('nan'), float('inf')],
                         ids=['outside_existing_bound', 'zero', 'negative', 'nan', 'inf'])
def test_fov_definition_rejects_unrepresentable_prescription(value):
    with pytest.raises(ValueError, match='FOV definition'):
        scale._serialized_fov_component(value)


def test_scaled_fov_definitions_exactly_survive_numeric_writer():
    m = metadata()
    m.update(recon_fov_m=[.064,.064,.008], encoded_fov_m=[.128,.064,.008])
    raw = RAW.replace(b'FOV 0.06 0.04 0.008', b'FOV 0.064 0.064 0.008')
    raw = raw.replace(b'EncodedFOV 0.12 0.04 0.008', b'EncodedFOV 0.128 0.064 0.008')
    target = np.asarray(m['recon_fov_m'])[:2] * [1.25,1.125]
    assert float(target[1]) != .072  # exact equality failed under old .17g adapter
    prescription = scale.prescribe_scale(m, np.eye(3), target)
    derived = scale.scale_template_bytes(raw, prescription)
    assert_valid_signature(derived)
    definitions = {row[0]:row[1:] for row in records(derived, 'DEFINITIONS')}
    for key,expected in [('FOV', [.08,.072,.008]), ('ReconFOV', [.08,.072,.008]),
                         ('EncodedFOV', [.16,.072,.008])]:
        actual = list(map(float, definitions[key]))
        assert actual == expected
        assert actual == [float(format(x,'0.9g')) for x in actual]
        assert definitions[key][2] == '0.008'
    assert definitions['Name'] == ['selective']
    assert definitions['ReconMatrix'] == ['12','10','1']
    assert definitions['EncodedMatrix'] == ['24','10','1']
    for key in ('RF','ADC','EXTENSIONS','SHAPES'):
        assert records(derived,key)==records(raw,key)
    # The physical prescription retains the originally requested float values.
    assert prescription.target_recon_fov_m[1] == target[1]
    assert abs(prescription.target_recon_fov_m[1] - .072) <= 1e-12


@pytest.mark.parametrize('target', [[.075123456789,.04], [.0750000000006,.04]],
                         ids=['recon_not_representable','encoded_not_representable'])
def test_scaled_fov_definitions_enforce_original_bound_on_both_extents(target):
    prescription = scale.prescribe_scale(metadata(), np.eye(3), target)
    if target[0] == .0750000000006:
        assert abs(float(format(target[0],'.9g'))-target[0]) <= 1e-12
        assert abs(float(format(prescription.target_encoded_fov_m[0],'.9g'))
                   -prescription.target_encoded_fov_m[0]) > 1e-12
    with pytest.raises(ValueError, match='FOV definition exceeds existing'):
        scale.scale_template_bytes(RAW, prescription)


def test_split_shared_gradient_ids_preserves_slice_and_other_events():
    result=scale.scale_template_bytes(RAW,spec())
    blocks=records(result,'BLOCKS'); traps={int(row[0]):row for row in records(result,'TRAP')}
    # Same original ID 7 occurs on all three scanner axes. The candidate must
    # reference three different traps, including exactly the original slice.
    a,b,c=map(int,blocks[0][3:6]); assert len({a,b,c})==3 and c==7
    np.testing.assert_allclose([float(traps[i][1]) for i in (a,b,c)],[96000,150000,120000],rtol=0,atol=1e-9)
    assert all(traps[i][2:]==['100','400','100','0'] for i in (a,b,c))
    assert int(blocks[1][3])==a
    x,y=map(int,blocks[2][3:5]); assert x!=y
    np.testing.assert_allclose([float(traps[x][1]),float(traps[y][1])],[-28000,-43750],rtol=0,atol=1e-9)
    assert int(blocks[3][5])==9 and traps[9]==['9','2000','100','100','100','0']
    old=records(RAW,'BLOCKS')
    assert [[*r[:3],*r[6:]] for r in blocks]==[[*r[:3],*r[6:]] for r in old]
    # Non-target event tables, including all extension text, stay unchanged.
    for key in ('RF','ADC','EXTENSIONS','SHAPES'):
        assert records(result,key)==records(RAW,key)
    assert b'Hash stale' not in result
    assert_valid_signature(result)
    defs={r[0]:r[1:] for r in records(result,'DEFINITIONS')}
    np.testing.assert_allclose([float(x) for x in defs['FOV']],[.075,.032,.008],atol=1e-14,rtol=0)
    np.testing.assert_allclose([float(x) for x in defs['EncodedFOV']],[.15,.032,.008],atol=1e-14,rtol=0)
    assert defs['FOV'][2]=='0.008' and defs['EncodedMatrix']==['24','10','1']


@pytest.mark.parametrize('amplitude, factor, expected', [
    (-195312., .8, -156250.),  # exact VM failure: ideal -156249.6
    (195312., .8, 156250.),
    (123456., 8/9, 109739.),
    (987654., 8/7, 1128750.),
    (1.234567e-5, .8, 9.87654e-6),
    (-1.234567e-5, .8, -9.87654e-6),
    (999999., 1.000001, 1000000.),
    (0., .8, 0.),
], ids=['vm_negative', 'positive', 'fractional_expand', 'fractional_shrink',
        'small_positive', 'small_negative', 'decimal_boundary', 'zero'])
def test_scaled_amplitude_is_writer_stable(amplitude, factor, expected):
    token = scale._scaled_trap_amplitude(amplitude, factor)
    actual = float(token)
    assert actual == expected
    # Independently apply the native writer's general format (width 12,
    # default precision 6). No additional decoded change is permitted.
    assert float(format(actual, '12g')) == actual
    assert abs(actual - amplitude * factor) <= scale.AMPLITUDE_RTOL * abs(amplitude * factor)


@pytest.mark.parametrize('amplitude, factor', [(1e308, 10.), (5e-324, .1)])
def test_scaled_amplitude_rejects_unrepresentable_result(amplitude, factor):
    with pytest.raises(ValueError, match='Unrepresentable scaled amplitude'):
        scale._scaled_trap_amplitude(amplitude, factor)


def test_scaled_template_writer_stable_preserves_unscaled_shared_trap():
    raw = RAW.replace(b'7 120000', b'7 -195312')
    result = scale.scale_template_bytes(raw, spec())
    assert_valid_signature(result)
    traps = {int(row[0]): row for row in records(result, 'TRAP')}
    read, phase, normal = map(int, records(result, 'BLOCKS')[0][3:6])
    assert float(traps[read][1]) == -156250.
    assert float(traps[phase][1]) == -244140.
    assert normal == 7 and traps[normal][1:] == ['-195312', '100', '400', '100', '0']
    for key in ('RF', 'ADC', 'EXTENSIONS', 'SHAPES'):
        assert records(result, key) == records(raw, key)
    for row in traps.values():
        value = float(row[1])
        assert float(format(value, '12g')) == value


def test_equal_axis_scale_reuses_one_gradient_id():
    result=scale.scale_template_bytes(RAW,scale.prescribe_scale(metadata(),np.eye(3),[.12,.08]))
    block=records(result,'BLOCKS')[0]
    assert block[3]==block[4] and block[3]!=block[5]


def test_identity_preserves_all_event_records():
    result=scale.scale_template_bytes(RAW,scale.prescribe_scale(metadata(),np.eye(3),[.06,.04]))
    for key in ('BLOCKS','TRAP','RF','ADC','EXTENSIONS','SHAPES'):
        assert records(result,key)==records(RAW,key)


@pytest.mark.parametrize('raw', [RAW.replace(b'revision 0',b'revision 1'),
    RAW.replace(b'[TRAP]',b'[GRADIENTS]'), RAW.replace(b'[RF]',b'[GRADIENTS]\n1 2 3\n[RF]'),
    RAW.replace(b'1 100 1 7 7 7 0 1',b'1 100 1 99 7 7 0 1'),
    RAW.replace(b'1 100 1 7 7 7 0 1',b'1 100 1 7 7 7 0'),
    RAW.replace(b'8 -35000',b'7 -35000'), RAW.replace(b'7 120000',b'7 nan'),
    RAW.replace(b'7 120000 100',b'7 120000 0'),
    RAW.replace(b'ReconFOV 0.06',b'ReconFOV 0.061'),
    RAW.replace(b'FOV 0.06 0.04 0.008\nReconFOV',b'FOV 0.06 0.04 0.008\nFOV 0.06 0.04 0.008\nReconFOV'),
    RAW+b'\n[OTHER]\n1\n', RAW+b'\n[BLOCKS]\n1 2 3\n',
    RAW.replace(b'FOV 0.06 0.04 0.008',b'FOV 0.06 0.04'),
])
def test_reject_unsupported_serialized_template(raw):
    with pytest.raises(ValueError): scale.scale_template_bytes(raw,spec())


def trap(channel,amp,delay=0.,rise=.001,flat=.002,fall=.001):
    return NS(type='trap',channel=channel,amplitude=amp,delay=delay,rise_time=rise,
              flat_time=flat,fall_time=fall,area=amp*(flat+(rise+fall)/2),flat_area=amp*flat)


class FakeSequence:
    def __init__(self):
        self.block_events={1: None,2:None}
        self.blocks={1:NS(block_duration=.006,gx=trap('x',10.),gy=trap('y',-20.),gz=trap('z',3.,delay=.002),
                          rf=NS(signal=np.array([.01+.02j,.03+.04j]),freq_offset=123.,phase_offset=.7),
                          adc=None,label=None,trigger=None),
                     2:NS(block_duration=.006,gx=trap('x',-30.),gy=trap('y',12.),gz=None,
                          rf=None,adc=NS(freq_offset=0.,phase_offset=1.,num_samples=3,dwell=.0001),
                          label={0:NS(type='labelset',label='LIN',value=2)},trigger=None)}
        self.k=np.array([[-10.,0.,10.],[-5.,-5.,-5.],[0.,0.,0.]])
        self.adc_time=np.array([.008,.0081,.0082]); self.exc=np.array([.002]); self.ref=np.array([])

    def get_block(self,i): return self.blocks[i]
    def calculate_kspace(self): return self.k,None,self.exc,self.ref,self.adc_time


def scaled_sequence(source,s):
    result=deepcopy(source)
    for b in result.blocks.values():
        for axis,factor in zip(('gx','gy','gz'),s.scanner_scale):
            g=getattr(b,axis)
            if g is not None:
                for name in ('amplitude','area','flat_area'):
                    setattr(g,name,getattr(g,name)*factor)
    result.k *= np.array(s.scanner_scale)[:,None]
    return result


def test_gradient_vector_limits_include_simultaneous_axes():
    source=FakeSequence()
    g,s=scale.gradient_peaks(source)
    assert g==pytest.approx(np.hypot(30,12)); assert s==pytest.approx(np.hypot(30,12)/.001)
    assert scale.check_gradient_limits(source,scale.GradientLimits(g*1.001,s*1.001))['max_grad_hz_per_m']==g
    with pytest.raises(ValueError,match='amplitude limit'): scale.check_gradient_limits(source,scale.GradientLimits(g*.99,s*2))
    with pytest.raises(ValueError,match='slew limit'): scale.check_gradient_limits(source,scale.GradientLimits(g*2,s*.99))


def test_delayed_trapezoid_vector_peak():
    source=FakeSequence(); source.block_events={1:None}
    b=source.blocks[1]; b.gx=trap('x',10.,flat=.001); b.gy=trap('y',20.,delay=.003,flat=.001); b.gz=None
    assert scale.gradient_peaks(source)==pytest.approx((20.,20000.))


@pytest.mark.parametrize('g,s', [(0,1),(1,0),(-1,1),(1,float('inf')),(float('nan'),1),(True,1)])
def test_limits_are_explicit_positive_finite(g,s):
    with pytest.raises(ValueError): scale.GradientLimits(g,s)


def test_scaled_blocks_and_physical_kspace():
    a=FakeSequence(); b=scaled_sequence(a,spec())
    scale.verify_scaled_blocks(a,b,spec())
    report=scale.verify_scaled_kspace(a,b,spec())
    assert report['samples']==3 and max(report['max_error_normalized'])<1e-12


def test_block_verifier_accepts_writer_precision_not_extra_rounding():
    a = FakeSequence()
    a.blocks[1].gx = trap('x', -195312.)
    b = scaled_sequence(a, spec())
    exact = b.blocks[1].gx
    canonical = trap('x', -156250.)
    assert abs(canonical.amplitude - exact.amplitude) > 0.3
    b.blocks[1].gx = canonical
    scale.verify_scaled_blocks(a, b, spec())
    # A larger unrelated change must still fail the original error bound.
    b.blocks[1].gx = trap('x', -156252.)
    with pytest.raises(ValueError, match='Gradient scaling mismatch'):
        scale.verify_scaled_blocks(a, b, spec())


@pytest.mark.parametrize('bad', ['rf','adc','label','timing','shape','amplitude','area','slice','missing','order'])
def test_block_verifier_rejects_changes(bad):
    a=FakeSequence(); b=scaled_sequence(a,spec())
    if bad=='rf': b.blocks[1].rf.signal[0]*=1j
    elif bad=='adc': b.blocks[2].adc.dwell*=1.1
    elif bad=='label': b.blocks[2].label[0].value=3
    elif bad=='timing': b.blocks[1].block_duration+=.001
    elif bad=='shape': b.blocks[1].gx.rise_time*=1.1
    elif bad=='amplitude': b.blocks[1].gx.amplitude*=1.001
    elif bad=='area': b.blocks[1].gx.area*=1.001
    elif bad=='slice': b.blocks[1].gz.amplitude*=1.000001
    elif bad=='missing': b.blocks[1].gx=None
    elif bad=='order': b.block_events={2:None,1:None}
    with pytest.raises(ValueError): scale.verify_scaled_blocks(a,b,spec())


@pytest.mark.parametrize('bad', ['metadata_only','normal','sample_time','excitation_time','order','nan'])
def test_kspace_verifier_rejects_changes(bad):
    a=FakeSequence(); b=scaled_sequence(a,spec())
    if bad=='metadata_only': b.k=a.k.copy()
    elif bad=='normal': b.k[2,1]=.001
    elif bad=='sample_time': b.adc_time[1]+=.00001
    elif bad=='excitation_time': b.exc[0]+=.001
    elif bad=='order': b.k=b.k[:,::-1]
    elif bad=='nan': b.k[0,0]=float('nan')
    with pytest.raises(ValueError): scale.verify_scaled_kspace(a,b,spec())


@pytest.fixture
def real_source(tmp_path):
    from sequence_backend.library import SequenceLibrary
    from sequence_backend.snapshot import prepare_snapshot
    from sequence_backend.slice_position import _read_sequence
    from test_fov_position import write_spoiled_template
    template=tmp_path/'source.seq'; write_spoiled_template(template,'axial')
    lib=SequenceLibrary(tmp_path/'library'); entry=lib.import_template(template)
    values={row['hint']:row['default_s'] for row in entry['parameters']}
    values['TE']=round(values['TE']+.0001,6); values['TR']=round(values['TR']+.001,6)
    preset=lib.save_protocol(entry['id'],'In-plane scaling offline',values)
    directory=tmp_path/'snapshot'; snap=prepare_snapshot(lib,entry['id'],preset['id'],directory)
    sequence=_read_sequence(directory/'execution.seq',template=False)
    g,s=scale.gradient_peaks(sequence)
    assert g>0 and s>0
    return directory,snap,lib,scale.GradientLimits(g*2,s*2)


def tree_hashes(folder):
    return {p.relative_to(folder).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
            for p in Path(folder).rglob('*') if p.is_file()}


def test_real_inplane_template_signature_materializer(real_source, tmp_path):
    from sequence_backend.soft_delay import materialize
    from sequence_backend.fov_position import _source_geometry
    directory, snap, lib, _ = real_source
    before = tree_hashes(directory); lib_before = tree_hashes(lib.root)
    frame, _, _ = _source_geometry(directory/'execution.seq', snap)
    m = snap['validation']['metadata']
    target = np.asarray(m['recon_fov_m'])[:2] * [1.25, 1.125]
    derived = scale.scale_template_bytes((directory/'template.seq').read_bytes(),
                                         scale.prescribe_scale(m, frame, target))
    assert_valid_signature(derived)
    traps = {int(row[0]): row for row in records(derived, 'TRAP')}
    prescription = scale.prescribe_scale(m, frame, target)
    for row in records(derived, 'BLOCKS'):
        for axis, gid in enumerate(map(int, row[3:6])):
            if gid and prescription.scanner_scale[axis] != 1.0:
                amplitude = float(traps[gid][1])
                assert float(format(amplitude, '12g')) == amplitude
    signed = tmp_path/'signed.seq'; signed.write_bytes(derived)
    # The existing materializer invokes the actual PP reader with verify=True.
    report = materialize(signed, tmp_path/'signed_materialized', snap['parameters_s'])
    assert report['source_sha256'] == hashlib.sha256(derived).hexdigest()
    # Keep every event byte unchanged; corrupt only one hex digit of the hash.
    body, suffix = derived.rsplit(b'\n[SIGNATURE]\n', 1)
    prefix, digest = suffix.split(b'Hash ', 1)
    wrong = (b'0' if digest[:1] != b'0' else b'1') + digest[1:]
    invalid = tmp_path/'invalid.seq'
    invalid.write_bytes(body + b'\n[SIGNATURE]\n' + prefix + b'Hash ' + wrong)
    with pytest.raises((ValueError, RuntimeError), match='(?i)signature|hash|verif'):
        materialize(invalid, tmp_path/'invalid_materialized', snap['parameters_s'])
    assert tree_hashes(directory) == before and tree_hashes(lib.root) == lib_before


def test_real_scaled_template_slice_derivation_keeps_definitions(real_source, tmp_path):
    # Isolate the same existing slice derivation that failed in the v2 oblique
    # integration test. The derivation itself enforces exact non-name definition
    # equality; do not mock, catch or relax that check.
    from sequence_backend.fov_position import _source_geometry
    from sequence_backend.slice_position import derive_slice_template
    directory, snap, lib, _ = real_source
    before = tree_hashes(directory); lib_before = tree_hashes(lib.root)
    frame, axis, offset = _source_geometry(directory/'execution.seq', snap)
    m = snap['validation']['metadata']
    target = np.asarray(m['recon_fov_m'])[:2] * [1.25,1.125]
    prescription = scale.prescribe_scale(m, frame, target)
    raw = scale.scale_template_bytes((directory/'template.seq').read_bytes(), prescription)
    assert_valid_signature(raw)
    native = tmp_path/'scaled_native.seq'; native.write_bytes(raw)
    print('Scaled native FOV definitions:',
          [row for row in records(raw,'DEFINITIONS') if row[0].lower() in ('fov','reconfov','encodedfov')],
          flush=True)
    # A nonzero shift along the already-admitted native slice normal.
    derive_slice_template(native, tmp_path/'shifted', axis, float(offset)*1000.0 + 1.0)
    assert native.read_bytes() == raw
    assert tree_hashes(directory) == before and tree_hashes(lib.root) == lib_before


@pytest.mark.parametrize('factors', [(1.25,1.125),(.875,1.25)],ids=['expand_both','shrink_read_expand_phase'])
def test_real_inplane_scaled_preview(real_source,tmp_path,factors):
    directory,snap,lib,limits=real_source
    before=tree_hashes(directory); lib_before=tree_hashes(lib.root)
    source_fov=np.asarray(snap['validation']['metadata']['recon_fov_m'])
    target=source_fov[:2]*np.asarray(factors)
    result=scale.compile_inplane_preview(directory,target,limits=limits)
    r=result.report
    assert r['status']=='compiled_inplane_preview_only' and r['acquisition']=='not_authorized' and r['hardware']=='not_checked'
    assert r['source_template_sha256']==snap['template_id'] and r['source_execution_sha256']==snap['execution_sha256']
    assert r['execution_sha256']==hashlib.sha256(result.execution_bytes).hexdigest()!=snap['execution_sha256']
    assert r['derived_template_sha256']==hashlib.sha256(result.template_bytes).hexdigest()!=snap['template_id']
    assert_valid_signature(result.template_bytes)
    np.testing.assert_allclose(r['target_fov_m']['recon'][:2],target,rtol=0,atol=1e-12)
    assert r['target_fov_m']['recon'][2]==source_fov[2]
    np.testing.assert_allclose(r['logical_gradient_scale'],[1/factors[0],1/factors[1],1.],rtol=0,atol=1e-12)
    assert r['trajectory_comparison']['samples']>0 and r['rf_half_power_width_m']>0
    assert tree_hashes(directory)==before and tree_hashes(lib.root)==lib_before
    print('In-plane preview:',r['target_fov_m'], 'k-space:',r['trajectory_comparison'], 'peaks:',r['target_gradient_peaks'],flush=True)


def test_real_inplane_rejects_insufficient_limits(real_source):
    directory,snap,lib,limits=real_source
    before=tree_hashes(directory); lib_before=tree_hashes(lib.root)
    target=np.asarray(snap['validation']['metadata']['recon_fov_m'])[:2]*.95
    with pytest.raises(ValueError,match='amplitude limit'):
        scale.compile_inplane_preview(directory,target,limits=scale.GradientLimits(limits.max_grad_hz_per_m*.1,limits.max_slew_hz_per_m_per_s))
    assert tree_hashes(directory)==before and tree_hashes(lib.root)==lib_before


# Phase 4.3e4c2: extend the same physical scaler, not the planning transaction.
# The width here is the small-tip half-power spectral width, not FOV[2].
def width_spec(frame=None, target=.0064, read_phase=(.06, .04)):
    return scale.prescribe_scale(metadata(), np.eye(3) if frame is None else frame,
                                 read_phase, source_rf_width_m=.008,
                                 target_rf_width_m=target)


@pytest.mark.parametrize('frame', [np.eye(3), np.diag([1.,-1.,-1.]),
                                  np.array([[0,0,1],[1,0,0],[0,1,0]]),
                                  np.array([[0,1,0],[0,0,-1],[-1,0,0]])])
@pytest.mark.parametrize('width', [.0064, .010, .008], ids=['narrow','wide','identity'])
def test_rf_width_prescription_signed_frame(frame, width):
    m = metadata(); old = deepcopy(m)
    sp = scale.prescribe_scale(m, frame, [.075,.032], source_rf_width_m=.008,
                               target_rf_width_m=width)
    np.testing.assert_allclose(sp.logical_scale, [.8,1.25,.008/width], rtol=0, atol=1e-14)
    np.testing.assert_allclose(sp.scanner_scale, np.abs(frame)@np.asarray(sp.logical_scale), rtol=0, atol=1e-14)
    assert sp.source_rf_width_m == .008 and sp.target_rf_width_m == width
    assert sp.target_recon_fov_m[2] == m['recon_fov_m'][2]
    assert sp.target_encoded_fov_m[2] == m['encoded_fov_m'][2]
    assert m == old


@pytest.mark.parametrize('source_width,target_width', [
    (None,.008), (.008,None), (0,.008), (.008,0), (.008,-.01),
    (float('nan'),.008), (.008,float('inf')), (True,.008), (.008,True),
    ('0.008',.008), (.008,[.01]), (1e300,1e-300), (1e-300,1e300),
], ids=['missing_source','missing_target','zero_source','zero_target','negative',
        'nan','infinite','bool_source','bool_target','string','vector','overflow','underflow'])
def test_rf_width_prescription_rejects_bad_width(source_width,target_width):
    with pytest.raises(ValueError):
        scale.prescribe_scale(metadata(), np.eye(3), [.06,.04],
                               source_rf_width_m=source_width,target_rf_width_m=target_width)


def test_rf_width_scaling_reuses_shared_trap_split_and_signature():
    sp = width_spec(target=.0064)
    raw = scale.scale_template_bytes(RAW, sp)
    assert_valid_signature(raw)
    rows = {int(row[0]): row for row in records(raw,'TRAP')}
    blocks = records(raw,'BLOCKS')
    ids = list(map(int,blocks[0][3:6]))
    assert ids[0] == ids[1] == 7 and ids[2] != 7
    assert float(rows[7][1]) == 120000.0
    assert float(rows[ids[2]][1]) == 150000.0
    assert rows[7][2:] == rows[ids[2]][2:]
    # Fourth block contains a slice-only gradient (e.g. rephaser/spoiler).
    assert float(rows[int(blocks[3][5])][1]) == 2500.0
    for key in ('DEFINITIONS','RF','ADC','EXTENSIONS','SHAPES'):
        assert records(raw,key) == records(RAW,key)


def test_rf_width_identity_matches_existing_serialized_output():
    old = scale.prescribe_scale(metadata(),np.eye(3),[.06,.04])
    assert scale.scale_template_bytes(RAW,width_spec(target=.008)) == scale.scale_template_bytes(RAW,old)


@pytest.mark.parametrize('bad', [None,'centre','frequency','ppm','no_rf','nan'])
def test_rf_width_requires_native_centred_carrier(bad):
    seq = FakeSequence(); seq.blocks[1].rf.freq_offset = 0.; offset = 0.
    if bad == 'centre': offset = .001
    elif bad == 'frequency': seq.blocks[1].rf.freq_offset = 1.
    elif bad == 'ppm': seq.blocks[1].rf.freq_ppm = -.001
    elif bad == 'no_rf': seq.blocks[1].rf = None
    elif bad == 'nan': offset = float('nan')
    if bad is None:
        scale._require_centered_rf_source(seq, offset)
    else:
        with pytest.raises(ValueError,match='RF width scaling requires'):
            scale._require_centered_rf_source(seq, offset)


@pytest.mark.parametrize('factor', [1., 1.+scale.AMPLITUDE_RTOL, 1.-scale.AMPLITUDE_RTOL,
                                   1.00001, .99999, float('nan'), -1.])
def test_rf_width_verifier_uses_reciprocal_writer_bound(factor):
    sp = width_spec(); measured = sp.target_rf_width_m / factor
    if np.isfinite(factor) and abs(factor-1.) <= scale.AMPLITUDE_RTOL+1e-15:
        assert scale.verify_rf_width(sp, measured) == measured
    else:
        with pytest.raises(ValueError): scale.verify_rf_width(sp, measured)


def test_rf_width_identity_keeps_previous_absolute_error_bound():
    sp=width_spec(target=.008)
    assert scale.verify_rf_width(sp,.008+5e-13) == .008+5e-13
    with pytest.raises(ValueError,match='spectral width'):
        scale.verify_rf_width(sp,.008+1e-10)


@pytest.mark.parametrize('width',[.0064,.010])
@pytest.mark.parametrize('normal_moment',[0.,.002])
def test_rf_width_scaled_blocks_and_physical_residual(width,normal_moment):
    a=FakeSequence(); a.blocks[1].rf.freq_offset=0.
    a.blocks[2].gz=trap('z',-3.)  # rephasing event
    a.k[2,:]=normal_moment
    sp=width_spec(target=width,read_phase=(.075,.032))
    b=scaled_sequence(a,sp)
    scale.verify_scaled_blocks(a,b,sp)
    report=scale.verify_scaled_kspace(a,b,sp)
    assert max(report['max_error_normalized'])<1e-12
    assert b.blocks[2].gz.amplitude==pytest.approx(-3.*.008/width)
    assert b.k[2,0]==pytest.approx(normal_moment*.008/width)


@pytest.mark.parametrize('bad',['unscaled_selection','unscaled_rephaser','normal_leakage','wrong_residual','RF','ADC'])
def test_rf_width_verification_rejects_incomplete_transform(bad):
    a=FakeSequence(); a.blocks[1].rf.freq_offset=0.
    a.blocks[2].gz=trap('z',-3.); a.k[2,:]=.002
    sp=width_spec(); b=scaled_sequence(a,sp)
    if bad=='unscaled_selection': b.blocks[1].gz=deepcopy(a.blocks[1].gz)
    elif bad=='unscaled_rephaser': b.blocks[2].gz=deepcopy(a.blocks[2].gz)
    elif bad=='normal_leakage': b.k[2,1]+=.001
    elif bad=='wrong_residual': b.k[2,:]=a.k[2,:]
    elif bad=='RF': b.blocks[1].rf.signal[0]*=1.01
    elif bad=='ADC': b.blocks[2].adc.dwell*=1.01
    with pytest.raises(ValueError):
        scale.verify_scaled_blocks(a,b,sp)
        scale.verify_scaled_kspace(a,b,sp)


def test_rf_width_shrink_checks_actual_vector_limits():
    a=FakeSequence(); a.blocks[1].gz=trap('z',50.)
    b=scaled_sequence(a,width_spec(target=.004))
    g,s=scale.gradient_peaks(a); bg,bs=scale.gradient_peaks(b)
    assert bg>g and bs>s
    for limits,match in ((scale.GradientLimits(g*1.01,bs*1.01),'amplitude limit'),
                         (scale.GradientLimits(bg*1.01,s*1.01),'slew limit')):
        scale.check_gradient_limits(a,limits)
        with pytest.raises(ValueError,match=match): scale.check_gradient_limits(b,limits)


def _bloch_magnitude(rf_hz, dt_s, grad_hz_m, z_m):
    """Independent piecewise-constant Bloch rotations, no relaxation.

    This is a unit test model, not the actual Koma solver. Magnetization
    starts along +z. RF signal units and gradient units are Hz and Hz/m.
    """
    z=np.asarray(z_m,dtype=float); m=np.zeros((len(z),3)); m[:,2]=1.
    for rf,dt in zip(rf_hz,dt_s):
        omega=2*np.pi*np.column_stack((np.full_like(z,rf.real),np.full_like(z,rf.imag),grad_hz_m*z))
        n=np.linalg.norm(omega,axis=1); axis=omega/np.where(n>0,n,1.)[:,None]
        c=np.cos(n*dt)[:,None]; sn=np.sin(n*dt)[:,None]
        m=m*c+np.cross(axis,m)*sn+axis*np.sum(axis*m,axis=1)[:,None]*(1-c)
    return np.linalg.norm(m[:,:2],axis=1)


@pytest.mark.parametrize('width',[.0064,.010])
def test_rf_width_independent_bloch_spatial_scaling(width):
    # Fixed nonrectangular small-tip RF pulse and fixed physical coordinates.
    # No prediction of equality between Bloch width and spectral width.
    rf=10.*np.hanning(101).astype(complex); dt=np.full(101,20e-6)
    z=np.linspace(-.015,.015,201); g=120000.
    sp=width_spec(target=width)
    old=_bloch_magnitude(rf,dt,g,z)
    factor=sp.logical_scale[2]
    new=_bloch_magnitude(rf,dt,g*factor,z)
    expected=_bloch_magnitude(rf,dt,g,z*factor)
    assert np.max(old)>0.01 and np.max(np.abs(new-old))>0.001
    np.testing.assert_allclose(new,expected,rtol=0,atol=1e-12)
    assert new[len(z)//2]==pytest.approx(old[len(z)//2],abs=1e-12)


@pytest.fixture
def centred_rf_source(real_source, tmp_path):
    """Use the already verified RF-only compiler to centre the GRE fixture.

    The existing spoiled GRE is deliberately off centre (4 mm in the VM).
    Keep the original in-plane tests and the original library unchanged.
    Materialize a separate, ordinary snapshot at exactly zero carrier using
    the very same selected TE/TR, rather than editing RF records by hand.
    """
    from sequence_backend.fov_position import _source_geometry
    from sequence_backend.slice_position import derive_slice_template, _read_sequence
    from sequence_backend.slice_geometry import audit_slice_file
    from sequence_backend.library import SequenceLibrary
    from sequence_backend.snapshot import prepare_snapshot

    original, snap, original_lib, limits = real_source
    before = tree_hashes(original)
    library_before = tree_hashes(original_lib.root)
    try:
        frame, axis, offset = _source_geometry(original/'execution.seq', snap)
        assert offset != 0.0, 'Expected the original off-centre GRE fixture'
        normal = np.abs(np.asarray(frame)[:, 2])
        source_rf = audit_slice_file(original/'execution.seq', normal, offset)
        out = tmp_path/'centred_rf_derivation'
        derive_slice_template(original/'template.seq', out, axis, 0.0)
        template = out/'template.seq'
        # The existing materializer verifies the native writer's signature;
        # do not impose our narrow scaler's exact signature text layout on it.
        lib = SequenceLibrary(tmp_path/'centred_rf_library')
        entry = lib.import_template(template)
        preset = lib.save_protocol(entry['id'], 'Centred RF width offline',
                                   dict(snap['parameters_s']))
        directory = tmp_path/'centred_rf_snapshot'
        centred = prepare_snapshot(lib, entry['id'], preset['id'], directory)
        assert centred['parameters_s'] == snap['parameters_s']
        for key in ('metadata', 'physical_timing_s', 'duration_s'):
            assert centred['validation'][key] == snap['validation'][key]
        assert not centred['validation'].get('localizer_audit')
        assert not centred['validation'].get('fov_position')
        assert centred['template_id'] != snap['template_id']
        assert centred['execution_sha256'] != snap['execution_sha256']
        path = directory/'execution.seq'
        new_frame, new_axis, new_offset = _source_geometry(path, centred)
        np.testing.assert_array_equal(new_frame, frame)
        assert new_axis == axis and new_offset == 0.0
        sequence = _read_sequence(path, template=False)
        rfs = [sequence.get_block(bid).rf for bid in sequence.block_events]
        rfs = [rf for rf in rfs if rf is not None]
        assert rfs and all(float(rf.freq_offset) == 0.0 and
                           float(getattr(rf, 'freq_ppm', 0.0)) == 0.0 for rf in rfs)
        centred_rf = audit_slice_file(path, normal, 0.0)
        assert centred_rf['status'] == source_rf['status'] == 'passed_offline_rf_geometry'
        assert centred_rf['thickness_scope'] == source_rf['thickness_scope']
        assert abs(float(centred_rf['small_tip_half_power_width_m']) -
                   float(source_rf['small_tip_half_power_width_m'])) <= 1e-12
        assert scale.check_gradient_limits(sequence, limits) == scale.check_gradient_limits(
            _read_sequence(original/'execution.seq', template=False), limits)
        assert tree_hashes(original) == before
        assert tree_hashes(original_lib.root) == library_before
        print('Native GRE carrier centre [mm]:', offset*1000, '->', new_offset*1000,
              flush=True)
        yield directory, centred, lib, limits
    finally:
        assert tree_hashes(original) == before
        assert tree_hashes(original_lib.root) == library_before


def test_real_rf_width_rejects_offcentre_source(real_source):
    """The real off-centre source must still be rejected for width scaling."""
    from sequence_backend.fov_position import _source_geometry
    from sequence_backend.slice_geometry import audit_slice_file
    directory, snap, lib, limits = real_source
    before = tree_hashes(directory); lib_before = tree_hashes(lib.root)
    path = directory/'execution.seq'
    frame, _, offset = _source_geometry(path, snap)
    assert offset != 0.0
    rf = audit_slice_file(path, np.abs(np.asarray(frame)[:, 2]), offset)
    fov = np.asarray(snap['validation']['metadata']['recon_fov_m'])[:2]
    with pytest.raises(ValueError, match='RF width scaling requires a centred native slice'):
        scale.compile_inplane_preview(directory, fov, limits=limits,
                                      target_rf_width_m=float(rf['small_tip_half_power_width_m'])*1.25)
    assert tree_hashes(directory) == before and tree_hashes(lib.root) == lib_before


def test_rf_width_timing_uses_existing_subnanosecond_bound():
    """The real c2a narrow-width preview must use the existing timing guard."""
    from sequence_backend import size_planning as sized
    source = dict(physical_timing_s={'TE': 0.005449999052800039, 'TR': .05},
                  duration_s=.8)
    preview = deepcopy(source)
    preview['physical_timing_s']['TE'] = 0.005450000000000024
    assert source['physical_timing_s'] != preview['physical_timing_s']
    assert 0. < abs(preview['physical_timing_s']['TE'] -
                    source['physical_timing_s']['TE']) < scale.TIME_ATOL_S
    sized._check_timing(source, preview)
    # The existing 1 ns bound is unchanged; do not allow larger errors.
    for key in ('TE', 'TR', 'duration_s'):
        bad = deepcopy(preview)
        if key == 'duration_s':
            bad[key] = source[key] + 1.1 * scale.TIME_ATOL_S
        else:
            bad['physical_timing_s'][key] = (source['physical_timing_s'][key]
                                              + 1.1 * scale.TIME_ATOL_S)
        with pytest.raises(ValueError, match='Composed physical TE/TR or duration changed'):
            sized._check_timing(source, bad)


@pytest.mark.parametrize('width_factor, fov_factor', [(1.25,(1.,1.)),(.8,(1.25,1.125))],
                         ids=['wider_slice','narrower_slice_and_inplane'])
def test_real_rf_width_scaled_preview(centred_rf_source,tmp_path,width_factor,fov_factor):
    from sequence_backend import size_planning as sized
    from sequence_backend.fov_position import _source_geometry
    from sequence_backend.slice_geometry import audit_slice_file
    from sequence_backend.slice_position import _read_sequence
    directory,snap,lib,limits=centred_rf_source
    before=tree_hashes(directory); lib_before=tree_hashes(lib.root)
    source_path=directory/'execution.seq'
    frame,axis,offset=_source_geometry(source_path,snap)
    assert offset==0.0, 'Derived GRE fixture must be native centred for RF width scaling'
    normal=np.abs(np.asarray(frame)[:,2]); original_rf=audit_slice_file(source_path,normal,offset)
    w0=float(original_rf['small_tip_half_power_width_m']); target=w0*width_factor
    m=snap['validation']['metadata']; fov=np.asarray(m['recon_fov_m'])[:2]*fov_factor
    result=scale.compile_inplane_preview(directory,fov,limits=limits,target_rf_width_m=target)
    r=result.report
    assert r['status']=='compiled_selective_geometry_preview_only'
    assert r['acquisition']=='not_authorized' and r['hardware']=='not_checked'
    assert r['source_rf_width_m']==w0 and r['target_rf_width_m']==target
    assert r['execution_sha256']==hashlib.sha256(result.execution_bytes).hexdigest()!=snap['execution_sha256']
    assert_valid_signature(result.template_bytes)
    assert r['target_fov_m']['recon'][2]==m['recon_fov_m'][2]
    assert r['target_fov_m']['encoded'][2]==m['encoded_fov_m'][2]
    # Same existing physical timing guard as the final composed execution.
    # The derived measured TE can differ at the sub-nanosecond level even
    # though event times and the selected TE/TR prescription are unchanged.
    sized._check_timing(snap['validation'], r)
    np.testing.assert_allclose(r['logical_gradient_scale'],[1/fov_factor[0],1/fov_factor[1],1/width_factor],rtol=0,atol=1e-12)
    derived=tmp_path/'rf_width_execution.seq'; derived.write_bytes(result.execution_bytes)
    actual_rf=audit_slice_file(derived,normal,0.)
    assert actual_rf['small_tip_half_power_width_m']==r['rf_half_power_width_m']
    assert abs(float(actual_rf['small_tip_half_power_width_m'])/target-1)<=scale.AMPLITUDE_RTOL+1e-12/target+1e-10
    # Independent use of the actual parsed RF/gradient (one excitation).
    # Identical samples and carrier, actual gradient ratio, spatially scaled
    # piecewise-constant Bloch response; not an absolute Koma profile claim.
    a=_read_sequence(source_path,template=False); b=_read_sequence(derived,template=False)
    bid=next(i for i in a.block_events if a.get_block(i).rf is not None)
    ba,bb=a.get_block(bid),b.get_block(bid)
    np.testing.assert_array_equal(ba.rf.signal,bb.rf.signal)
    np.testing.assert_array_equal(ba.rf.t,bb.rf.t)
    g0=float(getattr(ba,'g'+axis).amplitude); g1=float(getattr(bb,'g'+axis).amplitude)
    assert abs(g1/g0-1/width_factor)<=scale.AMPLITUDE_RTOL/width_factor
    # Reuse actual RF samples on their own raster; sample times are centres.
    # The duration is inferred from adjacent sample spacing of this fixture.
    t=np.asarray(ba.rf.t,dtype=float); signal=np.asarray(ba.rf.signal,dtype=complex)
    assert t.ndim==signal.ndim==1 and len(t)==len(signal) and len(t)>1
    steps=np.diff(t); assert np.all(steps>0) and np.all(np.isfinite(steps))
    # For nonuniform time knots use midpoint Voronoi sample widths. This
    # approximation is the same in both runs and is not the native solver.
    dt=np.r_[steps[0],(steps[:-1]+steps[1:])*.5,steps[-1]]
    z=np.linspace(-2*w0,2*w0,61)
    native=_bloch_magnitude(signal,dt,g0,z*g1/g0)
    changed=_bloch_magnitude(signal,dt,g1,z)
    assert np.max(changed)>0.
    np.testing.assert_allclose(native,changed,rtol=0,atol=1e-10)
    assert tree_hashes(directory)==before and tree_hashes(lib.root)==lib_before
    print('RF spectral width [mm]:',w0*1000,'->',r['rf_half_power_width_m']*1000,
          'target:',target*1000,'gradient peaks:',r['target_gradient_peaks'],flush=True)

    # Also exercise the existing positioning compiler on the width-scaled
    # signed template. This is still an offline preview; no new task receipt.
    from common.geometry import ScanGeometry
    from common.koma_preview import (SharedWaterPreviewOptions,
                                     ObliqueWaterPreviewOptions, check_preview_request)
    from sequence_backend.fov_position import derive_fov_template, OBLIQUE_STATUS
    from sequence_backend.oblique_rotation import derive_oblique_template
    from sequence_backend.soft_delay import materialize
    from sequence_backend.library import validate_execution
    native=tmp_path/'rf_width_native.seq'; native.write_bytes(result.template_bytes)
    rotated=width_factor<1.
    r0=np.asarray(frame); tilt=np.array([[1.,0.,0.],[0.,.8,-.6],[0.,.6,.8]])
    r1=r0@tilt if rotated else r0
    centre=r1@np.array([.003,-.002,.005])
    geom=ScanGeometry(centre,np.asarray(r['target_fov_m']['recon']),r1)
    out=tmp_path/'rf_width_positioned'
    derive=derive_oblique_template if rotated else derive_fov_template
    d=derive(native,out,geom)
    template=out/'template.seq'; tid=hashlib.sha256(template.read_bytes()).hexdigest()
    assert d['source_template_sha256']==r['derived_template_sha256']
    assert d['derived_template_sha256']==tid
    mat=materialize(template,tmp_path/'rf_width_positioned_materialized',snap['parameters_s'])
    path=tmp_path/'rf_width_positioned_materialized'/'execution_candidate.seq'
    checks=validate_execution(path,mat,tid)
    eid=hashlib.sha256(path.read_bytes()).hexdigest()
    assert mat['execution_sha256']==eid
    position=checks['fov_position']
    assert position['status']==(OBLIQUE_STATUS if rotated else 'passed_orthogonal_rf_adc_fov')
    np.testing.assert_allclose(position['center_scanner_m'],centre,rtol=0,atol=1e-8)
    np.testing.assert_allclose(position['logical_to_scanner'],r1,rtol=0,atol=1e-8)
    spec=scale.prescribe_scale(m,r0,fov,source_rf_width_m=w0,target_rf_width_m=target)
    sized.verify_final_metadata(m,checks['metadata'],spec)
    sized._check_timing(snap['validation'],mat)
    candidate=dict(execution_sha256=eid,validation=dict(checks,duration_s=mat['duration_s']))
    if rotated:
        options=ObliqueWaterPreviewOptions(threads=1)
    else:
        options=SharedWaterPreviewOptions(sampling='shared_water',threads=1,normal_axis=axis,
                                         offset_mm=float(normal@centre)*1000.)
    final_rf=check_preview_request(candidate,path,options)
    assert final_rf['thickness_scope']==r['thickness_scope']
    sized._check_width(dict(rf_half_power_width_m=r['rf_half_power_width_m']),
                       final_rf['small_tip_half_power_width_m'],rotated=rotated)
    final=_read_sequence(path,template=False)
    scale.check_gradient_limits(final,limits)
    ka,_,_,_,ta=a.calculate_kspace(); kb,_,_,_,tb=final.calculate_kspace()
    expected=r1@np.diag(spec.logical_scale)@r0.T@ka
    np.testing.assert_allclose(ta,tb,rtol=0,atol=scale.TIME_ATOL_S)
    error=np.max(np.linalg.norm(kb-expected,axis=0))
    assert error<=scale.KSPACE_REL_BOUND*np.max(np.linalg.norm(expected,axis=0))+1e-8
    assert tree_hashes(directory)==before and tree_hashes(lib.root)==lib_before
