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
