"""Pure metadata tests; no PyPulseq or MRI4ALL imports needed."""
from copy import deepcopy

import pytest

from sequence_backend.normalizer import normalize
from sequence_backend.validator import validate_reconstruction_metadata as validate


def definitions():
    return {'Matrix': [8, 4, 2], 'FOV': [0.2, 0.16, 0.04],
            'ReadoutOversamplingFactor': 2, 'TrajectoryType': 'cartesian',
            'TE': 0.008, 'TR': 0.05}


def acquisitions():
    pairs = [(y, z) for z in range(2) for y in range(4)]
    return ([(i + 1, 16, 20e-6, frozenset(('LIN', 'PAR'))) for i in range(8)],
            {'LIN': [p[0] for p in pairs], 'PAR': [p[1] for p in pairs]})


def test_normalize_alias_and_os():
    d = definitions()
    original = deepcopy(d)
    m, e = normalize(d)
    assert not e and d == original
    assert m.recon_matrix == (8, 4, 2)
    assert m.encoded_matrix == (16, 4, 2)
    assert m.recon_fov_m == (0.2, 0.16, 0.04)
    assert m.encoded_fov_m == (0.4, 0.16, 0.04)
    assert (m.center_sample, m.center_line, m.center_partition) == (8, 2, 1)
    assert m.source_fields['recon_matrix'] == 'Matrix'


def test_canonical_and_alias_agree():
    d = definitions() | {'ReconMatrix': [8, 4, 2], 'ReconFOV': [0.2, 0.16, 0.04],
                         'EncodedMatrix': [16, 4, 2], 'EncodedFOV': [0.4, 0.16, 0.04]}
    del d['ReadoutOversamplingFactor']
    m, e = normalize(d)
    assert not e and m.readout_oversampling_factor == 2
    assert m.source_fields['recon_matrix'] == 'ReconMatrix + Matrix'


@pytest.mark.parametrize('change,expected', [
    ({'ReconMatrix': [16, 4, 2]}, 'Conflicting aliases'),
    ({'ReconFOV': [0.4, 0.16, 0.04]}, 'Conflicting aliases'),
    ({'EncodedMatrix': [8, 4, 2]}, 'EncodedMatrix conflicts'),
    ({'EncodedFOV': [0.2, 0.16, 0.04]}, 'EncodedFOV conflicts'),
    ({'Matrix': [8.5, 4, 2]}, 'positive integers'),
    ({'FOV': [0.2, 0.16, -0.04]}, 'positive'),
    ({'ReadoutOversamplingFactor': 1.01}, 'integer readout'),
    ({'TE': [0.008, 0.012]}, 'finite number'),
    ({'TR': 0.001}, 'TE must not exceed TR'),
    ({'kSpaceCenterSample': 7}, 'centered full Cartesian'),
    ({'TrajectoryType': 'radial'}, 'cartesian trajectory'),
    ({'Matrix': [True, 4, 2]}, 'finite number'),
])
def test_inconsistent_metadata(change, expected):
    m, e = normalize(definitions() | change)
    assert m is None and any(expected in x for x in e)


def test_no_invented_metadata():
    m, errors = normalize({'FOV': [0.2, 0.2, 0.01]})
    assert m is None
    assert any('ReconMatrix' in x for x in errors)
    assert any('ReadoutOversamplingFactor' in x for x in errors)
    assert any('TrajectoryType' in x for x in errors)


def test_full_cartesian_metadata_and_labels():
    rows, labels = acquisitions()
    report = validate(definitions(), rows, labels)
    assert report['status'] == 'passed_static_profile'
    assert report['acquisition_summary']['unique_lin_par_pairs'] == 8
    assert report['normalized']['encoded_matrix'] == (16, 4, 2)


@pytest.mark.parametrize('kind,expected', [
    ('duplicate', 'Duplicate LIN/PAR'),
    ('range', 'out of declared'),
    ('missing', 'explicit label initialization'),
    ('late', 'explicit label initialization'),
    ('length', 'label length'),
    ('partial', 'Incomplete LIN/PAR'),
    ('samples', 'Every ADC'),
    ('dwell', 'varying ADC dwell'),
    ('noise', 'NOISE: nonzero'),
    ('echo', 'ECO: nonzero'),
    ('negative', 'invalid ADC label'),
])
def test_bad_acquisitions(kind, expected):
    rows, labels = acquisitions()
    if kind == 'duplicate': labels['LIN'][1] = 0
    elif kind == 'range': labels['PAR'][0] = 2
    elif kind == 'missing': del labels['PAR']
    elif kind == 'late': rows[0] = (1, 16, 20e-6, frozenset(('LIN',)))
    elif kind == 'length': labels['LIN'].pop()
    elif kind == 'partial':
        rows.pop()
        labels['LIN'].pop()
        labels['PAR'].pop()
    elif kind == 'samples': rows[0] = (1, 8, 20e-6, rows[0][3])
    elif kind == 'dwell': rows[0] = (1, 16, 21e-6, rows[0][3])
    elif kind == 'noise': labels['NOISE'] = [1] + [0]*7
    elif kind == 'echo': labels['ECO'] = [0]*4 + [1]*4
    elif kind == 'negative': labels['LIN'][0] = -1
    report = validate(definitions(), rows, labels)
    assert report['status'] == 'blocked'
    assert any(expected in x for x in report['errors'])


def test_missing_optional_singleton_labels_allowed():
    d = definitions() | {'Matrix': [8, 1, 1]}
    r = validate(d, [(1, 16, 20e-6, frozenset())], {})
    assert r['status'] == 'passed_static_profile'
    assert r['acquisition_summary']['unique_lin_par_pairs'] == 1
