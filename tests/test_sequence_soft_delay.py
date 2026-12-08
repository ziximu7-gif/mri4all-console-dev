"""Pure control-plane checks, no installed provider or hardware needed."""
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from sequence_backend.registry import ImportRejected, preflight
from sequence_backend.soft_delay import (
    measure_gre, parameter_schema, parse_overrides, select_values, template_header,
)


HEADER = '''[VERSION]
major 1
minor 5
revision 0
[DEFINITIONS]
GradientRasterTime 1e-5
RadiofrequencyRasterTime 1e-6
AdcRasterTime 1e-7
BlockDurationRaster 1e-5
[BLOCKS]
1 1 0 0 0 0 0 1
[EXTENSIONS]
1 2 1 2
2 1 1 0
extension DELAYS 2
1 0 -4190 1 TE
extension LABELSET 1
1 1 1
'''


def schema():
    return parameter_schema({'TE': .0042, 'TR': .01619}, [], [
        {'hint': 'TE', 'def': .0042, 'min': .00419, 'max': .008},
        {'hint': 'TR', 'def': .01619, 'min': .0125, 'max': math.inf},
    ])


def test_template_only_gate():
    with pytest.raises(ImportRejected):
        preflight(HEADER.encode())
    assert template_header(HEADER.encode())['block_duration_raster'] == 1e-5


@pytest.mark.parametrize('bad', [
    HEADER.replace('minor 5\nrevision 0', 'minor 4\nrevision 1'),
    HEADER.replace('revision 0', 'revision 1'),
    HEADER.replace('extension DELAYS', 'extension TRIGGERS'),
    HEADER.replace('extension DELAYS 2', 'extension DELAYS 2\nextension DELAYS 3'),
    HEADER.replace('1 2 1 2', '1 2 1 1'),
    HEADER.replace('[DEFINITIONS]', '[DEFINITIONS]\nRequiredExtensions UNKNOWN'),
    HEADER.replace('[BLOCKS]', '[GRADIENTS]\n[BLOCKS]'),
])
def test_reject_unsupported_template(bad):
    with pytest.raises(ImportRejected):
        template_header(bad.encode())


def test_json_null_for_unbounded_limit():
    rows = schema()
    assert rows[1]['max_s'] is None
    assert json.loads(json.dumps(rows, allow_nan=False)) == rows
    assert select_values(rows, {'TE': .006}) == {'TE': .006, 'TR': .01619}


def test_declared_required_extensions_are_allowed():
    data = HEADER.replace(
        '[DEFINITIONS]',
        '[DEFINITIONS]\nRequiredExtensions DELAYS LABELSET',
    )
    assert template_header(data.encode())['block_duration_raster'] == 1e-5


@pytest.mark.parametrize('overrides', [
    {'TE': .004}, {'TE': .0081}, {'TR': .012}, {'TE': math.nan},
    {'TR': math.inf}, {'FA': 20},
])
def test_invalid_request(overrides):
    with pytest.raises(ImportRejected):
        select_values(schema(), overrides)


def test_inconsistent_default():
    with pytest.raises(ImportRejected):
        parameter_schema({'TE': .005}, [], [
            {'hint': 'TE', 'def': .0042, 'min': .00419, 'max': .008},
        ])
    with pytest.raises(ImportRejected):
        parameter_schema({}, ['error'], [])


def test_parse_overrides():
    assert parse_overrides(['TE=.006', 'TR=.03']) == {'TE': .006, 'TR': .03}
    for items in (['TE=.006', 'TE=.007'], ['TE'], ['=0.1']):
        with pytest.raises(ImportRejected):
            parse_overrides(items)


class FakeGRE:
    def __init__(self):
        rf = SimpleNamespace(use='excitation')
        adc = SimpleNamespace(num_samples=2)
        self.block_events = {1: None, 2: None, 3: None, 4: None}
        self.blocks = [SimpleNamespace(rf=rf, adc=None), SimpleNamespace(rf=None, adc=adc)] * 2
        self.k = np.array([[-1., 1., -1., 1.], [1., 1., 2., 2.], [0., 0., 0., 0.]])
        self.t = np.array([.005, .007, .03503, .03703])

    def get_block(self, i):
        return self.blocks[i-1]

    def calculate_kspace(self):
        return self.k, None, np.array([0., .03003]), [], self.t


def test_measure_reports_actual_not_hint():
    actual, _ = measure_gre(FakeGRE())
    assert actual == pytest.approx({'TE': .006, 'TR': .03003})


@pytest.mark.parametrize('failure', ['phase', 'no_crossing', 'rf_use', 'nonuniform'])
def test_measure_rejects_outside_profile(failure):
    seq = FakeGRE()
    if failure == 'phase':
        seq.k[1, 0] = 3.
    elif failure == 'no_crossing':
        seq.k[0, 0] = .5
    elif failure == 'rf_use':
        seq.blocks[0].rf.use = 'refocusing'
    else:
        seq.t[-1] += .001
    with pytest.raises(ImportRejected):
        measure_gre(seq)


@pytest.mark.parametrize('frame', [
    np.array([[1.,0.,0.],[0.,0.,-1.],[0.,1.,0.]]),
    np.array([[0.,0.,1.],[1.,0.,0.],[0.,1.,0.]]),
    np.array([[.6,-.8,0.],[.8,.6,0.],[0.,0.,1.]]),
])
def test_measure_rotated_readout_preserves_raw_trajectory(frame):
    seq = FakeGRE()
    seq.k = frame @ seq.k
    original = seq.k.copy()
    actual, physics = measure_gre(seq)
    assert actual == pytest.approx({'TE': .006, 'TR': .03003})
    np.testing.assert_array_equal(physics[0], original)
    np.testing.assert_array_equal(seq.k, original)
