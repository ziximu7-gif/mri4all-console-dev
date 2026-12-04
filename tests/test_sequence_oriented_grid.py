"""Physical encoding frames; no MRI libraries or hardware required."""
import numpy as np
import pytest

from sequence_backend.registry import ImportRejected
from sequence_backend.trajectory import (ORIENTED_PROFILE, PROFILE, audit_cartesian_grid,
                                          audit_grid, audit_oriented_grid)
from services.acq.pulseq_backend import check_profile

CORONAL = np.array([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])
SAGITTAL = np.array([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]])
angle = .37
OBLIQUE = CORONAL @ np.array([[np.cos(angle), -np.sin(angle), 0.],
                            [np.sin(angle), np.cos(angle), 0.], [0., 0., 1.]])


def fixture(frame, center=1.5):
    matrix = [4, 3, 1]
    fov = np.array([.224, .192, .003])
    lin = np.array([2, 0, 1])  # nonchronological encoding order
    x = np.broadcast_to(np.arange(4)-center, (3,4))
    y = np.broadcast_to((lin-1)[:,None], (3,4))
    logical = np.stack((x,y,np.zeros_like(x))).reshape(3,-1)/fov[:,None]
    return frame @ logical, [4]*3, {'LIN':lin, 'REV':[0]*3}, matrix, fov


@pytest.mark.parametrize('frame', [CORONAL, SAGITTAL, OBLIQUE])
@pytest.mark.parametrize('center,convention', [(1.5,'symmetric_center'), (2,'integer_center')])
def test_rotated_physical_grid(frame,center,convention):
    args = fixture(frame,center)
    original = args[0].copy()
    r = audit_cartesian_grid(*args)
    assert r['profile'] == ORIENTED_PROFILE
    assert r['status'] == 'passed_grid_only'
    assert r['readout_center_convention'] == convention
    np.testing.assert_allclose(r['logical_to_scanner'],frame,atol=1e-12,rtol=0)
    assert max(r['max_grid_error_cells_logical_xyz']) < 1e-10
    assert r['acquisition_geometry_status'] == 'not_checked'
    np.testing.assert_array_equal(args[0],original)


def test_existing_report_unchanged():
    args = fixture(np.diag([1.,-1.,-1.]))
    old = audit_grid(*args)
    new = audit_cartesian_grid(*args)
    assert old == new
    assert new['profile'] == PROFILE


def test_aligned_rev_disagreement_not_bypassed():
    args = fixture(np.eye(3))
    args[2]['REV'] = [1]*3
    r = audit_cartesian_grid(*args)
    assert r['profile'] == PROFILE
    assert r['rev_disagreements_if_logical_read_is_positive_x'] == 3


@pytest.mark.parametrize('bad', ['scale','shift','shear','read_drift','normal_offset','wrong_fov','wrong_lin'])
def test_invalid_oriented_grid(bad):
    k,counts,labels,matrix,fov = fixture(CORONAL)
    if bad == 'scale': k[0] *= 1.04
    if bad == 'shift': k[0] += .2/fov[0]
    if bad == 'shear': k[0] += .1*k[2]
    if bad == 'read_drift': k[2,0] += .2/fov[1]
    if bad == 'normal_offset': k[1] += .1/fov[2]
    if bad == 'wrong_fov': fov[1] *= 1.1
    if bad == 'wrong_lin': labels['LIN'] = np.roll(labels['LIN'],1)
    assert audit_oriented_grid(k,counts,labels,matrix,fov)['status'] == 'blocked'
    assert audit_cartesian_grid(k,counts,labels,matrix,fov)['status'] == 'blocked'


@pytest.mark.parametrize('bad', ['rev','duplicate_lin','missing_lin','par','3d','nan','count','rank'])
def test_invalid_orientation_inputs(bad):
    k,counts,labels,matrix,fov = fixture(SAGITTAL)
    if bad == 'rev': labels['REV'] = [0,1,0]
    if bad == 'duplicate_lin': labels['LIN'] = [0,0,1]
    if bad == 'missing_lin': del labels['LIN']
    if bad == 'par': labels['PAR'] = [0,0,1]
    if bad == '3d': matrix[2] = 2
    if bad == 'nan': k[0,0] = np.nan
    if bad == 'count': counts[0] = 3
    if bad == 'rank': k[:] = 0
    with pytest.raises(ImportRejected):
        audit_oriented_grid(k,counts,labels,matrix,fov)


def test_oriented_report_never_grants_current_preview():
    grid = audit_cartesian_grid(*fixture(CORONAL))
    s = {'validation': {'metadata': {'encoded_matrix':[4,3,1], 'recon_matrix':[4,3,1]},
                        'duration_s': .01, 'grid': grid}}
    with pytest.raises(ImportRejected,match='editable offline only'):
        check_profile(s)
