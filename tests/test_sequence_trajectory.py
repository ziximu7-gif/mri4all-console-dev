"""Grid geometry math regression independent of PyPulseq installation."""
import numpy as np
import pytest
from sequence_backend.registry import ImportRejected
from sequence_backend.trajectory import audit_grid


def fixture(center=2, reverse=False, phase_sign=-1, nz=2):
    matrix = [4, 3, nz]
    fov = np.array([.3, .15, .075])
    lin = np.tile(np.arange(3), nz)
    par = np.repeat(np.arange(nz), 3)
    n = len(lin)
    x = np.arange(4)-center
    if reverse:
        x = x[::-1]
    k = np.array([np.tile(x,(n,1)),
                  np.repeat((phase_sign*(lin-1))[:,None], 4, axis=1),
                  np.repeat((par-nz//2)[:,None], 4, axis=1)])
    k = (k/fov[:,None,None]).reshape(3,-1)
    return k, [4]*n, {'LIN':lin, 'PAR':par,'REV':[int(reverse)]*n}, matrix, fov


@pytest.mark.parametrize('center,convention', [(2,'integer_center'),(1.5,'symmetric_center')])
@pytest.mark.parametrize('reverse',[False,True])
@pytest.mark.parametrize('sign',[-1,1])
def test_valid(center,convention,reverse,sign):
    args=fixture(center,reverse,sign)
    k=args[0].copy()
    r=audit_grid(*args)
    assert r['status']=='passed_grid_only'
    assert r['readout_center_convention']==convention
    assert r['lin_to_scanner_y_sign']==sign
    assert r['par_to_scanner_z_sign']==1
    assert r['rev_disagreements_if_logical_read_is_positive_x']==0
    np.testing.assert_array_equal(k,args[0])


def test_singleton():
    args=fixture(nz=1)
    del args[2]['PAR']
    r=audit_grid(*args)
    assert r['status']=='passed_grid_only'
    assert r['par_to_scanner_z_sign'] is None


@pytest.mark.parametrize('kind',['wrong_fov','shift','nonuniform_read','wrong_lin','phase_drift','partition_offset'])
def test_bad_grid(kind):
    k, counts, labels, matrix, fov=fixture()
    if kind=='wrong_fov': fov[0]*=1.1
    elif kind=='shift': k[0]+=.2/fov[0]
    elif kind=='nonuniform_read': k[0,2]+=.2/fov[0]
    elif kind=='wrong_lin': labels['LIN']=(labels['LIN']+1)%3
    elif kind=='phase_drift': k[1,2]+=.1/fov[1]
    elif kind=='partition_offset': k[2]+=.2/fov[2]
    assert audit_grid(k,counts,labels,matrix,fov)['status']=='blocked'


@pytest.mark.parametrize('kind',['missing_lin','duplicates','wrong_counts','nonfinite','bad_shape','bad_rev','nonmonotonic','fractional_labels'])
def test_invalid(kind):
    k, counts, labels, matrix, fov=fixture()
    if kind=='missing_lin': del labels['LIN']
    elif kind=='duplicates': labels['LIN'][:]=0
    elif kind=='wrong_counts': counts[0]=3
    elif kind=='nonfinite': k[0,0]=np.nan
    elif kind=='bad_shape': k=k[:,:-1]
    elif kind=='bad_rev': labels['REV'][0]=2
    elif kind=='nonmonotonic': k[0,1]=k[0,0]
    elif kind=='fractional_labels': labels['LIN']=labels['LIN']+.5
    with pytest.raises(ImportRejected): audit_grid(k,counts,labels,matrix,fov)


def test_rev_diagnostic_is_not_geometry_approval():
    args=fixture()
    args[2]['REV']=[1]*len(args[1])
    r=audit_grid(*args)
    assert r['status']=='passed_grid_only'
    assert r['rev_disagreements_if_logical_read_is_positive_x']==len(args[1])
