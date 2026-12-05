"""Analytic MRpro regression and opt-in reuse of a real acquired task."""
import hashlib
import json
import os
from pathlib import Path
import shutil

import numpy as np
import pytest

from services.acq.mrd import write_mrd
from services.recon.pulseq_reconstruction import reconstruct_mrd, digest
from test_mrpro_reconstruction import reference
from test_acquisition_data import fixture_acquisition


@pytest.mark.parametrize('oversampling',[1,2])
def test_complex_image_and_readout_oversampling(tmp_path,oversampling):
    snap, report, directions=reference()
    m=snap['validation']['metadata']
    rx,ry=4,4
    nx,ny=rx*oversampling,ry
    m['encoded_matrix']=[nx,ny,1]
    m['encoded_fov_m']=[.2*oversampling,.2,.01]
    m['center_sample']=nx//2
    # Non-symmetric complex reference; acquisition order is not LIN order.
    truth=np.zeros((ry,rx),dtype=np.complex64)
    truth[0,1]=1+2j; truth[2,3]=-.2+.6j; truth[3,0]=.3-.1j
    lin=np.array([2,0,3,1])
    logical_grid=np.column_stack((np.tile(np.arange(nx)-(nx-1)/2,ny),
                       np.repeat(lin-ny//2,nx),np.zeros(nx*ny)))
    k=(logical_grid/np.array(m['encoded_fov_m'])) @ directions.T
    py,px=np.meshgrid(np.arange(ry)-ry//2,np.arange(rx)-rx//2,indexing='ij')
    # Independent orthonormal discrete Fourier model, not MRpro forward output.
    phase=logical_grid[:,0,None]*px.ravel()[None,:]/nx+logical_grid[:,1,None]*py.ravel()[None,:]/ny
    signal=np.exp(-2j*np.pi*phase) @ truth.ravel()/np.sqrt(nx*ny)
    samples=np.column_stack((np.arange(nx*ny)*15.625e-6,k,signal.real,signal.imag))
    adc=np.column_stack((np.arange(1,ny+1),np.full(ny,nx),np.full(ny,15.625e-6),np.zeros(ny),np.zeros(ny),lin))
    mrd=tmp_path/'acquisition.mrd'
    acquisition = fixture_acquisition(snap,directions,samples,lin,adc)
    report['mrd']=write_mrd(mrd,snap,acquisition)
    actual,info=reconstruct_mrd(mrd,snap,report)
    error=np.linalg.norm(actual-truth)/np.linalg.norm(truth)
    assert error < 2e-4, error
    assert info['forward_residual_nrmse'] < 2e-4
    assert digest(mrd)==report['mrd']['sha256']


@pytest.mark.parametrize('corrupt',[False,True])
def test_real_acquired_task_reconstruction(tmp_path,monkeypatch,corrupt):
    path=os.environ.get('MRI4ALL_TEST_ACQUIRED_TASK')
    if not path: pytest.skip('Set MRI4ALL_TEST_ACQUIRED_TASK to the already acquired reference task')
    from common import task, queue
    from common.constants import mri4all_paths
    from services.recon.imported import process_imported_reconstruction
    source=Path(path)
    assert (source/'rawdata/acquisition.mrd').is_file(),source
    before={str(p.relative_to(source)):digest(p) for p in source.rglob('*') if p.is_file()}
    for key in ('DATA_QUEUE_RECON','DATA_RECON','DATA_COMPLETE','DATA_FAILURE'):
        folder=tmp_path/key
        folder.mkdir()
        monkeypatch.setattr(mri4all_paths,key,str(folder))
    name=source.name
    staged=Path(mri4all_paths.DATA_QUEUE_RECON)/name
    shutil.copytree(source,staged)
    scan=task.read_task(staged)
    assert scan.pulseq.status=='acquired_raw_only'
    scan.pulseq.status='acquired_pending_recon'
    scan.pulseq.acquisition_mode='koma_mrpro'
    assert task.write_task(staged,scan)
    if corrupt:
        with (staged/'rawdata/acquisition.mrd').open('ab') as f: f.write(b'corrupt-test')
    assert queue.get_scan_ready_for_recon()==name
    assert queue.move_task(str(staged),mri4all_paths.DATA_RECON)
    staged=Path(mri4all_paths.DATA_RECON)/name
    assert process_imported_reconstruction(staged,task.read_task(staged)) == (not corrupt)
    dest=Path(mri4all_paths.DATA_FAILURE if corrupt else mri4all_paths.DATA_COMPLETE)/name
    saved=task.read_task(dest)
    if corrupt:
        assert saved.journal.fail_stage=='reconstruction' and not saved.results
        assert not (dest/'other/mrpro').exists()
    else:
        assert saved.pulseq.status=='reconstructed' and saved.journal.reconstruction_end
        assert saved.results[0].type=='image' and saved.results[0].autoload_viewer==1
        image=np.load(dest/saved.results[0].file_path,allow_pickle=False)
        assert image.shape==(64,64) and np.isfinite(image).all() and image.max()>0
        report=json.loads((dest/'other/mrpro/reconstruction.json').read_text())
        assert report['mrd_sha256']==before['rawdata/acquisition.mrd']
        assert report['execution_sha256']==before['seq/execution.seq']
        print(json.dumps(report,indent=2))
        print('MRPRO TASK RESULT:',dest)
    assert {str(p.relative_to(source)):digest(p) for p in source.rglob('*') if p.is_file()}==before


def test_image_viewer(tmp_path):
    from PyQt5.QtWidgets import QApplication
    from services.ui.viewerwidget import ViewerWidget
    app=QApplication.instance() or QApplication([])
    p=tmp_path/'image.npy'
    np.save(p,np.arange(64,dtype=np.float32).reshape(8,8),allow_pickle=False)
    widget=ViewerWidget()
    assert widget.view_data(str(p),'image',None)
    assert widget.viewer_mode=='image'
    np.save(p,np.array([1.,2.]),allow_pickle=False)
    assert not widget.view_data(str(p),'image',None)
    assert widget.viewer_mode=='empty'
    widget.close()
