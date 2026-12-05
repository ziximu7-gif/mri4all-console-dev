"""Native Localizer reference geometry and viewer admission, no new MRI algorithms."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from common import localizer_reference as ref
from common.koma_preview import LocalizerWaterPreviewOptions
from sequence_backend import localizer as loc
from sequence_backend.registry import ImportRejected
from sequence_backend.snapshot import read_snapshot
from services.acq.localizer import GEOMETRY_SCOPE, digest
from services.ui import localizer_display as display
from test_localizer_queue import synthetic_snapshot, report_for


def write_json(path,value):
    path.write_text(json.dumps(value,allow_nan=False),encoding='utf-8')


@pytest.fixture
def completed(tmp_path):
    # Synthetic byte fixture for read-only provenance checks. The actual MRD
    # and signed Pulseq file are exercised in test_real_localizer_queue.
    root=tmp_path/'complete'; root.mkdir(); folder=root/'exam#scan_1'; folder.mkdir()
    seq=folder/'seq'; seq.mkdir(); raw=folder/'rawdata'; raw.mkdir()
    output=folder/'other/mrpro'; output.mkdir(parents=True)
    (seq/'template.seq').write_bytes(b'test template bytes')
    (seq/'execution.seq').write_bytes(b'test execution bytes')
    tid,eid=(digest(seq/n) for n in ('template.seq','execution.seq'))
    snap=synthetic_snapshot(); v=snap['validation']; a=v['localizer_audit']
    params=v['physical_timing_s']; pid='a'*32
    a['execution_sha256']=eid; v.update(template_id=tid,execution_sha256=eid,
        grid=loc.localizer_grid_report(a),schema_version=1,parameters_s=params,
        status='validated_for_editing',verification={'hardware':'not_checked'})
    write_json(seq/'validation.json',v)
    write_json(seq/'protocol.json',dict(schema_version=1,id=pid,name='Reference',template_id=tid,parameters_s=params))
    write_json(seq/'materialization.json',dict(source_sha256=tid,execution_sha256=eid,
        requested_s=params,physical_timing_s=params,duration_s=v['duration_s']))
    snap=read_snapshot(seq); options=LocalizerWaterPreviewOptions(threads=1)
    acq=report_for(snap,options); acq['model']['geometry_scope']=GEOMETRY_SCOPE
    (raw/'acquisition.mrd').write_bytes(b'fake MRD bytes for hash checks only')
    mrd_sha=digest(raw/'acquisition.mrd')
    acq.update(mrd=dict(sha256=mrd_sha,roundtrip='passed'),files_sha256={'acquisition.mrd':mrd_sha},
               additional_phase_correction=False,hardware='not_checked')
    write_json(raw/'acquisition.json',acq)
    a=snap['validation']['localizer_audit']; m=a['metadata']
    nx,ny,_=m['recon_matrix']; rows=[]; items=[]
    for i,name in enumerate(loc.PLANES):
        plane=output/name.lower(); plane.mkdir(); image=np.arange(nx*ny,dtype=np.float32).reshape(ny,nx)+i*100
        complex_image=(image+1j*(image+1)).astype(np.complex64)
        np.save(plane/'image_complex.npy',complex_image,allow_pickle=False)
        np.save(plane/'image_magnitude.npy',np.abs(complex_image),allow_pickle=False)
        hashes={n:digest(plane/n) for n in ('image_complex.npy','image_magnitude.npy')}
        rows.append(dict(slc=i,name=name,image_axis_order='phase_read',
            logical_to_scanner=a['groups'][i]['logical_to_scanner'],position_m=[0.,0.,0.],
            recon_matrix=m['recon_matrix'],recon_fov_m=m['recon_fov_m'],image_shape=[ny,nx],
            image_path=f'{name.lower()}/image_complex.npy',files_sha256=hashes,additional_phase_correction=False))
        items.append(NS(autoload_viewer=i+1,type='image',file_path=f'other/mrpro/{name.lower()}/image_magnitude.npy'))
    recon=dict(schema_version=1,profile=loc.PROFILE,status='reconstructed_localizer_offline',engine='mrpro',
        execution_sha256=eid,mrd_sha256=mrd_sha,groups=rows,reference_fov_mm=a['reference_fov_mm'],
        geometry_scope=GEOMETRY_SCOPE,hardware='not_checked',additional_phase_correction=False)
    write_json(output/'reconstruction.json',recon)
    scan=NS(sequence='imported_pulseq',id='scan-1',exam=NS(id='exam'),parameters=params,
        processing=NS(recon_mode='mrpro_pulseq_localizer'),journal=NS(fail_stage='none',reconstruction_end='done'),
        pulseq=NS(template_id=tid,protocol_id=pid,execution_sha256=eid,status='reconstructed',
                  acquisition_mode='koma_mrpro',koma_preview=options),results=items)
    return root,folder,scan,snap,acq,recon


def read(completed,**kwargs):
    root,folder,scan,snap,_,_=completed
    values=dict(completed_root=root,exam_id='exam'); values.update(kwargs)
    return ref.reference_from_snapshot(folder,scan,snap,**values)


@pytest.mark.parametrize('nx,ny',[(8,8),(7,7),(8,7),(7,8),(12,4)])
@pytest.mark.parametrize('frame',loc.FRAMES,ids=loc.PLANES)
@pytest.mark.parametrize('sign', [1,-1])
def test_pixel_centers(nx,ny,frame,sign):
    # Noncentral position, unequal spacings and both signed in-plane axes
    # distinguish a true voxel-centre mapping from a half-pixel origin error.
    r=frame@np.diag([sign,sign,1]); pos=np.array([.005,-.004,.003]); fov=np.array([.064,.052,.009])
    g=ref.image_plane_geometry(r,pos,[nx,ny,1],fov)
    y,x=np.meshgrid(np.arange(ny),np.arange(nx),indexing='ij')
    pixels=np.stack((x+.5,y+.5),axis=-1)
    logical=np.stack(((x-nx//2)*fov[0]/nx,(y-ny//2)*fov[1]/ny,np.zeros_like(x)),axis=-1)
    expected=pos+logical@r.T
    np.testing.assert_allclose(g.image_xy_to_scanner_m(pixels),expected,rtol=0,atol=1e-14)
    np.testing.assert_allclose(g.scanner_to_image_xy(expected),pixels,rtol=0,atol=1e-12)
    np.testing.assert_allclose(g.image_xy_to_scanner_m([nx//2+.5,ny//2+.5]),pos,rtol=0,atol=1e-14)


def test_reference_exact_images_and_task(completed):
    root,folder,scan,snap,acq,recon=completed
    before={str(p.relative_to(folder)):digest(p) for p in folder.rglob('*') if p.is_file()}
    result=read(completed)
    assert result.scan_id==scan.id and result.exam_id=='exam' and result.folder==folder
    assert result.execution_sha256==snap['execution_sha256'] and result.mrd_sha256==acq['mrd']['sha256']
    assert result.reference_fov_m==.064 and len(result.planes)==3
    for i,plane in enumerate(result.planes):
        assert plane.slc==i and plane.name==loc.PLANES[i] and plane.position_m==(0.,0.,0.)
        np.testing.assert_array_equal(plane.image,np.load(folder/scan.results[i].file_path,allow_pickle=False))
        assert not plane.image.flags.writeable
        np.testing.assert_array_equal(plane.geometry.basis_scanner,recon['groups'][i]['logical_to_scanner'])
        # The acquired centre is a voxel centre, not the midpoint of the rectangle.
        g=plane.geometry
        np.testing.assert_allclose(g.image_xy_to_scanner_m([g.columns//2+.5,g.rows//2+.5]),np.zeros(3),atol=1e-14)
    assert before=={str(p.relative_to(folder)):digest(p) for p in folder.rglob('*') if p.is_file()}


@pytest.mark.parametrize('bad',['other_exam','not_complete','raw_only','pending','failed','no_end','not_imported',
    'request','task_hash','execution_bytes','acquisition_audit','mrd_bytes','mrd_link','recon_hash','recon_scope',
    'reference_fov','missing_group','swapped_slc','axis_order','matrix','frame','position','shape','result_path',
    'duplicate_viewer','missing_image','image_bytes','image_value','symlink_image','symlink_dir','complex_bytes'])
def test_invalid_reference(completed,tmp_path,bad):
    root,folder,scan,snap,acq,recon=completed
    output=folder/'other/mrpro'; row=recon['groups'][1]; image=output/'coronal/image_magnitude.npy'
    kwargs={}
    if bad=='other_exam': kwargs['exam_id']='different'
    if bad=='not_complete': kwargs['completed_root']=tmp_path/'queue'
    if bad=='raw_only': scan.pulseq.acquisition_mode='koma_raw_only'
    if bad=='pending': scan.pulseq.status='acquired_pending_recon'
    if bad=='failed': scan.journal.fail_stage='reconstruction'
    if bad=='no_end': scan.journal.reconstruction_end=''
    if bad=='not_imported': scan.sequence='localizer'
    if bad=='request': scan.pulseq.koma_preview=LocalizerWaterPreviewOptions(threads=2)
    if bad=='task_hash': scan.pulseq.execution_sha256='0'*64
    if bad=='execution_bytes': (folder/'seq/execution.seq').write_bytes(b'tampered')
    if bad=='acquisition_audit': acq['localizer_audit']['groups'][0]['center_scanner_m'][0]=.005
    if bad=='mrd_bytes': (folder/'rawdata/acquisition.mrd').write_bytes(b'tampered')
    if bad=='mrd_link': acq['files_sha256']['acquisition.mrd']='0'*64
    if bad=='recon_hash': recon['execution_sha256']='0'*64
    if bad=='recon_scope': recon['geometry_scope']='patient'
    if bad=='reference_fov': recon['reference_fov_mm'][0]+=1
    if bad=='missing_group': recon['groups'].pop()
    if bad=='swapped_slc': row['slc']=0
    if bad=='axis_order': row['image_axis_order']='read_phase'
    if bad=='matrix': row['recon_matrix']=[4,8,1]
    if bad=='frame': row['logical_to_scanner']=loc.FRAMES[2].tolist()
    if bad=='position': row['position_m']=[.005,0.,0.]
    if bad=='shape': row['image_shape']=[2,2]
    if bad=='result_path': scan.results[1].file_path='../outside.npy'
    if bad=='duplicate_viewer': scan.results[1].autoload_viewer=1
    if bad=='missing_image': image.unlink()
    if bad=='image_bytes': image.write_bytes(b'tampered')
    if bad=='image_value':
        value=np.load(image,allow_pickle=False); value[0,0]+=1; np.save(image,value,allow_pickle=False)
        row['files_sha256']['image_magnitude.npy']=digest(image)
    if bad=='symlink_image':
        target=tmp_path/'outside.npy'; image.rename(target); image.symlink_to(target)
    if bad=='symlink_dir':
        target=tmp_path/'outside'; image.parent.rename(target); image.parent.symlink_to(target,target_is_directory=True)
    if bad=='complex_bytes': (output/'coronal/image_complex.npy').write_bytes(b'tampered')
    write_json(folder/'rawdata/acquisition.json',acq); write_json(output/'reconstruction.json',recon)
    with pytest.raises((ImportRejected,ValueError,AssertionError)):
        read(completed,**kwargs)


class FakeViewer:
    def __init__(self): self.plane=None; self.cleared=0; self.fail=False
    def clear_planning_context(self): pass
    def clear_reconstruction_overlay_context(self): pass
    def view_data(self,*args): self.plane=None; self.cleared+=1
    def load_imported_localizer_plane(self,plane,fov,task):
        if self.fail: raise RuntimeError('render failure')
        self.plane=plane


class Fake3D:
    def __init__(self): self.images=None; self.context=None
    def set_planning_context(self,state,fov,show_fov=True): self.context=(state,fov,show_fov)
    def set_localizer_images(self,images): self.images=images
    def clear_planning_context(self): self.context=None; self.images=None


def fake_examination():
    button=NS(enabled=True); button.setEnabled=lambda value:setattr(button,'enabled',value)
    return NS(viewer1=FakeViewer(),viewer2=FakeViewer(),viewer3=FakeViewer(),planning3d=Fake3D(),
        planning_scan_path='old',applyPlanningButton=button,set3Viewers=lambda:None)


def test_display_group_and_invalidation(completed,monkeypatch):
    reference=read(completed); root,folder,scan,*_=completed; window=fake_examination()
    monkeypatch.setattr(display,'read_completed_localizer_reference',lambda *a,**k:reference)
    display.show_imported_reference(window,folder,scan,completed_root=root,exam_id='exam')
    assert window._imported_localizer_reference is reference and window.planning_scan_path is None
    assert not window.applyPlanningButton.enabled and window.planning3d.context==(None,.064,False)
    for i,viewer in enumerate((window.viewer1,window.viewer2,window.viewer3)):
        assert viewer.plane is reference.planes[i]
        assert window.planning3d.images[i][1] is viewer.plane.image
    display.clear_imported_reference(window)
    assert window._imported_localizer_reference is None and window.planning3d.images is None
    assert all(v.plane is None and v.cleared==1 for v in (window.viewer1,window.viewer2,window.viewer3))
    display.clear_imported_reference(window)  # legacy/no-reference display untouched
    assert window.viewer1.cleared==1


def test_invalid_new_source_keeps_previous_view(completed,monkeypatch):
    reference=read(completed); root,folder,scan,*_=completed; window=fake_examination()
    monkeypatch.setattr(display,'read_completed_localizer_reference',lambda *a,**k:reference)
    display.show_imported_reference(window,folder,scan,completed_root=root,exam_id='exam')
    def fail(*a,**k): raise ImportRejected('bad new source')
    monkeypatch.setattr(display,'read_completed_localizer_reference',fail)
    with pytest.raises(ImportRejected): display.show_imported_reference(window,folder,scan,completed_root=root,exam_id='exam')
    assert window._imported_localizer_reference is reference and window.viewer1.plane is reference.planes[0]


def test_partial_render_is_not_a_reference(completed,monkeypatch):
    reference=read(completed); root,folder,scan,*_=completed; window=fake_examination()
    monkeypatch.setattr(display,'read_completed_localizer_reference',lambda *a,**k:reference)
    window.viewer2.fail=True
    with pytest.raises(RuntimeError): display.show_imported_reference(window,folder,scan,completed_root=root,exam_id='exam')
    assert window._imported_localizer_reference is None and window.planning3d.images is None
    assert all(v.plane is None for v in (window.viewer1,window.viewer2,window.viewer3))


def test_qt_viewer_and_3d_transform(completed):
    from PyQt5.QtWidgets import QApplication
    from PyQt5.QtGui import QVector3D
    from services.ui.viewerwidget import ViewerWidget
    from services.ui.planning3dwidget import Planning3DWidget
    app=QApplication.instance() or QApplication([])
    reference=read(completed); viewer=ViewerWidget()
    try:
        for plane in reference.planes:
            viewer.load_imported_localizer_plane(plane,reference.reference_fov_m,completed[2])
            name,image,g=viewer.get_localizer_plane_image()
            assert name==plane.name and g is plane.geometry and viewer.viewer_mode=='image'
            assert viewer.fov_roi is None and viewer.shim_roi is None and viewer.planning_state is None
            assert not viewer.widget.getView().state['yInverted']
            np.testing.assert_array_equal(viewer.widget.image,plane.image)
            np.testing.assert_array_equal(image,plane.image)
            transform=Planning3DWidget._localizer_image_transform(g)
            # The existing GL texture transform places the same voxel centres
            # as the 2D reference. No need to create an OpenGL context offscreen.
            for x,y in ((.5,.5),(g.columns//2+.5,g.rows//2+.5),(g.columns-.5,g.rows-.5)):
                observed=transform.map(QVector3D(x,y,0.))
                np.testing.assert_allclose([observed.x(),observed.y(),observed.z()],
                    g.image_xy_to_scanner_m([x,y]),rtol=0,atol=1e-8)
        viewer.view_data('','empty',None)
        assert viewer.get_localizer_plane_image() is None
    finally: viewer.close()
