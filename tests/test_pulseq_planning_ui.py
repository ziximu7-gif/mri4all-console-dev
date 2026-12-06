"""Rigid-pose GUI controller and physical preview regressions.

The draft fixture exercises the real snapshot/receipt readers, revision and
Linux exchange, with explicitly synthetic compilation/reference data. The
extended real cases in test_planned_snapshot.py use the pinned Pulseq compiler.
Qt dialog tests replace only the display widgets; the 2D projection test uses
an actual ViewerWidget. No offscreen OpenGL rendering is required.
"""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace as NS, MethodType

import numpy as np
import pytest

from common import planned_task, pulseq_planning as planning
from common.geometry import (planning_euler_to_matrix, project_box_edges_to_plane_scanner_m,
                             scan_geometry_box_edges_scanner_m)
from sequence_backend import planned_execution as compiler, planned_snapshot as ps
from sequence_backend.registry import ImportRejected
from sequence_backend.snapshot import read_snapshot
from services.ui import pulseq_planning as ui
from test_localizer_reference import completed, read
from test_planned_snapshot import staging, write
from test_planned_task import draft
from test_pulseq_planning import hashes, TILT


@pytest.mark.parametrize('report,expected', [
    ({'metadata':{'recon_matrix':[8,6,1],'encoded_matrix':[16,6,1]}},True),
    ({'planning':{},'fov_position':{'status':'ok'}},True),
    ({'localizer_audit':{'profile':'grouped'},'metadata':{'recon_matrix':[8,6,1],'encoded_matrix':[16,6,1]}},False),
    ({'fov_position':{'status':'positioned'},'metadata':{'recon_matrix':[8,6,1],'encoded_matrix':[16,6,1]}},False),
    ({'metadata':{'recon_matrix':[8,6,4],'encoded_matrix':[16,6,4]}},False),
    ({'metadata':{'recon_matrix':[8,6,1]}},False),
    ({},False),
])
def test_action_routing_is_only_a_hint(report,expected):
    assert ui.can_offer_planning({'validation':report}) is expected


def _pose_plan(center,frame):
    return {'target':{'center_scanner_m':list(center),'logical_to_scanner':np.asarray(frame).tolist()}}


@pytest.mark.parametrize('frame',[np.eye(3), np.diag([1.,-1.,-1.]),
    np.array([[0.,0.,-1.],[0.,1.,0.],[1.,0.,0.]]), TILT,
    np.array([[0.,1.,0.],[0.,0.,1.],[1.,0.,0.]])],ids=['identity','signed','gimbal','oblique','permuted'])
def test_untouched_pose_components_never_roundtrip_through_fields(frame):
    plan=_pose_plan([.00314159265358979,-.004321987654321,.006123456789012],frame)
    center,angles=ui.pose_fields(plan)
    displayed_center=np.round(center,6); displayed_angles=np.round(angles,5)
    updated_center=displayed_center.copy(); updated_center[0]=4.2
    c,r=ui.pose_from_fields(plan,shown_center_mm=displayed_center,shown_angles_deg=displayed_angles,
                            center_mm=updated_center,angles_deg=displayed_angles)
    np.testing.assert_array_equal(r,frame)
    np.testing.assert_array_equal(c,[4.2/1000.,*plan['target']['center_scanner_m'][1:]])
    c,r=ui.pose_from_fields(plan,shown_center_mm=displayed_center,shown_angles_deg=displayed_angles,
                            center_mm=displayed_center,angles_deg=displayed_angles)
    np.testing.assert_array_equal(c,plan['target']['center_scanner_m'])
    np.testing.assert_array_equal(r,frame)


def test_explicit_euler_edit_uses_existing_sign_and_order():
    plan=_pose_plan([0.,0.,.004],TILT)
    center,angles=ui.pose_fields(plan)
    c,r=ui.pose_from_fields(plan,shown_center_mm=center,shown_angles_deg=angles,
                            center_mm=center,angles_deg=[20.,-30.,40.])
    np.testing.assert_array_equal(c,[0.,0.,.004])
    np.testing.assert_allclose(r,planning_euler_to_matrix(20.,-30.,40.),rtol=0,atol=1e-14)
    np.testing.assert_allclose(r.T@r,np.eye(3),rtol=0,atol=1e-14)
    assert np.linalg.det(r)==pytest.approx(1.)


@pytest.mark.parametrize('bad',[[1.,2.],[0.,np.nan,1.],[0.,np.inf,1.]])
def test_nonfinite_or_malformed_numeric_fields_rejected(bad):
    plan=_pose_plan([0.,0.,0.],np.eye(3))
    with pytest.raises(ImportRejected):
        ui.pose_from_fields(plan,shown_center_mm=[0.,0.,0.],shown_angles_deg=[0.,0.,0.],
                            center_mm=bad,angles_deg=[0.,0.,0.])


@pytest.fixture
def session_factory(draft,monkeypatch):
    d=draft
    def initial(folder,**args):
        assert Path(folder)==d.folder
        assert Path(args['queue_root'])==d.s.args['queue_root']
        assert Path(args['completed_root'])==d.s.args['completed_root'] and args['exam_id']=='exam'
        active=read_snapshot(d.folder/'seq')
        return deepcopy(active['validation']['planning']['plan'] if 'planning' in active['validation'] else d.s.plan)
    # This fixture has synthetic sequence bytes. Only source compilation is
    # doubled by the existing draft fixture; do not mock revision or commit.
    monkeypatch.setattr(compiler,'initial_plan',initial)
    return d, lambda:ui.PlanningSession.open(d.folder,exam_id='exam',scan_id=d.original.id)


def test_session_cancel_and_independent_in_memory_edits(session_factory):
    d,open_session=session_factory; before=hashes(d.folder); ref=hashes(d.s.refdir)
    first,second=open_session(),open_session(); original=second.plan
    first.update_pose(center_m=[.004,-.003,.005],frame=TILT)
    assert second.plan==original and first.plan!=original
    geometry=first.geometry
    np.testing.assert_array_equal(geometry.fov_local_m,[.06,.052,.0078])
    leaked=first.plan; leaked['target']['center_scanner_m'][0]=99
    assert first.plan['target']['center_scanner_m'][0]==.004
    first.reset(); assert first.plan==original
    first.cancel(); assert first.state=='closed'
    with pytest.raises(ImportRejected): first.commit()
    second.cancel()
    assert hashes(d.folder)==before and hashes(d.s.refdir)==ref


@pytest.mark.parametrize('center,frame', [([np.nan,0.,0.],np.eye(3)),
    ([.1,0.,0.],np.eye(3)),([0.,0.,0.],np.diag([1.,1.,-1.])),
    ([0.,0.,0.],np.ones((3,3)))])
def test_invalid_pose_leaves_previous_plan(session_factory,center,frame):
    d,open_session=session_factory; s=open_session(); before=hashes(d.folder); old=s.plan
    with pytest.raises(ImportRejected): s.update_pose(center_m=center,frame=frame)
    assert s.plan==old and hashes(d.folder)==before


def test_selected_id_and_revision_checked_during_open(session_factory,monkeypatch):
    d,_=session_factory
    with pytest.raises(ImportRejected,match='Selected ScanTask'):
        ui.PlanningSession.open(d.folder,exam_id='exam',scan_id='different')
    original=compiler.initial_plan
    def changed(*args,**kwargs):
        plan=original(*args,**kwargs)
        scan=d.reader(d.folder); scan.other['concurrent']=True
        write(d.folder/'scan.json',scan.model_dump())
        return plan
    monkeypatch.setattr(compiler,'initial_plan',changed)
    with pytest.raises(ImportRejected,match='changed while opening'):
        ui.PlanningSession.open(d.folder,exam_id='exam',scan_id=d.original.id)
    assert not (d.folder/'PREPARED').exists()


def test_apply_real_exchange_same_task_reopen_and_stale(session_factory):
    d,open_session=session_factory; before=hashes(d.folder/'seq'); ref=hashes(d.s.refdir)
    a,b=open_session(),open_session()
    a.update_pose(center_m=[.004,-.003,.005],frame=TILT)
    result=a.commit(); saved=d.reader(d.folder)
    assert a.state=='committed' and saved.id==d.original.id and saved.scan_number==d.original.scan_number
    assert saved.pulseq.status=='validated_draft' and saved.pulseq.koma_preview is None
    assert planned_task.require_committed_plan(d.folder,saved,result)['plan']==a.plan
    assert hashes(d.folder/'seq'/ps.SOURCE_DIRECTORY)==before
    assert not (d.folder/'PREPARED').exists() and not (d.folder/'LOCK').exists()
    after=hashes(d.folder)
    with pytest.raises(ImportRejected): a.commit()
    with pytest.raises(ImportRejected,match='Stale planning draft revision'): b.commit()
    assert b.state=='invalidated' and hashes(d.folder)==after
    reopened=open_session(); assert reopened.plan==a.plan
    reopened.update_pose(center_m=[.003,-.002,.004],frame=TILT)
    reopened.commit()
    assert hashes(d.folder/'seq'/ps.SOURCE_DIRECTORY)==before and hashes(d.s.refdir)==ref
    assert not (d.folder/'PREPARED').exists()


@pytest.mark.parametrize('failure',['compiler','reference'])
def test_apply_rejection_keeps_editable_unmodified_draft(session_factory,failure):
    d,open_session=session_factory; s=open_session(); before=hashes(d.folder)
    d.s.state['bad']=failure
    with pytest.raises(ImportRejected): s.commit()
    assert s.state=='editing' and hashes(d.folder)==before
    assert not (d.folder/'PREPARED').exists() and not (d.folder/'LOCK').exists()
    d.s.state['bad']=None
    s.commit(); assert s.state=='committed'


def test_late_unknown_commit_error_requires_reopen(session_factory,monkeypatch):
    d,open_session=session_factory; s=open_session()
    real=planned_task.commit_plan
    def late_error(*args,**kwargs):
        real(*args,**kwargs)
        raise OSError('synthetic error after publication')
    monkeypatch.setattr(planned_task,'commit_plan',late_error)
    with pytest.raises(OSError,match='after publication'): s.commit()
    assert s.state=='invalidated'
    with pytest.raises(ImportRejected): s.commit()
    assert not (d.folder/'PREPARED').exists()
    assert open_session().plan==s.plan


def test_qt_native_projection_uses_signed_image_geometry(session_factory):
    from PyQt5.QtWidgets import QApplication
    from services.ui.viewerwidget import ViewerWidget
    app=QApplication.instance() or QApplication([])
    _,open_session=session_factory; s=open_session(); geom=s.geometry
    viewer=ViewerWidget()
    try:
        for plane in s.reference.planes:
            viewer.load_imported_localizer_plane(plane,s.reference.reference_fov_m,None)
            viewer.show_imported_planning_geometry(geom)
            expected=plane.geometry.scanner_to_image_xy(project_box_edges_to_plane_scanner_m(geom,plane.geometry))
            x,y=viewer.fov_projection_item.getData()
            points=np.column_stack((x,y))
            np.testing.assert_allclose(points[np.all(np.isfinite(points),axis=1)],expected.reshape(-1,2),atol=1e-9,rtol=0)
            assert viewer.fov_roi is None and viewer.shim_roi is None and viewer.planning_state is None
            np.testing.assert_array_equal(viewer.widget.image,plane.image)
            viewer.clear_planning_context()
            assert viewer.fov_projection_item is None and viewer.fov_intersection_item is None
        with pytest.raises(ValueError): viewer.show_imported_planning_geometry(geom)
    finally: viewer.close()


def test_qt_3d_native_wireframe_without_opengl_context(session_factory):
    from services.ui.planning3dwidget import Planning3DWidget as W
    _,open_session=session_factory; geom=open_session().geometry
    class Item:
        def __init__(self): self.visible=True; self.data=None
        def setData(self,**kwargs): self.data=kwargs
        def show(self): self.visible=True
        def hide(self): self.visible=False
    widget=NS(planning_state=None,planning_editable=False,reference_fov_m=.08,
              localizer_image_items=[1,2,3],_imported_planning_geometry=None,
              fov_wireframe_item=Item(),fov_wireframe_ghost_item=Item(),
              fov_corner_handle_items={'corner':Item()},fov_face_handle_items={'face':Item()},
              fov_move_handle_items={'move':Item()},fov_move_axis_items={'axis':Item()})
    for name in ('show_imported_planning_geometry','_draw_fov_wireframe',
                 '_hide_imported_drag_handles','refresh_planning_geometry'):
        setattr(widget,name,MethodType(getattr(W,name),widget))
    widget.show_imported_planning_geometry(geom)
    assert widget._imported_planning_geometry is geom
    expected=scan_geometry_box_edges_scanner_m(geom).reshape(-1,3)
    np.testing.assert_array_equal(widget.fov_wireframe_item.data['pos'],expected)
    np.testing.assert_array_equal(widget.fov_wireframe_ghost_item.data['pos'],expected)
    assert widget.fov_wireframe_item.visible
    for group in (widget.fov_corner_handle_items,widget.fov_face_handle_items,
                  widget.fov_move_handle_items,widget.fov_move_axis_items):
        assert not any(item.visible for item in group.values())
    widget.refresh_planning_geometry()
    np.testing.assert_array_equal(widget.fov_wireframe_item.data['pos'],expected)
    with pytest.raises(ValueError): W.set_planning_editable(widget,True)


@pytest.fixture
def dialog_fixture(session_factory,monkeypatch):
    from PyQt5.QtWidgets import QApplication, QWidget
    from services.ui import pulseq_planning_dialog as dlg
    app=QApplication.instance() or QApplication([])
    class Viewer(QWidget):
        def load_imported_localizer_plane(self,plane,reference_fov_m,scan): self.plane=plane
        def show_imported_planning_geometry(self,geometry): self.geometry=geometry
    class View3D(QWidget):
        def __init__(self): super().__init__(); self.view=QWidget(self)
        def set_planning_context(self,*args,**kwargs): pass
        def set_localizer_images(self,images): self.images=images
        def show_imported_planning_geometry(self,geometry): self.geometry=geometry
    class Drag:
        def __init__(self,viewer,**callbacks): self.enabled=False; self.callbacks=callbacks
        def set_enabled(self,value): self.enabled=bool(value)
        def show_geometry(self,geometry): self.geometry=geometry
        def set_resize_mode(self,enabled): self.resize_mode=bool(enabled)
    monkeypatch.setattr(dlg,'ViewerWidget',Viewer)
    monkeypatch.setattr(dlg,'Planning3DWidget',View3D)
    monkeypatch.setattr(dlg,'PlaneDragAdapter',Drag)
    monkeypatch.setattr(dlg,'VolumeDragAdapter',Drag)
    d,open_session=session_factory; s=open_session()
    dialog=dlg.PlanningDialog(d.folder,exam_id='exam',scan_id=d.original.id)
    dialog._load_session(s)
    try: yield d,s,dialog
    finally:
        # Never destroy a running QThread, even if an assertion fails.
        if dialog._job is not None:
            dialog._job.wait(); app.processEvents()
        dialog.close(); app.processEvents()


def test_qt_dirty_input_invalid_preview_cancel(dialog_fixture):
    d,s,dialog=dialog_fixture; before=hashes(d.folder); original=s.plan
    assert dialog.apply_button.isEnabled() and len(dialog.viewers)==3
    dialog.center_fields[0].setText('nan')
    assert not dialog.apply_button.isEnabled()
    dialog.preview_button.click()
    assert not dialog.apply_button.isEnabled() and s.plan==original
    dialog.center_fields[0].setText('4.0')
    dialog.preview_button.click()
    assert dialog.apply_button.isEnabled() and s.plan['target']['center_scanner_m'][0]==.004
    assert all(v.geometry is dialog.planning3d.geometry for v in dialog.viewers)
    dialog.reset_button.click(); assert s.plan==original
    dialog.cancel_button.click(); assert s.state=='closed' and hashes(d.folder)==before


def test_qt_apply_worker_commits_without_scheduling(dialog_fixture):
    from PyQt5.QtTest import QSignalSpy
    d,s,dialog=dialog_fixture
    dialog.center_fields[0].setText('4.0'); dialog.preview_button.click()
    accepted=QSignalSpy(dialog.accepted)
    dialog.apply_button.click()
    assert not dialog.cancel_button.isEnabled()
    dialog.reject()  # a commit in progress cannot be interrupted by Esc
    assert len(accepted)>0 or accepted.wait(15000)
    assert s.state=='committed' and dialog._job is None
    saved=d.reader(d.folder)
    assert saved.id==d.original.id and saved.pulseq.koma_preview is None
    assert not (d.folder/'PREPARED').exists() and not (d.folder/'LOCK').exists()


def test_qt_render_failure_cannot_apply(dialog_fixture,monkeypatch):
    d,s,dialog=dialog_fixture; before=hashes(d.folder)
    def fail(*args): raise RuntimeError('synthetic display failure')
    monkeypatch.setattr(dialog.viewers[1],'show_imported_planning_geometry',fail)
    dialog.center_fields[0].setText('4.0'); dialog.preview_button.click()
    assert s.state=='closed' and not dialog.apply_button.isEnabled()
    assert hashes(d.folder)==before


@pytest.mark.parametrize('bad',[[0.,20.],[-1.,20.],[np.nan,20.],[20.,np.inf],[20.]])
def test_invalid_size_fields_do_not_produce_prescription(bad):
    p={'source':{'recon_fov_m':[.06,.052,.01]},'target':{}}
    with pytest.raises(ImportRejected):
        ui.size_from_fields(p,shown_mm=[60.,52.],entered_mm=bad)


def test_size_fields_preserve_untouched_binary_value():
    p={'source':{'recon_fov_m':[.060000000000003,.05123456789123,.01]},'target':{}}
    size=ui.size_from_fields(p,shown_mm=[60.,51.2345678912],entered_mm=[70.,51.2345678912])
    np.testing.assert_array_equal(size,[.07,.05123456789123])
    p['target']['read_phase_fov_m']=[.055,.0520000000000003]
    np.testing.assert_array_equal(ui.size_from_fields(p,shown_mm=[55.,52.],entered_mm=[55.,52.]),p['target']['read_phase_fov_m'])


def test_qt_size_preview_drag_limits_reset_cancel(dialog_fixture):
    from sequence_backend.inplane_scaling import GradientLimits
    d,s,dialog=dialog_fixture; before=hashes(d.folder); original=s.plan
    g=s.geometry; old_width=g.fov_local_m[2]
    # No-op fields keep the v1 controller/commit path.
    dialog.preview_button.click(); assert not s.is_sized
    dialog.size_fields[0].setText('70')
    assert not dialog.apply_button.isEnabled() and not dialog.resize_mode.isEnabled()
    dialog.preview_button.click(); assert s.is_sized
    assert s.plan['target']['read_phase_fov_m']==[.07,.052]
    assert not dialog.apply_button.isEnabled()  # explicit budget missing
    assert s.geometry.fov_local_m[2]==old_width
    dialog.limit_fields[0].setText('1000000');dialog.limit_fields[1].setText('10000000000')
    dialog.preview_button.click()
    assert s.offline_limits==GradientLimits(1e6,1e10) and dialog.apply_button.isEnabled()
    dialog.resize_mode.setChecked(True)
    assert all(adapter.resize_mode for adapter in dialog._drag_adapters)
    assert dialog._begin_drag() and not dialog.resize_mode.isEnabled()
    prior=s.plan; dialog._drag_size([.071,.054]); last=s.plan
    assert last['source']==original['source'] and last['reference']==original['reference']
    assert last['target']['center_scanner_m']==prior['target']['center_scanner_m']
    assert last['target']['logical_to_scanner']==prior['target']['logical_to_scanner']
    assert last['target']['read_phase_fov_m']==[.071,.054]
    assert all(v.geometry is dialog.planning3d.geometry for v in dialog.viewers)
    dialog._drag_size([-.01,.054]); assert s.plan==last and 'Last valid preview retained' in dialog.status.text()
    dialog._end_drag(); assert dialog.apply_button.isEnabled()
    dialog.resize_mode.setChecked(False)
    assert not any(adapter.resize_mode for adapter in dialog._drag_adapters)
    dialog.limit_fields[1].setText('nan');dialog.preview_button.click()
    assert not dialog.apply_button.isEnabled() and s.plan==last
    dialog.reset_button.click(); assert s.plan==original and s.offline_limits is None
    assert dialog.apply_button.isEnabled()
    dialog.cancel_button.click(); assert s.state=='closed' and hashes(d.folder)==before


@pytest.mark.parametrize('bad',[0.,-1.,np.nan,np.inf])
def test_invalid_rf_width_numeric_input(bad):
    with pytest.raises(ImportRejected):ui.rf_width_from_field({},shown_mm=7.8,entered_mm=bad)


def test_rf_width_field_preserves_untouched_precision():
    assert ui.rf_width_from_field({},shown_mm=7.8,entered_mm=7.8) is None
    assert ui.rf_width_from_field({},shown_mm=7.8,entered_mm=6.4)==.0064


def test_rf_width_controller_preserves_source_and_rejects_noncentred(session_factory):
    from services.ui.pulseq_planning import PlanningSession
    d,open_session=session_factory;s=open_session();p=s.plan
    # Existing fixture may use a nonzero source centre. Use an isolated
    # in-memory plan with a verified centred source description for this test.
    p['source']['source_center_scanner_m']=[0.,0.,0.]
    local=PlanningSession(s.folder,s.exam_id,s.revision,p,s.reference)
    before=hashes(d.folder)
    t=p['target'];local.update_pose(center_m=t['center_scanner_m'],frame=t['logical_to_scanner'],target_rf_width_m=.0064)
    assert local.is_sized and local.geometry.fov_local_m[2]==.0064
    prior=local.plan;local.update_pose(center_m=t['center_scanner_m'],frame=t['logical_to_scanner'])
    assert local.plan==prior and local.plan['source']==p['source']
    with pytest.raises(ValueError):local.update_pose(center_m=t['center_scanner_m'],frame=t['logical_to_scanner'],target_rf_width_m=-1.)
    assert local.plan==prior
    local.reset();assert local.plan==p
    p['source']['source_center_scanner_m']=[0.,0.,.004]
    off=PlanningSession(s.folder,s.exam_id,s.revision,p,s.reference)
    assert not off.can_resize_rf_width
    with pytest.raises(ValueError,match='centred native slice'):
        off.update_pose(center_m=t['center_scanner_m'],frame=t['logical_to_scanner'],target_rf_width_m=.0064)
    assert off.plan==p and hashes(d.folder)==before



def test_qt_rf_width_numeric_and_drag_use_same_session(dialog_fixture):
    from services.ui.pulseq_planning import PlanningSession
    d,s,dialog=dialog_fixture; before=hashes(d.folder)
    plan=s.plan;plan['source']['source_center_scanner_m']=[0.,0.,.004]
    dialog.session=PlanningSession(s.folder,s.exam_id,s.revision,plan,s.reference,s.offline_limits)
    dialog._show_pose();assert not dialog.width_field.isEnabled()
    plan['source']['source_center_scanner_m']=[0.,0.,0.]
    dialog.session=local=PlanningSession(s.folder,s.exam_id,s.revision,plan,s.reference,s.offline_limits)
    dialog._show_pose();assert dialog.width_field.isEnabled()
    dialog.width_field.setText('6.4');assert not dialog.apply_button.isEnabled()
    dialog._preview();assert local.is_sized and local.plan['target']['target_rf_width_m']==.0064
    dialog.resize_mode.setChecked(True);assert dialog._begin_drag()
    geom=local.geometry;size=geom.fov_local_m.copy();size[2]+=.0002
    dialog._drag_size(size);assert local.plan['target']['target_rf_width_m']==size[2]
    np.testing.assert_array_equal(local.geometry.fov_local_m[:2],geom.fov_local_m[:2])
    dialog._end_drag();dialog._reset();assert local.plan==plan
    assert hashes(d.folder)==before
