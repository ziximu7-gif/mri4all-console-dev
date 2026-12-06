"""VM native input/renderer/session regression tests.

Actual Qt and physical viewers where feasible; no offscreen GL context needed.
The existing draft fixture has synthetic compiler/reference data. The real
pinned Pulseq tests remain in test_planned_snapshot.py; Koma is b3c.
"""
from types import SimpleNamespace as NS, MethodType
import numpy as np
import pytest
from common.geometry import scan_geometry_box_corners_scanner_m
from services.ui.pulseq_pose_drag import plane_gesture
from test_localizer_reference import completed
from test_planned_snapshot import staging
from test_planned_task import draft
from test_pulseq_planning_ui import session_factory, dialog_fixture
from test_pulseq_planning import hashes, TILT


def _callbacks():
    seen={'begin':0,'end':0,'poses':[],'errors':[]}
    def begin():
        seen['begin']+=1
        return True
    def propose(center,frame): seen['poses'].append((center,frame))
    def end(): seen['end']+=1
    return seen,dict(begin=begin,propose=propose,end=end,error=seen['errors'].append)


def test_qt_actual_plane_adapter_geometry_and_mouse_events(session_factory,monkeypatch):
    from PyQt5.QtCore import QEvent, QPointF, Qt
    from PyQt5.QtGui import QMouseEvent
    from PyQt5.QtWidgets import QApplication
    from services.ui.viewerwidget import ViewerWidget
    from services.ui.pulseq_drag_adapter import PlaneDragAdapter
    app=QApplication.instance() or QApplication([])
    _,open_session=session_factory; session=open_session(); geom=session.geometry
    for plane in session.reference.planes:
        viewer=ViewerWidget()
        try:
            viewer.resize(640,480)
            viewer.load_imported_localizer_plane(plane,session.reference.reference_fov_m,None)
            viewer.show_imported_planning_geometry(geom)
            viewer.show(); app.processEvents()
            seen,callbacks=_callbacks()
            adapter=PlaneDragAdapter(viewer,**callbacks)
            # The offscreen Qt platform need not implement native OS mouse
            # grabs. The real filter still receives press/move/release below.
            monkeypatch.setattr(adapter.surface,'grabMouse',lambda:None)
            adapter.show_geometry(geom); adapter.set_enabled(True)
            app.processEvents()
            expected=plane.geometry.scanner_to_image_xy(geom.center_scanner_m)
            np.testing.assert_array_equal(adapter.positions['translate'],expected)
            assert all(item.isVisible() for item in adapter.markers.values())
            assert viewer.fov_roi is None and viewer.shim_roi is None and viewer.planning_state is None
            start=adapter._screen(expected)
            end=adapter._screen(expected+np.array([.3,-.25]))
            assert adapter.hit(start)=='translate'
            # Exact actual pixel/physical mapping, independent of screen zoom.
            np.testing.assert_allclose(adapter._image(start),expected,rtol=0,atol=1e-8)
            c,r=adapter.make_gesture('translate',start)(end)
            g=plane.geometry
            delta=.3*g.width_m/g.columns*g.horizontal_scanner-.25*g.height_m/g.rows*g.vertical_scanner
            np.testing.assert_allclose(c,geom.center_scanner_m+delta,rtol=0,atol=2e-10)
            np.testing.assert_array_equal(r,geom.rotation_local_to_scanner)
            # Deliver the native Qt events to the actual adapter; do not rely
            # on OS pointer position or an OpenGL context on the offscreen VM.
            def event(kind,xy,button,buttons):
                return QMouseEvent(kind,QPointF(float(xy[0]),float(xy[1])),button,buttons,Qt.NoModifier)
            press=event(QEvent.MouseButtonPress,start,Qt.LeftButton,Qt.LeftButton)
            move=event(QEvent.MouseMove,end,Qt.NoButton,Qt.LeftButton)
            release=event(QEvent.MouseButtonRelease,end,Qt.LeftButton,Qt.NoButton)
            assert adapter.eventFilter(adapter.surface,press)
            assert adapter.eventFilter(adapter.surface,move)
            assert adapter.eventFilter(adapter.surface,release)
            assert seen['begin']==seen['end']==1 and not seen['errors']
            np.testing.assert_allclose(seen['poses'][-1][0],geom.center_scanner_m+delta,rtol=0,atol=2e-10)
            adapter.set_enabled(False)
            assert not any(item.isVisible() for item in adapter.markers.values())
            assert not adapter.eventFilter(adapter.surface,press)
            np.testing.assert_array_equal(viewer.widget.image,plane.image)
        finally:
            viewer.close(); app.processEvents()


@pytest.mark.parametrize('signature',['old','new'])
def test_qt_camera_adapter_uses_actual_projection_matrices(signature):
    from PyQt5.QtGui import QMatrix4x4
    from services.ui.pulseq_drag_adapter import camera_from_view
    view=QMatrix4x4();view.translate(0.,0.,-.35)
    projection=QMatrix4x4();projection.perspective(40.,1.5,.001,10.)
    base=NS(width=lambda:600,height=lambda:400,opts={'viewport':None},
            getViewport=lambda:(0,0,1200,800),viewMatrix=lambda:view)
    if signature=='new':
        def project(region,viewport):
            assert region==viewport==(0,0,1200,800)
            return projection
    else:
        def project(region=None):
            assert region==(0,0,1200,800)
            return projection
    base.projectionMatrix=project
    camera=camera_from_view(base)
    np.testing.assert_allclose(camera.project([0.,0.,0.]),[300.,200.],rtol=0,atol=1e-10)
    target=np.array([.01,-.02,.003]);xy=camera.project(target)
    p,v=camera.ray(xy)
    assert np.linalg.norm(np.cross(target-p,v))<1e-10
    base.opts['viewport']=(0,0,300,200)
    with pytest.raises(ValueError,match='Cropped'):
        camera_from_view(base)


def test_qt_native_3d_renderer_reuses_move_corner_items_never_faces(session_factory):
    from services.ui.planning3dwidget import Planning3DWidget as W
    _,open_session=session_factory;geom=open_session().geometry
    class Item:
        def __init__(self): self.visible=False;self.calls=[]
        def show(self): self.visible=True
        def hide(self): self.visible=False
        def setData(self,**kwargs): self.calls.append(kwargs)
        def setMeshData(self,**kwargs): self.calls.append(kwargs)
        def setTransform(self,transform): self.calls.append(transform)
    widget=NS(planning_state=None,planning_editable=False,reference_fov_m=.08,
        localizer_image_items=[1,2,3],_imported_planning_geometry=None,_imported_drag_enabled=False,
        fov_wireframe_item=Item(),fov_wireframe_ghost_item=Item(),
        fov_corner_handle_items={f'corner_{i}':Item() for i in range(8)},
        fov_face_handle_items={key:Item() for key,*_ in W.FOV_FACE_HANDLE_SPECS},
        fov_move_handle_items={key:Item() for key,*_ in W.FOV_MOVE_HANDLE_SPECS},
        fov_move_axis_items={key:Item() for key,*_ in W.FOV_MOVE_HANDLE_SPECS},
        fov_face_handle_positions_scanner_m={},
        FOV_FACE_HANDLE_SPECS=W.FOV_FACE_HANDLE_SPECS,FOV_MOVE_HANDLE_SPECS=W.FOV_MOVE_HANDLE_SPECS,
        FOV_MOVE_ARROW_LENGTH_M=W.FOV_MOVE_ARROW_LENGTH_M)
    for name in ('show_imported_planning_geometry','_draw_fov_wireframe','refresh_planning_geometry',
                 '_draw_fov_handles','_hide_imported_drag_handles','set_imported_drag_enabled',
                 'set_imported_resize_enabled'):
        setattr(widget,name,MethodType(getattr(W,name),widget))
    widget.show_imported_planning_geometry(geom); widget.set_imported_drag_enabled(True)
    assert not widget.planning_editable and widget.planning_state is None
    assert all(item.visible for item in widget.fov_corner_handle_items.values())
    assert all(item.visible for item in widget.fov_move_handle_items.values())
    assert all(item.visible for item in widget.fov_move_axis_items.values())
    assert not any(item.visible or item.calls for item in widget.fov_face_handle_items.values())
    np.testing.assert_array_equal(widget.fov_corner_positions_scanner_m,scan_geometry_box_corners_scanner_m(geom))
    length=max(.025,.20*float(max(geom.fov_local_m)))
    for key,axis,_ in W.FOV_MOVE_HANDLE_SPECS:
        np.testing.assert_array_equal(widget._fov_move_positions_scanner_m[key],geom.center_scanner_m+np.asarray(axis)*length)
    widget.set_imported_resize_enabled(True)
    expected_faces={key:(axis,sign) for key,axis,sign in W.FOV_FACE_HANDLE_SPECS if axis in (0,1)}
    assert len(expected_faces)==4 and set(widget.fov_face_handle_positions_scanner_m)==set(expected_faces)
    for key,item in widget.fov_face_handle_items.items():
        assert item.visible==(key in expected_faces)
        if key in expected_faces:
            axis,sign=expected_faces[key]
            np.testing.assert_allclose(widget.fov_face_handle_positions_scanner_m[key],
                geom.center_scanner_m+geom.rotation_local_to_scanner[:,axis]*geom.fov_local_m[axis]/2*sign,rtol=0,atol=1e-12)
    assert not any(i.visible for i in widget.fov_corner_handle_items.values())
    assert not any(i.visible for i in widget.fov_move_handle_items.values())
    widget.set_imported_resize_enabled(True,include_width=True)
    assert set(widget.fov_face_handle_positions_scanner_m)==set(widget.fov_face_handle_items)
    assert all(i.visible for i in widget.fov_face_handle_items.values())
    widget.set_imported_resize_enabled(True)
    assert set(widget.fov_face_handle_positions_scanner_m)==set(expected_faces)
    widget.set_imported_resize_enabled(False)
    assert not any(i.visible for i in widget.fov_face_handle_items.values())
    assert all(i.visible for i in widget.fov_corner_handle_items.values())
    widget.set_imported_drag_enabled(False)
    assert not widget._fov_move_positions_scanner_m and widget.fov_corner_positions_scanner_m is None
    assert not any(i.visible for i in widget.fov_corner_handle_items.values())
    assert not any(i.visible for i in widget.fov_move_handle_items.values())
    assert widget.fov_wireframe_item.visible
    # The shared helper must still support the existing legacy editable mode.
    widget.planning_editable=True;widget._draw_fov_handles(geom,native=False)
    assert all(item.visible and item.calls for item in widget.fov_face_handle_items.values())


def test_qt_drag_lifecycle_dirty_bounds_cancel(dialog_fixture):
    d,s,dialog=dialog_fixture;before=hashes(d.folder); original=s.plan
    assert all(adapter.enabled for adapter in dialog._drag_adapters)
    dialog.center_fields[0].setText('4.0')
    assert not any(adapter.enabled for adapter in dialog._drag_adapters)
    assert not dialog._begin_drag() and not dialog.apply_button.isEnabled()
    dialog.preview_button.click(); assert dialog._begin_drag()
    assert not dialog.apply_button.isEnabled() and not dialog.reset_button.isEnabled()
    assert not dialog.center_fields[0].isEnabled() and not dialog._begin_drag()
    dialog._apply();assert dialog._job is None
    # Actual session validation; only centre/frame changed in memory.
    c=np.array([.004,-.003,.005]);dialog._drag_pose(c,TILT)
    last=s.plan
    np.testing.assert_array_equal(last['target']['center_scanner_m'],c)
    assert last['source']==original['source'] and last['reference']==original['reference']
    assert all(adapter.geometry is dialog.planning3d.geometry for adapter in dialog._drag_adapters)
    assert float(dialog.center_fields[1].text())==-3.
    dialog._drag_pose([1.,0.,0.],TILT)
    assert s.plan==last and 'Last valid preview retained' in dialog.status.text()
    assert not dialog.apply_button.isEnabled()
    dialog._end_drag();assert dialog.apply_button.isEnabled()
    dialog.cancel_button.click();assert s.state=='closed'
    assert not any(adapter.enabled for adapter in dialog._drag_adapters)
    assert hashes(d.folder)==before


def test_qt_drag_commit_uses_same_task_and_never_schedules(dialog_fixture):
    from PyQt5.QtTest import QSignalSpy
    d,s,dialog=dialog_fixture;before=hashes(d.folder/'seq')
    assert dialog._begin_drag()
    geom=s.geometry;plane=s.reference.planes[0].geometry
    point=plane.scanner_to_image_xy(geom.center_scanner_m)
    drag=plane_gesture(geom,plane,'translate',point)
    c,r=drag(point+[.1,-.1])
    dialog._drag_pose(c,r);dialog._end_drag()
    assert dialog.apply_button.isEnabled() and s.plan['target']!=d.s.plan['target']
    accepted=QSignalSpy(dialog.accepted)
    dialog.apply_button.click()
    assert not any(adapter.enabled for adapter in dialog._drag_adapters)
    assert len(accepted)>0 or accepted.wait(15000)
    assert s.state=='committed' and d.reader(d.folder).id==d.original.id
    assert not (d.folder/'PREPARED').exists() and not (d.folder/'LOCK').exists()
    from sequence_backend.planned_snapshot import SOURCE_DIRECTORY
    assert hashes(d.folder/'seq'/SOURCE_DIRECTORY)==before


def test_qt_volume_adapter_on_existing_gl_camera_without_rendering(session_factory):
    from PyQt5.QtCore import QEvent, QPointF, Qt
    from PyQt5.QtGui import QMouseEvent
    from PyQt5.QtWidgets import QApplication
    from services.ui.planning3dwidget import PlanningGLViewWidget
    from services.ui.pulseq_drag_adapter import VolumeDragAdapter, camera_from_view
    app=QApplication.instance() or QApplication([])
    _,open_session=session_factory; geom=open_session().geometry
    view=PlanningGLViewWidget();view.resize(640,480)
    view.setCameraPosition(distance=.35,elevation=35.,azimuth=25.)
    flags=[];mode_flags=[];seen,callbacks=_callbacks();sizes=[]
    endpoint=geom.center_scanner_m+np.array([.025,0.,0.])
    widget=NS(view=view,_fov_move_positions_scanner_m={'move_x':endpoint},
              fov_corner_positions_scanner_m=None,
              fov_face_handle_positions_scanner_m={'face_x':geom.center_scanner_m},
              FOV_FACE_HANDLE_SPECS=(('face_read',0,1),('face_phase',1,1),('face_slice',2,1)),
              set_imported_drag_enabled=flags.append,set_imported_resize_enabled=mode_flags.append)
    try:
        adapter=VolumeDragAdapter(widget,resize=sizes.append,**callbacks)
        adapter.show_geometry(geom);adapter.set_enabled(True)
        cam=camera_from_view(view);start=cam.project(endpoint)
        end=cam.project(endpoint+np.array([.003,0.,0.]))
        assert adapter.hit(start)=='move_x'
        assert 'face_x' not in adapter._positions(cam)
        def event(kind,xy,button,buttons):
            return QMouseEvent(kind,QPointF(float(xy[0]),float(xy[1])),button,buttons,Qt.NoModifier)
        assert adapter.eventFilter(view,event(QEvent.MouseButtonPress,start,Qt.LeftButton,Qt.LeftButton))
        assert adapter.eventFilter(view,event(QEvent.MouseMove,end,Qt.NoButton,Qt.LeftButton))
        assert adapter.eventFilter(view,event(QEvent.MouseButtonRelease,end,Qt.LeftButton,Qt.NoButton))
        assert seen['begin']==seen['end']==1 and not seen['errors']
        np.testing.assert_allclose(seen['poses'][-1][0],geom.center_scanner_m+[.003,0.,0.],rtol=0,atol=2e-10)
        np.testing.assert_array_equal(seen['poses'][-1][1],geom.rotation_local_to_scanner)
        # Never instantiate a GL context for this test: the camera matrices
        # are real, the handle renderer is independently exercised above.
        widget.fov_corner_positions_scanner_m=scan_geometry_box_corners_scanner_m(geom)
        pos=adapter._positions(cam)
        corner=next(key for key in pos if key.startswith('corner_') and pos[key] is not None)
        gesture=adapter.make_gesture(corner,pos[corner])
        c,r=gesture(pos[corner]+[8.,-6.])
        np.testing.assert_array_equal(c,geom.center_scanner_m)
        np.testing.assert_allclose(r.T@r,np.eye(3),rtol=0,atol=2e-14)
        assert np.linalg.det(r)==pytest.approx(1.) and not np.array_equal(r,geom.rotation_local_to_scanner)
        adapter.set_enabled(False);assert flags==[True,False]
        # Same real camera and input filter; the original face renderer is
        # exercised separately. No legacy editable flag is used here.
        axis=geom.rotation_local_to_scanner[:,0]
        face=geom.center_scanner_m+axis*geom.fov_local_m[0]/2
        widget.fov_face_handle_positions_scanner_m={'face_read':face,
            'face_slice':geom.center_scanner_m+geom.rotation_local_to_scanner[:,2]*geom.fov_local_m[2]/2}
        adapter.set_resize_mode(True);adapter.set_enabled(True)
        assert mode_flags==[True] and set(adapter._positions(cam))=={'face_read'}
        start=cam.project(face);end=cam.project(face+axis*.002)
        assert adapter.hit(start)=='face_read'
        assert adapter.eventFilter(view,event(QEvent.MouseButtonPress,start,Qt.LeftButton,Qt.LeftButton))
        assert adapter.eventFilter(view,event(QEvent.MouseMove,end,Qt.NoButton,Qt.LeftButton))
        assert adapter.eventFilter(view,event(QEvent.MouseButtonRelease,end,Qt.LeftButton,Qt.NoButton))
        expected=geom.fov_local_m[:2].copy();expected[0]+=.004
        np.testing.assert_allclose(sizes[-1],expected,rtol=0,atol=1e-12)
        assert seen['begin']==seen['end']==2 and not seen['errors']
        adapter.set_enabled(False)
    finally:
        view.close();app.processEvents()


@pytest.mark.parametrize('axis_index',[0,2],ids=['read','rf_width'])
def test_qt_actual_plane_resize_adapter_uses_existing_filter(session_factory,monkeypatch,axis_index):
    from PyQt5.QtCore import QEvent, QPointF, Qt
    from PyQt5.QtGui import QMouseEvent
    from PyQt5.QtWidgets import QApplication
    from services.ui.viewerwidget import ViewerWidget
    from services.ui.pulseq_drag_adapter import PlaneDragAdapter
    app=QApplication.instance() or QApplication([])
    _,opened=session_factory; session=opened();geom=session.geometry
    # The reference images may have signed/oblique frames. No plane is
    # required to be parallel to the prescribed read/phase plane. Choose
    # the largest projected read/phase area (independent of handle code).
    # This avoids coincident projected axes in an edge-on view.
    def projected_area(p):
        g=p.geometry
        return abs(float(np.dot(np.cross(g.horizontal_scanner,g.vertical_scanner),
                                geom.rotation_local_to_scanner[:,2])))
    planes=session.reference.planes
    assert len(planes)==3, 'Expected all three reference planes'
    axis=geom.rotation_local_to_scanner[:,axis_index]
    if axis_index==0:
        plane=max(planes,key=projected_area)
    else:
        plane=max(planes,key=lambda p:np.hypot(axis@p.geometry.horizontal_scanner,axis@p.geometry.vertical_scanner))
    g=plane.geometry
    projected=np.array([np.dot(g.horizontal_scanner,axis),np.dot(g.vertical_scanner,axis)])
    assert np.linalg.norm(projected)>=.25, 'No well-conditioned resize projection'
    viewer=ViewerWidget();seen,callbacks=_callbacks();sizes=[]
    try:
        viewer.resize(640,480);viewer.load_imported_localizer_plane(plane,session.reference.reference_fov_m,None)
        viewer.show_imported_planning_geometry(geom);viewer.show();app.processEvents()
        adapter=PlaneDragAdapter(viewer,resize=sizes.append,resize_width=axis_index==2,**callbacks)
        monkeypatch.setattr(adapter.surface,'grabMouse',lambda:None)
        adapter.show_geometry(geom);adapter.set_enabled(True);adapter.set_resize_mode(True)
        assert not adapter.markers['translate'].isVisible() and not adapter.markers['rotate'].isVisible()
        handle=f'resize_{axis_index}_1';assert adapter.markers[handle].isVisible()
        face=geom.center_scanner_m+axis*geom.fov_local_m[axis_index]/2
        expected_xy=g.scanner_to_image_xy(face)
        np.testing.assert_allclose(adapter.positions[handle],expected_xy,rtol=0,atol=1e-10)
        start=adapter._screen(expected_xy)
        end=adapter._screen(g.scanner_to_image_xy(face+axis*.002))
        assert adapter.hit(start)==handle
        def event(kind,xy,button,buttons):
            return QMouseEvent(kind,QPointF(float(xy[0]),float(xy[1])),button,buttons,Qt.NoModifier)
        assert adapter.eventFilter(adapter.surface,event(QEvent.MouseButtonPress,start,Qt.LeftButton,Qt.LeftButton))
        assert adapter.eventFilter(adapter.surface,event(QEvent.MouseMove,end,Qt.NoButton,Qt.LeftButton))
        assert adapter.eventFilter(adapter.surface,event(QEvent.MouseButtonRelease,end,Qt.LeftButton,Qt.NoButton))
        assert seen['begin']==seen['end']==1 and not seen['errors'] and not seen['poses']
        expected=(geom.fov_local_m if axis_index==2 else geom.fov_local_m[:2]).copy();expected[axis_index]+=.004
        np.testing.assert_allclose(sizes[-1],expected,rtol=0,atol=1e-12)
        adapter.set_resize_mode(False);assert adapter.markers['translate'].isVisible()
        assert not any(item.isVisible() for key,item in adapter.markers.items() if key.startswith('resize_'))
    finally:
        viewer.close();app.processEvents()
