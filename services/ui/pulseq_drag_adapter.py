"""Native physical pose handles for the existing MRI4ALL viewers.

No Box3D, resize ROI, legacy mutation, or sequence execution. Capture a
single gesture on press, propose absolute pose on move, release on finish.
The dialog/controller alone validates and accepts the proposed pose.
"""
from __future__ import annotations

import inspect
import logging
import numpy as np
import pyqtgraph as pg
from PyQt5.QtCore import QObject, QEvent, QPointF, Qt
from PyQt5.QtWidgets import QWidget

from services.ui.pulseq_pose_drag import (Camera, axis_gesture, nearest_handle,
    plane_gesture, plane_handles, trackball_gesture, resize_face_specs,
    plane_resize_handles, plane_resize_gesture, volume_resize_gesture)

log = logging.getLogger(__name__)


class _DragFilter(QObject):
    def __init__(self, surface, *, begin, propose, end, error, resize=None, resize_width=False):
        super().__init__(surface)
        self.surface = surface
        self._begin = begin
        self._propose = propose
        self._resize = resize
        self.resize_width = bool(resize_width)
        self.resize_mode = False
        self._end = end
        self._error = error
        self.enabled = False
        self._gesture = None
        self.geometry = None
        surface.installEventFilter(self)

    def set_enabled(self, enabled):
        enabled = bool(enabled)
        if enabled == self.enabled:
            return
        self.enabled = enabled
        if not enabled:
            self.finish()
        self._visibility(enabled)

    def set_resize_mode(self, enabled):
        enabled = bool(enabled)
        if enabled == self.resize_mode:
            return
        if enabled and self._resize is None:
            raise ValueError('Resize callback is not attached')
        if self._gesture is not None:
            raise ValueError('Finish the active drag before changing mode')
        self.resize_mode = enabled
        self._mode_changed()

    def _mode_changed(self):
        pass

    def finish(self):
        if self._gesture is None:
            return
        # Clear before releasing: UngrabMouse can be delivered recursively.
        self._gesture = None
        if QWidget.mouseGrabber() is self.surface:
            self.surface.releaseMouse()
        self._end()

    def _visibility(self, enabled):
        pass

    @staticmethod
    def _point(event):
        point = event.localPos()
        return np.array([point.x(),point.y()],dtype=float)

    def _move(self, xy):
        if self._gesture is not None:
            try:
                result = self._gesture(xy)
                if self.resize_mode:
                    self._resize(result)
                else:
                    self._propose(*result)
            except Exception as exc:
                # The last accepted physical pose stays on screen. Never
                # propagate an exception out of a Qt input callback.
                self._error(str(exc) or type(exc).__name__)

    def eventFilter(self, watched, event):
        if watched is not self.surface:
            return False
        kind = event.type()
        if self._gesture is not None:
            if kind in (QEvent.Hide,QEvent.WindowDeactivate,QEvent.UngrabMouse,QEvent.Resize):
                self.finish()
                return False
            if kind == QEvent.MouseMove:
                if event.buttons() & Qt.LeftButton:
                    self._move(self._point(event))
                else:
                    self.finish()
                return True
            if kind == QEvent.MouseButtonRelease:
                if event.button()==Qt.LeftButton:
                    self._move(self._point(event))
                    self.finish()
                return True
            if kind in (QEvent.MouseButtonPress,QEvent.MouseButtonDblClick,QEvent.Wheel):
                return True  # do not change camera/view while a gesture is active
        if (not self.enabled or self.geometry is None or kind != QEvent.MouseButtonPress
                or event.button()!=Qt.LeftButton or event.modifiers()!=Qt.NoModifier):
            return False
        try:
            xy = self._point(event)
            handle = self.hit(xy)
            if handle is None:
                return False  # existing pan/orbit/zoom/navigation
            gesture = self.make_gesture(handle,xy)
            if not self._begin():
                return True
            self._gesture = gesture
            if self.surface.isVisible():
                self.surface.grabMouse()
            return True
        except Exception as exc:
            self.finish()
            self._error(str(exc) or type(exc).__name__)
            return True


class PlaneDragAdapter(_DragFilter):
    """Two screen-size handles on an existing native ViewerWidget."""
    def __init__(self, viewer, **callbacks):
        viewbox = viewer.widget.getView()
        views = viewbox.scene().views()
        if len(views)!=1:
            raise ValueError('Expected one graphics viewport for a Localizer plane')
        plane = viewer.planning_image_plane
        if plane is None:
            raise ValueError('Missing actual Localizer plane geometry')
        super().__init__(views[0].viewport(), **callbacks)
        self.viewbox = viewbox
        self.graphics = views[0]
        self.plane = plane
        # A changing FOV overlay must not auto-range during a drag. Retain the
        # acquired image range; existing manual pan/zoom remains available.
        self.viewbox.disableAutoRange()
        self.markers = {}
        specs = [('translate','s','#ffe04b'),('rotate','o','#ffab40')]
        if self._resize is not None:
            specs.extend((name,'d','#55d9e8') for name,_,_ in resize_face_specs(include_width=self.resize_width))
        for name,symbol,color in specs:
            marker = pg.ScatterPlotItem(size=13,pxMode=True,symbol=symbol,
                                        pen=pg.mkPen(color,width=2),brush=pg.mkBrush(20,20,20,180))
            marker.setZValue(100)
            self.viewbox.addItem(marker,ignoreBounds=True)
            marker.hide()
            self.markers[name] = marker
        self.positions = {}

    def show_geometry(self, geometry):
        self.geometry = geometry
        self.positions = (plane_resize_handles(geometry,self.plane,include_width=self.resize_width) if self.resize_mode
                          else plane_handles(geometry,self.plane))
        for name,position in self.positions.items():
            self.markers[name].setData(x=[float(position[0])],y=[float(position[1])])
        self._visibility(self.enabled)

    def _mode_changed(self):
        if self.geometry is not None:
            self.show_geometry(self.geometry)

    def _visibility(self, enabled):
        for name, marker in self.markers.items():
            marker.setVisible(enabled and self.geometry is not None and name in self.positions)

    def _screen(self, xy):
        scene = self.viewbox.mapViewToScene(QPointF(float(xy[0]),float(xy[1])))
        pt = self.graphics.viewportTransform().map(scene)
        return np.array([pt.x(),pt.y()])

    def _image(self, xy):
        inverse,ok = self.graphics.viewportTransform().inverted()
        if not ok:
            raise ValueError('Singular Localizer viewport transform')
        scene = inverse.map(QPointF(float(xy[0]),float(xy[1])))
        pt = self.viewbox.mapSceneToView(scene)
        return np.array([pt.x(),pt.y()])

    def hit(self, xy):
        return nearest_handle({k:self._screen(v) for k,v in self.positions.items()},xy)

    def make_gesture(self, handle, xy):
        # Freeze the pixel-to-image affine map at mouse-down. No integer pixel
        # snapping; pan/zoom after the gesture has no effect on the stored pose.
        start = self._image(xy)
        basis = np.column_stack((self._image(xy+[1.,0.])-start,
                                 self._image(xy+[0.,1.])-start))
        if not np.all(np.isfinite(basis)) or abs(np.linalg.det(basis))<=1e-18:
            raise ValueError('Singular Localizer image mapping')
        if self.resize_mode:
            index,sign = {name:(i,sgn) for name,i,sgn in resize_face_specs(include_width=self.resize_width)}[handle]
            gesture = plane_resize_gesture(self.geometry,self.plane,index,sign,start,include_width=self.resize_width)
        else:
            gesture = plane_gesture(self.geometry,self.plane,handle,start)
        return lambda current:gesture(start+basis @ (current-xy))


def _matrix(value):
    """Use explicit Qt rows; no assumptions about OpenGL memory layout."""
    rows = [value.row(i) for i in range(4)]
    return np.array([[r.x(),r.y(),r.z(),r.w()] for r in rows],dtype=float)


def camera_from_view(view):
    """Read the actual GL projection, supporting the old/new QtGraph signature."""
    width,height = view.width(),view.height()
    if width<=0 or height<=0:
        raise ValueError('Empty 3D viewport')
    if view.opts.get('viewport') is not None:
        raise ValueError('Cropped GL viewport is not supported for native dragging')
    parameters = inspect.signature(view.projectionMatrix).parameters
    # pyqtgraph releases differ: projectionMatrix(region=None) vs
    # projectionMatrix(region, viewport). Full viewport in device pixels.
    viewport = view.getViewport() if hasattr(view,'getViewport') else (
        0,0,round(width*view.devicePixelRatioF()),round(height*view.devicePixelRatioF()))
    if 'viewport' in parameters:
        projection = view.projectionMatrix(region=viewport,viewport=viewport)
    elif 'region' in parameters:
        projection = view.projectionMatrix(region=viewport)
    else:
        projection = view.projectionMatrix()
    return Camera(_matrix(view.viewMatrix()),_matrix(projection),width,height)


class VolumeDragAdapter(_DragFilter):
    """Native scanner-axis move arrows and corner rotation, existing GL items.

    Existing 3D handles are drawn by Planning3DWidget. Its legacy editable
    flag remains false; native hit testing and input consume only our handles.
    """
    def __init__(self, widget, **callbacks):
        super().__init__(widget.view, **callbacks)
        self.widget = widget

    def show_geometry(self, geometry):
        self.geometry = geometry

    def _mode_changed(self):
        if self.resize_width:
            self.widget.set_imported_resize_enabled(self.resize_mode,include_width=True)
        else:
            self.widget.set_imported_resize_enabled(self.resize_mode)

    def _visibility(self, enabled):
        self.widget.set_imported_drag_enabled(enabled)

    def _positions(self, camera):
        def projected(point):
            try:
                return camera.project(point)
            except ValueError:
                return None
        if self.resize_mode:
            permitted = {key for key,axis,_ in self.widget.FOV_FACE_HANDLE_SPECS if axis in range(3 if self.resize_width else 2)}
            return {key:projected(value) for key,value in self.widget.fov_face_handle_positions_scanner_m.items()
                    if key in permitted}
        # Arrows win an exact tie. Neither face handles nor Shim are hit.
        positions = {key:projected(value) for key,value in
                     self.widget._fov_move_positions_scanner_m.items()}
        corners = self.widget.fov_corner_positions_scanner_m
        if corners is not None:
            positions.update({f'corner_{i}':projected(p) for i,p in enumerate(corners)})
        return positions

    def hit(self, xy):
        return nearest_handle(self._positions(camera_from_view(self.surface)),xy,radius_px=16.)

    def make_gesture(self, handle, xy):
        camera = camera_from_view(self.surface)
        if self.resize_mode:
            faces = {key:(axis,sign) for key,axis,sign in self.widget.FOV_FACE_HANDLE_SPECS if axis in range(3 if self.resize_width else 2)}
            index,sign = faces[handle]
            return volume_resize_gesture(self.geometry,camera,index,sign,xy,include_width=self.resize_width)
        if handle in ('move_x','move_y','move_z'):
            return axis_gesture(self.geometry,camera,'xyz'.index(handle[-1]),xy)
        if handle.startswith('corner_'):
            pivot = camera.project(self.geometry.center_scanner_m)
            points = [p for k,p in self._positions(camera).items() if k.startswith('corner_') and p is not None]
            if not points:
                raise ValueError('FOV corners are outside the 3D camera')
            radius = max(np.linalg.norm(p-pivot) for p in points)
            return trackball_gesture(self.geometry,camera,xy,radius_px=radius)
        raise ValueError('Unknown native 3D handle')
