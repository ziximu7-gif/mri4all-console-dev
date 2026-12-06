"""Physical rigid-pose gestures, independent of Qt and sequence compilation.

Every gesture uses the absolute pose captured on mouse-down. Screen/view
coordinates are input only; no Euler round-trip or image resampling.
Resize gestures edit only logical read/phase FOV, about the fixed centre.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


def _finite(value, shape, name):
    a = np.asarray(value, dtype=float)
    if a.shape != shape or not np.all(np.isfinite(a)):
        raise ValueError('Invalid ' + name)
    return a


def _unit(value, name):
    a = _finite(value, (3,), name)
    n = float(np.linalg.norm(a))
    if n <= 1e-12:
        raise ValueError('Degenerate ' + name)
    return a / n


def _rotation(axis, angle):
    x, y, z = _unit(axis, 'rotation axis')
    k = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    return np.eye(3) + np.sin(angle)*k + (1.-np.cos(angle))*(k @ k)


def _pose(geometry):
    return (_finite(geometry.center_scanner_m, (3,), 'centre').copy(),
            _finite(geometry.rotation_local_to_scanner, (3,3), 'frame').copy())


def plane_handles(geometry, plane):
    """View-space centre and a rotation marker along a projected local axis."""
    center, frame = _pose(geometry)
    h = _unit(plane.horizontal_scanner, 'horizontal image axis')
    v = _unit(plane.vertical_scanner, 'vertical image axis')
    basis = np.stack((h,v))
    fov = _finite(geometry.fov_local_m, (3,), 'locked FOV')
    projected = basis @ frame
    lengths = np.linalg.norm(projected, axis=0)*fov
    # Stable tie break: a pure in-plane rotation preserves projected lengths.
    maximum = float(max(lengths))
    if maximum <= 0.:
        raise ValueError('Degenerate projected FOV')
    index = int(np.flatnonzero(lengths >= maximum*(1.-1e-12))[0])
    direction = projected[:,index]/np.linalg.norm(projected[:,index])
    radius_m = max(.45*maximum, 3.*max(plane.width_m/plane.columns,
                                      plane.height_m/plane.rows))
    xy = _finite(plane.scanner_to_image_xy(center), (2,), 'image centre')
    spacing = np.array([plane.width_m/plane.columns, plane.height_m/plane.rows])
    return {'translate': xy, 'rotate': xy + radius_m*direction/spacing}


def plane_gesture(geometry, plane, kind, start_xy):
    """Return a callable current image XY -> absolute (centre_m, frame)."""
    center, frame = _pose(geometry)
    start = _finite(start_xy, (2,), 'start image point').copy()
    start_m = _finite(plane.image_xy_to_scanner_m(start), (3,), 'start scanner point')
    if kind == 'translate':
        def move(xy):
            current = _finite(plane.image_xy_to_scanner_m(_finite(xy,(2,), 'image point')),
                              (3,), 'scanner point')
            return center + (current-start_m), frame.copy()
        return move
    if kind != 'rotate':
        raise ValueError('Unknown image gesture')
    # Use the *signed* displayed axes, not an orientation name or a guessed
    # normal. The old legacy plane convention can be left handed.
    axis = _unit(np.cross(plane.horizontal_scanner, plane.vertical_scanner), 'image normal')
    pivot_xy = plane.scanner_to_image_xy(center)
    pivot = _finite(plane.image_xy_to_scanner_m(pivot_xy), (3,), 'rotation pivot')
    min_radius = .25*min(plane.width_m/plane.columns, plane.height_m/plane.rows)
    def radial(point):
        d = point-pivot
        d = d-axis*np.dot(axis,d)
        if np.linalg.norm(d) <= min_radius:
            raise ValueError('Rotation pointer too close to the projected centre')
        return _unit(d, 'image rotation radius')
    first = radial(start_m)
    def rotate(xy):
        current = _finite(plane.image_xy_to_scanner_m(_finite(xy,(2,), 'image point')),
                          (3,), 'scanner point')
        last = radial(current)
        angle = np.arctan2(np.dot(axis,np.cross(first,last)), np.dot(first,last))
        if angle == 0.:
            return center.copy(), frame.copy()
        return center.copy(), _rotation(axis,angle) @ frame
    return rotate


@dataclass(frozen=True)
class Camera:
    """Snapshot of the actual GL projection/view matrices, logical Qt pixels.

    Qt/OpenGL matrices are for picking only; never used to approximate an MRI
    waveform. A screen ray uses OpenGL NDC z=-1 and z=0 (not the far plane).
    """
    view: np.ndarray
    projection: np.ndarray
    width: float
    height: float

    def __post_init__(self):
        view = _finite(self.view,(4,4),'view matrix').copy()
        proj = _finite(self.projection,(4,4),'projection matrix').copy()
        if not (np.isfinite(self.width) and np.isfinite(self.height) and self.width>0 and self.height>0):
            raise ValueError('Empty 3D viewport')
        clip = proj @ view
        try:
            inverse = np.linalg.inv(clip)
        except np.linalg.LinAlgError as exc:
            raise ValueError('Singular 3D camera') from exc
        if not np.all(np.isfinite(inverse)):
            raise ValueError('Invalid inverse camera')
        # Qt matrices use floats. Obtain a proper camera basis for the
        # trackball, not a modified or rounded prescription frame.
        u, s, vt = np.linalg.svd(view[:3,:3])
        basis = u @ vt
        if np.max(np.abs(s-1.))>1e-5 or np.linalg.det(basis)<=0:
            raise ValueError('Expected a rigid camera view matrix')
        for name, value in (('view',view),('projection',proj),('clip',clip),
                            ('inverse_clip',inverse),('camera_basis',basis)):
            value.setflags(write=False)
            object.__setattr__(self,name,value)

    def project(self, point):
        p = self.clip @ np.r_[_finite(point,(3,),'scanner point'),1.]
        if p[3]<=1e-12 or not np.all(np.isfinite(p)):
            raise ValueError('Point behind 3D camera')
        x,y,z = p[:3]/p[3]
        if not -1.000001<=z<=1.000001:
            raise ValueError('Point outside camera depth range')
        return np.array([(.5+.5*x)*self.width, (.5-.5*y)*self.height])

    def ray(self, xy):
        x,y = _finite(xy,(2,),'screen point')
        x,y = 2.*x/self.width-1., 1.-2.*y/self.height
        def unproject(z):
            p = self.inverse_clip @ np.array([x,y,z,1.])
            if abs(p[3])<=1e-12 or not np.all(np.isfinite(p)):
                raise ValueError('Invalid screen ray')
            return p[:3]/p[3]
        near, middle = unproject(-1.), unproject(0.)
        return near, _unit(middle-near,'screen ray')


def closest_axis_parameter(camera, xy, origin, axis):
    """Closest point on fixed scanner axis to actual perspective screen ray."""
    p, ray = camera.ray(xy)
    origin = _finite(origin,(3,),'axis origin')
    axis = _unit(axis,'move axis')
    cosine = float(np.dot(axis,ray))
    denominator = 1.-cosine*cosine
    # A nearly end-on axis has no well-conditioned screen displacement.
    if denominator<.0025:
        raise ValueError('Move axis nearly end-on; orbit the 3D camera or use numeric fields')
    delta = p-origin
    parameter = (np.dot(axis,delta)-cosine*np.dot(ray,delta))/denominator
    ray_parameter = cosine*parameter-np.dot(ray,delta)
    if ray_parameter<0. or not np.isfinite(parameter):
        raise ValueError('Move axis behind camera')
    return float(parameter)


def axis_gesture(geometry, camera, axis_index, start_xy):
    center, frame = _pose(geometry)
    if axis_index not in (0,1,2):
        raise ValueError('Unknown scanner move axis')
    axis = np.eye(3)[axis_index]
    first = closest_axis_parameter(camera,start_xy,center,axis)
    def move(xy):
        now = closest_axis_parameter(camera,xy,center,axis)
        return center + axis*(now-first), frame.copy()
    return move


def _trackball(xy, pivot, radius):
    dx,dy = (_finite(xy,(2,),'screen point')-pivot)/radius
    v = np.array([dx,-dy])
    d = float(np.linalg.norm(v))
    # Hyperbolic skirt gives a continuous control beyond the sphere rim.
    z = np.sqrt(max(0.,1.-d*d)) if d<=np.sqrt(.5) else .5/d
    return _unit([v[0],v[1],z], 'trackball radius')


def trackball_gesture(geometry, camera, start_xy, *, radius_px):
    center, frame = _pose(geometry)
    pivot = camera.project(center)
    if not np.isfinite(radius_px) or radius_px<12.:
        raise ValueError('FOV too small on screen; zoom in to rotate')
    first = _trackball(start_xy,pivot,radius_px)
    def rotate(xy):
        last = _trackball(xy,pivot,radius_px)
        cross = np.cross(first,last)
        sine,cosine = float(np.linalg.norm(cross)), float(np.dot(first,last))
        if sine<=1e-12:
            if cosine<0.:
                raise ValueError('Ambiguous trackball rotation')
            return center.copy(), frame.copy()
        axis_scanner = camera.camera_basis.T @ (cross/sine)
        return center.copy(), _rotation(axis_scanner,np.arctan2(sine,cosine)) @ frame
    return rotate


def nearest_handle(positions, xy, *, radius_px=14.):
    """Hit only actual visible marker locations; deterministic tie order."""
    xy = _finite(xy,(2,),'pointer')
    best, distance = None, float(radius_px)
    for key, point in positions.items():
        if point is None:
            continue
        d = float(np.linalg.norm(_finite(point,(2,),'handle position')-xy))
        if d<=distance and (best is None or d<distance):
            best,distance = key,d
    return best


RESIZE_STEP_M = .0001  # 0.1 mm UI increments; never quantize rigid poses.


def resize_face_specs(*, include_width=False):
    return tuple((f'resize_{axis}_{sign}', axis, sign)
                 for axis in range(3 if include_width else 2) for sign in (-1,1))


def _resize_axis(geometry, axis_index, sign, *, include_width=False):
    if axis_index not in range(3 if include_width else 2) or sign not in (-1,1):
        raise ValueError('Resize face is not enabled')
    center, frame = _pose(geometry)
    sizes = _finite(geometry.fov_local_m, (3,), 'FOV').copy()
    if np.any(sizes <= 0):
        raise ValueError('Expected positive FOV')
    return center, _unit(frame[:,axis_index], 'resize axis')*sign, sizes if include_width else sizes[:2]


def _resized(sizes, axis_index, displacement):
    # Full size changes twice as fast as the dragged face (centre fixed).
    # Quantize only the DELTA, preserving the exact mouse-down dimensions.
    delta = 2.*float(displacement)
    if not np.isfinite(delta):
        raise ValueError('Invalid resize displacement')
    result = sizes.copy()
    result[axis_index] += round(delta/RESIZE_STEP_M)*RESIZE_STEP_M
    if not np.all(np.isfinite(result)) or np.any(result<=0):
        raise ValueError('FOV must remain positive; faces cannot cross the centre')
    return result


def _project_axis(plane, axis):
    h = _unit(plane.horizontal_scanner,'horizontal image axis')
    v = _unit(plane.vertical_scanner,'vertical image axis')
    projected = h*np.dot(h,axis) + v*np.dot(v,axis)
    if np.linalg.norm(projected)<.25:
        raise ValueError('Resize axis nearly normal to this plane; use another view or numeric FOV')
    return projected


def plane_resize_handles(geometry, plane, *, include_width=False):
    """Project the actual in-plane face centres onto signed native images."""
    positions = {}
    for key, index, sign in resize_face_specs(include_width=include_width):
        center, axis, sizes = _resize_axis(geometry,index,sign,include_width=include_width)
        try:
            _project_axis(plane,axis)
        except ValueError:
            continue
        positions[key] = _finite(plane.scanner_to_image_xy(center+axis*sizes[index]/2), (2,), 'face point')
    return positions


def plane_resize_gesture(geometry, plane, axis_index, sign, start_xy, *, include_width=False):
    _, axis, sizes = _resize_axis(geometry,axis_index,sign,include_width=include_width)
    projected = _project_axis(plane,axis)
    denominator = float(projected@projected)
    start = _finite(plane.image_xy_to_scanner_m(_finite(start_xy,(2,), 'start image point')),(3,), 'start scanner point')
    def resize(xy):
        now = _finite(plane.image_xy_to_scanner_m(_finite(xy,(2,), 'image point')),(3,), 'scanner point')
        return _resized(sizes,axis_index,float((now-start)@projected)/denominator)
    return resize


def volume_resize_gesture(geometry, camera, axis_index, sign, start_xy, *, include_width=False):
    """Reuse perspective ray/axis picking, with a logical rather than scanner axis."""
    center, axis, sizes = _resize_axis(geometry,axis_index,sign,include_width=include_width)
    first = closest_axis_parameter(camera,start_xy,center,axis)
    def resize(xy):
        now = closest_axis_parameter(camera,xy,center,axis)
        return _resized(sizes,axis_index,now-first)
    return resize
