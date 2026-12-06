"""Pure numerical gesture regressions: no Qt, MRI or compiler doubles needed.

The plane test object explicitly models signed edge coordinates and anisotropic
pixel spacing. Actual MRI4ALL ImagePlaneGeometry is also tested in the Qt suite.
"""
from types import SimpleNamespace as NS
import numpy as np
import pytest
from services.ui.pulseq_pose_drag import (Camera, axis_gesture, nearest_handle,
    plane_gesture, plane_handles, trackball_gesture)

TILT = np.array([[1.,0.,0.],[0.,.8,-.6],[0.,.6,.8]])
BASIS = [([1,0,0],[0,1,0]), ([-1,0,0],[0,1,0]),
         ([1,0,0],[0,0,1]), ([0,-1,0],[0,0,1]),
         ([0,0,-1],[0,1,0]), ([0,0,1],[-1,0,0])]


def geometry(center=(.003,-.002,.004),frame=TILT):
    return NS(center_scanner_m=np.asarray(center,dtype=float),
              rotation_local_to_scanner=np.asarray(frame,dtype=float),
              fov_local_m=np.array([.06,.04,.0078]))


class Plane:
    def __init__(self,h,v):
        self.horizontal_scanner=np.asarray(h,dtype=float)
        self.vertical_scanner=np.asarray(v,dtype=float)
        # Intentionally use the opposite third convention in some cases:
        # the signed displayed h and v axes define the gesture's orientation.
        self.normal_scanner=-np.cross(h,v)
        self.center_scanner_m=np.array([.0015,-.0023,.0031])
        self.width_m=.064; self.height_m=.048
        self.columns=32; self.rows=12
        self.spacing=np.array([self.width_m/self.columns,self.height_m/self.rows])
        self.middle=np.array([self.columns,self.rows])/2.
        self.basis=np.stack((h,v),axis=1).astype(float)
    def image_xy_to_scanner_m(self,xy):
        return self.center_scanner_m+self.basis@((np.asarray(xy)-self.middle)*self.spacing)
    def scanner_to_image_xy(self,scanner):
        return self.middle+(self.basis.T@(np.asarray(scanner)-self.center_scanner_m))/self.spacing


@pytest.mark.parametrize('h,v',BASIS)
def test_plane_translation_signed_anisotropic_absolute(h,v):
    plane=Plane(h,v); g=geometry(); p=np.array([12.3,4.7]); delta=np.array([1.25,-.6])
    drag=plane_gesture(g,plane,'translate',p)
    c,r=drag(p+delta)
    expected=g.center_scanner_m+np.asarray(h)*delta[0]*.002+np.asarray(v)*delta[1]*.004
    np.testing.assert_allclose(c,expected,rtol=0,atol=2e-17)
    np.testing.assert_array_equal(r,TILT)
    drag(p-2*delta)
    np.testing.assert_array_equal(drag(p+delta)[0],c)
    np.testing.assert_array_equal(drag(p)[0],g.center_scanner_m)
    np.testing.assert_array_equal(g.rotation_local_to_scanner,TILT)
    np.testing.assert_array_equal(g.fov_local_m,[.06,.04,.0078])


@pytest.mark.parametrize('h,v',BASIS)
def test_plane_rotation_uses_physical_angle_and_signed_axes(h,v):
    plane=Plane(h,v);g=geometry();pivot=plane.scanner_to_image_xy(g.center_scanner_m)
    start=pivot+[5.,0.];end=pivot+[0.,2.5]  # 10 mm on either axis
    drag=plane_gesture(g,plane,'rotate',start)
    c,r=drag(end)
    h=np.asarray(h,dtype=float);v=np.asarray(v,dtype=float);n=np.cross(h,v)
    delta=np.outer(v,h)-np.outer(h,v)+np.outer(n,n)
    np.testing.assert_array_equal(c,g.center_scanner_m)
    np.testing.assert_allclose(r,delta@TILT,rtol=0,atol=2e-15)
    np.testing.assert_allclose(r.T@r,np.eye(3),rtol=0,atol=2e-15)
    assert np.linalg.det(r)==pytest.approx(1.)
    np.testing.assert_array_equal(drag(start)[1],TILT)
    with pytest.raises(ValueError,match='too close'):
        drag(pivot)


@pytest.mark.parametrize('h,v',BASIS)
def test_plane_handles_project_actual_center_and_track_rotation(h,v):
    plane=Plane(h,v);g=geometry();points=plane_handles(g,plane)
    np.testing.assert_array_equal(points['translate'],plane.scanner_to_image_xy(g.center_scanner_m))
    direction=(points['rotate']-points['translate'])*plane.spacing
    assert np.linalg.norm(direction)>=3*max(plane.spacing)-1e-14
    # Rotate exactly +90 physical degrees, not +90 in anisotropic pixel axes.
    turn=np.array([-direction[1],direction[0]])
    drag=plane_gesture(g,plane,'rotate',points['rotate'])
    _,rot=drag(points['translate']+turn/plane.spacing)
    p2=plane_handles(geometry(g.center_scanner_m,rot),plane)
    np.testing.assert_allclose((p2['rotate']-p2['translate'])*plane.spacing,turn,rtol=0,atol=2e-15)


def camera(rotation=TILT,translation=(.01,-.02,-.35),width=800,height=500):
    # Independent textbook OpenGL perspective matrix, NDC depth [-1,+1].
    view=np.eye(4);view[:3,:3]=rotation;view[:3,3]=translation
    f=1/np.tan(np.deg2rad(40)/2);near,far=.001,10.
    projection=np.array([[f*height/width,0,0,0],[0,f,0,0],
        [0,0,-(far+near)/(far-near),-2*far*near/(far-near)],[0,0,-1,0]])
    return Camera(view,projection,width,height)


@pytest.mark.parametrize('axis',[0,1,2])
@pytest.mark.parametrize('displacement',[.004,-.003])
def test_3d_axis_translation_recovers_exact_perspective_displacement(axis,displacement):
    cam=camera();g=geometry();unit=np.eye(3)[axis]
    start=cam.project(g.center_scanner_m+unit*.025)
    end=cam.project(g.center_scanner_m+unit*(.025+displacement))
    gesture=axis_gesture(g,cam,axis,start)
    c,r=gesture(end)
    np.testing.assert_allclose(c,g.center_scanner_m+unit*displacement,rtol=0,atol=5e-14)
    np.testing.assert_array_equal(r,TILT)
    np.testing.assert_allclose(gesture(start)[0],g.center_scanner_m,rtol=0,atol=1e-16)
    origin,ray=cam.ray(end);point=g.center_scanner_m+unit*(.025+displacement)
    assert np.linalg.norm(np.cross(point-origin,ray))<1e-12


@pytest.mark.parametrize('rotation',[np.eye(3),TILT])
def test_trackball_rotation_in_scanner_basis(rotation):
    cam=camera(rotation);g=geometry();pivot=cam.project(g.center_scanner_m);radius=100.
    drag=trackball_gesture(g,cam,pivot,radius_px=radius)
    c,r=drag(pivot+[50.,0.])
    angle=np.pi/6;cs,sn=np.cos(angle),np.sin(angle)
    dy=np.array([[cs,0,sn],[0,1,0],[-sn,0,cs]])
    np.testing.assert_allclose(r,rotation.T@dy@rotation@TILT,rtol=0,atol=2e-15)
    np.testing.assert_array_equal(c,g.center_scanner_m)
    np.testing.assert_array_equal(drag(pivot)[1],TILT)
    _,r2=drag(pivot+[-500.,130.])
    np.testing.assert_allclose(r2.T@r2,np.eye(3),rtol=0,atol=3e-15)
    assert np.linalg.det(r2)==pytest.approx(1.)


def test_end_on_axis_refuses_unstable_3d_move():
    cam=camera(np.eye(3),translation=(0.,0.,-.35));g=geometry((0.,0.,0.))
    with pytest.raises(ValueError,match='end-on'):
        axis_gesture(g,cam,2,cam.project(g.center_scanner_m))


def test_small_trackball_and_pointer_at_pivot_are_rejected():
    g=geometry();cam=camera();plane=Plane(*BASIS[0])
    with pytest.raises(ValueError,match='zoom'):
        trackball_gesture(g,cam,[10,20],radius_px=5.)
    with pytest.raises(ValueError,match='too close'):
        plane_gesture(g,plane,'rotate',plane.scanner_to_image_xy(g.center_scanner_m))


@pytest.mark.parametrize('bad',[np.zeros((4,4)),np.full((4,4),np.nan)])
def test_invalid_camera_is_rejected(bad):
    with pytest.raises(ValueError):
        Camera(np.eye(4),bad,500,500)


def test_invalid_pointer_and_handle_hit_order():
    positions={'missing':None,'move_x':[100,100],'corner_1':[100,100],'corner_2':[120,120]}
    assert nearest_handle(positions,[100,100])=='move_x'
    assert nearest_handle(positions,[117,118])=='corner_2'
    assert nearest_handle(positions,[160,160]) is None
    with pytest.raises(ValueError): nearest_handle(positions,[np.nan,1.])
    with pytest.raises(ValueError,match='behind'):
        camera(np.eye(3),translation=(0,0,-.35)).project([0,0,1])
