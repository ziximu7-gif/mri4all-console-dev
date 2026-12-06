"""Independent numerical and plan-wrapper tests; no MRI/Qt dependencies.

The v1 binding/centre validator is an explicit test double in wrapper tests.
Actual reference resolution, compiler and plan validation are in the real file.
"""
from copy import deepcopy
import json
import sys
from types import ModuleType, SimpleNamespace as NS

import numpy as np
import pytest

from sequence_backend import inplane_scaling as scale, size_planning as sized
from test_inplane_scaling import FakeSequence

R0 = np.array([[0.,0.,1.],[1.,0.,0.],[0.,1.,0.]])
TILT = np.array([[1.,0.,0.],[0.,.8,-.6],[0.,.6,.8]])


def source(frame=None):
    return dict(scan_id='imaging-draft',exam_id='exam',template_id='a'*64,
        protocol_id='b'*32,execution_sha256='c'*64,parameters_s={'TE':.006,'TR':.04},
        recon_matrix=[12,10,1],encoded_matrix=[24,10,1],recon_fov_m=[.06,.04,.008],
        encoded_fov_m=[.12,.04,.008],source_center_scanner_m=[0.,0.,0.],
        source_logical_to_scanner=(np.eye(3) if frame is None else frame).tolist(),
        rf_half_power_width_m=.0078,thickness_scope='small_tip_spectral_prediction_not_bloch_or_nominal_thickness',
        capabilities=dict(translate=True,request_rotation=True,resize=False,change_thickness=False),hardware='not_checked')


@pytest.mark.parametrize('frame',[np.eye(3),R0,np.diag([1.,-1.,-1.])])
@pytest.mark.parametrize('factors',[(1.25,1.125),(.875,1.25),(1.,1.)])
def test_dimensions_signed_native_axes(frame,factors):
    s=source(frame); original=deepcopy(s)
    target=np.asarray(s['recon_fov_m'])[:2]*factors
    spec=sized.dimensions(s,target)
    np.testing.assert_allclose(spec.target_recon_fov_m,[*target,.008],rtol=0,atol=1e-15)
    np.testing.assert_allclose(spec.target_encoded_fov_m,[2*target[0],target[1],.008],rtol=0,atol=1e-15)
    np.testing.assert_allclose(spec.scanner_scale,np.abs(frame)@np.array([1/factors[0],1/factors[1],1.]),rtol=0,atol=1e-15)
    assert s==original


@pytest.mark.parametrize('bad',[[],[.05],[.05,.04,.008],[0,.04],[-.05,.04],[float('nan'),.04],[float('inf'),.04],['.05','.04'],[True,False]])
def test_dimensions_reject_invalid_target(bad):
    with pytest.raises(ValueError): sized.dimensions(source(),bad)


def make_pair(native, final_frame, factors=(1.25,.875)):
    s=source(native); spec=sized.dimensions(s,np.asarray(s['recon_fov_m'])[:2]*factors)
    a=FakeSequence(); a.k=native@a.k
    b=deepcopy(a)
    b.k=final_frame@np.diag(spec.logical_scale)@native.T@a.k
    return a,b,spec


@pytest.mark.parametrize('native',[np.eye(3),R0,np.diag([1.,-1.,-1.])])
@pytest.mark.parametrize('tilt',[np.eye(3),TILT])
def test_independent_composed_trajectory(native,tilt):
    r1=native@tilt; a,b,spec=make_pair(native,r1)
    result=sized.verify_composed_kspace(a,b,spec,r1)
    assert result['samples']==a.k.shape[1]
    assert max(result['max_error_normalized'])<1e-12
    assert max(result['max_error_logical_cycles_per_m'])<1e-12


@pytest.mark.parametrize('bad',['metadata_only','unrotated','wrong_order','wrong_frame','normal','scale','reversed','adc_time','excitation_time','nonfinite','missing_sample','reflection','shear'])
def test_composed_trajectory_rejects_bad_result(bad):
    r0=R0; r1=r0@TILT; a,b,spec=make_pair(r0,r1)
    if bad=='metadata_only': b.k=a.k.copy()
    elif bad=='unrotated': b.k=np.diag(spec.scanner_scale)@a.k
    elif bad=='wrong_order': b.k=np.diag(spec.scanner_scale)@r1@r0.T@a.k
    elif bad=='wrong_frame': r1=np.eye(3)
    elif bad=='normal': b.k[:,1]+=r1[:,2]*.001
    elif bad=='scale': b.k*=1.001
    elif bad=='reversed': b.k=b.k[:,::-1]
    elif bad=='adc_time': b.adc_time[1]+=1e-5
    elif bad=='excitation_time': b.exc[0]+=1e-5
    elif bad=='nonfinite': b.k[0,0]=float('nan')
    elif bad=='missing_sample': b.k=b.k[:,:-1]
    elif bad=='reflection': r1=r1@np.diag([1.,1.,-1.])
    elif bad=='shear': r1=r1.copy(); r1[0,0]+=.1
    with pytest.raises(ValueError): sized.verify_composed_kspace(a,b,spec,r1)


def test_oblique_vector_bound_allows_serialization_cancellation_not_normal_shift():
    a,b,spec=make_pair(np.eye(3),TILT)
    b.k[:,0]+=TILT[:,2]*1e-5
    sized.verify_composed_kspace(a,b,spec,TILT)
    b.k[:,0]+=TILT[:,2]*.01
    with pytest.raises(ValueError,match='trajectory'): sized.verify_composed_kspace(a,b,spec,TILT)


@pytest.mark.parametrize('bad',[None,'recon_matrix','encoded_matrix','recon_fov_m','encoded_fov_m','third_axis','nan','shape','metadata_only'])
def test_final_metadata_requires_actual_target(bad):
    s=source(); spec=sized.dimensions(s,[.075,.035]); meta={k:deepcopy(s[k]) for k in ('recon_matrix','encoded_matrix')}
    meta.update(recon_fov_m=list(spec.target_recon_fov_m),encoded_fov_m=list(spec.target_encoded_fov_m))
    if bad is None:
        sized.verify_final_metadata(s,meta,spec); return
    if bad in ('recon_matrix','encoded_matrix'): meta[bad][0]+=1
    elif bad in ('recon_fov_m','encoded_fov_m'): meta[bad][0]+=.001
    elif bad=='third_axis': meta['recon_fov_m'][2]+=.001
    elif bad=='nan': meta['encoded_fov_m'][0]=float('nan')
    elif bad=='shape': meta['recon_fov_m']=meta['recon_fov_m'][:2]
    elif bad=='metadata_only': meta['recon_fov_m']=s['recon_fov_m']; meta['encoded_fov_m']=s['encoded_fov_m']
    with pytest.raises(ValueError): sized.verify_final_metadata(s,meta,spec)


@pytest.mark.parametrize('bad',[None,'TE','TR','duration','nan','keys'])
def test_composed_timing_keeps_selected_preset(bad):
    a=dict(physical_timing_s={'TE':.006,'TR':.04},duration_s=.64); b=deepcopy(a)
    if bad is None:
        sized._check_timing(a,b); return
    if bad in ('TE','TR'): b['physical_timing_s'][bad]+=1e-5
    elif bad=='duration': b['duration_s']+=1e-5
    elif bad=='nan': b['physical_timing_s']['TE']=float('nan')
    else: del b['physical_timing_s']['TR']
    with pytest.raises(ValueError): sized._check_timing(a,b)


@pytest.mark.parametrize('rotated',[False,True])
@pytest.mark.parametrize('bad',[None,'nan','negative','changed'])
def test_rf_width_not_user_editable(rotated,bad):
    s=source(); width=s['rf_half_power_width_m']
    if bad is None:
        assert sized._check_width(s,width,rotated=rotated)==width; return
    if bad=='nan': width=float('nan')
    elif bad=='negative': width=-width
    else: width*=1.001
    with pytest.raises(ValueError): sized._check_width(s,width,rotated=rotated)


@pytest.fixture
def contract(monkeypatch):
    # Explicit v1 validator double: verify wrapper binding and effective
    # FOV forwarding. Real _target (including phantom/inverse-frame bounds)
    # is exercised by test_size_planning_real.py in the pinned VM.
    s=source(); binding=dict(exam_id='exam',scan_id='reference',reference_fov_m=.08,hash='fixed')
    ref=NS(binding=binding); calls=[]
    def target(view,b,c,r):
        calls.append(deepcopy(view)); c=np.asarray(c,dtype=float); r=sized._rotation(r)
        if c.shape!=(3,) or not np.all(np.isfinite(c)) or np.any(np.abs(c)>b['reference_fov_m']/2):
            raise ValueError('bad centre')
        if np.any(np.abs((r.T@c)[:2])>np.asarray(view['encoded_fov_m'])[:2]/2):
            raise ValueError('outside encoded FOV')
        return dict(center_scanner_m=c.tolist(),logical_to_scanner=r.tolist())
    def validate(plan,source,reference):
        if plan['source']!=source or plan['reference']!=reference.binding or plan['schema_version']!=1:
            raise ValueError('bad rigid input')
        return target(source,reference.binding,plan['target']['center_scanner_m'],plan['target']['logical_to_scanner'])
    module=ModuleType('common'); module.pulseq_planning=NS(_target=target,reference_binding=lambda r:deepcopy(r.binding),validate_plan=validate)
    monkeypatch.setitem(sys.modules,'common',module)
    rigid=dict(schema_version=1,profile='imported_selective_2d_plan_v1',source=deepcopy(s),reference=deepcopy(binding),
        target=dict(center_scanner_m=[.003,-.002,.005],logical_to_scanner=np.eye(3).tolist()))
    return s,ref,rigid,calls


def test_v2_contract_preserves_original_and_no_cumulative_scaling(contract):
    s,ref,rigid,calls=contract; before=deepcopy(rigid)
    p=sized.create_size_plan(rigid,s,ref,target_read_phase_m=[.075,.05])
    assert p['schema_version']==2 and p['profile']==sized.PROFILE and p['source']==s
    assert p['reference']==rigid['reference'] and p['target']['read_phase_fov_m']==[.075,.05]
    assert calls[-1]['encoded_fov_m']==pytest.approx([.15,.05,.008])
    old=deepcopy(p)
    q=sized.update_size_plan(p,s,ref,target_read_phase_m=[.048,.06],frame=TILT)
    assert p==old and rigid==before and q['source']==s and q['reference']==p['reference']
    assert q['target']['read_phase_fov_m']==[.048,.06]
    assert q['target']['center_scanner_m']==p['target']['center_scanner_m']
    assert calls[-1]['encoded_fov_m']==pytest.approx([.096,.06,.008])
    assert json.loads(json.dumps(q,allow_nan=False))==q
    assert sized.validate_size_plan(q,s,ref)==q['target']


def test_v2_resize_uses_new_encoded_bounds(contract):
    s,ref,rigid,_=contract
    p=sized.create_size_plan(rigid,s,ref,target_read_phase_m=[.06,.04],center_m=[0.,.016,0.])
    with pytest.raises(ValueError,match='encoded FOV'):
        sized.update_size_plan(p,s,ref,target_read_phase_m=[.06,.02])
    q=sized.update_size_plan(p,s,ref,target_read_phase_m=[.06,.02],center_m=[0.,.008,0.])
    assert q['target']['center_scanner_m']==[0.,.008,0.]


@pytest.mark.parametrize('bad',['schema','profile','source','reference','size','encoded_fov','thickness','matrix','frame','center','extra','missing','v1'])
def test_v2_record_rejects_tampering(contract,bad):
    s,ref,rigid,_=contract; p=sized.create_size_plan(rigid,s,ref,target_read_phase_m=[.075,.05])
    if bad=='schema': p['schema_version']=1
    elif bad=='profile': p['profile']='other'
    elif bad=='source': p['source']['execution_sha256']='d'*64
    elif bad=='reference': p['reference']['hash']='changed'
    elif bad=='size': p['target']['read_phase_fov_m']=[.075,.05,.008]
    elif bad=='encoded_fov': p['target']['encoded_fov_m']=[.15,.05,.008]
    elif bad=='thickness': p['target']['rf_half_power_width_m']=.005
    elif bad=='matrix': p['target']['recon_matrix']=[10,10,1]
    elif bad=='frame': p['target']['logical_to_scanner']=np.diag([1.,1.,-1.]).tolist()
    elif bad=='center': p['target']['center_scanner_m']=[float('nan'),0.,0.]
    elif bad=='extra': p['anything']='bad'
    elif bad=='missing': del p['target']['read_phase_fov_m']
    elif bad=='v1': p=rigid
    with pytest.raises(ValueError): sized.validate_size_plan(p,s,ref)


@pytest.mark.parametrize('frame',[np.eye(3),R0,np.diag([1.,-1.,-1.])])
@pytest.mark.parametrize('factor',[.8,1.25])
def test_rf_width_plan_dimensions_keep_third_encoding(frame,factor):
    s=source(frame); original=deepcopy(s); width=s['rf_half_power_width_m']*factor
    spec=sized.dimensions(s,[.075,.035],target_rf_width_m=width)
    assert spec.target_recon_fov_m[2]==s['recon_fov_m'][2]
    assert spec.target_encoded_fov_m[2]==s['encoded_fov_m'][2]
    np.testing.assert_allclose(spec.logical_scale,[.8,.04/.035,1/factor],rtol=0,atol=1e-14)
    assert spec.target_rf_width_m==width and s==original


@pytest.mark.parametrize('bad',[0.,-1.,True,'0.005',np.nan,np.inf,[.005]])
def test_rf_width_plan_dimensions_reject_invalid_width(bad):
    with pytest.raises(ValueError): sized.dimensions(source(),[.06,.04],target_rf_width_m=bad)


def test_rf_width_uses_original_not_target_centre(contract):
    s,ref,rigid,_=contract
    p=sized.create_size_plan(rigid,s,ref,target_read_phase_m=[.06,.04],target_rf_width_m=.0064,center_m=[.003,-.002,.005])
    assert p['target']['target_rf_width_m']==.0064 and p['source']==s
    p2=sized.update_size_plan(p,s,ref,center_m=[.004,-.001,.005],frame=TILT)
    assert p2['target']['target_rf_width_m']==.0064
    p3=sized.update_size_plan(p2,s,ref,target_rf_width_m=.00975)
    assert sized.plan_dimensions(p3).logical_scale[2]==s['rf_half_power_width_m']/.00975
    assert p['target']['target_rf_width_m']==.0064
    assert sized.validate_size_plan(p3,s,ref)==p3['target']
    bad=deepcopy(p3);bad['target']['target_rf_width_m']=None
    with pytest.raises(ValueError): sized.validate_size_plan(bad,s,ref)
    s2=dict(s,source_center_scanner_m=[0.,0.,.004]); assert not sized.can_resize_rf_width(s2)
    with pytest.raises(ValueError,match='centred native slice'): sized.dimensions(s2,[.06,.04],target_rf_width_m=.0064)
    # Non-centred sources may still use ordinary in-plane scaling.
    assert sized.dimensions(s2,[.06,.04]).logical_scale[2]==1.


@pytest.mark.parametrize('rotated',[False,True])
@pytest.mark.parametrize('factor',[.8,1.25])
def test_composed_rf_width_checks_scaled_normal_residual(rotated,factor):
    s=source(); spec=sized.dimensions(s,[.075,.035],target_rf_width_m=s['rf_half_power_width_m']*factor)
    a=FakeSequence(); a.k[2]=.002
    r1=TILT if rotated else np.eye(3); b=deepcopy(a)
    b.k=r1@np.diag(spec.logical_scale)@a.k
    report=sized.verify_composed_kspace(a,b,spec,r1)
    assert max(report['max_error_normalized'])<1e-12
    b.k+=r1[:,2,None]*.01
    with pytest.raises(ValueError,match='trajectory'): sized.verify_composed_kspace(a,b,spec,r1)


@pytest.mark.parametrize('rotated',[False,True])
@pytest.mark.parametrize('bad',[None,'status','target','source','native_width','final_width'])
def test_rf_width_chain_keeps_two_existing_serialization_bounds(rotated,bad):
    s=source(); spec=sized.dimensions(s,[.06,.04],target_rf_width_m=.0064)
    r=dict(status='compiled_selective_geometry_preview_only',source_rf_width_m=spec.source_rf_width_m,
        target_rf_width_m=spec.target_rf_width_m,rf_half_power_width_m=.0064*(1+2e-6))
    final=r['rf_half_power_width_m']*(1+2e-6 if rotated else 1.)
    if bad is None:
        assert sized.verify_width_chain(s,spec,r,final,rotated=rotated)==final;return
    if bad=='status':r['status']='compiled_inplane_preview_only'
    elif bad=='target':r['target_rf_width_m']*=1.001
    elif bad=='source':r['source_rf_width_m']*=1.001
    elif bad=='native_width':r['rf_half_power_width_m']*=1.001
    elif bad=='final_width':final*=1.001
    with pytest.raises(ValueError): sized.verify_width_chain(s,spec,r,final,rotated=rotated)
