"""Compile an absolute orthogonal FOV centre into RF/ADC events (CPU preview).

All coordinates are scanner XYZ metres; the requested frame and FOV must
match the original signed encoding frame and size. Only a source whose
receiver reference is consistent with the GRE RF-centre phase is accepted.
The custom definition records geometry, not an extra receiver instruction.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import numpy as np

from common.geometry import ScanGeometry, mm_to_m
from common.koma_preview import (SHARED_HALF_EXTENT_M, SharedWaterPreviewOptions,
    check_preview_request, check_shared_preview_profile, check_shared_slice,
    shared_normal_phase_bounds)
from sequence_backend.adc_events import load_adc_events
from sequence_backend.registry import official_pypulseq, read_bytes, jsonable
from sequence_backend.slice_geometry import audit_slice_file, PLANE_OFFSET_ATOL_M
from sequence_backend.slice_position import (_read_sequence, _validated_default,
    _soft_delay_rows, _gradient, wrap_phase, derive_slice_template,
    SUPPORTED_DEFINITIONS)
from sequence_backend.snapshot import require

CENTER_DEFINITION = 'MRI4ALLFOVCenterScannerM'
FRAME_DEFINITION = 'MRI4ALLFOVFrameScanner'
OBLIQUE_STATUS = 'passed_oblique_rf_adc_fov_offline'
FOV_GEOMETRY_SCOPE = 'synthetic orthogonal RF and ADC FOV centre; not patient geometry'
OBLIQUE_GEOMETRY_SCOPE = 'synthetic rotated RF and ADC FOV centre; not patient geometry'


def fov_geometry_scope(record):
    if record.get('status') == OBLIQUE_STATUS:
        return OBLIQUE_GEOMETRY_SCOPE
    require(record.get('status') == 'passed_orthogonal_rf_adc_fov', 'Unknown FOV audit status')
    return FOV_GEOMETRY_SCOPE
PHASE_ATOL_RAD = 3e-4  # includes six-significant-digit serialized scalar fields
AFFINE_ATOL_RAD = 1e-6


def _centre(value, frame, metadata):
    require(isinstance(value, (tuple,list,np.ndarray)), 'FOV centre must contain scanner XYZ metres')
    raw = np.asarray(value)
    require(raw.shape == (3,) and raw.dtype.kind in 'iuf'
            and np.all(np.isfinite(raw)), 'Invalid finite numeric scanner centre')
    center = raw.astype(float)
    require(np.all(np.abs(center) <= SHARED_HALF_EXTENT_M + 1e-12),
            'FOV centre outside fixed water volume')
    # Strictly less than half the encoded FOV: a periodic phase ramp alone
    # cannot distinguish positions separated by a whole encoded FOV.
    logical = frame.T @ center
    require(np.all(np.abs(logical[:2]) < np.asarray(metadata['encoded_fov_m'])[:2]/2),
            'In-plane centre outside unambiguous half encoded FOV')
    return center


def inplane_center(center, frame):
    center, frame = np.asarray(center,dtype=float), np.asarray(frame,dtype=float)
    return center - frame[:,2] * float(frame[:,2] @ center)


def scalar_adc_shift(k, dwell_s, displacement_m):
    """Return additive ADC Hz/rad for +2*pi*k dot displacement in signal.

    Use actual nominal ADC sample centres; reject non-affine phase instead
    of silently approximating it. Time zero is ADC onset, not block onset.
    """
    k = np.asarray(k,dtype=float)
    c = np.asarray(displacement_m,dtype=float)
    require(k.ndim == 2 and k.shape[1] == 3 and k.shape[0] >= 2
            and c.shape == (3,) and np.all(np.isfinite(k)) and np.all(np.isfinite(c))
            and np.isfinite(dwell_s) and dwell_s > 0, 'Invalid ADC shift inputs')
    cycles = k @ c
    tau = (np.arange(len(k),dtype=float)+.5)*dwell_s
    f = -float((cycles[-1]-cycles[0])/(tau[-1]-tau[0]))
    p = wrap_phase(-2*np.pi*(cycles[0]+f*tau[0]))
    error = np.angle(np.exp(1j*(p+2*np.pi*(f*tau+cycles))))
    require(np.max(np.abs(error)) <= AFFINE_ATOL_RAD,
            'Spatial phase is not representable by scalar ADC offsets')
    return f,p


def _readout_rows(events):
    start = 0
    for i,n in enumerate(events.counts):
        n = int(n)
        require(n >= 2, 'Expected at least two ADC samples per readout')
        yield i, events.trajectory_cycles_m[start:start+n], (np.arange(n)+.5)*events.dwell_s[i]
        start += n
    require(start == len(events.trajectory_cycles_m), 'ADC event sample count mismatch')


def _rf_center_phases(seq, events, geometry):
    pairs = geometry['excitations']
    np.testing.assert_array_equal([r['adc_block_id'] for r in pairs],events.block_ids)
    np.testing.assert_array_equal([r['rf_block_id'] for r in pairs],events.rf_block_ids)
    require(len(events.refocusing_times_s)==0, 'RF refocusing is outside this GRE profile')
    phase = []
    for r in pairs:
        rf = seq.get_block(r['rf_block_id']).rf
        phase.append(float(rf.phase_offset)+2*np.pi*float(rf.freq_offset)*float(rf.center))
    require(np.all(np.isfinite(phase)), 'Nonfinite RF centre phase')
    return np.asarray(phase)


def check_receiver_reference(events, rf_phases, displacement_m):
    """A GRE global receiver phase is allowed; line/sample dependent errors are not.

    Compare every readout against the RF-centred phase and actual nominal k.
    This validates the geometric phase convention, not a Bloch tissue model.
    """
    rf_phases = np.asarray(rf_phases,dtype=float)
    c = np.asarray(displacement_m,dtype=float)
    require(rf_phases.shape == events.phase_rad.shape and np.all(np.isfinite(rf_phases))
            and c.shape == (3,) and np.all(np.isfinite(c)), 'Invalid receiver reference')
    reference = None
    max_error = 0.
    for i,k,tau in _readout_rows(events):
        require(np.isfinite(events.frequency_hz[i]) and np.isfinite(events.phase_rad[i]),
                'Nonfinite ADC receiver settings')
        # Check slope independently; modulo-2pi residual alone could accept a
        # frequency differing by an integer multiple of the sampling rate.
        expected_f,_ = scalar_adc_shift(k,events.dwell_s[i],c)
        require(abs(events.frequency_hz[i]-expected_f)*tau[-1]*2*np.pi <= PHASE_ATOL_RAD,
                'ADC frequency disagrees with FOV centre')
        residual = events.phase_rad[i]+2*np.pi*(events.frequency_hz[i]*tau+k@c)-rf_phases[i]
        if reference is None:
            reference = float(residual[0])
        max_error = max(max_error,float(np.max(np.abs(np.angle(np.exp(1j*(residual-reference)))))))
    require(reference is not None and max_error <= PHASE_ATOL_RAD,
            'ADC phase disagrees with RF/FOV centre reference')
    return max_error


def audit_fov_execution(path, snapshot, *, events=None):
    """Return verified centre metadata or None for the unmarked legacy path.

    A declaration alone never authorizes a scan: re-audit the RF carrier,
    ADC event phases, frame, trajectory and exact signed execution identity.
    """
    seq = _read_sequence(path)
    declared_frame = None
    if FRAME_DEFINITION in seq.definitions:
        require(CENTER_DEFINITION in seq.definitions, 'Rotated frame requires FOV centre')
        raw = np.asarray(seq.definitions[FRAME_DEFINITION])
        require(raw.shape == (9,), 'Rotated frame must contain nine row-major numbers')
        from sequence_backend.slice_geometry import proper_rotation
        declared_frame = proper_rotation(raw.reshape(3,3))
    if CENTER_DEFINITION not in seq.definitions:
        return None
    require(set(seq.definitions) <= SUPPORTED_DEFINITIONS | {CENTER_DEFINITION,FRAME_DEFINITION},
            'Unsupported FOV sequence definitions')
    frame = check_shared_preview_profile(snapshot,prescribed_frame=declared_frame)
    center = _centre(seq.definitions[CENTER_DEFINITION],frame,snapshot['validation']['metadata'])
    normal = np.abs(frame[:,2]) if declared_frame is None else frame[:,2]
    offset = float(normal @ center)
    geometry = audit_slice_file(path,normal,offset)
    check_shared_slice(snapshot,geometry,prescribed_frame=declared_frame)
    if events is None:
        events = load_adc_events(path,snapshot)
    require(events.execution_sha256 == snapshot['execution_sha256'], 'FOV ADC execution identity mismatch')
    shared_normal_phase_bounds(events.trajectory_cycles_m,frame)
    error = check_receiver_reference(events,_rf_center_phases(seq,events,geometry),inplane_center(center,frame))
    require(hashlib.sha256(read_bytes(path)).hexdigest()==snapshot['execution_sha256'],
            'FOV execution changed during audit')
    status = 'passed_orthogonal_rf_adc_fov' if declared_frame is None else OBLIQUE_STATUS
    return dict(schema_version=1,status=status,
                execution_sha256=snapshot['execution_sha256'],
                center_scanner_m=center.tolist(),logical_to_scanner=frame.tolist(),
                max_receiver_phase_error_rad=error,hardware='not_checked')


def checked_fov_center(record, snapshot, frame, slice_position, *, allow_oblique=False):
    """Bind a validated declaration to the existing independently audited RF plane."""
    require(isinstance(record,dict) and record.get('schema_version') == 1
            and record.get('status') == (OBLIQUE_STATUS if allow_oblique else 'passed_orthogonal_rf_adc_fov')
            and record.get('execution_sha256')==snapshot['execution_sha256']
            and record.get('hardware')=='not_checked', 'Invalid FOV validation identity')
    require(np.array_equal(record.get('logical_to_scanner'),frame), 'FOV frame mismatch')
    error=record.get('max_receiver_phase_error_rad')
    require(isinstance(error,(int,float)) and not isinstance(error,bool)
            and np.isfinite(error) and 0<=error<=PHASE_ATOL_RAD, 'Invalid FOV phase error')
    center=_centre(record.get('center_scanner_m'),frame,snapshot['validation']['metadata'])
    require(abs(float(frame[:,2] @ (center-np.asarray(slice_position)))) <= PLANE_OFFSET_ATOL_M,
            'FOV centre disagrees with RF plane')
    return center


def compiled_oblique_prescription(snapshot):
    """Resolve immutable compiled geometry, not a second planning request.

    This checks the stored metadata and physical ADC fit. A caller authorizing
    acquisition must also independently re-audit the exact execution file.
    """
    record = snapshot['validation'].get('fov_position')
    require(isinstance(record,dict) and record.get('status') == OBLIQUE_STATUS,
            'Explicit oblique preview needs a compiled oblique execution')
    frame = check_shared_preview_profile(snapshot,prescribed_frame=record.get('logical_to_scanner'))
    center = _centre(record.get('center_scanner_m'),frame,snapshot['validation']['metadata'])
    normal = frame[:,2]
    offset = float(normal @ center)
    checked_fov_center(record,snapshot,frame,normal*offset,allow_oblique=True)
    return frame, tuple(normal.tolist()), offset


def _source_geometry(path,snapshot):
    seq=_read_sequence(path)
    frame=check_shared_preview_profile(snapshot)
    axis='xyz'[int(np.argmax(np.abs(frame[:,2])))]
    normal=np.abs(frame[:,2])
    rf=next((seq.get_block(i) for i in seq.block_events if seq.get_block(i).rf is not None),None)
    require(rf is not None,'No RF excitation')
    g=float(_gradient(rf) @ normal)
    require(abs(g)>0,'RF plane does not match encoding')
    offset=float(rf.rf.freq_offset)/g
    options=SharedWaterPreviewOptions(sampling='shared_water',threads=1,normal_axis=axis,offset_mm=offset*1000)
    geometry=check_preview_request(snapshot,path,options)
    events=load_adc_events(path,snapshot)
    require(np.all(events.frequency_hz==0),'Source must have zero ADC frequency')
    check_receiver_reference(events,_rf_center_phases(seq,events,geometry),np.zeros(3))
    return frame,axis,offset


def _write_adc_template(source,destination,events,center,frame):
    pp=official_pypulseq()
    seq=_read_sequence(source,template=True)
    require(set(seq.definitions)<=SUPPORTED_DEFINITIONS,'Source has unknown or already positioned definitions')
    old_soft=_soft_delay_rows(seq)
    require(bool(old_soft),'Expected TE/TR Soft Delay template')
    shift=inplane_center(center,frame)
    rows=[]
    for j,k,_ in _readout_rows(events):
        block_id=int(events.block_ids[j])
        b=seq.get_block(block_id)
        require(b.rf is None and b.soft_delay is None and not getattr(b,'trigger',None),
                'Unsupported ADC block')
        a=deepcopy(b.adc)
        require(a is not None and a.freq_offset==0,'Expected unpositioned ADC event')
        f,p=scalar_adc_shift(k,events.dwell_s[j],shift)
        a.freq_offset=f
        a.phase_offset=wrap_phase(float(a.phase_offset)+p)
        if hasattr(a,'id'): delattr(a,'id')
        duration=float(seq.block_durations[block_id])
        others=[getattr(b,key) for key in ('gx','gy','gz') if getattr(b,key) is not None]
        if b.label: others.extend(b.label.values())
        seq.set_block(block_id,a,*others,pp.make_delay(duration))
        require(abs(float(seq.block_durations[block_id])-duration)<=1e-12,'ADC block duration changed')
        rows.append((block_id,f,a.phase_offset))
    name=seq.definitions.get('Name') or 'Selective GRE'
    require(isinstance(name,str) and '\n' not in name and '\r' not in name,'Invalid source name')
    seq.set_definition('Name',f'{name} [XYZ {", ".join(format(x*1000,"+.6g") for x in center)} mm]')
    seq.set_definition(CENTER_DEFINITION,center.tolist())
    require(seq.check_timing()[0],'Derived FOV timing failed')
    seq.write(str(destination),create_signature=True,remove_duplicates=False)
    reloaded=_read_sequence(destination,template=True)
    require(_soft_delay_rows(reloaded)==old_soft,'Soft Delay blocks changed')
    return rows


def _check_adc_derivation(before,after,old_events,new_events,shift):
    """Reuse the existing event verifier, exempt only independently checked ADC offsets."""
    from sequence_backend.soft_delay import check_events,measure_gre
    require(list(before.block_events)==list(after.block_events),'Block IDs changed')
    np.testing.assert_allclose(list(before.block_durations.values()),list(after.block_durations.values()),rtol=0,atol=1e-12)
    for key in ('block_ids','counts','rf_block_ids','dwell_s'):
        np.testing.assert_array_equal(getattr(old_events,key),getattr(new_events,key))
    np.testing.assert_allclose(old_events.sample_times_s,new_events.sample_times_s,rtol=0,atol=1e-10)
    np.testing.assert_allclose(old_events.trajectory_cycles_m,new_events.trajectory_cycles_m,rtol=0,atol=1e-4)
    require(old_events.labels.keys()==new_events.labels.keys(),'Label names changed')
    for key in old_events.labels: np.testing.assert_array_equal(old_events.labels[key],new_events.labels[key])
    for j,k,tau in _readout_rows(old_events):
        residual=(new_events.phase_rad[j]-old_events.phase_rad[j]
                +2*np.pi*((new_events.frequency_hz[j]-old_events.frequency_hz[j])*tau+k@shift))
        require(np.max(np.abs(np.angle(np.exp(1j*residual))))<=PHASE_ATOL_RAD,
                'Serialized ADC offset disagrees with source-relative FOV shift')
    blocks={}
    for i in before.block_events:
        b=before.get_block(i)
        if b.adc is not None:
            b=deepcopy(b)
            a=after.get_block(i).adc
            require(a is not None,'ADC event removed')
            b.adc.freq_offset,b.adc.phase_offset=a.freq_offset,a.phase_offset
        blocks[i]=b
    check_events(SimpleNamespace(block_events=before.block_events,get_block=blocks.__getitem__),after)
    ta,_=measure_gre(before); tb,_=measure_gre(after)
    for key in ('TE','TR'): require(abs(ta[key]-tb[key])<=1e-9,'TE/TR changed')


def derive_fov_template(source, output, geometry):
    """Consume existing ScanGeometry (box-local axes = signed logical frame).

    No resizing or rotation. The source must be unpositioned in-plane, but
    may already have a nonzero RF carrier-plane position. Reuse 4.3a if the
    target normal coordinate changes. Publish one final signed template.
    """
    from sequence_backend.soft_delay import describe,provider
    require(isinstance(geometry,ScanGeometry),'Expected existing ScanGeometry')
    source,output=Path(source),Path(output).absolute()
    require(output.parent.is_dir() and not output.exists() and not output.is_symlink(),
            'Choose a new FOV derivation directory')
    data=read_bytes(source); digest=hashlib.sha256(data).hexdigest()
    provider()
    with tempfile.TemporaryDirectory(prefix='.fov-position-',dir=output.parent) as tmp:
        root=Path(tmp); original=root/'source.seq'; original.write_bytes(data)
        original_schema=describe(original)
        source_seq=_read_sequence(original,template=True)
        require(set(source_seq.definitions)<=SUPPORTED_DEFINITIONS,'Source has unknown or already positioned definitions')
        old_path,old_snap=_validated_default(original,root/'old_default')
        frame,axis,old_offset=_source_geometry(old_path,old_snap)
        metadata=old_snap['validation']['metadata']
        require(np.shape(geometry.rotation_local_to_scanner)==(3,3)
                and np.allclose(geometry.rotation_local_to_scanner,frame,atol=1e-10,rtol=0),'Rotation changes are not enabled')
        require(np.shape(geometry.fov_local_m)==(3,) and np.allclose(geometry.fov_local_m,metadata['recon_fov_m'],atol=1e-10,rtol=0),
                'FOV size changes are not enabled')
        center=_centre(geometry.center_scanner_m,frame,metadata)
        target=float(np.abs(frame[:,2])@center)
        template=original; base_path=old_path; base_snap=old_snap
        # Reuse the already verified RF-only transformation (do not duplicate it).
        if abs(target-old_offset)>PLANE_OFFSET_ATOL_M:
            derive_slice_template(original,root/'rf_shift',axis,target*1000)
            template=root/'rf_shift/template.seq'
            base_path,base_snap=_validated_default(template,root/'rf_default')
            _source_geometry(base_path,base_snap)
        base_events=load_adc_events(base_path,base_snap)
        stage=root/'publish'; stage.mkdir(); candidate=stage/'template.seq'
        _write_adc_template(template,candidate,base_events,center,frame)
        schema=describe(candidate)
        require(schema['parameters']==original_schema['parameters'],'Soft Delay parameter schema changed')
        new_path,new_snap=_validated_default(candidate,root/'new_default')
        require(new_snap['validation']['metadata']==metadata,'Reconstruction metadata changed')
        verified=audit_fov_execution(new_path,new_snap)
        require(verified is not None,'FOV centre definition lost during serialization')
        np.testing.assert_allclose(verified['center_scanner_m'],center,rtol=0,atol=1e-8)
        new_events=load_adc_events(new_path,new_snap)
        _check_adc_derivation(_read_sequence(base_path),_read_sequence(new_path),base_events,new_events,inplane_center(center,frame))
        base_defs=jsonable(_read_sequence(template,template=True).definitions)
        new_defs=jsonable(_read_sequence(candidate,template=True).definitions)
        ignore={'Name','TotalDuration',CENTER_DEFINITION}
        require({k:v for k,v in base_defs.items() if k not in ignore}=={k:v for k,v in new_defs.items() if k not in ignore},
                'Unexpected definition changes')
        report=dict(schema_version=1,operation='orthogonal_rf_adc_fov_position_v1',source_template_sha256=digest,
                    derived_template_sha256=schema['source_sha256'],fov_position=verified,
                    source_offset_m=old_offset,target_offset_m=target,hardware='not_checked')
        (stage/'derivation.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
        require(hashlib.sha256(read_bytes(source)).hexdigest()==digest,'Source changed during derivation')
        require(not output.exists() and not output.is_symlink(),'Output already exists')
        stage.rename(output)
    return report


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('--center-mm',type=float,nargs=3,required=True,metavar=('X','Y','Z'))
    p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args(argv)
    with tempfile.TemporaryDirectory(prefix='mri4all-fov-cli-') as tmp:
        _,snap=_validated_default(a.source,Path(tmp)/'default')
        frame=check_shared_preview_profile(snap)
        geometry=ScanGeometry(mm_to_m(a.center_mm),np.asarray(snap['validation']['metadata']['recon_fov_m']),frame)
        report=derive_fov_template(a.source,a.output_dir,geometry)
    print(json.dumps(report,indent=2,allow_nan=False))
    print('DERIVED TEMPLATE:',a.output_dir/'template.seq')
    return 0


if __name__=='__main__':
    raise SystemExit(main())
