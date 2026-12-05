"""Offline three-plane Localizer compiler and audit (one Pulseq execution).

Strict initial scope: sequential SLC=0,1,2 full Cartesian low-flip GRE,
common logical matrix/FOV/TE/TR, centred orthogonal scanner planes. The
profile is not a scanner authorization; grouped CPU admission re-audits it.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import numpy as np

from .registry import ImportRejected, RASTERS, jsonable, official_pypulseq, preflight, read_bytes
from .snapshot import require
from .trajectory import audit_cartesian_grid, integer_vector
from .slice_geometry import audit_rf_blocks, orthogonal_encoding_frame
from .adc_events import load_adc_events

PROFILE_KEY = 'MRI4ALLLocalizerProfile'
PROFILE = 'three_plane_cartesian_v1'
PLANES = ('Axial', 'Coronal', 'Sagittal')
FRAMES = (
    np.eye(3),
    np.array([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]]),
    np.array([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]]),
)
MAX_MATRIX = 256
MAX_DURATION_S = 60.


@dataclass(frozen=True)
class PlaneGroup:
    slc: int
    name: str
    first_readout: int
    readout_count: int
    first_sample: int
    sample_count: int

    @property
    def readouts(self):
        return slice(self.first_readout, self.first_readout + self.readout_count)

    @property
    def samples(self):
        return slice(self.first_sample, self.first_sample + self.sample_count)


def partition_readouts(counts, labels, encoded_matrix):
    """Partition by evaluated labels, not by image name or inferred geometry.

    Readout/sample ranges remain chronological; repeated LIN between different
    slices is legal. No sample is sorted, dropped, conjugated or rephased.
    """
    nx, ny, nz = map(int, integer_vector(encoded_matrix, 3, 'EncodedMatrix'))
    require(nz == 1 and 2 <= nx <= MAX_MATRIX and 2 <= ny <= MAX_MATRIX,
            'Localizer needs three complete 2D Cartesian grids <=256x256')
    n = 3 * ny
    require(np.all(integer_vector(counts, n, 'ADC counts') == nx),
            'Localizer ADC sample count differs from EncodedMatrix')
    require('SLC' in labels and 'LIN' in labels, 'Localizer requires explicit SLC and LIN labels')
    clean = {name: integer_vector(values, n, name) for name, values in labels.items()}
    require(np.array_equal(clean['SLC'], np.repeat(np.arange(3), ny)),
            'Expected sequential complete Localizer groups SLC=0,1,2')
    for key, values in clean.items():
        if key not in ('SLC', 'LIN'):
            require(np.all(values == 0), f'Nonzero {key} unsupported in Localizer')
    result = []
    for slc, name in enumerate(PLANES):
        i = slc * ny
        require(np.array_equal(np.sort(clean['LIN'][i:i+ny]), np.arange(ny)),
                f'{name}: incomplete or duplicate LIN coverage')
        result.append(PlaneGroup(slc, name, i, ny, i*nx, ny*nx))
    return tuple(result)


def audit_plane_grid(k, counts, labels, matrix, fov, group):
    """Reuse the verified single-plane grid fit and signed orthogonal frame."""
    grid = audit_cartesian_grid(np.asarray(k).T, counts, labels, matrix, fov)
    require(grid['status'] == 'passed_grid_only', f'{group.name}: physical ADC grid failed')
    frame = orthogonal_encoding_frame(grid)
    require(np.array_equal(np.abs(frame[:, 2]), np.abs(FRAMES[group.slc][:, 2])),
            f'{group.name}: SLC does not match the physical plane normal')
    return grid, frame


def _metadata(seq):
    from .normalizer import normalize
    meta, errors = normalize(jsonable(seq.definitions))
    require(meta is not None and not errors, 'Localizer metadata: ' + '; '.join(errors))
    result = asdict(meta)
    require(result['recon_matrix'][2] == result['encoded_matrix'][2] == 1,
            'Localizer requires single-slice dimensions for each group')
    # The reference volume is a common scanner-centred cube in the first GUI
    # profile. A rectangular/unequal FOV will need a separate reference policy.
    require(abs(result['recon_fov_m'][0] - result['recon_fov_m'][1]) <= 1e-10,
            'Initial Localizer requires square in-plane reconstruction FOV')
    return result


def _layout(seq, metadata):
    """Check explicit label initialization and one RF per readout.

    Views retain original block IDs. Labels come from the full interpreter
    evolution, including state inherited from earlier blocks. Each view is
    only an audit adapter; never a separately executed sub-sequence.
    """
    ids = list(seq.block_events)
    rf_ids, adc_ids, counts, dwell = [], [], [], []
    initialized = set()
    pending = False
    for i in ids:
        b = seq.get_block(i)
        require(not getattr(b, 'trigger', None), 'Triggers not supported')
        for g in (b.gx, b.gy, b.gz):
            if g is not None:
                require(g.type == 'trap' and np.all(np.isfinite([g.amplitude, g.delay,
                        g.rise_time, g.flat_time, g.fall_time]))
                        and min(g.delay, g.rise_time, g.flat_time, g.fall_time) >= 0,
                        'Only finite trapezoids supported')
        # Official PyPulseq returns a dict (or None); PyPulseqPP
        # 0.0.58 returns a list. Preserve event order in both readers.
        label_events = b.label
        if isinstance(label_events, dict):
            label_events = label_events.values()
        elif label_events is None:
            label_events = ()
        else:
            require(isinstance(label_events, (list, tuple)),
                    'Unsupported block label container')
        for label in label_events:
            if label.type == 'labelset':
                initialized.add(label.label)
        if b.rf is not None:
            require(not pending and b.adc is None and b.rf.use == 'excitation',
                    'Localizer requires one excitation before each readout')
            pending = True
            rf_ids.append(i)
        if b.adc is not None:
            require(pending and {'LIN', 'SLC'} <= initialized,
                    'Missing excitation or explicit LIN/SLC initialization before ADC')
            pending = False
            adc_ids.append(i)
            counts.append(b.adc.num_samples)
            dwell.append(b.adc.dwell)
    require(not pending, 'Unmatched excitation')
    labels = seq.evaluate_labels(evolution='adc')
    groups = partition_readouts(counts, labels, metadata['encoded_matrix'])
    # PyPulseqPP may decode num_samples as an integral float. The partition
    # check above has already rejected nonintegral/nonfinite or wrong counts.
    # Normalize only after validation; never silently truncate a sample count.
    counts = [int(n) for n in counts]
    d = np.asarray(dwell, dtype=float)
    require(np.all(np.isfinite(d)) and np.all(d > 0) and np.allclose(d,d[0],rtol=0,atol=1e-12),
            'Localizer requires a common positive ADC dwell')
    k, _, exc, ref, t = seq.calculate_kspace()
    k, exc, ref, t = (np.asarray(v,dtype=float) for v in (k,exc,ref,t))
    require(k.shape == (3, sum(counts)) and t.shape == (sum(counts),)
            and exc.shape == (len(counts),) and ref.size == 0
            and all(np.all(np.isfinite(v)) for v in (k,exc,t))
            and np.all(np.diff(t)>0) and np.all(np.diff(exc)>0), 'Invalid Localizer physical trajectory/timing')
    lines = t.reshape(len(counts), counts[0])
    require(np.allclose(np.diff(lines,axis=1),d[:,None],rtol=0,atol=1e-9)
            and np.all(lines[:,0]>exc) and np.all(lines[:-1,-1]<exc[1:]),
            'ADC sample timing or RF/ADC association mismatch')
    indices = {b:i for i,b in enumerate(ids)}
    views = []
    for i, group in enumerate(groups):
        start = 0 if i == 0 else indices[rf_ids[group.first_readout]]
        end = len(ids) if i == 2 else indices[rf_ids[groups[i+1].first_readout]]
        rs, ss = group.readouts, group.samples
        subset = {name: np.asarray(values)[rs] for name,values in labels.items()}
        p = (k[:,ss], None, exc[rs], ref, t[ss])
        views.append(SimpleNamespace(block_events=ids[start:end], get_block=seq.get_block,
                     evaluate_labels=lambda evolution='adc', subset=subset: subset,
                     calculate_kspace=lambda p=p:p))
    return groups, views, (k, exc, ref, t)


def measure_localizer_gre(seq, single_plane_measure):
    """Use the original TE/TR algorithm independently within each SLC group.

    TR is defined within a plane. Gaps between planes may be longer, but not
    shorter, than TR. All groups must have the same measured TE and TR.
    Preserve the full chronological trajectory return contract of measure_gre.
    """
    require(seq.definitions.get(PROFILE_KEY) == PROFILE, 'Missing explicit Localizer profile')
    groups, views, physics = _layout(seq, _metadata(seq))
    timings = [single_plane_measure(view)[0] for view in views]
    for key in ('TE','TR'):
        require(np.ptp([r[key] for r in timings]) <= 1e-9, f'Localizer groups have different {key}')
    result = {key:float(np.median([r[key] for r in timings])) for key in ('TE','TR')}
    exc = physics[1]
    for group in groups[1:]:
        i = group.first_readout
        require(exc[i]-exc[i-1] >= result['TR']-1e-9, 'Inter-plane RF interval shorter than TR')
    return result, physics


def _subevents(events, group):
    """Read-only subset of the existing ADC event table, with global IDs/times."""
    rs, ss = group.readouts, group.samples
    changes = {key:getattr(events,key)[rs] for key in
               ('block_ids','counts','dwell_s','frequency_hz','phase_rad','rf_block_ids','excitation_times_s')}
    changes.update(labels={name:values[rs] for name,values in events.labels.items()},
                   sample_times_s=events.sample_times_s[ss], trajectory_cycles_m=events.trajectory_cycles_m[ss])
    return replace(events, **changes)


def _audit_group(seq, view, events, metadata, group):
    from common.koma_preview import shared_normal_phase_bounds
    from .fov_position import _rf_center_phases, check_receiver_reference
    sub = _subevents(events, group)
    grid, frame = audit_plane_grid(sub.trajectory_cycles_m, sub.counts, sub.labels,
                                   metadata['encoded_matrix'], metadata['encoded_fov_m'], group)
    rf = audit_rf_blocks(view, grid, frame[:,2], 0.)
    require(all(0 < row['nominal_on_resonance_flip_rad'] <= .12 for row in rf['excitations']),
            f'{group.name}: only validated small-tip excitation is enabled')
    variation, absolute = shared_normal_phase_bounds(sub.trajectory_cycles_m,frame)
    # Centred Localizer: zero in-plane displacement. Existing GRE RF/ADC
    # reference verifier checks every readout, allowing a constant phase.
    error = check_receiver_reference(sub, _rf_center_phases(seq,sub,rf), np.zeros(3))
    return dict(**asdict(group), logical_to_scanner=frame.tolist(), center_scanner_m=[0.,0.,0.],
                adc_block_ids=sub.block_ids.tolist(), rf_block_ids=sub.rf_block_ids.tolist(),
                lin=sub.labels['LIN'].tolist(), grid=grid,
                rf_geometry=rf, max_receiver_phase_error_rad=error,
                normal_phase_variation_bound_rad=variation, normal_phase_absolute_bound_rad=absolute)


def audit_localizer_execution(source):
    """Read a signed fixed file and validate all three physical planes.

    Independent of the single-plane library/queue. This report is not an
    authorization to use its data in the existing single-plane reconstruction.
    """
    from .slice_position import _read_sequence, SUPPORTED_DEFINITIONS
    from .soft_delay import load_template, measure_gre
    source = Path(source)
    data = read_bytes(source)
    digest = hashlib.sha256(data).hexdigest()
    version, rasters = preflight(data)
    require(version == (1,5,0), 'Localizer requires fixed Pulseq 1.5.0')
    with tempfile.TemporaryDirectory(prefix='mri4all-localizer-audit-') as tmp:
        path = Path(tmp)/'execution.seq'; path.write_bytes(data)
        # Same signature-verifying pinned provider as the existing materializer.
        load_template(path, {RASTERS[k]:v for k,v in rasters.items()})
        seq = _read_sequence(path)
        require(seq.definitions.get(PROFILE_KEY) == PROFILE, 'Missing explicit Localizer profile')
        require(set(seq.definitions) <= SUPPORTED_DEFINITIONS | {PROFILE_KEY},
                'Unsupported Localizer definitions')
        metadata = _metadata(seq)
        groups, views, physics = _layout(seq,metadata)
        events = load_adc_events(path,{'execution_sha256':digest})
        require(0 < events.duration_s <= MAX_DURATION_S, 'Localizer CPU duration exceeds 60 s')
        np.testing.assert_allclose(events.trajectory_cycles_m,physics[0].T,rtol=0,atol=1e-10)
        np.testing.assert_allclose(events.sample_times_s,physics[3],rtol=0,atol=1e-10)
        timing,_ = measure_gre(seq)
        for key in ('TE','TR'):
            require(abs(timing[key]-metadata[key.lower()+'_s']) <= 1e-6,
                    f'Localizer declared {key} differs from actual timing')
        rows = [_audit_group(seq,view,events,metadata,group) for view,group in zip(views,groups)]
    require(hashlib.sha256(read_bytes(source)).hexdigest()==digest, 'Localizer execution changed during audit')
    return jsonable(dict(schema_version=1, profile=PROFILE, status='passed_localizer_offline',
            execution_sha256=digest, metadata=metadata, duration_s=events.duration_s,
            physical_timing_s=timing, groups=rows, total_readouts=len(events.block_ids),
            total_adc_samples=len(events.sample_times_s),
            reference_fov_mm=[float(metadata['recon_fov_m'][0])*1000]*3,
            simulation='not_checked', reconstruction='not_checked', hardware='not_checked'))


def localizer_grid_report(audit):
    """Summary of three independently verified grids, not a single fitted plane."""
    require(audit['schema_version']==1 and audit['profile']==PROFILE
            and audit['status']=='passed_localizer_offline' and audit['hardware']=='not_checked'
            and audit['simulation']==audit['reconstruction']=='not_checked'
            and len(audit['groups'])==3, 'Invalid Localizer audit')
    nx,ny,nz=audit['metadata']['encoded_matrix']
    require(nz==1 and audit['total_readouts']==3*ny and audit['total_adc_samples']==3*nx*ny,
            'Invalid Localizer group dimensions')
    for i,row in enumerate(audit['groups']):
        require(row['slc']==i and row['name']==PLANES[i]
                and row['first_readout']==i*ny and row['readout_count']==ny
                and row['first_sample']==i*nx*ny and row['sample_count']==nx*ny
                and row['grid']['status']=='passed_grid_only', 'Invalid Localizer group coverage')
    return dict(profile=PROFILE,status='passed_grid_only',source_sha256=audit['execution_sha256'],
                group_count=3,total_readouts=audit['total_readouts'],planes=list(PLANES))


def checked_localizer_validation(validation):
    """Verify report linkage, not physical contents. Re-audit the exact file before use."""
    grid=validation['grid']
    audit=validation.get('localizer_audit')
    grouped=grid.get('profile')==PROFILE
    require(grouped == (audit is not None), 'Missing or unexpected Localizer audit')
    if not grouped:
        return None
    require(validation.get('fov_position') is None and grid==localizer_grid_report(audit)
            and validation['execution_sha256']==audit['execution_sha256']
            and validation['metadata']==audit['metadata']
            and abs(validation['duration_s']-audit['duration_s'])<=1e-9
            and all(abs(validation['physical_timing_s'][key]-audit['physical_timing_s'][key])<=1e-9
                    for key in ('TE','TR')), 'Localizer validation linkage mismatch')
    return audit


def _write_report(path, report):
    path.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def _new_dir(output):
    output = Path(output).absolute()
    require(output.parent.is_dir() and not output.exists() and not output.is_symlink(),
            'Choose a new output directory under an existing parent')
    return output


def _materialize_into(template, stage, overrides):
    from .soft_delay import materialize
    result = materialize(template,stage/'resolved',overrides)
    resolved = stage/'resolved'
    (resolved/'execution_candidate.seq').rename(stage/'execution.seq')
    (resolved/'materialization.json').rename(stage/'materialization.json')
    resolved.rmdir()
    report = audit_localizer_execution(stage/'execution.seq')
    require(report['execution_sha256']==result['execution_sha256'], 'Localizer materialization hash mismatch')
    for key in ('TE','TR'):
        require(abs(report['physical_timing_s'][key]-result['requested_s'][key]) <= 1e-6,
                f'Localizer requested {key} differs from execution')
    return report


def materialize_localizer(template, output, overrides=None):
    """Resolve existing Soft Delay TE/TR across all three planes; offline only."""
    output = _new_dir(output)
    with tempfile.TemporaryDirectory(prefix='.localizer-resolve-',dir=output.parent) as tmp:
        stage = Path(tmp)/'publish'; stage.mkdir()
        report = _materialize_into(template,stage,{} if overrides is None else overrides)
        _write_report(stage/'localizer.json',report)
        require(not output.exists() and not output.is_symlink(), 'Output already exists')
        stage.rename(output)
    return report


def _write_three_plane_template(source, target, source_frame):
    from .slice_position import _read_sequence, SUPPORTED_DEFINITIONS, _soft_delay_rows
    from sequences.common.gradient_transform import transform_gradient_events
    pp = official_pypulseq()
    src = _read_sequence(source,template=True)
    require(set(src.definitions) <= SUPPORTED_DEFINITIONS, 'Source must be an unmarked single-plane template')
    out = pp.Sequence(system=src.system,use_block_cache=False)
    for key,value in src.definitions.items():
        if key != 'TotalDuration':
            out.set_definition(key,deepcopy(value))
    out.set_definition('Name','Localizer')
    out.set_definition(PROFILE_KEY,PROFILE)
    for slc, frame in enumerate(FRAMES):
        q = frame @ source_frame.T
        for i in src.block_events:
            b = src.get_block(i)
            require(not getattr(b,'trigger',None), 'Triggers not supported')
            duration = float(src.block_durations[i])
            gradients = transform_gradient_events([b.gx,b.gy,b.gz],q,src.system,preserve_trapezoids=True)
            events = [deepcopy(e) for e in (b.rf,b.adc) if e is not None]
            events += gradients
            for label in (b.label or {}).values():
                require(label.label == 'LIN' and label.type == 'labelset',
                        'Localizer builder requires source LIN SET labels (no other labels)')
                events.append(deepcopy(label))
            if b.adc is not None:
                require(any(e.label=='LIN' and e.type=='labelset' for e in (b.label or {}).values()),
                        'Localizer builder requires LIN SET in every ADC block')
                events.append(pp.make_label('SLC','SET',slc))
            if b.soft_delay is not None:
                require(not events, 'Soft Delay must be an empty block')
                events.append(deepcopy(b.soft_delay))
            for e in events:
                if hasattr(e,'id'):
                    delattr(e,'id')
            out.add_block(*events,pp.make_delay(duration))
            require(abs(float(list(out.block_durations.values())[-1])-duration)<=1e-12,
                    'Localizer block duration changed')
    require(out.check_timing()[0], 'Generated Localizer template timing failed')
    out.write(str(target),create_signature=True,remove_duplicates=False)
    reread = _read_sequence(target,template=True)
    expected = _soft_delay_rows(src)
    n = len(src.block_events)
    rows = [(i+slc*n,*rest) for slc in range(3) for i,*rest in expected]
    require(_soft_delay_rows(reread)==rows, 'Localizer Soft Delay rows changed')


def _compare_generated(base_path, execution_path, base_events, source_frame, metadata, report):
    from .oblique_rotation import _knots, _waveform
    from .slice_position import _read_sequence
    from .soft_delay import check_events
    src = _read_sequence(base_path); dst = _read_sequence(execution_path)
    final = load_adc_events(execution_path, {'execution_sha256':report['execution_sha256']})
    ids, actual = list(src.block_events), list(dst.block_events)
    require(len(actual)==3*len(ids), 'Localizer compiler changed block count')
    for group in partition_readouts(final.counts,final.labels,metadata['encoded_matrix']):
        q = FRAMES[group.slc] @ source_frame.T
        sub = _subevents(final,group)
        np.testing.assert_array_equal(sub.labels['LIN'],base_events.labels['LIN'])
        for field in ('counts','dwell_s','phase_rad','frequency_hz'):
            np.testing.assert_array_equal(getattr(sub,field),getattr(base_events,field))
        for field in ('sample_times_s','excitation_times_s'):
            np.testing.assert_allclose(getattr(sub,field),getattr(base_events,field)+group.slc*base_events.duration_s,
                                       rtol=0,atol=1e-9)
        np.testing.assert_allclose(sub.trajectory_cycles_m,base_events.trajectory_cycles_m@q.T,rtol=0,atol=1e-4)
        before, after = {}, {}
        for i,j in zip(ids,actual[group.slc*len(ids):(group.slc+1)*len(ids)]):
            a,b = deepcopy(src.get_block(i)),deepcopy(dst.get_block(j))
            require(abs(src.block_durations[i]-dst.block_durations[j])<=1e-12, 'Localizer block duration changed')
            knots = np.unique(_knots(a)+_knots(b))
            expected = _waveform(a,knots) @ q.T
            np.testing.assert_allclose(_waveform(b,knots),expected,rtol=5.1e-6,atol=1e-8)
            for slot in ('gx','gy','gz'):
                setattr(a,slot,getattr(b,slot))
            # Ignore only SLC added by this compiler; compare remaining events.
            b.label = {k:v for k,v in (b.label or {}).items() if v.label!='SLC'} or None
            before[i],after[i] = a,b
        check_events(SimpleNamespace(block_events=ids,get_block=before.__getitem__),
                     SimpleNamespace(block_events=ids,get_block=after.__getitem__))


def build_localizer(template, output):
    """Compile a centred axial GRE Soft Delay template to ONE Localizer .seq.

    Reuse existing timing, RF/ADC and exact rotation checks; all three planes
    share one continuous sequence. Preserve magnetization history in future
    simulation; do not claim independent identical Bloch contrast per plane.
    """
    from .slice_position import _validated_default, _read_sequence
    from .fov_position import _rf_center_phases, check_receiver_reference
    from common.koma_preview import shared_normal_phase_bounds
    output = _new_dir(output); template = Path(template)
    data = read_bytes(template); digest = hashlib.sha256(data).hexdigest()
    with tempfile.TemporaryDirectory(prefix='.localizer-build-',dir=output.parent) as tmp:
        root=Path(tmp); source=root/'source.seq'; source.write_bytes(data)
        base_path,snap=_validated_default(source,root/'base')
        metadata = snap['validation']['metadata']
        source_frame = orthogonal_encoding_frame(snap['validation']['grid'])
        require(np.array_equal(np.abs(source_frame[:,2]),[0.,0.,1.]), 'Use a centred axial source template')
        seq=_read_sequence(base_path); base=load_adc_events(base_path,snap)
        rf=audit_rf_blocks(seq,snap['validation']['grid'],source_frame[:,2],0.)
        check_receiver_reference(base,_rf_center_phases(seq,base,rf),np.zeros(3))
        shared_normal_phase_bounds(base.trajectory_cycles_m,source_frame)
        stage=root/'publish'; stage.mkdir()
        target=stage/'localizer.seq'
        _write_three_plane_template(source,target,source_frame)
        report=_materialize_into(target,stage,{})
        _compare_generated(base_path,stage/'execution.seq',base,source_frame,metadata,report)
        report['source_template_sha256']=digest
        report['localizer_template_sha256']=hashlib.sha256(read_bytes(target)).hexdigest()
        _write_report(stage/'localizer.json',report)
        require(hashlib.sha256(read_bytes(template)).hexdigest()==digest, 'Source template changed during compilation')
        require(not output.exists() and not output.is_symlink(), 'Output already exists')
        stage.rename(output)
    return report


def main(argv=None):
    from .soft_delay import parse_overrides
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest='command',required=True)
    build=sub.add_parser('build'); build.add_argument('source',type=Path); build.add_argument('--output-dir',type=Path,required=True)
    audit=sub.add_parser('audit'); audit.add_argument('source',type=Path)
    materialize=sub.add_parser('materialize'); materialize.add_argument('source',type=Path)
    materialize.add_argument('--output-dir',type=Path,required=True); materialize.add_argument('--set',action='append',default=[])
    args=cli.parse_args(argv)
    try:
        if args.command=='build': report=build_localizer(args.source,args.output_dir)
        elif args.command=='materialize': report=materialize_localizer(args.source,args.output_dir,parse_overrides(args.set))
        else: report=audit_localizer_execution(args.source)
        print(json.dumps(report,indent=2,allow_nan=False))
    except (ValueError,AssertionError,RuntimeError,OSError) as exc:
        print(f'REJECTED: {type(exc).__name__}: {exc}')
        return 2
    return 0


if __name__=='__main__':
    raise SystemExit(main())
