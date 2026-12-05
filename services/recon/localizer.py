"""Reconstruct three verified groups of one Localizer MRD; use the existing MRpro core."""
from __future__ import annotations

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import tempfile

import numpy as np

from common.acquisition_data import TRAJECTORY_CONVENTION, PHASE_CONVENTION
from common.koma_preview import shared_normal_phase_bounds
from sequence_backend.localizer import PROFILE, PLANES
from sequence_backend.snapshot import require
from services.acq.localizer import (GEOMETRY_SCOPE, RAW_FILES, digest, checked_file,
                                      verify_localizer_acquisition)


def reconstruct_groups(path, groups, mrd_report):
    """Shared MRD checks and MRpro 2D numerical core, with actual SLC counters.

    Expected groups are independently derived from the verified full execution
    and raw samples. MRD is the reconstruction input, TSV is only an integrity
    reference. No acquisition counter, data or trajectory is edited for MRpro.
    """
    import ismrmrd
    from services.acq.mrd import prepare_mrd_groups
    from services.recon.pulseq_reconstruction import (check_header, check_acquisitions,
                                                        _reconstruct_aligned_2d)
    require(version('mrpro')=='0.261015' and version('ismrmrd')=='1.14.2',
            'MRpro/ISMRMRD version differs from verified interface')
    groups=tuple(groups)
    require(len(groups)==3, 'Localizer requires three complete groups')
    expected=prepare_mrd_groups(groups)
    context,a=groups[0]
    sha=context['execution_sha256']; m=context['validation']['metadata']
    nx,ny,nz=m['encoded_matrix']
    path=checked_file(path); file_sha=digest(path)
    require(file_sha==mrd_report['sha256'] and mrd_report['roundtrip']=='passed'
            and mrd_report['readouts']==3*ny and mrd_report['samples_per_readout']==nx
            and mrd_report['receiver_channels']==1 and mrd_report['trajectory_dimensions']==3
            and mrd_report['phase_convention']==PHASE_CONVENTION
            and mrd_report['trajectory_source']==a.trajectory_source,
            'Grouped MRD report mismatch')
    np.testing.assert_array_equal(mrd_report['adc_event_ids'],np.concatenate([r['adc_event_ids'] for r in expected]))
    require(len(mrd_report['groups'])==3, 'Missing MRD group provenance')
    with ismrmrd.File(str(path),'r') as f:
        ds=f['dataset']; header=ds.header
        require(len(ds.acquisitions)==3*ny,'Localizer MRD readout count mismatch')
        acqs=list(ds.acquisitions)
    fields=check_header(header,m,sha,ismrmrd)
    require(header.acquisitionSystemInformation.systemVendor==a.system.vendor
            and fields.get('MRI4ALL.GeometryScope')==a.system.geometry_scope
            and fields.get('MRI4ALL.AcquisitionBackend')==a.backend
            and fields.get('MRI4ALL.PhaseConvention')==a.phase_convention
            and fields.get('MRI4ALL.TrajectorySource')==a.trajectory_source,
            'Grouped MRD source convention mismatch')
    limit=header.encoding[0].encodingLimits.slice
    require((limit.minimum,limit.maximum,limit.center)==(0,2,0), 'Invalid Localizer slice limits')
    images, results=[],[]
    # Validate all groups before running any reconstruction.
    checked=[]
    for slc,(row,(context,a),record) in enumerate(zip(expected,groups,mrd_report['groups'])):
        first=slc*ny; subset=acqs[first:first+ny]
        frame=np.asarray(a.logical_to_scanner,dtype=float)
        require(record['slc']==slc and record['first_readout']==first and record['readouts']==ny,
                'MRD group chronology mismatch')
        np.testing.assert_array_equal(record['logical_to_scanner'],frame)
        np.testing.assert_allclose(record['position_m'],a.position_m,rtol=0,atol=1e-12)
        np.testing.assert_array_equal(record['adc_event_ids'],row['adc_event_ids'])
        data,traj,order,audit=check_acquisitions(subset,m,frame,grid=context['validation']['grid'],
                       position_m=a.position_m,first_readout=first,slice_index=slc)
        np.testing.assert_array_equal([r.idx.kspace_encode_step_1 for r in subset],row['lin'])
        np.testing.assert_allclose([r.sample_time_us for r in subset],row['dwell']*1e6,rtol=1e-7,atol=1e-6)
        np.testing.assert_array_equal(data,row['data'])
        np.testing.assert_array_equal(traj,row['traj'])
        shared_normal_phase_bounds((traj.astype(float).reshape(-1,3)/m['encoded_fov_m'])@frame.T,frame)
        checked.append((subset,data,traj,order,audit,frame,a.position_m))
    for slc,(subset,data,traj,order,audit,frame,position) in enumerate(checked):
        image,residual,shape=_reconstruct_aligned_2d(header,subset,m,data,traj,order)
        images.append(image)
        results.append(dict(slc=slc,name=PLANES[slc],image_axis_order='phase_read',
            logical_to_scanner=frame.tolist(),position_m=np.asarray(position).tolist(),
            recon_matrix=m['recon_matrix'],recon_fov_m=m['recon_fov_m'],image_shape=list(image.shape),
            data_shape=list(shape),forward_residual_nrmse=residual,residual_scope='diagnostic_only',
            mrd_grid_max_error_cells_xyz=audit['max_grid_error_cells_xyz'],additional_phase_correction=False))
    require(digest(path)==file_sha,'MRD changed during grouped reconstruction')
    return tuple(images),results


def reconstruct_localizer(folder,output, *, execution_path=None, expected_audit=None):
    """Publish three image results together; never modify the acquisition."""
    from matplotlib.figure import Figure
    folder,output=Path(folder),Path(output).absolute()
    require(output.parent.is_dir() and not output.exists() and not output.is_symlink(), 'Choose a new Localizer result directory')
    execution=folder/'execution.seq' if execution_path is None else Path(execution_path)
    report,groups=verify_localizer_acquisition(folder,execution_path=execution,expected_audit=expected_audit)
    raw=folder/'rawdata'
    images,rows=reconstruct_groups(raw/'acquisition.mrd',groups,report['mrd'])
    with tempfile.TemporaryDirectory(prefix='.localizer-recon-',dir=output.parent) as tmp:
        stage=Path(tmp)/'result'; stage.mkdir()
        for image,row in zip(images,rows):
            plane=stage/row['name'].lower(); plane.mkdir()
            magnitude=np.abs(image)
            np.save(plane/'image_complex.npy',image,allow_pickle=False)
            np.save(plane/'image_magnitude.npy',magnitude,allow_pickle=False)
            fig=Figure(figsize=(5.4,5.4),dpi=140,layout='constrained')
            ax=fig.subplots(); ax.imshow(magnitude,cmap='gray',origin='lower',interpolation='nearest')
            ax.set_title('KomaMRI / MRpro - '+row['name']); ax.set_xlabel('Logical read index'); ax.set_ylabel('Logical phase index')
            fig.savefig(plane/'preview.png')
            row['image_path']=str(plane.relative_to(stage)/'image_complex.npy')
            row['preview_path']=str(plane.relative_to(stage)/'preview.png')
            row['files_sha256']={name:digest(plane/name) for name in ('image_complex.npy','image_magnitude.npy','preview.png')}
        result=dict(schema_version=1,profile=PROFILE,status='reconstructed_localizer_offline',engine='mrpro',
                    mrpro_version=version('mrpro'),execution_sha256=report['execution_sha256'],
                    mrd_sha256=report['mrd']['sha256'],trajectory_convention=TRAJECTORY_CONVENTION,
                    algorithm='grouped_2d_exact_trajectory_nufft_adjoint',groups=rows,
                    reference_fov_mm=report['localizer_audit']['reference_fov_mm'],geometry_scope=GEOMETRY_SCOPE,
                    additional_phase_correction=False,hardware='not_checked')
        (stage/'reconstruction.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
        require(digest(execution)==report['execution_sha256'] and
                all(digest(raw/name)==report['files_sha256'][name] for name in RAW_FILES)
                and json.loads((raw/'acquisition.json').read_text())==report,
                'Acquisition changed during Localizer reconstruction')
        require(not output.exists() and not output.is_symlink(),'Output already exists')
        stage.rename(output)
    return result


def main(argv=None):
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source',type=Path); cli.add_argument('--output-dir',type=Path,required=True)
    args=cli.parse_args(argv)
    print(json.dumps(reconstruct_localizer(args.source,args.output_dir),indent=2,allow_nan=False))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
