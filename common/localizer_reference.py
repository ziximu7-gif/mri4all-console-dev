"""Read-only scanner-space reference images from a completed imported Localizer.

The existing snapshot and acquisition/reconstruction reports are the source of
truth. No sequence regeneration, image resampling or patient geometry.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from common.geometry import ImagePlaneGeometry
from common.koma_preview import check_queued_preview_report
from sequence_backend.localizer import (PROFILE, PLANES, FRAMES, MAX_MATRIX,
                                         checked_localizer_validation)
from sequence_backend.slice_geometry import proper_rotation
from sequence_backend.snapshot import require
from sequence_backend.trajectory import integer_vector
from services.acq.localizer import GEOMETRY_SCOPE, digest


@dataclass(frozen=True)
class ReferencePlane:
    slc: int
    name: str
    image: np.ndarray
    geometry: ImagePlaneGeometry
    position_m: tuple[float, float, float]
    image_sha256: str


@dataclass(frozen=True)
class LocalizerReference:
    exam_id: str
    scan_id: str
    folder: Path
    execution_sha256: str
    mrd_sha256: str
    reference_fov_m: float
    planes: tuple[ReferencePlane, ...]


def is_imported_localizer(scan_task):
    """Role indication only: never grants reference eligibility by itself."""
    if scan_task is None or scan_task.sequence != 'imported_pulseq':
        return False
    return (scan_task.processing.recon_mode == 'mrpro_pulseq_localizer'
            or getattr(getattr(scan_task.pulseq, 'koma_preview', None), 'sampling', None)
            == 'localizer_water')


def image_plane_geometry(frame, position_m, matrix, fov_m):
    """Map MRpro voxel centres to existing ImagePlaneGeometry edge coordinates.

    MRpro image [phase, read]: voxel (j,i) is at
    position + R @ [(i - Nx//2)*dx, (j - Ny//2)*dy, 0].
    PyQtGraph and GLImageItem use [i+.5,j+.5] for that voxel centre.
    ImagePlaneGeometry uses the midpoint of the displayed rectangle, not
    the acquisition position. They differ by -half a pixel for even axes.
    Keep acquisition position separately; do not shift the image data.
    """
    r = proper_rotation(frame)
    position = np.asarray(position_m, dtype=float)
    require(position.shape == (3,) and np.all(np.isfinite(position)),
            'Invalid image acquisition position')
    nx, ny, nz = map(int, integer_vector(matrix, 3, 'ReconMatrix'))
    fov = np.asarray(fov_m, dtype=float)
    require(nz == 1 and 2 <= nx <= MAX_MATRIX and 2 <= ny <= MAX_MATRIX
            and fov.shape == (3,) and np.all(np.isfinite(fov)) and np.all(fov > 0),
            'Invalid Localizer reconstruction matrix or FOV')
    dx, dy = fov[0]/nx, fov[1]/ny
    midpoint = position + r @ np.array([((nx-1)/2 - nx//2)*dx,
                                         ((ny-1)/2 - ny//2)*dy, 0.])
    return ImagePlaneGeometry(center_scanner_m=midpoint,
        horizontal_scanner=r[:,0].copy(), vertical_scanner=r[:,1].copy(),
        normal_scanner=r[:,2].copy(), width_m=float(fov[0]), height_m=float(fov[1]),
        rows=ny, columns=nx)


def _checked_path(folder, relative):
    """Only expected, real files within the scan; reject symlink components."""
    path = folder / relative
    require(path.is_file() and all(not p.is_symlink() for p in (path, *path.parents)
                                   if p == folder or folder in p.parents),
            'Missing or unsafe Localizer reference file: '+str(relative))
    return path


def _read_report(folder, relative):
    value = json.loads(_checked_path(folder, relative).read_text(encoding='utf-8'))
    require(isinstance(value, dict), 'Invalid Localizer report: '+str(relative))
    json.dumps(value, allow_nan=False)
    return value


def _load_array(folder, relative, sha, shape, kinds):
    path = _checked_path(folder, relative)
    # A validated <=256x256 array is small. Avoid reading arbitrary files
    # or allowing pickle, and hash the exact bytes that are decoded.
    require(path.stat().st_size <= 16*np.prod(shape)+65536, 'Oversized Localizer array')
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == sha, 'Localizer image hash mismatch: '+str(relative))
    value = np.load(io.BytesIO(data), allow_pickle=False)
    if not isinstance(value, np.ndarray):
        value.close()
        raise ValueError('Expected a single Localizer NPY array')
    require(value.shape == shape and value.dtype.kind in kinds and np.all(np.isfinite(value)),
            'Invalid Localizer image shape or dtype: '+str(relative))
    return value


def _completed_folder(folder, completed_root):
    folder = Path(folder).absolute()
    require(folder.is_dir() and not folder.is_symlink()
            and folder.parent.resolve() == Path(completed_root).resolve(),
            'Localizer reference must be a completed scan folder')
    return folder


def reference_from_snapshot(folder, scan_task, snapshot, *, completed_root, exam_id):
    """Build all three planes or fail before publishing any reference.

    Caller must supply the result of task.read_imported_snapshot; verify
    execution byte identity again and cross-link all persisted reports.
    This is a read-only display admission check, not a new scanner audit.
    """
    folder = _completed_folder(folder, completed_root)
    require(is_imported_localizer(scan_task) and scan_task.id and exam_id
            and scan_task.exam.id == exam_id, 'Localizer reference is not from the current exam')
    p = scan_task.pulseq
    require(p is not None and p.status == 'reconstructed' and p.acquisition_mode == 'koma_mrpro'
            and scan_task.processing.recon_mode == 'mrpro_pulseq_localizer'
            and getattr(p.koma_preview, 'sampling', None) == 'localizer_water'
            and scan_task.journal.fail_stage == 'none' and bool(scan_task.journal.reconstruction_end),
            'Localizer has no completed reconstruction')
    require(all(snapshot[k] == getattr(p,k) for k in ('template_id','protocol_id','execution_sha256'))
            and scan_task.parameters == snapshot['parameters_s'], 'Localizer task/snapshot identity mismatch')
    sha = snapshot['execution_sha256']
    require(digest(_checked_path(folder,'seq/execution.seq')) == sha, 'Localizer execution hash mismatch')
    audit = checked_localizer_validation(snapshot['validation'])
    require(audit is not None and audit['execution_sha256'] == sha, 'Missing verified Localizer audit')
    acq = _read_report(folder,'rawdata/acquisition.json')
    check_queued_preview_report(p.koma_preview, acq, sha)
    require(acq['localizer_audit'] == audit and acq['backend'] == 'koma'
            and acq['model']['geometry_scope'] == GEOMETRY_SCOPE
            and acq['additional_phase_correction'] is False and acq['hardware'] == 'not_checked',
            'Localizer acquisition geometry/provenance mismatch')
    mrd_sha = acq['mrd']['sha256']
    require(acq['mrd']['roundtrip'] == 'passed' and acq['files_sha256']['acquisition.mrd'] == mrd_sha
            and digest(_checked_path(folder,'rawdata/acquisition.mrd')) == mrd_sha,
            'Localizer MRD hash mismatch')
    recon = _read_report(folder,'other/mrpro/reconstruction.json')
    require(recon['schema_version'] == 1 and recon['profile'] == PROFILE
            and recon['status'] == 'reconstructed_localizer_offline' and recon['engine'] == 'mrpro'
            and recon['execution_sha256'] == sha and recon['mrd_sha256'] == mrd_sha
            and recon['geometry_scope'] == GEOMETRY_SCOPE and recon['hardware'] == 'not_checked'
            and recon['additional_phase_correction'] is False,
            'Localizer reconstruction provenance mismatch')
    m = audit['metadata']; fov = np.asarray(m['recon_fov_m'],dtype=float)
    reference_mm = audit['reference_fov_mm']
    require(fov.shape == (3,) and np.all(np.isfinite(fov)) and np.all(fov > 0)
            and abs(fov[0]-fov[1]) <= 1e-10
            and reference_mm == [float(fov[0])*1000]*3
            and recon['reference_fov_mm'] == reference_mm,
            'Localizer reference FOV mismatch')
    require(len(recon['groups']) == len(scan_task.results) == 3, 'Localizer requires three complete image results')
    by_view = {r.autoload_viewer:r for r in scan_task.results}
    require(set(by_view) == {1,2,3}, 'Localizer result viewer mapping mismatch')
    planes = []
    for i,(name, expected, row) in enumerate(zip(PLANES,audit['groups'],recon['groups'])):
        prefix = Path('other/mrpro') / name.lower()
        relative = prefix/'image_magnitude.npy'
        item = by_view[i+1]
        require(item.type == 'image' and item.file_path == relative.as_posix(),
                'Localizer result path/type mismatch: '+name)
        require(row['slc'] == expected['slc'] == i and row['name'] == expected['name'] == name
                and row['image_axis_order'] == 'phase_read' and row['recon_matrix'] == m['recon_matrix']
                and row['recon_fov_m'] == m['recon_fov_m']
                and row['additional_phase_correction'] is False,
                'Localizer reconstructed image metadata mismatch: '+name)
        frame = proper_rotation(row['logical_to_scanner'])
        require(np.array_equal(frame, expected['logical_to_scanner'])
                and np.array_equal(frame, np.rint(frame))
                and np.array_equal(np.abs(frame[:,2]), np.abs(FRAMES[i][:,2])),
                'Localizer reconstructed frame mismatch: '+name)
        position = row['position_m']
        require(np.array_equal(position, expected['center_scanner_m'])
                and np.array_equal(position, np.zeros(3)), 'Localizer position mismatch: '+name)
        geometry = image_plane_geometry(frame, position, m['recon_matrix'], fov)
        shape = (geometry.rows, geometry.columns)
        require(row['image_shape'] == list(shape)
                and row['image_path'] == (Path(name.lower())/'image_complex.npy').as_posix(),
                'Localizer image layout mismatch: '+name)
        hashes = row['files_sha256']
        magnitude = _load_array(folder,relative,hashes['image_magnitude.npy'],shape,'fiu')
        complex_image = _load_array(folder,prefix/'image_complex.npy',hashes['image_complex.npy'],shape,'c')
        require(np.array_equal(magnitude, np.abs(complex_image)), 'Localizer magnitude differs from complex image: '+name)
        magnitude.setflags(write=False)
        for vector in (geometry.center_scanner_m,geometry.horizontal_scanner,
                       geometry.vertical_scanner,geometry.normal_scanner):
            vector.setflags(write=False)
        planes.append(ReferencePlane(i,name,magnitude,geometry,tuple(map(float,position)),hashes['image_magnitude.npy']))
    return LocalizerReference(exam_id,scan_task.id,folder,sha,mrd_sha,float(fov[0]),tuple(planes))


def read_completed_localizer_reference(folder, scan_task, *, completed_root, exam_id):
    """Use the existing immutable ScanTask snapshot reader; no library needed."""
    from common import task
    folder = _completed_folder(folder,completed_root)
    snapshot = task.read_imported_snapshot(folder,scan_task)
    return reference_from_snapshot(folder,scan_task,snapshot,completed_root=completed_root,exam_id=exam_id)
