"""Explicit offline orthogonal Koma/ISMRMRD/MRpro preview of a task snapshot."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from common.koma_preview import available_cpu_count
from sequence_backend.snapshot import copy_snapshot, require
from .pulseq_backend import acquire
from services.recon.pulseq_reconstruction import reconstruct


def run(snapshot_dir, output, normal, offset_m, *, threads=2, timeout_s=900):
    snapshot_dir, output = Path(snapshot_dir).resolve(), Path(output).absolute()
    require(output.parent.is_dir() and not output.exists() and not output.is_symlink(),
            'Choose a new preview output directory')
    require(1 <= threads <= available_cpu_count(), 'Insufficient CPU affinity for preview')
    output.mkdir()
    (output/'seq').mkdir()
    (output/'rawdata').mkdir()
    copy_snapshot(snapshot_dir, output/'seq')
    acquisition = acquire(output/'seq',output/'rawdata',threads=threads,timeout_s=timeout_s,
                          slice_prescription=(normal,offset_m))
    reconstruction = reconstruct(output,output/'mrpro')
    return dict(acquisition=acquisition,reconstruction=reconstruction)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--snapshot-dir',type=Path,required=True,help='Existing five-file seq snapshot (read only)')
    p.add_argument('--output-dir',type=Path,required=True,help='New offline output directory')
    p.add_argument('--normal',nargs=3,type=float,required=True,help='Signed scanner XYZ unit axis')
    p.add_argument('--offset-mm',type=float,required=True)
    p.add_argument('--threads',type=int,default=min(4,available_cpu_count()))
    p.add_argument('--timeout-s',type=int,default=900)
    args = p.parse_args(argv)
    report = run(args.snapshot_dir,args.output_dir,args.normal,args.offset_mm*1e-3,
                 threads=args.threads,timeout_s=args.timeout_s)
    print(json.dumps(report,indent=2,allow_nan=False))
    print('PREVIEW:',args.output_dir/'mrpro/preview.png')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
