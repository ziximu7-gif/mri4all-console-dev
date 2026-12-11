"""Run an offline KomaMRI simulation for a supported Legacy Pulseq file."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import traceback

from .pulseq_backend import acquire_legacy_execution, require


def main(argv=None):
    from common.koma_preview import available_cpu_count, MAX_PREVIEW_TIMEOUT_S

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execution', required=True, type=Path,
                        help='Legacy Pulseq .seq execution file')
    parser.add_argument('--task-dir', required=True, type=Path,
                        help='MRI4ALL task directory; rawdata/ and other/ are created if absent')
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--timeout-s', type=int, default=900)
    args = parser.parse_args(argv)

    try:
        require(type(args.threads) is int and 1 <= args.threads <= available_cpu_count(),
                'Koma thread count exceeds available CPU affinity')
        require(type(args.timeout_s) is int and 1 <= args.timeout_s <= MAX_PREVIEW_TIMEOUT_S,
                'Koma timeout exceeds the configured CPU preview limit')
        task_dir = args.task_dir.expanduser().absolute()
        require(not task_dir.is_symlink(), 'Task directory must not be a symlink')
        task_dir.mkdir(parents=True, exist_ok=True)
        require(task_dir.is_dir(), 'Task directory must be a regular directory')
        raw = task_dir / 'rawdata'
        other = task_dir / 'other'
        raw.mkdir(exist_ok=True)
        other.mkdir(exist_ok=True)
        report = acquire_legacy_execution(
            args.execution.expanduser(), raw, other,
            timeout_s=args.timeout_s, threads=args.threads)
        print(json.dumps(report, indent=2, allow_nan=False))
        print(f"RAW: {raw / 'raw.npy'}")
        print(f"REPORT: {other / 'koma' / 'acquisition.json'}")
        return 0
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
