"""Persistent catalogue of validated Soft Delay templates for the console.

The library admits templates for offline editing, not acquisition. It owns
neither Qt widgets nor scan tasks. The original source is content-addressed;
execution files are generated separately from the template for each task.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import tempfile

from .registry import ImportRejected, inspect_file, read_bytes
from .soft_delay import describe, materialize
from .trajectory import audit_file

SCHEMA_VERSION = 1
ENTRY_KIND = "soft_delay_template"
# An experimental software admission threshold, not a scanner safety limit.
TIMING_TOLERANCE_S = 1e-6
_ID = re.compile(r"[0-9a-f]{64}")


def _require(condition, message):
    if not condition:
        raise ImportRejected(message)


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def validate_execution(path: Path, materialization: dict, template_id: str) -> dict:
    """Check a materialized file against the initial offline editing profile.

    This is also the gate to call when edited parameters produce a new file.
    No reference FOV or Matrix can be supplied by the caller.
    """
    digest = _digest(read_bytes(path))
    _require(materialization['source_sha256'] == template_id
             and materialization['execution_sha256'] == digest,
             'Materialization provenance mismatch')
    _require(materialization['verification']['serialization'] == 'passed',
             'Materialization serialization not verified')
    info = inspect_file(path)
    _require(info['sha256'] == digest and info['format_timing_ok'],
             'Execution format/timing validation failed')
    recon = info['reconstruction_metadata']
    _require(recon['status'] == 'passed_static_profile',
             'Reconstruction metadata blocked: ' + '; '.join(recon['errors']))
    for key in ('TE', 'TR'):
        requested = materialization['requested_s'][key]
        actual = materialization['physical_timing_s'][key]
        declared = recon['normalized'][key.lower() + '_s']
        _require(all(math.isfinite(x) and x > 0 for x in (requested, actual, declared))
                 and abs(actual - requested) <= TIMING_TOLERANCE_S
                 and abs(actual - declared) <= TIMING_TOLERANCE_S,
                 f'{key}: requested, physical and declared timing disagree')
    grid = audit_file(path)
    _require(grid['source_sha256'] == digest
             and grid['geometry_source'] == 'declared_normalized_metadata'
             and grid['static_metadata_status'] == 'passed_static_profile'
             and grid['status'] == 'passed_grid_only',
             'Physical grid validation failed: ' + '; '.join(grid['errors']))
    _require(grid['rev_disagreements_if_logical_read_is_positive_x'] == 0,
             'REV disagrees with the initial +X logical readout profile')
    # The first profile does not handle parallel imaging calibration readouts.
    ima = recon['acquisition_summary']['label_ranges'].get('IMA', [0, 0])
    _require(ima == [0, 0], 'Parallel calibration/imaging labels not supported')
    return {'metadata': recon['normalized'], 'grid': grid,
            'name': info['definitions_as_parsed'].get('Name')}


class SequenceLibrary:
    """Single-writer local directory, readable by independent processes.

    Only complete entries are published. Stored JSON is a derived cache of the
    admission report, not scan authorization. Revalidate each new execution.
    """

    def __init__(self, root):
        self.root = Path(root).expanduser().resolve()

    def _entry_path(self, template_id):
        _require(isinstance(template_id, str) and _ID.fullmatch(template_id),
                 'Invalid template ID')
        return self.root / template_id

    def get(self, template_id):
        entry = self._entry_path(template_id)
        _require(entry.is_dir() and not entry.is_symlink(),
                 f'Template not found: {template_id}')
        source, manifest = entry / 'sequence.seq', entry / 'protocol.json'
        _require(not source.is_symlink() and not manifest.is_symlink()
                 and manifest.is_file(), f'Incomplete template: {template_id}')
        _require(_digest(read_bytes(source)) == template_id,
                 f'Template hash mismatch: {template_id}')
        try:
            record = json.loads(manifest.read_text(encoding='utf-8'))
            _require(record['schema_version'] == SCHEMA_VERSION
                     and record['entry_kind'] == ENTRY_KIND
                     and record['id'] == template_id
                     and record['status'] == 'registered_for_editing'
                     and record['verification']['hardware'] == 'not_checked'
                     and isinstance(record['name'], str)
                     and {p['hint'] for p in record['parameters']} == {'TE', 'TR'}
                     and len(record['metadata']['recon_matrix']) == 3
                     and len(record['metadata']['recon_fov_m']) == 3,
                     f'Invalid template manifest: {template_id}')
            # Check JSON numbers before returning data to UI clients.
            json.dumps(record, allow_nan=False)
        except (KeyError, TypeError, ValueError) as exc:
            raise ImportRejected(f'Invalid template manifest: {template_id}: {exc}') from exc
        return record

    def list(self):
        if not self.root.exists():
            return []
        return sorted((self.get(path.name) for path in self.root.iterdir()
                       if _ID.fullmatch(path.name)),
                      key=lambda record: (record['name'].casefold(), record['id']))

    def template_path(self, template_id):
        self.get(template_id)
        return self._entry_path(template_id) / 'sequence.seq'

    def import_template(self, source):
        source = Path(source)
        data = read_bytes(source)
        template_id = _digest(data)
        target = self._entry_path(template_id)
        if target.exists() or target.is_symlink():
            return self.get(template_id)
        # Work from one byte snapshot: the original .seq is never edited.
        with tempfile.TemporaryDirectory(prefix='mri4all-template-') as tmp:
            snapshot = Path(tmp) / 'source.seq'
            snapshot.write_bytes(data)
            schema = describe(snapshot)
            _require(schema['source_sha256'] == template_id,
                     'Template description provenance mismatch')
            _require({p['hint'] for p in schema['parameters']} == {'TE', 'TR'},
                     'Initial library supports TE and TR only')
            output = Path(tmp) / 'default'
            result = materialize(snapshot, output, {})
            checks = validate_execution(output / 'execution_candidate.seq', result, template_id)
            name = checks['name']
            if not isinstance(name, str) or not name.strip():
                name = source.stem
            record = {
                'schema_version': SCHEMA_VERSION, 'entry_kind': ENTRY_KIND,
                'id': template_id, 'name': name.strip(), 'source_name': source.name,
                'source_format': schema['source_format'],
                'parameters': schema['parameters'], 'range_scope': schema['range_scope'],
                'metadata': checks['metadata'],
                'default_materialization': result, 'default_grid': checks['grid'],
                'verification': {'format_timing': 'passed', 'static_metadata': 'passed',
                                 'physical_grid': 'passed', 'default_timing': 'passed',
                                 'simulation': 'not_checked', 'reconstruction': 'not_checked',
                                 'hardware': 'not_checked'},
                'status': 'registered_for_editing',
            }
        self.root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.staging-', dir=self.root) as tmp:
            staging = Path(tmp) / 'entry'
            staging.mkdir()
            (staging / 'sequence.seq').write_bytes(data)
            (staging / 'protocol.json').write_text(
                json.dumps(record, indent=2, allow_nan=False, ensure_ascii=False) + '\n',
                encoding='utf-8')
            if target.exists() or target.is_symlink():
                return self.get(template_id)
            staging.rename(target)
        return self.get(template_id)

    def remove(self, template_id):
        """Remove only a registered library copy, never the source or a scan."""
        self.get(template_id)
        entry = self._entry_path(template_id)
        with tempfile.TemporaryDirectory(prefix='.removed-', dir=self.root) as tmp:
            entry.rename(Path(tmp) / 'entry')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library', type=Path, required=True)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('import').add_argument('source', type=Path)
    sub.add_parser('list')
    sub.add_parser('show').add_argument('id')
    sub.add_parser('remove').add_argument('id')
    args = parser.parse_args(argv)
    library = SequenceLibrary(args.library)
    try:
        if args.command == 'import':
            result = library.import_template(args.source)
        elif args.command == 'list':
            result = library.list()
        elif args.command == 'show':
            result = library.get(args.id)
        else:
            library.remove(args.id)
            result = {'removed': args.id}
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    except (ValueError, AssertionError, RuntimeError, OSError) as exc:
        print(f'REJECTED: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
