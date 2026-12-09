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
from collections.abc import Mapping
from numbers import Real
from pathlib import Path
import re
import sys
import tempfile
from uuid import uuid4

from .registry import ImportRejected, inspect_file, jsonable, read_bytes
from .soft_delay import describe, materialize, parse_overrides, select_values
from .trajectory import ORIENTED_PROFILE, audit_file
from . import fid_profile as fid, parameter_schema as typed

SCHEMA_VERSION = 1
ENTRY_KIND = "soft_delay_template"
NATIVE_ENTRY_KIND = "pypulseqpp_native"
# An experimental software admission threshold, not a scanner safety limit.
TIMING_TOLERANCE_S = 1e-6
_ID = re.compile(r"[0-9a-f]{64}")
_PROTOCOL_ID = re.compile(r"[0-9a-f]{32}")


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
    if materialization.get('schema_version') == fid.SCHEMA_VERSION or materialization.get('profile') == fid.PROFILE:
        return fid.validate_execution(path, materialization, template_id)
    recon = info['reconstruction_metadata']
    from .localizer import PROFILE_KEY, PROFILE as LOCALIZER_PROFILE, audit_localizer_execution, localizer_grid_report
    if PROFILE_KEY in info['definitions_as_parsed']:
        _require(info['definitions_as_parsed'][PROFILE_KEY] == LOCALIZER_PROFILE,
                 'Unsupported Localizer profile')
        # Explicit marker selects a separate strict three-plane physical audit.
        # Never reinterpret a blocked single-plane grid as a successful one.
        audit = audit_localizer_execution(path)
        _require(audit['execution_sha256'] == digest,
                 'Localizer execution SHA256 mismatch')
        # The static validator returns asdict(CartesianMetadata), with tuple
        # vectors. The Localizer audit is already a JSON-compatible record,
        # with list vectors. Compare the same representation, without rounding
        # or changing any numeric values, and keep both source reports intact.
        normalized = jsonable(recon['normalized'])
        _require(isinstance(normalized, dict), 'Localizer normalized metadata missing or invalid')
        _require(audit['metadata'] == normalized, 'Localizer normalized metadata mismatch')
        _require(abs(audit['duration_s']-materialization['duration_s']) <= 1e-9,
                 'Localizer execution duration mismatch: '
                 f"audit={audit['duration_s']!r} s, materialization={materialization['duration_s']!r} s")
        for key in ('TE', 'TR'):
            requested = materialization['requested_s'][key]
            actual = materialization['physical_timing_s'][key]
            measured = audit['physical_timing_s'][key]
            declared = audit['metadata'][key.lower()+'_s']
            _require(all(math.isfinite(x) and x > 0 for x in (requested,actual,measured,declared))
                     and abs(actual-measured) <= 1e-9
                     and abs(measured-requested) <= TIMING_TOLERANCE_S
                     and abs(measured-declared) <= TIMING_TOLERANCE_S,
                     f'Localizer {key}: requested, physical and declared timing disagree')
        return jsonable(dict(metadata=audit['metadata'],grid=localizer_grid_report(audit),
                    localizer_audit=audit,name=info['definitions_as_parsed'].get('Name')))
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
    if grid.get('profile') == ORIENTED_PROFILE:
        _require(grid['rev_values'] == [0] and grid['acquisition_geometry_status'] == 'not_checked',
                 'Invalid oriented offline grid report')
    else:
        _require(grid['rev_disagreements_if_logical_read_is_positive_x'] == 0,
                 'REV disagrees with the initial +X logical readout profile')
    # The first profile does not handle parallel imaging calibration readouts.
    ima = recon['acquisition_summary']['label_ranges'].get('IMA', [0, 0])
    _require(ima == [0, 0], 'Parallel calibration/imaging labels not supported')
    result = {'metadata': recon['normalized'], 'grid': grid,
              'name': info['definitions_as_parsed'].get('Name')}
    if {'MRI4ALLFOVCenterScannerM','MRI4ALLFOVFrameScanner'} & set(info['definitions_as_parsed']):
        from sequence_backend.fov_position import audit_fov_execution
        snapshot = dict(execution_sha256=digest, validation=dict(result, duration_s=materialization['duration_s']))
        positioned = audit_fov_execution(path, snapshot)
        _require(positioned is not None, 'FOV centre definition lost')
        result['fov_position'] = positioned
    return jsonable(result)


def _parameter_values(template, overrides):
    if fid.is_fid(template) or template.get('entry_kind') == NATIVE_ENTRY_KIND:
        return typed.select_values(template['parameters'], overrides)
    _require(isinstance(overrides, Mapping), 'Parameters must be a mapping in seconds')
    _require(all(isinstance(value, Real) and not isinstance(value, bool)
                 and math.isfinite(value) for value in overrides.values()),
             'Parameters must be finite numbers in seconds')
    return select_values(template['parameters'], overrides)


def _protocol_name(name):
    _require(isinstance(name, str) and 0 < len(name.strip()) <= 128,
             'Protocol name must contain 1 to 128 characters')
    _require(not any(ord(char) < 32 or ord(char) == 127 for char in name),
             'Protocol name must not contain control characters')
    return name.strip()


def _native_template_id(sequence_name, provider_version, files):
    identity = {
        'provider': 'pypulseqpp',
        'provider_version': provider_version,
        'sequence_name': sequence_name,
        'files': [
            {'name': item['name'], 'sha256': item['sha256'],
             'size_bytes': item['size_bytes']}
            for item in files
        ],
    }
    encoded = json.dumps(identity, sort_keys=True, separators=(',', ':'),
                         allow_nan=False).encode('utf-8')
    return _digest(encoded)


def _check_native_entry(record, entry, template_id):
    from . import pypulseqpp_adapter as native
    _require(record['schema_version'] == 1
             and record['entry_kind'] == NATIVE_ENTRY_KIND
             and record['id'] == template_id
             and record['status'] == 'registered_for_editing'
             and record['provider'] == 'pypulseqpp'
             and record['provider_version'] == native.PROVIDER_VERSION
             and record['sequence_name'] in native.list_sequences(),
             'Invalid PyPulseqPP native template manifest')
    schema = native.describe(record['sequence_name'])
    _require(record['parameters'] == schema['parameters']
             and record['default_parameter_values'] == typed.select_values(schema['parameters'], {}),
             'Native parameter schema/defaults differ from the installed provider')
    files = record['files']
    _require(isinstance(files, list) and files
             and files[0]['name'] == 'sequence.seq'
             and record['default_generation']['files'] == files
             and record['default_parameter_values'] ==
                 record['default_generation']['parameter_values'],
             'Invalid Native sequence file manifest')
    names = set()
    for item in files:
        name = item['name']
        _require(isinstance(name, str) and Path(name).name == name
                 and name.endswith('.seq') and name not in names,
                 'Invalid Native sequence-chain file name')
        names.add(name)
        path = entry / name
        _require(path.is_file() and not path.is_symlink(),
                 'Missing Native sequence-chain file: ' + name)
        data = read_bytes(path)
        _require(_digest(data) == item['sha256']
                 and len(data) == item['size_bytes'],
                 'Native sequence-chain file hash/size mismatch: ' + name)
    _require(_native_template_id(record['sequence_name'], record['provider_version'], files)
             == template_id, 'Native template identity mismatch')
    _require(record['verification']['hardware'] == 'not_checked'
             and record['default_generation']['status'] == 'offline_candidate_only',
             'Native template must remain an offline candidate')
    json.dumps(record, allow_nan=False)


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
        _require(not manifest.is_symlink() and manifest.is_file(),
                 f'Incomplete template manifest: {template_id}')
        try:
            record = json.loads(manifest.read_text(encoding='utf-8'))
            if record.get('entry_kind') == NATIVE_ENTRY_KIND:
                _check_native_entry(record, entry, template_id)
                return record
            _require(not source.is_symlink() and source.is_file(),
                     f'Incomplete template sequence: {template_id}')
            _require(_digest(read_bytes(source)) == template_id,
                     f'Template hash mismatch: {template_id}')
            if record.get('schema_version') == fid.SCHEMA_VERSION or record.get('entry_kind') == fid.ENTRY_KIND:
                fid.check_template(record, source, template_id)
                json.dumps(record, allow_nan=False)
                return record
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
            schema = fid.describe(snapshot) if fid.candidate(data) else describe(snapshot)
            is_fid = fid.is_fid(schema)
            _require(schema['source_sha256'] == template_id,
                     'Template description provenance mismatch')
            if not is_fid:
                _require({p['hint'] for p in schema['parameters']} == {'TE', 'TR'},
                         'Initial library supports TE and TR only')
            output = Path(tmp) / 'default'
            result = (fid.materialize if is_fid else materialize)(snapshot, output, {})
            checks = validate_execution(output / 'execution_candidate.seq', result, template_id)
            name = checks['name']
            if not isinstance(name, str) or not name.strip():
                name = source.stem
            if is_fid:
                record = {
                    'schema_version': fid.SCHEMA_VERSION, 'entry_kind': fid.ENTRY_KIND,
                    'profile': fid.PROFILE, 'id': template_id, 'name': name.strip(),
                    'source_name': source.name, 'source_format': schema['source_format'],
                    'parameters': schema['parameters'], 'range_scope': schema['range_scope'],
                    'default_materialization': result, 'default_observed': result['observed_values'],
                    'verification': checks['report']['verification'],
                    'status': 'registered_for_editing',
                }
            else:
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

    def import_native(self, sequence_name):
        """Generate and register one installed PyPulseqPP sequence offline."""
        from . import pypulseqpp_adapter as native
        schema = native.describe(sequence_name)
        with tempfile.TemporaryDirectory(prefix='mri4all-native-template-') as tmp:
            stage = Path(tmp)
            report = native.generate(sequence_name, {}, stage / 'sequence.seq')
            files = report['files']
            _require(files and files[0]['name'] == 'sequence.seq',
                     'Native generator did not emit its primary sequence file')
            template_id = _native_template_id(sequence_name, native.PROVIDER_VERSION, files)
            target = self._entry_path(template_id)
            if target.exists() or target.is_symlink():
                return self.get(template_id)
            record = {
                'schema_version': 1, 'entry_kind': NATIVE_ENTRY_KIND,
                'id': template_id, 'name': sequence_name,
                'source_name': 'pypulseqpp:' + sequence_name,
                'source_format': files[0]['pulseq_format'],
                'provider': 'pypulseqpp', 'provider_version': native.PROVIDER_VERSION,
                'sequence_name': sequence_name, 'parameters': schema['parameters'],
                'default_parameter_values': report['parameter_values'],
                'files': files, 'default_generation': report,
                'verification': report['verification'],
                'status': 'registered_for_editing',
            }
            self.root.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix='.staging-native-', dir=self.root) as staging_dir:
                staging = Path(staging_dir) / 'entry'
                staging.mkdir()
                for item in files:
                    name = item['name']
                    _require(Path(name).name == name and name.endswith('.seq'),
                             'Native generator emitted an unsafe file name')
                    (staging / name).write_bytes((stage / name).read_bytes())
                (staging / 'protocol.json').write_text(
                    json.dumps(record, indent=2, allow_nan=False, ensure_ascii=False) + '\n',
                    encoding='utf-8')
                if target.exists() or target.is_symlink():
                    return self.get(template_id)
                staging.rename(target)
        return self.get(template_id)

    def prepare_execution(self, template_id, overrides, output):
        """Publish a verified, fixed execution directory, not a scan authorization.

        Used by the editor and future scan preparation. Every invocation validates
        the actual requested values against the original template; a stored
        protocol or earlier preview is never a substitute for these checks.
        Native entries return an ordered offline file manifest, not the legacy
        single-file task snapshot contract.
        """
        template = self.get(template_id)
        values = _parameter_values(template, overrides)
        is_fid = fid.is_fid(template)
        output = Path(output).absolute()
        _require(output.parent.is_dir() and not output.exists() and not output.is_symlink(),
                 'Choose a new execution directory under an existing directory')
        with tempfile.TemporaryDirectory(prefix='.execution-stage-', dir=output.parent) as tmp:
            candidate = Path(tmp) / 'candidate'
            if template.get('entry_kind') == NATIVE_ENTRY_KIND:
                from . import pypulseqpp_adapter as native
                report = native.prepare_execution(template['sequence_name'], values, candidate)
                _require(report['parameter_values'] == values
                         and report['queue_admission'] == 'not_enabled',
                         'Native compiler resolved request differently or enabled queue admission')
                # This ID identifies the immutable registered default generation,
                # not the derived Soft Delay template or a task snapshot.
                _require(self.get(template_id) == template, 'Native catalogue entry changed during preparation')
                report['template_id'] = template_id
                report['source_files'] = [
                    {key: item[key] for key in ('name', 'sha256', 'size_bytes')}
                    for item in template['files']
                ]
                (candidate / 'validation.json').write_text(
                    json.dumps(report, indent=2, allow_nan=False, ensure_ascii=False) + '\n',
                    encoding='utf-8')
                _require(not output.exists() and not output.is_symlink(), 'Output already exists')
                candidate.rename(output)
                return report
            compiler = fid.materialize if is_fid else materialize
            result = compiler(self.template_path(template_id), candidate, values)
            key = 'requested_values' if is_fid else 'requested_s'
            _require(result[key] == values, 'Resolved request differs from parameters')
            execution = candidate / 'execution_candidate.seq'
            checks = validate_execution(execution, result, template_id)
            _require(math.isfinite(result['duration_s']) and result['duration_s'] > 0,
                     'Invalid execution duration')
            if is_fid:
                report = checks['report']
                _require(fid.is_fid(report), 'Template and execution profile disagree')
            else:
                report = {
                    'schema_version': 1, 'template_id': template_id,
                    'execution_sha256': result['execution_sha256'],
                    'parameters_s': values, 'physical_timing_s': result['physical_timing_s'],
                    'duration_s': result['duration_s'], 'metadata': checks['metadata'],
                    'grid': checks['grid'], 'status': 'validated_for_editing',
                    'verification': {'format_timing': 'passed', 'static_metadata': 'passed',
                                     'physical_grid': 'passed', 'requested_timing': 'passed',
                                     'simulation': 'not_checked', 'reconstruction': 'not_checked',
                                     'hardware': 'not_checked'},
                }
                if 'fov_position' in checks:
                    report['fov_position'] = checks['fov_position']
                if 'localizer_audit' in checks:
                    report['localizer_audit'] = checks['localizer_audit']
                from .localizer import PROFILE as LOCALIZER_PROFILE, checked_localizer_validation
                _require((checked_localizer_validation(report) is not None) ==
                         (template['default_grid'].get('profile') == LOCALIZER_PROFILE),
                         'Template and execution profile disagree')
            (candidate / 'validation.json').write_text(
                json.dumps(report, indent=2, allow_nan=False, ensure_ascii=False) + '\n',
                encoding='utf-8')
            _require(not output.exists() and not output.is_symlink(), 'Output already exists')
            candidate.rename(output)
        return report

    def preview(self, template_id, overrides):
        """Validate a parameter selection without retaining another waveform file."""
        with tempfile.TemporaryDirectory(prefix='mri4all-protocol-preview-') as tmp:
            return self.prepare_execution(template_id, overrides, Path(tmp) / 'execution')

    def _protocol_directory(self, template_id):
        self.get(template_id)
        directory = self._entry_path(template_id) / 'presets'
        _require(not directory.is_symlink() and (not directory.exists() or directory.is_dir()),
                 'Invalid protocol directory')
        return directory

    def _protocol_path(self, template_id, protocol_id):
        _require(isinstance(protocol_id, str) and _PROTOCOL_ID.fullmatch(protocol_id),
                 'Invalid protocol ID')
        return self._protocol_directory(template_id) / (protocol_id + '.json')

    def get_protocol(self, template_id, protocol_id):
        path = self._protocol_path(template_id, protocol_id)
        _require(path.is_file() and not path.is_symlink(), 'Saved protocol not found')
        try:
            record = json.loads(path.read_text(encoding='utf-8'))
            template = self.get(template_id)
            validation = record['validation']
            if template.get('entry_kind') == NATIVE_ENTRY_KIND:
                _require(record['schema_version'] == 1
                         and record['entry_kind'] == NATIVE_ENTRY_KIND
                         and record['template_id'] == template_id
                         and record['id'] == protocol_id
                         and record['status'] == 'saved_for_editing'
                         and _protocol_name(record['name']) == record['name']
                         and _parameter_values(template, record['parameter_values']) == record['parameter_values']
                         and validation['entry_kind'] == NATIVE_ENTRY_KIND
                         and validation['template_id'] == template_id
                         and validation['provider'] == template['provider']
                         and validation['provider_version'] == template['provider_version']
                         and validation['sequence_name'] == template['sequence_name']
                         and validation['status'] == 'offline_candidate_only'
                         and validation['parameter_values'] == record['parameter_values']
                         and validation.get('queue_admission', 'not_enabled') == 'not_enabled'
                         and validation['verification']['hardware'] == 'not_checked',
                         'Invalid saved Native protocol')
                json.dumps(record, allow_nan=False)
                return record
            if fid.is_fid(template):
                _require(_protocol_name(record['name']) == record['name'], 'Invalid saved protocol name')
                fid.check_preset(record, template, protocol_id, self._entry_path(template_id) / 'sequence.seq')
                json.dumps(record, allow_nan=False)
                return record
            _require(record['schema_version'] == 1 and record['template_id'] == template_id
                     and record['id'] == protocol_id and record['status'] == 'saved_for_editing'
                     and _protocol_name(record['name']) == record['name']
                     and _parameter_values(template, record['parameters_s']) == record['parameters_s']
                     and validation['template_id'] == template_id
                     and validation['parameters_s'] == record['parameters_s']
                     and validation['status'] == 'validated_for_editing'
                     and _ID.fullmatch(validation['execution_sha256'])
                     and math.isfinite(validation['duration_s']) and validation['duration_s'] > 0
                     and set(validation['physical_timing_s']) == set(record['parameters_s'])
                     and all(math.isfinite(value) and value > 0 and
                             abs(value - record['parameters_s'][hint]) <= TIMING_TOLERANCE_S
                             for hint, value in validation['physical_timing_s'].items())
                     and validation['grid']['source_sha256'] == validation['execution_sha256']
                     and validation['grid']['status'] == 'passed_grid_only'
                     and validation['verification']['hardware'] == 'not_checked',
                     'Invalid saved protocol')
            from .localizer import PROFILE as LOCALIZER_PROFILE, checked_localizer_validation
            _require((checked_localizer_validation(validation) is not None) ==
                     (template['default_grid'].get('profile') == LOCALIZER_PROFILE),
                     'Saved protocol profile differs from template')
            json.dumps(record, allow_nan=False)
        except (KeyError, TypeError, ValueError) as exc:
            raise ImportRejected(f'Invalid saved protocol: {protocol_id}: {exc}') from exc
        return record

    def list_protocols(self, template_id):
        directory = self._protocol_directory(template_id)
        if not directory.exists():
            return []
        return sorted((self.get_protocol(template_id, path.stem)
                       for path in directory.iterdir()
                       if path.suffix == '.json' and _PROTOCOL_ID.fullmatch(path.stem)),
                      key=lambda record: (record['name'].casefold(), record['id']))

    def save_protocol(self, template_id, name, overrides, *, protocol_id=None):
        """Create or explicitly update a validated parameter preset.

        Presets share the immutable template. Only JSON is persisted; the
        execution is regenerated and checked before any future scan preparation.
        This directory, like the template catalogue, assumes one local writer.
        """
        name = _protocol_name(name)
        if protocol_id is not None:
            self.get_protocol(template_id, protocol_id)
        for existing in self.list_protocols(template_id):
            _require(existing['id'] == protocol_id or existing['name'].casefold() != name.casefold(),
                     'A protocol with this name already exists for the template')
        template = self.get(template_id)
        validation = self.preview(template_id, overrides)
        identifier = protocol_id if protocol_id is not None else uuid4().hex
        path = self._protocol_path(template_id, identifier)
        if template.get('entry_kind') == NATIVE_ENTRY_KIND:
            record = {
                'schema_version': 1, 'entry_kind': NATIVE_ENTRY_KIND,
                'id': identifier, 'template_id': template_id, 'name': name,
                'parameter_values': validation['parameter_values'],
                'validation': validation, 'status': 'saved_for_editing',
            }
        elif fid.is_fid(validation):
            record = {
                'schema_version': fid.SCHEMA_VERSION, 'profile': fid.PROFILE,
                'id': identifier, 'template_id': template_id, 'name': name,
                'parameter_values': validation['parameter_values'],
                'validation': validation, 'status': 'saved_for_editing',
            }
        else:
            record = {
                'schema_version': 1, 'id': identifier, 'template_id': template_id,
                'name': name, 'parameters_s': validation['parameters_s'],
                'validation': validation, 'status': 'saved_for_editing',
            }
        path.parent.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.preset-stage-', dir=path.parent) as tmp:
            staging = Path(tmp) / 'record.json'
            staging.write_text(json.dumps(record, indent=2, allow_nan=False, ensure_ascii=False) + '\n',
                               encoding='utf-8')
            if protocol_id is None:
                _require(not path.exists() and not path.is_symlink(), 'Protocol ID already exists')
            staging.replace(path)
        return record

    def remove_protocol(self, template_id, protocol_id):
        self.get_protocol(template_id, protocol_id)
        self._protocol_path(template_id, protocol_id).unlink()

    def remove(self, template_id):
        """Remove only a registered library copy, never the source or a scan."""
        _require(not self.list_protocols(template_id),
                 'Remove saved protocols before removing their template')
        entry = self._entry_path(template_id)
        with tempfile.TemporaryDirectory(prefix='.removed-', dir=self.root) as tmp:
            entry.rename(Path(tmp) / 'entry')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library', type=Path, required=True)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('import').add_argument('source', type=Path)
    sub.add_parser('import-native').add_argument('sequence')
    sub.add_parser('list')
    sub.add_parser('show').add_argument('id')
    sub.add_parser('remove').add_argument('id')
    sub.add_parser('list-protocols').add_argument('id')
    for command in ('preview', 'prepare-execution', 'save-protocol'):
        action = sub.add_parser(command)
        action.add_argument('id')
        action.add_argument('--set', action='append', default=[], metavar='ID=VALUE', help='Canonical units; Native values accept JSON (including null and booleans)')
        if command == 'prepare-execution':
            action.add_argument('--output-dir', type=Path, required=True)
        elif command == 'save-protocol':
            action.add_argument('--name', required=True)
            action.add_argument('--protocol-id')
    remove_protocol = sub.add_parser('remove-protocol')
    remove_protocol.add_argument('id')
    remove_protocol.add_argument('protocol_id')
    args = parser.parse_args(argv)
    library = SequenceLibrary(args.library)
    try:
        if args.command == 'import':
            result = library.import_template(args.source)
        elif args.command == 'import-native':
            result = library.import_native(args.sequence)
        elif args.command == 'list':
            result = library.list()
        elif args.command == 'show':
            result = library.get(args.id)
        elif args.command == 'remove':
            library.remove(args.id)
            result = {'removed': args.id}
        elif args.command == 'list-protocols':
            result = library.list_protocols(args.id)
        elif args.command == 'remove-protocol':
            library.remove_protocol(args.id, args.protocol_id)
            result = {'removed': args.protocol_id}
        else:
            template = library.get(args.id)
            if template.get('entry_kind') == NATIVE_ENTRY_KIND:
                from . import pypulseqpp_adapter as native
                values = native.parse_overrides(args.set)
            else:
                values = parse_overrides(args.set)
            if args.command == 'preview':
                result = library.preview(args.id, values)
            elif args.command == 'prepare-execution':
                result = library.prepare_execution(args.id, values, args.output_dir)
            else:
                result = library.save_protocol(args.id, args.name, values,
                                               protocol_id=args.protocol_id)
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    except (ValueError, AssertionError, RuntimeError, OSError) as exc:
        print(f'REJECTED: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
