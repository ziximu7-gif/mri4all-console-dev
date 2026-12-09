"""Versioned, offline archive of a Native protocol and all of its Pulseq files.

The bundle records a fresh compiler result, not a scan authorization. Reading
uses hashes and the existing Pulseq text preflight, without loading a provider
or rerunning a generator. This is integrity checking, not authentication.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
import tempfile

from .registry import ImportRejected, preflight, read_bytes

KIND = 'native_sequence_bundle'
SCHEMA_VERSION = 2
IDENTITY_KEYS = ('name', 'sha256', 'size_bytes')
RECORDS = ('protocol.json', 'validation.json')


def require(condition, message):
    if not condition:
        raise ImportRejected(message)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _identity(record):
    return {key: record[key] for key in IDENTITY_KEYS}


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'),
                      allow_nan=False).encode('utf-8')


def _write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False,
                               allow_nan=False) + '\n', encoding='utf-8')


def _name(value):
    require(isinstance(value, str) and value.endswith('.seq')
            and Path(value).name == value and '\\' not in value
            and not any(ord(ch) < 32 or ord(ch) == 127 for ch in value),
            'Invalid bundle member name')
    return value


def _read_regular(path):
    require(path.is_file() and not path.is_symlink(),
            'Missing or invalid bundle file: ' + path.name)
    return path.read_bytes()


def _directory(path, expected):
    require(path.is_dir() and not path.is_symlink(),
            'Missing or invalid bundle directory: ' + path.name)
    require({item.name for item in path.iterdir()} == set(expected),
            'Unexpected or missing bundle members: ' + path.name)


def _member(path, record, *, delays=None):
    """Verify exact bytes and extract only chain linkage from the text header."""
    name = _name(record['name'])
    require(path.name == name and path.is_file() and not path.is_symlink(),
            'Missing or invalid bundle member: ' + name)
    data = read_bytes(path)
    require(_sha(data) == record['sha256'] and len(data) == record['size_bytes'],
            'Bundle member hash/size mismatch: ' + name)
    version, _ = preflight(data, allow_pypulseqpp_151=True)
    section, next_name, has_delays = None, None, False
    for raw in data.decode('utf-8').splitlines():
        line = raw.split('#', 1)[0].strip()
        if line.startswith('[') and line.endswith(']'):
            section = line[1:-1]
        else:
            parts = line.split(maxsplit=1)
            if section == 'DEFINITIONS' and parts and parts[0] == 'NextSequence':
                next_name = parts[1] if len(parts) == 2 else None
            if line.split()[:2] == ['extension', 'DELAYS']:
                has_delays = True
    if next_name is not None:
        _name(next_name)
    require(delays is None or has_delays is delays,
            'Unexpected DELAYS state in bundle member: ' + name)
    result = dict(_identity(record), pulseq_format='.'.join(map(str, version)),
                  next_sequence=next_name)
    if 'pulseq_format' in record:
        require(result['pulseq_format'] == record['pulseq_format'],
                'Bundle member Pulseq format mismatch: ' + name)
    return result


def _chain(directory, records, *, delays=None):
    require(isinstance(records, list) and records, 'Empty bundle chain')
    names = [_name(item['name']) for item in records]
    require(len(names) == len(set(names)), 'Duplicate bundle member name')
    _directory(directory, names)
    members = [_member(directory / name, record, delays=delays)
               for name, record in zip(names, records)]
    for index, member in enumerate(members):
        expected = names[index + 1] if index + 1 < len(names) else None
        require(member['next_sequence'] == expected,
                'Bundle NextSequence order mismatch: ' + member['name'])
    return members


def read_native_bundle(directory):
    """Verify the complete archive; independent of library and provider version."""
    from .library import NATIVE_ENTRY_KIND, _native_template_id

    directory = Path(directory)
    try:
        require(directory.is_dir() and not directory.is_symlink(), 'Missing sequence bundle')
        manifest = json.loads(_read_regular(directory / 'manifest.json'))
        require(manifest['schema_version'] == SCHEMA_VERSION and manifest['bundle_kind'] == KIND
                and manifest['queue_admission'] == 'not_enabled', 'Invalid Native bundle manifest')
        identity = {key: value for key, value in manifest.items() if key != 'bundle_id'}
        require(manifest['bundle_id'] == _sha(_canonical(identity)), 'Bundle manifest identity mismatch')
        mode = manifest['compilation_mode']
        require(mode in ('generator', 'soft_delay'), 'Invalid bundle compilation mode')
        expected = {'manifest.json', *RECORDS, 'source', 'execution'}
        if mode == 'soft_delay':
            expected.add('soft_delay')
        _directory(directory, expected)
        require(set(manifest['record_sha256']) == set(RECORDS), 'Invalid bundle report index')
        loaded = {}
        for name in RECORDS:
            data = _read_regular(directory / name)
            require(_sha(data) == manifest['record_sha256'][name], 'Bundle report hash mismatch: ' + name)
            loaded[name] = json.loads(data)
        protocol, validation = (loaded[name] for name in RECORDS)
        require(protocol['schema_version'] == validation['schema_version'] == 1
                and protocol['entry_kind'] == validation['entry_kind'] == NATIVE_ENTRY_KIND
                and protocol['status'] == 'saved_for_editing'
                and re.fullmatch(r'[0-9a-f]{32}', protocol['id']) is not None
                and isinstance(protocol['name'], str) and protocol['name'].strip()
                and protocol['id'] == manifest['protocol_id']
                and protocol['template_id'] == validation['template_id'] == manifest['template_id']
                and protocol['parameter_values'] == validation['parameter_values']
                and isinstance(protocol['parameter_values'], dict)
                and validation['provider'] == manifest['provider'] == 'pypulseqpp'
                and validation['provider_version'] == manifest['provider_version']
                and isinstance(manifest['provider_version'], str) and manifest['provider_version']
                and validation['sequence_name'] == manifest['sequence_name']
                and validation['compilation_mode'] == mode
                and validation['status'] == 'offline_candidate_only'
                and validation['queue_admission'] == 'not_enabled', 'Inconsistent Native bundle provenance')
        checks = validation['verification']
        require(all(checks[key] == 'passed' for key in ('pulseq_format_timing', 'sequence_serialization',
                    'fixed_execution_no_delays', 'next_sequence_links'))
                and checks['soft_delay_equivalence'] == ('passed' if mode == 'soft_delay' else 'not_applicable')
                and checks['simulation'] == checks['hardware'] == 'not_checked'
                and checks['reconstruction'] == 'not_admitted_by_this_adapter',
                'Invalid Native bundle verification state')
        source = _chain(directory / 'source', validation['source_files'])
        execution = _chain(directory / 'execution', validation['files'], delays=False)
        require(source == manifest['source_files'] and execution == manifest['execution_files'],
                'Bundle member manifest mismatch')
        require(_native_template_id(manifest['sequence_name'], manifest['provider_version'], source)
                == manifest['template_id'], 'Bundle source template identity mismatch')
        require(validation['sequence_return_kind'] == ('chain' if len(execution) > 1 else 'single'),
                'Bundle execution chain length mismatch')
        for member, report in zip(execution, validation['files']):
            require((report['definitions'].get('NextSequence') or None) == member['next_sequence'],
                    'Bundle NextSequence report mismatch')
            require(math.isfinite(report['duration_s']) and report['duration_s'] > 0,
                    'Invalid bundle member duration')
        require(math.isclose(math.fsum(row['duration_s'] for row in validation['files']),
                             validation['duration_s'], rel_tol=0.0, abs_tol=1e-9),
                'Bundle total duration mismatch')
        if mode == 'soft_delay':
            template = _chain(directory / 'soft_delay', [validation['template_file']], delays=True)
            require(len(execution) == 1 and template == manifest['soft_delay_files']
                    and _identity(validation['execution_file']) == _identity(execution[0]),
                    'Bundle Soft Delay linkage mismatch')
        else:
            require(manifest['soft_delay_files'] == [], 'Unexpected Soft Delay template')
        json.dumps([manifest, protocol, validation], allow_nan=False)
    except (KeyError, TypeError, ValueError, OSError, AttributeError, OverflowError) as exc:
        raise ImportRejected(f'Invalid Native sequence bundle: {exc}') from exc
    return dict(manifest, name=protocol['name'], parameter_values=protocol['parameter_values'],
                duration_s=validation['duration_s'], validation=validation)


def prepare_native_bundle(library, template_id, protocol_id, destination):
    """Recompile from a saved request without modifying the saved preset."""
    entry = library.get(template_id)
    preset = library.get_protocol(template_id, protocol_id)
    return _prepare_native_request(library, entry, preset, destination, saved=True)


def prepare_native_request_bundle(library, template_id, overrides, destination, *, name=None):
    """Compile an independent draft request without creating a library preset."""
    from uuid import uuid4
    from .library import NATIVE_ENTRY_KIND, _parameter_values, _protocol_name

    entry = library.get(template_id)
    require(entry.get('entry_kind') == NATIVE_ENTRY_KIND, 'Expected a Native template')
    request = dict(schema_version=1, entry_kind=NATIVE_ENTRY_KIND,
                   id=uuid4().hex, template_id=template_id,
                   name=_protocol_name(entry['name'] if name is None else name),
                   parameter_values=_parameter_values(entry, overrides),
                   status='saved_for_editing')
    return _prepare_native_request(library, entry, request, destination, saved=False)


def _prepare_native_request(library, entry, preset, destination, *, saved):
    from .library import NATIVE_ENTRY_KIND

    destination = Path(destination).expanduser().absolute()
    require(destination.parent.is_dir() and not destination.exists() and not destination.is_symlink(),
            'Choose a new bundle directory under an existing directory')
    template_id, protocol_id = entry['id'], preset['id']
    require(preset['template_id'] == template_id, 'Native request template mismatch')
    require(entry['entry_kind'] == preset['entry_kind'] == NATIVE_ENTRY_KIND,
            'Expected a saved Native protocol')
    with tempfile.TemporaryDirectory(prefix='.bundle-stage-', dir=destination.parent) as tmp:
        temporary = Path(tmp)
        stage = temporary / 'bundle'
        stage.mkdir()
        source_dir, execution_dir = stage / 'source', stage / 'execution'
        source_dir.mkdir()
        execution_dir.mkdir()
        source_path = library.template_path(template_id).parent
        for item in entry['files']:
            name = _name(item['name'])
            path = source_path / name
            require(path.is_file() and not path.is_symlink(), 'Invalid library source file: ' + name)
            (source_dir / name).write_bytes(read_bytes(path))
        source = _chain(source_dir, entry['files'])
        compiled = temporary / 'compiled'
        report = library.prepare_execution(template_id, preset['parameter_values'], compiled)
        require(json.loads(_read_regular(compiled / 'validation.json')) == report,
                'Native compiler report differs from archived report')
        require(report['parameter_values'] == preset['parameter_values']
                and report['source_files'] == [_identity(row) for row in source],
                'Native compiler request or source differs from bundle')
        for item in report['files']:
            name = _name(item['name'])
            path = compiled / name
            require(path.is_file() and not path.is_symlink(), 'Invalid compiled member: ' + name)
            path.rename(execution_dir / name)
        execution = _chain(execution_dir, report['files'], delays=False)
        soft_delay = []
        if report['compilation_mode'] == 'soft_delay':
            template = report['template_file']
            name = _name(template['name'])
            path = compiled / name
            require(path.is_file() and not path.is_symlink(), 'Invalid compiled Soft Delay template')
            (stage / 'soft_delay').mkdir()
            path.rename(stage / 'soft_delay' / name)
            soft_delay = _chain(stage / 'soft_delay', [template], delays=True)
        _directory(compiled, {'validation.json'})
        (compiled / 'validation.json').rename(stage / 'validation.json')
        protocol = {key: preset[key] for key in ('schema_version', 'entry_kind', 'id', 'template_id',
                                                'name', 'parameter_values', 'status')}
        _write_json(stage / 'protocol.json', protocol)
        manifest = dict(schema_version=SCHEMA_VERSION, bundle_kind=KIND, queue_admission='not_enabled',
                        template_id=template_id, protocol_id=protocol_id, provider=entry['provider'],
                        provider_version=entry['provider_version'], sequence_name=entry['sequence_name'],
                        compilation_mode=report['compilation_mode'], source_files=source,
                        execution_files=execution, soft_delay_files=soft_delay,
                        record_sha256={name: _sha(_read_regular(stage / name)) for name in RECORDS})
        manifest['bundle_id'] = _sha(_canonical(manifest))
        _write_json(stage / 'manifest.json', manifest)
        result = read_native_bundle(stage)
        require(library.get(template_id) == entry
                and (not saved or library.get_protocol(template_id, protocol_id) == preset),
                'Native library entry or saved protocol changed during export')
        require(not destination.exists() and not destination.is_symlink(), 'Bundle output already exists')
        stage.rename(destination)
    return result
