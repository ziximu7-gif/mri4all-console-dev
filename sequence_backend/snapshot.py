"""Immutable task inputs for imported Pulseq; independent of GUI and hardware."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile

from .registry import ImportRejected, read_bytes
from . import fid_profile as fid

FILES = ('template.seq', 'execution.seq', 'protocol.json',
         'materialization.json', 'validation.json')


def require(condition, message):
    if not condition:
        raise ImportRejected(message)


def read_snapshot(directory, *, _allow_planned=True):
    """Verify stored byte identities and report linkage, not scanner safety."""
    directory = Path(directory)
    require(directory.is_dir() and not directory.is_symlink(), 'Missing scan snapshot')
    for name in FILES:
        path = directory / name
        require(path.is_file() and not path.is_symlink(), f'Missing or invalid snapshot file: {name}')
    try:
        protocol = json.loads((directory / 'protocol.json').read_text(encoding='utf-8'))
        validation = json.loads((directory / 'validation.json').read_text(encoding='utf-8'))
        materialization = json.loads((directory / 'materialization.json').read_text(encoding='utf-8'))
        tid = hashlib.sha256(read_bytes(directory / 'template.seq')).hexdigest()
        eid = hashlib.sha256(read_bytes(directory / 'execution.seq')).hexdigest()
        require(protocol['template_id'] == validation['template_id'] == materialization['source_sha256'] == tid,
                'Template snapshot hash mismatch')
        require(validation['execution_sha256'] == materialization['execution_sha256'] == eid,
                'Execution snapshot hash mismatch')
        if any(record.get('schema_version') == fid.SCHEMA_VERSION or record.get('profile') == fid.PROFILE
               for record in (protocol, validation, materialization)):
            require(re.fullmatch(r'[0-9a-f]{32}', protocol['id']) is not None
                    and isinstance(protocol['name'], str) and protocol['name'].strip(),
                    'Invalid FID snapshot protocol')
            result = fid.check_snapshot(directory, protocol, validation, materialization, tid, eid)
            json.dumps([protocol, validation, materialization], allow_nan=False)
            return result
        require(protocol['schema_version'] == validation['schema_version'] == 1
                and re.fullmatch(r'[0-9a-f]{32}', protocol['id']) is not None
                and isinstance(protocol['name'], str) and protocol['name'].strip()
                and protocol['parameters_s'] == validation['parameters_s'] == materialization['requested_s']
                and validation['status'] == 'validated_for_editing'
                and validation['verification']['hardware'] == 'not_checked'
                and validation['grid']['source_sha256'] == eid
                and validation['grid']['status'] == 'passed_grid_only',
                'Inconsistent snapshot provenance or validation')
        require(validation['physical_timing_s'] == materialization['physical_timing_s']
                and validation['duration_s'] == materialization['duration_s'],
                'Inconsistent snapshot timing')
        from .localizer import checked_localizer_validation
        checked_localizer_validation(validation)
        result = {'template_id': tid, 'protocol_id': protocol['id'], 'execution_sha256': eid,
                  'name': protocol['name'], 'parameters_s': protocol['parameters_s'],
                  'validation': validation}
        planned = 'planning' in validation
        intermediate=directory/'planning_scaled'
        require(not intermediate.exists() and not intermediate.is_symlink(),
                'Unexpected intermediate scaling archive')
        reserved = [directory / name for name in ('planning_source', 'planning_derivation.json')]
        present = [path.exists() or path.is_symlink() for path in reserved]
        require((planned and all(present)) or (not planned and not any(present)),
                'Missing or unexpected planned snapshot archive')
        if planned:
            require(_allow_planned, 'Nested planning source not allowed')
            from .planned_snapshot import validate_linkage
            validate_linkage(directory, result, materialization)
        json.dumps([protocol, validation, materialization], allow_nan=False)
    except (KeyError, TypeError, ValueError, OSError) as exc:
        raise ImportRejected(f'Invalid scan snapshot: {exc}') from exc
    return result


def prepare_snapshot(library, template_id, protocol_id, destination):
    """Regenerate from a saved preset, then publish the five-file snapshot."""
    destination = Path(destination).absolute()
    require(destination.parent.is_dir() and not destination.exists() and not destination.is_symlink(),
            'Choose a new snapshot directory')
    protocol = library.get_protocol(template_id, protocol_id)
    with tempfile.TemporaryDirectory(prefix='.snapshot-', dir=destination.parent) as tmp:
        stage = Path(tmp) / 'candidate'
        value_key = 'parameter_values' if fid.is_fid(protocol) else 'parameters_s'
        library.prepare_execution(template_id, protocol[value_key], stage)
        (stage / 'execution_candidate.seq').rename(stage / 'execution.seq')
        (stage / 'template.seq').write_bytes(read_bytes(library.template_path(template_id)))
        # Archive the exact parameter preset used, not its old validation cache.
        keys = ('schema_version', 'id', 'template_id', 'name', value_key)
        if fid.is_fid(protocol):
            keys += ('profile',)
        record = {key: protocol[key] for key in keys}
        (stage / 'protocol.json').write_text(json.dumps(record, indent=2, allow_nan=False,
                                                       ensure_ascii=False) + '\n', encoding='utf-8')
        result = read_snapshot(stage)
        require(not destination.exists() and not destination.is_symlink(), 'Snapshot already exists')
        stage.rename(destination)
    return result


def copy_snapshot(source, destination):
    """Copy only the known inputs to a newly created, empty task seq directory."""
    source, destination = Path(source), Path(destination)
    before = read_snapshot(source)
    require(destination.is_dir() and not destination.is_symlink() and not any(destination.iterdir()),
            'Task seq directory must be empty')
    for name in FILES:
        shutil.copyfile(source / name, destination / name)
    if 'planning' in before['validation']:
        from .planned_snapshot import SOURCE_DIRECTORY, DERIVATION_FILE
        (destination / SOURCE_DIRECTORY).mkdir()
        for name in FILES:
            shutil.copyfile(source / SOURCE_DIRECTORY / name, destination / SOURCE_DIRECTORY / name)
        shutil.copyfile(source / DERIVATION_FILE, destination / DERIVATION_FILE)
    after = read_snapshot(destination)
    require(after == before and read_snapshot(source) == before, 'Snapshot changed during copy')
    return after
