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
    marker = directory / 'manifest.json'
    require(not marker.exists() and not marker.is_symlink(),
            'Versioned sequence bundles are offline only; use read_bundle')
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
    from .library import NATIVE_ENTRY_KIND
    require(protocol.get('entry_kind') != NATIVE_ENTRY_KIND,
            'Native execution is offline only; Native task snapshots are not enabled')
    return _prepare_snapshot_request(library, template_id, protocol, destination)


def _prepare_snapshot_request(library, template_id, protocol, destination):
    destination = Path(destination).absolute()
    require(destination.parent.is_dir() and not destination.exists() and not destination.is_symlink(),
            'Choose a new snapshot directory')
    require(protocol['template_id'] == template_id, 'Snapshot request template mismatch')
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


def prepare_bundle(library, template_id, protocol_id, destination):
    """Versioned offline archive: Native bundles or existing legacy snapshots.

    This is not a task/queue admission entry point. Keep prepare_snapshot's
    existing contract for the currently admitted External profiles.
    """
    from .library import NATIVE_ENTRY_KIND
    from .native_bundle import prepare_native_bundle

    protocol = library.get_protocol(template_id, protocol_id)
    if protocol.get('entry_kind') == NATIVE_ENTRY_KIND:
        return prepare_native_bundle(library, template_id, protocol_id, destination)
    return dict(prepare_snapshot(library, template_id, protocol_id, destination),
                bundle_kind='legacy_snapshot')


def prepare_draft(library, template_id, protocol_id, destination):
    """Prepare an exam draft from a preset or a template's defaults.

    This grants no scheduling permission. Native requests use the full bundle;
    existing External profiles retain the five-file snapshot. FID stays export-only.
    No hidden library preset is created when protocol_id is None.
    """
    from uuid import uuid4
    from .library import NATIVE_ENTRY_KIND, _parameter_values, _protocol_name
    from .native_bundle import prepare_native_request_bundle

    entry = library.get(template_id)
    require(not fid.is_fid(entry), 'FID is offline export only')
    if protocol_id is not None:
        return prepare_bundle(library, template_id, protocol_id, destination)
    if entry.get('entry_kind') == NATIVE_ENTRY_KIND:
        return prepare_native_request_bundle(library, template_id, {}, destination)
    protocol = dict(schema_version=1, id=uuid4().hex, template_id=template_id,
                    name=_protocol_name(entry['name']),
                    parameters_s=_parameter_values(entry, {}))
    return dict(_prepare_snapshot_request(library, template_id, protocol, destination),
                bundle_kind='legacy_snapshot')


def read_bundle(directory):
    """Dispatch by the archive format, never by a guessed execution filename."""
    from .native_bundle import read_native_bundle

    directory = Path(directory)
    marker = directory / 'manifest.json'
    if marker.exists() or marker.is_symlink():
        return read_native_bundle(directory)
    return dict(read_snapshot(directory), bundle_kind='legacy_snapshot')


def copy_bundle(source, destination):
    """Publish a verified archive copy into a new directory atomically."""
    from .native_bundle import KIND

    source = Path(source).expanduser().absolute()
    destination = Path(destination).expanduser().absolute()
    require(destination.parent.is_dir() and not destination.exists() and not destination.is_symlink(),
            'Choose a new bundle copy directory')
    require(not destination.resolve().is_relative_to(source.resolve()),
            'Bundle copy cannot be placed inside its source')
    before = read_bundle(source)
    with tempfile.TemporaryDirectory(prefix='.bundle-copy-', dir=destination.parent) as tmp:
        stage = Path(tmp) / 'candidate'
        if before['bundle_kind'] == KIND:
            shutil.copytree(source, stage, symlinks=True)
        else:
            stage.mkdir()
            copy_snapshot(source, stage)
        after = read_bundle(stage)
        require(after == before and read_bundle(source) == before, 'Bundle changed during copy')
        require(not destination.exists() and not destination.is_symlink(), 'Bundle copy already exists')
        stage.rename(destination)
    return after
