"""Offline bundle integrity, legacy dispatch, and installed-provider regressions."""
import hashlib
import json
from pathlib import Path

import pytest

from sequence_backend import native_bundle as bundle, pypulseqpp_adapter as native
from sequence_backend import snapshot
from sequence_backend.library import SequenceLibrary
from sequence_backend.registry import ImportRejected
from test_native_sequence_library import catalogue


def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _export(library, name, overrides, target):
    entry = library.import_native(name)
    preset = library.save_protocol(entry['id'], 'Test protocol', overrides)
    result = snapshot.prepare_bundle(library, entry['id'], preset['id'], target)
    return entry, preset, result


def test_soft_delay_bundle_archives_fresh_execution_and_survives_library_removal(catalogue, tmp_path, monkeypatch):
    library, calls, defaults = catalogue
    entry = library.import_native('gre2D_sequence')
    preset = library.save_protocol(entry['id'], 'GRE', {'tr': .251})
    source_hash = _hash(library.template_path(entry['id']))
    calls.clear()
    target = tmp_path / 'gre-bundle'
    result = snapshot.prepare_bundle(library, entry['id'], preset['id'], target)
    assert calls == [('soft_delay', dict(defaults, tr=.251))]
    assert result['compilation_mode'] == 'soft_delay'
    assert result['queue_admission'] == 'not_enabled'
    assert result['parameter_values'] == preset['parameter_values']
    assert {p.name for p in target.iterdir()} == {'source', 'execution', 'soft_delay', 'manifest.json',
                                                  'protocol.json', 'validation.json'}
    assert result['source_files'][0]['sha256'] == source_hash == _hash(target / 'source/sequence.seq')
    for key, subdir in [('execution_files', 'execution'), ('soft_delay_files', 'soft_delay')]:
        member, = result[key]
        assert _hash(target / subdir / member['name']) == member['sha256']
    assert _hash(library.template_path(entry['id'])) == source_hash
    assert library.get_protocol(entry['id'], preset['id']) == preset
    library.remove_protocol(entry['id'], preset['id'])
    library.remove(entry['id'])
    monkeypatch.setattr(native, 'provider', lambda: pytest.fail('Archive reading must not load provider'))
    assert snapshot.read_bundle(target) == result
    assert snapshot.copy_bundle(target, tmp_path / 'copy') == result
    assert snapshot.read_bundle(tmp_path / 'copy') == result
    with pytest.raises(ImportRejected, match='offline only'):
        snapshot.read_snapshot(target)
    task_seq = tmp_path / 'task-seq'
    task_seq.mkdir()
    with pytest.raises(ImportRejected, match='offline only'):
        snapshot.copy_snapshot(target, task_seq)
    assert not list(task_seq.iterdir())


def test_generator_chain_preserves_source_and_execution_links(catalogue, tmp_path):
    library, _, _ = catalogue
    target = tmp_path / 'chain'
    entry, _, result = _export(library, 'test_chain', {}, target)
    assert result['compilation_mode'] == 'generator'
    assert not (target / 'soft_delay').exists()
    assert result['soft_delay_files'] == []
    assert [row['name'] for row in result['source_files']] == [row['name'] for row in entry['files']]
    assert [row['name'] for row in result['execution_files']] == ['execution.seq', 'execution_scan.seq']
    for key, directory in [('source_files', 'source'), ('execution_files', 'execution')]:
        first, last = result[key]
        assert first['next_sequence'] == last['name']
        assert last['next_sequence'] is None
        assert all(_hash(target / directory / row['name']) == row['sha256'] for row in (first, last))
    assert snapshot.read_bundle(target) == result


@pytest.mark.parametrize('relative,action', [
    ('source/sequence.seq', 'change'),
    ('execution/gre2d_execution.seq', 'change'),
    ('soft_delay/gre2d_soft_delay_template.seq', 'change'),
    ('validation.json', 'change'),
    ('protocol.json', 'change'),
    ('manifest.json', 'change'),
    ('execution/gre2d_execution.seq', 'remove'),
    ('execution/extra.seq', 'extra'),
    ('execution/gre2d_execution.seq', 'symlink'),
    ('execution', 'directory_symlink'),
])
def test_tampered_bundle_rejected(catalogue, tmp_path, relative, action):
    library, _, _ = catalogue
    target = tmp_path / 'bundle'
    _export(library, 'gre2D_sequence', {'tr': .251}, target)
    path = target / relative
    if action == 'change':
        # Valid JSON with changed whitespace is also a changed archived record.
        # The manifest identity itself is canonical JSON, so change a field.
        if relative == 'manifest.json':
            value = json.loads(path.read_text())
            value['queue_admission'] = 'enabled'
            path.write_text(json.dumps(value))
        else:
            path.write_bytes(path.read_bytes() + b'\n# changed\n')
    elif action == 'remove':
        path.unlink()
    elif action == 'extra':
        path.write_text('unexpected')
    else:
        outside = tmp_path / 'outside'
        path.rename(outside)
        path.symlink_to(outside, target_is_directory=action == 'directory_symlink')
    with pytest.raises(ImportRejected):
        snapshot.read_bundle(target)
    with pytest.raises(ImportRejected):
        snapshot.copy_bundle(target, tmp_path / 'copy')
    assert not (tmp_path / 'copy').exists()


def test_rehashed_report_cannot_hide_actual_chain_link(catalogue, tmp_path):
    library, _, _ = catalogue
    target = tmp_path / 'bundle'
    _export(library, 'test_chain', {}, target)
    manifest_path = target / 'manifest.json'
    validation_path = target / 'validation.json'
    manifest = json.loads(manifest_path.read_text())
    validation = json.loads(validation_path.read_text())
    first = validation['files'][0]
    path = target / 'execution' / first['name']
    path.write_text(path.read_text().replace('NextSequence execution_scan.seq', 'NextSequence missing.seq'))
    first['sha256'], first['size_bytes'] = _hash(path), path.stat().st_size
    manifest['execution_files'][0].update(sha256=first['sha256'], size_bytes=first['size_bytes'])
    # Deliberately keep the original claimed link in both JSON records.
    validation_path.write_text(json.dumps(validation))
    manifest['record_sha256']['validation.json'] = _hash(validation_path)
    manifest.pop('bundle_id')
    manifest['bundle_id'] = hashlib.sha256(bundle._canonical(manifest)).hexdigest()
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ImportRejected, match='NextSequence order mismatch'):
        snapshot.read_bundle(target)


def test_compile_failure_and_existing_output_never_publish(catalogue, tmp_path, monkeypatch):
    library, calls, _ = catalogue
    entry = library.import_native('gre2D_sequence')
    tid = entry['id']
    preset = library.save_protocol(tid, 'GRE', {'tr': .251})
    existing = tmp_path / 'existing'
    existing.mkdir()
    (existing / 'keep').write_text('keep')
    calls.clear()
    with pytest.raises(ImportRejected, match='new bundle directory'):
        snapshot.prepare_bundle(library, tid, preset['id'], existing)
    assert not calls and (existing / 'keep').read_text() == 'keep'

    def fail(*args):
        args[-1].mkdir()
        (args[-1] / 'partial.seq').write_text('partial')
        raise ImportRejected('synthetic compile failure')

    monkeypatch.setattr(library, 'prepare_execution', fail)
    destination = tmp_path / 'failed'
    with pytest.raises(ImportRejected, match='synthetic compile failure'):
        snapshot.prepare_bundle(library, tid, preset['id'], destination)
    assert not destination.exists()
    assert not list(tmp_path.glob('.bundle-stage-*'))
    assert library.get_protocol(tid, preset['id']) == preset


def test_export_rejects_changed_compiler_report(catalogue, tmp_path, monkeypatch):
    library, _, _ = catalogue
    entry = library.import_native('gre2D_sequence')
    preset = library.save_protocol(entry['id'], 'GRE', {'tr': .251})
    original = library.prepare_execution

    def wrong_report(tid, values, output):
        result = original(tid, values, output)
        (output / 'validation.json').write_text('{}')
        return result

    monkeypatch.setattr(library, 'prepare_execution', wrong_report)
    with pytest.raises(ImportRejected, match='differs from archived report'):
        snapshot.prepare_bundle(library, entry['id'], preset['id'], tmp_path / 'failed')
    assert not (tmp_path / 'failed').exists()


def test_legacy_dispatch_preserves_existing_snapshot_contract(monkeypatch, tmp_path):
    from types import SimpleNamespace

    result = {'template_id': 'old', 'parameters_s': {'TR': .05}}
    calls = []
    library = SimpleNamespace(get_protocol=lambda *_: {'schema_version': 1})
    def prepare(lib, tid, pid, path):
        calls.append(('prepare', tid, pid))
        path.mkdir()
        return result
    def read(path):
        assert path.is_dir()
        calls.append(('read',))
        return result
    def copy(source, destination):
        assert source.is_dir() and destination.is_dir()
        calls.append(('copy',))
        return result
    monkeypatch.setattr(snapshot, 'prepare_snapshot', prepare)
    monkeypatch.setattr(snapshot, 'read_snapshot', read)
    monkeypatch.setattr(snapshot, 'copy_snapshot', copy)
    target = tmp_path / 'legacy'
    expected = dict(result, bundle_kind='legacy_snapshot')
    assert snapshot.prepare_bundle(library, 'old', 'preset', target) == expected
    assert snapshot.read_bundle(target) == expected
    assert snapshot.copy_bundle(target, tmp_path / 'legacy-copy') == expected
    assert ('prepare', 'old', 'preset') in calls and ('copy',) in calls


@pytest.mark.parametrize('sequence_name,overrides,mode,count', [
    ('gre2D_sequence', {'tr': .251}, 'soft_delay', 1),
    ('epi2D_sequence', {}, 'generator', 2),
])
def test_installed_provider_bundle_roundtrip(tmp_path, sequence_name, overrides, mode, count):
    native.provider()
    library = SequenceLibrary(tmp_path / 'library')
    target = tmp_path / 'bundle'
    entry, preset, result = _export(library, sequence_name, overrides, target)
    assert result['compilation_mode'] == mode
    assert len(result['execution_files']) == count
    assert result['queue_admission'] == 'not_enabled'
    for member in result['execution_files']:
        inspection = native.inspect_file(target / 'execution' / member['name'], allow_pypulseqpp_151=True)
        assert inspection['format_timing_ok'] and inspection['timing_error_count'] == 0
        assert inspection['sha256'] == member['sha256']
    library.remove_protocol(entry['id'], preset['id'])
    library.remove(entry['id'])
    assert snapshot.read_bundle(target) == result
    assert snapshot.copy_bundle(target, tmp_path / 'copy') == result


def test_copy_cannot_modify_its_source_tree(catalogue, tmp_path):
    library, _, _ = catalogue
    source = tmp_path / 'bundle'
    _, _, result = _export(library, 'test_chain', {}, source)
    with pytest.raises(ImportRejected, match='inside its source'):
        snapshot.copy_bundle(source, source / 'copy')
    assert snapshot.read_bundle(source) == result
