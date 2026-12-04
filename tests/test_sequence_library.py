"""Catalogue lifecycle and admission policy; physics libraries mocked here."""
import copy
import hashlib
import json
from pathlib import Path

import pytest

from sequence_backend import library as lib
from sequence_backend.registry import ImportRejected


def digest(data):
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    source = tmp_path / 'original.seq'
    data = b'original template bytes\n'
    source.write_bytes(data)
    fixed = b'fixed execution bytes\n'
    template_id = digest(data)
    execution_id = digest(fixed)
    schema = {'source_sha256': template_id, 'source_format': '1.5.0',
              'range_scope': 'mathematical', 'parameters': [
                  {'id': 0, 'hint': 'TE', 'unit': 's', 'default_s': .006, 'min_s': .00419, 'max_s': .008},
                  {'id': 1, 'hint': 'TR', 'unit': 's', 'default_s': .03, 'min_s': .01253, 'max_s': None},
              ]}
    result = {'source_sha256': template_id, 'execution_sha256': execution_id,
              'requested_s': {'TE': .006, 'TR': .03},
              'physical_timing_s': {'TE': .0060000007, 'TR': .03},
              'duration_s': 1.92, 'verification': {'serialization': 'passed'}}
    info = {'sha256': execution_id, 'format_timing_ok': True,
            'definitions_as_parsed': {'Name': 'Reference GRE'},
            'reconstruction_metadata': {'status': 'passed_static_profile', 'errors': [],
                'normalized': {'recon_matrix': (64,64,1), 'recon_fov_m': (.224,.224,.003),
                               'encoded_matrix': (64,64,1), 'encoded_fov_m': (.224,.224,.003),
                               'te_s': .006, 'tr_s': .03},
                'acquisition_summary': {'label_ranges': {'REV': [0,0]}}}}
    grid = {'source_sha256': execution_id, 'geometry_source': 'declared_normalized_metadata',
            'static_metadata_status': 'passed_static_profile', 'status': 'passed_grid_only',
            'errors': [], 'rev_disagreements_if_logical_read_is_positive_x': 0}

    def describe(snapshot):
        assert Path(snapshot).read_bytes() == data
        return schema

    def materialize(snapshot, output, overrides):
        assert Path(snapshot).read_bytes() == data and overrides == {}
        output.mkdir()
        (output / 'execution_candidate.seq').write_bytes(fixed)
        return result

    monkeypatch.setattr(lib, 'describe', describe)
    monkeypatch.setattr(lib, 'materialize', materialize)
    monkeypatch.setattr(lib, 'inspect_file', lambda path: info)
    monkeypatch.setattr(lib, 'audit_file', lambda path: grid)
    return source, lib.SequenceLibrary(tmp_path / 'library'), schema, result, info, grid


def test_persistent_import_and_duplicate(inputs, monkeypatch):
    source, library, *_ = inputs
    assert library.list() == []
    record = library.import_template(source)
    assert record['id'] == digest(source.read_bytes())
    assert record['status'] == 'registered_for_editing'
    assert record['verification']['hardware'] == 'not_checked'
    assert library.template_path(record['id']).read_bytes() == source.read_bytes()
    fresh = lib.SequenceLibrary(library.root)
    assert fresh.list() == [record]
    assert fresh.get(record['id']) == record
    assert sorted(p.name for p in (library.root / record['id']).iterdir()) == ['protocol.json', 'sequence.seq']
    duplicate = source.with_name('another.seq')
    duplicate.write_bytes(source.read_bytes())
    monkeypatch.setattr(lib, 'describe', lambda path: pytest.fail('duplicate was unnecessarily revalidated'))
    assert fresh.import_template(duplicate) == record
    assert len(fresh.list()) == 1


def test_remove_only_library_copy(inputs):
    source, library, *_ = inputs
    record = library.import_template(source)
    data = source.read_bytes()
    library.remove(record['id'])
    assert source.read_bytes() == data
    assert not (library.root / record['id']).exists()
    assert library.list() == []
    assert not list(library.root.iterdir())
    with pytest.raises(ImportRejected, match='not found'):
        library.get(record['id'])


@pytest.mark.parametrize('bad_id', ['../archive', '/tmp', '', 'A'*64, '0'*63])
def test_invalid_ids(inputs, bad_id):
    _, library, *_ = inputs
    with pytest.raises(ImportRejected, match='Invalid template ID'):
        library.remove(bad_id)


@pytest.mark.parametrize('kind,match', [
    ('metadata', 'Reconstruction metadata blocked'),
    ('timing', 'format/timing'),
    ('physical_tr', 'TR: requested'),
    ('declared_te', 'TE: requested'),
    ('grid', 'Physical grid validation'),
    ('rev', 'REV disagrees'),
    ('hash', 'provenance mismatch'),
    ('extra_hint', 'TE and TR only'),
    ('ima', 'Parallel calibration'),
])
def test_rejected_import_not_published(inputs, kind, match):
    source, library, schema, result, info, grid = inputs
    if kind == 'metadata':
        info['reconstruction_metadata']['status'] = 'blocked'
        info['reconstruction_metadata']['errors'] = ['Missing Matrix']
    elif kind == 'timing':
        info['format_timing_ok'] = False
    elif kind == 'physical_tr':
        result['physical_timing_s']['TR'] += 30e-6
    elif kind == 'declared_te':
        info['reconstruction_metadata']['normalized']['te_s'] = .005
    elif kind == 'grid':
        grid['status'] = 'blocked'
        grid['errors'] = ['FOV mismatch']
    elif kind == 'rev':
        grid['rev_disagreements_if_logical_read_is_positive_x'] = 1
    elif kind == 'hash':
        result['execution_sha256'] = '0'*64
    elif kind == 'extra_hint':
        schema['parameters'].append({'hint': 'TI'})
    elif kind == 'ima':
        info['reconstruction_metadata']['acquisition_summary']['label_ranges']['IMA'] = [0,1]
    with pytest.raises(ImportRejected, match=match):
        library.import_template(source)
    assert not library.root.exists()
    assert source.read_bytes() == b'original template bytes\n'


def test_changed_source_copy_is_detected(inputs):
    source, library, *_ = inputs
    record = library.import_template(source)
    library.template_path(record['id']).write_bytes(b'tampered')
    with pytest.raises(ImportRejected, match='hash mismatch'):
        library.get(record['id'])
    with pytest.raises(ImportRejected, match='hash mismatch'):
        library.import_template(source)


def test_corrupt_manifest_is_detected(inputs):
    source, library, *_ = inputs
    record = library.import_template(source)
    path = library.root / record['id'] / 'protocol.json'
    record['id'] = '0'*64
    path.write_text(json.dumps(record))
    with pytest.raises(ImportRejected, match='Invalid template manifest'):
        library.get(path.parent.name)


def test_cli_uses_same_library(inputs, capsys):
    source, library, *_ = inputs
    prefix = ['--library', str(library.root)]
    assert lib.main(prefix + ['import', str(source)]) == 0
    record = json.loads(capsys.readouterr().out)
    assert lib.main(prefix + ['list']) == 0
    assert json.loads(capsys.readouterr().out) == [record]
    assert lib.main(prefix + ['show', record['id']]) == 0
    assert json.loads(capsys.readouterr().out) == record
    assert lib.main(prefix + ['remove', record['id']]) == 0
    assert json.loads(capsys.readouterr().out) == {'removed': record['id']}


@pytest.fixture
def editable_template(inputs, monkeypatch):
    source, library, schema, result, info, grid = inputs
    entry = library.import_template(source)
    calls = []

    def generate(snapshot, output, values):
        assert Path(snapshot).read_bytes() == source.read_bytes()
        calls.append(dict(values))
        output.mkdir()
        (output / 'execution_candidate.seq').write_bytes(b'fixed execution bytes\n')
        physical = dict(values)
        info['reconstruction_metadata']['normalized'].update(
            te_s=physical['TE'], tr_s=physical['TR'])
        generated = dict(result, requested_s=dict(values), physical_timing_s=physical,
                         duration_s=64 * values['TR'])
        (output / 'materialization.json').write_text(json.dumps(generated))
        return generated

    monkeypatch.setattr(lib, 'materialize', generate)
    # Real inspectors return fresh reports, rather than shared mutable dictionaries.
    monkeypatch.setattr(lib, 'inspect_file', lambda path: copy.deepcopy(info))
    monkeypatch.setattr(lib, 'audit_file', lambda path: copy.deepcopy(grid))
    return source, library, entry['id'], info, grid, calls


def test_prepare_execution_and_preview(editable_template, tmp_path):
    source, library, tid, _, _, calls = editable_template
    data = source.read_bytes()
    output = tmp_path / 'execution'
    values = {'TE': .007, 'TR': .05}
    report = library.prepare_execution(tid, values, output)
    assert report['parameters_s'] == values
    assert report['physical_timing_s'] == values
    assert report['duration_s'] == pytest.approx(3.2)
    assert report['verification']['hardware'] == 'not_checked'
    assert report['execution_sha256'] == digest((output / 'execution_candidate.seq').read_bytes())
    assert json.loads((output / 'validation.json').read_text()) == report
    assert (output / 'materialization.json').is_file()
    assert library.preview(tid, values) == report
    assert calls == [values, values]
    assert library.list_protocols(tid) == []
    assert source.read_bytes() == library.template_path(tid).read_bytes() == data
    with pytest.raises(ImportRejected, match='new execution directory'):
        library.prepare_execution(tid, {}, output)
    assert json.loads((output / 'validation.json').read_text()) == report


@pytest.mark.parametrize('bad', [{'TE': .003}, {'TR': .001}, {'TI': .01},
                                  {'TE': True}, {'TE': '0.006'}, {'TE': float('nan')}])
def test_bad_values_do_not_generate(editable_template, tmp_path, bad):
    _, library, tid, _, _, calls = editable_template
    output = tmp_path / 'not_created'
    with pytest.raises(ImportRejected):
        library.prepare_execution(tid, bad, output)
    assert not calls
    assert not output.exists()


def test_bad_execution_not_published(editable_template, tmp_path):
    _, library, tid, _, grid, _ = editable_template
    output = tmp_path / 'not_created'
    grid['status'] = 'blocked'
    grid['errors'] = ['wrong grid']
    with pytest.raises(ImportRejected, match='Physical grid validation'):
        library.prepare_execution(tid, {}, output)
    assert not output.exists()
    assert not list(tmp_path.glob('.execution-stage-*'))
    with pytest.raises(ImportRejected):
        library.save_protocol(tid, 'Rejected', {})
    assert library.list_protocols(tid) == []


def test_named_protocol_lifecycle(editable_template):
    source, library, tid, _, _, calls = editable_template
    initial = source.read_bytes()
    first = library.save_protocol(tid, '  Fast  ', {'TR': .02})
    second = library.save_protocol(tid, 'Long TE', {'TE': .007, 'TR': .04})
    assert first['name'] == 'Fast'
    assert first['parameters_s'] == {'TE': .006, 'TR': .02}
    assert first['id'] != second['id']
    fresh = lib.SequenceLibrary(library.root)
    assert fresh.list_protocols(tid) == [first, second]
    assert fresh.get_protocol(tid, first['id']) == first
    assert len(calls) == 2
    updated = fresh.save_protocol(tid, 'Fast revised', {'TE': .005, 'TR': .03}, protocol_id=first['id'])
    assert updated['id'] == first['id']
    assert fresh.get_protocol(tid, first['id']) == updated
    assert len(fresh.list_protocols(tid)) == 2
    assert source.read_bytes() == fresh.template_path(tid).read_bytes() == initial
    assert len(list((library.root / tid).rglob('*.seq'))) == 1
    with pytest.raises(ImportRejected, match='Remove saved protocols'):
        fresh.remove(tid)
    fresh.remove_protocol(tid, first['id'])
    assert fresh.list_protocols(tid) == [second]
    fresh.remove_protocol(tid, second['id'])
    fresh.remove(tid)
    assert source.read_bytes() == initial
    assert fresh.list() == []


def test_failed_update_preserves_previous_protocol(editable_template):
    _, library, tid, _, grid, calls = editable_template
    saved = library.save_protocol(tid, 'Fast', {})
    with pytest.raises(ImportRejected, match='already exists'):
        library.save_protocol(tid, 'fast', {})
    assert len(calls) == 1
    with pytest.raises(ImportRejected, match='Protocol name'):
        library.save_protocol(tid, '', {})
    grid['status'] = 'blocked'
    grid['errors'] = ['wrong grid']
    with pytest.raises(ImportRejected):
        library.save_protocol(tid, 'Changed', {'TE': .007}, protocol_id=saved['id'])
    assert library.get_protocol(tid, saved['id']) == saved
    assert library.list_protocols(tid) == [saved]


def test_protocol_id_and_manifest_integrity(editable_template):
    _, library, tid, *_ = editable_template
    saved = library.save_protocol(tid, 'Fast', {})
    with pytest.raises(ImportRejected, match='Invalid protocol ID'):
        library.remove_protocol(tid, '../../sequence.seq')
    path = library.root / tid / 'presets' / (saved['id'] + '.json')
    edited = dict(saved, parameters_s={'TE': .007, 'TR': .03})
    path.write_text(json.dumps(edited))
    with pytest.raises(ImportRejected, match='Invalid saved protocol'):
        library.get_protocol(tid, saved['id'])


def test_scan_snapshot_independent_of_library(editable_template, tmp_path):
    from sequence_backend.snapshot import prepare_snapshot, read_snapshot, copy_snapshot, FILES
    source, library, tid, *_ = editable_template
    preset = library.save_protocol(tid, 'Draft', {'TE': .007, 'TR': .05})
    destination = tmp_path / 'draft'
    result = prepare_snapshot(library, tid, preset['id'], destination)
    assert result['parameters_s'] == preset['parameters_s']
    assert sorted(p.name for p in destination.iterdir()) == sorted(FILES)
    assert (destination / 'template.seq').read_bytes() == source.read_bytes()
    library.save_protocol(tid, 'Updated', {'TE': .005, 'TR': .03}, protocol_id=preset['id'])
    library.remove_protocol(tid, preset['id'])
    library.remove(tid)
    assert read_snapshot(destination) == result
    duplicate = tmp_path / 'duplicate'
    duplicate.mkdir()
    assert copy_snapshot(destination, duplicate) == result


@pytest.mark.parametrize('name', ['template.seq', 'execution.seq', 'protocol.json', 'validation.json', 'materialization.json'])
def test_scan_snapshot_detects_changed_files(editable_template, tmp_path, name):
    from sequence_backend.snapshot import prepare_snapshot, read_snapshot
    _, library, tid, *_ = editable_template
    preset = library.save_protocol(tid, 'Draft', {})
    destination = tmp_path / 'draft'
    prepare_snapshot(library, tid, preset['id'], destination)
    (destination / name).write_bytes(b'tampered')
    with pytest.raises(ImportRejected):
        read_snapshot(destination)


def test_failed_snapshot_is_not_published(editable_template, tmp_path):
    from sequence_backend.snapshot import prepare_snapshot
    _, library, tid, _, grid, _ = editable_template
    preset = library.save_protocol(tid, 'Draft', {})
    grid['status'] = 'blocked'
    grid['errors'] = ['wrong grid']
    destination = tmp_path / 'draft'
    with pytest.raises(ImportRejected):
        prepare_snapshot(library, tid, preset['id'], destination)
    assert not destination.exists()
