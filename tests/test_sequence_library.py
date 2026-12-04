"""Catalogue lifecycle and admission policy; physics libraries mocked here."""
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
                'normalized': {'recon_matrix': [64,64,1], 'recon_fov_m': [.224,.224,.003],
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
