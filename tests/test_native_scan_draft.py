"""Offline draft creation and task identity. No scanner or network needed."""
import json
from pathlib import Path

import pytest

from sequence_backend import snapshot
from sequence_backend.registry import ImportRejected
from services.ui.native_protocol_view import native_draft_lines
from test_native_sequence_library import catalogue


@pytest.mark.parametrize('name,count', [('gre2D_sequence', 1), ('test_chain', 2)])
def test_template_direct_draft_without_preset(catalogue, tmp_path, name, count):
    library, calls, defaults = catalogue
    entry = library.import_native(name)
    tid = entry['id']
    calls.clear()
    dest = tmp_path / 'draft'
    bundle = snapshot.prepare_draft(library, tid, None, dest)
    assert bundle['parameter_values'] == defaults
    assert len(bundle['execution_files']) == count
    assert bundle['queue_admission'] == 'not_enabled'
    assert len(calls) == 1
    assert library.list_protocols(tid) == []
    assert snapshot.read_bundle(dest) == bundle
    assert 'read-only' in '\n'.join(native_draft_lines(bundle['name'], bundle))
    library.remove(tid)
    assert snapshot.read_bundle(dest) == bundle


def test_default_request_rejection_never_writes_preset(catalogue, tmp_path, monkeypatch):
    library, _, _ = catalogue
    tid = library.import_native('gre2D_sequence')['id']
    def fail(*args):
        raise ImportRejected('synthetic compile failure')
    monkeypatch.setattr(library, 'prepare_execution', fail)
    with pytest.raises(ImportRejected, match='synthetic compile failure'):
        snapshot.prepare_draft(library, tid, None, tmp_path / 'draft')
    assert not (tmp_path / 'draft').exists()
    assert not library.list_protocols(tid)


def test_saved_request_still_immutable(catalogue, tmp_path):
    library, _, _ = catalogue
    tid = library.import_native('gre2D_sequence')['id']
    preset = library.save_protocol(tid, 'GRE 251', {'tr': .251})
    report = snapshot.prepare_draft(library, tid, preset['id'], tmp_path / 'draft')
    assert report['parameter_values']['tr'] == .251
    assert report['protocol_id'] == preset['id']
    assert library.get_protocol(tid, preset['id']) == preset


@pytest.fixture
def queue_root(tmp_path, monkeypatch):
    from common.constants import mri4all_paths
    root = tmp_path / 'acq_queue'
    root.mkdir()
    monkeypatch.setattr(mri4all_paths, 'DATA_QUEUE_ACQ', str(root))
    return root


def _create(root, source, values, *, number=1):
    from common import task
    from common.constants import mri4all_defs
    from common.types import ExamInformation, PatientInformation, SystemInformation
    exam = ExamInformation(id='native-draft-test', scan_counter=number)
    name = task.create_task(exam.id, f'native-scan-{number}', number,
                            mri4all_defs.IMPORTED_PULSEQ, PatientInformation(),
                            values, 'Native offline draft', SystemInformation(), exam,
                            pulseq_snapshot=source)
    return root / name if name else None


@pytest.mark.parametrize('name,count', [('gre2D_sequence', 1), ('test_chain', 2)])
def test_task_creation_readback_and_schedule_guards(catalogue, queue_root, tmp_path, name, count):
    from common import task
    from common.constants import mri4all_files, mri4all_taskdata
    library, _, _ = catalogue
    tid = library.import_native(name)['id']
    source = tmp_path / 'draft'
    bundle = snapshot.prepare_draft(library, tid, None, source)
    folder = _create(queue_root, source, bundle['parameter_values'])
    assert folder and folder.is_dir()
    saved = task.read_task(folder)
    assert saved.pulseq is None
    assert saved.native_bundle.bundle_id == bundle['bundle_id']
    assert saved.native_bundle.status == 'offline_draft'
    assert task.read_native_draft(folder, saved) == bundle
    assert len(list((folder / mri4all_taskdata.SEQ / 'execution').glob('*.seq'))) == count
    original = (folder / mri4all_files.TASK).read_bytes()
    with pytest.raises(ValueError, match='Native draft is offline only'):
        task.read_imported_snapshot(folder, saved)
    assert not task.set_task_state(folder, mri4all_files.PREPARED, True)
    for schedule in (task.schedule_koma, task.schedule_marcos_compile, task.schedule_marcos_run):
        with pytest.raises(ValueError, match='Native draft is offline only'):
            schedule(folder)
        assert not (folder / mri4all_files.PREPARED).exists()
        assert not (folder / mri4all_files.LOCK).exists()
        assert (folder / mri4all_files.TASK).read_bytes() == original
    # The task no longer depends on the library or exported source archive.
    library.remove(tid)
    import shutil
    shutil.rmtree(source)
    assert task.read_native_draft(folder, task.read_task(folder)) == bundle
    assert task.delete_task(folder)
    assert not folder.exists()


def test_mismatch_and_tamper_leave_no_task(catalogue, queue_root, tmp_path):
    library, _, _ = catalogue
    tid = library.import_native('gre2D_sequence')['id']
    source = tmp_path / 'bundle'
    bundle = snapshot.prepare_draft(library, tid, None, source)
    assert _create(queue_root, source, dict(bundle['parameter_values'], tr=.251)) is None
    assert not list(queue_root.iterdir())
    member = source / 'execution' / bundle['execution_files'][0]['name']
    member.write_bytes(member.read_bytes() + b'\n# tampered\n')
    assert _create(queue_root, source, bundle['parameter_values']) is None
    assert not list(queue_root.iterdir())


def test_native_task_identity_mismatch(catalogue, queue_root, tmp_path):
    from common import task
    library, _, _ = catalogue
    tid = library.import_native('test_chain')['id']
    source = tmp_path / 'bundle'
    bundle = snapshot.prepare_draft(library, tid, None, source)
    folder = _create(queue_root, source, bundle['parameter_values'])
    saved = task.read_task(folder)
    saved.native_bundle.bundle_id = '0' * 64
    with pytest.raises(ValueError, match='bundle_id mismatch'):
        task.read_native_draft(folder, saved)


def test_installed_provider_native_draft(tmp_path, queue_root):
    from common import task
    from sequence_backend.library import SequenceLibrary
    from sequence_backend import pypulseqpp_adapter as native
    native.provider()
    library = SequenceLibrary(tmp_path / 'library')
    tid = library.import_native('gre2D_sequence')['id']
    preset = library.save_protocol(tid, 'GRE TR251', {'tr': .251})
    source = tmp_path / 'bundle'
    bundle = snapshot.prepare_draft(library, tid, preset['id'], source)
    folder = _create(queue_root, source, bundle['parameter_values'])
    assert folder is not None
    assert task.read_native_draft(folder, task.read_task(folder)) == bundle
    assert bundle['compilation_mode'] == 'soft_delay'
    assert bundle['parameter_values']['tr'] == .251


def test_external_template_direct_draft_dispatch(tmp_path, monkeypatch):
    """The new default route does not require saving a reusable protocol."""
    from types import SimpleNamespace
    from sequence_backend import library as lib
    entry = {'id': 'external', 'name': 'External GRE', 'entry_kind': lib.ENTRY_KIND,
             'parameters': []}
    library = SimpleNamespace(get=lambda tid: entry)
    values = {'TE': .008, 'TR': .25}
    monkeypatch.setattr(lib, '_parameter_values', lambda record, overrides: values)
    def prepare(lib_arg, tid, protocol, destination):
        assert lib_arg is library and tid == entry['id']
        assert protocol['name'] == entry['name'] and protocol['parameters_s'] == values
        assert len(protocol['id']) == 32
        assert destination == tmp_path / 'draft'
        return {'parameters_s': values}
    monkeypatch.setattr(snapshot, '_prepare_snapshot_request', prepare)
    assert snapshot.prepare_draft(library, 'external', None, tmp_path / 'draft') == {
        'bundle_kind': 'legacy_snapshot', 'parameters_s': values}
