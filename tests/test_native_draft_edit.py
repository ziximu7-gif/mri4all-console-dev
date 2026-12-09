"""Atomic Native draft revisions; synthetic compiler and real GRE integration."""
from pathlib import Path

import pytest

from common import native_draft_edit as edit, task
from common.constants import mri4all_files, mri4all_taskdata
from sequence_backend import snapshot
from sequence_backend.registry import ImportRejected
from test_native_scan_draft import _create, queue_root
from test_native_sequence_library import catalogue

EXAM = 'native-draft-test'


def _files(folder):
    return {str(p.relative_to(folder)): p.read_bytes()
            for p in folder.rglob('*') if p.is_file()}


def _draft(library, root, tmp_path, sequence='gre2D_sequence'):
    tid = library.import_native(sequence)['id']
    preset = library.save_protocol(tid, 'Reusable protocol', {})
    bundle_dir = tmp_path / 'draft-bundle'
    bundle = snapshot.prepare_draft(library, tid, preset['id'], bundle_dir)
    folder = _create(root, bundle_dir, bundle['parameter_values'])
    assert folder is not None
    scan, current, revision = edit.open_draft(folder, exam_id=EXAM)
    return folder, scan, current, revision, preset, bundle_dir


def test_apply_changes_only_current_draft(catalogue, queue_root, tmp_path):
    library, calls, defaults = catalogue
    folder, scan, current, revision, preset, source = _draft(library, queue_root, tmp_path)
    duplicate = _create(queue_root, source, current['parameter_values'], number=2)
    unchanged = _files(duplicate)
    saved_source = _files(library.root)
    calls.clear()
    result = edit.commit_draft(library, folder, dict(defaults, tr=.251), exam_id=EXAM,
                               expected_revision=revision)
    updated, checked, revision2 = edit.open_draft(folder, exam_id=EXAM)
    assert result == checked
    assert updated.id == scan.id and updated.scan_number == scan.scan_number
    assert updated.exam == scan.exam and updated.protocol_name == scan.protocol_name
    assert updated.journal == scan.journal
    assert revision2 != revision and result['bundle_id'] != current['bundle_id']
    assert updated.native_bundle.bundle_id == result['bundle_id']
    assert result['parameter_values']['tr'] == .251
    assert result['compilation_mode'] == 'soft_delay'
    assert result['source_files'] == current['source_files']
    assert result['protocol_id'] != preset['id']  # independent task request
    assert library.get_protocol(current['template_id'], preset['id']) == preset
    assert _files(library.root) == saved_source
    assert _files(duplicate) == unchanged
    assert not (folder / mri4all_files.PREPARED).exists()
    assert not (folder / mri4all_files.LOCK).exists()
    assert calls == [('soft_delay', dict(defaults, tr=.251))]


def test_chain_edit_preserves_all_members(catalogue, queue_root, tmp_path):
    library, _, defaults = catalogue
    folder, _, current, revision, _, _ = _draft(library, queue_root, tmp_path, 'test_chain')
    result = edit.commit_draft(library, folder, dict(defaults, n_x=64), exam_id=EXAM,
                               expected_revision=revision)
    assert result['compilation_mode'] == 'generator'
    assert len(result['execution_files']) == 2
    assert result['execution_files'][0]['next_sequence'] == result['execution_files'][1]['name']
    assert result['source_files'] == current['source_files']
    assert task.read_native_draft(folder, task.read_task(folder)) == result


def test_stale_revision_rejected(catalogue, queue_root, tmp_path):
    library, calls, defaults = catalogue
    folder, scan, _, revision, _, _ = _draft(library, queue_root, tmp_path)
    scan.protocol_name = 'Renamed during editing'
    assert task.write_task(folder, scan)
    original = _files(folder)
    calls.clear()
    with pytest.raises(ImportRejected, match='Stale Native draft revision'):
        edit.commit_draft(library, folder, dict(defaults, tr=.251), exam_id=EXAM,
                          expected_revision=revision)
    assert _files(folder) == original and not calls


@pytest.mark.parametrize('bad', ['partial', 'invalid', 'compiler', 'exchange'])
def test_failed_edit_leaves_original(catalogue, queue_root, tmp_path, monkeypatch, bad):
    library, _, defaults = catalogue
    folder, _, _, revision, _, _ = _draft(library, queue_root, tmp_path)
    original = _files(folder)
    values = dict(defaults, tr=.251)
    def fail(*args, **kwargs):
        raise ImportRejected('synthetic failure')
    if bad == 'partial':
        values = {'tr': .251}
    elif bad == 'invalid':
        values['n_x'] = 1.5
    elif bad == 'compiler':
        monkeypatch.setattr(library, 'prepare_execution', fail)
    else:
        from common import planned_task
        monkeypatch.setattr(planned_task, '_exchange_directories', fail)
    with pytest.raises(ImportRejected):
        edit.commit_draft(library, folder, values, exam_id=EXAM, expected_revision=revision)
    assert _files(folder) == original
    assert not list(queue_root.parent.glob('.native-draft-edit-*'))


@pytest.mark.parametrize('marker', ['PREPARED', 'EDITING', 'LOCK', 'STOP', 'rawdata'])
def test_only_untouched_drafts_editable(catalogue, queue_root, tmp_path, marker):
    library, _, defaults = catalogue
    folder, _, _, revision, _, _ = _draft(library, queue_root, tmp_path)
    if marker == 'rawdata':
        (folder / mri4all_taskdata.RAWDATA / 'raw.npy').write_bytes(b'test')
    else:
        (folder / marker).touch()
    original = _files(folder)
    with pytest.raises(ImportRejected):
        edit.open_draft(folder, exam_id=EXAM)
    with pytest.raises(ImportRejected):
        edit.commit_draft(library, folder, dict(defaults, tr=.251), exam_id=EXAM,
                          expected_revision=revision)
    assert _files(folder) == original


def test_recheck_under_lock_after_compile(catalogue, queue_root, tmp_path, monkeypatch):
    library, _, defaults = catalogue
    folder, scan, current, revision, _, _ = _draft(library, queue_root, tmp_path)
    compile_original = library.prepare_execution
    def compile_then_rename(*args, **kwargs):
        report = compile_original(*args, **kwargs)
        changed = task.read_task(folder)
        changed.protocol_name = 'Concurrent rename'
        assert task.write_task(folder, changed)
        return report
    monkeypatch.setattr(library, 'prepare_execution', compile_then_rename)
    with pytest.raises(ImportRejected, match='Stale Native draft revision'):
        edit.commit_draft(library, folder, dict(defaults, tr=.251), exam_id=EXAM,
                          expected_revision=revision)
    after = task.read_task(folder)
    assert after.protocol_name == 'Concurrent rename'
    assert after.parameters == scan.parameters
    assert task.read_native_draft(folder, after) == current
    assert not (folder / mri4all_files.LOCK).exists()


def test_real_gre2d_edit_251ms(queue_root, tmp_path):
    from sequence_backend.library import SequenceLibrary
    from sequence_backend import pypulseqpp_adapter as native
    native.provider()
    library = SequenceLibrary(tmp_path / 'library')
    folder, _, current, revision, _, _ = _draft(library, queue_root, tmp_path)
    result = edit.commit_draft(library, folder, dict(current['parameter_values'], tr=.251),
                               exam_id=EXAM, expected_revision=revision)
    saved = task.read_task(folder)
    assert saved.parameters['tr'] == .251
    assert result['validation']['verification']['soft_delay_equivalence'] == 'passed'
    assert result['validation']['execution_measured_timing_s']['TR'] == pytest.approx(.251)
    assert task.read_native_draft(folder, saved) == result
    assert not (folder / mri4all_files.PREPARED).exists()
