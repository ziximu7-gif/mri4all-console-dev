"""Atomic publication tests with real directories, explicit physics doubles.

Real locked Pulseq integration is in test_planned_snapshot (two extended cases).
"""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
from pydantic import BaseModel, Field

from common import planned_task as commit, pulseq_planning as planning
from common import koma_preview as preview
from common.types import PulseqTaskInfo
from sequence_backend import planned_snapshot as ps, planned_execution as compiler
from sequence_backend.snapshot import read_snapshot, copy_snapshot
from sequence_backend.registry import ImportRejected
from test_planned_snapshot import staging, write, read_json
from test_localizer_reference import completed, read
from test_pulseq_planning import hashes, make_source, TILT

# Do not replace the real snapshot/receipt readers or directory exchange.
READ_DRAFT = compiler._read_draft


class Journal(BaseModel):
    fail_stage: str = 'none'
    failed_at: str = ''
    acquisition_start: str = ''
    reconstruction_start: str = ''
    prepared_at: str = ''


class Exam(BaseModel):
    id: str = 'exam'


class Draft(BaseModel):
    id: str = 'imaging-draft'
    sequence: str = 'imported_pulseq'
    exam: Exam = Field(default_factory=Exam)
    scan_number: int = 3
    protocol_name: str = 'Imaging'
    pulseq: PulseqTaskInfo
    parameters: dict
    other: dict = Field(default_factory=dict)
    results: list = Field(default_factory=list)
    journal: Journal = Field(default_factory=Journal)


@pytest.fixture
def draft(staging,monkeypatch):
    from common import task,constants
    s=staging; folder=s.folder
    for name in commit.EMPTY_DIRS: (folder/name).mkdir()
    snap=s.original
    model=Draft(pulseq=PulseqTaskInfo(**{k:snap[k] for k in ('template_id','protocol_id','execution_sha256')}),
        parameters=snap['parameters_s'],other={'unrelated':{'value':7}})
    write(folder/'scan.json',model.model_dump())
    def reader(path):
        return Draft.model_validate(read_json(Path(path)/'scan.json'))
    def snapshot_reader(path,scan):
        value=read_snapshot(Path(path)/'seq')
        assert all(value[k]==getattr(scan.pulseq,k) for k in ('template_id','protocol_id','execution_sha256'))
        assert value['parameters_s']==scan.parameters
        return value
    paths=NS(DATA_QUEUE_ACQ=str(s.args['queue_root']),DATA_COMPLETE=str(s.args['completed_root']))
    files=NS(LOCK='LOCK',STOP='STOP',EDITING='EDITING',PREPARED='PREPARED',TASK='scan.json')
    defs=NS(SEP='#',IMPORTED_PULSEQ='imported_pulseq')
    for module in (task,constants):
        for k,v in [('mri4all_paths',paths),('mri4all_files',files),('mri4all_defs',defs),
                    ('mri4all_taskdata',NS(SEQ='seq',RAWDATA='rawdata'))]:
            monkeypatch.setattr(module,k,v,raising=False)
    monkeypatch.setattr(task,'read_task',reader,raising=False)
    monkeypatch.setattr(task,'read_imported_snapshot',snapshot_reader,raising=False)
    monkeypatch.setattr(task,'helper',NS(get_datetime=lambda:'prepared'),raising=False)
    monkeypatch.setattr(compiler,'_read_draft',READ_DRAFT)
    calls=[]
    def check(snap,path,opts):
        assert Path(path).read_bytes()==b'planned-execution'
        calls.append(opts)
    monkeypatch.setattr(preview,'check_preview_request',check)
    return NS(s=s,folder=folder,reader=reader,original=model,revision=lambda:commit.draft_revision(folder,exam_id='exam'),calls=calls)


def apply(d,plan=None,revision=None):
    return commit.commit_plan(d.folder,d.s.plan if plan is None else plan,exam_id='exam',
        expected_revision=d.revision() if revision is None else revision)


def test_commit_same_task_and_replan(draft,monkeypatch):
    d=draft; before=hashes(d.folder/'seq'); ref=hashes(d.s.refdir); rev=d.revision()
    result=apply(d,revision=rev); scan=d.reader(d.folder)
    assert scan.id==d.original.id and scan.scan_number==d.original.scan_number and scan.parameters==d.original.parameters
    assert scan.other['unrelated']==d.original.other['unrelated']
    assert scan.pulseq.status=='validated_draft' and scan.pulseq.acquisition_mode is None
    assert not (d.folder/'PREPARED').exists() and not (d.folder/'LOCK').exists()
    assert commit.require_committed_plan(d.folder,scan,result)['plan']==d.s.plan
    assert hashes(d.folder/'seq'/ps.SOURCE_DIRECTORY)==before
    assert d.revision()!=rev and len(list(d.folder.parent.iterdir()))==1
    assert hashes(d.s.refdir)==ref and not list(d.folder.parent.parent.glob('.planning-commit-*'))
    # The mock compiler reports a new target using the same synthetic byte
    # sequence, so the real integration tests check the changed waveform hash.
    plan=deepcopy(d.s.plan); plan['target']['center_scanner_m'][0]=.004
    original_path,original_snapshot=compiler._original_snapshot(d.folder,result)
    assert original_path==d.folder/'seq'/ps.SOURCE_DIRECTORY and original_snapshot==d.s.original
    result2=apply(d,plan=plan)
    assert result2['validation']['planning']['plan']==plan
    assert hashes(d.folder/'seq'/ps.SOURCE_DIRECTORY)==before
    assert not (d.folder/'seq'/ps.SOURCE_DIRECTORY/ps.SOURCE_DIRECTORY).exists()
    assert commit.require_committed_plan(d.folder,d.reader(d.folder),result2) is not None
    assert hashes(d.s.refdir)==ref


@pytest.mark.parametrize('bad',['stale','compiler','reference','exchange','scheduled','busy','editing','stop','raw','dicom','temp','other','extra','failed','start','different_exam','changed_scan','wrong_receipt'])
def test_rejected_commit_preserves_draft(draft,monkeypatch,bad):
    d=draft; rev=d.revision()
    if bad=='stale': rev='0'*64
    elif bad in ('compiler','reference'): d.s.state['bad']=bad
    elif bad=='exchange':
        def fail(*args): raise OSError('injected renameat2 failure')
        monkeypatch.setattr(commit,'_exchange_directories',fail)
    elif bad in ('scheduled','busy','editing','stop'):
        (d.folder/{'scheduled':'PREPARED','busy':'LOCK','editing':'EDITING','stop':'STOP'}[bad]).touch()
    elif bad in ('raw','dicom','temp','other'):
        (d.folder/('rawdata' if bad=='raw' else bad)/'existing').touch()
    elif bad=='extra': (d.folder/'unexpected').touch()
    elif bad in ('failed','start','different_exam','changed_scan','wrong_receipt'):
        data=read_json(d.folder/'scan.json')
        if bad=='failed': data['journal']['fail_stage']='acquisition'
        elif bad=='start': data['journal']['acquisition_start']='started'
        elif bad=='different_exam': data['exam']['id']='different'
        elif bad=='changed_scan': data['protocol_name']='renamed'
        else: data['other'][commit.COMMIT_KEY]={}
        write(d.folder/'scan.json',data)
    before=hashes(d.folder); ref=hashes(d.s.refdir)
    with pytest.raises((ImportRejected,OSError)): apply(d,revision=rev)
    assert hashes(d.folder)==before and hashes(d.s.refdir)==ref
    assert not list(d.folder.parent.parent.glob('.planning-commit-*'))


def test_concurrent_edit_during_compilation(draft,monkeypatch):
    d=draft; rev=d.revision(); original=hashes(d.folder/'seq'); real=preview.check_preview_request
    def edit(*args):
        real(*args); data=read_json(d.folder/'scan.json'); data['protocol_name']='concurrent edit'; write(d.folder/'scan.json',data)
    monkeypatch.setattr(preview,'check_preview_request',edit)
    with pytest.raises(ImportRejected,match='Stale planning draft revision'): apply(d,revision=rev)
    assert d.reader(d.folder).protocol_name=='concurrent edit' and hashes(d.folder/'seq')==original
    assert not (d.folder/'LOCK').exists() and not (d.folder/'PREPARED').exists()


@pytest.mark.parametrize('bad',['missing','task_id','exam_id','receipt_hash','protocol','parameters','validation_bytes','archive_bytes','execution_bytes','extra','ordinary_receipt'])
def test_receipt_rejects_mismatch(draft,bad):
    d=draft
    if bad=='ordinary_receipt':
        scan=d.reader(d.folder); scan.other[commit.COMMIT_KEY]={}
        with pytest.raises(ImportRejected): commit.require_committed_plan(d.folder,scan,d.s.original)
        return
    result=apply(d); scan=d.reader(d.folder); receipt=scan.other[commit.COMMIT_KEY]
    if bad=='missing': del scan.other[commit.COMMIT_KEY]
    elif bad=='task_id': scan.id='new-scan'
    elif bad=='exam_id': scan.exam.id='different'
    elif bad=='receipt_hash': receipt['execution_sha256']='0'*64
    elif bad=='protocol': scan.pulseq.protocol_id='0'*32
    elif bad=='parameters': scan.parameters['TE']+=.001
    elif bad=='validation_bytes':
        p=d.folder/'seq/validation.json'; p.write_bytes(p.read_bytes()+b'\n')
    elif bad=='archive_bytes':
        p=d.folder/'seq'/ps.SOURCE_DIRECTORY/'protocol.json'; p.write_bytes(p.read_bytes()+b'\n')
    elif bad=='execution_bytes': (d.folder/'seq/execution.seq').write_bytes(b'tampered')
    elif bad=='extra': (d.folder/'seq/unexpected').touch()
    with pytest.raises(ImportRejected): commit.require_committed_plan(d.folder,scan,result)


@pytest.mark.parametrize('bad',[None,'reference','override','no_receipt','copied','double'])
def test_schedule_gate(draft,monkeypatch,bad):
    from common import task
    d=draft; result=apply(d); folder=d.folder
    if bad=='reference': d.s.state['bad']='reference'
    if bad=='no_receipt':
        data=read_json(folder/'scan.json'); del data['other'][commit.COMMIT_KEY]; write(folder/'scan.json',data)
    if bad=='copied':
        data=read_json(folder/'scan.json'); data['id']='copy'; write(folder/'scan.json',data)
    options=preview.KomaPreviewOptions(threads=1) if bad=='override' else None
    if bad in (None,'double'):
        task.schedule_koma(folder,options=options)
        queued=d.reader(folder); assert queued.pulseq.koma_preview.sampling=='oblique_water'
        assert queued.pulseq.acquisition_mode=='koma_mrpro' and (folder/'PREPARED').is_file()
        assert commit.require_committed_plan(folder,queued,result)
        if bad=='double':
            with pytest.raises(ValueError): task.schedule_koma(folder)
    else:
        before=hashes(folder)
        with pytest.raises(ValueError): task.schedule_koma(folder,options=options)
        assert hashes(folder)==before and not (folder/'PREPARED').exists()
    assert not (folder/'LOCK').exists()


@pytest.mark.parametrize('axis',[0,1,2])
@pytest.mark.parametrize('sign',[-1,1])
def test_exact_orthogonal_preview_options(axis,sign):
    # Build a proper signed frame with the desired normal.
    normal=np.eye(3)[axis]*sign; h=np.eye(3)[(axis+1)%3]; v=np.cross(normal,h)
    frame=np.column_stack((h,v,normal))
    center=np.array([.0031415926,-.0043219876,.0061234567])
    snap=dict(validation=dict(planning={},fov_position=dict(status='passed_orthogonal_rf_adc_fov',
        logical_to_scanner=frame.tolist(),center_scanner_m=center.tolist())))
    opts=commit.planned_preview_options(snap,threads=1,timeout_s=901)
    assert opts.normal_axis=='xyz'[axis] and opts.offset_mm==center[axis]*1000
    commit.require_planned_options(snap,opts)
    with pytest.raises(ImportRejected): commit.require_planned_options(snap,opts.model_copy(update={'offset_mm':opts.offset_mm+.0001}))


def test_atomic_exchange_uses_complete_directories(tmp_path):
    a,b=tmp_path/'a',tmp_path/'b'; a.mkdir(); b.mkdir()
    (a/'old').write_text('old'); (b/'new').write_text('new')
    ai,bi=a.stat().st_ino,b.stat().st_ino
    commit._exchange_directories(a,b)
    assert a.stat().st_ino==bi and b.stat().st_ino==ai
    assert (a/'new').read_text()=='new' and (b/'old').read_text()=='old'


@pytest.mark.parametrize('rotated',[False,True])
def test_qt_compiled_geometry_is_read_only(rotated):
    from PyQt5.QtWidgets import QApplication
    from services.ui.koma_preview_dialog import KomaPreviewDialog
    app=QApplication.instance() or QApplication([])
    snap=dict(validation=dict(grid={},planning={},fov_position=dict(
        status=compiler.OBLIQUE_STATUS if rotated else 'passed_orthogonal_rf_adc_fov',
        logical_to_scanner=(TILT if rotated else np.eye(3)).tolist(),
        center_scanner_m=[.0031415926,-.0043219876,.0061234567])))
    dialog=KomaPreviewDialog('Compiled FOV',snapshot=snap)
    try:
        assert not dialog.model.isEnabled() and not dialog.plane.isEnabled() and not dialog.offset_mm.isEnabled()
        dialog.threads.setValue(1); dialog.timeout_s.setValue(900)
        assert dialog.options()==commit.planned_preview_options(snap,threads=1,timeout_s=900)
        if not rotated: assert dialog.options().offset_mm==.0061234567*1000
    finally: dialog.close()
