"""CPU preview option validation, independent of Julia, Qt and scanner."""
import pytest
from pydantic import ValidationError
from common import koma_preview as preview


@pytest.mark.parametrize('count,threads', [(1, 1), (4, 4), (12, 8), (64, 8)])
def test_preview_default(monkeypatch, count, threads):
    monkeypatch.setattr(preview, 'available_cpu_count', lambda: count)
    opts = preview.default_koma_preview()
    assert opts.model_dump() == {'sampling': 'stratified', 'threads': threads, 'timeout_s': 900}
    assert preview.KomaPreviewOptions.model_validate_json(opts.model_dump_json()) == opts
    assert preview.validate_cpu_capacity(opts) == opts


@pytest.mark.parametrize('change', [dict(threads=0), dict(threads=True), dict(threads='8'),
    dict(threads=2.5), dict(threads=257), dict(timeout_s=0), dict(timeout_s=True),
    dict(timeout_s=900.5), dict(timeout_s=7201), dict(sampling='hardware'), dict(gpu=True)])
def test_reject_invalid_request(change):
    data = dict(sampling='stratified', threads=8, timeout_s=900)
    data.update(change)
    with pytest.raises(ValidationError):
        preview.KomaPreviewOptions.model_validate(data)


def test_capacity_change_rejected(monkeypatch):
    monkeypatch.setattr(preview, 'available_cpu_count', lambda: 4)
    opts = preview.KomaPreviewOptions(threads=8)
    with pytest.raises(ValueError, match='only 4 CPUs'):
        preview.validate_cpu_capacity(opts)
    assert opts.threads == 8


def test_affinity_and_fallback(monkeypatch):
    monkeypatch.setattr(preview.os, 'sched_getaffinity', lambda pid: {0, 1, 5}, raising=False)
    monkeypatch.setattr(preview.os, 'cpu_count', lambda: 32)
    assert preview.available_cpu_count() == 3
    def unavailable(pid):
        raise OSError('affinity unavailable')
    monkeypatch.setattr(preview.os, 'sched_getaffinity', unavailable)
    assert preview.available_cpu_count() == 32
    monkeypatch.setattr(preview.os, 'cpu_count', lambda: None)
    assert preview.available_cpu_count() == 1
