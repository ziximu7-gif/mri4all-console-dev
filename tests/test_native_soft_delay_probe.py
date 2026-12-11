from types import SimpleNamespace

import numpy as np
import pytest

from sequence_backend import native_soft_delay_probe as probe


class FakeSequence:
    def __init__(self, durations, *, event_value=1.0, physical_block=None, label=True):
        self.block_duration_raster = 20e-6
        self._tables = SimpleNamespace(
            layout=1,
            block_durations=np.asarray(durations, dtype=float),
            blocks=np.zeros((len(durations), 6), dtype=np.int32),
            rf=np.asarray([[event_value]], dtype=float),
            rf_use=("excitation",),
            trapezoid_ids=np.asarray([], dtype=np.int32),
            trapezoids=np.empty((0, 5)),
            arbitrary_gradient_ids=np.asarray([], dtype=np.int32),
            arbitrary_gradients=np.empty((0, 6)),
            adc=np.empty((0, 8)),
            extensions=np.empty((0, 3), dtype=np.int32),
            extension_types={},
            triggers=np.empty((0, 4)),
            rotations=np.empty((0, 4)),
            label_set_values=np.asarray([1] if label else [], dtype=np.int32),
            label_set_labels=("LIN",) if label else (),
            label_inc_values=np.asarray([], dtype=np.int32),
            label_inc_labels=(),
            soft_delays=np.empty((0, 3)),
            soft_delay_hints=(),
            shapes=(),
            rf_shims=(),
        )
        if physical_block is not None:
            self._tables.blocks[physical_block - 1, 1] = 1

    def libraries(self):
        return self._tables

    def get_block(self, block_id):
        label = [SimpleNamespace(type="labelset", label="LIN", value=1)]
        if not self._tables.label_set_labels:
            label = []
        return SimpleNamespace(
            rf=None,
            gx=None,
            gy=None,
            gz=None,
            adc=None,
            trig=None,
            label=label,
            soft_delay=None,
            rotation=None,
            rf_shim=None,
        )


def test_library_comparison_ignores_durations_but_detects_event_tables():
    base = FakeSequence([0.006, 0.020]).libraries()
    same_events = FakeSequence([0.0064, 0.020]).libraries()
    changed_events = FakeSequence([0.0064, 0.020], event_value=2.0).libraries()

    assert probe._library_differences(base, same_events) == []
    assert "rf" in probe._library_differences(base, changed_events)


def test_changed_duration_ids_are_fast_and_one_based():
    base = FakeSequence([0.006, 0.020]).libraries()
    changed = FakeSequence([0.0064, 0.020]).libraries()
    assert probe._changed_duration_ids(base, changed) == [1]


def test_delay_only_block_allows_labels_but_rejects_physical_events():
    sequence = FakeSequence([0.006, 0.020], label=True)
    tables = sequence.libraries()
    assert probe._is_soft_delay_eligible(sequence, tables, 1)

    physical = FakeSequence([0.006, 0.020], physical_block=1)
    assert not probe._is_soft_delay_eligible(physical, physical.libraries(), 1)


def test_linear_mapping_recovers_factor_and_offset():
    value = 5e-3
    step = 4e-4
    factor = 2.0
    offset = 1e-3
    durations = [value / factor + offset,
                 (value + step) / factor + offset,
                 (value + 2 * step) / factor + offset]
    result = probe._linear_mapping(value, step, durations, 20e-6)
    assert result["factor"] == pytest.approx(factor)
    assert result["offset_s"] == pytest.approx(offset)


def test_nonlinear_duration_response_is_not_mapped():
    result = probe._linear_mapping(5e-3, 4e-4, [5e-3, 5.4e-3, 6.1e-3], 20e-6)
    assert result is None


def test_screening_avoids_confirmation_when_no_delay_duration_changes(monkeypatch):
    base = FakeSequence([0.006, 0.020])
    calls = []

    def generate(_name, values, _ppp):
        calls.append(values["te"])
        return [FakeSequence([0.006, 0.020])]

    monkeypatch.setattr(probe, "_generate_chain", generate)
    result = probe._probe_parameter(
        "fake", {"te": 0.005}, [base], [base.libraries()], "te", object(), lambda _msg: None
    )
    assert result["status"] == "no_delay_sensitivity"
    assert len(calls) == 1


def test_candidate_gets_one_confirmation_and_recovers_mapping(monkeypatch):
    base = FakeSequence([0.006, 0.020])
    calls = []

    def generate(_name, values, _ppp):
        value = values["te"]
        calls.append(value)
        return [FakeSequence([value + 0.001, 0.020])]

    monkeypatch.setattr(probe, "_generate_chain", generate)
    result = probe._probe_parameter(
        "fake", {"te": 0.005}, [base], [base.libraries()], "te", object(), lambda _msg: None
    )
    assert result["status"] == "soft_delay_candidate"
    assert len(calls) == 2
    assert result["mappings"][0]["factor"] == pytest.approx(1.0)
    assert result["mappings"][0]["offset_s"] == pytest.approx(0.001)


def test_event_change_stops_after_screening(monkeypatch):
    base = FakeSequence([0.006, 0.020], event_value=1.0)
    calls = []

    def generate(_name, values, _ppp):
        calls.append(values["te"])
        return [FakeSequence([0.006, 0.020], event_value=2.0)]

    monkeypatch.setattr(probe, "_generate_chain", generate)
    result = probe._probe_parameter(
        "fake", {"te": 0.005}, [base], [base.libraries()], "te", object(), lambda _msg: None
    )
    assert result["status"] == "generator_only"
    assert len(calls) == 1


def test_conflicting_parameters_are_marked_without_discarding_evidence():
    results = [
        {"parameter": "TE", "status": "soft_delay_candidate", "mappings": [
            {"chain_index": 0, "block_id": 4, "factor": 1.0, "offset_s": 0.0}
        ]},
        {"parameter": "TR", "status": "soft_delay_candidate", "mappings": [
            {"chain_index": 0, "block_id": 4, "factor": 2.0, "offset_s": 0.0}
        ]},
    ]
    conflicts = probe._apply_conflicts(results)
    assert conflicts == [{"chain_index": 0, "block_id": 4, "parameters": ["TE", "TR"]}]
    assert all(item["status"] == "conflicting_parameter_mapping" for item in results)
    assert all(item["mappings"] for item in results)


def test_probe_sequence_checkpoints_each_completed_parameter(monkeypatch):
    monkeypatch.setattr(probe.native, "provider", lambda: object())
    monkeypatch.setattr(probe.native, "describe", lambda _name: {
        "parameters": [{"id": "te", "unit": "s", "type": "number"}]
    })
    monkeypatch.setattr(probe.typed, "select_values", lambda _rows, _overrides: {"te": 0.005})

    def generate(_name, values, _ppp):
        value = values["te"]
        return [FakeSequence([value + 0.001, 0.020])]

    monkeypatch.setattr(probe, "_generate_chain", generate)
    checkpoints = []
    messages = []
    record = probe.probe_sequence(
        "fake_sequence",
        progress=messages.append,
        checkpoint=lambda item: checkpoints.append((item["status"], len(item.get("parameters", [])))),
    )
    assert record["status"] == "probe_complete"
    assert record["parameters"][0]["status"] == "soft_delay_candidate"
    assert any(count == 1 for _, count in checkpoints)
    assert any("confirming linearity" in message for message in messages)


def test_probe_sequence_resume_reuses_completed_parameter(monkeypatch):
    monkeypatch.setattr(probe.native, "provider", lambda: object())
    monkeypatch.setattr(probe.native, "describe", lambda _name: {
        "parameters": [{"id": "te", "unit": "s", "type": "number"}]
    })
    monkeypatch.setattr(probe.typed, "select_values", lambda _rows, _overrides: {"te": 0.005})
    calls = []

    def generate(_name, values, _ppp):
        calls.append(values["te"])
        return [FakeSequence([values["te"] + 0.001, 0.020])]

    monkeypatch.setattr(probe, "_generate_chain", generate)
    previous = {
        "parameter": "te", "default": 0.005, "status": "no_delay_sensitivity",
        "reason": "already screened", "mappings": [],
    }
    record = {"sequence_name": "fake_sequence", "parameters": [previous]}
    result = probe.probe_sequence("fake_sequence", record)
    assert result["parameters"] == [previous]
    assert result["status"] == "probe_complete"
    assert len(calls) == 1  # baseline only; the completed parameter is not regenerated


def test_checkpoint_writes_json_and_markdown_atomically(tmp_path):
    report = probe._new_report(["gre2D_sequence"])
    probe._persist(tmp_path, report)
    json_path = tmp_path / "soft-delay-probe.json"
    markdown_path = tmp_path / "soft-delay-probe.md"
    assert json_path.is_file()
    assert markdown_path.is_file()
    assert 'Run status: `running`' in markdown_path.read_text()
    assert not list(tmp_path.glob("*.tmp"))



def test_integer_parameter_probe_preserves_integer_values(monkeypatch):
    base = FakeSequence([0.006, 0.020])
    calls = []

    def generate(_name, values, _ppp):
        assert type(values["n_dummy"]) is int
        calls.append(values["n_dummy"])
        return [FakeSequence([
            0.006 + values["n_dummy"] * 0.001,
            0.020,
        ])]

    monkeypatch.setattr(probe, "_generate_chain", generate)
    result = probe._probe_parameter(
        "fake",
        {"n_dummy": 0},
        [base],
        [base.libraries()],
        "n_dummy",
        object(),
        lambda _message: None,
        parameter_row={
            "id": "n_dummy",
            "type": "integer",
            "unit": "",
            "min": 0,
            "max": 10,
            "choices": [],
        },
    )

    assert result["status"] == "soft_delay_candidate"
    assert calls == [1, 2]
    assert result["probe_values"] == [0, 1, 2]


def test_parameter_probe_can_move_down_at_upper_bound(monkeypatch):
    base = FakeSequence([0.006, 0.020])
    calls = []

    def generate(_name, values, _ppp):
        calls.append(values["te"])
        return [FakeSequence([0.006 + (0.01 - values["te"]), 0.020])]

    monkeypatch.setattr(probe, "_generate_chain", generate)
    result = probe._probe_parameter(
        "fake",
        {"te": 0.01},
        [base],
        [base.libraries()],
        "te",
        object(),
        lambda _message: None,
        parameter_row={
            "id": "te",
            "type": "number",
            "unit": "s",
            "min": 0.0,
            "max": 0.01,
            "choices": [],
        },
    )

    assert result["status"] == "soft_delay_candidate"
    assert calls[0] < 0.01
    assert calls[1] < calls[0]


def test_probe_sequence_inspects_every_editable_parameter(monkeypatch):
    rows = [
        {"id": "te", "unit": "s", "type": "number", "editable": True,
         "min": 0.001, "max": 0.02, "choices": []},
        {"id": "n_dummy", "unit": "", "type": "integer", "editable": True,
         "min": 0, "max": 10, "choices": []},
        {"id": "enabled", "unit": "", "type": "boolean", "editable": True,
         "min": None, "max": None, "choices": []},
        {"id": "internal", "unit": "", "type": "number", "editable": False,
         "min": None, "max": None, "choices": []},
    ]
    values = {"te": 0.005, "n_dummy": 0, "enabled": True}
    monkeypatch.setattr(probe.native, "provider", lambda: object())
    monkeypatch.setattr(probe.native, "describe", lambda _name: {"parameters": rows})
    monkeypatch.setattr(probe.typed, "select_values", lambda _rows, _overrides: values)

    def generate(_name, parameters, _ppp):
        return [FakeSequence([
            0.006 + parameters["te"],
            0.020 + parameters["n_dummy"] * 0.001,
        ])]

    monkeypatch.setattr(probe, "_generate_chain", generate)
    result = probe.probe_sequence("fake_sequence")

    assert [item["parameter"] for item in result["parameters"]] == [
        "te", "n_dummy", "enabled"
    ]
    assert result["editable_parameter_count"] == 3
    assert result["parameters"][0]["status"] == "soft_delay_candidate"
    assert result["parameters"][1]["status"] == "soft_delay_candidate"
    assert result["parameters"][2]["status"] == "not_numeric"


def test_probe_delta_respects_integer_bounds():
    row = {"type": "integer", "unit": "", "min": 0, "max": 10}
    assert probe._probe_delta(0, row, 20e-6) == 1
    assert probe._probe_delta(10, row, 20e-6) == -1
    assert probe._probe_delta(0, {"type": "integer", "min": 0, "max": 1}, 20e-6) is None
