"""Pure control-plane tests for the GRE 2D Native Soft Delay POC."""
import gzip
import json
from types import SimpleNamespace

import numpy as np
import pytest

from sequence_backend.native_soft_delay_poc import (
    ImportRejected,
    candidate_profile,
    _definition_scalar,
    assert_physical_library_snapshots_equal,
    event_list,
    inject_soft_delays,
    load_probe_report,
    measure_gre2d,
    materialize_soft_delays,
    verify_soft_delay_blocks,
    write_materialized_sequence,
)


def probe_report():
    mappings = [
        {
            "chain_index": 0,
            "block_id": block_id,
            "factor": 1.0,
            "offset_s": -0.01224,
            "default_duration_s": 0.23776,
            "slope_duration_per_parameter": 1.0,
        }
        for block_id in (6, 12)
    ]
    return {
        "schema_version": 2,
        "provider": "pypulseqpp",
        "provider_version": "0.0.58",
        "run": {"status": "complete"},
        "sequences": [{
            "sequence_name": "gre2D_sequence",
            "status": "probe_complete",
            "chain_members": [{"chain_index": 0, "blocks": 918}],
            "parameters": [{
                "parameter": "tr",
                "default": 0.25,
                "status": "soft_delay_candidate",
                "step_s": 0.0005,
                "probe_values": [0.25, 0.2505, 0.251],
                "mappings": mappings,
            }],
        }],
    }


def test_load_gzipped_probe_report(tmp_path):
    path = tmp_path / "probe.json.gz"
    path.write_bytes(gzip.compress(json.dumps(probe_report()).encode("utf-8")))
    report, digest = load_probe_report(path)
    assert report["run"]["status"] == "complete"
    assert len(digest) == 64


def test_candidate_profile_reads_consistent_mapping():
    profile = candidate_profile(probe_report(), "gre2D_sequence")
    assert profile["default_tr_s"] == pytest.approx(0.25)
    assert profile["target_tr_s"] == pytest.approx(0.251)
    assert profile["factor"] == pytest.approx(1.0)
    assert profile["offset_s"] == pytest.approx(-0.01224)
    assert profile["block_ids"] == [6, 12]


def test_candidate_profile_rejects_out_of_neighbourhood_target():
    with pytest.raises(ImportRejected, match="inside the R4-tested"):
        candidate_profile(probe_report(), "gre2D_sequence", 0.26)


def test_candidate_profile_rejects_inconsistent_block_mappings():
    report = probe_report()
    report["sequences"][0]["parameters"][0]["mappings"][1]["offset_s"] = -0.01
    with pytest.raises(ImportRejected, match="consistent TR mapping"):
        candidate_profile(report, "gre2D_sequence")


def test_event_list_accepts_mapping_list_and_none():
    one = SimpleNamespace(type="labelset", label="LIN", value=4)
    two = SimpleNamespace(type="labelinc", label="REP", value=1)
    assert event_list(None) == []
    assert event_list([one, two]) == [one, two]
    assert event_list({"a": one, "b": two}) == [one, two]


class FakeNativeSequence:
    def __init__(self, owner):
        self.owner = owner
        self.links = {}
        self.link_index = {}
        self.next_link = 1
        self.raw_blocks = {}

    def chain_extension(self, type_id, reference_id, next_id):
        key = (int(type_id), int(reference_id), int(next_id))
        if key in self.link_index:
            return self.link_index[key]
        link_id = self.next_link
        self.next_link += 1
        self.links[link_id] = key
        self.link_index[key] = link_id
        return link_id

    def extension_chain(self, head):
        result = []
        while head:
            type_id, reference_id, next_id = self.links[head]
            result.append((type_id, reference_id))
            head = next_id
        return result

    def set_block(self, block_id, rf, gx, gy, gz, adc, ext, duration):
        self.raw_blocks[block_id] = {
            "rf": int(rf), "gx": int(gx), "gy": int(gy), "gz": int(gz),
            "adc": int(adc), "ext": int(ext),
        }
        self.owner.block_durations[block_id] = float(duration)
        old = self.owner.blocks[block_id]
        labels = []
        soft_delay = None
        for type_id, reference_id in self.extension_chain(ext):
            name = self.owner.get_extension_type_string(type_id)
            if name in {"LABELSET", "LABELINC"}:
                labels.append(self.owner.label_events[reference_id])
            elif name == "DELAYS":
                soft_delay = self.owner.soft_delay_events[reference_id]
        self.owner.blocks[block_id] = SimpleNamespace(
            block_duration=float(duration), label=labels,
            rf=old.rf, gx=old.gx, gy=old.gy, gz=old.gz, adc=old.adc,
            trig=None, trigger=None, rotation=None, rf_shim=None,
            soft_delay=soft_delay,
        )


class FakeSequence:
    def __init__(self, system=None, empty=False):
        self.system = system if system is not None else object()
        self.definitions = {"Name": "fake-gre"}
        self.blocks = {}
        self.block_durations = {}
        self.block_events = {}
        self.label_events = {
            1: SimpleNamespace(type="labelset", label="LIN", value=3)
        }
        self.soft_delay_events = {}
        self.extension_types = {"LABELSET": 1, "LABELINC": 3, "DELAYS": 2}
        self._native = FakeNativeSequence(self)
        if not empty:
            for block_id in range(1, 13):
                labels = ([self.label_events[1]] if block_id in (6, 12) else [])
                duration = 0.23776 if block_id in (6, 12) else 0.01
                self.blocks[block_id] = SimpleNamespace(
                    block_duration=duration, label=labels,
                    rf=None, gx=None, gy=None, gz=None, adc=None,
                    trig=None, trigger=None, rotation=None, rf_shim=None,
                    soft_delay=None,
                )
                self.block_durations[block_id] = duration
                self.block_events[block_id] = None
                physical = (5, 0, 0, 0, 0) if block_id == 1 else (0, 7, 0, 0, 0) if block_id == 2 else (0, 0, 0, 0, 0)
                self._native.raw_blocks[block_id] = {
                    "rf": physical[0], "gx": physical[1], "gy": physical[2],
                    "gz": physical[3], "adc": physical[4], "ext": 0,
                }
                head = 0
                if labels:
                    head = self._native.chain_extension(1, 1, 0)
                raw = self._native.raw_blocks[block_id]
                self._native.set_block(
                    block_id, raw["rf"], raw["gx"], raw["gy"], raw["gz"],
                    raw["adc"], head, duration,
                )

    def get_block(self, block_id):
        return self.blocks[block_id]

    def get_extension_type_string(self, type_id):
        for name, value in self.extension_types.items():
            if value == type_id:
                return name
        raise KeyError(type_id)

    def get_raw_block_content_IDs(self, block_id):
        raw = self._native.raw_blocks[block_id]
        chain = self._native.extension_chain(raw["ext"])
        ext = np.asarray(chain, dtype=np.int32).T if chain else np.empty((2, 0), dtype=np.int32)
        return SimpleNamespace(
            block_duration=self.block_durations[block_id],
            rf=raw["rf"], gx=raw["gx"], gy=raw["gy"], gz=raw["gz"],
            adc=raw["adc"], ext=ext,
        )

    def set_block(self, block_id, *events):
        delay = next((event for event in events if event.type == "delay"), None)
        soft = next((event for event in events if event.type == "soft_delay"), None)
        labels = [event for event in events if event.type in {"labelset", "labelinc"}]
        duration = delay.delay if delay is not None else soft.default_duration
        if soft is not None:
            self.soft_delay_events[1] = soft
        extension_events = [(1 if event.type == "labelset" else 3, 1)
                            for event in labels]
        if soft is not None:
            extension_events.append((2, 1))
        head = 0
        for type_id, reference_id in reversed(extension_events):
            head = self._native.chain_extension(type_id, reference_id, head)
        raw = self._native.raw_blocks[block_id]
        self._native.set_block(
            block_id, raw["rf"], raw["gx"], raw["gy"], raw["gz"],
            raw["adc"], head, duration,
        )

    def get_default_soft_delay_values(self):
        found = {}
        limits = []
        for block_id, block in self.blocks.items():
            delay = block.soft_delay
            if delay is None:
                continue
            found[delay.hint] = (self.block_durations[block_id] - delay.offset) * delay.factor
            if not any(item["hint"] == delay.hint for item in limits):
                limits.append({"hint": delay.hint})
        return found, [], limits


class FakeWriter:
    def __init__(self):
        self.rows = None

    def write_text(self, sequence, create_signature, rows):
        self.rows = list(rows)
        assert create_signature is True
        return b"fake-pulseq-file"


class FakePulseqPP:
    _ext = FakeWriter()

    @staticmethod
    def make_delay(duration):
        return SimpleNamespace(type="delay", delay=float(duration))

    @staticmethod
    def make_soft_delay(hint, **kwargs):
        return SimpleNamespace(type="soft_delay", hint=hint, **kwargs)


def test_injection_and_materialization_preserve_raw_physical_ids_and_labels():
    sequence = FakeSequence()
    profile = candidate_profile(probe_report(), "gre2D_sequence")
    original_labels = inject_soft_delays(sequence, profile, FakePulseqPP)
    assert sequence.get_block(6).soft_delay.hint == "TR"
    assert original_labels[6] == [("labelset", "LIN", 3)]
    original_physical_ids = {
        block_id: tuple(getattr(sequence.get_raw_block_content_IDs(block_id), name)
                        for name in ("rf", "gx", "gy", "gz", "adc"))
        for block_id in sequence.block_events
    }

    fixed = materialize_soft_delays(sequence, profile, FakePulseqPP, original_labels)

    assert fixed is sequence
    assert len(fixed.block_events) == 12
    assert fixed.get_block(6).soft_delay is None
    assert fixed.get_block(6).label[0].label == "LIN"
    assert fixed.block_durations[6] == pytest.approx(0.23776)
    assert fixed.definitions == sequence.definitions
    assert fixed.get_default_soft_delay_values() == ({}, [], [])
    for block_id in fixed.block_events:
        raw = fixed.get_raw_block_content_IDs(block_id)
        assert tuple(getattr(raw, name) for name in ("rf", "gx", "gy", "gz", "adc")) == original_physical_ids[block_id]
        assert all(fixed.get_extension_type_string(int(raw.ext[0, i])) != "DELAYS"
                   for i in range(raw.ext.shape[1]))


def test_materialized_writer_uses_all_rows_to_prune_orphaned_soft_delay_library(tmp_path):
    output = tmp_path / "execution.seq"
    sequence = FakeSequence()
    payload = write_materialized_sequence(sequence, FakePulseqPP, output)

    assert payload == b"fake-pulseq-file"
    assert output.read_bytes() == payload
    assert FakePulseqPP._ext.rows == list(sequence.block_events)


def test_verify_soft_delay_blocks_uses_serialized_block_duration_not_event_default():
    sequence = FakeSequence()
    profile = candidate_profile(probe_report(), "gre2D_sequence")
    original_labels = inject_soft_delays(sequence, profile, FakePulseqPP)

    # The Pulseq DELAYS row does not serialize SoftDelayEvent.default_duration.
    # PyPulseqPP reconstructs that field with its zero default after readback.
    for block_id in profile["block_ids"]:
        sequence.get_block(block_id).soft_delay.default_duration = 0.0

    verify_soft_delay_blocks(sequence, profile, original_labels)


def test_verify_soft_delay_blocks_rejects_changed_default_block_duration():
    sequence = FakeSequence()
    profile = candidate_profile(probe_report(), "gre2D_sequence")
    original_labels = inject_soft_delays(sequence, profile, FakePulseqPP)
    sequence.block_durations[6] += 20e-6

    with pytest.raises(ImportRejected, match="default block duration changed"):
        verify_soft_delay_blocks(sequence, profile, original_labels)


class FakeGre2DSequence:
    """Three RF excitations: one non-acquiring dummy and two acquired shots."""

    def __init__(self):
        excitation = SimpleNamespace(use="excitation")
        adc = SimpleNamespace(num_samples=3)
        self.block_events = {index: None for index in range(1, 7)}
        self._blocks = {
            1: SimpleNamespace(rf=excitation, adc=None),
            2: SimpleNamespace(rf=None, adc=None),
            3: SimpleNamespace(rf=excitation, adc=None),
            4: SimpleNamespace(rf=None, adc=adc),
            5: SimpleNamespace(rf=excitation, adc=None),
            6: SimpleNamespace(rf=None, adc=adc),
        }
        self._k = np.array([
            [-1.0, 0.0, 1.0, -1.0, 0.0, 1.0],
            [ 0.2, 0.2, 0.2, -0.2, -0.2, -0.2],
            [ 0.0, 0.0, 0.0,  0.0,  0.0,  0.0],
        ])
        self._exc = np.array([0.0, 0.1, 0.2])
        self._adc_times = np.array([0.105, 0.106, 0.107,
                                    0.205, 0.206, 0.207])

    def get_block(self, index):
        return self._blocks[index]

    def calculate_kspace(self):
        return self._k, np.empty((3, 0)), self._exc, np.array([]), self._adc_times


def test_measure_gre2d_pairs_readouts_after_non_acquiring_dummy_excitations():
    timing, physics = measure_gre2d(FakeGre2DSequence())
    assert timing == pytest.approx({"TE": 0.006, "TR": 0.1})
    assert physics[1] == pytest.approx([0.1, 0.2])
    assert physics[2] == pytest.approx([0.0, 0.1, 0.2])


def test_measure_gre2d_rejects_nonuniform_excitation_tr():
    sequence = FakeGre2DSequence()
    sequence._exc = np.array([0.0, 0.1, 0.205])
    sequence._adc_times = np.array([0.105, 0.106, 0.107,
                                    0.210, 0.211, 0.212])
    with pytest.raises(ImportRejected, match="TR is nonuniform"):
        measure_gre2d(sequence)


class FakeLibrarySnapshot:
    def __init__(self, *, block_duration=0.23776, label_extension_id=1,
                 physical_changed=False):
        self.blocks = np.array([[0, 1, 0, 0, 0, 1],
                                [0, 0, 0, 0, 0, 2]], dtype=np.int32)
        if physical_changed:
            self.blocks[0, 1] = 2
        self.block_durations = np.array([block_duration, block_duration])
        self.extension_types = {"LABELSET": label_extension_id}
        self.soft_delay_hints = ()


def test_roundtrip_comparison_allows_only_added_soft_delay_extension(monkeypatch):
    import sequence_backend.native_soft_delay_probe as probe

    monkeypatch.setattr(
        probe,
        "_library_differences",
        lambda _left, _right: [
            "blocks", "extensions", "soft_delays", "extension_types",
            "soft_delay_hints",
        ],
    )
    baseline = FakeLibrarySnapshot()
    injected = FakeLibrarySnapshot()
    injected.extension_types = {"LABELSET": 1, "DELAYS": 2}
    injected.soft_delay_hints = ("TR",)
    assert_physical_library_snapshots_equal(
        baseline, injected, "baseline versus injected round-trip"
    )


def test_roundtrip_comparison_rejects_physical_block_id_changes(monkeypatch):
    import sequence_backend.native_soft_delay_probe as probe

    monkeypatch.setattr(probe, "_library_differences", lambda _left, _right: ["blocks"])
    baseline = FakeLibrarySnapshot()
    changed = FakeLibrarySnapshot(physical_changed=True)
    with pytest.raises(ImportRejected, match="RF/gradient/ADC block IDs values changed"):
        assert_physical_library_snapshots_equal(baseline, changed, "physical change")


def test_roundtrip_comparison_rejects_non_soft_delay_extension_changes(monkeypatch):
    import sequence_backend.native_soft_delay_probe as probe

    monkeypatch.setattr(probe, "_library_differences", lambda _left, _right: ["extensions"])
    baseline = FakeLibrarySnapshot()
    changed = FakeLibrarySnapshot(label_extension_id=9)
    changed.extension_types = {"LABELSET": 9, "DELAYS": 2}
    with pytest.raises(ImportRejected, match="non-Soft-Delay extension types changed"):
        assert_physical_library_snapshots_equal(baseline, changed, "label extension change")


@pytest.mark.parametrize("value", [0.251, [0.251], (0.251,), np.array([0.251])])
def test_definition_scalar_accepts_scalar_and_singleton_numeric_values(value):
    assert _definition_scalar({"TR": value}, "TR") == pytest.approx(0.251)


def test_definition_scalar_rejects_multi_value_definition():
    with pytest.raises(ImportRejected, match="exactly one numeric value"):
        _definition_scalar({"TR": [0.251, 0.252]}, "TR")


def test_definition_scalar_rejects_missing_or_nonfinite_definition():
    with pytest.raises(ImportRejected, match="Missing numeric definition"):
        _definition_scalar({}, "TR")
    with pytest.raises(ImportRejected, match="must be finite"):
        _definition_scalar({"TR": [float("nan")]}, "TR")
