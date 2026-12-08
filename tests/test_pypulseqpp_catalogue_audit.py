from types import SimpleNamespace

from sequence_backend.catalogue_audit import (
    _analyse_blocks,
    _inventory_signature,
    _parse_seq_file,
)


def _label(name, value, *, setting=True):
    return SimpleNamespace(label=name, value=value, setting=setting)


def _block(**overrides):
    fields = {
        "rf": None,
        "gx": None,
        "gy": None,
        "gz": None,
        "adc": None,
        "label": None,
        "trig": None,
        "rotation": None,
        "rf_shim": None,
        "soft_delay": None,
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


class _FakeSequence:
    def __init__(self, blocks):
        self.block_events = list(blocks)
        self._blocks = blocks
        self.block_durations = {key: 0.01 for key in blocks}

    def get_block(self, block_id):
        return self._blocks[block_id]


def test_label_only_delay_block_is_a_candidate_and_label_types_are_preserved():
    sequence = _FakeSequence({
        1: _block(label=[_label("LIN", 0), _label("SLC", 1, setting=False)]),
        2: _block(soft_delay=object(), label=[_label("REP", 0)]),
        3: _block(rf=object()),
        4: _block(rotation=object()),
    })

    report = _analyse_blocks(sequence)

    assert report["delay_only_candidate_count"] == 1
    assert report["delay_only_candidate_block_ids"] == [1]
    assert report["labelled_delay_candidate_count"] == 1
    assert report["soft_delay_block_ids"] == [2]
    assert report["soft_delay_blocks_with_labels"] == [2]
    assert report["rotation_block_ids"] == [4]
    assert report["label_names"] == {"LIN": 1, "REP": 1, "SLC": 1}
    assert report["label_types"] == {"labelinc": 1, "labelset": 2}


def test_dict_label_container_is_supported():
    sequence = _FakeSequence({
        1: _block(label={"lin": _label("LIN", 4), "par": _label("PAR", 2)}),
    })

    report = _analyse_blocks(sequence)

    assert report["event_block_counts"]["label_events"] == 2
    assert report["label_names"] == {"LIN": 1, "PAR": 1}


def test_inventory_signature_ignores_diagnostic_block_id_samples():
    first = {
        "block_count": 2,
        "event_block_counts": {"label_events": 1},
        "label_names": {"LIN": 1},
        "label_types": {"labelset": 1},
        "delay_only_candidate_count": 1,
        "delay_only_candidate_block_ids": [1],
    }
    second = {**first, "delay_only_candidate_block_ids": [2]}

    assert _inventory_signature(first) == _inventory_signature(second)


def test_parse_seq_file_reads_version_extensions_and_chain_link(tmp_path):
    path = tmp_path / "sequence.seq"
    path.write_text(
        "[VERSION]\nmajor 1\nminor 5\nrevision 1\n"
        "[DEFINITIONS]\nRequiredExtensions ROTATIONS LABELSET\n"
        "NextSequence sequence_prescan.seq\n"
        "[BLOCKS]\n"
        "extension ROTATIONS 1\n"
        "extension LABELSET 2\n",
        encoding="utf-8",
    )

    report = _parse_seq_file(path)

    assert report["pulseq_version"] == "1.5.1"
    assert report["extension_names"] == ["LABELSET", "ROTATIONS"]
    assert report["required_extensions"] == ["LABELSET", "ROTATIONS"]
    assert report["next_sequence"] == "sequence_prescan.seq"
    assert report["size_bytes"] > 0
    assert len(report["sha256"]) == 64
