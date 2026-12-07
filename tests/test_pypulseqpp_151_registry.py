"""Explicit, offline inspection of PyPulseqPP's native Pulseq 1.5.1 output."""

import pytest

from sequence_backend.registry import ImportRejected, inspect_file


def test_native_151_uses_pinned_pypulseqpp_reader_only_with_opt_in(tmp_path):
    pytest.importorskip("pypulseqpp")
    from pypulseqpp import sequences

    generated = sequences.gre2D_sequence(
        n_x=32,
        n_y=16,
        n_slices=1,
        n_dummy=0,
        tr=None,
    )
    path = tmp_path / "native_gre.seq"
    written = sequences.write(path, generated, offline=True)
    assert len(written) == 1
    assert "revision 1" in path.read_text(encoding="utf-8")

    # Generic external-Pulseq admission remains strict by default.
    with pytest.raises(ImportRejected, match="not enabled"):
        inspect_file(path)

    report = inspect_file(path, allow_pypulseqpp_151=True)
    assert report["pulseq_format"] == "1.5.1"
    assert report["parser"]["name"] == "pypulseqpp"
    assert report["parser"]["version"] == "0.0.58"
    assert report["format_timing_ok"]
    assert report["timing_error_count"] == 0
    assert report["blocks"] > 0
    assert report["rf_events"] > 0
    assert report["adc_readouts"] > 0
    assert "LIN" in report["observed_label_names"]
    assert report["verification"]["hardware"] == "not_checked"

