from types import SimpleNamespace

import pytest

from sequence_backend.registry import ImportRejected, preflight
from sequence_backend.soft_delay import labels_in_block


def native_151_header(version=(1, 5, 1)):
    links = [
        "1 1 1 2",
        "2 2 1 3",
        "3 3 1 4",
        "4 4 1 5",
        "5 5 1 0",
    ]
    return ("[VERSION]\nmajor 1\nminor 5\nrevision " + str(version[2]) + "\n"
            "[DEFINITIONS]\nGradientRasterTime 1e-5\nRadiofrequencyRasterTime 1e-6\n"
            "AdcRasterTime 1e-7\nBlockDurationRaster 1e-5\n"
            "[BLOCKS]\n1 1 0 0 0 0 0 1\n[EXTENSIONS]\n"
            + "\n".join(links) + "\n"
            "extension LABELSET 1\n1 1 1\n"
            "extension LABELINC 2\n1 1 1\n"
            "extension DELAYS 3\n1 0 1 1 TE\n"
            "extension ROTATIONS 4\n1 1 0 0 0 1\n"
            "extension RF_SHIMS 5\n1 1 0\n").encode()


def test_native_151_extensions_are_opt_in_and_supported():
    data = native_151_header()
    with pytest.raises(ImportRejected, match="not enabled"):
        preflight(data)
    version, _ = preflight(data, allow_pypulseqpp_151=True)
    assert version == (1, 5, 1)


def test_rotation_and_rf_shim_are_not_allowed_in_external_150_profile():
    data = native_151_header(version=(1, 5, 0))
    with pytest.raises(ImportRejected, match="Native extension"):
        preflight(data, allow_pypulseqpp_151=True)


def test_label_extension_list_and_mapping_are_both_readable():
    first = SimpleNamespace(type="labelset", label="LIN", value=3)
    second = SimpleNamespace(type="labelinc", label="REP", value=1)
    assert labels_in_block(SimpleNamespace(label=[first, second])) == [
        ("labelset", "LIN", 3), ("labelinc", "REP", 1)
    ]
    assert labels_in_block(SimpleNamespace(label={1: first, 2: second})) == [
        ("labelset", "LIN", 3), ("labelinc", "REP", 1)
    ]


def test_external_soft_delay_profile_requires_a_label_extension():
    from sequence_backend.soft_delay import template_header

    data = ("[VERSION]\nmajor 1\nminor 5\nrevision 0\n"
            "[DEFINITIONS]\nGradientRasterTime 1e-5\nRadiofrequencyRasterTime 1e-6\n"
            "AdcRasterTime 1e-7\nBlockDurationRaster 1e-5\n"
            "[BLOCKS]\n1 1 0 0 0 0 0 1\n[EXTENSIONS]\n1 2 1 0\n"
            "extension DELAYS 2\n1 0 1 1 TE\n").encode()
    with pytest.raises(ImportRejected, match="No Label Extension"):
        template_header(data)


def test_required_extensions_must_be_declared():
    data = native_151_header().replace(
        b"[DEFINITIONS]\n",
        b"[DEFINITIONS]\nRequiredExtensions UNKNOWN\n",
    )
    with pytest.raises(ImportRejected, match="RequiredExtensions are not declared"):
        preflight(data, allow_pypulseqpp_151=True)
