import pytest
import pypulseq as pp

from sequence_backend.registry import RASTERS, preflight
from sequences.FID import SequenceFID, quantize_adc_dwell, align_adc_delay_to_block_raster


def test_fid_default_adc_dwell_is_quantized_to_pulseq_raster():
    dwell = quantize_adc_dwell(6400e-6, 4096, 100e-9)

    assert dwell == pytest.approx(1.6e-6)
    assert 4096 * dwell == pytest.approx(6553.6e-6)
    assert dwell / 100e-9 == pytest.approx(16)



def test_fid_adc_block_delay_aligns_full_block_to_block_raster():
    dwell = quantize_adc_dwell(6400e-6, 4096, 100e-9)
    delay = align_adc_delay_to_block_raster(
        20e-6, 4096, dwell, 20e-6, 10e-6, 100e-9
    )

    assert delay == pytest.approx(26.4e-6)
    block_duration = delay + 4096 * dwell + 20e-6
    assert block_duration == pytest.approx(6600e-6)
    assert block_duration / 10e-6 == pytest.approx(660)


def test_fid_adc_dwell_rejects_invalid_timing_inputs():
    with pytest.raises(ValueError, match='sample count'):
        quantize_adc_dwell(1e-3, 0, 100e-9)
    with pytest.raises(ValueError, match='duration'):
        quantize_adc_dwell(0, 128, 100e-9)
    with pytest.raises(ValueError, match='raster'):
        quantize_adc_dwell(1e-3, 128, 0)
    with pytest.raises(ValueError, match='shorter than half'):
        quantize_adc_dwell(1e-9, 128, 100e-9)



def test_fid_adc_block_delay_rejects_unaligned_adc_timing():
    with pytest.raises(ValueError, match='not aligned to the ADC raster'):
        align_adc_delay_to_block_raster(20e-6, 1, 1.35e-6, 20e-6, 10e-6, 100e-9)


def test_fid_generator_exports_timing_valid_sequence(tmp_path):
    output = tmp_path / "fid.seq"
    fid = SequenceFID()
    fid.seq_file_path = str(output)

    assert fid.generate_pulseq() is True
    assert output.is_file()

    # The Pulseq file carries BlockDurationRaster in [DEFINITIONS]. The
    # reader must be initialized with the declared file rasters, just like
    # sequence_backend.registry.inspect_bytes does in production.
    data = output.read_bytes()
    version, rasters = preflight(data)
    assert version == (1, 5, 0)
    assert rasters["BlockDurationRaster"] == pytest.approx(100e-9)
    system = pp.Opts(
        **{RASTERS[key]: value for key, value in rasters.items()},
        rf_dead_time=0,
        rf_ringdown_time=0,
        adc_dead_time=0,
    )
    parsed = pp.Sequence(system=system)
    parsed.read(str(output), detect_rf_use=False, remove_duplicates=False)
    ok, errors = parsed.check_timing()
    assert ok, errors

    assert float(parsed.definitions["BlockDurationRaster"]) == pytest.approx(100e-9)
    assert float(parsed.definitions["LARMOR_FREQUENCY_MHZ"]) == pytest.approx(
        fid.param_larmor_frequency_MHz)
    adc_blocks = [
        block_id for block_id in parsed.block_events
        if parsed.get_block(block_id).adc is not None
    ]
    assert len(adc_blocks) == 1
    adc = parsed.get_block(adc_blocks[0]).adc
    assert adc.delay == pytest.approx(20e-6)
    assert adc.dwell == pytest.approx(1.6e-6)



def test_fid_larmor_frequency_is_editable_and_backward_compatible():
    from external.seq.adjustments_acq import config as scanner_config

    fid = SequenceFID()
    defaults = fid.get_default_parameters()
    assert defaults["Larmor_frequency_MHz"] == pytest.approx(scanner_config.LARMOR_FREQ)

    values = dict(defaults, Larmor_frequency_MHz=21.3)
    assert fid.set_parameters(values, None) is True
    assert fid.get_parameters()["Larmor_frequency_MHz"] == pytest.approx(21.3)

    legacy_values = {key: value for key, value in defaults.items()
                     if key != "Larmor_frequency_MHz"}
    assert fid.set_parameters(legacy_values, None) is True
    assert fid.get_parameters()["Larmor_frequency_MHz"] == pytest.approx(scanner_config.LARMOR_FREQ)


def test_fid_rejects_nonpositive_larmor_frequency():
    fid = SequenceFID()
    values = dict(fid.get_default_parameters(), Larmor_frequency_MHz=0.0)
    assert fid.set_parameters(values, None) is False
    assert any("Larmor frequency" in item for item in fid.get_problems())



def test_fid_generator_records_user_selected_larmor_frequency(tmp_path):
    output = tmp_path / "fid-selected-frequency.seq"
    fid = SequenceFID()
    fid.param_larmor_frequency_MHz = 21.3
    fid.seq_file_path = str(output)

    assert fid.generate_pulseq() is True
    data = output.read_bytes()
    _, rasters = preflight(data)
    system = pp.Opts(
        **{RASTERS[key]: value for key, value in rasters.items()},
        rf_dead_time=0,
        rf_ringdown_time=0,
        adc_dead_time=0,
    )
    parsed = pp.Sequence(system=system)
    parsed.read(str(output), detect_rf_use=False, remove_duplicates=False)
    assert float(parsed.definitions["LARMOR_FREQUENCY_MHZ"]) == pytest.approx(21.3)
