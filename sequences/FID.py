import os
from pathlib import Path
import datetime
import math
import numpy as np
from PyQt5 import uic

import matplotlib.pyplot as plt
import pickle

import pypulseq as pp  # type: ignore
import external.seq.adjustments_acq.config as cfg
from external.seq.adjustments_acq.scripts import run_pulseq
from sequences.common.get_trajectory import choose_pe_order
from sequences import PulseqSequence
from sequences.common import make_tse_3D
import common.logger as logger
from common.types import ResultItem
import common.helper as helper
import common.config as config

log = logger.get_logger()


class SequenceFID(PulseqSequence, registry_key=Path(__file__).stem):
    # Sequence parameters
    param_FA: int = 90
    param_ADC_samples: int = 4096
    param_ADC_duration: int = 6400
    param_larmor_frequency_MHz: float = float(cfg.LARMOR_FREQ)

    def __init__(self):
        super().__init__()
        # Read the current scanner configuration when a protocol is created.
        self.param_larmor_frequency_MHz = float(cfg.LARMOR_FREQ)

    @classmethod
    def get_readable_name(self) -> str:
        return "FID"

    @classmethod
    def get_description(self) -> str:
        return "Aquires the FID"

    def setup_ui(self, widget) -> bool:
        seq_path = os.path.dirname(os.path.abspath(__file__))
        uic.loadUi(f"{seq_path}/{self.get_name()}/interface.ui", widget)
        return True

    def get_parameters(self) -> dict:
        return {
            "FA": self.param_FA,
            "ADC_samples": self.param_ADC_samples,
            "ADC_duration": self.param_ADC_duration,
            "Larmor_frequency_MHz": self.param_larmor_frequency_MHz,
        }

    @classmethod
    def get_default_parameters(
        self,
    ) -> dict:
        return {
            "FA": 90,
            "ADC_samples": 4096,
            "ADC_duration": 6400,
            "Larmor_frequency_MHz": float(cfg.LARMOR_FREQ),
        }

    def set_parameters(self, parameters, scan_task) -> bool:
        self.problem_list = []
        try:
            self.param_FA = parameters["FA"]
            self.param_ADC_samples = parameters["ADC_samples"]
            self.param_ADC_duration = parameters["ADC_duration"]
            # Old saved protocols did not contain this field; retain the
            # scanner-configured center frequency when opening them.
            self.param_larmor_frequency_MHz = float(
                parameters.get("Larmor_frequency_MHz", cfg.LARMOR_FREQ)
            )
        except (AttributeError, KeyError, TypeError, ValueError):
            self.problem_list.append("Invalid parameters provided")
            return False
        return self.validate_parameters(scan_task)

    def write_parameters_to_ui(self, widget) -> bool:
        widget.FA_SpinBox.setValue(self.param_FA)
        widget.ADC_samples_SpinBox.setValue(self.param_ADC_samples)
        widget.ADC_duration_SpinBox.setValue(self.param_ADC_duration)
        widget.Larmor_frequency_SpinBox.setValue(self.param_larmor_frequency_MHz)
        return True

    def read_parameters_from_ui(self, widget, scan_task) -> bool:
        self.problem_list = []
        self.param_FA = widget.FA_SpinBox.value()
        self.param_ADC_samples = widget.ADC_samples_SpinBox.value()
        self.param_ADC_duration = widget.ADC_duration_SpinBox.value()
        self.param_larmor_frequency_MHz = widget.Larmor_frequency_SpinBox.value()
        self.validate_parameters(scan_task)
        return self.is_valid()

    def validate_parameters(self, scan_task) -> bool:
        frequency = self.param_larmor_frequency_MHz
        if (isinstance(frequency, bool) or not math.isfinite(float(frequency))
                or not 0 < float(frequency) <= 1000.0):
            self.problem_list.append("Larmor frequency must be finite and within 0-1000 MHz")
        return self.is_valid()

    def calculate_sequence(self, scan_task) -> bool:
        log.info("Calculating sequence " + self.get_name())

        scan_task.processing.recon_mode = "bypass"
        self.seq_file_path = self.get_working_folder() + "/seq/acq0.seq"

        if not self.generate_pulseq():
            log.error("Unable to calculate sequence " + self.get_name())
            return False

        log.info("Done calculating sequence " + self.get_name())
        return True

    def run_sequence(self, scan_task) -> bool:
        log.info("Running sequence " + self.get_name())
        if not self.validate_parameters(scan_task):
            log.error("Invalid FID parameters: %s", self.problem_list)
            return False

        rxd, rx_t = run_pulseq(
            seq_file=self.seq_file_path,
            rf_center=self.param_larmor_frequency_MHz,
            tx_t=1,
            grad_t=10,
            tx_warmup=100,
            shim_x=0.0,
            shim_y=0.0,
            shim_z=0.0,
            grad_cal=False,
            save_np=True,
            save_mat=False,
            save_msgs=False,
            gui_test=False,
            case_path=self.get_working_folder(),
            raw_filename="raw",
            hardware_simulation=config.get_config().is_hardware_simulation(),
        )

        log.info("Plotting results...")
        plt.clf()
        plt.title("ADC Signal")
        plt.grid(True, color="#333")
        plt.plot(np.abs(rxd))

        file = open(self.get_working_folder() + "/other/fid.plot", "wb")
        fig = plt.gcf()
        pickle.dump(fig, file)
        file.close()

        result = ResultItem()
        result.name = "ADC"
        result.description = "Recorded ADC signal"
        result.type = "plot"
        result.primary = True
        result.autoload_viewer = 1
        result.file_path = "other/fid.plot"
        scan_task.results.append(result)

        log.info("Done running sequence " + self.get_name())
        return True

    def generate_pulseq(self) -> bool:
        output_file = self.seq_file_path
        try:
            larmor_frequency_mhz = float(self.param_larmor_frequency_MHz)
        except (TypeError, ValueError):
            log.error("Invalid FID Larmor frequency")
            return False
        if not math.isfinite(larmor_frequency_mhz) or not 0 < larmor_frequency_mhz <= 1000.0:
            log.error("FID Larmor frequency must be finite and within 0-1000 MHz")
            return False

        alpha1 = self.param_FA
        alpha1_duration = 200e-6

        adc_num_samples = self.param_ADC_samples
        requested_adc_duration = self.param_ADC_duration / 1e6  # us to s

        # ======
        # INITIATE SEQUENCE
        # ======

        # ======
        # SET SYSTEM CONFIG TODO --> ?
        # ======
        system = pp.Opts(
            max_grad=100,
            grad_unit="mT/m",
            max_slew=4000,
            slew_unit="T/m/s",
            rf_ringdown_time=20e-6,
            rf_dead_time=100e-6,
            rf_raster_time=1e-6,
            adc_dead_time=20e-6,
            adc_raster_time=100e-9,
            block_duration_raster=100e-9,
        )
        seq = pp.Sequence(system=system)

        try:
            adc_dwell = quantize_adc_dwell(
                requested_adc_duration, adc_num_samples, system.adc_raster_time
            )
        except ValueError as exc:
            log.error("Invalid FID ADC timing: %s", exc)
            return False
        actual_adc_duration = adc_num_samples * adc_dwell

        # ======
        # CREATE EVENTS
        # ======

        rf1 = pp.make_block_pulse(
            flip_angle=alpha1 * math.pi / 180,
            duration=alpha1_duration,
            delay=0e-6,
            system=system,
            use="excitation",
        )

        adc = pp.make_adc(
            num_samples=adc_num_samples, dwell=adc_dwell, delay=0, system=system
        )
        adc.delay = align_adc_delay_to_block_raster(
            adc.delay,
            adc_num_samples,
            adc.dwell,
            adc.dead_time,
            system.block_duration_raster,
            system.adc_raster_time,
        )
        actual_adc_block_duration = adc.delay + adc_num_samples * adc.dwell + adc.dead_time

        # ======
        # CONSTRUCT SEQUENCE
        # ======

        # Loop over phase encodes and define sequence blocks
        seq.add_block(rf1)
        seq.add_block(pp.make_delay(150e-6))
        seq.add_block(adc)

        seq.set_definition("ADC_DURATION_REQUESTED_US", float(self.param_ADC_duration))
        seq.set_definition("ADC_DURATION_ACTUAL_US", float(actual_adc_duration * 1e6))
        seq.set_definition("ADC_DWELL_S", float(adc_dwell))
        seq.set_definition("ADC_BLOCK_DURATION_ACTUAL_US", float(actual_adc_block_duration * 1e6))
        # Pulseq does not standardize the scanner's absolute carrier frequency.
        # Preserve it as an explicit MRI4ALL definition for Koma and imported
        # execution metadata; the original MaRCoS client receives the same MHz
        # value through run_pulseq(rf_center=...).
        seq.set_definition("LARMOR_FREQUENCY_MHZ", larmor_frequency_mhz)

        if not math.isclose(requested_adc_duration, actual_adc_duration,
                            rel_tol=0.0, abs_tol=1e-12):
            log.warning(
                "FID ADC duration quantized to Pulseq ADC raster: requested %.6f us, actual %.6f us",
                requested_adc_duration * 1e6, actual_adc_duration * 1e6,
            )

        ok, error_report = seq.check_timing()
        if not ok:
            log.error("FID Pulseq timing check failed; refusing to write an invalid sequence")
            for error in error_report:
                log.error("Pulseq timing error: %s", error)
            return False

        try:
            seq.write(output_file)
            log.debug("Seq file stored")
        except Exception as exc:
            log.error("Could not write sequence file: %s", exc)
            return False

        return True


def quantize_adc_dwell(requested_duration_s: float, num_samples: int,
                       adc_raster_time_s: float) -> float:
    """Quantize FID ADC dwell to the Pulseq ADC raster, reporting actual duration separately."""
    if isinstance(num_samples, bool) or int(num_samples) != num_samples or num_samples <= 0:
        raise ValueError("ADC sample count must be a positive integer")
    if not math.isfinite(float(requested_duration_s)) or requested_duration_s <= 0:
        raise ValueError("Requested ADC duration must be finite and positive")
    if not math.isfinite(float(adc_raster_time_s)) or adc_raster_time_s <= 0:
        raise ValueError("ADC raster time must be finite and positive")
    requested_dwell = float(requested_duration_s) / int(num_samples)
    ticks = int(math.floor(requested_dwell / float(adc_raster_time_s) + 0.5))
    if ticks < 1:
        raise ValueError("Requested ADC dwell is shorter than half an ADC raster")
    return ticks * float(adc_raster_time_s)



def align_adc_delay_to_block_raster(adc_delay_s: float, num_samples: int,
                                    adc_dwell_s: float, adc_dead_time_s: float,
                                    block_raster_time_s: float,
                                    adc_raster_time_s: float) -> float:
    """Increase ADC delay so the complete ADC block ends on the Pulseq block raster.

    Pulseq block duration includes ADC delay, all ADC samples, and ADC dead time.
    The added delay is quantized to the ADC raster; the event waveform and dwell
    remain unchanged.
    """
    if isinstance(num_samples, bool) or int(num_samples) != num_samples or num_samples <= 0:
        raise ValueError("ADC sample count must be a positive integer")
    values = (adc_delay_s, adc_dwell_s, adc_dead_time_s,
              block_raster_time_s, adc_raster_time_s)
    if not all(math.isfinite(float(value)) for value in values):
        raise ValueError("ADC block timing values must be finite")
    delay, dwell, dead_time, block_raster, adc_raster = map(float, values)
    if delay < 0 or dead_time < 0 or dwell <= 0:
        raise ValueError("ADC delay/dead time must be non-negative and dwell positive")
    if block_raster <= 0 or adc_raster <= 0:
        raise ValueError("Pulseq block and ADC rasters must be positive")

    tolerance = max(1e-15, adc_raster * 1e-7)
    for value, name in ((delay, "ADC delay"), (dwell, "ADC dwell"),
                        (dead_time, "ADC dead time")):
        ticks = value / adc_raster
        if not math.isclose(ticks, round(ticks), rel_tol=0.0, abs_tol=1e-7):
            raise ValueError(f"{name} is not aligned to the ADC raster")

    base_duration = delay + int(num_samples) * dwell + dead_time
    first_block_tick = max(1, math.ceil(base_duration / block_raster - 1e-12))
    search_ticks = int(math.ceil(block_raster / adc_raster)) + 2
    for extra in range(search_ticks):
        target_duration = (first_block_tick + extra) * block_raster
        padding = target_duration - base_duration
        if padding < -tolerance:
            continue
        padding_ticks = int(round(max(0.0, padding) / adc_raster))
        candidate_delay = delay + padding_ticks * adc_raster
        candidate_duration = candidate_delay + int(num_samples) * dwell + dead_time
        if math.isclose(candidate_duration, target_duration,
                        rel_tol=0.0, abs_tol=tolerance):
            return candidate_delay
    raise ValueError("ADC and block rasters cannot be aligned by increasing ADC delay")
