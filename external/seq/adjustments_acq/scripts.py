#!/usr/bin/env python3
#
# Run a pulseq file
# Code by Lincoln Craven-Brightman
#

import sys
import os
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import scipy.io as sio
import scipy.signal as sig
from operator import itemgetter

import external.seq.adjustments_acq.config as cfg  # pylint: disable=import-error
import external.marcos_client.experiment as ex  # pylint: disable=import-error
from external.flocra_pulseq.interpreter import (
    PSInterpreter,
)  # pylint: disable=import-error

import common.helper as helper
from common.constants import *
import common.logger as logger

log = logger.get_logger()

from common.ipc import Communicator

# Sender-only: this module sends acquisition data through the ACQ
# pipe end but does NOT own the lifecycle of the inbound acq_pipe
# FIFO. The legitimate owner is services/acq/main.py. Importing this
# module must not create or unlink the service's inbound FIFO.
ipc_comm = Communicator(Communicator.ACQ, owns_input_fifo=False)


def run_pulseq(
    seq_file,
    rf_center=None,
    rf_max=None,
    gx_max=None,
    gy_max=None,
    gz_max=None,
    tx_t=1,
    grad_t=10,
    tx_warmup=100,
    shim_x=None,
    shim_y=None,
    shim_z=None,
    grad_cal=False,
    save_np=False,
    save_mat=False,
    save_msgs=False,
    expt=None,
    plot_instructions=False,
    gui_test=False,
    case_path="/tmp",
    raw_filename="",
    expected_duration_sec=-1,
    hardware_simulation=False,
    sim_context=None,
):
    """
    Interpret pulseq .seq file through flocra_pulseq

    Args:
        seq_file (string): Pulseq file in mgh.config SEQ file directory
        rf_center (float): [MHz] Center for frequency (larmor)
        rf_max (float): [Hz] Maximum system RF value for instruction scaling
        g[x, y, z]_max (float): [Hz/m] Maximum system gradient values for x, y, z for instruction scaling
        tx_t (float): [us] Raster period for transmit
        grad_t (float): [us] Raster period for gradients
        tx_warmup (float): [us] Warmup time for transmit gate, used to check pulseq file
        shim_x, shim_y, shim_z (float): Shim value, defaults to config SHIM_ values, must be less than 1 magnitude
        grad_cal (bool): Default False, run GPA_FHDO gradient calibration
        save_np (bool): Default False, save data in .npy format in mgh.config DATA directory
        save_mat (bool): Default False, save data in .mat format in mgh.config DATA directory
        save_msgs (bool): Default False, save log messages in .txt format in mgh.config DATA directory
        expt (flocra_pulseq.interpreter): Default None, pass in existing experiment to continue an object
        plot_instructions (bool): Default None, plot instructions for debugging
        gui_test (bool): Default False, load dummy data for gui testing
        sim_context: Default None. Optional typed geometry-aware simulation
            context (common.simulation). When provided (in hardware
            simulation mode), raw data is synthesized from the fixed
            scanner-space phantom instead of the legacy orientation-specific
            phantoms. None preserves the legacy behavior exactly.

    Returns:
        numpy.ndarray: Rx data array
        float: (us) Rx period
    """
    if rf_center is None:
        rf_center = cfg.LARMOR_FREQ
    if rf_max is None:
        rf_max = cfg.RF_MAX
    if gx_max is None:
        gx_max = cfg.GX_MAX
    if gy_max is None:
        gy_max = cfg.GY_MAX
    if gz_max is None:
        gz_max = cfg.GZ_MAX

    if shim_x is None:
        shim_x = cfg.SHIM_X
    if shim_y is None:
        shim_y = cfg.SHIM_Y
    if shim_z is None:
        shim_z = cfg.SHIM_Z

    log.info(f"Pulseq scan with Larmor {rf_center}")

    log.debug("Running flocra_pulseq using following parameters:")
    log.debug(f"rf_center={rf_center}")
    log.debug(f"rf_max={rf_max}")
    log.debug(f"gx_max={gx_max}")
    log.debug(f"gy_max={gy_max}")
    log.debug(f"gz_max={gz_max}")
    log.debug(f"shim_x={shim_x}")
    log.debug(f"shim_y={shim_y}")
    log.debug(f"shim_z={shim_z}")

    print(f"case path = {case_path}")

    # Convert .seq file to machine dict
    psi = PSInterpreter(
        rf_center=rf_center * 1e6,
        tx_warmup=tx_warmup,
        rf_amp_max=rf_max,
        tx_t=tx_t,
        grad_t=grad_t,
        gx_max=gx_max,
        gy_max=gy_max,
        gz_max=gz_max,
        log_file=case_path + "/flocra",
    )
    instructions, param_dict = psi.interpret(seq_file)

    # Shim
    log.debug("Running shim function...")
    instructions = shim(instructions, (shim_x, shim_y, shim_z))

    # temp = instructions
    # instructions = {
    #     "tx0": temp["tx0"],
    #     "tx1": temp["tx0"],  # DBG: Running the TX0 also on TX1 for testing purpose
    #     "grad_vx": temp["grad_vx"],
    #     "grad_vy": temp["grad_vy"],
    #     "grad_vz": temp["grad_vz"],
    #     "grad_vz2": temp["grad_vz2"],
    #     "rx0_en": temp["rx0_en"],
    #     "tx_gate": temp["tx_gate"],
    # }
    # print(instructions)

    if plot_instructions:
        plt.clf()
        _, axs = plt.subplots(3, 1, sharex="col", constrained_layout=True)
        for key in ["tx0"]:
            axs[0].step(
                instructions[key][0], abs(instructions[key][1]), where="post", label=key
            )
        for key in ["rx0_en"]:
            axs[1].step(
                instructions[key][0], instructions[key][1], where="post", label=key
            )
        for key in ["grad_vx", "grad_vy", "grad_vz", "grad_vz2"]:
            axs[2].step(
                instructions[key][0], instructions[key][1], where="post", label=key
            )
        for ax in axs:
            ax.legend()
            ax.grid(True, color="#333")

    if hardware_simulation:
        log.info("Hardware simulation set. Generating synthetic MRI data.")

        # ---------------------------------------------------------
        # Common information
        # ---------------------------------------------------------

        seq_name = Path(seq_file).stem
        seq_name_lower = seq_name.lower()

        rawdata_folder = Path(case_path) / mri4all_taskdata.RAWDATA

        pe_order_file = (
            rawdata_folder
            / mri4all_scanfiles.PE_ORDER
        )

        adc_phase_file = (
            rawdata_folder
            / mri4all_scanfiles.ADC_PHASE
        )

        # =========================================================
        # 0. GEOMETRY-AWARE SIMULATION (Phase A)
        # =========================================================
        # When the calling sequence passes an explicit typed
        # simulation context, synthesize raw data from the fixed
        # scanner-space phantom (common/simulation). Simulation
        # logic lives in that pure numerical boundary, not here;
        # this block is only a dispatch. Callers without a context
        # keep using the legacy branches below unchanged (e.g.
        # TSE3D/bssfp/FID simulations).
        # =========================================================

        if sim_context is not None:
            from common.simulation import (
                GRE3DSimulationContext,
                Localizer2DSimulationContext,
                synthesize_gre3d_raw,
                synthesize_localizer_kspace,
            )

            if isinstance(
                sim_context, GRE3DSimulationContext
            ):
                if not (
                    pe_order_file.exists()
                    and adc_phase_file.exists()
                ):
                    raise RuntimeError(
                        "GRE3D simulation context requires "
                        "pe_order.npy and adc_phase.npy "
                        "written by calculate_sequence"
                    )

                order = np.load(pe_order_file)
                adc_phases = np.load(adc_phase_file)

                log.info(
                    "Geometry-aware GRE3D simulation: "
                    "sampling fixed scanner-space phantom"
                )

                rxd = synthesize_gre3d_raw(
                    sim_context, order, adc_phases
                )

            elif isinstance(
                sim_context, Localizer2DSimulationContext
            ):
                log.info(
                    "Geometry-aware Localizer simulation: "
                    f"{sim_context.orientation} projection of "
                    "the fixed scanner-space phantom"
                )

                rxd = synthesize_localizer_kspace(
                    sim_context
                )

            else:
                raise TypeError(
                    "run_pulseq: unsupported sim_context "
                    f"type {type(sim_context)}"
                )

        # =========================================================
        # 1. 2D LOCALIZER SIMULATION (legacy, filename sniffing)
        # =========================================================
        #
        # localizer creates files such as:
        #
        # localizer_0_Axial.seq
        # localizer_1_Coronal.seq
        # localizer_2_Sagittal.seq
        #
        # These sequences do NOT generate pe_order.npy, therefore
        # we detect them by their sequence filename.
        # =========================================================

        elif "localizer" in seq_name_lower:

            log.info(
                f"Detected 2D localizer sequence: {seq_name}"
            )

            # Total number of ADC samples reported by Pulseq.
            #
            # For current SE localizer:
            #
            # Base Resolution = 96
            #
            # 96 phase encoding lines
            # x
            # 96 readout samples
            #
            # = 9216 samples
            #
            n_samples = int(param_dict["readout_number"])

            # Current localizer uses a square acquisition matrix.
            n = int(np.sqrt(n_samples))

            if n * n != n_samples:
                raise RuntimeError(
                    "Localizer simulation expected a square "
                    f"2D acquisition, but got {n_samples} samples"
                )

            log.info(
                f"Localizer simulation matrix: {n} x {n}"
            )

            # -----------------------------------------------------
            # Determine which localizer group is currently running
            # -----------------------------------------------------

            if "axial" in seq_name_lower:
                orientation = "Axial"

            elif "coronal" in seq_name_lower:
                orientation = "Coronal"

            elif "sagittal" in seq_name_lower:
                orientation = "Sagittal"

            else:
                orientation = "Unknown"

            log.info(
                f"Generating synthetic {orientation} localizer"
            )

            # -----------------------------------------------------
            # Create image coordinates
            # -----------------------------------------------------

            x = np.linspace(-1.0, 1.0, n)
            y = np.linspace(-1.0, 1.0, n)

            xx, yy = np.meshgrid(
                x,
                y,
                indexing="xy",
            )

            phantom = np.zeros(
                (n, n),
                dtype=np.float64,
            )

            # -----------------------------------------------------
            # Give each orientation a different shape.
            #
            # This is only for Hardware Simulation.
            # It makes it obvious in the UI that Viewer 1/2/3
            # contain three different localizer groups.
            # -----------------------------------------------------

            if orientation == "Axial":

                # Wider body shape
                body = (
                    (xx / 0.72) ** 2
                    + (yy / 0.52) ** 2
                ) <= 1.0

                phantom[body] = 1.0

                # Bright asymmetric feature
                feature_1 = (
                    ((xx - 0.22) / 0.13) ** 2
                    + ((yy + 0.12) / 0.16) ** 2
                ) <= 1.0

                phantom[feature_1] = 2.0

                # Darker feature
                feature_2 = (
                    ((xx + 0.25) / 0.12) ** 2
                    + ((yy - 0.10) / 0.13) ** 2
                ) <= 1.0

                phantom[feature_2] = 0.4

            elif orientation == "Coronal":

                # Taller body shape
                body = (
                    (xx / 0.48) ** 2
                    + (yy / 0.82) ** 2
                ) <= 1.0

                phantom[body] = 1.0

                feature_1 = (
                    ((xx - 0.15) / 0.12) ** 2
                    + ((yy + 0.30) / 0.15) ** 2
                ) <= 1.0

                phantom[feature_1] = 2.0

                feature_2 = (
                    ((xx + 0.18) / 0.10) ** 2
                    + ((yy - 0.25) / 0.18) ** 2
                ) <= 1.0

                phantom[feature_2] = 0.4

            elif orientation == "Sagittal":

                # Narrower side-view shape
                body = (
                    (xx / 0.38) ** 2
                    + (yy / 0.82) ** 2
                ) <= 1.0

                phantom[body] = 1.0

                feature_1 = (
                    ((xx - 0.10) / 0.11) ** 2
                    + ((yy + 0.32) / 0.16) ** 2
                ) <= 1.0

                phantom[feature_1] = 2.0

                feature_2 = (
                    ((xx + 0.12) / 0.08) ** 2
                    + ((yy - 0.22) / 0.20) ** 2
                ) <= 1.0

                phantom[feature_2] = 0.4

            else:

                # Fallback phantom
                body = (
                    (xx / 0.60) ** 2
                    + (yy / 0.60) ** 2
                ) <= 1.0

                phantom[body] = 1.0

            # -----------------------------------------------------
            # Convert image -> synthetic k-space
            #
            # IMPORTANT:
            #
            # run_pulseq() should return ADC/k-space data,
            # NOT an already reconstructed image.
            #
            # Later reconstruction will FFT this back into phantom.
            # -----------------------------------------------------

            kspace = np.fft.ifftshift(
                np.fft.ifft2(
                    np.fft.ifftshift(
                        phantom
                    )
                )
            )

            # Hardware returns ADC samples as one continuous
            # 1-dimensional vector.
            rxd = kspace.reshape(-1)

            log.info(
                f"Generated synthetic {orientation} "
                f"2D k-space: {len(rxd)} samples"
            )

        # =========================================================
        # 2. EXISTING 3D SIMULATION
        # =========================================================
        #
        # Keep the simulation that we previously added for TSE3D.
        # TSE3D creates both pe_order.npy and adc_phase.npy.
        # =========================================================

        elif (
            pe_order_file.exists()
            and adc_phase_file.exists()
        ):

            log.info(
                "Detected PE order. "
                "Generating synthetic 3D phantom."
            )

            order = np.load(pe_order_file)
            adc_phases = np.load(adc_phase_file)

            n_lines = len(order)

            if n_lines == 0:
                raise RuntimeError(
                    "Simulation failed: PE order is empty"
                )

            if len(adc_phases) > 0:
                n_read = int(
                    param_dict["readout_number"]
                    / len(adc_phases)
                )
            else:
                raise RuntimeError(
                    "Simulation failed: "
                    "ADC phase array is empty"
                )

            n_pe = len(
                np.unique(order[:, 0])
            )

            n_slc = len(
                np.unique(order[:, 1])
            )

            log.info(
                f"Simulation dimensions: "
                f"read={n_read}, "
                f"pe={n_pe}, "
                f"slices={n_slc}, "
                f"lines={n_lines}"
            )

            x = np.linspace(
                -1.0,
                1.0,
                n_read,
            )[:, None, None]

            y = np.linspace(
                -1.0,
                1.0,
                n_pe,
            )[None, :, None]

            z = np.linspace(
                -1.0,
                1.0,
                n_slc,
            )[None, None, :]

            phantom = np.zeros(
                (n_read, n_pe, n_slc),
                dtype=np.float64,
            )

            main_object = (
                (x / 0.38) ** 2
                + (y / 0.62) ** 2
                + (z / 0.75) ** 2
            ) <= 1.0

            phantom[main_object] = 1.0

            object_2 = (
                ((x + 0.16) / 0.11) ** 2
                + ((y - 0.20) / 0.16) ** 2
                + ((z + 0.10) / 0.25) ** 2
            ) <= 1.0

            phantom[object_2] = 2.0

            object_3 = (
                ((x - 0.18) / 0.08) ** 2
                + ((y + 0.22) / 0.12) ** 2
                + ((z - 0.18) / 0.18) ** 2
            ) <= 1.0

            phantom[object_3] = 0.5

            kspace = np.fft.ifftshift(
                np.fft.ifftn(
                    np.fft.ifftshift(
                        phantom
                    )
                )
            )

            raw = np.zeros(
                (n_lines, n_read),
                dtype=np.complex128,
            )

            center_pe = (
                n_pe
                - int(n_pe / 2)
            )

            center_slc = (
                n_slc
                - int(n_slc / 2)
            )

            for counter, line in enumerate(order):

                pe_index = (
                    center_pe
                    - int(line[0])
                ) % n_pe

                slice_index = (
                    center_slc
                    - int(line[1])
                ) % n_slc

                phase = (
                    float(adc_phases[counter])
                    / 180.0
                    * np.pi
                )

                raw[counter, :] = (
                    kspace[
                        :,
                        pe_index,
                        slice_index,
                    ]
                    * np.exp(
                        -1j * phase
                    )
                )

            rxd = raw.reshape(-1)

            log.info(
                f"Generated {len(rxd)} "
                "synthetic ADC samples"
            )

        # =========================================================
        # 3. FALLBACK: FID SIMULATION
        # =========================================================

        else:

            log.info(
                "No localizer or PE order detected. "
                "Generating synthetic FID signal."
            )

            n_samples = int(
                param_dict["readout_number"]
            )

            t = np.arange(n_samples)

            rxd = (
                np.exp(
                    -t
                    / max(n_samples / 5, 1)
                )
                * np.exp(
                    1j
                    * 2
                    * np.pi
                    * 0.02
                    * t
                )
            )

        # =========================================================
        # Optional raw-data saving
        # =========================================================

        if not raw_filename:
            raw_filename = "raw"

        if save_np:

            filename = (
                Path(case_path)
                / mri4all_taskdata.RAWDATA
                / f"{raw_filename}.npy"
            )

            if os.path.exists(filename):
                os.remove(filename)

            np.save(
                filename,
                rxd,
            )

            log.info(
                f"Saved synthetic raw data "
                f"to {filename}"
            )

        return rxd, param_dict["rx_t"]



    # Initialize experiment class
    if expt is None:
        log.debug("Initializing marcos client...")
        expt = ex.Experiment(
            lo_freq=rf_center,
            rx_t=param_dict["rx_t"],
            init_gpa=True,
            gpa_fhdo_offset_time=grad_t / 3,
            grad_max_update_rate=0.125,
            halt_and_reset=True,
        )

    # Optionbally run gradient linearization calibration
    if grad_cal:
        expt.gradb.calibrate(
            channels=[0, 1, 2],
            max_current=1,
            num_calibration_points=30,
            averages=5,
            poly_degree=5,
        )

    # Add flat delay to avoid housekeeping at the start
    flat_delay = 10
    for buf in instructions.keys():
        instructions[buf] = (instructions[buf][0] + flat_delay, instructions[buf][1])

    # Load instructions
    expt.add_flodict(instructions)

    # if plot_instructions:
    #     expt.plot_sequence()

    log.debug("Running instructions...")

    if expected_duration_sec > 0:
        ipc_comm.send_acq_data(helper.get_datetime(), expected_duration_sec, False)

    # Run experiment
    rxd, msgs = expt.run()

    # Optionally save messages
    if save_msgs:
        print("Received messages:")
        print("---")
        print(msgs)  # TODO include message saving
        print("---")

    # Announce completion
    nSamples = param_dict["readout_number"]
    log.debug(f"Finished -- read {nSamples} samples")

    if not raw_filename:
        from datetime import datetime

        now = datetime.now()
        raw_filename = now.strftime("%y-%d-%m %H_%M_%S")

    # Optionally save rx output array as .npy file
    if save_np:
        filename = Path(case_path) / mri4all_taskdata.RAWDATA / f"{raw_filename}.npy"
        if os.path.exists(filename):
            os.remove(filename)
        np.save(filename, rxd["rx0"])

    # Optionally save rx output array as .mat file
    if save_mat:
        filename = Path(case_path) / mri4all_taskdata.RAWDATA / f"{raw_filename}.mat"
        if os.path.exists(filename):
            os.remove(filename)
        sio.savemat(filename, {"flocra_data": rxd["rx0"]})

    # Very dangerous to call the destructor here!
    # TODO: Check why this is needed and potential impact
    expt.__del__()

    # Return rx output array and rx period
    return rxd["rx0"], param_dict["rx_t"]


def shim(instructions, shim):
    """
    Modify gradient instructions to shim the gradients for the experiment

    Args:
        instructions (dict): Instructions to modify
        shim (tuple): X, Y, Z shim values to use

    Returns:
        dict: Shimmed instructions
    """
    grads = ["grad_vx", "grad_vy", "grad_vz"]
    for ch in range(3):
        updates = instructions[grads[ch]][1]
        updates[:-1] = updates[:-1] + shim[ch]
        assert np.all(np.abs(updates) <= 1), (
            f"Shim {shim[ch]} was too large for {grads[ch]}: "
            + f"{updates[np.argmax(np.abs(updates))]}"
        )
        instructions[grads[ch]] = (instructions[grads[ch]][0], updates)
    return instructions


def recon_0d(rxd, rx_t, trs=1, larmor_freq=None):
    """
    Reconstruct FFT data, pass data out to plotting or saving programs

    Args:
        rxd (numpy.ndarray): Rx data array
        rx_t (float): [us] Rx sample period
        trs (int): Number of repetitions to split apart
        larmor_freq (float): [MHz] Larmor frequency of data for FFT

    Returns:
        dict: Useful reconstructed data dictionary
    """
    if larmor_freq is None:
        larmor_freq = cfg.LARMOR_FREQ
    # Split echos for FFT
    rx_arr = np.reshape(rxd, (trs, -1)).T
    rx_fft = np.fft.fftshift(
        np.fft.fft(np.fft.fftshift(rx_arr, axes=(0,)), axis=0), axes=(0,)
    )
    x = np.linspace(
        0, rx_arr.shape[0] * rx_t * 1e-6, num=rx_arr.shape[0], endpoint=False
    )

    fft_bw = 1 / (rx_t)
    fft_x = np.linspace(
        larmor_freq - fft_bw / 2, larmor_freq + fft_bw / 2, num=rx_fft.shape[0]
    )
    out_dict = {
        "dim": 0,
        "rxd": rxd,
        "rx_t": rx_t,
        "trs": trs,
        "rx_arr": rx_arr,
        "rx_fft": rx_fft,
        "x": x,
        "fft_bw": fft_bw,
        "fft_x": fft_x,
        "larmor_freq": larmor_freq,
    }
    return out_dict


def recon_1d(rxd, rx_t, trs=1, larmor_freq=None):
    """
    Reconstruct 1D data, pass data out to plotting or saving programs

    Args:
        rxd (numpy.ndarray): Rx data array
        rx_t (float): [us] Rx sample period
        trs (int): Number of repetitions to split apart
        larmor_freq (float): [MHz] Larmor frequency of data for FFT

    Returns:
        dict: Useful reconstructed data dictionary
    """
    if larmor_freq is None:
        larmor_freq = cfg.LARMOR_FREQ
    # Split echos for FFT
    rx_arr = np.reshape(rxd, (trs, -1)).T
    rx_fft = np.fft.fftshift(
        np.fft.fft(np.fft.fftshift(rx_arr, axes=(0,)), axis=0), axes=(0,)
    )
    x = np.linspace(
        0, rx_arr.shape[0] * rx_t * 1e-6, num=rx_arr.shape[0], endpoint=False
    )

    fft_bw = 1 / (rx_t)
    fft_x = np.linspace(
        larmor_freq - fft_bw / 2, larmor_freq + fft_bw / 2, num=rx_fft.shape[0]
    )
    out_dict = {
        "dim": 1,
        "rxd": rxd,
        "rx_t": rx_t,
        "trs": trs,
        "rx_arr": rx_arr,
        "rx_fft": rx_fft,
        "x": x,
        "fft_bw": fft_bw,
        "fft_x": fft_x,
        "larmor_freq": larmor_freq,
    }
    return out_dict


def recon_2d(rxd, trs, larmor_freq=None):
    """
    Reconstruct 2D data, pass data out to plotting or saving programs

    Args:
        rxd (numpy.ndarray): Rx data array
        trs (int): Number of repetitions (Phase encode direction length)
        larmor_freq (float): [MHz] Larmor frequency of data for FFT

    Returns:
        dict: Useful reconstructed data dictionary
    """
    if larmor_freq is None:
        larmor_freq = cfg.LARMOR_FREQ
    rx_arr = np.reshape(rxd, (trs, -1))
    rx_fft = np.fft.fftshift(np.fft.fft2(np.fft.fftshift(rx_arr)))
    out_dict = {
        "dim": 2,
        "rxd": rxd,
        "trs": trs,
        "rx_arr": rx_arr,
        "rx_fft": rx_fft,
        "larmor_freq": larmor_freq,
    }
    return out_dict


def peak_width_1d(recon_dict):
    """
    Find peak width from reconstructed data

    Args:
        recon_dict (dict): Reconstructed data dictionary

    Returns:
        dict: Line info dictionary
    """
    rx_fft, fft_x = itemgetter("rx_fft", "fft_x")(recon_dict)

    peaks, _ = sig.find_peaks(np.abs(rx_fft), width=2)
    peak_results = sig.peak_widths(np.abs(rx_fft), peaks, rel_height=0.95)
    max_peak = np.argmax(peak_results[0])
    fwhm = peak_results[0][max_peak]

    hline = np.array(
        [
            peak_results[1][max_peak],
            peak_results[2][max_peak],
            peak_results[3][max_peak],
        ]
    )
    hline[1:] = hline[1:] * (fft_x[1] - fft_x[0]) + fft_x[0]
    out_dict = {
        "hline": hline,
        "fwhm": fwhm,
    }
    return out_dict


def plot_signal_1d(recon_dict):
    # Example plotting function
    # Split echos for FFT
    x, rxd, rx_arr, rx_fft, fft_x = itemgetter("x", "rxd", "rx_arr", "rx_fft", "fft_x")(
        recon_dict
    )

    _, axs = plt.subplots(4, 1, constrained_layout=True)
    axs[0].plot(np.real(rxd))
    axs[0].set_title("Concatenated signal -- Real")
    axs[1].plot(np.abs(rxd))
    axs[1].set_title("Concatenated signal -- Magnitude")
    axs[2].plot(x, np.angle(rx_arr))
    axs[2].set_title("Stacked signals -- Phase")
    axs[3].plot(fft_x, np.abs(rx_fft))
    axs[3].set_title("Stacked signals -- FFT")
    plt.show()


def plot_signal_2d(recon_dict):
    # Example plotting function
    rx_arr, rx_fft, rxd = itemgetter("rx_arr", "rx_fft", "rxd")(recon_dict)

    _, axs = plt.subplots(3, 1, constrained_layout=True)
    axs[0].plot(np.real(rxd))
    axs[0].set_title("Concatenated signal -- Real")
    axs[1].plot(np.abs(rxd))
    axs[1].set_title("Concatenated signal -- Magnitude")
    axs[2].plot(np.abs(rx_arr))
    axs[2].set_title("Stacked signals -- Magnitude")
    fig, im_axs = plt.subplots(1, 2, constrained_layout=True)
    fig.suptitle("2D Image")
    im_axs[0].imshow(np.abs(rx_fft), cmap=plt.cm.bone)
    im_axs[0].set_title("Magnitude")
    im_axs[1].imshow(np.angle(rx_fft))
    im_axs[1].set_title("Phase")
    plt.show()


if __name__ == "__main__":
    # Maybe clean up
    if len(sys.argv) >= 2:
        command = sys.argv[1]
        if command == "pulseq":
            if len(sys.argv) == 3:
                seq_file = cfg.SEQ_PATH + sys.argv[2]
                _, rx_t = run_pulseq(seq_file, save_np=True, save_mat=True)
                print(f"rx_t = {rx_t}")
            else:
                print(
                    '"pulseq" takes one .seq filename as an argument (just the filename, make sure it\'s in your seq_files path!)'
                )
        elif command == "plot2d":
            if len(sys.argv) == 4:
                rxd = np.load(cfg.DATA_PATH + sys.argv[2])
                tr_count = int(sys.argv[3])
                plot_signal_2d(recon_2d(rxd, tr_count, larmor_freq=cfg.LARMOR_FREQ))
            else:
                print('Format arguments as "plot2d [2d_data_filename] [tr count]"')
        elif command == "plot1d":
            if len(sys.argv) == 5:
                rxd = np.load(cfg.DATA_PATH + sys.argv[2])
                rx_t = float(sys.argv[3])
                tr_count = int(sys.argv[4])
                plot_signal_1d(recon_1d(rxd, rx_t, trs=tr_count))
            else:
                print(
                    'Format arguments as "plot1d [1d_data_filename] [rx_t] [tr_count]"'
                )
        elif command == "plot_se":
            if len(sys.argv) == 5:
                rxd = np.load(cfg.DATA_PATH + sys.argv[2])
                rx_t = float(sys.argv[3])
                tr_count = int(sys.argv[4])
                plot_signal_1d(recon_0d(rxd, rx_t, trs=tr_count))
            else:
                print(
                    'Format arguments as "plot_se [spin_echo_data_filename] [rx_t] [tr_count]"'
                )

        else:
            print("Enter a script command from: [pulseq, plot_se, plot1d, plot2d]")
    else:
        print("Enter a script command from: [pulseq, plot_se, plot1d, plot2d]")
