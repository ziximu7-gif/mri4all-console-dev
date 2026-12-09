"""C3.1 admission and independent ADC reference for fixed Native GRE 2D.

This is deliberately not the External Cartesian/MRD profile. Only the exact
B3.1 verified GRE 2D configuration is enabled, with dummy RF repetitions.
"""
from pathlib import Path
import hashlib
import math

import numpy as np

from .native_bundle import KIND, require
from .native_soft_delay import PROFILE_ID, resolve_profile, measure_gre2d
from .registry import preflight, read_bytes, RASTERS

PROFILE = 'native_gre2d_koma_raw_v1'


def check_profile(bundle):
    require(bundle.get('bundle_kind') == KIND and bundle.get('sequence_name') == 'gre2D_sequence'
            and bundle.get('provider_version') == '0.0.58',
            'C3.1 Koma raw preview supports only PyPulseqPP 0.0.58 GRE 2D')
    report = bundle['validation']
    require(bundle['compilation_mode'] == 'soft_delay' and report.get('profile_id') == PROFILE_ID
            and report['verification']['soft_delay_equivalence'] == 'passed',
            'Use the verified default GRE 2D Soft Delay profile (TR 250-251 ms)')
    defaults = report.get('template_parameter_values')
    require(isinstance(defaults, dict), 'Missing verified GRE 2D template parameters')
    mapping = resolve_profile(bundle['sequence_name'], defaults,
                              bundle['parameter_values'], bundle['provider_version'])
    files = bundle['execution_files']
    require(len(files) == len(report['files']) == 1 and files[0]['next_sequence'] is None
            and files[0]['pulseq_format'] == '1.5.1',
            'C3.1 does not play Native sequence chains')
    member = report['files'][0]
    require(member['blocks'] == 918 and member['rf_events'] == 153 and member['adc_readouts'] == 128
            and 0 < bundle['duration_s'] <= 60., 'Unexpected GRE 2D execution layout')
    return mapping


def load_reference(bundle_directory, bundle):
    """Interpret the archived file, not the generator or the saved ADC report."""
    from .pypulseqpp_adapter import provider

    profile = check_profile(bundle)
    record = bundle['execution_files'][0]
    source = Path(bundle_directory) / 'execution' / record['name']
    data = read_bytes(source)
    require(hashlib.sha256(data).hexdigest() == record['sha256'], 'Native execution hash mismatch')
    version, rasters = preflight(data, allow_pypulseqpp_151=True)
    extensions = {line.split()[1] for raw in data.decode('utf-8').splitlines()
                  if (line := raw.split('#', 1)[0].strip()).startswith('extension ')}
    require(version == (1, 5, 1) and extensions and extensions <= {'LABELSET', 'LABELINC'},
            'C3.1 allows only fixed Pulseq 1.5.1 with label extensions')
    pp = provider()
    opts = pp.Opts(**{RASTERS[key]: value for key, value in rasters.items()},
                   rf_dead_time=0, rf_ringdown_time=0, adc_dead_time=0)
    seq = pp.Sequence(system=opts, use_block_cache=False)
    seq.read(str(source), verify=True, detect_rf_use=False, remove_duplicates=False)
    ok, errors = seq.check_timing()
    require(ok and not errors, 'Archived Native execution failed timing checks')
    timing, (k, _, excitation, _, times) = measure_gre2d(seq)
    require(math.isclose(timing['TR'], profile['target_tr_s'], rel_tol=0, abs_tol=1e-9)
            and math.isclose(timing['TE'], bundle['parameter_values']['te'], rel_tol=0, abs_tol=2e-8),
            'Actual GRE 2D timing differs from requested parameters')
    labels = {name: np.asarray(values) for name, values in seq.evaluate_labels(evolution='adc').items()}
    require('LIN' in labels and 'SLC' in labels, 'GRE 2D must preserve LIN/SLC labels')
    for name, values in labels.items():
        require(values.shape == (128,) and np.all(np.isfinite(values))
                and np.array_equal(values, np.rint(values)), 'Invalid ADC label: ' + name)
    adc, rf = [], []
    for bid in seq.block_events:
        block = seq.get_block(bid)
        if block.rf is not None:
            require(block.rf.freq_ppm == 0 and block.rf.phase_ppm == 0,
                    'RF ppm offsets not admitted by C3.1')
            rf.append(int(bid))
        if block.adc is not None:
            a = block.adc
            require(a.num_samples == 256 and a.freq_offset == 0 and a.freq_ppm == 0
                    and a.phase_ppm == 0 and np.asarray(a.phase_modulation).size == 0,
                    'Unsupported Native ADC sampling or modulation')
            adc.append((int(bid), int(a.num_samples), float(a.dwell),
                        float(a.freq_offset), float(a.phase_offset), labels['LIN'][len(adc)]))
    require(len(seq.block_events) == 918 and len(rf) == len(excitation) == 153
            and len(adc) == 128 and k.shape == (3, 128 * 256), 'Unexpected Native ADC/RF counts')
    duration = math.fsum(float(v) for v in seq.block_durations.values())
    require(math.isclose(duration, bundle['duration_s'], abs_tol=1e-9, rel_tol=0),
            'Archived Native duration mismatch')
    return dict(source=source, execution_sha256=record['sha256'], duration_s=duration,
                t=times, k=k.T, adc=np.asarray(adc, dtype=float),
                rf=np.column_stack((rf, excitation)), labels=labels, timing=timing)
