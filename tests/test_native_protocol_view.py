"""Pure presentation regressions: no Qt, generator or scanner required."""
import pytest

from services.ui.native_protocol_view import native_report_lines, native_summary


def member(name, definitions, *, duration=1, errors=()):
    return dict(name=name, definitions=definitions, duration_s=duration,
                pulseq_format='1.5.1', sha256='a'*64,
                reconstruction_status='blocked' if errors else 'passed_static_profile',
                reconstruction_errors=list(errors))


def test_chain_summary_uses_main_member_and_does_not_invent_measured_timing():
    report = dict(files=[member('prescan.seq', {'Matrix': [1, 1, 1], 'TR': [0.1]}),
                         member('main.seq', {'Matrix': [128., 64., 1.], 'TE': [0.008],
                                             'TR': [0.25], 'FOV': [0.22, 0.18, 0.005]})],
                  duration_s=2, compilation_mode='generator')
    summary = native_summary(report)
    assert summary == dict(matrix='128 x 64 x 1', fov_mm='220 x 180 x 5',
                           declared_te=.008, declared_tr=.25, measured_te=None, measured_tr=None)
    lines = '\n'.join(native_report_lines(report))
    assert lines.index('1. prescan.seq') < lines.index('2. main.seq')
    assert 'TR declared: 250 ms' in lines
    assert 'TR measured: not checked' in lines
    assert 'Native scan scheduling not enabled' in lines


def test_soft_delay_report_distinguishes_verified_timing_and_reconstruction():
    report = dict(files=[member('gre2d_execution.seq', {'TE': [.008], 'TR': [.251]},
                                duration=38.403, errors=['Missing TrajectoryType', 'SEG unsupported'])],
                  duration_s=38.403, compilation_mode='soft_delay',
                  execution_measured_timing_s={'TE': .00800000308, 'TR': .251},
                  parameter_modes={'tr': 'soft_delay', 'te': 'generator'},
                  soft_delay_capability={'status': 'eligible_for_verification', 'profile_id': 'profile'},
                  verification={'pulseq_format_timing': 'passed', 'soft_delay_equivalence': 'passed'})
    lines = '\n'.join(native_report_lines(report))
    for expected in ('Compilation: soft_delay', 'TE declared: 8 ms',
                     'TE measured: 8.00000308 ms', 'Soft Delay parameters: tr',
                     'Soft Delay equivalence: passed', 'Reconstruction metadata: blocked',
                     'Missing TrajectoryType', 'SEG unsupported',
                     'Reconstruction not admitted by this adapter'):
        assert expected in lines


def test_legacy_generator_report_still_displays():
    report = dict(files=[member('sequence.seq', {})], duration_s=1,
                  verification={'pulseq_format_timing': 'passed'})
    lines = '\n'.join(native_report_lines(report))
    assert 'Compilation: generator (stored report)' in lines
    assert 'Main member declared Matrix: N/A' in lines
    assert 'TR measured: not checked' in lines


def test_generator_reason_is_visible():
    report = dict(files=[member('sequence.seq', {'TE': 0.01})], duration_s=1,
                  compilation_mode='generator', parameter_modes={'te': 'generator'},
                  soft_delay_capability={'status': 'not_enabled', 'reason': 'Different matrix'})
    lines = '\n'.join(native_report_lines(report))
    assert 'TE declared: 10 ms' in lines
    assert 'Soft Delay parameters: none' in lines
    assert 'Soft Delay not enabled: Different matrix' in lines


@pytest.mark.parametrize('bad', [[1, 2], [1, 2, 0], [1, 2, 1.5], [1, float('nan'), 1]])
def test_invalid_matrix_does_not_get_rounded_or_inferred(bad):
    report = {'files': [member('sequence.seq', {'Matrix': bad, 'TR': [0.2, 0.3]})]}
    summary = native_summary(report)
    assert summary['matrix'] == 'N/A'
    assert summary['declared_tr'] is None
