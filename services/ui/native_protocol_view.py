"""Read-only presentation of Native adapter reports; no physics admission."""
import math


def definition_scalar(value):
    if isinstance(value, (list, tuple)):
        if len(value) != 1:
            return None
        value = value[0]
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def _vector(value, *, matrix=False):
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        return 'N/A'
    values = [definition_scalar(v) for v in value]
    if any(v is None or v <= 0 or (matrix and not v.is_integer()) for v in values):
        return 'N/A'
    return ' x '.join(str(int(v)) if matrix else f'{v * 1000:g}' for v in values)


def native_summary(report):
    """Use the final (main imaging) member, not the first prescan in a chain."""
    files = report['files']
    definitions = files[-1].get('definitions', {}) if files else {}
    timing = report.get('execution_measured_timing_s', {})
    return {
        'matrix': _vector(definitions.get('Matrix'), matrix=True),
        'fov_mm': _vector(definitions.get('FOV')),
        'declared_te': definition_scalar(definitions.get('TE')),
        'declared_tr': definition_scalar(definitions.get('TR')),
        'measured_te': definition_scalar(timing.get('TE')),
        'measured_tr': definition_scalar(timing.get('TR')),
    }


def native_report_lines(report):
    """Never promote declared timing or format checks into reconstruction claims."""
    summary = native_summary(report)
    files = report['files']
    mode = report.get('compilation_mode', 'generator (stored report)')
    lines = [f'Compilation: {mode}',
             f"Duration: {report['duration_s']:.9g} s",
             f'Execution members: {len(files)} (play order; last is main)',
             'Main member declared Matrix: ' + summary['matrix'],
             'Main member declared FOV (mm): ' + summary['fov_mm']]
    for key in ('te', 'tr'):
        declared = summary['declared_' + key]
        measured = summary['measured_' + key]
        lines.append(f'{key.upper()} declared: ' +
                     (f'{declared * 1000:.12g} ms' if declared is not None else 'N/A'))
        lines.append(f'{key.upper()} measured: ' +
                     (f'{measured * 1000:.12g} ms' if measured is not None else 'not checked'))
    modes = report.get('parameter_modes', {})
    soft = sorted(key for key, value in modes.items() if value == 'soft_delay')
    if modes:
        lines += ['Soft Delay parameters: ' + (', '.join(soft) or 'none'),
                  'All other parameters: generator-controlled.']
    capability = report.get('soft_delay_capability', {})
    if capability.get('reason'):
        lines.append('Soft Delay not enabled: ' + capability['reason'])
    if capability.get('status') == 'eligible_for_verification':
        lines.append('Soft Delay profile: ' + capability['profile_id'])
    verification = report.get('verification', {})
    lines += ['', 'Format/timing: ' + verification.get('pulseq_format_timing', 'not checked'),
              'Soft Delay equivalence: ' + verification.get('soft_delay_equivalence', 'not checked')]
    for index, item in enumerate(files, 1):
        lines += ['', f"{index}. {item['name']} ({item['pulseq_format']})",
                  f"   Duration: {item['duration_s']:.9g} s",
                  '   Reconstruction metadata: ' + item.get('reconstruction_status', 'not checked'),
                  '   SHA256: ' + item['sha256']]
        lines += ['   - ' + error for error in item.get('reconstruction_errors', [])]
    lines += ['', 'Offline candidate only. Reconstruction not admitted by this adapter.',
              'Simulation and hardware not checked. Native scan scheduling not enabled.']
    return lines


def native_draft_lines(name, bundle):
    """Read-only queue preview; canonical values do not require a live provider."""
    import json

    return [name, 'Native offline draft (read-only in this phase)',
            'Execution scheduling not enabled.', '',
            'Task parameters (canonical units, not display units):',
            json.dumps(bundle['parameter_values'], indent=2, ensure_ascii=False,
                       allow_nan=False), '',
            *native_report_lines(bundle['validation']), '',
            'Bundle ID: ' + bundle['bundle_id']]
