"""Phase 2A.1: inspect and register trusted local Pulseq text files.

This is not a security sandbox, a physical trajectory validator, or a scanner
approval mechanism. Hardware-specific limits and dead times are not evaluated.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as md
import json
import math
from pathlib import Path
import re
import sys
import tempfile
import warnings

from .validator import validate_reconstruction_metadata


PACKAGE_VERSION = '1.5.0.post2'
SUPPORTED_FORMATS = {(1, 4, 1), (1, 5, 0)}
RASTERS = {
    'GradientRasterTime': 'grad_raster_time',
    'RadiofrequencyRasterTime': 'rf_raster_time',
    'AdcRasterTime': 'adc_raster_time',
    'BlockDurationRaster': 'block_duration_raster',
}
MAX_FILE_BYTES = 64 * 1024 * 1024


class ImportRejected(ValueError):
    pass


def official_pypulseq():
    import pypulseq as pp

    dist = md.distribution('pypulseq')
    expected = Path(dist.locate_file('pypulseq/__init__.py')).resolve()
    if dist.version != PACKAGE_VERSION or Path(pp.__file__).resolve() != expected:
        raise ImportRejected('Expected the installed official PyPulseq ' + PACKAGE_VERSION
                             + ', not the legacy vendored module: ' + str(pp.__file__))
    return pp


def preflight(data: bytes, *, allow_soft_delay: bool = False,
              allow_pypulseqpp_151: bool = False) -> tuple[tuple[int, int, int], dict[str, float]]:
    """Gate Pulseq headers/extensions; 1.5.1 is opt-in and parsed by PyPulseqPP."""
    if not data or len(data) > MAX_FILE_BYTES:
        raise ImportRejected('Empty file or file exceeds the initial 64 MiB limit')
    try:
        content = data.decode('utf-8')
    except UnicodeDecodeError as exc:
        raise ImportRejected('Only UTF-8/ASCII Pulseq text is supported') from exc
    if '\x00' in content or content.startswith('\ufeff'):
        raise ImportRejected('Unsupported binary data or UTF-8 BOM')
    section = None
    sections = []
    version = {}
    rasters = {}
    definition_keys = set()
    required_extensions = set()
    extension_types = set()
    extension_names = set()
    allowed_extensions = {'LABELSET', 'LABELINC'}
    if allow_soft_delay:
        allowed_extensions.add('DELAYS')
    if allow_pypulseqpp_151:
        allowed_extensions.update({'DELAYS', 'ROTATIONS', 'RF_SHIMS'})
    extension_links = {}
    for raw in content.splitlines():
        line = raw.split('#', 1)[0].strip()
        if not line:
            continue
        if line.startswith('[') and line.endswith(']'):
            section = line[1:-1]
            if section in sections:
                raise ImportRejected('Duplicate section: ' + section)
            sections.append(section)
            continue
        if line.startswith('extension '):
            parts = line.split()
            if len(parts) != 3 or parts[1] not in allowed_extensions:
                raise ImportRejected('Extension not enabled in the initial importer: ' + line)
            try:
                ext_type = int(parts[2])
            except ValueError as exc:
                raise ImportRejected('Invalid extension ID') from exc
            if ext_type <= 0 or ext_type in extension_types:
                raise ImportRejected('Invalid or duplicate extension type ID')
            if parts[1] in extension_names:
                raise ImportRejected('Duplicate extension name: ' + parts[1])
            extension_names.add(parts[1])
            extension_types.add(ext_type)
            section = 'extension'
            continue
        if section == 'VERSION':
            parts = line.split()
            if (len(parts) != 2 or parts[0] not in {'major', 'minor', 'revision'}
                    or parts[0] in version or not re.fullmatch(r'[0-9]+', parts[1])):
                raise ImportRejected('Invalid VERSION line: ' + line)
            version[parts[0]] = int(parts[1])
        elif section == 'DEFINITIONS':
            parts = line.split()
            if parts[0] in definition_keys:
                raise ImportRejected('Duplicate definition: ' + parts[0])
            definition_keys.add(parts[0])
            if parts[0] == 'RequiredExtensions':
                if len(parts) < 2:
                    raise ImportRejected('Empty RequiredExtensions definition')
                required_extensions.update(parts[1:])
            if parts[0] in RASTERS:
                if len(parts) != 2 or parts[0] in rasters:
                    raise ImportRejected('Invalid or duplicate raster: ' + parts[0])
                try:
                    value = float(parts[1])
                except ValueError as exc:
                    raise ImportRejected('Invalid raster: ' + parts[0]) from exc
                if not math.isfinite(value) or value <= 0:
                    raise ImportRejected('Raster must be finite and positive: ' + parts[0])
                rasters[parts[0]] = value
        elif section == 'EXTENSIONS':
            # Detect broken/cyclic extension lists before the upstream reader
            # follows them. This is not a general untrusted-input validator.
            try:
                i, kind, ref, nxt = map(int, line.split())
            except ValueError as exc:
                raise ImportRejected('Invalid extension list row') from exc
            if i <= 0 or kind <= 0 or ref <= 0 or nxt < 0 or i in extension_links:
                raise ImportRejected('Invalid or duplicate extension list entry')
            extension_links[i] = (kind, nxt)
    if set(version) != {'major', 'minor', 'revision'}:
        raise ImportRejected('Missing or incomplete [VERSION]')
    missing_required_extensions = required_extensions - extension_names
    if missing_required_extensions:
        raise ImportRejected('RequiredExtensions are not declared: ' + ', '.join(sorted(missing_required_extensions)))
    v = tuple(version[k] for k in ('major', 'minor', 'revision'))
    if v not in SUPPORTED_FORMATS and not (allow_pypulseqpp_151 and v == (1, 5, 1)):
        raise ImportRejected(f'File version {v} is not enabled; do not rewrite its header')
    if not {'VERSION', 'DEFINITIONS', 'BLOCKS'} <= set(sections):
        raise ImportRejected('Required sections missing')
    if not sections.index('VERSION') < sections.index('DEFINITIONS') < sections.index('BLOCKS'):
        raise ImportRejected('Initial importer requires VERSION, DEFINITIONS, BLOCKS in that order')
    if 'DELAYS' in extension_names and not (
            v == (1, 5, 0) or (allow_pypulseqpp_151 and v == (1, 5, 1))):
        raise ImportRejected('Soft Delay extension requires Pulseq 1.5.0 or opted-in native 1.5.1')
    native_extensions = extension_names & {'ROTATIONS', 'RF_SHIMS'}
    if native_extensions and not (allow_pypulseqpp_151 and v == (1, 5, 1)):
        raise ImportRejected('Native extension ROTATIONS/RF_SHIMS requires opted-in PyPulseqPP 1.5.1')
    if 'DELAYS' in sections:
        raise ImportRejected('Legacy [DELAYS] not supported in these formats')
    if set(rasters) != set(RASTERS):
        raise ImportRejected('All four explicit raster definitions are required initially')
    done = set()
    for first in extension_links:
        chain = set()
        i = first
        while i and i not in done:
            if i in chain or i not in extension_links:
                raise ImportRejected('Cyclic or dangling extension link')
            chain.add(i)
            kind, i = extension_links[i]
            if kind not in extension_types:
                raise ImportRejected('Undeclared or unsupported extension type')
        done.update(chain)
    return v, rasters


def read_bytes(path: Path) -> bytes:
    path = Path(path)
    if path.suffix.lower() != '.seq' or not path.is_file():
        raise ImportRejected('Select an existing .seq file')
    with path.open('rb') as f:
        data = f.read(MAX_FILE_BYTES + 1)
    if len(data) > MAX_FILE_BYTES:
        raise ImportRejected('File exceeds the initial 64 MiB limit')
    return data


def jsonable(value):
    """Preserve definitions as provided by the official parser; infer no geometry."""
    if hasattr(value, 'tolist'):
        return jsonable(value.tolist())
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [jsonable(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        raise ImportRejected('Non-finite numeric metadata')
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise ImportRejected('Unsupported metadata type: ' + type(value).__name__)


def inspect_bytes(data: bytes, *, allow_pypulseqpp_151: bool = False) -> dict:
    version, rasters = preflight(data, allow_pypulseqpp_151=allow_pypulseqpp_151)
    import numpy as np

    # PyPulseq 1.5.0.post2 deliberately rejects newer revisions. Native
    # PyPulseqPP 0.0.58 writes 1.5.1, so use its matching reader only when the
    # caller explicitly opts into that native format. Do not downgrade headers.
    if version == (1, 5, 1):
        if not allow_pypulseqpp_151:
            raise ImportRejected('Pulseq 1.5.1 inspection requires explicit PyPulseqPP opt-in')
        from .soft_delay import provider as pypulseqpp_provider
        pp = pypulseqpp_provider()
        parser_name = 'pypulseqpp'
        parser_version = md.version('pypulseqpp')
    else:
        pp = official_pypulseq()
        parser_name = 'pypulseq'
        parser_version = PACKAGE_VERSION

    # check_timing uses seq.system's rasters. Match the FILE, not T510.
    system = pp.Opts(**{RASTERS[k]: v for k, v in rasters.items()},
                     rf_dead_time=0, rf_ringdown_time=0, adc_dead_time=0)
    with tempfile.TemporaryDirectory(prefix='mri4all-seq-inspect-') as tmp:
        snapshot = Path(tmp) / 'source.seq'
        snapshot.write_bytes(data)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            seq = pp.Sequence(system=system, use_block_cache=False)
            # Do not infer RF use for old formats or modify the input bytes.
            seq.read(str(snapshot), detect_rf_use=False, remove_duplicates=False)
            if not seq.block_events:
                raise ImportRejected('No blocks in sequence')
            if any(not math.isfinite(float(d)) or float(d) < 0
                   for d in seq.block_durations.values()):
                raise ImportRejected('Invalid block duration')
            duration = math.fsum(float(d) for d in seq.block_durations.values())
            if duration <= 0 or not math.isfinite(duration):
                raise ImportRejected('Sequence duration must be finite and positive')
            rf_count, adc_count, adc_samples = 0, 0, 0
            rf_uses, sample_counts, dwells, labels = set(), set(), set(), set()
            adc_rows = []
            for i in seq.block_events:
                b = seq.get_block(i)
                if b.rf is not None:
                    rf_count += 1
                    rf_uses.add(str(getattr(b.rf, 'use', 'undefined')))
                    if not np.all(np.isfinite(b.rf.signal)) or not np.all(np.isfinite(b.rf.t)):
                        raise ImportRejected(f'Non-finite RF waveform in block {i}')
                for g in (b.gx, b.gy, b.gz):
                    if g is not None:
                        values = [g.amplitude, g.rise_time, g.flat_time, g.fall_time, g.delay] if g.type == 'trap' else g.waveform
                        if not np.all(np.isfinite(values)):
                            raise ImportRejected(f'Non-finite gradient waveform in block {i}')
                if b.label is not None:
                    # PHASE_4_5E3A2A_FIX2_PYPULSEQPP_LABEL_LIST
                    # PyPulseq exposes labels as a mapping; PyPulseqPP decodes
                    # the same Pulseq extension chain as a list of LabelEvent.
                    label_events = b.label
                    values = getattr(label_events, "values", None)
                    if callable(values):
                        label_events = values()
                    try:
                        label_iterator = iter(label_events)
                    except TypeError as exc:
                        raise ImportRejected(
                            f"Invalid label container in block {i}"
                        ) from exc
                    for label_event in label_iterator:
                        label_name = getattr(label_event, "label", None)
                        if not isinstance(label_name, str) or not label_name:
                            raise ImportRejected(
                                f"Invalid label event in block {i}"
                            )
                        labels.add(label_name)
                if b.adc is not None:
                    a = b.adc
                    n, dwell = int(a.num_samples), float(a.dwell)
                    if n <= 0 or not math.isfinite(dwell) or dwell <= 0:
                        raise ImportRejected(f'Invalid ADC in block {i}')
                    adc_count += 1
                    adc_samples += n
                    sample_counts.add(n)
                    dwells.add(dwell)
                    adc_rows.append((int(i), n, dwell, frozenset(labels)))
            timing_ok, errors = seq.check_timing()
            definitions = jsonable(seq.definitions)
            adc_labels = jsonable(seq.evaluate_labels(evolution="adc"))
            recon = validate_reconstruction_metadata(definitions, adc_rows, adc_labels)
            parser_warnings = [str(w.message) for w in caught]
    if any('unknown extension' in w.lower() for w in parser_warnings):
        raise ImportRejected('PyPulseq reported an unknown extension')
    return {
        'schema_version': 2,
        'sha256': hashlib.sha256(data).hexdigest(),
        'file_size_bytes': len(data),
        'pulseq_format': '.'.join(map(str, version)),
        'parser': {'name': parser_name, 'version': parser_version},
        'definitions_as_parsed': definitions,
        'raster_s': rasters,
        'duration_s': duration,
        'blocks': len(seq.block_events),
        'rf_events': rf_count,
        'rf_uses_as_read': sorted(rf_uses),
        'adc_readouts': adc_count,
        'adc_samples_total': adc_samples,
        'adc_samples_per_readout_values': sorted(sample_counts),
        'adc_dwell_s_values': sorted(dwells),
        'observed_label_names': sorted(labels),
        'format_timing_ok': bool(timing_ok),
        'timing_error_count': len(errors),
        'timing_errors_first_50': jsonable([vars(e) for e in errors[:50]]),
        'parser_warnings': sorted(set(parser_warnings)),
        'parameter_mode': 'fixed_file',
        'reconstruction_metadata': recon,
        'verification': {
            'physical_trajectory': 'not_checked',
            'simulation': 'not_checked',
            'reconstruction_metadata': recon['status'],
            'hardware': 'not_checked',
        },
        'timing_scope': 'file rasters; zero assumed dead times; no scanner safety or gradient-limit validation',
    }


def inspect_file(source: Path, *, allow_pypulseqpp_151: bool = False) -> dict:
    return inspect_bytes(read_bytes(source), allow_pypulseqpp_151=allow_pypulseqpp_151)


def register_file(source: Path, library: Path, *, research_only: bool = False) -> Path:
    source = Path(source)
    library = Path(library).resolve()
    data = read_bytes(source)
    report = inspect_bytes(data)
    if not report['format_timing_ok']:
        raise ImportRejected('File timing check failed; run inspect for details')
    if not research_only and report['reconstruction_metadata']['status'] != 'passed_static_profile':
        raise ImportRejected('Reconstruction metadata blocked: ' + '; '.join(
            report['reconstruction_metadata']['errors']) + '. Use --research-only only for offline research.')
    mode = 'research_only' if research_only else 'reconstruction_candidate'
    digest = report['sha256']
    library.mkdir(parents=True, exist_ok=True)
    target = library / digest
    # No replacement, including a re-import of the same original filename.
    if target.exists() or target.is_symlink():
        if target.is_symlink() or not target.is_dir():
            raise ImportRejected('Unexpected registry entry')
        existing = target / 'sequence.seq'
        if existing.is_symlink() or read_bytes(existing) != data:
            raise ImportRejected('Existing registry entry has changed; refusing overwrite')
        manifest = target / 'protocol.json'
        if manifest.is_symlink() or not manifest.is_file():
            raise ImportRejected('Registry manifest missing; refusing overwrite')
        saved = json.loads(manifest.read_text(encoding='utf-8'))
        if saved.get('sha256') != digest:
            raise ImportRejected('Registry manifest digest mismatch')
        if saved.get('schema_version') != 2 or saved.get('registration_mode') != mode:
            raise ImportRejected('Existing entry has a different schema or mode; use a new library directory. No overwrite.')
        # Do not silently reuse a stale or edited validation record.
        if saved.get('reconstruction_metadata') != jsonable(report['reconstruction_metadata']):
            raise ImportRejected('Existing reconstruction metadata differs; refusing overwrite')
        return target
    report['source_name'] = source.name
    report['entry_kind'] = 'imported_pulseq'
    report['registration_mode'] = mode
    with tempfile.TemporaryDirectory(prefix='.staging-', dir=library) as tmp:
        staging = Path(tmp) / 'entry'
        staging.mkdir()
        (staging / 'sequence.seq').write_bytes(data)
        (staging / 'protocol.json').write_text(
            json.dumps(report, indent=2, allow_nan=False, ensure_ascii=False) + '\n', encoding='utf-8')
        # Same filesystem: no partial visible entry on a normal write failure.
        staging.rename(target)
    return target


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('inspect').add_argument('source', type=Path)
    sub.add_parser('check-recon').add_argument('source', type=Path)
    reg = sub.add_parser('register')
    reg.add_argument('source', type=Path)
    reg.add_argument('--library', type=Path, required=True)
    reg.add_argument('--research-only', action='store_true',
                     help='Allow incomplete reconstruction metadata for offline research only')
    args = parser.parse_args(argv)
    try:
        if args.command in ('inspect', 'check-recon'):
            report = inspect_file(args.source)
            print(json.dumps(report, indent=2, allow_nan=False, ensure_ascii=False))
            ok = report['format_timing_ok']
            if args.command == 'check-recon':
                ok = ok and report['reconstruction_metadata']['status'] == 'passed_static_profile'
            return 0 if ok else 2
        target = register_file(args.source, args.library, research_only=args.research_only)
        mode = 'research only' if args.research_only else 'reconstruction candidate'
        print(f'REGISTERED ({mode}; offline only; no approval):', target)
        return 0
    except Exception as exc:
        print(f'REJECTED: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 2
