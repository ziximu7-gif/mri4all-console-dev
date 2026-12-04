"""Integration with the pinned official PyPulseq in the migration worktree."""
import hashlib
import json

import pytest

from sequence_backend.registry import ImportRejected, inspect_file, official_pypulseq, register_file, main


def fixture_file(tmp_path, *, metadata=True, nz=1, legacy=False, late_lin=False, use_increment=False):
    pp = official_pypulseq()
    seq = pp.Sequence()
    rf = pp.make_block_pulse(flip_angle=0.25, duration=100e-6, use='excitation')
    gx = pp.make_trapezoid(channel='x', amplitude=10000, rise_time=20e-6,
                           flat_time=160e-6, fall_time=20e-6)
    adc = pp.make_adc(num_samples=8, dwell=20e-6, delay=20e-6)
    # Synthetic timing/metadata fixture; not a physically correct GRE design.
    for z in range(nz):
        for y in range(2):
            seq.add_block(rf)
            if not (late_lin and y == z == 0):
                seq.add_block(pp.make_label('LIN', 'INC' if use_increment and y else 'SET', 1 if use_increment and y else y))
            if nz > 1:
                seq.add_block(pp.make_label('PAR', 'SET', z))
            seq.add_block(gx, adc)
            seq.add_block(pp.make_delay(1e-3))
    seq.set_definition('FOV', [0.2, 0.2, 0.01])
    if metadata:
        for key, value in {'Matrix': [4, 2, nz], 'ReadoutOversamplingFactor': 2,
                           'TrajectoryType': 'cartesian', 'TE': 0.001,
                           'TR': 0.002}.items():
            seq.set_definition(key, value)
    assert seq.check_timing()[0]
    path = tmp_path / 'fixture.seq'
    seq.write(str(path), v141_compat=legacy)
    return path


@pytest.mark.parametrize('nz,legacy', [(1, False), (2, False), (1, True)])
def test_candidate_registration(tmp_path, nz, legacy):
    path = fixture_file(tmp_path, nz=nz, legacy=legacy)
    source = path.read_bytes()
    report = inspect_file(path)
    assert report['format_timing_ok']
    assert report['verification']['reconstruction_metadata'] == 'passed_static_profile'
    assert report['verification']['physical_trajectory'] == 'not_checked'
    assert report['verification']['hardware'] == 'not_checked'
    assert main(['check-recon', str(path)]) == 0
    assert report['reconstruction_metadata']['acquisition_summary']['unique_lin_par_pairs'] == 2*nz
    library = tmp_path / 'library'
    entry = register_file(path, library)
    assert entry.name == hashlib.sha256(source).hexdigest()
    saved = json.loads((entry / 'protocol.json').read_text())
    assert saved['schema_version'] == 2
    assert saved['registration_mode'] == 'reconstruction_candidate'
    assert saved['reconstruction_metadata']['normalized']['encoded_matrix'] == [8, 2, nz]
    assert register_file(path, library) == entry
    assert path.read_bytes() == (entry / 'sequence.seq').read_bytes() == source


def test_incomplete_default_registration_blocked(tmp_path):
    path = fixture_file(tmp_path, metadata=False)
    library = tmp_path / 'library'
    with pytest.raises(ImportRejected, match='Reconstruction metadata blocked'):
        register_file(path, library)
    assert not library.exists()
    entry = register_file(path, library, research_only=True)
    assert json.loads((entry / 'protocol.json').read_text())['registration_mode'] == 'research_only'
    assert main(['check-recon', str(path)]) == 2
    assert main(['inspect', str(path)]) == 0


def test_no_silent_promotion(tmp_path):
    path = fixture_file(tmp_path)
    library = tmp_path / 'library'
    entry = register_file(path, library, research_only=True)
    old = (entry / 'protocol.json').read_bytes()
    with pytest.raises(ImportRejected, match='different schema or mode'):
        register_file(path, library)
    assert (entry / 'protocol.json').read_bytes() == old


def test_no_late_label_backfill(tmp_path):
    path = fixture_file(tmp_path, late_lin=True)
    r = inspect_file(path)
    assert r['reconstruction_metadata']['status'] == 'blocked'
    assert any('explicit label initialization' in e for e in r['reconstruction_metadata']['errors'])


def test_duplicate_definition_rejected(tmp_path):
    path = fixture_file(tmp_path)
    s = path.read_text().replace('[DEFINITIONS]\n', '[DEFINITIONS]\nFOV 1 1 1\n', 1)
    bad = tmp_path / 'duplicate.seq'
    bad.write_text(s)
    with pytest.raises(ImportRejected, match='Duplicate definition: FOV'):
        inspect_file(bad)


def test_label_increment_evolution(tmp_path):
    path = fixture_file(tmp_path, nz=2, use_increment=True)
    r = inspect_file(path)
    assert r['reconstruction_metadata']['status'] == 'passed_static_profile'
    assert r['reconstruction_metadata']['acquisition_summary']['unique_lin_par_pairs'] == 4
    assert r['reconstruction_metadata']['acquisition_summary']['label_ranges']['LIN'] == [0, 1]
