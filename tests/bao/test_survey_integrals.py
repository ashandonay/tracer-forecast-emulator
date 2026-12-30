"""A release's kernels, windows and randoms-derived numbers stay that release's.

A second release reads its randoms through a file of survey integrals. These tests check
that file against the randoms it was reduced from, on a small synthetic catalogue, and
that nothing resolves to DR1 when another release is asked for.
"""
import pickle
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tracer_forecast_emulator import util
from tracer_forecast_emulator.bao import fkp_analytic_cov, thecov_kernels, windowed_cov
from tracer_forecast_emulator.shapefit import window_matrix

SURVEY = Path(__file__).resolve().parents[2] / "survey"
P0 = 1.0e4


class Geometry(SimpleNamespace):
    """What `windowed_cov` reads off a thecov geometry."""


@pytest.fixture
def randoms():
    from cosmoprimo.fiducial import DESI
    rng = np.random.default_rng(1)
    z = rng.uniform(0.4, 0.6, 40_000)
    unit = rng.normal(size=(z.size, 3)) * [0.2, 0.2, 0.2] + [1.0, 0.0, 0.0]
    unit /= np.linalg.norm(unit, axis=1)[:, None]
    pos = unit * np.asarray(DESI().comoving_radial_distance(z))[:, None]
    nx = 5e-4 * (1.0 - 2.0 * (z - 0.4)) * rng.uniform(0.5, 1.0, z.size)
    return dict(pos=pos, z=z, w=rng.uniform(0.8, 1.2, z.size), nx=nx, alpha=0.05)


@pytest.fixture
def table(randoms, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(SURVEY))
    from nersc_make_survey_integrals import survey_integrals
    r = randoms
    path = tmp_path / "LRG1_survey_integrals.npz"
    np.savez(path, **survey_integrals(r["z"], r["w"], r["nx"], r["alpha"], P0),
             alpha=r["alpha"], label="LRG1", fkp_p0=P0)
    monkeypatch.setattr(fkp_analytic_cov, "fkp_p0_for", lambda *a, **k: P0)
    return path


def _geometries(r):
    """The same survey twice: with its randoms, and as a kernel file leaves it."""
    wf = 1.0 / (1.0 + r["nx"] * P0)
    i22 = r["alpha"] * float((r["nx"] * wf ** 2 * r["w"]).sum())
    full = Geometry(alpha=r["alpha"], _randoms=dict(
        POSITION=r["pos"], WEIGHT=r["w"], WEIGHT_FKP=wf, NZ=r["nx"]))
    bare = Geometry(alpha=r["alpha"], _W={"22": np.full((2, 2, 2), i22, dtype=complex)})
    return full, bare, i22


def test_integrals_reproduce_the_randoms(randoms, table):
    from cosmoprimo.fiducial import DESI
    full, bare, i22 = _geometries(randoms)
    windowed_cov._attach_survey_integrals(bare, "LRG1", "dr2", path=table)
    assert bare.I("22") == pytest.approx(i22, rel=1e-12)
    cosmo = DESI().clone(Omega_m=0.4)
    for n in (0.037, 0.5, 1.0, 4.2):
        assert (windowed_cov._desi_shot_renorm(bare, "LRG1", n)
                == pytest.approx(windowed_cov._desi_shot_renorm(full, "LRG1", n), rel=1e-6))
        for c in (None, cosmo):
            assert (windowed_cov._shotnoise_ratio(bare, "LRG1", n, cosmo=c)
                    == pytest.approx(windowed_cov._shotnoise_ratio(full, "LRG1", n, cosmo=c),
                                     rel=1e-6))


def test_shot_noise_is_the_releases_own(randoms, table, tmp_path, monkeypatch):
    """The DR2 table is read for DR2, and a release without one raises."""
    _, bare, _ = _geometries(randoms)
    windowed_cov._attach_survey_integrals(bare, "LRG1", "dr2", path=table)
    monkeypatch.setattr(windowed_cov, "_SHOT_NOISE_CACHE", {})
    dr1 = windowed_cov._desi_shot_renorm(bare, "LRG1", 0.5)
    monkeypatch.setattr(util, "reference_table_path",
                        lambda release, *parts: tmp_path.joinpath(release, *parts))
    with pytest.raises(FileNotFoundError):
        windowed_cov._desi_shot_renorm(bare, "LRG1", 0.5, data_release="dr2")
    out = tmp_path / "dr2" / "shot_noise" / "LRG1_shot_noise.csv"
    out.parent.mkdir(parents=True)
    d = np.genfromtxt(util.PACKAGE_DATA_DIR / "dr1/shot_noise/LRG1_shot_noise.csv",
                      delimiter=",", names=True)
    np.savetxt(out, np.column_stack([d["n_factor"], 2.0 * d["shot_noise"], d["fkp_p0"]]),
               delimiter=",", header="n_factor,shot_noise,fkp_p0", comments="")
    dr2 = windowed_cov._desi_shot_renorm(bare, "LRG1", 0.5, data_release="dr2")
    assert dr2 == pytest.approx(2.0 * dr1, rel=1e-6)


def test_shapefit_generator_accepts_dr2():
    from tracer_forecast_emulator.shapefit import generate_covar_data as g
    a = g._build_arg_parser().parse_args(["--tracer-bin", "LRG1", "--data-release", "dr2"])
    assert a.data_release == "dr2"


@pytest.mark.parametrize("change", ["alpha", "I22", "P0"])
def test_integrals_of_another_catalogue_are_refused(randoms, table, monkeypatch, change):
    _, bare, _ = _geometries(randoms)
    if change == "alpha":
        bare.alpha *= 1.01
    elif change == "I22":
        bare._W["22"] = bare._W["22"] * 1.01
    else:
        monkeypatch.setattr(fkp_analytic_cov, "fkp_p0_for", lambda *a, **k: 1.01 * P0)
    with pytest.raises(ValueError, match="does not match"):
        windowed_cov._attach_survey_integrals(bare, "LRG1", "dr2", path=table)


def test_release_selects_its_own_files():
    for analysis in ("bao", "shapefit"):
        dr1 = util.thecov_kernel_path("LRG1", analysis=analysis, kmax=0.3)
        dr2 = util.thecov_kernel_path("LRG1", analysis=analysis, kmax=0.3, data_release="dr2")
        assert dr2 == dr1.parent / "dr2" / dr1.name
    dr1, dr2 = (window_matrix.window_path("LRG1", r) for r in ("dr1", "dr2"))
    assert dr2 == dr1.parent / "dr2" / dr1.name
    assert window_matrix.window_path("LRG1") == dr1


def test_window_and_covariance_must_share_a_release():
    window_matrix.check_window_release(SimpleNamespace(data_release="dr2"), "dr2")
    window_matrix.check_window_release(SimpleNamespace(), "dr2")      # DESI's own window
    with pytest.raises(ValueError, match="dr1's window"):
        window_matrix.check_window_release(SimpleNamespace(data_release="dr1"), "dr2")


def test_cut_kernels_end_like_a_shorter_build(tmp_path):
    from thecov.geometry import SurveyGeometry
    g = SurveyGeometry.__new__(SurveyGeometry)
    g.logger = g.nthreads = g.tqdm = g._randoms = g._mesh = g._resume_file = None
    g.set_kbins(0.01, 0.3, 0.005)
    g.boxsize, g.nmesh = 6000.0, 40
    n, d = 58, g.delta_k_max
    g.WinKernel = np.ones((n, 2 * d + 1, 15, 6))
    g.WinKernel_error = np.ones_like(g.WinKernel)
    src, out = tmp_path / "bao.npz", tmp_path / "sf" / "cut.npz"
    src.write_bytes(pickle.dumps(g))
    thecov_kernels.cut_kmax(src, 0.2, out)
    c = pickle.loads(out.read_bytes())
    thecov_kernels.validate_kernel_grid(c, 0.02, 0.2, 0.005)
    assert c.WinKernel.shape == (38, 2 * d + 1, 15, 6)
    k2 = np.arange(38)[:, None] + np.arange(2 * d + 1) - d
    assert np.array_equal(c.WinKernel[..., 0, 0] == 0, k2 >= 38)
    with pytest.raises(ValueError, match="not an edge"):
        thecov_kernels.cut_kmax(src, 0.2013, out)
