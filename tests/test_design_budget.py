"""util.ntracers_range: the N_tracers training box from the design budget.

design_budget.yaml defines the release's design space (budget accounting and
class floors); the box is the range of N each bin takes over it. These tests
pin the map to DESI's own counts and check the box contains the design space.
"""
import numpy as np
import pytest

from tracer_forecast_emulator import util

BINS = ["BGS", "LRG1", "LRG2", "LRG3_ELG1", "ELG2", "QSO", "LRG3"]
CLASSES = ["BGS", "LRG", "ELG", "QSO"]


def _nominal_fractions(data_release="dr1"):
    cfg = util.design_budget(data_release)
    budget, _, _, _, class_observed = util._budget_counts(data_release, cfg)
    return {c: class_observed[c] / budget for c in CLASSES}


def test_nominal_fractions_sum_to_one():
    assert sum(_nominal_fractions().values()) == pytest.approx(1.0, rel=1e-12)


@pytest.mark.parametrize("tracer", BINS)
def test_nominal_design_reproduces_desi_passed(tracer):
    n = util.design_ntracers(tracer, _nominal_fractions(), "dr1")
    assert n == pytest.approx(util.ntracers(tracer, "dr1"), rel=1e-9)


@pytest.mark.parametrize("tracer", BINS)
def test_box_contains_the_design_simplex(tracer):
    cfg = util.design_budget("dr1")
    floor = np.array([cfg["floor"][c] for c in CLASSES])
    rng = np.random.default_rng(0)
    # Uniform draws on the simplex above the floors, plus its vertices.
    free = rng.dirichlet(np.ones(len(CLASSES)), size=2000) * (1 - floor.sum())
    verts = np.eye(len(CLASSES)) * (1 - floor.sum())
    designs = floor + np.vstack([free, verts, np.zeros((1, len(CLASSES)))])
    n = [util.design_ntracers(tracer, dict(zip(CLASSES, d)), "dr1") for d in designs]
    lo, hi = util.ntracers_range(tracer, "dr1")
    assert lo * cfg["margin"] == pytest.approx(min(n), rel=1e-12)
    assert hi / cfg["margin"] == pytest.approx(max(n), rel=1e-12)


def test_bgs_top_is_the_whole_budget_left_by_the_other_floors():
    cfg = util.design_budget("dr1")
    budget, _, _, eff, _ = util._budget_counts("dr1", cfg)
    f = 1 - sum(v for c, v in cfg["floor"].items() if c != "BGS")
    _, hi = util.ntracers_range("BGS", "dr1")
    assert hi == pytest.approx(budget * f * eff["BGS"] * cfg["margin"], rel=1e-12)


def test_lya_forest_count_matches_the_vendored_catalog():
    path = util.reference_table_path("dr1", "lya", "dr1_lya_qso_tracer_counts.csv")
    with open(path) as fh:
        header = fh.readline()
    n = util.design_budget("dr1")["lya_forest_tracers"]
    assert f"z > 2.1: {n}" in header


def test_missing_release_raises():
    with pytest.raises(ValueError, match="no 'dr9' block"):
        util.ntracers_range("BGS", "dr9")


def test_dr2_uses_dr1_floors():
    one, two = util.design_budget("dr1"), util.design_budget("dr2")
    for key in ("floor", "margin", "lya_accounting"):
        assert two[key] == one[key]


@pytest.mark.parametrize("tracer", BINS)
def test_dr2_box_contains_the_observed_count(tracer):
    if not (util.PACKAGE_DATA_DIR / "dr2" / "desi_tracers.csv").exists():
        pytest.skip("DR2 tables are not shipped (set DESI_REF_DATA_DIR)")
    n = util.design_ntracers(tracer, _nominal_fractions("dr2"), "dr2")
    assert n == pytest.approx(util.ntracers(tracer, "dr2"), rel=1e-9)
    lo, hi = util.ntracers_range(tracer, "dr2")
    assert lo < n < hi
