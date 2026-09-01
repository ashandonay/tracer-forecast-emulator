"""S103: `hrdrag` must scale the BAO distance labels as exactly 1/hrdrag.

D_H/r_d = c / (100 E(z) h r_d) = c / (100 E(z) * hrdrag), so sigma(D/rd) =
sigma_q * (D/rd) is EXACTLY proportional to 1/hrdrag while sigma_q -- the
dimensionless AP precision -- is untouched. Both are exact identities, so these
are equality tests, not tolerance tests.

Regression guard for a parameter that was INERT: `_to_bao_cosmo_params` fixes h
and omega_b, CLASS derived r_drag from Omega_m alone, and the sampled hrdrag
reached only `info["rd"]`, which nothing read. Varying it 90 -> 110 gave
byte-identical sigma; every BAO training set samples it over 10-1000 against
labels flat in it to four decimals.

NB the first fix attempt mutated `template.*_over_rd_fid` and PASSED an
isolated check while still being wrong end-to-end -- desilike recomputes those
attributes on every pipeline evaluation. So this test drives the full public
entry point, not the template.
"""
import sys
from pathlib import Path
import numpy as np
import pytest

_BAO = Path(__file__).resolve().parents[2] / "bao"


def _load_bao(name):
    """Import a bao/ module BY PATH, never via sys.path.

    `bao/` and `shapefit/` both define core, mcmc, fourier_space,
    desi_reference, comparison_plots, model and three more -- nine colliding
    names -- so putting either on sys.path silently shadows the other's.
    Putting `bao/` on it here made `bao/mcmc.py:56`'s bare
    `from desi_reference import _recon_sigmas` resolve to SHAPEFIT's module,
    which has no such name, and took down three unrelated tests. The symptom
    never names the collision: elsewhere the same clash surfaced as a GLIBCXX
    library error. `shapefit/core.py:_load_bao_module` exists for this reason.

    Registered under a `bao_` prefix so it cannot collide in sys.modules either.
    """
    import importlib.util
    key = f"bao_{name}"
    if key in sys.modules:
        return sys.modules[key]
    spec = importlib.util.spec_from_file_location(key, _BAO / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    spec.loader.exec_module(mod)
    return mod

C_KMS = 299792.458


@pytest.fixture(scope="module")
def mods():
    return _load_bao("core"), _load_bao("config_space")


def test_sigma_scales_as_inverse_hrdrag(mods):
    core, cc = mods
    bundle = cc.load_bundle("LRG2")
    hs = np.array([90.0, 99.08, 110.0, 500.0])
    sig, sq = [], []
    for h in hs:
        s = cc.bundle_fisher_sigmas("LRG2", bundle=bundle,
                                    cosmology={"Om": 0.3152, "hrdrag": float(h)})
        sig.append(s["DH_over_rs"])
        sq.append(s["DH_over_rs"] / s["DH_over_rd_fid"])   # dimensionless
    sig, sq = np.array(sig), np.array(sq)

    slope = np.polyfit(np.log(hs), np.log(sig), 1)[0]
    assert slope == pytest.approx(-1.0, abs=1e-6), (
        f"sigma(D/rd) must go as 1/hrdrag exactly; slope={slope:.6f}. "
        f"A slope of 0 means hrdrag is inert again (S103).")

    assert np.allclose(sq, sq[0], rtol=1e-10), (
        f"sigma_q is dimensionless and must NOT depend on hrdrag: {sq}")


def test_fid_distance_matches_analytic(mods):
    core, cc = mods
    z, Om = 0.706, 0.3152                       # LRG2
    E = np.sqrt(Om * (1 + z) ** 3 + (1 - Om))
    bundle = cc.load_bundle("LRG2")
    for h in (90.0, 99.08, 500.0):
        s = cc.bundle_fisher_sigmas("LRG2", bundle=bundle,
                                    cosmology={"Om": Om, "hrdrag": h})
        analytic = C_KMS / (100.0 * E * h)
        assert s["DH_over_rd_fid"] == pytest.approx(analytic, rel=2e-4), (
            f"hrdrag={h}: DH/rd={s['DH_over_rd_fid']:.4f} vs analytic "
            f"{analytic:.4f}")
