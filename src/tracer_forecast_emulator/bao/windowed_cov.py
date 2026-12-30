"""Windowed Gaussian covariance from cached thecov survey kernels.

The production Gaussian covariance (`ObservablesCovarianceMatrix`) carries no
window at all -- desilike has no window handling in it, as the note above
`C_gauss_arr` in shapefit/core.py records. That omission is worth
**1.7-3.8x on the diagonal, monotonic in n̄P₀**, and ~30% in σ. The windowed
construction reproduces DESI's nearest-neighbour correlation to 3-14% on all
six tracers where the unwindowed one has essentially none, which is shape
rather than scale.

This module turns the cached kernels into that covariance.

Two grids, and the difference matters:

    kernel grid   0.0125  0.0175 | 0.0225 ... 0.1975      38 bins
    fit grid                     | 0.0225 ... 0.1975      36 bins
                  ^^^^^^^^^^^^^^ discarded

thecov miscounts the FIRST bin of its own k enumeration, so the kernels are
built below the fit range and the fit bins are sliced out. The covariance is
assembled on all 38 bins -- elements involving the discarded pair are computed
and then dropped, which is right because those k are not in the data vector.

Frame-fixing and the shot-noise rescale. Kernels cost 1-8 h apiece, so
one set per tracer at N=1.0 is frame-fixed across the design box. Freezing them
OUTRIGHT is not viable. Measured against kernels actually built at each density, frozen
kernels cost -67% to +20% in sigma for QSO and -41% to +18% for ELG2, because a
shot-noise-dominated covariance scales as (1/n̄)^2 and frozen kernels hold n̄ at
DR1 everywhere. It is worst exactly where the density axis matters most, and it
is monotonic in N -- the one axis the emulator exists to model.

What is frozen is separable, though. thecov builds each kernel term from a PAIR
of W_ij catalogues (geometry.py `C00exp`): terms 0-8 are W22xW22 (cosmic
variance), 9-13 are W22xW12 (mixed), 14 is W12xW12 (shot noise). The covariance
is then normalised by I22^2, which leaves the cosmic-variance block with no
density dependence at all -- correct, cosmic variance does not care about n̄ --
and the other two carrying one and two powers of I12/I22, which IS the FKP shot
noise. So rescaling the three blocks by (1, r, r^2), with r the shot-noise ratio
between the design point and the fiducial, restores the density dependence
exactly and leaves only the window SHAPE frozen. Randoms-derived, no free
parameters, microseconds per design point.

Normalisation. thecov cannot know what normalisation the supplied `P` is
on: it normalises the covariance by its own `I('22')`, a PARTICLE sum over the
randoms, while DESI's estimator normalises by the MESH quantity of 2024 II
Eq. (10.5). The package exposes `pk_renorm` for exactly this and sets it itself
only via `load_pypower`; we set theory multipoles directly, so at its default 1
the covariance would carry a shot noise 0.57-0.79x of DESI's. `_desi_shot_renorm`
sets it so that the shot noise is that of DESI's own estimator, tabulated from the
galaxy and random catalogs (`data/{release}/shot_noise/`).
The cosmic-variance term is untouched by it, which is why the effective volume
was never the problem: ours/DESI is 0.92-1.14, mean 1.02.

Residual after the rescale, against per-density kernels on all six tracers
across their full boxes, worst corner of each:

    QSO 1.4%   LRG2 4.4%   LRG3 11.5%   ELG2 13.7%    covariance diagonal
    QSO 0.7%   LRG2 3.0%   LRG3  8.2%   ELG2  7.8%    after Fisher compression

Quote the first row: the compression is about twice as forgiving as the
covariance. The residual tracks the DISPERSION of w_FKP rather than its mean, so
the two steep-n(z) bins are the worst and the near-uniformly-weighted sparse
ones are near-exact -- QSO's rescaled covariance agrees with the true kernels
better than two independent kernel runs agree with each other. Shortening the
lever with kernels at a second density would take ELG2/LRG3 to ~2%; interpolating
kernels in N is worse than either (7-22%).
"""
from __future__ import annotations

import logging
import pickle
from typing import Dict, Sequence, Tuple

import numpy as np

# Geometry cache. The kernels and the randoms-derived I integrals are
# cosmology-INDEPENDENT, so loading them per cosmology would dominate the
# generator (the randoms read alone is ~10 s for LRG1 and far worse for BGS's
# 37M). Only the P contraction is redone per cosmology, and that is milliseconds.
#
# Keyed by (tracer, n_factor, kernel_kmin) and deliberately unbounded: a
# generation run works one tracer at a time, so this holds one entry. If a
# caller ever cycles tracers, the randoms make each entry large -- call
# `clear_cache()` between them.
_GEOM_CACHE: Dict[Tuple[str, float, float], object] = {}


def clear_cache() -> None:
    """Drop cached geometries (they hold the randoms catalogues) and window
    matrices. Both are per-tracer, so a caller cycling tracers resets both."""
    _WM_CACHE.clear()
    _GEOM_CACHE.clear()


# BAO sample names, for the bins shapefit does not carry (LRG3_ELG1 is BAO-only,
# and shapefit bins 0.8<z<1.1 as LRG3 instead). Kept here rather than imported
# from config_space to avoid a circular import through core.
_BAO_SAMPLE = {
    "BGS":       "BGS_BRIGHT-21.5_GCcomb_z0.1-0.4",
    "LRG1":      "LRG_GCcomb_z0.4-0.6",
    "LRG2":      "LRG_GCcomb_z0.6-0.8",
    "LRG3_ELG1": "LRG+ELG_LOPnotqso_GCcomb_z0.8-1.1",
    "ELG2":      "ELG_LOPnotqso_GCcomb_z1.1-1.6",
    "QSO":       "QSO_GCcomb_z0.8-2.1",
}


def _load_geometry(tracer_bin: str, n_factor: float, kernel_kmin: float,
                   fit_kmin: float, kmax: float, dk: float,
                   analysis: str = "shapefit", omega_m=None, w0=None, wa=None,
                   omega_k=None, placement=None, data_release: str = "dr1"):
    """Cached SurveyGeometry with its randoms-derived numbers and the grid verified.

    DR1's come from the randoms themselves. Any other release's come from its survey
    integrals (`_attach_survey_integrals`), so its catalogues are not needed here.

    `omega_m` alone resolves a flat-LCDM kernel; with `w0`/`wa` a flat w0waCDM
    one; with `omega_k` and `placement` a curved one (`util.thecov_kernel_path`
    keeps them apart)."""
    # `analysis` and the GRID belong in the key. Without them a second request
    # for the same tracer from a different analysis or kmax is served the first
    # cached geometry -- which produced a false "identical covariance" result
    # when the bao kmax=0.30 kernel was compared against the shapefit kmax=0.20
    # one in the same process.
    # A kernel's density has to be checked by USING it, not by inspecting it:
    # a combined-bin kernel built from the raw `NX` column (each object's
    # PARENT density, <nP0> = 1.480 where DESI's own weights imply 2.823)
    # passes every structural check and returns plausible sigmas.
    # `thecov_kernels._load_randoms` takes the density from WEIGHT_FKP.
    # omega_m is in the key for the same reason `analysis` and the grid
    # are: without it a request for true-Omega_m kernels is served the cached
    # FIDUCIAL geometry, and the frozen-vs-true comparison compares a file to
    # itself and reports zero error -- the one answer this measurement must not
    # be able to fake.
    key = (tracer_bin, float(n_factor), float(kernel_kmin), str(analysis),
           float(fit_kmin), float(kmax), float(dk),
           None if omega_m is None else float(omega_m),
           None if w0 is None else float(w0), None if wa is None else float(wa),
           None if omega_k is None else float(omega_k), placement, str(data_release))
    if key in _GEOM_CACHE:
        return _GEOM_CACHE[key]

    from tracer_forecast_emulator.util import thecov_kernel_path
    from tracer_forecast_emulator.bao.thecov_kernels import _load_randoms, validate_kernel_grid

    path = thecov_kernel_path(tracer_bin, n_factor, kernel_kmin, analysis, kmax,
                              omega_m, w0=w0, wa=wa, omega_k=omega_k, placement=placement,
                              data_release=data_release)
    if not path.exists():
        raise FileNotFoundError(
            f"no {data_release} window kernels for {tracer_bin} at N={n_factor}"
            f"{'' if omega_m is None else f', Omega_m={float(omega_m):.4f}'}"
            f"{'' if w0 is None else f', w0={float(w0):.4f}, wa={float(wa):.4f}'}"
            f"{'' if omega_k is None else f', Omega_k={float(omega_k):+.4f} ({placement})'} on "
            f"the kmin={kernel_kmin} grid: {path}. Generate them with "
            f"scripts/nersc_thecov_kernels.sh -- they are a data dependency, "
            f"not something this can compute on demand. Cost is NOT uniform: "
            f"LRG2 at Omega_m=0.5 took 1.8 h, QSO at 0.2 projects to ~21.6 h, "
            f"because the comoving box grows as Omega_m falls.")

    with open(path, "rb") as _f:          # context manager: these are 16-590 MB
        g = pickle.load(_f)               # and a sweep leaks one handle per tracer
    # The pickle drops these three; every consumer has had to reattach them.
    if not hasattr(g, "logger"):
        g.logger = logging.getLogger("SurveyGeometry")
    if not hasattr(g, "tqdm"):
        # The real one, not a stub: thecov uses it BOTH as an iterator wrapper
        # (compute_window_kernels) and as a context manager with .update()
        # (compute_cartesian_ffts), and a lambda that handles only the first
        # fails on the second with a confusing signature error.
        from tqdm import tqdm as _tqdm
        g.tqdm = _tqdm
    validate_kernel_grid(g, fit_kmin, kmax, dk, label=path.name, strict=True)

    W = np.asarray(g.WinKernel)
    # thecov fills WinKernel one k-bin ROW at a time and uses NaN as the
    # "not computed yet" sentinel, so a row's [0,0,0] tells you whether the
    # BUILD got that far.
    todo = int((~np.isfinite(W[:, 0, 0, 0])).sum())
    if todo:
        raise RuntimeError(
            f"{path.name}: {todo}/{W.shape[0]} rows uncomputed -- a partial "
            f"checkpoint, not finished kernels.")
    # ...but that row check cannot see a TRANSFER truncated mid-array, which
    # leaves a row whose first element is finite and the rest NaN. Transfers
    # can truncate silently, with neither the file size nor an
    # apparently-successful SFTP session catching it, and the resulting partial
    # kernel contracts into a finite, WRONG covariance. The NERSC-side guard in
    # nersc_thecov_kernels.sh already tests the whole array; this is the same
    # test on the receiving end, ~0.3 s against a 20-40 s load.
    if not np.isfinite(W).all():
        n_bad = int((~np.isfinite(W)).sum())
        raise RuntimeError(
            f"{path.name}: {n_bad} non-finite entries with every row started -- "
            f"consistent with a TRUNCATED TRANSFER rather than a partial build. "
            f"Re-fetch with `rsync -aP` (it resumes) and check md5 against the "
            f"NERSC copy; do not contract this.")

    if data_release != "dr1":
        if float(n_factor) != 1.0:
            raise ValueError(f"{data_release} kernels exist at N=1.0 only, not {n_factor}")
        _attach_survey_integrals(g, tracer_bin, data_release)
    elif not hasattr(g, "_randoms"):
        # shapefit's `compare_to_desi` cannot be imported from bao/ (its
        # `fourier_space` resolves to bao's, S-note in shapefit/core.py) and has
        # no LRG3_ELG1 entry -- that bin is BAO-only. Fall back to the BAO
        # sample map, which config_space._BUNDLES already defines.
        try:
            from tracer_forecast_emulator.shapefit.compare_to_desi import _DESI_SAMPLE
        except Exception:
            _DESI_SAMPLE = _BAO_SAMPLE
        if tracer_bin not in _DESI_SAMPLE:
            _DESI_SAMPLE = {**_BAO_SAMPLE, **_DESI_SAMPLE}
        import re
        from tracer_forecast_emulator.bao import fkp_analytic_cov as fac
        m = re.match(r"(.+)_GCcomb_z([\d.]+)-([\d.]+)$", _DESI_SAMPLE[tracer_bin])
        cat, _ = _load_randoms(str(_LSS_DIR), m.group(1), float(m.group(2)),
                               float(m.group(3)), fac.fkp_p0_for(tracer_bin),
                               float(n_factor), alpha_from_data=False)
        g._randoms = cat
    # Force the one randoms-derived quantity the contraction needs, so it is
    # cached on the object: _build_covariance_survey normalises by I('22')**2.
    g.I("22")

    # Pristine kernels. The shot-noise rescale rebinds g.WinKernel to a modified
    # copy on every call, so the unmodified array has to be kept somewhere that
    # rebinding cannot reach -- otherwise the second design point would rescale
    # the first one's output and the error would compound silently.
    g._winkernel_fid = W

    _GEOM_CACHE[key] = g
    return g


def _attach_survey_integrals(g, tracer_bin: str, data_release: str, path=None) -> None:
    """Give `g` the numbers the contraction needs from the randoms, without the randoms.

    They are I_ij and the (NX, WEIGHT) and (NX, z, WEIGHT) histograms.
    `survey/nersc_make_survey_integrals.py` writes them where the catalogs are. The tests
    check them against the randoms. The shot noise is separate (`desi_shot_noise`).

    The file has to describe the catalogue the kernels came from. Three things tie them:
    alpha, the FKP pivot, and I22, which is the kernels' own W22 at k = 0.
    """
    from tracer_forecast_emulator.bao.fkp_analytic_cov import fkp_p0_for
    from tracer_forecast_emulator.util import reference_table_path

    if path is None:
        path = reference_table_path(data_release, "survey_integrals",
                                    f"{tracer_bin}_survey_integrals.npz")
    with np.load(path) as f:
        d = {k: f[k] for k in f.files}
    p0, i22 = float(d["fkp_p0"]), float(d["I22"])
    ties = {"alpha": float(d["alpha"]) / g.alpha,
            "FKP P0": p0 / fkp_p0_for(tracer_bin, data_release),
            "I22": i22 / abs(complex(np.asarray(g._W["22"])[0, 0, 0]))}
    bad = {k: v for k, v in ties.items() if not abs(v - 1.0) < 1e-5}
    if str(d["label"]) != tracer_bin or bad:
        raise ValueError(f"{path} ({d['label']}) does not match {data_release}'s {tracer_bin} "
                         f"kernels; file/kernel ratios off by more than 1e-5: {bad}")

    integrals = {k[1:]: float(d[k]) for k in ("I22", "I44", "I34", "I24")}
    g.I = lambda W: integrals[W.lower().lstrip("iw")]
    g._nx_hist = (d["nx"], d["nx_weight"], p0)
    g._nxz_hist_cache = (d["nxz_nx"], d["nxz_z"], d["nxz_weight"], p0)
    g._nx_hist_gnf = g._nxz_hist_gnf = 1.0


from pathlib import Path as _Path
_LSS_DIR = _Path.home() / "data" / "desi" / "lss_dr1"

_NX_HIST_BINS = 2000
_NXZ_HIST_BINS = (400, 200)   # (NX, z) -- see `_nxz_hist`


def _random_redshifts(g):
    """Recover each random's z from its FIDUCIAL comoving distance.

    `_load_randoms` keeps only POSITION/WEIGHT/WEIGHT_FKP/NZ -- no Z column --
    but it BUILT the positions as chi_fid(z) * n_hat, so |POSITION| is chi_fid
    and inverting the (monotonic) chi_fid recovers z exactly. Doing it here
    rather than adding a column keeps `thecov_kernels` untouched, which matters:
    that module runs on NERSC against a different environment, and its kernels
    are already on disk.

    Units cancel -- the same `DESI().comoving_radial_distance` is used forward
    (there) and backward (here), so whatever convention it returns is consistent.
    """
    from cosmoprimo.fiducial import DESI
    pos = np.asarray(g._randoms["POSITION"], dtype=np.float64)
    chi = np.sqrt((pos ** 2).sum(axis=1))
    zg = np.linspace(0.0, 5.0, 5001)
    chig = np.asarray(DESI().comoving_radial_distance(zg), dtype=np.float64)
    return np.interp(chi, chig, zg)


def _nz_jacobian(z, cosmo):
    """dV_fid/dV_new at each z: the factor a COMOVING density picks up.

    `NZ` in the catalogue is dN/dV measured in the fiducial frame. The same
    galaxies in another cosmology fill a different comoving volume, so

        n_new(z) = n_fid(z) * (dV_fid/dz) / (dV_new/dz),
        dV/dz proportional to D_M^2 dchi/dz,

    which is what this returns. It is NOT a scalar: the ratio varies across a
    tracer's own z range, and across tracers it spans 1.23 (BGS) to 2.28 (QSO)
    at Omega_m = 0.1. That z dependence is exactly why `n_factor`'s machinery
    cannot absorb a cosmology change -- see `_shotnoise_ratio`.

    Written as (D_M,f/D_M,n)^2 * (dchi_f/dchi_n) so the D_M^2 -> 0 limit at
    z = 0 stays finite instead of going 0/0. D_M is chi in a flat background;
    cosmoprimo computes the two separately (they agree to ~2e-7), so a flat
    cosmology uses chi and gives exactly what it always has.
    """
    from cosmoprimo.fiducial import DESI
    zg = np.linspace(1e-4, 5.0, 5001)

    def _dm_dchi(c):
        chi = np.asarray(c.comoving_radial_distance(zg), dtype=np.float64)
        dm = (chi if c["Omega_k"] == 0 else
              np.asarray(c.comoving_angular_distance(zg), dtype=np.float64))
        return dm, np.gradient(chi, zg)

    dm_f, dchi_f = _dm_dchi(DESI())
    dm_n, dchi_n = _dm_dchi(cosmo)
    jac = (dm_f / dm_n) ** 2 * (dchi_f / dchi_n)
    return np.interp(np.asarray(z, dtype=np.float64), zg, jac)


def _zrange(tracer_bin: str):
    """(zmin, zmax) for a tracer bin, from the same sample map the kernels use."""
    import re
    try:
        from tracer_forecast_emulator.shapefit.compare_to_desi import _DESI_SAMPLE
        smap = {**_BAO_SAMPLE, **_DESI_SAMPLE}
    except Exception:
        smap = dict(_BAO_SAMPLE)
    m = re.match(r"(.+)_GCcomb_z([\d.]+)-([\d.]+)$", smap[tracer_bin])
    return float(m.group(2)), float(m.group(3))


def _cv_volume_factor(tracer_bin: str, cosmo) -> float:
    """V_fid / V_new -- the cosmic-variance blocks' cosmology rescale.

    Blocks 0-8 (W22xW22) carry no DENSITY after the I22^2 division, but
    they do carry the survey GEOMETRY, frozen at the fiducial. A Gaussian
    covariance goes as 1/V, so at another cosmology they are wrong by V_fid/V_new.

    Verified against kernels actually built at Omega_m = 0.20 and 0.50 (LRG2),
    not merely fitted to it: the median true/frozen ratio of those blocks is
    0.8075 and 1.3672 against a predicted 0.8000 and 1.3383 (0.9% and 2.2%), and
    it is FLAT in k -- per-k-bin medians span 0.759-0.837 and 1.287-1.499 with no
    tilt, a scatter consistent with the 5000-mode Monte-Carlo floor of
    +-8-13% in the worst eigendirection. Flatness is what matters: a k-TILT
    is worse than an amplitude error, because the sigma
    compression hides it.

    Shell volume only -- the area fraction is common to both and cancels.
    """
    from cosmoprimo.fiducial import DESI
    z1, z2 = _zrange(tracer_bin)

    def _v(c):
        chi = np.asarray(c.comoving_radial_distance([z1, z2]), dtype=np.float64)
        return float(chi[1] ** 3 - chi[0] ** 3)

    return _v(DESI()) / _v(cosmo)


def _nxz_hist(g, tracer_bin: str, geom_n_factor: float = 1.0):
    """(nx, jz_index, weight) cells for the cosmology-aware ratio.

    `geom_n_factor` is what `g`'s own NZ column is ALREADY scaled by, because
    `_load_geometry` reattaches the randoms at the geometry's own n_factor. It
    is 1.0 for every frozen-kernel path -- those load the fiducial geometry --
    and n_factor for the joint-corner branch, whose kernels were built at that
    density. Dividing it out recovers the raw NX the ratio is defined on.

    The 1-D `_nx_hist` compresses the randoms in NX alone, which is only valid
    because `n_factor` scales every object identically. A cosmology rescales
    NZ by a z-DEPENDENT factor, so z has to survive the compression: this is
    the same trick one dimension up, over (NX, z).

    Kept separate from `_nx_hist` on purpose. The fiducial path must stay
    bit-identical -- every kernel on disk and every stored label came through
    it -- and a 2-D binning of the same randoms does not reproduce
    a 1-D one exactly.
    """
    if getattr(g, "_nxz_hist_gnf", None) not in (None, float(geom_n_factor)):
        raise RuntimeError(
            f"_nxz_hist cached at geom_n_factor="
            f"{g._nxz_hist_gnf} but asked for {float(geom_n_factor)}. One "
            f"geometry has ONE density, so this means a cache key collided.")
    if not hasattr(g, "_nxz_hist_cache"):
        from tracer_forecast_emulator.bao import fkp_analytic_cov as fac
        nx = (np.asarray(g._randoms["NZ"], dtype=np.float64)
              / float(geom_n_factor))
        wt = np.asarray(g._randoms["WEIGHT"], dtype=np.float64)
        z = _random_redshifts(g)
        nb_x, nb_z = _NXZ_HIST_BINS
        ex = np.linspace(nx.min(), nx.max(), nb_x + 1)
        ez = np.linspace(z.min(), z.max(), nb_z + 1)
        ix = np.clip(np.searchsorted(ex, nx, side="right") - 1, 0, nb_x - 1)
        iz = np.clip(np.searchsorted(ez, z, side="right") - 1, 0, nb_z - 1)
        flat = ix * nb_z + iz
        n = nb_x * nb_z
        w_sum = np.bincount(flat, weights=wt, minlength=n)
        nxw = np.bincount(flat, weights=wt * nx, minlength=n)
        zw = np.bincount(flat, weights=wt * z, minlength=n)
        keep = w_sum > 0
        g._nxz_hist_cache = (nxw[keep] / w_sum[keep], zw[keep] / w_sum[keep],
                             w_sum[keep], float(fac.fkp_p0_for(tracer_bin)))
        g._nxz_hist_gnf = float(geom_n_factor)
    return g._nxz_hist_cache


def _nx_hist(g, tracer_bin: str, geom_n_factor: float = 1.0):
    """(NX, summed WEIGHT, P0) of the randoms, compressed to a histogram in NX.

    Valid for any sum over randoms that depends on them only through NX, as I12 and
    I22 do. `geom_n_factor` is what `g`'s NZ column is already scaled by.
    """
    if getattr(g, "_nx_hist_gnf", None) not in (None, float(geom_n_factor)):
        raise RuntimeError(
            f"_nx_hist cached at geom_n_factor={g._nx_hist_gnf} but asked for "
            f"{float(geom_n_factor)}; a geometry cache key must have collided.")
    if not hasattr(g, "_nx_hist"):
        from tracer_forecast_emulator.bao import fkp_analytic_cov as fac
        nx = (np.asarray(g._randoms["NZ"], dtype=np.float64)
              / float(geom_n_factor))
        wt = np.asarray(g._randoms["WEIGHT"], dtype=np.float64)
        nb = _NX_HIST_BINS
        edges = np.linspace(nx.min(), nx.max(), nb + 1)
        idx = np.clip(np.searchsorted(edges, nx, side="right") - 1, 0, nb - 1)
        w_sum = np.bincount(idx, weights=wt, minlength=nb)
        nxw_sum = np.bincount(idx, weights=wt * nx, minlength=nb)
        keep = w_sum > 0
        g._nx_hist = (nxw_sum[keep] / w_sum[keep], w_sum[keep],
                      float(fac.fkp_p0_for(tracer_bin)))
        g._nx_hist_gnf = float(geom_n_factor)
    return g._nx_hist


def _shotnoise_ratio(g, tracer_bin: str, n_factor: float, cosmo=None,
                     n_ref: float = 1.0, geom_n_factor: float = 1.0) -> float:
    """FKP shot-noise ratio r = [I12/I22](n_factor) / [I12/I22](n_ref).

    Direction matters and is easy to invert: a SPARSER design point has MORE
    shot noise, so n_factor < n_ref gives r > 1 and the shot-noise blocks scale
    UP. (An earlier revision of this line had the ratio upside down; the code
    never did -- `_i22_over_i12` returns I22/I12, so the quotient below is this
    expression.)

    The one number the block rescale needs. I12 = sum w_FKP^2 W and
    I22 = sum NZ w_FKP^2 W over the randoms, with NZ = NX * n_factor and
    w_FKP = 1/(1 + NZ P0) RECOMPUTED at the design density -- reusing the
    catalogue's own weight column instead would make the rescale N-independent
    by construction, the trap `_load_randoms` documents for the kernels.

    `n_ref` is the density the KERNELS ON DISK were built at, and `r` rescales
    away from it. It is 1.0 for every frozen path -- those kernels are the
    fiducial ones -- and n_factor for the joint-corner branch, whose kernels
    were built at the design density already, leaving only the cosmology's
    density Jacobian to apply.

    `geom_n_factor` is what `g`'s NZ column is already scaled by; see
    `_nxz_hist`. With both at their defaults `g` must be the fiducial geometry,
    whose NZ column is the raw NX.

    alpha cancels in the ratio. The randoms enter only through (NX, WEIGHT), so
    they are compressed once into a weighted histogram in NX: the error is
    second order in the bin width (measured against the direct sum at 2e-9, 2000
    bins) and it turns a 10-37M-row reduction into a 2000-element one at every
    design point.
    """
    n_factor = float(n_factor)
    n_ref = float(n_ref)
    nx, w, p0 = _nx_hist(g, tracer_bin, geom_n_factor)

    if cosmo is None:
        return _i22_over_i12(nx, w, p0, n_ref) / _i22_over_i12(nx, w, p0, n_factor)

    # A cosmology rescales NZ by dV_fid/dV_new(z), so the density is no
    # longer a single multiplier and the 1-D compression above cannot express
    # it. Same algebra, one dimension up, with J(z) in the density but not in
    # the weights (`_i22_over_i12`). J = 1 reduces to the branch above exactly
    # (checked in the tests).
    #
    # The REFERENCE is (n_ref, J=1): the state the kernels on disk were built
    # in, and r rescales away from it. n_ref is 1 for the frozen paths and
    # n_factor for the joint corner.
    nx2, z2, w2, p02 = _nxz_hist(g, tracer_bin, geom_n_factor=geom_n_factor)
    jz = _nz_jacobian(z2, cosmo)
    return (_i22_over_i12(nx2, w2, p02, n_ref)
            / _i22_over_i12(nx2, w2, p02, n_factor, jz))


def _i22_over_i12(nx, w, p0: float, n_factor: float, jz=1.0) -> float:
    """I22/I12 over compressed randoms (NX, WEIGHT) at density n_factor.

        I22/I12 = sum(NZ t) / sum(t),  t = w w_FKP^2,  NZ = NX n_factor J(z)

    `n_factor` enters the FKP weight, w_FKP = 1/(1 + NX n_factor P0): a denser
    survey is weighted for its own density. J(z) does not. A
    cosmology change relabels the same galaxies; their weights are numbers in
    the catalogue, and n P0 is frame-invariant anyway (n gains J, a power
    spectrum in volume units loses it). Putting J into w_FKP with P0 unchanged
    would mix frames: at q'_iso 1.29 it moves r by up to 14% on the sparse bins.
    """
    t = w / (1.0 + nx * n_factor * p0) ** 2
    return n_factor * float((nx * jz * t).sum()) / float(t.sum())


_SHOT_NOISE_CACHE: Dict[Tuple[str, str], object] = {}


def desi_shot_noise(tracer_bin: str, n_factor: float = 1.0,
                    data_release: str = "dr1") -> float:
    """Shot noise of DESI's P(k) estimator for the bin, in Mpc^3/h^3.

    It is N / A with DESI 2024 II's Eq. (10.6) for N, on the galaxies' own weights,
    and Eq. (10.5) for A. `survey/make_shot_noise.py` tabulates it from the catalogs.
    At `n_factor` 1 it is what DESI publishes with its power spectra.

    `n_factor` enters through w_FKP alone. A sample `n_factor` times denser also has
    1/n_factor of the shot noise; `_shotnoise_ratio` applies that to the kernels.

    The pattern of the galaxies' completeness weights is the catalog's at every
    density. More fibers on a class would make its weights more even.
    """
    key = (tracer_bin, str(data_release))
    if key not in _SHOT_NOISE_CACHE:
        from scipy.interpolate import CubicSpline
        from tracer_forecast_emulator.bao.fkp_analytic_cov import fkp_p0_for
        from tracer_forecast_emulator.util import reference_table_path
        path = reference_table_path(data_release, "shot_noise",
                                    f"{tracer_bin}_shot_noise.csv")
        d = np.genfromtxt(path, delimiter=",", names=True)
        p0 = fkp_p0_for(tracer_bin, data_release)
        if not np.allclose(d["fkp_p0"], p0, rtol=1e-3):
            raise ValueError(f"{path} was made with P0={d['fkp_p0'][0]:g}, but the "
                             f"forecast weights {tracer_bin} with {p0:g}")
        nf = d["n_factor"]
        _SHOT_NOISE_CACHE[key] = (nf[0], nf[-1],
                                  CubicSpline(np.log(nf), np.log(d["shot_noise"])))
    lo, hi, spline = _SHOT_NOISE_CACHE[key]
    if not lo <= float(n_factor) <= hi:
        raise ValueError(f"{tracer_bin}: shot noise is tabulated for N in [{lo:g}, {hi:g}] "
                         f"times {data_release}'s, not {float(n_factor):g}")
    return float(np.exp(spline(np.log(float(n_factor)))))


def _desi_shot_renorm(g, tracer_bin: str, n_factor: float, geom_n_factor: float = 1.0,
                      data_release: str = "dr1") -> float:
    """`pk_renorm` that puts thecov's shot noise on `desi_shot_noise`, with alpha = 0.

    In thecov's own decomposition

        C(s) = CV + s*MIX + s^2*SHOT

    the cosmic-variance term is untouched, because `P` is already physical, so this is
    a shot-noise correction and not a covariance rescaling. thecov's shot noise is
    s (1 + alpha) I12/I22. The kernels carry I12/I22 at the design density, so s is
    DESI's shot noise times I22/I12, both without the explicit power of the density
    that `_shotnoise_ratio` applies. DESI's shot noise includes the randoms' part, so
    the caller sets thecov's alpha to 0.
    """
    nx, w, p0 = _nx_hist(g, tracer_bin, geom_n_factor)
    n_factor = float(n_factor)
    return (desi_shot_noise(tracer_bin, n_factor, data_release)
            * _i22_over_i12(nx, w, p0, n_factor) / n_factor)


def windowed_gaussian_cov(
    tracer_bin: str,
    pk_ext: np.ndarray,
    ells: Sequence[int],
    *,
    fit_kmin: float,
    kmax: float,
    dk: float,
    kernel_kmin: float = 0.01,
    n_factor: float = 1.0,
    frame_fixed: bool = True,
    true_omega_m=None,
    true_w0=None,
    true_wa=None,
    true_omega_k=None,
    true_placement=None,
    analysis: str = "shapefit",
    desi_shot_norm: bool = True,
    cosmo=None,
    data_release: str = "dr1",
) -> np.ndarray:
    """Windowed Gaussian covariance on the FIT grid.

    `pk_ext` is (3, n_ext): P0/P2/P4 on the KERNEL grid, not the fit grid.
    thecov assembles the full covariance and needs the theory at every bin it
    covers, including the padding bins that are then discarded. The caller owns
    that evaluation because it owns the theory calculator.

    `ells` is the OBSERVED set (0, 2); the model always supplies (0, 2, 4)
    because the Gaussian covariance of the monopole and quadrupole couples to
    the hexadecapole.

    `data_release` picks the survey: its kernels and its randoms-derived numbers.

    `n_factor` is the design point's density relative to that release's sample. With
    `frame_fixed` (the default) the fiducial N=1.0 kernels are used and their
    shot-noise blocks rescaled to that density -- see the module docstring for
    why, and for the residual. `frame_fixed=False` instead loads kernels built
    AT `n_factor`, which is exact but needs those kernels on disk (1-8 h each);
    it exists so the approximation can be scored against the real thing, and is
    the reference the rescale's residuals are measured against.

    `cosmo` makes the density rescale COSMOLOGY-aware. The kernels are
    frozen in the fiducial frame, so a design point at another cosmology has a
    comoving density off by dV_fid/dV_new(z) -- 1.6-5.3% at DR1's MAP, but 1.23x
    (BGS) to 2.28x (QSO) at Omega_m = 0.1, and the training box runs to
    Omega_m in [0.01, 0.99]. Passing the sample's cosmology folds that into the
    same shot-noise block rescale `n_factor` already uses. `None` (the default)
    means the fiducial frame and reproduces every earlier number exactly.

    ⚠ This fixes the SHOT NOISE only. Two cosmology dependencies remain:
      * terms 0-8 (W22xW22) are cosmic variance and carry the GEOMETRY, which
        deforms radially as chi(z) moves. No block rescale reaches that; it
        needs kernels rebuilt at the new cosmology (`thecov_kernels --omega-m`,
        with `--w0 --wa` for flat w0waCDM; hours per tracer, so a validation
        reference rather than a per-sample option).
      * `desi_shot_noise` is measured on the FIDUCIAL positions, in A's fixed
        10 Mpc/h cells. Its density follows `cosmo` through the same rescale as the
        kernels'; the patchiness A sees within a cell does not.

    `true_omega_m` loads kernels BUILT at that cosmology instead -- flat LCDM,
    flat w0waCDM with `true_w0`/`true_wa`, or curved with `true_omega_k` and
    `true_placement` (the radius the randoms were placed at: thecov's box is
    Euclidean, see `thecov_kernels._kernel_cosmology`). Their density is still the
    catalogue's fiducial-frame one, so `cosmo` must be the same cosmology: its
    J(z) is what puts the density in the kernels' frame.

    `desi_shot_norm` puts thecov's FKP shot noise on DESI's normalisation via
    `pk_renorm`. Leave it on: with it off the covariance carries a shot
    noise 0.57-0.79x of DESI's. It exists only so that A/B is still measurable.
    """
    import thecov.covariance as tc

    pk_ext = np.asarray(pk_ext, dtype=np.float64)
    if pk_ext.shape[0] != 3:
        raise ValueError(
            f"pk_ext must be (3, n_ext) for P0/P2/P4; got {pk_ext.shape}")

    if true_omega_m is not None and not frame_fixed:
        # THE FOURTH BRANCH: kernels built at BOTH axes -- this density AND
        # this Omega_m. The other three each pin one axis (`true_omega_m`
        # forces n=1.0 below; `frame_fixed=False` forces the fiducial cosmology
        # above), so only this branch measures the interior of the 2-D design
        # box rather than its edges.
        #
        # The rescale here is NOT "none". `thecov_kernels --n-factor` scales NZ
        # and recomputes w_FKP, and `--omega-m` moves the randoms' POSITIONS --
        # but `nz_raw` stays a comoving density in DESI's FIDUCIAL frame under
        # both, as for the geometry-only kernels below. So a joint
        # kernel arrives with the right density MULTIPLIER and the wrong density
        # FRAME, and what remains is the cosmology's J(z) alone, applied from an
        # n_ref of n_factor rather than 1.0.
        #
        # With `cosmo=None` that reduces to r = 1.0 exactly: kernels used as
        # built, frame uncorrected. That is the arm to compare against, not the
        # ground truth to score with -- scoring against it makes the true arm
        # differ from the frozen one in density as well as geometry, which
        # inflates every number by 2-5x.
        g = _load_geometry(tracer_bin, n_factor, kernel_kmin, fit_kmin, kmax, dk,
                           analysis, omega_m=true_omega_m, w0=true_w0, wa=true_wa,
                           omega_k=true_omega_k, placement=true_placement,
                           data_release=data_release)
        r = _shotnoise_ratio(g, tracer_bin, n_factor, cosmo=cosmo,
                             n_ref=n_factor, geom_n_factor=n_factor)
        if abs(r - 1.0) < 1e-12:
            g.WinKernel = g._winkernel_fid
        else:
            K = np.array(g._winkernel_fid, copy=True)
            K[:, :, 9:14, :] *= r
            K[:, :, 14, :] *= r * r
            g.WinKernel = K
    elif true_omega_m is not None:
        # Kernels built AT this Omega_m -- the ground truth the frozen
        # +Tier-1 approximation is scored against, the same role `frame_fixed
        # =False` plays on the density axis.
        #
        # `cosmo` applies here even though "the geometry already IS at this
        # cosmology". The POSITIONS are: that is what `thecov_kernels
        # --omega-m` moves. The DENSITY is not --
        # `_load_randoms` takes nz from the catalogue's WEIGHT_FKP, which is a
        # comoving density in DESI's FIDUCIAL frame and is untouched by the
        # cosmology argument. So without J(z) here the true arm carries
        # fiducial-frame density against off-fiducial geometry, and differs from
        # the frozen arm in BOTH -- when only the geometry is meant to vary.
        #
        # It matters most where the density does: without J(z), LRG2 (<nP0>
        # 3.67, cosmic-variance dominated) is subtly off and QSO (<nP0> 0.165,
        # shot-noise dominated) 7x worse.
        g = _load_geometry(tracer_bin, 1.0, kernel_kmin, fit_kmin, kmax, dk,
                           analysis, omega_m=true_omega_m, w0=true_w0, wa=true_wa,
                           omega_k=true_omega_k, placement=true_placement,
                           data_release=data_release)
        r = _shotnoise_ratio(g, tracer_bin, n_factor, cosmo=cosmo)
        if abs(r - 1.0) < 1e-12:
            g.WinKernel = g._winkernel_fid
        else:
            K = np.array(g._winkernel_fid, copy=True)
            K[:, :, 9:14, :] *= r
            K[:, :, 14, :] *= r * r
            g.WinKernel = K
    elif frame_fixed:
        g = _load_geometry(tracer_bin, 1.0, kernel_kmin, fit_kmin, kmax, dk,
                           analysis, data_release=data_release)
        r = _shotnoise_ratio(g, tracer_bin, n_factor, cosmo=cosmo)
        # `cosmo` drives BOTH halves of the cosmology correction, and it has
        # to: the shot-noise half ALONE makes the answer worse than neither,
        # because a larger volume lowers n-bar (shot noise up) and adds
        # modes (cosmic variance down), the frozen kernels miss both, and the two
        # partially cancel. Correcting one breaks the cancellation.
        v = 1.0 if cosmo is None else _cv_volume_factor(tracer_bin, cosmo)
        if abs(r - 1.0) < 1e-12 and abs(v - 1.0) < 1e-12:
            g.WinKernel = g._winkernel_fid
        else:
            # Terms 0-8 (W22xW22) are cosmic variance and carry NO density once
            # the I22^2 normalisation is applied, so they are deliberately left
            # alone; 9-13 (W22xW12) carry one power of the shot noise and 14
            # (W12xW12) two. Copy rather than scale in place -- `_winkernel_fid`
            # is shared across every design point in the run.
            K = np.array(g._winkernel_fid, copy=True)
            if v != 1.0:
                K[:, :, 0:9, :] *= v          # cosmic variance ~ 1/V
            K[:, :, 9:14, :] *= r
            K[:, :, 14, :] *= r * r
            g.WinKernel = K
    else:
        g = _load_geometry(tracer_bin, n_factor, kernel_kmin, fit_kmin, kmax, dk,
                           analysis, data_release=data_release)

    c = tc.GaussianCovariance(g)
    # BEFORE set_galaxy_pk_multipole: `pk_renorm` is what tells thecov which
    # normalisation the supplied P is on, and get_pk divides by it.
    if desi_shot_norm:
        c.alpha = 0.0           # DESI's shot noise already holds the randoms' part
        c.pk_renorm = _desi_shot_renorm(
            g, tracer_bin, n_factor,
            # The geometry carries n_factor exactly when it was LOADED at it,
            # which is `not frame_fixed` -- both the density-truth branch and
            # the joint corner. `true_omega_m` alone does not decide it: the
            # joint corner has it set and is loaded at n_factor.
            geom_n_factor=1.0 if frame_fixed else n_factor,
            data_release=data_release)
    c.set_kbins(kernel_kmin, kmax, dk)
    # has_shotnoise=False: our P0 is the theory multipole WITHOUT the 1/n̄ term,
    # which thecov adds itself from the randoms.
    c.set_galaxy_pk_multipole(pk_ext[0], 0, has_shotnoise=False)
    c.set_galaxy_pk_multipole(pk_ext[1], 2)
    c.set_galaxy_pk_multipole(pk_ext[2], 4)
    c.compute_covariance(ells=(0, 2, 4))

    b = lambda i, j: np.asarray(c.get_ell_cov(i, j).cov)
    blocks = [[b(min(i, j), max(i, j)) if i <= j else b(j, i).T for j in ells]
              for i in ells]
    C = np.block(blocks)
    # thecov's estimator is not exactly symmetric -- 1.1-6.8% across the six BAO
    # bins on this grid (BGS worst, ELG2 least), and 7.5% for LRG2 on
    # shapefit's. Symmetrising is standard, and is done here.
    #
    # It is NOT what makes the covariance positive definite. thecov's full
    # matrix, ells (0, 2, 4) on the padded kernel grid, has 3 negative
    # eigenvalues for LRG1 at fiducial N and Omega_m, and symmetrizing leaves
    # all 3; the other five tracers have none. What clears them is leaving out
    # the HEXADECAPOLE: `ells` (0, 2) is positive definite with or without the
    # padding bins, while (0, 2, 4) keeps all 3 negative eigenvalues once the
    # padding is gone. So adding ell = 4 to the fit would carry them into the
    # Fisher, and neither symmetrizing nor the fit-grid slice would save it.
    # With ells (0, 2), all six tracers are PD across 54 points spanning every
    # tracer's N box and Omega_m 0.20-0.50.
    #
    # The fit-grid slice below is there for a different reason: thecov miscounts
    # modes in the first bin of its own enumeration, which is why kernel_kmin
    # sits below fit_kmin.
    #
    # thecov's own health check runs on that full matrix, so the "not positive
    # definite" warning it prints for LRG1 is expected and does not describe
    # what reaches the likelihood.
    C = 0.5 * (C + C.T)

    n_ext = pk_ext.shape[1]
    off = int(round((fit_kmin + dk / 2 - (kernel_kmin + dk / 2)) / dk))
    n_fit = int(round((kmax - fit_kmin) / dk))
    if off < 1:
        raise ValueError(
            f"kernel_kmin={kernel_kmin} gives no padding below fit_kmin="
            f"{fit_kmin}; thecov's miscounted first bin would be in the fit "
            f"range")
    idx = np.concatenate([np.arange(off, off + n_fit) + b * n_ext
                          for b in range(len(ells))])
    return C[np.ix_(idx, idx)]


_WM_CACHE: Dict[tuple, object] = {}


def bao_fit_wmatrix(tracer_bin: str, kmax: float = 0.30, dk: float = 0.005,
                    fit_kmin: float = 0.02, apmode: str = "qparqper",
                    data_release: str = "dr1"):
    """DESI's window matrix on the BAO Fourier fit grid, ready for `wmatrix=`.

    `core.build_bao_likelihood` takes a wmatrix object rather than a tracer, so
    something has to know what the fit grid is before the likelihood that
    defines it exists. That grid is fixed by (fit_kmin, kmax, dk) and matches
    `observable.k` bin for bin -- the mismatch would not raise, it would
    convolve onto the wrong k and quietly rescale sigma.

    `projsout` follows the fit, not the tracer's window: an isotropic (qiso)
    bin fits the monopole alone, so asking for (0, 2) would build a matrix
    whose second half has no data vector to land on.
    """
    # Cached per PROCESS. The matrix depends only on (tracer, grid, apmode) --
    # nothing about the design point -- but `load_wmatrix` re-reads it from disk
    # on every call, which is most of the 25-34 s a cold generator worker spends
    # before its first sample (steady state is ~9 s). One entry is small next to
    # the kernels the same process already holds.
    key = (tracer_bin, float(kmax), float(dk), float(fit_kmin), str(apmode),
           str(data_release))
    hit = _WM_CACHE.get(key)
    if hit is not None:
        return hit

    from tracer_forecast_emulator.shapefit.window_matrix import load_wmatrix

    kout = np.arange(fit_kmin + dk / 2.0, kmax, dk)
    projsout = (0,) if apmode == "qiso" else (0, 2)
    wm = load_wmatrix(tracer_bin, kout, projsin=(0, 2, 4), projsout=projsout,
                      data_release=data_release)
    _WM_CACHE[key] = wm
    return wm
