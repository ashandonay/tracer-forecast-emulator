#!/usr/bin/env python
"""Validate the fiducial-coordinates forecast against references rebuilt at theta.

WHAT THIS ANSWERS
-----------------
The `fourier` labels mix frames: the thecov kernels and DESI's window matrix are
fiducial-coordinate geometry (randoms placed with fiducial distances) while P(k)
is in theta's own coordinates. Rebuilding the geometry at every cosmology is not
affordable, so `core.build_bao_likelihood(coords='fiducial')` (bao/§137) instead
forecasts in DESI's coordinates, where the frozen geometry is exact and theta
enters through q' = D_theta / D_fid. This scores both against the one forecast
that is exact by construction: the survey geometry rebuilt at theta (bao/§136).

THE ARMS
--------
Per (tracer, point), at the tracer's z_eff and DR1 N, all through the production
likelihood (b1, dbeta, Sigmas, pcs broadband varied):

    prod  theta coordinates, fiducial kernels and window      <- `fourier` labels
    fid   coords='fiducial' (core): q' centring, the remapped
          covariance, the smooth part held at q'               <- `fourier_fidcoords`
    ref   kernels AND window rebuilt at theta (randoms placed with theta's
          distances), theta coordinates, q = 1, 'fog-damping'  <- reference

The reference carries DESI's fiducial-unit analysis choices into theta's units
(bao/§136): the fit range is the bins inside [0.02, 0.30] / q'_iso in true k,
and its broadband is the fid arm's own basis (one pole vector per varied al*
node, fiducial units) mapped into theta's coordinates exactly with the inverse
AP map and the amplitude jac = 1/(q'_par q'_per^2), with the fid arm's priors.
Its physical columns are finite differences of the rebuilt likelihood.

`fidM` is the fid arm cut to the true-k range the reference can see, k_fid <=
kmax_ref * q'_iso. It differs from `fid` only when q'_iso < 1 and the reference
kernels end at 0.30; a kmax 0.36 build, where one exists, removes the need.

Every arm is scored at l = 0, 2 (DESI's data vector) and, with the hexadecapole
added to every arm's data vector, l = 0, 2, 4: the fiducial-unit cut is
mu-dependent in true k, so the two coordinate systems truncate the l = 2
information differently, and l = 4 removes that from the comparison
(bao/§136). The hexadecapole gets no broadband of its own. Isotropic (qiso)
bins fit the monopole alone, so l is moot there.

CURVATURE
---------
thecov's FFT box is Euclidean, so a curved theta has no exact reference. Its
points (C, D) are scored once per placement of the randoms, at radius chi(z)
or D_M(z) (`thecov_kernels._kernel_cosmology`); the two references bracket the
curved geometry, and their spread is the reference's own uncertainty. The
bracket is tight only where D_M/chi stays near 1 across the shell, which in the
tempered base_omegak prior is BGS (<= 0.4%; 1.6% at LRG2, 4% at ELG2).

INPUTS
------
Per (tracer, point[, placement]) the reference needs two builds, both data
dependencies:
- kernels: `thecov_kernels.py --omega-m OM [--w0 W0 --wa WA | --omega-k OK
  --placement chi|dm]` (hours per point; a complete `_kmodes1000` build is
  preferred over the standard name, which for some points is a partial
  5000-mode checkpoint);
- the window: `fid_frame_check.py build-window` (minutes).
`list` shows what is on disk; `score` skips what is missing.

Usage (from bao/, emulator env):
    python fid_frame_check.py list
    python fid_frame_check.py null --tracers LRG2 BGS
    python fid_frame_check.py build-window --points B --tracers LRG2
    python fid_frame_check.py score --points Om0.2 B --tracers LRG2 ELG2
    python fid_frame_check.py score --points C D --tracers BGS
    python fid_frame_check.py plot
"""
from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import argparse
import contextlib
import json
import pickle
import sys
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tracer_forecast_emulator.bao import core  # noqa: E402
import numpy as np  # noqa: E402
from tracer_forecast_emulator.bao import fourier_space as fs  # noqa: E402
from tracer_forecast_emulator.bao import windowed_cov as wc  # noqa: E402
from tracer_forecast_emulator.bao import frozen_kernel_check as fkc  # noqa: E402
from tracer_forecast_emulator.bao import thecov_kernels as tk  # noqa: E402
from tracer_forecast_emulator.shapefit import window_matrix as wmod  # noqa: E402
import util as _util  # noqa: E402
from tracer_forecast_emulator import util as _pkg_util  # noqa: E402
from util import (get_tracer_config, logs_dir, ntracers, plots_dir,  # noqa: E402
                  thecov_kernel_path, tracer_area)

KMAX = fkc.KMAX_COV
DK = 0.005
FIT_KMIN = 0.02
# A reference at q'_iso < 1 needs kernels past 0.30: the fiducial-unit cut
# reaches 0.30 / q'_iso in theta's k.
KMAX_LONG = 0.36
PLACEMENTS = ("chi", "dm")


class Point(NamedTuple):
    om: float
    w0: float | None = None
    wa: float | None = None
    ok: float | None = None

    @property
    def curved(self):
        return self.ok is not None

    def label(self):
        s = f"Omega_m = {self.om:.4f}"
        if self.w0 is not None:
            s += f", w0 = {self.w0:.4f}, wa = {self.wa:.4f}"
        if self.ok is not None:
            s += f", Omega_k = {self.ok:+.4f}"
        return s


# The validation points (bao/§135-§137). A and B are draws from the DR1-tempered
# base_w_wa prior (T = 2) at its 99.9th and ~99.99th percentile in BGS q'_par;
# T is a typical draw from it. C and D are the BGS q'_par extremes of 3000 draws
# from the base_omegak prior (T = 4): closed at the 99.9th percentile, open at
# the 0.1th.
POINTS = {
    "Om0.5": Point(0.5),
    "Om0.2": Point(0.2),
    "T": Point(0.2866, -1.1540, -0.2046),
    "A": Point(0.2266, -1.9109, 1.5546),
    "B": Point(0.2088, -2.2418, 1.7052),
    "C": Point(0.2966, ok=-0.2275),
    "D": Point(0.3143, ok=0.2870),
}
GRID_TRACERS = ["BGS", "LRG2", "LRG3_ELG1", "ELG2"]
ELL_SETS = {"02": (0, 2), "024": (0, 2, 4)}


def _parse_point(spec):
    """A POINTS name, OM, OM:W0:WA, or OM:ok=OK."""
    if spec in POINTS:
        return spec, POINTS[spec]
    parts = spec.split(":")
    try:
        if len(parts) == 2 and parts[1].startswith("ok="):
            return spec, Point(float(parts[0]), ok=float(parts[1][3:]))
        v = [float(x) for x in parts]
    except ValueError:
        v = []
    if len(v) == 1:
        return spec, Point(v[0])
    if len(v) == 3:
        return spec, Point(*v)
    raise argparse.ArgumentTypeError(
        f"{spec!r}: a name in {list(POINTS)}, OM, OM:W0:WA or OM:ok=OK")


def _placements(pt, wanted):
    """The placements a point is scored at: each of `wanted` if curved, else one."""
    return list(wanted) if pt.curved else [None]


# ---------------------------------------------------------------------------
# the reference's geometry: rebuilt kernels and the theta-placed window
# ---------------------------------------------------------------------------
def _kernels_complete(path):
    if not path.exists():
        return False
    try:  # a build in progress rewrites its resume file
        W = pickle.load(open(path, "rb")).WinKernel
    except Exception:
        return False
    return W is not None and np.ndim(W) == 4 and not np.isnan(np.asarray(W)[:, 0, 0, 0]).any()


def reference_kernels(tracer, pt, qiso, placement=None):
    """(path, kmax) of the reference kernels for this point, or (None, None)."""
    for kmax in ((KMAX_LONG, KMAX) if qiso < 1 else (KMAX,)):
        std = thecov_kernel_path(tracer, 1.0, fkc.KERNEL_KMIN, "bao", kmax, pt.om,
                                 w0=pt.w0, wa=pt.wa, omega_k=pt.ok, placement=placement)
        for p in (std.with_name(std.stem + "_kmodes1000.npz"), std):
            if _kernels_complete(p):
                return p, kmax
    return None, None


@contextlib.contextmanager
def _kernel_file(chosen):
    """Requests for `chosen`'s standard name resolve to `chosen` (a
    `_kmodes1000` build lives beside the name `thecov_kernel_path` gives)."""
    stem = chosen.stem.replace("_kmodes1000", "")
    origs = {m: m.thecov_kernel_path for m in (_util, _pkg_util)}

    def wrap(orig):
        def path(*a, **kw):
            q = orig(*a, **kw)
            return chosen if q.stem == stem else q
        return path

    for m, orig in origs.items():
        m.thecov_kernel_path = wrap(orig)
    wc._GEOM_CACHE.clear()
    try:
        yield
    finally:
        for m, orig in origs.items():
            m.thecov_kernel_path = orig
        wc._GEOM_CACHE.clear()


def theta_window_path(tracer, pt, placement=None):
    """DESI's window file name with the point appended, beside DESI's own."""
    p = wmod.window_path(tracer)
    tag = f"om{pt.om:.4f}"
    if pt.w0 is not None:
        tag += f"_w0{pt.w0:.4f}_wa{pt.wa:.4f}"
    if pt.ok is not None:
        tag += f"_ok{pt.ok:+.4f}_{placement}"
    return p.parent / f"{p.stem}_{tag}.npy"


def build_theta_window(tracer, pt, placement=None):
    """`window_matrix.build_window` with the randoms placed at theta's distances,
    the same placement as the rebuilt kernels (`thecov_kernels._load_randoms`)."""
    out = theta_window_path(tracer, pt, placement)
    orig = tk._load_randoms
    where = {"omega_m": pt.om, "w0": pt.w0, "wa": pt.wa, "omega_k": pt.ok,
             "placement": placement}

    def placed(*a, **kw):
        return orig(*a, **{**kw, **where})

    tk._load_randoms = placed
    try:
        wmod.build_window(tracer, out=out)
    finally:
        tk._load_randoms = orig
    return out


def _clear_window_caches():
    wc._WM_CACHE.clear()
    wmod._WM_CACHE.clear()


@contextlib.contextmanager
def _theta_window(tracer, pt, placement):
    """Every read of `tracer`'s window inside resolves to the theta-placed one."""
    path = theta_window_path(tracer, pt, placement)
    orig = wmod.window_path
    wmod.window_path = lambda t: path if t == tracer else orig(t)
    _clear_window_caches()
    try:
        yield
    finally:
        wmod.window_path = orig
        _clear_window_caches()


@contextlib.contextmanager
def _observed_ells(ells):
    """Observe `ells` in every arm. l = 4 takes l = 2's k range and the window
    projects onto it; desilike picks broadband nodes from klim before this, so
    l = 4 has none."""
    if tuple(ells) == (0, 2):
        yield
        return
    assert tuple(ells) == (0, 2, 4), ells
    obs_orig, load_orig = core.TracerPowerSpectrumMultipolesObservable, wmod.load_wmatrix

    def observable(**kw):
        klim = dict(kw["klim"])
        if 2 in klim:
            klim[4] = list(klim[2])
        return obs_orig(**{**kw, "klim": klim})

    def load(tracer_bin, kout, projsin=(0, 2, 4), projsout=(0, 2)):
        if tuple(projsout) == (0, 2):
            projsout = (0, 2, 4)
        return load_orig(tracer_bin, kout, projsin=projsin, projsout=projsout)

    core.TracerPowerSpectrumMultipolesObservable, wmod.load_wmatrix = observable, load
    _clear_window_caches()
    try:
        yield
    finally:
        core.TracerPowerSpectrumMultipolesObservable, wmod.load_wmatrix = obs_orig, load_orig
        _clear_window_caches()


# ---------------------------------------------------------------------------
# the arms
# ---------------------------------------------------------------------------
def _setup(tracer, pt, kmax=KMAX):
    cfg = get_tracer_config(tracer, data_release="dr1")
    apmode = "qiso" if core.is_iso_tracer_bin(tracer, "dr1") else "qparqper"
    wm = wc.bao_fit_wmatrix(tracer, kmax=kmax, apmode=apmode)
    sample = {**core.PARAM_DEFAULTS, **core.FID_COSMOLOGY, "Om": float(pt.om),
              **fkc._w0wa(pt.w0, pt.wa), **({} if pt.ok is None else {"Ok": float(pt.ok)}),
              "N_tracers": float(ntracers(tracer, "dr1"))}
    theta, hrdrag = core._to_bao_cosmo_params(sample)
    build = dict(tracer_bin=tracer, zrange=cfg["zrange"], z_eff=float(cfg["z_eff"]),
                 area=tracer_area(tracer, "dr1"), data_release="dr1",
                 windowed_cov=True, wmatrix=wm, kmax_cov=kmax)
    return apmode, sample, theta, hrdrag, build


def _unit_q(apmode):
    return {"qiso": 1.0} if apmode == "qiso" else {"qpar": 1.0, "qper": 1.0}


def _is_fiducial(pt):
    return (abs(pt.om - core.FID_COSMOLOGY["Om"]) < 1e-9
            and (pt.w0 is None or (pt.w0 == -1.0 and pt.wa == 0.0))
            and not pt.ok)


def dilation(tracer, pt):
    """(q'_par, q'_per) at the tracer's z_eff (`core.fiducial_frame_dilation`)."""
    _, _, theta, _, build = _setup(tracer, pt)
    return core.fiducial_frame_dilation(core.get_cosmo(("DESI", dict(theta))), build["z_eff"])


def production_info(tracer, pt):
    apmode, sample, theta, hrdrag, build = _setup(tracer, pt)
    info = fs._build_prod_info(sample["N_tracers"], theta, hrdrag, **build)
    return info, _unit_q(apmode)


def fiducial_info(tracer, pt):
    """`coords='fiducial'` as the labels build it; the fit's q's are centred on q'."""
    _, sample, theta, hrdrag, build = _setup(tracer, pt)
    info = fs._build_prod_info(sample["N_tracers"], theta, hrdrag, coords="fiducial", **build)
    return info, dict(info["coords_q"])


def reference_info(tracer, pt, kernels, kmax, placement=None):
    """Kernels and window rebuilt at theta, theta coordinates, q = 1."""
    with _kernel_file(kernels), _theta_window(tracer, pt, placement):
        apmode, sample, theta, hrdrag, build = _setup(tracer, pt, kmax)
        # `cosmo` is theta's full cosmology, w0/wa/Omega_k included, so the J(z)
        # that puts the catalogue density in the kernel's frame is the kernel's
        # own (S145c), with the curved volume element where Omega_k != 0.
        extra = {} if _is_fiducial(pt) else dict(
            cosmo=core.get_cosmo(("DESI", dict(theta))), true_omega_m=float(pt.om),
            **({} if pt.w0 is None else dict(true_w0=float(pt.w0), true_wa=float(pt.wa))),
            **({} if pt.ok is None else dict(true_omega_k=float(pt.ok),
                                             true_placement=placement)))
        with fkc._spy(extra):
            info = fs._build_prod_info(sample["N_tracers"], theta, hrdrag, **build)
    return info, _unit_q(apmode)


# ---------------------------------------------------------------------------
# the Fisher
# ---------------------------------------------------------------------------
def _prior_diag(params):
    return np.array([1.0 / float(p.prior.scale) ** 2
                     if getattr(p.prior, "dist", None) == "norm" else 0.0 for p in params])


def jacobian(info, qpoint, keep=lambda name: True):
    """Central differences of the windowed mean through the likelihood, for the
    varied parameters `keep` selects: (J, names, prior precisions)."""
    like, obs = info["likelihood"], info["observable"]
    varied = [p for p in like.varied_params if keep(str(p))]
    names = [str(p) for p in varied]
    p0 = {str(p): float(p.value) for p in like.varied_params}
    p0.update({k: v for k, v in info["params"].items() if k in p0})
    p0.update(qpoint)

    def mean(p):
        like(**p)
        return np.array(obs.flattheory, dtype=np.float64)

    m0 = mean(p0)
    J = np.empty((m0.size, len(names)))
    for i, n in enumerate(names):
        h = 1e-4 * max(abs(p0[n]), 1.0)
        J[:, i] = (mean({**p0, n: p0[n] + h}) - mean({**p0, n: p0[n] - h})) / (2 * h)
    mean(p0)
    return J, names, _prior_diag(varied)


def fisher(J, C, prior, sel):
    Js, Cs = J[sel], C[np.ix_(sel, sel)]
    return Js.T @ np.linalg.solve(Cs, Js) + np.diag(prior)


def frac_sigma(F, names, qpoint, keep=lambda name: True):
    """sigma(D)/D per q and rho, from the Fisher over the parameters `keep` holds
    varied (the q's always). At q' the model is a universe with distances
    q * D_fid, so sigma(D)/D = sigma_q / q'."""
    idx = [i for i, n in enumerate(names) if keep(n) or n in qpoint]
    cov = np.linalg.inv(F[np.ix_(idx, idx)])
    sub = [names[i] for i in idx]
    qi = [sub.index(q) for q in qpoint]
    c = cov[np.ix_(qi, qi)]
    s = np.sqrt(np.diag(c)) / np.array(list(qpoint.values()))
    rho = c[0, 1] / np.sqrt(c[0, 0] * c[1, 1]) if len(qi) == 2 else np.nan
    return s, rho


def _kgrid(n, kmax=KMAX):
    k = np.arange(FIT_KMIN + DK / 2.0, kmax, DK)
    if n % k.size:
        raise RuntimeError(f"data vector of {n} is not a whole number of {k.size}-bin "
                           f"multipoles; the fit grid is not what this assumes")
    return np.concatenate([k] * (n // k.size))


def _broadband_basis(info):
    """{al name: (ells, nk) poles} for the arm's varied broadband nodes, their
    prior precisions, and the theory's k and ells."""
    th = info["observable"].wmatrix.theory
    al = {str(p): p for p in info["likelihood"].varied_params if str(p).startswith("al")}
    ells = list(th.ells)
    basis = {}
    for ell, orders in th.broadband_orders.items():
        for row, name in enumerate(orders):
            if name in al:
                b = np.zeros((len(ells), len(th.k)))
                b[ells.index(ell)] = np.asarray(th.broadband_matrix[ell][row])
                basis[name] = b
    missing = set(al) - set(basis)
    assert not missing, f"varied al without a basis row: {missing}"
    return basis, _prior_diag([al[n] for n in basis]), np.asarray(th.k), tuple(ells)


# ---------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------
_MODES = {"marg": lambda n: True, "qonly": lambda n: False}


def _missing(tracer, name, pt, placement, qiso):
    kernels, _ = reference_kernels(tracer, pt, qiso, placement)
    where = pt.label() + ("" if placement is None else f" ({placement})")
    if kernels is None:
        return f"no complete reference kernels for {tracer} {where}"
    if not theta_window_path(tracer, pt, placement).exists():
        return (f"no theta window for {tracer} {where}: run build-window --points {name} "
                f"--tracers {tracer}" + ("" if placement is None else f" --placement {placement}"))
    return None


def score(tracer, point, ells=(0, 2, 4), placement=None):
    """One (tracer, point[, placement]) row: sigma/sigma_ref per arm,
    marginalised and with only the q's varied, plus the reference's own sigma
    and rho."""
    name, pt = point
    if pt.curved and placement not in PLACEMENTS:
        raise ValueError(f"{name} is curved: placement must be one of {PLACEMENTS}")
    qpar, qper = dilation(tracer, pt)
    qiso = qpar ** (1 / 3) * qper ** (2 / 3)
    why = _missing(tracer, name, pt, placement, qiso)
    if why:
        raise FileNotFoundError(why)
    kernels, kmax_ref = reference_kernels(tracer, pt, qiso, placement)

    with _observed_ells(ells):
        ref, q_ref = reference_info(tracer, pt, kernels, kmax_ref, placement)
        fid, q_fid = fiducial_info(tracer, pt)
        prod, q_prod = production_info(tracer, pt)

        # Reference columns: physical parameters by finite differences of the
        # rebuilt likelihood; broadband = the fid arm's basis carried into theta's
        # coordinates. The fid arm's mean is jac * (remapped model + broadband),
        # so the broadband it marginalises is jac * B in fiducial coordinates,
        # whose theta-coordinate image is jac * remap^-1(B); with the fid arm's
        # al* priors that keeps the prior widths on the same function.
        basis, prior_bb, kb, ells_b = _broadband_basis(fid)
        th = ref["observable"].wmatrix.theory
        assert np.allclose(np.asarray(th.k), kb) and tuple(th.ells) == ells_b, "theory grids differ"
        W = ref["observable"].wmatrix
        z0 = np.asarray(W._apply(np.zeros((len(ells_b), kb.size))), dtype=np.float64)
        jac = 1.0 / (qpar * qper ** 2)
        J_bb = np.column_stack([
            np.asarray(W._apply(jac * core.ap_remap_poles(kb, b, 1.0 / qpar, 1.0 / qper)),
                       dtype=np.float64) - z0 for b in basis.values()])
        J_ph, names_ph, prior_ph = jacobian(ref, q_ref, lambda n: not n.startswith(("al", "bl")))
        J_ref = np.hstack([J_ph, J_bb])
        names_ref = names_ph + list(basis)
        prior_ref = np.concatenate([prior_ph, prior_bb])
        C_ref = np.asarray(ref["likelihood"].covariance, dtype=np.float64)
        kk = _kgrid(J_ref.shape[0], kmax_ref)

        def cut(qc):   # fiducial-unit [FIT_KMIN, KMAX] in theta's k
            return ((kk - DK / 2 >= FIT_KMIN / qc - 1e-9) & (kk + DK / 2 <= KMAX / qc + 1e-9))

        sel = cut(qiso)
        F_ref = fisher(J_ref, C_ref, prior_ref, sel)
        out = {"tracer": tracer, "point": name, "om": pt.om, "w0": pt.w0, "wa": pt.wa,
               "ok": pt.ok, "placement": placement,
               "apmode": "qiso" if "qiso" in q_ref else "qparqper", "ells": list(ells),
               "qpar": qpar, "qper": qper, "kernels": kernels.name, "kmax_ref": kmax_ref,
               "ref_bins": int(sel.sum())}
        # The fiducial-unit cut is mu-dependent in theta's k: bracket it by
        # mapping with q'_par and with q'_per instead of q'_iso.
        s_ref = frac_sigma(F_ref, names_ref, q_ref)[0]
        out["bracket"] = {lab: list(map(float, frac_sigma(fisher(J_ref, C_ref, prior_ref, cut(qc)),
                                                          names_ref, q_ref)[0] / s_ref))
                          for lab, qc in (("qpar", qpar), ("qper", qper))}

        arms = {}
        for arm, info, q in (("fid", fid, q_fid), ("prod", prod, q_prod)):
            J, names, prior = jacobian(info, q)
            C = np.asarray(info["likelihood"].covariance, dtype=np.float64)
            full = np.ones(J.shape[0], bool)
            arms[arm] = (J, C, prior, names, q, full)
            if arm == "fid":
                matched = _kgrid(J.shape[0]) + DK / 2 <= min(KMAX, kmax_ref * qiso) + 1e-9
                arms["fidM"] = (J, C, prior, names, q, matched)
                out["fidM_bins"] = int(matched.sum())

    for mode, keep in _MODES.items():
        s_r, rho_r = frac_sigma(F_ref, names_ref, q_ref, keep)
        row = {"ref": list(map(float, s_r)), "ref_rho": float(rho_r)}
        for arm, (J, C, prior, names, q, s) in arms.items():
            s_a, rho_a = frac_sigma(fisher(J, C, prior, s), names, q, keep)
            row[arm] = list(map(float, s_a / s_r))
            row[arm + "_drho"] = float(rho_a - rho_r)
        out[mode] = row
    return out


def _row_label(r):
    return r["point"] + ("" if r.get("placement") is None else f" ({r['placement']})")


def _print_row(r):
    print(f"\n{r['tracer']} {_row_label(r)} l={tuple(r['ells'])}  q' = ({r['qpar']:.4f}, "
          f"{r['qper']:.4f})  ref bins {r['ref_bins']}, fidM bins {r['fidM_bins']}, "
          f"kernels {r['kernels']}", flush=True)
    for mode in _MODES:
        m = r[mode]
        line = f"  {mode:<6} ref sigma {'  '.join(f'{x:.5g}' for x in m['ref'])}"
        for arm in ("fid", "fidM", "prod"):
            line += f" | {arm}/ref {'  '.join(f'{x:.4f}' for x in m[arm])}"
            if np.isfinite(m["ref_rho"]):
                line += f" drho {m[arm + '_drho']:+.3f}"
        print(line, flush=True)


def default_results_path():
    return Path(logs_dir("bao")) / "fid_frame_check.jsonl"


def null_test(tracer):
    """At the fiducial: the hand-built Fisher equals desilike's, and the fid arm
    equals production (q' = 1, and the fixed-smooth model is 'fog-damping')."""
    pt = Point(core.FID_COSMOLOGY["Om"])
    ip, qp = production_info(tracer, pt)
    J, names, prior = jacobian(ip, qp)
    C = np.asarray(ip["likelihood"].covariance, dtype=np.float64)
    F = fisher(J, C, prior, np.ones(J.shape[0], bool))
    mine = np.sqrt(np.diag(fs._cov_q_from_fisher_matrix(F, names, bao_internal=list(qp))))
    desi = np.sqrt(np.diag(np.linalg.inv(fs._q_fisher_from_bao_likelihood_info(ip))))
    s_p = frac_sigma(F, names, qp)[0]
    i_f, q_f = fiducial_info(tracer, pt)
    J, names, prior = jacobian(i_f, q_f)
    C = np.asarray(i_f["likelihood"].covariance, dtype=np.float64)
    s_f = frac_sigma(fisher(J, C, prior, np.ones(J.shape[0], bool)), names, q_f)[0]
    d1 = float(np.max(np.abs(mine / desi - 1.0)))
    d2 = float(np.max(np.abs(s_f / s_p - 1.0)))
    print(f"{tracer} null: manual/desilike Fisher {d1:.1e}   fid/prod at fiducial {d2:.1e}")
    return max(d1, d2)


# ---------------------------------------------------------------------------
# the figure
# ---------------------------------------------------------------------------
def plot(rows, out):
    """sigma/sigma_ref, old (prod) against new (fid, or fidM where the reference
    could not reach the fid arm's k range), one panel per tracer, l = 0, 2 on
    top and l = 0, 2, 4 below. A curved point appears once per placement."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    last = {}
    for r in rows:
        last[(r["tracer"], _row_label(r), tuple(r["ells"]))] = r
    tracers = [t for t in GRID_TRACERS if any(k[0] == t for k in last)] + sorted(
        {k[0] for k in last} - set(GRID_TRACERS))
    order = [n + s for n in POINTS for s in ("", " (chi)", " (dm)")]
    labels = {k[1] for k in last}
    points = [p for p in order if p in labels] + sorted(labels - set(order))
    old_c, new_c, ink, muted, band = "#2a78d6", "#eb6834", "#1f1f1e", "#6b6a64", "#e6e5e0"
    ylo, yhi = 0.76, 1.20
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": muted, "axes.labelcolor": ink,
                         "xtick.color": muted, "ytick.color": muted, "text.color": ink})
    width = max(12.0, max(4.3, 0.9 * len(points)) * len(tracers))
    fig, axes = plt.subplots(2, len(tracers), figsize=(width, 9), sharey=True, squeeze=False)
    for row_axes, ells, rlab in zip(axes, ((0, 2), (0, 2, 4)),
                                    ("l = 0, 2 (DESI's data vector)",
                                     "l = 0, 2, 4 (truncation-insensitive)")):
        for ax, t in zip(row_axes, tracers):
            ax.axhline(1.0, color=muted, lw=1, zorder=1)
            ax.axhspan(0.98, 1.02, color=band, zorder=0, lw=0)
            ticks = []
            for i, p in enumerate(points):
                # qiso bins fit the monopole alone: either l set is the same row
                r = last.get((t, p, ells)) or next(
                    (v for k, v in last.items() if k[:2] == (t, p) and v["apmode"] == "qiso"), None)
                if r is None:
                    ticks.append(f"{p}\nnot scored")
                    continue
                ticks.append(f"{p}\nq′ {r['qpar']:.2f}/{r['qper']:.2f}")
                matched = r["kmax_ref"] < KMAX_LONG and r["qpar"] < 1
                new, old = r["marg"]["fidM" if matched else "fid"], r["marg"]["prod"]
                comps = ["iso"] if r["apmode"] == "qiso" else ["par", "per"]
                for j, c in enumerate(comps):
                    dx = 0 if c == "iso" else (-0.1 if c == "par" else 0.1)
                    mk = "s" if c == "per" else "o"
                    for col, val, off in ((old_c, old[j], -0.045), (new_c, new[j], 0.045)):
                        x = i + dx + off
                        if not ylo <= val <= yhi:
                            y = yhi - 0.006 if val > yhi else ylo + 0.006
                            ax.plot(x, y, "^" if val > yhi else "v", ms=8, color=col, zorder=3)
                            ax.annotate(f"{val:.2f}", (x, y), xytext=(0, -12 if val > yhi else 6),
                                        textcoords="offset points", ha="center", fontsize=7,
                                        color=muted)
                            continue
                        hollow = matched and col == new_c
                        ax.plot(x, val, mk, ms=8, color="white" if hollow else col,
                                markeredgecolor=col, markeredgewidth=1.6 if hollow else 1.2,
                                zorder=3)
            ax.set_xticks(range(len(points)), ticks, fontsize=7.5)
            ax.set_xlim(-0.6, len(points) - 0.4)
            ax.set_ylim(ylo, yhi)
            z = get_tracer_config(t, data_release="dr1")["z_eff"]
            ax.set_title(f"{t}  (z_eff {float(z):.2f})", fontsize=11)
            ax.grid(axis="y", color=band, lw=0.8, zorder=0)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
        row_axes[0].set_ylabel(f"{rlab}\nσ / σ_reference (marginalised)", fontsize=9.5)
    h = [Line2D([], [], ls="", marker="o", ms=8, color=old_c,
                label="old: θ coordinates, fiducial kernels (fourier)"),
         Line2D([], [], ls="", marker="o", ms=8, color=new_c,
                label="new: fiducial coordinates (fourier_fidcoords)"),
         Line2D([], [], ls="", marker="o", ms=8, color="white", markeredgecolor=muted,
                label="new, k range matched to the reference"),
         Line2D([], [], ls="", marker="o", ms=8, color=muted, label="σ_par (or σ_iso)"),
         Line2D([], [], ls="", marker="s", ms=8, color=muted, label="σ_per"),
         Line2D([], [], ls="", marker="^", ms=8, color=muted, label="off scale (value written)")]
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, -0.005))
    fig.suptitle("BAO fiducial coordinates against references rebuilt at θ; band ±2%\n"
                 "kernels and window from randoms placed at θ; a curved point once per "
                 "placement of the randoms (chi or D_M)", fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 0.96))
    fig.savefig(out, dpi=150, facecolor="#fcfcfb")
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def grid_args(p, ells=False):
        p.add_argument("--tracers", nargs="+", default=GRID_TRACERS, choices=fkc.TRACERS)
        p.add_argument("--points", nargs="+", type=_parse_point,
                       default=[(n, v) for n, v in POINTS.items()],
                       help=f"names in {list(POINTS)}, OM, OM:W0:WA or OM:ok=OK "
                            f"(default: all named)")
        p.add_argument("--placement", nargs="+", choices=PLACEMENTS, default=list(PLACEMENTS),
                       help="curved points only: where the reference's randoms sit "
                            "(default both, the bracket)")
        if ells:
            p.add_argument("--ells", nargs="+", choices=list(ELL_SETS), default=list(ELL_SETS),
                           help="multipole sets to score (default both)")

    p_score = sub.add_parser("score", help="score points against their references")
    grid_args(p_score, ells=True)
    p_score.add_argument("--out", type=Path, default=None,
                         help="JSON-lines results file, appended to "
                              "(default: <bao logs>/fid_frame_check.jsonl)")
    p_plot = sub.add_parser("plot", help="the old-vs-new figure from scored rows")
    p_plot.add_argument("--results", type=Path, default=None)
    p_plot.add_argument("--out", type=Path, default=None,
                        help="default: plots/bao_fid_coords_validation.png")
    grid_args(sub.add_parser("list", help="which reference inputs are on disk"))
    grid_args(sub.add_parser("build-window", help="window matrices with randoms placed at theta"))
    p_null = sub.add_parser("null", help="checks at the fiducial")
    p_null.add_argument("--tracers", nargs="+", default=["LRG2", "BGS"], choices=fkc.TRACERS)
    args = ap.parse_args()

    if args.cmd == "null":
        worst = max(null_test(t) for t in args.tracers)
        return 0 if worst < 1e-5 else 1

    if args.cmd == "plot":
        res = args.results or default_results_path()
        rows = [json.loads(line) for line in res.read_text().splitlines() if line.strip()]
        out = plot(rows, args.out or plots_dir() / "bao_fid_coords_validation.png")
        print(out)
        return 0

    if args.cmd == "list":
        print(f"{'tracer':<11}{'point':<11}{'q_par':>7}{'q_per':>7}  {'window':<8}reference kernels")
        for t in args.tracers:
            for name, pt in args.points:
                qpar, qper = dilation(t, pt)
                for pl in _placements(pt, args.placement):
                    path, _ = reference_kernels(t, pt, qpar ** (1 / 3) * qper ** (2 / 3), pl)
                    win = "yes" if theta_window_path(t, pt, pl).exists() else "-"
                    lab = name + ("" if pl is None else f" ({pl})")
                    print(f"{t:<11}{lab:<11}{qpar:>7.3f}{qper:>7.3f}  {win:<8}"
                          f"{path.name if path else '-'}")
        return 0

    if args.cmd == "build-window":
        for t in args.tracers:
            for name, pt in args.points:
                for pl in _placements(pt, args.placement):
                    print(f"{t} {name}: {build_theta_window(t, pt, pl)}", flush=True)
        return 0

    out = args.out or default_results_path()
    rc = 0
    for t in args.tracers:
        for name, pt in args.points:
            iso = core.is_iso_tracer_bin(t, "dr1")
            for pl in _placements(pt, args.placement):
                for key in (["024"] if iso else args.ells):   # qiso: monopole only
                    try:
                        r = score(t, (name, pt), ELL_SETS[key], pl)
                    except FileNotFoundError as e:
                        print(f"\nSKIP {t} {name}: {e}", flush=True)
                        rc = 2
                        break
                    _print_row(r)
                    with open(out, "a") as f:
                        f.write(json.dumps(r) + "\n")
    print(f"\nrows appended to {out}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
