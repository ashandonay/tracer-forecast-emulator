"""ShapeFit comparison plots — forecast sigma, correlations, and mean values
against DESI DR1's published compressed constraints.

Plots, selected by a positional subcommand (default: sigma):

  comparison_plots.py [sigma]     our sigma(qiso, qap, f_sigmar/f_sigmar, m) vs
                                DESI, 4 stacked panels, with the MCMC estimator
                                alongside the Fisher one and both ratios to
                                DESI printed per point.
  comparison_plots.py targetcov   the 4x4 TARGET covariance per tracer -- over
                                (qiso, qap, f_sigmar, m), NOT the data
                                covariance -- upper triangular:
                                generator / DESI / % residual.
  comparison_plots.py targetcorr  the same as correlation matrices.
  comparison_plots.py rho       the 6 pairwise correlations vs DESI, 6 panels.
                                These are 6 of the 10 emulator targets and had
                                no external check at all before desi_reference.
  comparison_plots.py score     Jeffreys divergence per covariance choice --
                                the single joint number, since sigma and rho
                                separately can disagree about the ranking.
                                Needs --cov-series. Also prints the
                                bias/scatter/D_J table.
  comparison_plots.py all       everything except score.
  comparison_plots.py mean      mean-pipeline values vs a DESI reference,
                                chosen with --reference:
                                  fiducial (default) Table 11 / Appendix C.
                                    A NULL TEST -- see below.
                                  dr1                generator at DR1's own
                                    best-fit LCDM vs the App. A measurement,
                                    with its 1-sigma band. The one PREDICTIVE
                                    mode -- see below.

Getting the sigma forecast
--------------------------

    python comparison_plots.py                       # sigma, the default
    python comparison_plots.py sigma
    python comparison_plots.py sigma --relative      # sigma/sigma_DESI - 1, %

`--cov-series NAME[=MCMC_DIR] ...` is what makes it a COVARIANCE comparison:
colour becomes the covariance choice and shape the estimator (open circle
Fisher, filled diamond MCMC). Attaching `=MCMC_DIR` to a name draws that
series' chains; without it the series is Fisher-only.

    python comparison_plots.py sigma --relative \
        --cov-series windowed_conv bundle_full=/path/to/run_desi_full

`--relative` applies to `rho` on the same terms, where it plots the RESIDUAL
`rho - rho_DESI` rather than a ratio -- rho crosses zero and changes sign, so a
ratio is meaningless (S124), while the difference is exactly what `score`
reduces to mean|drho|:

    python comparison_plots.py rho --relative --cov-series windowed_conv

Names available to --cov-series are the keys of `_COV_SERIES`; `score --help`
lists them on error.

Reference is desi_reference.py: DESI 2024 V (arXiv:2411.12021) Appendix A,
ShapeFit-ALONE fits (not the tighter ShapeFit+BAO), transcribed per tracer with
full 4x4 covariances.

What the `mean` plot can and cannot say
---------------------------------------
Evaluated at the DESI fiducial cosmology, our mean pipeline returns qiso = 1,
qap = 1, f_sigmar = Table 11 and m = 0 **by construction** -- the fiducial is
its own reference. NEITHER reference mode tests how the pipeline responds to
cosmology, which is its actual content.

--reference fiducial is a null test of CONVENTIONS: a wrong r_d, a wrong z_eff
or a wrong de-wiggling engine shows up, nothing else does. That is how the
S53/S54 z_eff work was verified, so it earns its keep, but do not read
agreement there as validation of the emulator.

--reference dr1 is the predictive one: the generator runs at DR1's own best-fit
LCDM (2411.12022 Eq. 3.1) and is compared to DR1's measurement. It is a CLOSURE
test -- that cosmology was inferred from these same vectors -- so the chi2 floor
is not zero and errors shared with DESI's pipeline are invisible. See S68.

CHANGELOG S66 records the version of this plot that mixed a null test and a
DESI result without saying so; S69 removed the mode that compared the FIDUCIAL
generator against the DR1 measurement, which only ever asked whether DR1 agrees
with Planck-LCDM.

The AP panels plot D_V/r_d and D_H/D_M rather than qiso and qap because the
ratio is a flat line at 1 on our side, while its numerator and denominator are
both real numbers worth seeing. Those two entries are DISTANCES recomputed at
our z_eff; f_sigmar and m are the actual mean-pipeline outputs.

A genuine prediction test -- generator at DR1's own best-fit cosmology, against
DR1's measurement -- needs DESI's LCDM parameter posterior. desi_reference
carries compressed parameters only, so it is NOT BUILT.

m needs no conversion: the mean emulator now emits DESI's m -- the Eq. (4.9)
shape parameter, which multiplies the fiducial template so m = 0 is no shape
change (desilike calls that quantity `dm`; its own `m` is the absolute slope).
Before that change ours was the absolute slope and had to be offset by m_fid,
which is also why CHANGELOG S24's theory-dependent m_fid was a hazard.

Usage (from shapefit/, emulator env):
    LD_LIBRARY_PATH=~/miniconda3/envs/emulator/lib:$LD_LIBRARY_PATH \
        ~/miniconda3/envs/emulator/bin/python comparison_plots.py
    ... comparison_plots.py rho
    ... comparison_plots.py mean
    ... comparison_plots.py all --theory rept
"""
from __future__ import annotations

import argparse
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

import desi_reference as desi_ref
import fourier_space
from compare_to_desi import (FID_SAMPLE, _cov_path, our_forecast,
                             read_desi_cov)
from fourier_space import sf_core
from util import jeffreys, ntracers, plots_dir, subset_tag, tracer_area
from plotting.conventions import (LW_DESI, LW_FISHER, MARKER_DESI,
                                  MARKER_FISHER, MARKER_MCMC, MS_DESI,
                                  MS_FISHER, MS_MCMC, Z_DESI, Z_ERRORBAR,
                                  Z_FISHER, Z_MCMC, area)

_TRACERS = ["BGS", "LRG1", "LRG2", "LRG3", "ELG2", "QSO"]
_DISPLAY = {}
_HERE = Path(__file__).resolve().parent

_RHO_NAMES = [n for n in sf_core.TARGET_NAMES if n.startswith("rho_")]

# Parameter names, longest first, so `f_sigmar` is matched before any prefix of
# it would be. Derived from TARGET_NAMES rather than hardcoded so the two cannot
# drift apart.
_TARGET_PARAMS = sorted(
    (n[len("sigma_"):] for n in sf_core.TARGET_NAMES if n.startswith("sigma_")),
    key=len, reverse=True)

# Math FRAGMENTS, no delimiters: the whole label is wrapped in one $...$ so the
# comma stays inside math mode. Closing and reopening around it renders the
# parameter names as literal text.
_PARAM_TEX = {"qiso": r"q_\mathrm{iso}", "qap": r"q_\mathrm{AP}",
              "f_sigmar": r"f\sigma_r", "m": r"m"}


def _rho_label(name: str) -> str:
    """`rho_qiso_f_sigmar` -> 'rho(q_iso, f sigma_r)', in maths.

    `name[4:].replace("_", ", ")` reads the underscore INSIDE `f_sigmar` as a
    separator and renders the panel as "qiso, f, sigmar" -- three names for a
    two-parameter correlation. Split on the parameter list instead.
    """
    body = name[len("rho_"):]
    for a in _TARGET_PARAMS:
        if body.startswith(a + "_"):
            b = body[len(a) + 1:]
            return (r"$\rho(" + _PARAM_TEX.get(a, a) + ", "
                    + _PARAM_TEX.get(b, b) + r")$")
    return body

_THEORY_STYLE = {
    "kaiser": dict(marker="v", color="tab:orange", label="generator (Kaiser)"),
    "rept": dict(marker=MARKER_FISHER, mfc="none", color="tab:blue",
                 label="generator"),
}

_CACHE: dict = {}


# A theory name may carry a "+windowed" suffix, which selects the thecov
# windowed covariance (S108-S113) rather than a different theory. Done this way
# so every plot keyed on `theories` -- targetcov, targetcorr, rho, forecast --
# gets the windowed series for free, in the SAME layout as the unwindowed one,
# instead of growing a parallel set of figures. `--theory rept rept+windowed`
# then puts the two side by side.
def _split_theory(theory: str):
    """('rept+windowed') -> ('rept', True)."""
    if theory.endswith("+windowed"):
        return theory[: -len("+windowed")], True
    return theory, False


def _ours(tracer: str, theory: str) -> dict:
    key = (tracer, theory)
    if key not in _CACHE:
        base, windowed = _split_theory(theory)
        _CACHE[key] = our_forecast(tracer, theory=base, windowed=windowed)
    return _CACHE[key]


_DESICOV_CACHE: dict = {}


def _ours_desi_cov(tracer: str, theory: str, source: str = "plain") -> dict | None:
    """Our forecast with DESI's covariance substituted, or None if unavailable.

    The S94 swap, as a plottable series. Theory, derivatives and the Schur
    marginalization are held fixed, so the only thing that changes is C.

    `source` picks WHICH DESI covariance, and it matters a lot:

      'plain'   covariance_spectrum-poles_{sample}.h5 -- the bare mock
                covariance. This is what the swap has always used.
      'bundle'  the covariance inside the fitted likelihood bundle
                (spectrum-poles-rotated_syst-hod_..._thetacut0.05), i.e. the one
                DESI's published constraints actually come from. Section 4 of
                2411.12021 adds systematic covariance matrices before fitting --
                window-rotation marginalisation, HOD+PWE, and imaging -- and the
                plain file has none of them.

    Measured inflation bundle/plain is 1.22-1.43 per tracer, and it moves our
    sigmas against DESI's published values from a median 0.691 to 0.907. So
    'plain' understates DESI's error bars substantially and is the wrong object
    for "would we agree with DESI"; it remains the right one for "what does the
    bare statistical covariance do".
    """
    key = (tracer, theory, source)
    if key not in _DESICOV_CACHE:
        path = _cov_path(tracer, False, False)
        if path is None:
            _DESICOV_CACHE[key] = None
        else:
            # Split any "+windowed" suffix: the reference is DESI's covariance,
            # so our own covariance choice is irrelevant here -- cov_override
            # wins either way. Passing the suffix through reaches our_forecast's
            # theory validator and raises.
            base_th, _ = _split_theory(theory)
            base = _ours(tracer, base_th)
            try:
                W = None
                if source in ("bundle", "bundle_rot", "bundle_full"):
                    from compare_to_desi import (fs_bundle, read_desi_bundle,
                                                 rotated_window)
                    # Covariance and window from the SAME bundle: mixing them
                    # pairs a covariance that has absorbed rotation/photo with a
                    # window still carrying them as templates.
                    variant = "full" if source == "bundle_full" else "hod"
                    try:
                        bp = fs_bundle(tracer, variant)
                    except (KeyError, FileNotFoundError):
                        _DESICOV_CACHE[key] = None
                        return _DESICOV_CACHE[key]
                    C = read_desi_bundle(bp, base["k_edges"])["cov"]
                    if source in ("bundle_rot", "bundle_full"):
                        W = rotated_window(bp)
                else:
                    C = read_desi_cov(path, base["k_edges"])
            except ValueError as exc:
                print(f"  [desi-cov] {tracer}: grid mismatch, skipping ({exc})")
                _DESICOV_CACHE[key] = None
                return _DESICOV_CACHE[key]
            o = our_forecast(tracer, cov_override=C, theory=base_th, wmatrix=W)
            tg = dict(o["targets"])
            tg["fsr_frac"] = tg["sigma_f_sigmar"] / float(o["info"]["f_sigmar_fid"])
            _DESICOV_CACHE[key] = tg
            print(f"  [desi-cov] {tracer}: ok")
    return _DESICOV_CACHE[key]


def _gather(tracers, theories):
    """Per-tracer: our targets for each theory, plus DESI's reference."""
    out = {}
    for t in tracers:
        try:
            ref = desi_ref.sigma_targets(t)
            z_desi, vec, _ = desi_ref.datavector(t)
        except KeyError:
            continue
        entry = {"desi": ref, "z_desi": z_desi, "desi_vec": vec, "theories": {}}
        for th in theories:
            o = _ours(t, th)
            tg = dict(o["targets"])
            tg["fsr_frac"] = (tg["sigma_f_sigmar"]
                              / float(o["info"]["f_sigmar_fid"]))
            entry["theories"][th] = {"targets": tg, "info": o["info"],
                                     "z": o["z_eff"]}
        out[t] = entry
    return out


_MEAN_CACHE: dict = {}


def _mean_targets(tracer, sample=None):
    """Mean-pipeline (qiso, qap, f_sigmar, m) at a cosmology (default fiducial).

    The actual generator output, not `f_sigmar_fid` read off the covar path's
    info dict. They agree to ~0.02% at the fiducial, but they are different
    objects (S64: the covar template's fiducial IS the sample, so its
    f_sigmar_fid is f*sigma_r(8) while the mean extractor returns
    f*sigma_r(8s)), and this plot is about the MEAN pipeline.
    """
    if sample is None:
        from compare_to_desi import FID_SAMPLE
        sample = dict(FID_SAMPLE)
    key = (tracer,) + tuple(sorted((k, round(float(v), 12))
                                   for k, v in sample.items()))
    if key not in _MEAN_CACHE:
        _, vals, err = fourier_space._worker_run_mean_targets(
            (dict(sample), tracer, None, None,
             tracer_area(tracer, "dr1"), "dr1"))
        if vals is None:
            raise RuntimeError(f"mean pipeline failed for {tracer}: {err}")
        _MEAN_CACHE[key] = list(vals)
    return _MEAN_CACHE[key]


def _xticks(ax, tracers):
    ax.set_xticks(range(len(tracers)))
    ax.set_xticklabels([_DISPLAY.get(t, t) for t in tracers], rotation=20)


_RHO_PAIRS = [("qiso", "qap"), ("qiso", "f_sigmar"), ("qiso", "m"),
              ("qap", "f_sigmar"), ("qap", "m"), ("f_sigmar", "m")]
_RHO_LABELS = [r"$q_{\rm iso}$", r"$q_{\rm ap}$", r"$f\sigma_r$", r"$m$"]


def _corr_matrix(targets):
    """Full symmetric 4x4 CORRELATION matrix from the 6 rho_ targets.

    Diagonal is 1 by definition. The 6 rho values are the whole matrix, so this
    is a relabelling of the pairwise numbers rather than new information -- it
    just makes the sign and strength structure legible at a glance.
    """
    names = ["qiso", "qap", "f_sigmar", "m"]
    R = np.eye(4)
    for i in range(4):
        for j in range(i):
            key = f"rho_{names[j]}_{names[i]}"
            if key in targets:
                R[i, j] = R[j, i] = float(targets[key])
    return R


def _sigma_diag(targets, desi=False):
    """The 4 sigmas in matrix order (qiso, qap, f_sigmar, m).

    f_sigmar is FRACTIONAL on both sides -- ours divided by f_sigmar_fid, DESI's
    by its own f sigma_s8 -- because the two are evaluated at slightly different
    z_eff and f*sigma8 evolves fast (desi_reference docstring). The other three
    are absolute. This common basis is what makes the two covariances comparable
    element by element.
    """
    if desi:
        return np.array([targets["sigma_qiso"], targets["sigma_qap"],
                         targets["sigma_f_sigmar_frac"], targets["sigma_m"]])
    return np.array([targets["sigma_qiso"], targets["sigma_qap"],
                     targets["fsr_frac"], targets["sigma_m"]])


def _cov_matrix(targets, desi=False):
    """Full 4x4 COVARIANCE C = D R D, D = diag(sigma).

    Built rather than read off because the two sides arrive in different forms:
    DESI publishes a covariance in (D_V/r_d, D_H/D_M, f sigma_s8, m) units while
    the generator emits sigmas and correlations. Rebuilding both from
    (sigma, rho) in the SAME normalised basis (see _sigma_diag) is what makes
    them comparable -- DESI's raw covariance is in different units per entry and
    cannot be differenced against ours directly.

    Exact, not an approximation: C = D R D is the definition of the correlation
    matrix, so no information is lost either way.
    """
    D = np.diag(_sigma_diag(targets, desi=desi))
    return D @ _corr_matrix(targets) @ D


# Percentage residuals are undefined where DESI's entry passes through zero, and
# an off-diagonal entry of either matrix is proportional to DESI's rho -- so a
# single cut on |rho_DESI| masks the ill-conditioned cells for BOTH kinds. The
# diagonal (rho = 1) is never masked.
_PCT_RHO_FLOOR = 0.05


def _pct_matrix(Mo, Md, Rd, floor=_PCT_RHO_FLOOR):
    """100 * (generator - DESI) / |DESI|, elementwise.

    |DESI| in the denominator rather than DESI, so the sign always reads
    "generator above/below DESI" instead of flipping with the sign of the
    reference entry.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        P = 100.0 * (Mo - Md) / np.abs(Md)
    P[np.abs(Rd) < floor] = np.nan
    return P


# Presentation differs between the two kinds because the quantities do:
# a covariance spans orders of magnitude and needs symlog, a correlation is
# bounded on [-1, 1] and does not (symlog would compress exactly the region
# where all the structure sits). The percentage row is linear for both.
_MATRIX_KINDS = {
    "cov": dict(
        build=_cov_matrix, symlog=True, vmax=7e-2, linthresh=1e-5,
        fmt=lambda v: "0" if abs(v) < 1e-6 else f"{v:+.1e}".replace("e-0", "e-"),
        textlim=8e-3, fontsize=6.4, pmax=100.0,
        label=r"$C$", title="COVARIANCE",
        # RELATIVE residual. Meaningful on the diagonal, which is what we quote
        # (sigma^2 ratios), and masked off-diagonal where DESI passes near zero.
        resid="pct", pfmt=lambda v: f"{v:+.0f}%",
        pylabel="(generator - ref) / |ref|",
        plabel=r"$(X_{\rm gen} - X_{\rm DESI})\,/\,|X_{\rm DESI}|$  [%]",
        note="raw $C$ (diagonal = $\\sigma^2$)"),
    "corr": dict(
        build=lambda t, desi=False: _corr_matrix(t), symlog=False,
        vmax=1.0, linthresh=None,
        fmt=lambda v: f"{v:+.2f}", textlim=0.55, fontsize=7.5, pmax=0.2,
        label=r"$\rho$", title="CORRELATION",
        # ABSOLUTE residual (S120). A correlation is ALREADY normalised, so
        # dividing by it again re-introduces exactly the blow-up the
        # normalisation removed: LRG2's (qap, m) reads -1469% as a ratio, where
        # rho itself goes -0.044 (ours) to -0.003 (DESI) -- two matrices
        # agreeing that the pair is uncorrelated. delta_rho is dimensionless,
        # bounded, comparable across cells and tracers, and well-conditioned
        # everywhere because the denominator is the diagonal. No mask needed,
        # which matters: the cells the ratio had to blank were (qap, m) and
        # (fsr, m) on nearly every tracer -- the m correlations, i.e. exactly
        # the ones bearing on the S117 sigma(m) question.
        resid="delta", pfmt=lambda v: f"{v:+.3f}",
        pylabel="generator - ref",
        plabel=r"$\rho_{\rm gen} - \rho_{\rm DESI}$",
        note="diagonal = 1 by definition"),
}


def plot_covar_matrix(data, tracers, out_path, kind="cov", theory="rept",
                      reference="published"):
    """One 4x4 per tracer -- generator / DESI / percentage residual -- upper
    triangular.

    ``kind='cov'``  covariance, so the diagonal is a real matrix element
                    (sigma^2) rather than a 1 by definition.
    ``kind='corr'`` correlation, when the sign/strength structure matters more
                    than the absolute scale.

    ``reference`` selects what the middle row and the residual are AGAINST, and
    the two answer different questions:

      'published'  DESI 2411.12021 App. A -- their theory, nuisances, systematic
                   templates and MCMC. An end-to-end pipeline comparison. This
                   is the historical behaviour and stays the default.
      'desicov'    our Fisher with DESI's PLAIN covariance substituted (the S94
                   swap). Theory, derivatives and marginalisation held fixed.
      'desicov_syst'  the same, but with the covariance from the FITTED bundle,
                   which carries the systematic covariance matrices DESI adds
                   before fitting. This is the covariance behind their published
                   numbers; 'desicov' is the bare statistical one and understates
                   them by 1.22-1.43.

    They differ a lot, and conflating them is easy: on LRG2 the windowed
    forecast is 1.006 of DESI's covariance and 0.63 of their published sigma.
    The first says our covariance is right; the second says our forecast is
    tighter than their analysis, for reasons that are not the covariance
    (S103's uniform over-tightness, projection effects, systematic templates).

    Values are identical either way (C = D R D); only the presentation differs.
    The bottom row is a percentage of DESI rather than an absolute difference,
    so cells are comparable across tracers and across the two kinds -- an
    absolute Delta C is dominated by whichever tracer has the largest sigma.
    """
    from matplotlib.colors import SymLogNorm, Normalize
    K = _MATRIX_KINDS[kind]
    n = len(tracers)
    fig, axes = plt.subplots(3, n, figsize=(2.55 * n + 1.9, 8.4), squeeze=False)
    cmap = plt.get_cmap("RdBu_r").copy(); cmap.set_bad("white")
    dcmap = plt.get_cmap("PuOr_r").copy(); dcmap.set_bad("white")
    keep = np.triu(np.ones((4, 4), bool))          # upper triangle + diagonal

    def _norm(vmax):
        if K["symlog"]:
            return SymLogNorm(linthresh=K["linthresh"], vmin=-vmax, vmax=vmax,
                              base=10)
        return Normalize(vmin=-vmax, vmax=vmax)

    nm_c, nm_p = _norm(K["vmax"]), Normalize(vmin=-K["pmax"], vmax=K["pmax"])
    im_c = im_p = None
    for col, t in enumerate(tracers):
        th = theory if theory in data[t]["theories"] else next(iter(data[t]["theories"]))
        Mo = K["build"](data[t]["theories"][th]["targets"])
        if reference in ("desicov", "desicov_syst"):
            # `_ours_desi_cov` already sets `fsr_frac`, so desi=False is the
            # right key convention here -- the desi=True branch is only for
            # desi_reference's published dicts.
            ref_t = _ours_desi_cov(
                t, th, source="bundle" if reference == "desicov_syst" else "plain")
            if ref_t is None:
                continue
        else:
            ref_t = data[t]["desi"]
        _dk = reference == "published"
        Md = K["build"](ref_t, desi=_dk)
        Mp = (_pct_matrix(Mo, Md, _corr_matrix(ref_t)) if K["resid"] == "pct"
              else Mo - Md)
        for row, (M, cm, nm) in enumerate(((Mo, cmap, nm_c), (Md, cmap, nm_c),
                                           (Mp, dcmap, nm_p))):
            ax = axes[row][col]
            bad = ~keep | ~np.isfinite(M)
            im = ax.imshow(np.ma.masked_where(bad, M), cmap=cm, norm=nm)
            if row < 2: im_c = im
            else: im_p = im
            fmt = K["fmt"] if row < 2 else K["pfmt"]
            lim = K["textlim"] if row < 2 else 0.55 * K["pmax"]
            for i in range(4):
                for j in range(i, 4):
                    v = M[i, j]
                    if not np.isfinite(v):
                        # grey only INSIDE the triangle: distinguishes "DESI is
                        # ~0 here" from the empty lower half, which stays white.
                        ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1,
                                                   facecolor="0.87",
                                                   edgecolor="none"))
                        ax.text(j, i, "--", ha="center", va="center",
                                fontsize=K["fontsize"] + 1, color="0.35")
                        continue
                    ax.text(j, i, fmt(v), ha="center", va="center",
                            fontsize=K["fontsize"],
                            color="white" if abs(v) > lim else "black")
            ax.set_xticks(range(4)); ax.set_yticks(range(4))
            ax.set_xticklabels(_RHO_LABELS, fontsize=8)
            ax.set_yticklabels(_RHO_LABELS, fontsize=8)
            ax.set_xlim(-0.5, 3.5); ax.set_ylim(3.5, -0.5)
            if col == 0:
                _mid = ("DESI cov + systematics\n(our Fisher)"
                        if reference == "desicov_syst" else
                        "DESI covariance\n(our Fisher)" if reference == "desicov"
                        else "DESI DR1")
                ax.set_ylabel(("generator", _mid, K["pylabel"])[row],
                              fontsize=10)
            else:
                ax.set_yticklabels([])
            if row == 0:
                ax.set_title(_DISPLAY.get(t, t), fontsize=11)
            if row < 2:
                ax.set_xticklabels([])

    _refstr = ("DESI's FITTED covariance incl. systematics, through our Fisher"
               if reference == "desicov_syst" else
               "DESI's plain covariance through our Fisher (S94 swap)"
               if reference == "desicov"
               else "DESI DR1 (2411.12021 App. A, ShapeFit-alone)")
    fig.suptitle(f"ShapeFit compressed-parameter {K['title']} vs "
                 f"{_refstr}\n"
                 "basis $(q_{\\rm iso},\\, q_{\\rm ap},\\, f\\sigma_r/f\\sigma_r,\\, m)$ "
                 f"-- first three fractional, $m$ absolute; {K['note']}; "
                 "upper triangle\n" + ("bottom row is a percentage of DESI; "
                 f"'--' = undefined ($|\\rho_{{\\rm DESI}}| < {_PCT_RHO_FLOOR:g}$)"
                 if K["resid"] == "pct" else
                 "bottom row is $\\rho_{\\rm gen} - \\rho_{\\rm DESI}$, an "
                 "ABSOLUTE difference -- no cell is undefined"),
                 fontsize=11)
    fig.subplots_adjust(right=0.87, hspace=0.14, wspace=0.10, top=0.85)
    sfx = "  (symlog)" if K["symlog"] else ""
    c1 = fig.add_axes([0.895, 0.45, 0.013, 0.40])
    fig.colorbar(im_c, cax=c1).set_label(K["label"] + sfx, fontsize=9)
    c2 = fig.add_axes([0.895, 0.08, 0.013, 0.26])
    fig.colorbar(im_p, cax=c2, extend="both").set_label(K["plabel"], fontsize=9)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out_path}")


def plot_rho(data, tracers, out_path, cov_series=None, mcmc_config="marg",
             theory="rept", relative=False, fisher_cosmo="fiducial"):
    """The six pairwise correlations vs DESI, one panel each.

    With `cov_series` this uses the same encoding as the forecast plot -- COLOUR
    is the covariance, SHAPE is the estimator (open circle Fisher, filled
    diamond MCMC with seed-rms bars). Differences are shown as they are, NOT as
    ratios: rho can sit near zero or take either sign, so a ratio is
    meaningless.

    `relative` plots the RESIDUAL `rho - rho_DESI` instead. That is not a ratio
    and is not subject to the objection above: it is bounded on [-2, 2], stable
    through zero and either sign, and it is exactly the quantity `score` already
    reduces to `mean |drho|`. Earlier revisions of this docstring treated
    "no ratio" as "no residual row", which conflated the two. In relative mode
    DESI is the zero line. No per-series mean is drawn: the bins differ in
    density and redshift, so an average over them can sit near zero purely by
    cancellation between tracer types,
    matching the sigma plot's `--relative`.

    These are six of the ten emulator targets and they agree with DESI far worse
    than the four sigmas do -- though far less than S124 recorded, once the
    basis error it was scored across is corrected (S126) and the chains are
    used instead of the Fisher (S129): mean |drho| 0.077 on the DESI full
    bundle and 0.124 on thecov, against a typical |rho| of 0.26.

    S124's "rho_f_sigmar_m disagrees in SIGN on five of six tracers under every
    covariance and both estimators" is retracted twice over -- it was the MCMC
    only, not the Fisher (S126b), and the sign flip was an artifact of comparing
    our m-independent f_sigmar against DESI's Eq. (4.10) one (S126/S126d).
    """
    # 3 rows x 2 cols: a tall figure reads better beside the 4-panel sigma plot
    # and gives each panel the same aspect as the 2x3 it replaces.
    fig, axes = plt.subplots(3, 2, figsize=(10, 10.5), sharex=True)
    x = np.arange(len(tracers))
    loaded = ([(nm, _load_mcmc(tracers, run_dir=d, config=mcmc_config) if d else {})
               for nm, d in cov_series] if cov_series else [])
    # S144: Fisher at the chains' own cosmology where they exist -- see _series_fisher.
    fishers = ({nm: (_load_run_fisher(tracers, d, mcmc_config) if d else {})
                for nm, d in cov_series} if cov_series else {})
    for ax, name in zip(axes.ravel(), _RHO_NAMES):
        d = [data[t]["desi"][name] for t in tracers]
        ref = np.asarray(d, dtype=float) if relative else np.zeros(len(tracers))
        if relative:
            ax.axhline(0.0, color="k", lw=1.4, zorder=6)
            ax.axhspan(-0.05, 0.05, color="gray", alpha=0.12, zorder=0)
        else:
            ax.plot(x, d, MARKER_DESI, ms=MS_DESI, mew=LW_DESI, color="k",
                    label="DESI DR1")
        for si, ((nm, mcmc), (_, _dir)) in enumerate(zip(loaded, cov_series or [])):
            colour = _COV_SERIES[nm][1]
            yf = np.asarray(
                [(_series_fisher(nm, t, theory, fishers.get(nm), fisher_cosmo) or {}).get(name, np.nan)
                 for t in tracers], dtype=float) - ref
            ax.plot(x, yf, ls="none", marker=MARKER_FISHER, ms=MS_FISHER,
                    mfc="none", mec=colour, mew=LW_FISHER, zorder=Z_FISHER)
            if mcmc:
                xm = [i for i, t in enumerate(tracers) if name in mcmc.get(t, {})]
                ym = [mcmc[tracers[i]][name][0] - ref[i] for i in xm]
                em = [mcmc[tracers[i]][name][1] for i in xm]
                if any(e > 0 for e in em):
                    ax.errorbar(xm, ym, yerr=em, fmt="none", ecolor=colour,
                                elinewidth=1.3, capsize=4, capthick=1.3, zorder=3)
                ax.plot(xm, ym, ls="none", marker=MARKER_MCMC, ms=MS_MCMC,
                        color=colour, zorder=Z_MCMC)
        for th, st in ({} if cov_series else _THEORY_STYLE).items():
            if th not in data[tracers[0]]["theories"]:
                continue
            y = np.asarray([data[t]["theories"][th]["targets"][name]
                            for t in tracers], dtype=float) - ref
            ax.plot(x, y, ls="none", ms=MS_FISHER, **st)
        if not relative:
            ax.axhline(0.0, color="k", lw=0.8, ls=":")
        ax.set_title((r"$\Delta$" if relative else "") + _rho_label(name),
                     fontsize=11)
        ax.set_ylim((-0.85, 0.85) if relative else (-1.05, 1.05))
        ax.grid(alpha=0.3)
        _xticks(ax, tracers)
    if cov_series:
        handles = ([Line2D([0], [0], color="k", lw=1.4,
                           label="DESI DR1 (zero line)"),
                    Line2D([0], [0], color="gray", lw=6, alpha=0.35,
                           label=r"$|\Delta\rho| < 0.05$")]
                   if relative else
                   [Line2D([0], [0], marker=MARKER_DESI, linestyle="",
                           markersize=MS_DESI, markeredgewidth=LW_DESI,
                           color="k", label="DESI DR1")])
        for (nm, _), (_, mcmc) in zip(cov_series, loaded):
            label, colour = _COV_SERIES[nm]
            handles.append(Line2D([0], [0], marker=MARKER_FISHER, linestyle="",
                                  markersize=MS_FISHER,
                                  markerfacecolor="none", markeredgecolor=colour,
                                  markeredgewidth=LW_FISHER,
                                  label=f"Fisher, {label}"))
            if mcmc:
                handles.append(Line2D([0], [0], marker=MARKER_MCMC, linestyle="",
                                      markersize=MS_MCMC,
                                      markerfacecolor=colour,
                                      markeredgecolor="none",
                                      label=f"MCMC, {label} (bar = seed rms)"))
        axes[0][0].legend(handles=handles, fontsize=7, loc="best")
    else:
        axes[0][0].legend(fontsize=8)
    if cov_series and relative:
        axes[0][0].legend(handles=handles, fontsize=7, loc="best")
    fig.suptitle(("ShapeFit correlation RESIDUALS vs DESI DR1 — "
                  r"$\rho-\rho_{\rm DESI}$, 6 of the 10 emulator targets"
                  if relative else
                  "ShapeFit correlations vs DESI DR1 — 6 of the 10 emulator targets")
                 + ("  --  color = covariance, shape = estimator" if cov_series
                    else ", with no external check before this"), fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"  wrote {out_path}")


# The four mean panels. `kind` is how the residual is formed:
#   "ratio" -> 100 * (generator / reference - 1), in percent
#   "abs"   -> generator - reference, in the parameter's own units
# m is "abs" because in fiducial mode its reference is 0 (Eq. 4.9 is a
# definition, not a table entry), so no ratio exists. Keeping it "abs" in dr1
# mode too matches DESI's own convention, where m is an additive deviation.
_MEAN_PANELS = [
    (r"$D_V/r_d$",   "ratio", "DV_over_rd", "best"),
    (r"$D_H/D_M$",   "ratio", "DH_over_DM", "best"),
    (r"$f\sigma_r$", "ratio", "f_sigma_s8", "best"),
    (r"$m$",         "abs",   None,         "best"),
]

_REFERENCE_CHOICES = ("fiducial", "dr1")


def _mean_vectors(tracers, theory, data, sample=None):
    """(generator, fiducial, dr1, dr1_sigma) as 4-vectors per tracer.

    Basis is DESI's: (D_V/r_d, D_H/D_M, f sigma_r, m).

    The first two generator entries are DISTANCES recomputed at our z_eff, not
    the mean pipeline's qiso/qap -- those are 1 to 1e-7 at the fiducial and
    carry no information. The last two are the actual mean-pipeline outputs.
    """
    gen, fid, dr1, sig = [], [], [], []
    for t in tracers:
        z_ours = data[t]["theories"][theory]["z"]
        dv, dhdm = desi_ref.dv_dhdm_at(z_ours, sample)
        mt = _mean_targets(t, sample)
        gen.append([dv, dhdm, mt[2], mt[3]])
        pf = desi_ref.published_fiducial(t)
        fid.append([pf["DV_over_rd"], pf["DH_over_DM"], pf["f_sigma_s8"], 0.0])
        _z, vec, cov = desi_ref.datavector(t)
        dr1.append(list(vec))
        sig.append(list(np.sqrt(np.diag(cov))))
    return (np.array(gen), np.array(fid), np.array(dr1), np.array(sig))


def plot_mean(data, tracers, out_path, theory="rept", reference="fiducial"):
    """Mean-pipeline values against a chosen DESI reference.

    reference="fiducial" (default)
        Table 11 / Appendix C, with m = 0 by Eq. (4.9). A NULL TEST: at the
        fiducial cosmology the generator returns 1, 1, Table 11 and 0 by
        construction, so the only thing this can detect is a convention or
        implementation error -- a wrong r_d, a wrong z_eff, a wrong de-wiggling
        engine. It cannot test the pipeline's actual content, which is how the
        four outputs VARY with cosmology and N_tracers.

    reference="dr1"
        The generator at DR1's OWN best-fit LCDM -- DESI's PUBLISHED
        ShapeFit-alone MAP (desi_reference.dr1_bestfit_cosmology) -- against
        DR1's measured compressed values (Appendix A, Eqs. A.1-A.24) with their
        1-sigma band. The one mode where the pipeline PREDICTS rather than
        reproducing a definition.

        A CLOSURE test in the loop-closing sense, not DESI's mock-recovery
        sense: that MAP was fitted to these same vectors, so the data sits on
        both sides. Two consequences (CHANGELOG S68/S70) -- the chi2 floor is
        not zero, and it is KNOWN: DESI publish their own chi2 at this point
        (DR1_BESTFIT_CHI2, 15.224566 over 24 numbers), so the excess over it is
        the part attributable to our forward model differing from theirs. And
        errors we share with DESI's pipeline close perfectly and are invisible.

        Appendix A publishes a datavector plus a Gaussian covariance, so its
        centres are the mean and the MAP alike. The two separate only where the
        posterior is non-Gaussian -- which S63 measured, and found in the m row.

    Deliberately no fiducial-vs-DR1 mode: that asks whether DR1 agrees with
    Planck-LCDM, which is a DESI result rather than a statement about this code.

    The generator's AP entries are evaluated at OUR z_eff, so their offset
    mixes the distance/r_d convention (<=0.13%) with our Fisher-weighted z_eff
    differing from DESI's. To attribute a residual between those two, draw a
    second open marker at DESI's z_eff.
    """
    if reference not in _REFERENCE_CHOICES:
        raise ValueError(f"reference must be one of {_REFERENCE_CHOICES}, "
                         f"got {reference!r}")
    sample = desi_ref.dr1_bestfit_cosmology() if reference == "dr1" else None
    gen, fid, dr1, dr1_sig = _mean_vectors(tracers, theory, data, sample)
    ref = fid if reference == "fiducial" else dr1
    ref_label = ("DESI fiducial (Table 11)" if reference == "fiducial"
                 else "DESI DR1 (App. A)")

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))
    x = np.arange(len(tracers))
    labels = [_DISPLAY.get(t, t) for t in tracers]

    for j, (ax, (ylabel, kind, _t11key, loc)) in enumerate(zip(axes, _MEAN_PANELS)):
        r_ref, r_gen, r_sig = ref[:, j], gen[:, j], dr1_sig[:, j]
        if kind == "ratio":
            resid = 100.0 * (r_gen / r_ref - 1.0)
            band = 100.0 * r_sig / np.abs(r_ref)
            unit = "  [%]"
            ylab = f"{ylabel}: generator / ref $-1${unit}"
        else:
            resid = r_gen - r_ref
            band = r_sig
            ylab = f"{ylabel}: generator $-$ ref"

        ax.axhline(0.0, color="0.45", lw=1.6, label=ref_label)
        spread = [resid]
        if reference != "fiducial":
            ax.errorbar(x, np.zeros_like(x, dtype=float), yerr=band, fmt="none",
                        ecolor="0.45", elinewidth=1.2, capsize=4, capthick=1.2,
                        zorder=1, label=r"DESI $1\sigma$")
            spread.append(band)
            spread.append(-band)
        ax.plot(x, resid, MARKER_FISHER, mfc="none", ms=MS_FISHER,
                color="tab:blue", zorder=3, label="generator")

        # Reference values along the top, anchored in axes coords.
        for i in range(len(tracers)):
            ax.text(i, 0.955, f"{r_ref[i]:.4g}",
                    transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=6.0, color="0.35")

        allv = np.concatenate([np.atleast_1d(v) for v in spread] + [[0.0]])
        pad = max(allv.ptp(), 1.0 if kind == "ratio" else 1e-12)
        ax.set_ylim(allv.min() - 0.15 * pad, allv.max() + 0.30 * pad)
        ax.set_xlim(-0.5, len(tracers) - 0.5)
        ax.set_ylabel(ylab)
        ax.set_title(ylabel, fontsize=11)
        ax.legend(fontsize=7, loc=loc)

    if reference == "fiducial":
        # m's residual is ~1e-5 (CLASS shooting tolerance on the Omega_m route,
        # see CHANGELOG S66); state the scale rather than draw a sigma(m) band
        # that would fill the panel.
        axes[3].annotate(
            rf"$|m| \leq$ {np.abs(gen[:, 3] - ref[:, 3]).max():.1e}"
            "\n"
            rf"DESI $\sigma(m)$ = {dr1_sig[:, 3].min():.3f}–{dr1_sig[:, 3].max():.3f}",
            xy=(0.03, 0.03), xycoords="axes fraction", fontsize=7,
            color="0.3", va="bottom")

    for i, ax in enumerate(axes):
        ax.grid(alpha=0.3)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=25, fontsize=8)
        # every panel now places its own legend
    if reference == "fiducial":
        sup = ("ShapeFit mean values vs DESI's FIDUCIAL (Table 11 / Appendix C; "
               "$m=0$ by Eq. 4.9).  At the fiducial cosmology the generator is "
               "1/1/Table 11/0 by construction, so this is a NULL TEST of "
               "conventions, not a measurement comparison.")
    else:
        c = desi_ref.dr1_bestfit_cosmology()
        chi2_ours = 0.0
        for i, t in enumerate(tracers):
            _z, vec, cov = desi_ref.datavector(t)
            d = gen[i] - np.asarray(vec)
            chi2_ours += float(d @ np.linalg.solve(cov, d))
        chi2_desi = sum(desi_ref.DR1_BESTFIT_CHI2[t] for t in tracers)
        sup = ("ShapeFit mean values vs DESI's DR1 MEASUREMENT (App. A), generator at "
               "DESI's published ShapeFit-alone MAP (DR1 full-shape cosmo VAC, iminuit)\n"
               rf"$\omega_{{cdm}}$={c['omega_cdm']:.5f}, $\omega_b$={c['omega_b']:.6f}, "
               rf"$h$={c['h']:.5f}, $\ln(10^{{10}}A_s)$={c['ln10A_s']:.5f}, "
               rf"$n_s$={c['n_s']:.5f}" "\n"
               rf"$\chi^2$ = {chi2_ours:.2f} vs DESI's own {chi2_desi:.2f} at the same "
               rf"point (excess {chi2_ours - chi2_desi:+.2f} over {4 * len(tracers)} "
               "numbers) — CLOSURE: the MAP was fitted to these same vectors")
    fig.suptitle(sup, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"  wrote {out_path}")



_FORECAST_PANELS = [
    ("sigma_qiso",        r"$\sigma(q_\mathrm{iso})$"),
    ("sigma_qap",         r"$\sigma(q_\mathrm{AP})$"),
    ("sigma_f_sigmar_frac", r"$\sigma(f\sigma_r)/f\sigma_r$"),
    ("sigma_m",           r"$\sigma(m)$"),
]


# Covariance choices the forecast plot can draw, as (legend label, colour).
# In `--cov-series` mode COLOUR means COVARIANCE and MARKER means ESTIMATOR
# (circle Fisher, diamond MCMC) -- the opposite convention to the legacy series
# below, where colour means estimator. The legacy one is kept because the
# canonical published PNG uses it and re-colouring it silently would make every
# older copy of the figure unreadable against the new one.
_COV_SERIES = {
    # 'ours' is desilike's ObservablesCovarianceMatrix, which has NO window at
    # all. It is a reference point, not a candidate: S108 measures it 1.7-4.2x
    # too large on the diagonal and 1.0-1.4x too large in sigma (monotonic in
    # nbarP0, worst for the dense LRGs), and S109 finds it reproduces almost
    # none of DESI's bin-bin correlation. Its sigmas therefore land CLOSER to
    # DESI's than the windowed ones do (mean |ratio-1| 0.202 against 0.332,
    # nearer in 22 of 24 tracer-target cases) purely because that inflation
    # offsets the windowed construction's remaining deficit -- two unrelated
    # ~30% factors cancelling, not better modelling. The label is deliberately
    # plain, so the caveat lives here and in S122 rather than on the figure;
    # do not read the green series as an argument for dropping the window.
    # It is also Gaussian-only (see `_cov_series_targets`), unlike production's
    # legacy unwindowed path, which ships Gaussian + SSC.
    "ours":     ("desilike no-window Gaussian", "tab:green"),
    "windowed": ("thecov windowed cov [no window on deriv]", "tab:gray"),
    "plain":    ("DESI stat-only cov",            "tab:purple"),
    "bundle":   ("DESI syst bundle cov",          "tab:orange"),
    # S127a. Same covariance as 'bundle', but the theory is ALSO convolved with
    # that bundle's rotated window, so derivatives and covariance share a basis
    # for the only pairing where we can make them. 'bundle' scores DESI's
    # convolved+rotated covariance against UNCONVOLVED derivatives, which is
    # what made DESI's own covariance look worse than ours (S127). Fisher only:
    # the chains were run unconvolved, and there is no rotated-basis MCMC.
    "bundle_rot": ("DESI syst bundle cov + rotated window", "tab:red"),
    # S128a. thecov's windowed covariance WITH the derivatives convolved by our
    # own window (window_matrix.py), built from the same randoms and FKP weights
    # the kernels use. This is the production candidate: 'windowed' is the same
    # covariance scored against UNCONVOLVED derivatives, which is 30.6% off DESI
    # on sigma against 16.9% here.
    # S144: no longer Fisher-only. The 2026-08-26 sweep (WINDOW=ours
    # WINDOWED_COV=1 MARG_LINEAR=1, RUN.md in mcmc_sweep_20260825_220120) is
    # this series, not 'windowed' -- 13 varied before marginalisation, i.e. the
    # windowed parameter count. Point --cov-series at it by THIS name; naming it
    # 'windowed' mislabels convolved chains as unconvolved (the bars are
    # chain-sourced, so only the label and colour go wrong, but they go wrong
    # silently).
    "windowed_conv": ("thecov windowed cov + our window", "tab:blue"),
    # The faithful DESI series. 'bundle_rot' uses `_FS_BUNDLES` = syst-hod,
    # which keeps rotation/photo as 3 window TEMPLATE columns that our
    # spectrum-block selection then DROPS -- optimistic by that freedom. The
    # full variant absorbs those systematics into the covariance instead
    # (1.03-2.67x larger) and ships a window with no templates, so nothing is
    # dropped. It is the file matching the three matrices 2411.12021 §5.8 lists.
    "bundle_full": ("DESI full syst bundle + its window", "tab:orange"),
    # S148. Same COVARIANCE as `windowed_conv` -- ours, thecov windowed, our
    # window -- but chains run in DESI's configuration: derivatives and template
    # at dr1_map with the covariance pinned at the FIDUCIAL (mcmc.py:cosmology,
    # from S71), which is DESI's own setup. A separate key only so the two chain
    # sets get separate colours; the FISHER is identical and falls through to
    # windowed_conv in `_cov_series_targets`.
    "windowed_conv_desicfg": ("thecov windowed cov + our window, DESI cfg chains",
                              "tab:cyan"),
    # S149. The FOURTH cell of the window crossing. Production changed two
    # things at once and they entered together: the covariance (thecov windowed
    # instead of desilike's unwindowed Gaussian) and the derivatives (convolved
    # with our window instead of left bare). Three cells were named --
    # `ours` (neither), `windowed` (covariance only), `windowed_conv` (both) --
    # so the 2x2 could never be read. This is covariance OFF, derivatives ON.
    #
    # C_gauss, NOT C_total, to match `ours`: the legacy unwindowed path ships
    # Gaussian + SSC and both windowed series drop SSC (S112), so taking
    # C_total here would put the SSC term on ONE axis of the crossing and
    # attribute it to the window.
    "conv_only": ("desilike no-window Gaussian + our window", "tab:brown"),
}


def _cov_series_targets(name, tracer, theory):
    """Fisher targets under ONE covariance choice, with fsr_frac attached.

    Everything except the covariance is held fixed -- theory, derivatives and
    the Schur marginalization -- so a colour on the plot isolates C.
    """
    if name == "ours":
        # C_gauss, NOT C_total. The legacy path ships Gaussian + SSC, but the
        # windowed series drops SSC (S112), and our SSC estimate is ~5x too
        # large -- adding it moves the windowed data covariance from 0.936 to
        # 1.289 of DESI. Comparing a with-SSC series against three without it
        # would attribute that to the window. It costs almost nothing here in
        # any case: SSC is rank one and broadband, so the Schur marginalisation
        # absorbs it and the targets move 0.2%.
        key = (tracer, theory, "ours-gauss")
        if key not in _CACHE:
            o = _ours(tracer, theory)
            base_th, _ = _split_theory(theory)
            og = our_forecast(tracer,
                              cov_override=o["info"]["cov_components"]["C_gauss"],
                              theory=base_th)
            tg = dict(og["targets"])
            tg["fsr_frac"] = tg["sigma_f_sigmar"] / float(og["info"]["f_sigmar_fid"])
            _CACHE[key] = tg
        return _CACHE[key]
    if name == "windowed":
        o = _ours(tracer, f"{theory}+windowed")
        tg = dict(o["targets"])
        tg["fsr_frac"] = tg["sigma_f_sigmar"] / float(o["info"]["f_sigmar_fid"])
        return tg
    if name == "windowed_conv_desicfg":
        # Same covariance; only the CHAINS differ. See _COV_SERIES.
        return _cov_series_targets("windowed_conv", tracer, theory)
    if name == "conv_only":
        # Same window matrix and the same output k grid as `windowed_conv`, so
        # the two differ in the covariance ALONE. The grid has to come from the
        # +windowed build because that is what the wmatrix maps onto.
        key = (tracer, theory, "conv_only")
        if key not in _CACHE:
            import window_matrix as wmx
            base_th, _ = _split_theory(theory)
            base = _ours(tracer, f"{base_th}+windowed")
            kout = np.asarray(base["info"]["observable"].k[0])
            W = wmx.load_wmatrix(tracer, kout)
            o0 = our_forecast(tracer, theory=base_th, windowed=False, wmatrix=W)
            o = our_forecast(tracer, theory=base_th, windowed=False, wmatrix=W,
                             cov_override=o0["info"]["cov_components"]["C_gauss"])
            tg = dict(o["targets"])
            tg["fsr_frac"] = tg["sigma_f_sigmar"] / float(o["info"]["f_sigmar_fid"])
            _CACHE[key] = tg
        return _CACHE[key]
    if name == "windowed_conv":
        key = (tracer, theory, "windowed_conv")
        if key not in _CACHE:
            import window_matrix as wmx
            base_th, _ = _split_theory(theory)
            base = _ours(tracer, f"{base_th}+windowed")
            kout = np.asarray(base["info"]["observable"].k[0])
            o = our_forecast(tracer, theory=base_th, windowed=True,
                             wmatrix=wmx.load_wmatrix(tracer, kout))
            tg = dict(o["targets"])
            tg["fsr_frac"] = tg["sigma_f_sigmar"] / float(o["info"]["f_sigmar_fid"])
            _CACHE[key] = tg
        return _CACHE[key]
    return _ours_desi_cov(tracer, theory, name)


def _theory_tag(theory: str) -> str:
    """Theory name for a plot title, EMPTY when it is the default.

    REPT is what every ShapeFit forecast uses; printing it on every title just
    adds a word nobody reads. Kaiser only appears in the template comparisons
    (S94/S95), and that is the case where the title has to say so.
    """
    base, _ = _split_theory(theory)
    return "" if base == "rept" else f"  {base.upper()}"


def _forecast_axes(tracers):
    """The four stacked sigma panels, shared by both forecast drawing modes."""
    fig, axes = plt.subplots(4, 1, figsize=(10, 12), sharex=True,
                             constrained_layout=True)
    for ax in axes:
        for xi in np.arange(len(tracers), dtype=float):
            ax.axvline(xi, color="gray", alpha=0.25, linewidth=0.6)
    return fig, axes


_MCMC_TARGET_ORDER = ("qiso", "qap", "f_sigmar", "m")


def _shear_mcmc_targets(d):
    """Bring one pre-S126d seed's targets into DESI's sigma_s8 convention.

    Chains written before S126d stored `f_sigmar = df * f_sigmar_fid`, with no
    m-dependence. The Fisher and the DESI reference are both in the sheared
    convention now, so plotting the stored values unchanged would recreate the
    exact mixed-basis error S126 diagnosed -- MCMC in one basis, everything else
    in another.

    Rebuilding the 4x4 from the stored sigma+rho and applying
    `J[2,3] = c * f_sigmar_fid` is EXACT, not an approximation: the JSON carries
    the full set, and the shear is the same linear map `_sf_fisher_reduction`
    now applies. Re-running the chains would give the same answer at far greater
    cost. Applied per seed, before the seed average, because rho is not linear
    in the covariance.

    Returns a new dict; `sigma_qiso`, `sigma_qap`, `sigma_m` and the three rho
    not involving `f_sigmar` are unchanged by construction.
    """
    n = _MCMC_TARGET_ORDER
    try:
        f_fid = float(d["sigma_f_sigmar"]) / float(d["sigma_f_sigmar_frac"])
    except (KeyError, ZeroDivisionError):
        return dict(d)
    sig = np.array([float(d[f"sigma_{a}"]) for a in n])
    C = np.diag(sig ** 2)
    for i in range(4):
        for j in range(i + 1, 4):
            C[i, j] = C[j, i] = float(d[f"rho_{n[i]}_{n[j]}"]) * sig[i] * sig[j]
    J = np.eye(4)
    J[2, 3] = desi_ref._SF_DM_COEFF * f_fid
    C = J @ C @ J.T
    s_new = np.sqrt(np.diag(C))
    out = dict(d)
    for i, a in enumerate(n):
        out[f"sigma_{a}"] = float(s_new[i])
    out["sigma_f_sigmar_frac"] = float(s_new[2] / f_fid)
    for i in range(4):
        for j in range(i + 1, 4):
            out[f"rho_{n[i]}_{n[j]}"] = float(C[i, j] / (s_new[i] * s_new[j]))
    return out


def _load_mcmc(tracers, run_dir=None, config="marg", pre_s126d=True):
    """{tracer: {key: (mean, rms)}} merged over every mcmc.py --json output.

    The sweep runs one process per (tracer, seed) -- the log_prob closure is
    not picklable, so parallelism has to be across processes -- and each writes
    its own JSON. Seeds for the same tracer are therefore spread over files and
    must be unioned here before the rms means anything.

    Absent tracers simply get no MCMC marker; the run is expensive (hours per
    tracer) so the set on disk is often partial.

    `run_dir` selects ONE run (`mcmc_{config}_{tracer}[_s{seed}].json`, the
    layout run_mcmc_sweep.sh writes). Without it this falls back to the legacy
    `logs/shapefit_mcmc_*.json` glob, which unions every run ever written there
    -- 24 files as of S122, from superseded configurations. That silent
    behaviour is why the published forecast PNG carried stale MCMC markers, so
    the source is now printed either way: check it before believing the plot.
    """
    import json

    if run_dir is not None:
        run_dir = Path(run_dir)
        paths = sorted(run_dir.glob(f"mcmc_{config}_*.json"))
        print(f"  [mcmc] source: {run_dir}/mcmc_{config}_*.json "
              f"({len(paths)} files)")
    else:
        from util import logs_dir
        paths = sorted(Path(logs_dir("shapefit")).glob("shapefit_mcmc_*.json"))
        print(f"  [mcmc] source: LEGACY {logs_dir('shapefit')}/"
              f"shapefit_mcmc_*.json ({len(paths)} files) -- pass --mcmc-dir "
              f"to pin one run")

    seeds = {}
    for path in paths:
        try:
            raw = json.loads(path.read_text())
        except (json.JSONDecodeError, OSError):
            # A sweep writes these from 24 processes that finish at different
            # times, so plotting mid-sweep will meet a half-written file. Skip
            # it rather than take the whole figure down over one unfinished job.
            print(f"  [mcmc] skipping unreadable {path.name}")
            continue
        for t, v in raw.items():
            if t in tracers and v.get("mcmc"):
                # S126d stamps `basis`. Files without it predate the change and
                # hold m-independent f_sigmar, so they -- and only they -- get
                # sheared below. Guessing from the run directory would be wrong
                # the first time a mixed directory appears.
                legacy = v.get("basis") != "sigma_s8"
                for sk, sv in v["mcmc"].items():
                    seeds.setdefault(t, {})[sk] = (sv, legacy)

    out = {}
    n_legacy = sum(1 for r in seeds.values() for _, lg in r.values() if lg)
    if pre_s126d and n_legacy:
        print(f"  [mcmc] shearing {n_legacy} un-stamped seed(s) into the S126d "
              f"sigma_s8 basis (exact, see _shear_mcmc_targets)")
    for t, runs in seeds.items():
        vals = [_shear_mcmc_targets(v) if (lg and pre_s126d) else v
                for v, lg in runs.values()]
        out[t] = {k: (float(np.mean([r[k] for r in vals])),
                      float(np.std([r[k] for r in vals])) if len(vals) > 1 else 0.0)
                  for k in vals[0]}
        if len(vals) > 1:
            print(f"  [mcmc] {t}: {len(vals)} seeds")
    return out


def _load_run_fisher(tracers, run_dir, config="marg"):
    """{tracer: stored `fisher` block} from one sweep directory.

    S144. Each chain records the Fisher it was run against, at the SAME
    cosmology it sampled (dr1_map). That is what makes an estimator comparison
    an estimator comparison. `_cov_series_targets` cannot supply it because
    `our_forecast` is pinned to FID_SAMPLE and takes no cosmology, so
    `score_vs_desi` used to print a FIDUCIAL Fisher beside a dr1_map MCMC.

    S144b RETRACTS this entry's original size estimate. It cited D_J 1.572 vs
    0.805 as the cosmology shift; that compared `windowed` (NO window on the
    derivatives) at fiducial against `windowed_conv` (with it) at dr1_map --
    two changes at once, and the window was nearly all of it. Measured on one
    series at a time:
        windowed -> windowed_conv, both fiducial : 1.572 -> 0.828
        windowed_conv, fiducial -> dr1_map       : 0.828 -> 0.805  (~3%)
    So the cosmology is a ~3% effect here, not a factor of two, and 0.828 is
    the S133 number for this series. Keep the flag -- the frame argument stands
    on its own and the choice should be explicit -- but do not sell it as large.
    """
    import json
    out = {}
    for path in sorted(Path(run_dir).glob(f"mcmc_{config}_*.json")):
        try:
            raw = json.loads(path.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        for t, v in raw.items():
            if t in tracers and v.get("fisher"):
                out.setdefault(t, v["fisher"])
    return out


_DESICFG_CACHE: dict = {}


def _load_shapefit_mcmc():
    """Import shapefit's `mcmc` BY PATH, never by bare name.

    `bao/` and `shapefit/` both define `mcmc` (and core, fourier_space,
    desi_reference and six more), so a bare `import mcmc` resolves to whichever
    directory is earlier on sys.path. That is not hypothetical here: building
    our windowed covariance goes through `core._load_bao_module("windowed_cov")`,
    whose `_load_geometry` inserts `bao/` into sys.path -- so by the time
    `_desi_config_targets` runs in the same process, a bare import lands on
    `bao/mcmc.py`, which then fails on `from desi_reference import
    _recon_sigmas` (a name only bao's module has). S144c shipped with that bug
    and it fires exactly when `--fisher-cosmo desi` is used with the windowed
    covariance, i.e. the main case.
    """
    import importlib.util
    key = "shapefit_mcmc"
    if key in sys.modules:
        return sys.modules[key]
    spec = importlib.util.spec_from_file_location(
        key, Path(__file__).resolve().parent / "mcmc.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    spec.loader.exec_module(mod)
    return mod


def _fisher_targets_from_info(info):
    """(sigma, rho) targets from a built likelihood, in `_cov_series_targets` keys."""
    import fourier_space as _fs
    cov_f, _, _ = _fs._sf_fisher_reduction(info, return_full=True)
    s = np.sqrt(np.diag(cov_f))
    R = cov_f / np.outer(s, s)
    names = ("qiso", "qap", "f_sigmar", "m")
    out = {f"sigma_{p}": float(s[i]) for i, p in enumerate(names)}
    out["fsr_frac"] = float(s[2]) / float(info["f_sigmar_fid"])
    out["sigma_f_sigmar_frac"] = out["fsr_frac"]
    for a in range(4):
        for b in range(a + 1, 4):
            out[f"rho_{names[a]}_{names[b]}"] = float(R[a, b])
    return out


def _desi_config_targets(name, tracer, theory):
    """DESI's OWN configuration: derivatives at dr1_map, covariance at the fiducial.

    S144c, closing S71's third cell. DESI's sigmas come from an EZmock
    covariance built at the FIDUCIAL with only the theory at their best fit, and
    this pipeline's single `--cosmology` knob moves both at once -- so the
    matching configuration has to be assembled: build C at the fiducial, then
    put the derivatives at dr1_map with that C substituted. `cosmo=` sets the
    derivatives; `cov_override=` cancels the covariance half of the same move.

    Why it is worth the two builds. Against our all-fiducial default the mean
    D_J is unchanged (0.828 -> 0.827), but that is three tracers moving up and
    three down: QSO +11.7%, LRG1 +6.9%, BGS -4.9%. S71 declined to build this on
    the grounds that the axis was a uniform ~3%; it is not uniform, and a
    per-tracer closure claim (which is how S86 reads) needs the real thing.

    Returns None where `_cov_series_targets` would -- an unavailable bundle.
    """
    key = (name, tracer, theory)
    if key in _DESICFG_CACHE:
        return _DESICFG_CACHE[key]
    _mcmc = _load_shapefit_mcmc()
    base_th, _ = _split_theory(theory)
    # `windowed_conv_desicfg` differs from `windowed_conv` in its CHAINS only --
    # `_cov_series_targets` says so and delegates. The two name tests below did
    # not, so the desicfg series silently built its fiducial C UNWINDOWED and
    # left the derivatives UNCONVOLVED: the `ours` configuration wearing the
    # production label. It scored D_J 1.379 where windowed_conv scores 0.827,
    # close enough to the pre-pk_renorm 1.381 to read as a stale covariance.
    name = "windowed_conv" if name == "windowed_conv_desicfg" else name
    W, C = None, None
    try:
        if name in ("bundle", "bundle_rot", "bundle_full", "plain"):
            # DESI's published covariance is a fixed matrix built at THEIR
            # fiducial; it does not move with our cosmology, so it is already
            # the "C at fiducial" half and only the derivatives need placing.
            base = _ours(tracer, base_th)
            if name == "plain":
                path = _cov_path(tracer, False, False)
                if path is None:
                    _DESICFG_CACHE[key] = None
                    return None
                C = read_desi_cov(path, base["k_edges"])
            else:
                from compare_to_desi import (fs_bundle, read_desi_bundle,
                                             rotated_window)
                bp = fs_bundle(tracer, "full" if name == "bundle_full" else "hod")
                C = read_desi_bundle(bp, base["k_edges"])["cov"]
                if name in ("bundle_rot", "bundle_full"):
                    W = rotated_window(bp)
        else:
            # thecov series: build OUR covariance at the fiducial first.
            if name == "windowed_conv":
                import window_matrix as wmx
                base = _ours(tracer, f"{base_th}+windowed")
                W = wmx.load_wmatrix(tracer, np.asarray(base["info"]["observable"].k[0]))
            i_fid = _mcmc.build(tracer, base_th, cosmo="fiducial", wmatrix=W,
                                windowed_cov=name in ("windowed", "windowed_conv"))
            C = np.array(i_fid["cov_components"]["C_total"], copy=True)
        info = _mcmc.build(tracer, base_th, cosmo="dr1_map", wmatrix=W,
                           cov_override=C)
    except (KeyError, FileNotFoundError, ValueError) as exc:
        print(f"  [desi-cfg] {tracer} ({name}): unavailable ({exc})")
        _DESICFG_CACHE[key] = None
        return None
    _DESICFG_CACHE[key] = _fisher_targets_from_info(info)
    print(f"  [desi-cfg] {tracer} ({name}): ok")
    return _DESICFG_CACHE[key]


def _series_fisher(name, tracer, theory, run_fisher, fisher_cosmo="fiducial"):
    """Fisher targets for one (series, tracer), at the requested cosmology.

    S144a/S144c. THREE evaluation points, answering three different questions:

    "desi"      derivatives at dr1_map, covariance at the fiducial -- DESI's
        OWN configuration (`mcmc.py:cosmology`), assembled by
        `_desi_config_targets`. The right setting for a CLOSURE test, because
        DESI's published sigmas carry a fiducial-built covariance and comparing
        against them with any other covariance cosmology compares a different
        estimate to theirs.
    "fiducial"  both at the fiducial. Every ingredient names one cosmology, so
        this is the clean setting for comparing COVARIANCES against each other.
    "chains"    both at dr1_map, from the block each chain stored. The only
        setting in which Fisher vs MCMC is an ESTIMATOR comparison.

    Sizes, mean D_J on thecov: 0.827 (desi), 0.828 (fiducial), 0.784 (chains).
    The first two agree in the MEAN only -- per tracer the derivative move runs
    -4.9% (BGS) to +11.7% (QSO), three up and three down. An earlier note here
    called the axis a uniform ~3%; that was the mean concealing the spread, the
    same error as S144b.

    "fiducial" (default): `_cov_series_targets`, i.e. `our_forecast` at
        FID_SAMPLE. The frame our thecov kernels, window and covariance are all
        built in, and the frame DESI's own EZmock ShapeFit covariance is built
        in. Use it whenever the question is "how does this covariance compare
        to DESI's".
    "chains": the Fisher each chain stored, at the cosmology it sampled
        (dr1_map). Use it for the ESTIMATOR question -- Fisher vs MCMC is only
        an estimator comparison if both sit at one cosmology.

    Neither reproduces DESI exactly: per `mcmc.py:cosmology`, their sigmas come
    from a covariance at the FIDUCIAL with only the theory at the MAP, a mixed
    case this pipeline cannot build and whose sign is unpredictable.

    Returns `_cov_series_targets`' key layout, so `fsr_frac` rather than the
    JSON's `sigma_f_sigmar_frac`.
    """
    if fisher_cosmo == "desi":
        tg = _desi_config_targets(name, tracer, theory)
        if tg is not None:
            return tg
        return _cov_series_targets(name, tracer, theory)
    if fisher_cosmo == "chains":
        f = (run_fisher or {}).get(tracer)
        if f is not None:
            out = dict(f)
            out["fsr_frac"] = f["sigma_f_sigmar_frac"]
            return out
    return _cov_series_targets(name, tracer, theory)


def _cosmo_note(fisher_cosmo, has_chains):
    """One line naming the evaluation point(s), for a title or suptitle.

    Says BOTH when they differ, because a fiducial Fisher beside a dr1_map MCMC
    is the S130 confound and must not be silent about it.
    """
    if fisher_cosmo == "desi":
        return ("DESI config: derivatives at dr1_map, covariance at fiducial"
                + ("; MCMC at dr1_map" if has_chains else ""))
    if fisher_cosmo == "chains":
        return "all at dr1_map"
    if has_chains:
        return "Fisher at fiducial, MCMC at dr1_map"
    return "Fisher at fiducial"


def _dj_equiv_sigma(dj, k=4):
    """D_J -> the uniform sigma error that alone would produce it (S130a).

    Inverts `D_J = 0.5 k (c^2 + 1/c^2 - 2)`. A reference point only: it maps a
    scalar to a scalar, so it cannot say how much of a D_J is scale and how
    much is orientation.
    """
    if not np.isfinite(dj) or dj <= 0:
        return 0.0
    u = 1.0 + dj / k + np.sqrt((1.0 + dj / k) ** 2 - 1.0)
    return float(np.sqrt(u) - 1.0)


_SK4 = ["sigma_qiso", "sigma_qap", "sigma_f_sigmar_frac", "sigma_m"]


def _dj_pair(sig, rho, dsig, drho):
    """Jeffreys divergence between two zero-mean 4x4 Gaussians."""
    import itertools
    P = list(itertools.combinations(range(4), 2))

    def mat(s, r):
        C = np.diag(np.asarray(s, float) ** 2)
        for k, (i, j) in enumerate(P):
            C[i, j] = C[j, i] = r[k] * s[i] * s[j]
        return C

    A, B = mat(sig, rho), mat(dsig, drho)
    try:
        return jeffreys(A, B)          # k from A.shape[0]; was hardcoded -8.0
    except np.linalg.LinAlgError:
        return float("nan")



def plot_score(data, tracers, out_path, series, theory="rept",
               mcmc_config="marg", fisher_cosmo="fiducial"):
    """D_J per method, split into the two questions it answers.

    LEFT: the covariance-and-window CHOICES, ranked, with BOTH estimators shown
    per series (Fisher and MCMC) at the MATCHED cosmology dr1_map -- see the
    S144 note at the build site for why fiducial was the wrong scoring point.
    Series with no chains keep a single hatched Fisher bar at the fiducial
    cosmology, because `our_forecast` takes no cosmology argument; the hatching
    is what keeps that mixing visible rather than silent (the S130 confound).

    RIGHT: the estimator effect, per tracer, at MATCHED cosmology (dr1_map),
    read from each chain's own stored `fisher` block. Kept separate from the
    left panel deliberately: mixing the two is the S130 confound that inverted
    thecov's estimator conclusion (S130c).
    """
    import json as _json
    from pathlib import Path as _Path

    right = {}
    for name, run_dir in series:
        if not run_dir:
            continue
        acc = {}
        for f in sorted(_Path(run_dir).glob("mcmc_%s_*.json" % mcmc_config)):
            for t, b in _json.loads(f.read_text()).items():
                e = acc.setdefault(t, {"fisher": b["fisher"], "desi": b["desi"],
                                       "mcmc": {}})
                e["mcmc"].update(b.get("mcmc", {}))
        per = {}
        for t, v in acc.items():
            sd = sorted(v["mcmc"])
            if not sd:
                continue
            ref = v["desi"]
            dv = [ref[k] for k in _SK4]
            dr = [ref[n] for n in _RHO_NAMES]
            # S144a. The Fisher half honours --fisher-cosmo: "chains" uses the
            # block the chain stored (dr1_map, matched to its own MCMC), while
            # "fiducial" rebuilds at FID_SAMPLE. Only the former makes this an
            # estimator comparison; the latter is the covariance question, and
            # the title says which is on screen.
            if fisher_cosmo == "chains":
                fs = [v["fisher"][k] for k in _SK4]
                fr = [v["fisher"][n] for n in _RHO_NAMES]
            else:
                tg = _series_fisher(name, t, theory, None, fisher_cosmo)
                if tg is None:
                    continue
                fs = [tg["sigma_qiso"], tg["sigma_qap"], tg["fsr_frac"],
                      tg["sigma_m"]]
                fr = [tg[n] for n in _RHO_NAMES]
            per[t] = (
                _dj_pair(fs, fr, dv, dr),
                _dj_pair(np.mean([[v["mcmc"][x][k] for k in _SK4] for x in sd], 0),
                         np.mean([[v["mcmc"][x][n] for n in _RHO_NAMES] for x in sd], 0),
                         dv, dr))
        if per:
            right[name] = per

    # S144. The left panel used to be Fisher-only, at whatever cosmology
    # `_cov_series_targets` gives (the fiducial). It now shows both estimators
    # and honours --fisher-cosmo, so the panel states which question it answers
    # instead of implying the covariance one while drawing a mixed pair.
    #
    # S144b: the cosmology itself is worth ~3% on thecov (0.828 fiducial vs
    # 0.805 dr1_map), NOT the factor of two an earlier note here claimed -- that
    # figure conflated the cosmology with the window on the derivatives.
    #
    # So: whenever a series has chains, BOTH its bars come from the per-tracer
    # dr1_map values already assembled in `right` (the chain's own stored
    # `fisher` block plus its seed-averaged `mcmc` block), and the panel shows
    # the estimator effect instead of hiding it.
    #
    # `our_forecast` is hardwired to FID_SAMPLE and takes no cosmology, so a
    # chainless series (`bundle_rot`, `windowed_conv` -- Fisher-only by
    # construction) still cannot be put at dr1_map. Those keep their fiducial
    # bar, drawn hatched and labelled, so the S130 confound of silently mixing
    # cosmologies in one ranking stays visible rather than averaged away.
    left = []
    for name, _ in series:
        per = right.get(name)
        if per:
            got = [t for t in tracers if t in per]
            if got:
                left.append((name,
                             float(np.mean([per[t][0] for t in got])),
                             float(np.mean([per[t][1] for t in got])), True))
                continue
        vals = []
        for t in tracers:
            ref = data[t]["desi"]
            tg = _cov_series_targets(name, t, theory)
            if tg is None:
                continue
            vals.append(_dj_pair(
                [tg["sigma_qiso"], tg["sigma_qap"], tg["fsr_frac"], tg["sigma_m"]],
                [tg[n] for n in _RHO_NAMES],
                [ref[k] for k in _SK4], [ref[n] for n in _RHO_NAMES]))
        if vals:
            left.append((name, float(np.mean(vals)), None, False))
    # Rank by the best estimator a series can offer: MCMC where it exists.
    left.sort(key=lambda r: r[2] if r[2] is not None else r[1])

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(14.5, 5.2),
                                   gridspec_kw={"width_ratios": [1.15, 1.0]})
    y = np.arange(len(left), dtype=float)
    h = 0.38
    for i, (name, f_, m_, chained) in enumerate(left):
        c = _COV_SERIES[name][1]
        if chained:
            axL.barh(i - h / 2, f_, height=h, color=c, alpha=0.35,
                     edgecolor=c, lw=1.2)
            axL.barh(i + h / 2, m_, height=h, color=c, alpha=0.9)
            axL.text(f_ + 0.02, i - h / 2, "%.3f  Fisher" % f_,
                     va="center", fontsize=8)
            axL.text(m_ + 0.02, i + h / 2, "%.3f  MCMC" % m_,
                     va="center", fontsize=8)
        else:
            axL.barh(i, f_, height=h * 1.6, color=c, alpha=0.45, hatch="///",
                     edgecolor=c, lw=1.2)
            axL.text(f_ + 0.02, i,
                     "%.3f  Fisher%s" % (f_, ", fid. cosmo"
                                         if fisher_cosmo == "chains" else ""),
                     va="center", fontsize=8, style="italic")
    axL.set_yticks(y)
    axL.set_yticklabels([_COV_SERIES[n][0] for n, _, _, _ in left], fontsize=9)
    axL.invert_yaxis()
    axL.set_xlim(0, max(max(f_, m_ if m_ is not None else 0)
                        for _, f_, m_, _ in left) * 1.55)
    axL.set_xlabel("$D_J$ vs DESI DR1   (0 = identical, lower is better)")
    axL.set_title("Covariance + window choice, both estimators", fontsize=10)
    axL.grid(axis="x", alpha=0.3)

    x = np.arange(len(tracers))
    for name, per in right.items():
        c = _COV_SERIES[name][1]
        f_ = [per[t][0] if t in per else np.nan for t in tracers]
        m_ = [per[t][1] if t in per else np.nan for t in tracers]
        for xi, a, b in zip(x, f_, m_):
            if np.isfinite(a) and np.isfinite(b):
                axR.annotate("", xy=(xi, b), xytext=(xi, a),
                             arrowprops=dict(arrowstyle="->", color=c, lw=1.3,
                                             alpha=0.8))
        axR.plot(x, f_, MARKER_FISHER, mfc="none", color=c, ms=MS_FISHER,
                 label=_COV_SERIES[name][0] + " - Fisher")
        axR.plot(x, m_, MARKER_MCMC, color=c, ms=MS_MCMC,
                 label=_COV_SERIES[name][0] + " - MCMC")
    axR.set_xticks(x)
    axR.set_xticklabels(tracers, rotation=30, ha="right")
    axR.set_ylabel("$D_J$ vs DESI DR1")
    axR.set_title("Estimator effect, per tracer", fontsize=10)
    axR.legend(fontsize=7.5, loc="best")
    axR.grid(alpha=0.3)

    # S144c. The evaluation cosmology is deliberately NOT on the figure for now.
    # Under the default the panels are mixed -- Fisher at the fiducial, MCMC at
    # dr1_map, because every sweep on disk sampled dr1_map and a posterior
    # cannot be relocated after the fact -- and a one-line note read as though
    # the whole figure sat at the MAP. `_cosmo_note` is kept for when that is
    # worth stating again (e.g. once a fiducial sweep exists).
    fig.suptitle("ShapeFit target 4x4 vs DESI DR1 - Jeffreys divergence",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    print("  wrote %s" % out_path)
    return left, right


def _parse_cov_series(specs):
    """['windowed', 'bundle_full=/path'] -> [(name, dir or None), ...]."""
    out = []
    for spec in specs:
        nm, _, dd = spec.partition("=")
        if nm not in _COV_SERIES:
            raise SystemExit(f"--cov-series: unknown covariance {nm!r}; "
                             f"choose from {sorted(_COV_SERIES)}")
        out.append((nm, dd or None))
    return out


def score_vs_desi(data, tracers, series, theory="rept", mcmc_config="marg",
                  fisher_cosmo="fiducial"):
    """Quantify each method's agreement with DESI's published 4x4.

    Three numbers per method, because they answer different questions and a
    method can win one and lose another:

      sigma    mean |sigma/DESI - 1| over the 4 targets. Scale only.
      rho      mean |rho - rho_DESI| over the 6 pairs. Orientation only.
               Absolute, not relative: rho can sit near zero or change sign, so
               a ratio is meaningless (S124).
      D_J      Jeffreys divergence between the two 4x4 Gaussians,
               KL(ours||DESI) + KL(DESI||ours), which is
                   0.5*[tr(B^-1 A) + tr(A^-1 B) - 2k]
               for zero-mean A, B. This is the only one of the three that sees
               scale and orientation TOGETHER, and it is the honest single
               number: an emulator consumer draws from the full 4x4, not from
               four sigmas and six rho separately. 0 = identical; it grows
               quadratically in the mismatch, so treat it as a ranking, not a
               percentage.

    Both sides are built in the SAME units (qiso/qap/f_sigmar fractional, m
    absolute), so the divergence is invariant to that choice.
    """
    import itertools
    names = ["qiso", "qap", "f_sigmar", "m"]
    pairs = list(itertools.combinations(range(4), 2))

    def matrix(sig, rho):
        C = np.diag(np.asarray(sig, dtype=float) ** 2)
        for k, (i, j) in enumerate(pairs):
            C[i, j] = C[j, i] = rho[k] * sig[i] * sig[j]
        return C

    def _dj_or_nan(A, B):
        """util.jeffreys, but a singular pair leaves a GAP in the figure rather
        than failing the whole plot."""
        try:
            return jeffreys(A, B)
        except np.linalg.LinAlgError:
            return float("nan")

    rows = []
    for name, run_dir in series:
        mcmc = _load_mcmc(tracers, run_dir=run_dir, config=mcmc_config) if run_dir else {}
        fish = _load_run_fisher(tracers, run_dir, mcmc_config) if run_dir else {}
        for est in ("Fisher", "MCMC"):
            acc = {"sigma": [], "rho": [], "DJ": []}
            n_fid = 0
            for t in tracers:
                ref = data[t]["desi"]
                dsig = [ref["sigma_qiso"], ref["sigma_qap"],
                        ref["sigma_f_sigmar_frac"], ref["sigma_m"]]
                drho = [ref[n] for n in _RHO_NAMES]
                if est == "Fisher":
                    if fisher_cosmo == "chains" and t in fish:
                        # Matched cosmology (dr1_map), from the chain's own
                        # stored block -- see _load_run_fisher.
                        f = fish[t]
                        sig = [f["sigma_qiso"], f["sigma_qap"],
                               f["sigma_f_sigmar_frac"], f["sigma_m"]]
                        rho = [f[n] for n in _RHO_NAMES]
                    else:
                        tg = _series_fisher(name, t, theory, None, fisher_cosmo)
                        if tg is None:
                            continue
                        if fisher_cosmo == "chains":
                            n_fid += 1
                        sig = [tg["sigma_qiso"], tg["sigma_qap"], tg["fsr_frac"],
                               tg["sigma_m"]]
                        rho = [tg[n] for n in _RHO_NAMES]
                else:
                    if t not in mcmc:
                        continue
                    m = mcmc[t]
                    sig = [m["sigma_qiso"][0], m["sigma_qap"][0],
                           m["sigma_f_sigmar_frac"][0], m["sigma_m"][0]]
                    rho = [m[n][0] for n in _RHO_NAMES]
                acc["sigma"].append(np.mean(np.abs(np.array(sig) / np.array(dsig) - 1)))
                acc["rho"].append(np.mean(np.abs(np.array(rho) - np.array(drho))))
                acc["DJ"].append(_dj_or_nan(matrix(sig, rho),
                                            matrix(dsig, drho)))
            if acc["sigma"]:
                # Mark a row whose Fisher had to fall back to the fiducial
                # cosmology, so it is never silently ranked against dr1_map ones.
                if n_fid:
                    est = est + " (fid)"
                rows.append((_COV_SERIES[name][0], est, len(acc["sigma"]),
                             float(np.mean(acc["sigma"])),
                             float(np.mean(acc["rho"])),
                             float(np.nanmean(acc["DJ"]))))

    w = max(len(r[0]) for r in rows) + 2
    print(f"\n{'method':<{w}}{'est':>13}{'n':>4}{'|sigma/DESI-1|':>16}"
          f"{'|drho|':>10}{'Jeffreys D':>13}")
    print("-" * (w + 50))
    for lab, est, n, a, b, c in rows:
        print(f"{lab:<{w}}{est:>13}{n:>4}{a:>16.3f}{b:>10.4f}{c:>13.3f}")
    print("\n  sigma/rho are means over tracers; D_J is the Jeffreys divergence "
          "between\n  the full 4x4 Gaussians, which is the one that sees scale "
          "and orientation\n  together. Lower is better throughout.")
    return rows


def plot_forecast_cov_series(data, tracers, out_path, series, theory="rept",
                             mcmc_config="marg", relative=False,
                             fisher_cosmo="fiducial"):
    """One point per (covariance, estimator): COLOUR = covariance, SHAPE = estimator.

    `series` is [(name, mcmc_dir or None)] with name a key of `_COV_SERIES`.
    Each contributes a Fisher circle and, where chains exist, an MCMC diamond
    with seed-rms error bars, both in that covariance's colour. So a vertical
    colour pair reads as "what the estimator is worth under this C" and a
    same-shape colour pair as "what C is worth under this estimator" -- the two
    halves the earlier plots confounded, since their MCMC came from DESI's
    covariance while their Fisher came from ours.

    Every series sits on its tracer's x with no dodge, so points are directly
    comparable by eye. Fisher is drawn as an OPEN circle and MCMC as a filled
    diamond on top: coincident points then read as a diamond inside a ring
    instead of the diamond simply hiding the circle, which is the common case
    here since the estimator moves sigma far less than the covariance does.

    `relative` plots `sigma/sigma_DESI - 1` in percent instead of sigma itself.
    Same 24 numbers, different vertical coordinate, and it exists because the
    absolute view cannot be read as an error: the marker gap is in the panel's
    own units, so a given gap means a different percentage in each panel and
    the four are not comparable by eye. In relative mode DESI is the zero line,
    every panel shares one scale, and the dashed line per series is its SIGNED
    MEAN -- the `bias` column of `score`, drawn where the points are so it is
    visible how much of it is a few tracers.
    """
    fig, axes = _forecast_axes(tracers)
    n = len(series)
    dodge = np.zeros(n)
    loaded = [(name, _load_mcmc(tracers, run_dir=d, config=mcmc_config) if d else {})
              for name, d in series]
    # S144: Fisher at the chains' own cosmology where they exist -- see _series_fisher.
    fishers = {name: (_load_run_fisher(tracers, d, mcmc_config) if d else {})
               for name, d in series}

    def _rel(v, t, key):
        """sigma -> percent error against DESI, or sigma unchanged."""
        if not relative:
            return v
        d = data[t]["desi"].get(key, np.nan)
        return 100.0 * (v / d - 1.0) if np.isfinite(d) and d else np.nan

    for ax, (key, ylabel) in zip(axes, _FORECAST_PANELS):
        if relative:
            ax.axhline(0.0, color="black", lw=1.4, zorder=6)
            ax.axhspan(-10.0, 10.0, color="gray", alpha=0.12, zorder=0)
        else:
            xd, yd = [], []
            for i, t in enumerate(tracers):
                d = data[t]["desi"].get(key, np.nan)
                if np.isfinite(d):
                    xd.append(i); yd.append(d)
            ax.scatter(xd, yd, marker=MARKER_DESI, s=area(MS_DESI),
                       color="black", linewidths=LW_DESI, zorder=Z_DESI,
                       label="DESI published")
        for si, ((name, mcmc), off) in enumerate(zip(loaded, dodge)):
            colour = _COV_SERIES[name][1]
            xf, yf, xm, ym, em = [], [], [], [], []
            for i, t in enumerate(tracers):
                tg = _series_fisher(name, t, theory, fishers.get(name), fisher_cosmo)
                if tg is not None:
                    v = tg["fsr_frac"] if key == "sigma_f_sigmar_frac" else tg.get(key, np.nan)
                    if np.isfinite(v):
                        xf.append(i + off); yf.append(_rel(v, t, key))
                if t in mcmc and key in mcmc[t]:
                    mu, sd = mcmc[t][key]
                    xm.append(i + off); ym.append(_rel(mu, t, key))
                    # In relative mode the seed rms has to be rescaled too, or
                    # the bar is in sigma units on a percent axis.
                    d = data[t]["desi"].get(key, np.nan)
                    em.append(100.0 * sd / d if relative and np.isfinite(d) and d
                              else sd)
            ax.scatter(xf, yf, marker=MARKER_FISHER, s=area(MS_FISHER),
                       facecolors="none", edgecolors=colour,
                       linewidth=LW_FISHER, zorder=Z_FISHER)
            if xm:
                if any(e > 0 for e in em):
                    ax.errorbar(xm, ym, yerr=em, fmt="none", ecolor=colour,
                                elinewidth=1.3, capsize=4, capthick=1.3,
                                zorder=Z_ERRORBAR)
                ax.scatter(xm, ym, marker=MARKER_MCMC, s=area(MS_MCMC),
                           color=colour, linewidth=0, zorder=Z_MCMC)
            # No ratio-to-DESI labels here, unlike the legacy plot. Four series
            # means up to eight numbers per tracer per panel, and since a
            # series' Fisher and MCMC usually sit within a marker width their
            # labels collide however they are offset. The comparison this plot
            # is for -- colour gaps against shape gaps -- is read off the
            # marker positions; the numbers live in the CHANGELOG.
        ax.set_ylabel((ylabel + r"  $/\,$DESI $-1$  [%]") if relative else ylabel)
        if not relative:
            ax.set_ylim(0.0, None)
        ax.grid(alpha=0.25, linestyle="--", linewidth=0.7, axis="y")

    handles = [Line2D([0], [0], marker=MARKER_DESI, linestyle="",
                      markersize=MS_DESI, markeredgewidth=LW_DESI,
                      color="black",
                      label="DESI published, 2411.12021 App. A")]
    if relative:
        handles = [Line2D([0], [0], color="black", lw=1.4,
                          label="DESI published, 2411.12021 App. A (zero line)"),
                   Line2D([0], [0], color="gray", lw=6, alpha=0.35,
                          label=r"$\pm$10%")]
    for (name, _), (_, mcmc) in zip(series, loaded):
        label, colour = _COV_SERIES[name]
        handles.append(
            Line2D([0], [0], marker=MARKER_FISHER, linestyle="", markersize=MS_FISHER,
                   markerfacecolor="none", markeredgecolor=colour,
                   markeredgewidth=LW_FISHER, label=f"Fisher, {label}"))
        # Only if chains were actually found. A legend entry for a series with
        # no markers is how the published PNG came to advertise "MCMC, error
        # bar = seed rms" over a figure containing no MCMC points at all.
        if mcmc:
            handles.append(
                Line2D([0], [0], marker=MARKER_MCMC, linestyle="", markersize=MS_MCMC,
                       markerfacecolor=colour, markeredgecolor="none",
                       label=f"MCMC, {label} (error bar = seed rms)"))
    axes[0].legend(handles=handles, fontsize=7, loc="upper right")
    _xticks(axes[-1], tracers)
    axes[0].set_title(f"ShapeFit forecast vs DESI DR1 published{_theory_tag(theory)}"
                      + ("  --  RELATIVE, color = covariance, shape = estimator"
                         if relative else
                         "  --  color = covariance, shape = estimator"))
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"  wrote {out_path}")


def plot_forecast(data, tracers, out_path, theory="rept", desi_cov=False,
                  windowed=False, mcmc_dir=None, mcmc_config="marg"):
    """sigma per compressed parameter: DESI published vs Fisher vs MCMC.

    Modelled on bao/comparison_plots.py `_plot_forecast`, minus the bundle
    series -- shapefit has one covariance, so what varies is the ESTIMATOR:
    blue circle = Fisher, orange diamond = MCMC, black cross = DESI. Colour and
    marker both carry the estimator so the two series stay separable where they
    overlap (LRG2/QSO sit within a marker width of each other).
    """
    mcmc = _load_mcmc(tracers, run_dir=mcmc_dir, config=mcmc_config)
    swap = {t: _ours_desi_cov(t, theory) for t in tracers} if desi_cov else {}
    # The windowed Fisher as a fourth series (S108-S113), added the same way as
    # the S94 swap rather than as a separate figure -- the point is to see the
    # unwindowed and windowed forecasts against DESI on ONE axis.
    win = {}
    if windowed:
        for t in tracers:
            tg = dict(_ours(t, f"{theory}+windowed")["targets"])
            tg["fsr_frac"] = tg["sigma_f_sigmar"] / float(
                _ours(t, f"{theory}+windowed")["info"]["f_sigmar_fid"])
            win[t] = tg
    x = np.arange(len(tracers), dtype=float)
    c_fisher, c_mcmc, c_desi = "tab:blue", "tab:orange", "black"
    c_swap, c_win = "tab:green", "tab:red"

    fig, axes = _forecast_axes(tracers)
    for ax, (key, ylabel) in zip(axes, _FORECAST_PANELS):
        xd, yd, xf, yf, xm, ym, em = [], [], [], [], [], [], []
        xs_, ys_ = [], []
        xw_, yw_ = [], []
        for i, t in enumerate(tracers):
            d = data[t]["desi"].get(key, np.nan)
            if np.isfinite(d):
                xd.append(i); yd.append(d)
            tg = data[t]["theories"][theory]["targets"]
            f = tg["fsr_frac"] if key == "sigma_f_sigmar_frac" else tg.get(key, np.nan)
            if np.isfinite(f):
                xf.append(i); yf.append(f)
            if t in mcmc and key in mcmc[t]:
                mu, sd = mcmc[t][key]
                xm.append(i); ym.append(mu); em.append(sd)
            wv = win.get(t)
            if wv is not None:
                v = (wv["fsr_frac"] if key == "sigma_f_sigmar_frac"
                     else wv.get(key, np.nan))
                if np.isfinite(v):
                    xw_.append(i); yw_.append(v)
            sw = swap.get(t)
            if sw is not None:
                v = sw["fsr_frac"] if key == "sigma_f_sigmar_frac" else sw.get(key, np.nan)
                if np.isfinite(v):
                    xs_.append(i); ys_.append(v)
        ax.scatter(xd, yd, marker=MARKER_DESI, s=area(MS_DESI), color=c_desi,
                   linewidths=LW_DESI, zorder=Z_DESI, label="DESI published")
        ax.scatter(xf, yf, marker=MARKER_FISHER, s=area(MS_FISHER),
                   facecolors="none", edgecolors=c_fisher, linewidth=LW_FISHER,
                   zorder=Z_FISHER, label="Fisher")
        if xm:
            if any(e > 0 for e in em):
                ax.errorbar(xm, ym, yerr=em, fmt="none", ecolor=c_mcmc,
                            elinewidth=1.3, capsize=4, capthick=1.3,
                            zorder=Z_ERRORBAR)
            ax.scatter(xm, ym, marker=MARKER_MCMC, s=area(MS_MCMC), color=c_mcmc,
                       linewidth=0, zorder=Z_MCMC, label="MCMC")
        # Both extra series are Fisher under a DIFFERENT covariance, so they
        # keep the Fisher ring and separate by colour -- the same rule
        # plot_forecast_cov_series uses.
        if xs_:
            ax.scatter(xs_, ys_, marker=MARKER_FISHER, s=area(MS_FISHER),
                       facecolors="none", edgecolors=c_swap,
                       linewidth=LW_FISHER, zorder=Z_FISHER,
                       label="Fisher, DESI cov")
        if xw_:
            ax.scatter(xw_, yw_, marker=MARKER_FISHER, s=area(MS_FISHER),
                       facecolors="none", edgecolors=c_win,
                       linewidth=LW_FISHER, zorder=Z_FISHER,
                       label="Fisher, windowed cov")

        # Ratio-to-DESI labels, inherited from the retired `sigma` plot. Both
        # estimators get one: the Fisher/DESI vs MCMC/DESI comparison is the
        # whole point of the plot (CHANGELOG S94), so printing only Fisher
        # would hide half of it.
        #
        # They are offset HORIZONTALLY -- Fisher left, MCMC right -- rather
        # than stacked below the point as `plot_sigma` did. That version used a
        # fixed (0, -14) offset with no collision handling, so any label whose
        # point sat near DESI's or near the axis floor was overprinted or
        # clipped, which is exactly the cases worth reading (LRG1 sigma(qiso),
        # QSO sigma(m)). Fisher, MCMC and DESI all share an x, so separating in
        # x is what actually keeps them apart.
        # With the swap series on, the labelled pair becomes Fisher-vs-
        # Fisher-with-DESI-cov -- that pair IS the S94 decomposition. MCMC keeps
        # its marker but loses its number: three labels under four coincident
        # markers is what the horizontal offset was introduced to avoid.
        desi_at = dict(zip(xd, yd))
        pairs = (((xf, yf, -7, "right", c_fisher), (xw_, yw_, 7, "left", c_win))
                 if windowed else
                 ((xf, yf, -7, "right", c_fisher), (xs_, ys_, 7, "left", c_swap))
                 if desi_cov else
                 ((xf, yf, -7, "right", c_fisher), (xm, ym, 7, "left", c_mcmc)))
        for xs, ys, dx, ha, colour in pairs:
            for xi, yi in zip(xs, ys):
                ref = desi_at.get(xi)
                if ref is None or not np.isfinite(ref) or ref == 0:
                    continue
                ax.annotate(f"{yi / ref:.2f}", (xi, yi),
                            textcoords="offset points", xytext=(dx, -12),
                            ha=ha, fontsize=7, color=colour, zorder=6,
                            annotation_clip=False)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0.0, None)
        ax.grid(alpha=0.25, linestyle="--", linewidth=0.7, axis="y")

    handles = [
        Line2D([0], [0], marker=MARKER_DESI, linestyle="", markersize=MS_DESI,
               markeredgewidth=LW_DESI, color=c_desi,
               label="DESI published, 2411.12021 App. A"),
        Line2D([0], [0], marker=MARKER_FISHER, linestyle="", markersize=MS_FISHER,
               markerfacecolor="none", markeredgecolor=c_fisher,
               markeredgewidth=LW_FISHER, label="Fisher"),
        Line2D([0], [0], marker=MARKER_MCMC, linestyle="", markersize=MS_MCMC,
               markerfacecolor=c_mcmc, markeredgecolor="none",
               label="MCMC, error bar = seed rms"),
    ]
    if desi_cov:
        handles.append(
            Line2D([0], [0], marker=MARKER_FISHER, linestyle="",
                   markersize=MS_FISHER, markerfacecolor="none",
                   markeredgecolor=c_swap, markeredgewidth=LW_FISHER,
                   label="Fisher, DESI covariance (S94 swap)"))
    if windowed:
        handles.append(
            Line2D([0], [0], marker=MARKER_FISHER, linestyle="",
                   markersize=MS_FISHER, markerfacecolor="none",
                   markeredgecolor=c_win, markeredgewidth=LW_FISHER,
                   label="Fisher, thecov windowed covariance"))
    axes[0].legend(handles=handles, loc="best", frameon=True, fontsize=9)
    axes[0].set_title(f"ShapeFit forecast vs DESI DR1 published{_theory_tag(theory)}"
                      + ("   (numbers: unwindowed / windowed)" if windowed else
                         "   (numbers: Fisher / DESI-cov)" if desi_cov else ""))
    _xticks(axes[-1], tracers)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    print(f"  wrote {out_path}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                               formatter_class=argparse.RawDescriptionHelpFormatter)
    # `sigma`, not `forecast`: rho is a forecast too, so the old name named the
    # whole family after one of its members.
    p.add_argument("plot", nargs="?", default="sigma",
                   choices=["rho", "targetcov", "targetcorr", "mean",
                            "sigma", "score", "all"],
                   help="which plot to draw (default: sigma)")
    p.add_argument("--tracers", nargs="+", default=_TRACERS, choices=_TRACERS)
    p.add_argument("--theory", nargs="+", default=["rept"],
                   choices=["kaiser", "rept", "kaiser+windowed", "rept+windowed"],
                   help="'+windowed' uses the thecov windowed covariance "
                        "(S108-S113) with the same theory; pass both to put "
                        "them side by side in one figure")
    # NOT --reference: that name is already taken by the `mean` plot, which
    # uses it for a different axis entirely (fiducial vs dr1 best-fit).
    p.add_argument("--matrix-reference",
                   choices=["published", "desicov", "desicov_syst"],
                   default="published",
                   help="targetcov/targetcorr: what the middle row and residual "
                        "compare against. 'published' = DESI's result "
                        "(end-to-end); 'desicov' = DESI's COVARIANCE through our "
                        "Fisher, which isolates C (S94 swap)")
    p.add_argument("--windowed", action="store_true",
                   help="forecast plot: add the thecov windowed-covariance "
                        "Fisher as a fourth series (S108-S113)")
    p.add_argument("--mcmc-dir", default=None,
                   help="forecast plot: directory of ONE mcmc.py run to draw "
                        "the MCMC series from (mcmc_{config}_{tracer}*.json). "
                        "Without it the legacy logs/shapefit_mcmc_*.json glob "
                        "is used, which unions every run ever written there -- "
                        "the cause of the stale markers on the published PNG. "
                        "The run's basename is appended to the filename so "
                        "runs cannot overwrite each other.")
    p.add_argument("--fisher-cosmo", default="fiducial",
                   choices=["desi", "fiducial", "chains"],
                   help="Where to evaluate the Fisher for sigma/rho/score "
                        "(S144a). 'fiducial' (default) = our_forecast at "
                        "FID_SAMPLE, the frame the thecov kernels, window and "
                        "covariance are built in, and the frame DESI's EZmock "
                        "ShapeFit covariance is built in -- use it to compare "
                        "COVARIANCES. 'chains' = the Fisher each chain stored, "
                        "at the cosmology it sampled (dr1_map) -- use it to "
                        "compare ESTIMATORS, since Fisher vs MCMC only means "
                        "something at one cosmology. 'desi' is DESI's OWN "
                        "setup -- derivatives at dr1_map, covariance at the "
                        "fiducial -- and is the right one for a CLOSURE test "
                        "against their published sigmas; it costs two "
                        "likelihood builds per tracer. Mean D_J on thecov: "
                        "0.827 desi, 0.828 fiducial, 0.784 chains, but the "
                        "first two agree only in the MEAN (per tracer -4.9%% to "
                        "+11.7%%). Non-default settings tag the output filename.")
    p.add_argument("--mcmc-config", default="marg", choices=["marg", "plain"],
                   help="sigma plot: which --mcmc-dir config to read.")
    p.add_argument("--cov-series", nargs="+", default=None,
                   metavar="NAME[=MCMC_DIR]",
                   help="sigma plot: draw one Fisher circle and one MCMC "
                        "diamond per covariance, COLOUR = covariance and SHAPE "
                        "= estimator. NAME is one of "
                        f"{sorted(_COV_SERIES)}; append =DIR to attach that "
                        "covariance's chains. Example: "
                        "--cov-series windowed=/path/run_s117 "
                        "bundle=/path/run_s123_bundle. Supersedes --windowed / "
                        "--desi-cov / --mcmc-dir, which colour by ESTIMATOR "
                        "and so confound a covariance change with an estimator "
                        "change when their MCMC and Fisher use different C.")
    p.add_argument("--relative", action="store_true",
                   help="sigma and rho plots with --cov-series: plot "
                        "sigma/sigma_DESI - 1 in percent instead of sigma. "
                        "Same numbers; the absolute view cannot be read as an "
                        "error because each panel's marker gap is in its own "
                        "units. Adds a dashed signed-mean per series, which is "
                        "the `bias` column of `score`. For rho it plots the "
                        "RESIDUAL rho - rho_DESI, not a ratio -- rho crosses "
                        "zero and changes sign, so a ratio is meaningless "
                        "(S124), but the difference is exactly what `score` "
                        "reduces to mean|drho|.")
    p.add_argument("--desi-cov", action="store_true",
                   help="sigma plot only: add the CHANGELOG S94 swap series "
                        "(our Fisher with DESI's covariance substituted, theory "
                        "and marginalization held fixed). Writes a separate "
                        "file so the canonical plot is not overwritten.")
    p.add_argument("--reference", default="fiducial", choices=_REFERENCE_CHOICES,
                   help="`mean` plot only. fiducial: null test against Table 11 "
                        "(default). dr1: generator at DR1's own best-fit LCDM "
                        "against DESI's measured compressed values.")
    args = p.parse_args()

    print(f"Gathering {len(args.tracers)} tracers x {len(args.theory)} theories "
          f"(REPT ~12 s/tracer) ...")
    data = _gather(args.tracers, args.theory)
    tracers = [t for t in args.tracers if t in data]
    # S101: a subset run writes to its own file so a smoke test cannot destroy
    # the canonical six-tracer figure.
    tag = subset_tag(tracers, _TRACERS)
    # S144a: only the non-default cosmology tags the filename, so the existing
    # fiducial names keep pointing at the fiducial figures.
    ftag = {"chains": "_fishchains", "desi": "_fishdesi"}.get(
        args.fisher_cosmo, "")

    if args.plot == "score":
        if not args.cov_series:
            raise SystemExit("score needs --cov-series")
        _ser = _parse_cov_series(args.cov_series)
        score_vs_desi(data, tracers, _ser, theory=args.theory[0],
                      mcmc_config=args.mcmc_config,
                      fisher_cosmo=args.fisher_cosmo)
        _stem = "shapefit_score_by-cov_" + "_".join(n for n, _ in _ser)
        plot_score(data, tracers,
                   plots_dir() / ("%s%s%s.png" % (_stem, ftag, tag)), _ser,
                   theory=args.theory[0], mcmc_config=args.mcmc_config,
                   fisher_cosmo=args.fisher_cosmo)
        return 0

    if args.plot in ("rho", "all"):
        _series = _parse_cov_series(args.cov_series) if args.cov_series else None
        _stem = ("shapefit_rho_vs_desi_by-cov_"
                 + "_".join(n for n, _ in _series) if _series
                 else "shapefit_rho_vs_desi")
        plot_rho(data, tracers,
                 plots_dir() / f"{_stem}{'_relative' if args.relative else ''}{ftag}{tag}.png",
                 cov_series=_series, mcmc_config=args.mcmc_config,
                 theory="rept" if "rept" in args.theory else args.theory[0],
                 relative=args.relative, fisher_cosmo=args.fisher_cosmo)
    if args.plot in ("targetcov", "all"):
        th = "rept" if "rept" in args.theory else args.theory[0]
        _rtag = {"published": "", "desicov": "_vsdesicov",
                 "desicov_syst": "_vsdesicovsyst"}[args.matrix_reference]
        plot_covar_matrix(data, tracers,
                          plots_dir() / f"shapefit_targetcov_matrix_vs_desi{_rtag}{tag}.png",
                          kind="cov", theory=th, reference=args.matrix_reference)
        if "rept+windowed" in args.theory:
            plot_covar_matrix(data, tracers,
                              plots_dir() / f"shapefit_targetcov_matrix_vs_desi_windowed{_rtag}{tag}.png",
                              kind="cov", theory="rept+windowed",
                              reference=args.matrix_reference)
    if args.plot in ("targetcorr", "all"):
        th = "rept" if "rept" in args.theory else args.theory[0]
        _rtag = {"published": "", "desicov": "_vsdesicov",
                 "desicov_syst": "_vsdesicovsyst"}[args.matrix_reference]
        plot_covar_matrix(data, tracers,
                          plots_dir() / f"shapefit_targetcov_corr_vs_desi{_rtag}{tag}.png",
                          kind="corr", theory=th, reference=args.matrix_reference)
        if "rept+windowed" in args.theory:
            plot_covar_matrix(data, tracers,
                              plots_dir() / f"shapefit_targetcov_corr_vs_desi_windowed{_rtag}{tag}.png",
                              kind="corr", theory="rept+windowed",
                              reference=args.matrix_reference)
    if args.plot in ("sigma", "all"):
        th = "rept" if "rept" in args.theory else args.theory[0]
        stem = ("shapefit_sigma_comparison_dr1_desicov" if args.desi_cov
                else "shapefit_sigma_comparison_dr1")
        stem += "_windowed" if args.windowed else ""
        # Provenance in the filename: the MCMC series is the one thing here
        # that comes from a chain rather than being recomputed, so two runs
        # must not land on the same path.
        if args.cov_series:
            series = []
            for spec in args.cov_series:
                name, _, d = spec.partition("=")
                if name not in _COV_SERIES:
                    raise SystemExit(f"--cov-series: unknown covariance {name!r}; "
                                     f"choose from {sorted(_COV_SERIES)}")
                series.append((name, d or None))
            stem = ("shapefit_sigma_comparison_dr1_by-cov_"
                    + "_".join(n for n, _ in series)
                    + ("_relative" if args.relative else ""))
            plot_forecast_cov_series(data, tracers,
                                     plots_dir() / f"{stem}{ftag}{tag}.png",
                                     series, theory=th,
                                     mcmc_config=args.mcmc_config,
                                     relative=args.relative,
                                     fisher_cosmo=args.fisher_cosmo)
        else:
            if args.mcmc_dir:
                stem += f"_{Path(args.mcmc_dir).name}"
            plot_forecast(data, tracers, plots_dir() / f"{stem}{tag}.png", theory=th,
                          desi_cov=args.desi_cov, windowed=args.windowed,
                          mcmc_dir=args.mcmc_dir, mcmc_config=args.mcmc_config)
    if args.plot in ("mean", "all"):
        th = "rept" if "rept" in args.theory else args.theory[0]
        # Distinct filenames so the two references can coexist on disk; plots/
        # has no versioning and a rerun overwrites in place.
        stem = {"fiducial": "shapefit_mean_vs_fiducial",
                "dr1": "shapefit_mean_vs_dr1"}[args.reference]
        plot_mean(data, tracers, plots_dir() / f"{stem}{tag}.png", theory=th,
                  reference=args.reference)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
