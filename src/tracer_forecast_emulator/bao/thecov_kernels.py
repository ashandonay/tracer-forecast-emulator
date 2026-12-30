"""Compute thecov survey-window kernels for one (tracer, N) and save them.

The expensive half of the windowed-covariance calculation, split out so it can
run on NERSC compute nodes while everything downstream stays local.

Why the split. The window kernels are ~2h per (tracer, N) and depend ONLY on
the survey geometry -- randoms, redshift cut, FKP weights. Assembling a
covariance from saved kernels takes minutes, and the Fisher that consumes it
needs desilike, whose NERSC version lags this box (`reference_bedcosmo_env`).
Running kernels remotely and everything else locally therefore buys the
parallelism without importing the version skew: kernels are geometry, and
geometry does not depend on a theory code.

This module deliberately imports NOTHING from the repo -- not `util` (which
pulls torch), not `fkp_analytic_cov`. Every repo-derived quantity (the FKP
pivot, the z range, the parent catalogue) arrives as an explicit argument, so
the NERSC environment needs only numpy, cosmoprimo, mockfactory, pypower,
fitsio and thecov. Generate the arguments with `scripts/make_nersc_joblist.py`,
which does use the repo config, so the two cannot drift.

Output is a pickled `SurveyGeometry` (thecov's own `save`), ~90 MB, portable.
Pull them back and feed them to `bao/nsweep_sigma_impact.py`.

Usage:
    python thecov_kernels.py --label LRG2 --parent LRG --zmin 0.6 --zmax 0.8 \
        --fkp-p0 10000 --n-factor 1.0 --lss-dir /path/to/LSScats \
        --out kernels_LRG2_n1.0.npz
    python thecov_kernels.py cut <bao kernels> <shapefit kernels> --kmax 0.2
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np


def _is_combined_parent(parent):
    """Is this a multi-parent catalogue whose `NX` is per-parent, not the total?"""
    return "+" in str(parent)


class _PlacedCosmology:
    """A curved cosmology seen through the one distance `_load_randoms` reads:
    `comoving_radial_distance` returns the placement radius, chi or D_M."""

    def __init__(self, cosmo, placement):
        self.cosmo, self.placement = cosmo, placement

    def comoving_radial_distance(self, z):
        return (self.cosmo.comoving_radial_distance(z) if self.placement == "chi"
                else self.cosmo.comoving_angular_distance(z))


def _kernel_cosmology(omega_m=None, w0=None, wa=None, omega_k=None, placement=None):
    """The cosmology whose chi(z) places the randoms. `DESI()` when all are None.

    Three conventions, kept apart by the filename (`util.thecov_kernel_path`):

    * `omega_m` alone sets omega_cdm = Omega_m h^2 - omega_b, leaving
      DESI()'s massive neutrino on top, so the realised Omega_m is the requested
      one plus omega_ncdm/h^2 (0.2 -> 0.2014). Every flat-LCDM off-fiducial
      kernel on disk was built this way, so it stays.
    * with `w0`/`wa` the clone sets Omega_m itself, neutrinos included -- the
      same cosmology `core._to_bao_cosmo_params` hands `get_cosmo`, so the
      kernel sits exactly where the true arm's J(z) and theory do.

    * with `omega_k` the clone sets Omega_m and Omega_k, neutrinos inside
      Omega_m, as for w0wa. thecov's FFT box is Euclidean, so a curved survey
      has no exact placement: `placement='chi'` puts the randoms at radius
      chi(z) (radial separations right, transverse ones off by D_M/chi),
      `placement='dm'` at D_M(z) (transverse right, radial off by dD_M/dchi).
      The two kernels bracket the curved geometry; neither is it.

    Flat w0waCDM changes nothing but chi(z) at fixed h, so this is the full
    cosmology dependence and the build is exact.
    """
    from cosmoprimo.fiducial import DESI
    cosmo = DESI()
    if omega_k is not None or placement is not None:
        if omega_m is None or omega_k is None or placement not in ("chi", "dm") \
                or w0 is not None or wa is not None:
            raise ValueError("a curved kernel needs --omega-m, --omega-k and "
                             "--placement chi|dm, without --w0/--wa; got "
                             f"{omega_m}, {omega_k}, {placement!r}, {w0}, {wa}")
        cosmo = cosmo.clone(Omega_m=float(omega_m), Omega_k=float(omega_k))
        print(f"  cosmology: Omega_m = {float(omega_m):.4f}, Omega_k = "
              f"{float(omega_k):+.4f}, randoms at radius "
              f"{'chi' if placement == 'chi' else 'D_M'}", flush=True)
        return _PlacedCosmology(cosmo, placement)
    if w0 is not None or wa is not None:
        if omega_m is None or w0 is None or wa is None:
            raise ValueError("a w0wa kernel needs --omega-m, --w0 and --wa "
                             f"together; got {omega_m}, {w0}, {wa}")
        cosmo = cosmo.clone(Omega_m=float(omega_m), w0_fld=float(w0),
                            wa_fld=float(wa))
        print(f"  cosmology: flat w0waCDM, Omega_m = {float(omega_m):.4f}, "
              f"w0 = {float(w0):.4f}, wa = {float(wa):.4f}", flush=True)
    elif omega_m is not None:
        _h = cosmo["h"]
        cosmo = cosmo.clone(omega_cdm=float(omega_m) * _h * _h - cosmo["omega_b"])
        print(f"  cosmology: Omega_m = {float(omega_m):.4f} "
              f"(fiducial 0.3152)", flush=True)
    return cosmo


def _load_randoms(lss_dir, parent, zmin, zmax, fkp_p0, n_factor, alpha_from_data,
                  omega_m=None, w0=None, wa=None, omega_k=None, placement=None):
    """Randoms in the bin as a mockfactory Catalog, plus alpha.

    `n_factor` scales n(z) the way N_tracers does and RECOMPUTES
    w_FKP = 1/(1 + n P0) from the scaled density rather than reusing the
    catalogue column -- if the weights were held fixed the kernels would be
    N-independent by construction and the whole sweep would assume its answer.
    """
    import fitsio
    from mockfactory import Catalog

    # This single call is the ENTIRE cosmology dependence of the kernels:
    # it is what turns the randoms' redshifts into comoving positions, and the
    # window, the I integrals and the mode counting all follow from those
    # positions. All None keeps DESI's fiducial and reproduces every kernel
    # already on disk.
    cosmo = _kernel_cosmology(omega_m, w0, wa, omega_k, placement)
    files = [f"{parent}_{cap}_{i}_clustering.ran.fits"
             for cap in ("NGC", "SGC") for i in (0, 1)]
    cols = ["RA", "DEC", "Z", "WEIGHT", "NX", "WEIGHT_FKP"]
    chunks, n_tot = {c: [] for c in cols}, 0
    for fn in files:
        p = Path(lss_dir) / fn
        if not p.exists():
            raise FileNotFoundError(p)
        # Announced before the read, not after: on CFS this is minutes per
        # file and silence during the slowest step looks like a hang.
        print(f"  reading {fn} ({p.stat().st_size / 1e9:.1f} GB) ...",
              flush=True)
        t = time.time()
        d = fitsio.read(str(p), columns=cols)
        m = (d["Z"] > zmin) & (d["Z"] < zmax)
        n_tot += int(m.sum())
        for c in cols:
            chunks[c].append(d[c][m])
        print(f"    {m.sum():,} in ({zmin}, {zmax})  [{time.time() - t:.0f}s]",
              flush=True)
    r = {c: np.concatenate(v) for c, v in chunks.items()}
    print(f"  total randoms: {n_tot:,}", flush=True)

    dist = cosmo.comoving_radial_distance(r["Z"])
    ra, dec = np.radians(r["RA"]), np.radians(r["DEC"])
    pos = np.column_stack([dist * np.cos(dec) * np.cos(ra),
                           dist * np.cos(dec) * np.sin(ra),
                           dist * np.sin(dec)])
    # Take the density from DESI's OWN FKP weight, not from the `NX` column.
    #
    # w_FKP = 1/(1 + n P0) by definition, so n = (1/w_FKP - 1)/P0 recovers
    # exactly the density DESI weighted with -- whatever that density is and
    # however it was constructed. That matters for COMBINED bins: LRG3_ELG1's
    # `NX` is each object's PARENT-sample density, so reading it raw builds the
    # kernel at ~half the truth (<nP0> 1.480 against 2.82), while its WEIGHT_FKP
    # was built from the bias-weighted effective density of Valcin et al. 2025
    # (arXiv:2508.05467) Eq. 4.11-4.13. Inverting the weight sidesteps needing
    # b_L, b_E or the tile completeness <C_assign> at all.
    #
    # Verified against the catalogue: for all four single-parent tracers this
    # reproduces `NX` to <=9.2e-16, so it is not a combined-bin special case --
    # it is the same expression everywhere, exact where NX was already right.
    # For LRG3_ELG1 it lands 1.9x NX, and its per-slice profile tracks
    # `nbar_total` to 1% with an implied P0 of 6245 against the 6243.51 that
    # `fkp_p0_for` back-solves independently.
    nz_raw = (1.0 / r["WEIGHT_FKP"].astype("f8") - 1.0) / fkp_p0
    _dev = np.abs(nz_raw - r["NX"].astype("f8")) / np.maximum(
        r["NX"].astype("f8"), 1e-30)
    if _is_combined_parent(parent):
        print(f"  combined bin: density from WEIGHT_FKP, not NX "
              f"(x{np.mean(nz_raw) / np.mean(r['NX']):.3f})", flush=True)
    elif np.median(_dev) > 1e-6:
        # A single-parent bin whose weight does not invert to its own NX means
        # the pivot is wrong for this tracer; that would silently rescale the
        # whole covariance, so stop rather than build on it.
        raise ValueError(
            f"{parent}: (1/WEIGHT_FKP - 1)/P0 disagrees with NX by "
            f"{np.median(_dev):.2e} (median) at P0={fkp_p0:g}. For a "
            f"single-parent bin these are the same quantity, so the pivot is "
            f"wrong -- check `fkp_analytic_cov.fkp_p0_for`.")
    nz = nz_raw * n_factor
    wfkp = 1.0 / (1.0 + nz * fkp_p0)
    print(f"  <nP0> {np.mean(nz) * fkp_p0:.3f}   <w_fkp> {wfkp.mean():.4f}",
          flush=True)

    cat = Catalog(data={"POSITION": pos, "WEIGHT": r["WEIGHT"].astype("f8"),
                        "WEIGHT_FKP": wfkp, "NZ": nz})

    alpha = 1.0
    if alpha_from_data:
        tot = 0.0
        for cap in ("NGC", "SGC"):
            p = Path(lss_dir) / f"{parent}_{cap}_clustering.dat.fits"
            d = fitsio.read(str(p), columns=["Z", "WEIGHT"])
            m = (d["Z"] > zmin) & (d["Z"] < zmax)
            tot += float(d["WEIGHT"][m].sum())
        alpha = tot / float(r["WEIGHT"].sum())
        print(f"  alpha = {tot:,.0f} / {r['WEIGHT'].sum():,.0f} = {alpha:.6f}",
              flush=True)
    return cat, alpha


def validate_kernel_grid(geom, fit_kmin, kmax, dk, kmodes=None, label="",
                         strict=True):
    """Refuse kernels whose miscounted first bin lands inside the fit range.

    thecov's `math.sample_kmodes` returns a wrong Nmodes for the FIRST bin of
    its enumeration (1.607x high for LRG1 at kmin=0.02, against an analytic
    count every other bin reproduces to <=0.6%). The kernel is divided by it, so
    that bin's covariance is ~1.9x too small and bins 1-2 are contaminated
    through the partner-index division. Nothing else notices: such a file has
    the right shape, no NaN, the requested kmodes, and is positive definite.
    For LRG1 it moves sigma(m) by 12%.

    So the check is not "does the grid match" but "is the corrupted bin OUTSIDE
    the fit range" -- i.e. kernel kmin strictly below fit_kmin, by at least one
    bin. kmax and dk must match exactly, since the kernels are only valid on the
    grid they were built for.

    `strict=False` warns instead of raising, for diagnostics that deliberately
    read kmin=0.02 kernels (medians over 36 bins are insensitive to one bin).
    """
    import warnings as _w

    def _fail(msg):
        if strict:
            raise ValueError(f"{label or 'kernels'}: {msg}")
        _w.warn(f"{label or 'kernels'}: {msg}", stacklevel=2)

    g_kmin, g_kmax, g_dk = (getattr(geom, a, None) for a in ("kmin", "kmax", "dk"))
    if g_kmin is None or g_kmax is None or g_dk is None:
        _fail("geometry carries no (kmin, kmax, dk); cannot verify the grid")
        return
    if abs(g_kmax - kmax) > 1e-12 or abs(g_dk - dk) > 1e-12:
        _fail(f"grid mismatch: kernels built on kmax={g_kmax}, dk={g_dk}; "
              f"asked for kmax={kmax}, dk={dk}. Kernels are only valid on the "
              f"grid they were built for -- recompute, do not interpolate.")
    if g_kmin > fit_kmin - dk + 1e-12:
        _fail(f"kernel kmin={g_kmin} is not at least one bin below the fit's "
              f"kmin={fit_kmin}, so thecov's miscounted first bin is INSIDE the "
              f"fit range. That bin's variance is ~1.9x too small and bins 1-2 "
              f"are contaminated; sigma(m) comes out ~12% low with no other "
              f"symptom. Rebuild with --kmin {fit_kmin - 2 * dk:g}.")
    if kmodes is not None:
        got = getattr(geom, "kmodes_sampled", None)
        if got != kmodes:
            _fail(f"kmodes_sampled={got}, want {kmodes}")


def geometry_from_ffts(path, kmodes, nthreads):
    """A SurveyGeometry ready to compute kernels, from `survey/nersc_make_window_ffts.py`.

    It has no randoms: `compute_window_kernels` reads them only through the window FFTs,
    which are filled in here. The file holds the 15 quartic fields per family; the others
    are sums of them, because the line of sight is a unit vector.
    """
    import itertools as itt
    import logging

    import thecov.geometry as tg
    from tqdm import tqdm

    d = np.load(path)
    g = tg.SurveyGeometry.__new__(tg.SurveyGeometry)
    tg.base.FourierBinned.__init__(g)
    g.logger, g.tqdm, g._resume_file = logging.getLogger("SurveyGeometry"), tqdm, None
    g.alpha, g.kmodes_sampled, g.nthreads = float(d["alpha"]), kmodes, nthreads or os.cpu_count()
    g.boxsize, g.nmesh = float(d["boxsize"]), int(d["nmesh"])
    g.WinKernel = g.WinKernel_error = g._window_power = None
    g._randoms = g._mesh = None          # thecov drops both by name when it saves
    g._W, g._I = {}, {}
    fields = d["fields"]
    at = {q: i for i, q in enumerate(itt.combinations_with_replacement(range(3), 4))}
    for f, fam in enumerate(("12", "22")):
        def quartic(*ax):
            return fields[f * 15 + at[tuple(sorted(ax))]]
        second = {(i, j): sum(quartic(i, j, k, k) for k in range(3))
                  for i, j in itt.combinations_with_replacement(range(3), 2)}
        g.set_cartesian_fft(fam, sum(second[i, i] for i in range(3)))
        for (i, j), v in second.items():
            g.set_cartesian_fft(fam + "xyz"[i] + "xyz"[j], v)
        for q in at:
            g.set_cartesian_fft(fam + "".join("xyz"[i] for i in q), quartic(*q))
    return g, d


def cut_kmax(src, kmax: float, out) -> None:
    """Write the kernels of `src` on the shorter k grid that ends at `kmax`.

    A row is one k1 bin and depends on no other, so cutting is what a build at `kmax`
    computes, up to the random choice of modes. The columns are k2 bins relative to k1;
    those past the new end are zero, as thecov leaves them. It gives ShapeFit's kernels
    (kmax 0.2) from BAO's (0.3) for the bins the two share.
    """
    import pickle

    with open(src, "rb") as f:
        g = pickle.load(f)
    # thecov drops these by name when it pickles, and a loaded object lacks them.
    g.logger = g.nthreads = g.tqdm = g._randoms = g._mesh = g._resume_file = None
    if not kmax < g.kmax:
        raise ValueError(f"{src} ends at kmax={g.kmax}; cannot cut it to {kmax}")
    n = int(round((kmax - g.kmin) / g.dk))
    if abs(g.kmin + n * g.dk - kmax) > 1e-9:
        raise ValueError(f"kmax={kmax} is not an edge of {src}'s grid")
    for name in ("WinKernel", "WinKernel_error"):
        K = np.array(getattr(g, name)[:n])
        k2 = np.arange(n)[:, None] + np.arange(K.shape[1]) - g.delta_k_max
        K[k2 >= n] = 0.0
        setattr(g, name, K)
    g.set_kbins(g.kmin, kmax, g.dk)
    if not np.isfinite(g.WinKernel).all():
        raise ValueError(f"{src} is not a finished build")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    tmp = f"{out}.tmp"
    with open(tmp, "wb") as f:
        pickle.dump(g, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, out)


_THECOV_ROW = None      # thecov's own row function, while the blocked one stands in for it


def compute_row_in_blocks(bin_kmodes, cells=36000):
    """thecov's `_compute_window_kernel_row`, called on small blocks of the mesh and summed.

    The row function works cell by cell and only adds up at the end, so the split changes
    nothing but the order of the sum. On the whole mesh its temporary arrays are far larger
    than the cache, and memory bandwidth stops it speeding up beyond a few workers.
    """
    import thecov.geometry as tg

    w, params = tg.shared_w, tg.shared_params
    x, y, z = params["ikgrid"]
    total, row = 0.0, _THECOV_ROW or tg.SurveyGeometry._compute_window_kernel_row
    try:
        step = max(1, cells // (len(y) * len(z)))
        for i in range(0, len(x), step):
            cut = slice(i, i + step)
            tg.shared_w = {k: v[cut] for k, v in w.items()}
            tg.shared_params = {**params, "ikgrid": (x[cut], y, z)}
            total = total + row(bin_kmodes)
    finally:
        tg.shared_w, tg.shared_params = w, params
    return total


def _cut_main(argv) -> int:
    p = argparse.ArgumentParser(prog="thecov_kernels.py cut",
                                description="ShapeFit's kernels from finished BAO ones.")
    p.add_argument("src")
    p.add_argument("out")
    p.add_argument("--kmax", type=float, default=0.2)
    a = p.parse_args(argv)
    cut_kmax(a.src, a.kmax, a.out)
    print(f"wrote {a.out}", flush=True)
    return 0


def main() -> int:
    if sys.argv[1:2] == ["cut"]:
        return _cut_main(sys.argv[2:])
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--label", required=True, help="tracer bin, for logging only")
    p.add_argument("--parent", required=True,
                   help="parent catalogue stem, e.g. LRG, BGS_BRIGHT-21.5")
    p.add_argument("--zmin", type=float, required=True)
    p.add_argument("--zmax", type=float, required=True)
    p.add_argument("--fkp-p0", type=float, required=True,
                   help="FKP pivot; MUST match fkp_analytic_cov.fkp_p0_for")
    p.add_argument("--n-factor", type=float, default=1.0)
    p.add_argument("--omega-m", type=float, default=None,
                   help="Build the kernels at this Omega_m instead of DESI's "
                        "fiducial 0.3152. Changes chi(z), hence the "
                        "comoving positions of the randoms, hence the window "
                        "and the mode counting. Omit for the fiducial. "
                        "NOTE: this moves the POSITIONS only. The "
                        "density stays in DESI's fiducial frame -- nz comes "
                        "from the catalogue's WEIGHT_FKP and is not rescaled "
                        "here -- so a kernel built this way is 'geometry at "
                        "Omega_m, catalogue density', and whatever consumes it "
                        "must supply the dV_fid/dV_new(z) correction. "
                        "`windowed_cov.windowed_gaussian_cov` does, via "
                        "`cosmo=`; reading a kernel directly does not, and "
                        "then mixes density frames.")
    p.add_argument("--w0", type=float, default=None,
                   help="CPL w0 for a flat w0waCDM build; needs --omega-m and "
                        "--wa. Sets Omega_m with neutrinos included, unlike "
                        "--omega-m alone (see `_kernel_cosmology`). The same "
                        "--omega-m caveat holds: positions move, the density "
                        "stays in the fiducial frame.")
    p.add_argument("--wa", type=float, default=None,
                   help="CPL wa; see --w0")
    p.add_argument("--omega-k", type=float, default=None,
                   help="Curvature for a curved build; needs --omega-m and "
                        "--placement, not --w0/--wa. Sets Omega_m with "
                        "neutrinos included, as --w0 does.")
    p.add_argument("--placement", choices=["chi", "dm"], default=None,
                   help="With --omega-k: place the randoms at radius chi(z) or "
                        "D_M(z). The box is Euclidean, so each is one side of a "
                        "bracket on the curved geometry (see `_kernel_cosmology`).")
    p.add_argument("--lss-dir", default=None,
                   help="directory of *_clustering.{ran,dat}.fits")
    p.add_argument("--ffts", default=None,
                   help="window FFTs from survey/nersc_make_window_ffts.py, instead of "
                        "--lss-dir: the catalogues are then not needed. Fiducial "
                        "cosmology and --n-factor 1 only.")
    p.add_argument("--out", required=True)
    p.add_argument("--kmodes", type=int, default=5000)
    p.add_argument("--kmax-window", type=float, default=0.02)
    # The kernels are sampled against the OBSERVABLE k-grid, so it must be set
    # on the geometry before compute_window_kernels. In the combined script that
    # happened implicitly via GaussianCovariance.set_kbins; omitting it here left
    # kmin/kmax/dk as None and crashed inside sample_kmodes -- after loading the
    # randoms, so every array task would have burned its allocation first.
    # Kernels are only valid for the grid they were built on, so changing these
    # invalidates the cache.
    #
    # --kmin DEFAULTS BELOW THE FIT RANGE ON PURPOSE. thecov's
    # `math.sample_kmodes` miscounts Nmodes in the FIRST bin of its enumeration
    # whenever kmin is not that enumeration's natural start: for LRG1 at
    # kmin=0.02 it returns 51120 for the shell [0.020, 0.025] where the analytic
    # V k^2 dk / 2pi^2 is 31809, high by 1.607x. Every other bin reproduces the
    # analytic count to <=0.6%. The kernel row is divided by that inflated
    # count (and the sampled modes differ too), so the first bin's covariance
    # comes out ~1.9x too small, and the contamination reaches bins 1-2 through
    # the `Nmodes[i + k2 - delta_k_max]` partner division before dying to the
    # noise floor by bin 4.
    #
    # Building from 0.01 and slicing the fit range from 0.02 puts the corrupted
    # bin OUTSIDE the fit, which removes its diagonal error and its off-diagonal
    # couplings in one step -- dropping only the diagonal would not have been
    # enough. Verified converged: kmin=0.005 reproduces kmin=0.01 to 0.2% on all
    # four sigmas. Cost is ~2 extra k-bins of compute.
    p.add_argument("--kmin", type=float, default=0.01,
                   help="kernel-grid kmin; MUST be below the fit range's lower "
                        "edge (see the note above -- thecov miscounts its first "
                        "bin). Downstream slices the fit bins out.")
    p.add_argument("--fit-kmin", type=float, default=0.02,
                   help="lower edge of the FIT range, used only to assert that "
                        "the miscounted bin falls outside it")
    p.add_argument("--kmax", type=float, default=0.2)
    p.add_argument("--dk", type=float, default=0.005)
    p.add_argument("--nthreads", type=int, default=None)
    args = p.parse_args()

    # Fail here, not after the randoms read. A bad --kmin produces kernels that
    # pass every downstream check -- right shape, no NaN, requested kmodes,
    # positive definite -- and are silently wrong in one row, so the only place
    # it can be caught cheaply is before ~1-8h of compute.
    if args.kmin > args.fit_kmin - args.dk + 1e-12:
        raise SystemExit(
            f"--kmin {args.kmin} must be at least one bin ({args.dk}) below "
            f"--fit-kmin {args.fit_kmin}: thecov's sample_kmodes miscounts the "
            f"first bin of its enumeration, and building the kernels with the "
            f"fit's own kmin puts that bin inside the fit range. "
            f"Use --kmin {args.fit_kmin - 2 * args.dk:g}.")

    if (args.w0 is None) != (args.wa is None) or (
            args.w0 is not None and args.omega_m is None):
        raise SystemExit("--w0 and --wa go together, and with --omega-m")
    if (args.omega_k is None) != (args.placement is None) or (
            args.omega_k is not None and (args.omega_m is None or args.w0 is not None)):
        raise SystemExit("--omega-k and --placement go together, with --omega-m "
                         "and without --w0/--wa")

    if (args.lss_dir is None) == (args.ffts is None):
        raise SystemExit("give exactly one of --lss-dir and --ffts")
    if args.ffts and (args.n_factor != 1.0 or args.kmax_window != 0.02 or any(
            x is not None for x in (args.omega_m, args.w0, args.omega_k))):
        raise SystemExit("--ffts files are for the fiducial cosmology, --n-factor 1 "
                         "and --kmax-window 0.02")

    t0 = time.time()
    if args.ffts:
        geom, d = geometry_from_ffts(args.ffts, args.kmodes, args.nthreads)
        have = (str(d["label"]), str(d["parent"]), float(d["zmin"]), float(d["zmax"]))
        want = (args.label, args.parent, args.zmin, args.zmax)
        if have != want or abs(float(d["fkp_p0"]) / args.fkp_p0 - 1) > 1e-5:
            raise SystemExit(f"{args.ffts} is {have}, P0={float(d['fkp_p0']):g}; asked for "
                             f"{want}, P0={args.fkp_p0:g}")
        print(f"[{args.label}] window FFTs from {args.ffts}, nmesh {geom.nmesh}", flush=True)
        return _compute_and_save(geom, args, t0)

    print(f"[{args.label} n={args.n_factor}] loading randoms ...", flush=True)
    cat, alpha = _load_randoms(args.lss_dir, args.parent, args.zmin, args.zmax,
                               args.fkp_p0, args.n_factor, alpha_from_data=True,
                               omega_m=args.omega_m, w0=args.w0, wa=args.wa,
                               omega_k=args.omega_k, placement=args.placement)

    import thecov.geometry as tg
    print(f"[{args.label} n={args.n_factor}] SurveyGeometry "
          f"(kmodes={args.kmodes}, nthreads={args.nthreads or 'all'}) ...",
          flush=True)
    geom = tg.SurveyGeometry(randoms=cat, alpha=alpha,
                             kmax_window=args.kmax_window,
                             kmodes_sampled=args.kmodes,
                             nthreads=args.nthreads)
    return _compute_and_save(geom, args, t0)


def _compute_in_blocks(geom):
    """`geom.compute_window_kernels()` with `compute_row_in_blocks` as the row function.

    It is swapped on the class, not the instance: thecov pickles the instance's attributes
    into the kernel file, which would then load only from a process that is this script.
    """
    global _THECOV_ROW
    cls = type(geom)
    _THECOV_ROW = cls._compute_window_kernel_row
    cls._compute_window_kernel_row = staticmethod(compute_row_in_blocks)
    try:
        geom.compute_window_kernels()
    finally:
        cls._compute_window_kernel_row = staticmethod(_THECOV_ROW)
        _THECOV_ROW = None


def _compute_and_save(geom, args, t0) -> int:
    geom.set_kbins(args.kmin, args.kmax, args.dk)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    geom.set_resume_file(args.out)
    _compute_in_blocks(geom)
    geom.save(args.out)

    mb = os.path.getsize(args.out) / 1e6
    print(f"[{args.label} n={args.n_factor}] wrote {args.out} "
          f"({mb:.0f} MB) in {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
