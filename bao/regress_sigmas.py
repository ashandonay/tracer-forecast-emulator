"""Regression harness for the BAO error generator.

Dumps the sigma-triplets -- plus the raw covariance blocks, observable k-grid
and marginalized Fisher underneath them -- over a fixed grid, and exact-compares
two dumps. Run it before and after any change that could perturb the numbers
without changing this repo: a desilike, cosmoprimo, scipy or numpy upgrade.

Worth the ceremony because these outputs become emulator training *labels*. A
silent numerical shift does not announce itself; it mislabels every dataset
generated afterwards, and the cost surfaces much later as a mis-trained model.

Usage
-----
    python regress_sigmas.py dump    --out before.npz     # then change the dep
    python regress_sigmas.py dump    --out after.npz
    python regress_sigmas.py compare before.npz after.npz

`compare` tests exact equality and exits non-zero on any inequality; it reports
max absolute and relative deltas so a real regression is separable from
last-bit noise, but deliberately auto-accepts neither.

A dump takes ~6 min for all 6 tracers; `--config-only` skips the slower Fourier
path. Run from the ``bao/`` directory -- DESI bundle paths resolve relative to
it.

Threading is pinned to one BLAS thread below, and that is load-bearing rather
than a performance choice: multi-threaded reduction order is not fixed, so
Fisher-derived outputs move by ~1e-10 relative between thread counts. That is
small in absolute terms but it lands squarely on top of the signal this harness
exists to detect -- unpinned, an otherwise byte-identical rerun reports
hundreds of differing arrays (S99, found via the shapefit harness). The
generators pin this already, in core._worker_init, but that runs in the spawn
pool and never covered this single-process harness.
"""

from __future__ import annotations

import os
import sys

# Must precede `import numpy`: BLAS reads these at load time, so setting them
# afterwards is a silent no-op. Forced rather than setdefault -- an inherited
# OMP_NUM_THREADS is precisely what would defeat the pin -- but audible, since
# overriding the caller's environment without saying so is its own trap (S96).
_THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
for _v in _THREAD_VARS:
    _prev = os.environ.get(_v)
    if _prev not in (None, "1"):
        print(f"NOTE: {_v}={_prev} overridden to 1 -- this harness requires "
              f"deterministic BLAS reduction order (S99).", file=sys.stderr)
    os.environ[_v] = "1"

import argparse
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

warnings.filterwarnings("ignore")

from desilike_emulator.bao import core
from desilike_emulator.bao import config_space
from desilike_emulator.bao import fourier_space
from util import ntracers, regression_provenance


# ---------------------------------------------------------------------------
# Fixed evaluation grid
# ---------------------------------------------------------------------------
# Deliberately hard-coded rather than sampled: the point is byte-reproducibility
# across two interpreters, so nothing here may depend on RNG, dict ordering, or
# an env-dependent default.
#
# Every point stays inside the PHYSICAL region of DEFAULT_PRIORS. The Om prior
# runs down to 0.01, but omega_cdm goes negative below Om ~= 0.0507 -- roughly
# 4% of the prior box is unphysical, and a CLASS failure there would be
# pre-existing noise rather than a migration signal. Constraints respected:
# valid_densities (0 <= Om + Ok <= 1) and high_z_matter_dom (w0 + wa <= 0).

TRACERS: Tuple[str, ...] = ("BGS", "LRG1", "LRG2", "LRG3_ELG1", "ELG2", "QSO")

# (label, Om, Ok, w0, wa, hrdrag, N_factor)  -- N = N_factor * dr1 passed count
COSMO_GRID: Tuple[Tuple[str, float, float, float, float, float, float], ...] = (
    ("fid",       0.3152,  0.00,  -1.00,   0.00,   99.08, 1.00),
    ("lowOm",     0.1500,  0.00,  -1.00,   0.00,   99.08, 1.00),
    ("highOm",    0.6000,  0.00,  -1.00,   0.00,   99.08, 1.00),
    ("openK",     0.3000,  0.20,  -1.00,   0.00,   99.08, 1.00),
    ("closedK",   0.3500, -0.15,  -1.00,   0.00,   99.08, 1.00),
    ("w0wa",      0.3152,  0.00,  -0.80,  -0.60,   99.08, 1.00),
    ("lowN",      0.2800,  0.05,  -1.20,   0.20,   85.00, 0.55),
    ("highN",     0.4000, -0.05,  -0.90,  -0.30,  130.00, 1.45),
)

# The Fourier dump used a single `config_space._AREA` (7500) for every tracer
# while the config dump used the per-tracer footprint, which is exactly the
# asymmetry `fourier_space._resolve_area` documents. Passing None here resolves
# per tracer, so the two dumps describe the same survey and `compare-frames`
# means something.
_AREA = None


def _sample_for(row) -> Tuple[Dict[str, float], float]:
    """Grid row -> (cosmology overrides, absolute N_tracers) for a tracer."""
    _, Om, Ok, w0, wa, hrdrag, _ = row
    return {"Om": Om, "Ok": Ok, "w0": w0, "wa": wa, "hrdrag": hrdrag}, None


# ---------------------------------------------------------------------------
# Dump
# ---------------------------------------------------------------------------
def _record(out: Dict[str, np.ndarray], key: str, value) -> None:
    """Store as float64 so equality is checked at full precision."""
    out[key] = np.asarray(value, dtype=np.float64)


def _dump_config(out: Dict[str, np.ndarray], tracer: str) -> None:
    """Config-space sigma-triplets -- the production training-data driver.

    Touches desilike only via BAOPowerSpectrumTemplate / DampedBAOWiggles* /
    get_cosmo, none of which changed numerically, so this is the path that
    should migrate for free.
    """
    gen = config_space.XiSigmaGenerator(tracer)
    N_fid = float(ntracers(tracer, "dr1"))
    for row in COSMO_GRID:
        label, N_factor = row[0], row[6]
        cosmo, _ = _sample_for(row)
        res = gen.sigma_triplet(N_tracers=N_factor * N_fid, **cosmo)
        pfx = f"config/{tracer}/{label}"
        for name in ("DH_over_rs", "DM_over_rs", "DV_over_rs",
                     "DH_over_rd_fid", "DM_over_rd_fid", "DV_over_rd_fid"):
            _record(out, f"{pfx}/{name}", res[name])
        _record(out, f"{pfx}/cov_q", res["cov_q"])
        if "rho_DH_DM" in res:
            _record(out, f"{pfx}/rho_DH_DM", res["rho_DH_DM"])
            _record(out, f"{pfx}/cov_DH_DM", res["cov_DH_DM"])


def _dump_fourier(out: Dict[str, np.ndarray], tracer: str) -> None:
    """Fourier-space path -- where the changed desilike types actually live.

    Captures the raw ObservablesCovarianceMatrix output (C_gauss) and the
    observable's k-grid, since those are exactly what the lsstypes /
    2-D-bin-edge refactor could perturb, then the marginalized Fisher on top.
    """
    _cells = []
    cfg = core.get_tracer_config(tracer, data_release="dr1")
    N_fid = float(ntracers(tracer, "dr1"))
    for row in COSMO_GRID:
        label, N_factor = row[0], row[6]
        cosmo, _ = _sample_for(row)
        sample = {**core.PARAM_DEFAULTS, **config_space._FID, **cosmo}
        # z_eff is DERIVED here, not pinned from the yaml. Pinning it made the
        # golden blind to the entire z_eff code path: it never reached
        # _compute_z_eff_from_nz, so §36 and §37 both changed production
        # labels while the regression stayed green. The lowN/highN grid rows
        # now also exercise the N dependence (§37a), since z_eff moves with
        # the sample size.
        #
        # NOTE the config dump above deliberately does the opposite -- config
        # space pins z_eff from the DESI bundle by design (§36), so pinning
        # there IS production behaviour.
        # The LABELS' cell: thecov's windowed covariance AND the pypower
        # wmatrix on the derivatives, at the generator's own kmax. Until S128
        # this called `build_bao_likelihood` directly and inherited
        # `windowed_cov=False`, so the Fourier arm of the golden pinned the
        # UNWINDOWED forecast -- the arm S101 measured well short of DESI --
        # while the labels have been windowed since S106. It could not have
        # caught a change in the windowed covariance, which is most of what a
        # Fourier label now is. `build_label_likelihood` is the build
        # `run_fisher` reaches through `get_bao_fisher_covariance`.
        info = fourier_space.build_label_likelihood(
            {**sample, "N_tracers": N_factor * N_fid},
            tracer_bin=tracer, zrange=cfg["zrange"],
            area=fourier_space._resolve_area(_AREA, tracer),
        )
        _cells.append(info["label_cell"])
        pfx = f"fourier/{tracer}/{label}"
        _record(out, f"{pfx}/z_eff", float(info["z_eff"]))

        # Raw desilike surfaces.
        for name, arr in info["cov_components"].items():
            _record(out, f"{pfx}/cov/{name}", arr)
        observable = info["observable"]
        _record(out, f"{pfx}/obs_k", np.concatenate([np.asarray(k) for k in observable.k]))
        _record(out, f"{pfx}/obs_ells", np.asarray(observable.ells))
        _record(out, f"{pfx}/obs_flatdata", observable.flatdata)
        _record(out, f"{pfx}/lik_covariance", info["likelihood"].covariance)

        # Marginalized Fisher on the dilation parameters.
        _record(out, f"{pfx}/F_q", fourier_space._q_fisher_from_bao_likelihood_info(info))

        template = info["template"]
        for name in ("DH_over_rd_fid", "DM_over_rd_fid", "DV_over_rd_fid"):
            _record(out, f"{pfx}/{name}", float(getattr(template, name)))

    # The cell is what the BUILDER resolved, defaults included (shapefit/§164):
    # identical on every row, because the grid varies only the sample. A row
    # that differed would mean the harness is not dumping one cell at all.
    for _c in _cells[1:]:
        if _c != _cells[0]:
            _diff = sorted(k for k in _cells[0] if _c.get(k) != _cells[0][k])
            raise RuntimeError(f"{tracer}: the build cell varies across the "
                               f"grid ({_diff}); refusing to record one cell")
    for _k, _v in _cells[0].items():
        out[f"provenance/cell/{tracer}/fourier/{_k}"] = np.array(_v)


def cmd_dump(args: argparse.Namespace) -> int:
    out: Dict[str, np.ndarray] = {}
    tracers = args.tracers or list(TRACERS)
    for tracer in tracers:
        print(f"[dump] {tracer} config ...", flush=True)
        _dump_config(out, tracer)
        if not args.config_only:
            print(f"[dump] {tracer} fourier ...", flush=True)
            _dump_fourier(out, tracer)
    for _k, _v in regression_provenance(
        "fourier: windowed thecov covariance + convolved derivatives "
        "(the label cell, S128); config: XiSigmaGenerator bundle window").items():
        out[f"provenance/{_k}"] = np.array(_v)
    np.savez(args.out, **out)
    print(f"[dump] wrote {len(out)} arrays -> {args.out}")
    return 0


# ---------------------------------------------------------------------------
# Compare
# ---------------------------------------------------------------------------
_PROV = "provenance/"


def _report_provenance(a, b) -> bool:
    """Print what the two dumps ARE, and say whether they are comparable.

    Provenance is expected to differ -- a baseline and a check are taken at
    different commits -- so it is reported, never diffed. `cell` is the
    exception: two dumps of DIFFERENT forecasts are not a regression result at
    all, and saying so beats printing a thousand differing arrays.
    """
    keys = sorted({k[len(_PROV):] for k in list(a.files) + list(b.files)
                   if k.startswith(_PROV)})
    # The resolved build arguments (`cell/<tracer>/<arm>/<arg>`): too many to
    # print, and the ones that DEFINE what was dumped. Reported by difference
    # and decisive -- any mismatch means different cells.
    cell_keys = [k for k in keys if k.startswith("cell/")]
    keys = [k for k in keys if not k.startswith("cell/")]
    if not keys:
        print("PROVENANCE: neither dump records any -- written before the "
              "harness recorded what it dumped (bao/S128, shapefit/S162). "
              "Its cell is whatever the code did then, which for a pre-fix "
              "dump is the UNWINDOWED forecast.\n")
        return True

    def _get(z, k):
        key = _PROV + k
        return str(z[key]) if key in z.files else "-"

    print("PROVENANCE")
    width = max(len(k) for k in keys)
    for k in keys:
        va, vb = _get(a, k), _get(b, k)
        mark = "  " if va == vb else " *"
        print(f" {mark} {k:{width}s}  A: {va}\n     {'':{width}s}  B: {vb}"
              if va != vb else f" {mark} {k:{width}s}  {va}")
    if cell_keys:
        has_a = any(_PROV + k in a.files for k in cell_keys)
        has_b = any(_PROV + k in b.files for k in cell_keys)
        if not (has_a and has_b):
            side = "A" if not has_a else "B"
            print(f"\n⚠ dump {side} records its cell only as prose, so there is "
                  "nothing to check it against. Regenerate it; a baseline that "
                  "cannot say which cell it is cannot anchor a regression.")
            return False
        diff = [k for k in cell_keys if _get(a, k) != _get(b, k)]
        print(f"\nRESOLVED CELL: {len(cell_keys) - len(diff)} of "
              f"{len(cell_keys)} build arguments identical")
        for k in diff:
            print(f"  * {k}\n      A: {_get(a, k)}\n      B: {_get(b, k)}")
        if diff:
            print("\n⚠ DIFFERENT CELLS: the builder resolved different arguments, "
                  "so an array-by-array comparison measures the cell, not a "
                  "regression.")
            return False
    cell_a, cell_b = _get(a, "cell"), _get(b, "cell")
    if cell_a != cell_b and "-" not in (cell_a, cell_b):
        print("\n⚠ DIFFERENT CELLS. These dumps are forecasts of different "
              "objects, so an array-by-array comparison measures the cell, not "
              "a regression. Regenerate the baseline in the current cell.")
        return False
    if "true" in (_get(a, "git_dirty"), _get(b, "git_dirty")):
        print("\n⚠ a dump was taken on a DIRTY tree: it corresponds to no "
              "commit and cannot be reproduced from git.")
    print()
    return True


def cmd_compare(args: argparse.Namespace) -> int:
    a = np.load(args.a)
    b = np.load(args.b)
    keys_a = {k for k in a.files if not k.startswith(_PROV)}
    keys_b = {k for k in b.files if not k.startswith(_PROV)}

    rc = 0 if _report_provenance(a, b) else 1
    only_a, only_b = sorted(keys_a - keys_b), sorted(keys_b - keys_a)
    for label, keys in (("only in A", only_a), ("only in B", only_b)):
        if keys:
            rc = 1
            print(f"KEY MISMATCH ({label}): {len(keys)} keys, e.g. {keys[:5]}")

    diffs: List[Tuple[str, float, float]] = []
    for key in sorted(keys_a & keys_b):
        xa, xb = a[key], b[key]
        if xa.shape != xb.shape:
            rc = 1
            print(f"SHAPE  {key}: {xa.shape} vs {xb.shape}")
            continue
        if np.array_equal(xa, xb):
            continue
        # Not bit-identical -- quantify so a real regression is separable from
        # last-bit noise. Both are reported; neither is auto-accepted.
        adiff = np.abs(xa - xb)
        scale = np.maximum(np.abs(xa), np.abs(xb))
        with np.errstate(divide="ignore", invalid="ignore"):
            rdiff = np.where(scale > 0, adiff / scale, 0.0)
        diffs.append((key, float(np.nanmax(adiff)), float(np.nanmax(rdiff))))

    if diffs:
        rc = 1
        diffs.sort(key=lambda t: -t[2])
        print(f"\n{len(diffs)} / {len(keys_a & keys_b)} arrays differ "
              f"(sorted by max relative delta):\n")
        for key, amax, rmax in diffs[:args.max_report]:
            print(f"  {rmax:10.3e} rel  {amax:12.5e} abs   {key}")
        if len(diffs) > args.max_report:
            print(f"  ... and {len(diffs) - args.max_report} more")
        print("\nFAIL: outputs are not identical. Trace each delta to a "
              "specific line before adopting the new env -- these are "
              "training labels, so 'it's only 1e-16' is not a pass.")
    elif rc == 0:
        print(f"OK: all {len(keys_a & keys_b)} arrays bit-identical.")

    return rc


def cmd_compare_frames(args) -> int:
    """Assert the two frames agree, WITHIN one dump.

    `compare` guards a dump against another dump, which catches a dependency
    upgrade shifting numbers. It cannot catch the two frames drifting apart,
    because it never puts them side by side -- and that is precisely what
    happened: `e77905b` (2026-08-03) routed the per-tracer footprint into
    config space and not into the Fourier path, the frames split by 12-13% at
    the fiducial on every anisotropic tracer, and nothing went red for three
    weeks while `bao/README.md` went on advertising "~1-2%".

    The two pipelines share only the cosmology mapping and the fiducial
    template; the covariance, the window and the Fisher are independent. So
    their agreement is the ONLY cross-check either one has, and it is worth an
    explicit assertion rather than a sentence in a README.
    """
    # Imported here, not at module scope: regress_report imports COSMO_GRID and
    # TRACERS from this module, so a top-level import is circular.
    from desilike_emulator.bao.regress_report import _fourier_sigmas, SIGMA_KEYS

    a = np.load(args.dump)
    tol = float(args.tol)
    print(f"cross-frame check on {args.dump}  (tol {tol:.1%}, label {args.label!r})\n")
    print(f"{'tracer':11s} {'quantity':>12s} {'config':>12s} {'fourier':>12s} {'f/c':>8s}")
    worst, n_bad, n_seen = 0.0, 0, 0
    for tracer in TRACERS:
        f = _fourier_sigmas(a, tracer, args.label)
        for q in SIGMA_KEYS:
            kc = f"config/{tracer}/{args.label}/{q}"
            if kc not in a.files or q not in f:
                continue
            c_val, f_val = float(a[kc]), float(f[q])
            if c_val == 0.0:
                continue
            ratio = f_val / c_val
            n_seen += 1
            dev = abs(ratio - 1.0)
            worst = max(worst, dev)
            bad = dev > tol
            n_bad += bad
            print(f"{tracer:11s} {q:>12s} {c_val:12.6f} {f_val:12.6f} {ratio:8.3f}"
                  f"{'   <-- FAIL' if bad else ''}")
    if not n_seen:
        print("\nNo (config, fourier) pairs found -- was the dump built --config-only?")
        return 2
    print(f"\n{n_seen - n_bad}/{n_seen} within {tol:.1%}; worst deviation {worst:.1%}")
    if n_bad:
        print("FRAMES DISAGREE. The two covariance pipelines are each other's only "
              "cross-check; do not trust either until this is explained.")
        return 1
    print("OK: the frames agree.")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("dump", help="evaluate the fixed grid and save to .npz")
    d.add_argument("--out", required=True)
    d.add_argument("--tracers", nargs="*", default=None,
                   help=f"subset of {list(TRACERS)}; default all")
    d.add_argument("--config-only", action="store_true",
                   help="skip the Fourier path (much faster smoke run)")
    d.set_defaults(func=cmd_dump)

    c = sub.add_parser("compare", help="exact-equality compare of two dumps")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--max-report", type=int, default=25)
    c.set_defaults(func=cmd_compare)

    cf = sub.add_parser("compare-frames",
                        help="assert config and fourier agree within one dump")
    cf.add_argument("dump")
    cf.add_argument("--label", default="fid",
                    help=f"cosmology grid row; default 'fid'. One of "
                         f"{[r[0] for r in COSMO_GRID]}")
    cf.add_argument("--tol", type=float, default=0.03,
                    help="max |fourier/config - 1| before failing; default 0.03")
    cf.set_defaults(func=cmd_compare_frames)

    args = p.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
