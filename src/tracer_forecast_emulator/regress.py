"""Shared machinery for the bao/ and shapefit/ regression harnesses.

Each `{bao,shapefit}/regress_sigmas.py` owns what is specific to its analysis:
the fixed cosmology grid, the tracer list, the builders that turn a grid row
into recorded arrays, and any extra subcommand (bao's `compare-frames`). This
module owns everything that has to behave the same in both: the BLAS thread
pin, how a dump is written, the exact-equality compare, and the CLI around them.

Importing it pins BLAS to one thread, so a harness must import it before
anything that loads numpy. That is load-bearing rather than a performance
choice: multi-threaded reduction order is not fixed, so the Fisher step alone
moves by ~1e-10 relative between thread counts. That is small in absolute terms
but it lands squarely on top of the signal the harness exists to detect, and
shapefit's near-degenerate f_sigmar-m direction amplifies it (sigma moves
~1e-12 while rho_f_sigmar_m moves ~2e-10). Unpinned, an otherwise
byte-identical rerun reports hundreds of differing arrays (S99). The generators
pin this already, in bao.core._worker_init, but that runs in the spawn pool and
never covers a single-process harness.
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
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np

from tracer_forecast_emulator.util import (regress_dumps_dir, regression_provenance,
                                           report_provenance, resolve_regress_dump)

USAGE = """
Usage
-----
    python regress_sigmas.py dump    --out before.npz     # then change the dep
    python regress_sigmas.py dump    --out after.npz
    python regress_sigmas.py compare before.npz after.npz
    python regress_sigmas.py compare baseline after.npz   # against the current baseline

`baseline` means the newest `baseline_*.npz` in `util.regress_dumps_dir("{analysis}")`
($SCRATCH/bedcosmo/num_tracers/emulator/{analysis}/regress_dumps) taken on main
from a clean tree, read from each dump's own provenance
(util.resolve_regress_dump); `compare` prints which file that was. Name a new
baseline `baseline_main_<commit>.npz` there.

`compare` tests exact equality and exits non-zero on any inequality; it reports
max absolute and relative deltas so a real regression is separable from
last-bit noise, but deliberately auto-accepts neither.

BLAS is pinned to one thread for the whole run; see tracer_forecast_emulator.regress.
"""


def record(out: Dict[str, np.ndarray], key: str, value) -> None:
    """Store as float64 so equality is checked at full precision."""
    out[key] = np.asarray(value, dtype=np.float64)


def write_dump(out: Dict[str, np.ndarray], description: str, path: str) -> None:
    """Stamp `out` with its provenance (what was built, by which code) and save it."""
    for k, v in regression_provenance(description).items():
        out[f"provenance/{k}"] = np.array(v)
    np.savez(path, **out)
    print(f"[dump] wrote {len(out)} arrays -> {path}")


def compare(a_arg: str, b_arg: str, analysis: str, max_report: int = 25) -> int:
    """Exact-equality compare of two dumps; 0 only if every array is bit-identical.

    `a_arg` and `b_arg` are paths, or `baseline` for the analysis's current one.
    """
    dumps = regress_dumps_dir(analysis)
    a = np.load(resolve_regress_dump(a_arg, dumps))
    b = np.load(resolve_regress_dump(b_arg, dumps))
    keys_a = {k for k in a.files if not k.startswith("provenance/")}
    keys_b = {k for k in b.files if not k.startswith("provenance/")}

    rc = 0 if report_provenance(a, b) else 1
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
        for key, amax, rmax in diffs[:max_report]:
            print(f"  {rmax:10.3e} rel  {amax:12.5e} abs   {key}")
        if len(diffs) > max_report:
            print(f"  ... and {len(diffs) - max_report} more")
        print("\nFAIL: outputs are not identical. Trace each delta to a "
              "specific line before adopting the new env -- these are "
              "training labels, so 'it's only 1e-16' is not a pass.")
    elif rc == 0:
        print(f"OK: all {len(keys_a & keys_b)} arrays bit-identical.")

    return rc


def cli(analysis: str, doc: str, tracers: Iterable[str],
        cmd_dump: Callable[[argparse.Namespace], int],
        add_dump_args: Optional[Callable[[argparse.ArgumentParser], None]] = None,
        add_commands: Optional[Callable[[argparse._SubParsersAction], None]] = None) -> int:
    """The `dump` / `compare` command line, plus whatever a harness adds.

    `add_dump_args` adds the harness's own `dump` flags; `add_commands` adds
    whole subcommands. `--out` and `--tracers` are common to both harnesses.
    """
    p = argparse.ArgumentParser(description=doc + USAGE.format(analysis=analysis),
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("dump", help="evaluate the fixed grid and save to .npz")
    d.add_argument("--out", required=True)
    d.add_argument("--tracers", nargs="*", default=None,
                   help=f"subset of {list(tracers)}; default all")
    if add_dump_args is not None:
        add_dump_args(d)
    d.set_defaults(func=cmd_dump)

    c = sub.add_parser("compare", help="exact-equality compare of two dumps")
    c.add_argument("a", help="a dump, or 'baseline' for the newest baseline_*.npz "
                             f"in util.regress_dumps_dir('{analysis}') taken on clean main")
    c.add_argument("b", help="a dump, or 'baseline'")
    c.add_argument("--max-report", type=int, default=25)
    c.set_defaults(func=lambda args: compare(args.a, args.b, analysis, args.max_report))

    if add_commands is not None:
        add_commands(sub)

    args = p.parse_args()
    return args.func(args)
