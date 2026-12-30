import warnings
import datetime as _dt
import functools
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import json
import yaml
import torch
import torch.nn as nn
from scipy.stats import truncnorm
from sklearn.model_selection import train_test_split

from scipy.stats import qmc
from scipy.stats import truncnorm
import matplotlib.pyplot as plt

from tracer_forecast_emulator.architectures import ARCHITECTURE_REGISTRY

_THIS_DIR = Path(__file__).resolve().parent
_TRACER_CONFIG_PATH = _THIS_DIR / "tracers.yaml"
_REQUIRED_TRACER_KEYS = {
    "zrange",
    # `z_eff` and `area_deg2` are NOT here: they are RELEASE-scoped and live
    # under `data_release:`, validated per release below.
    "data_release",
}


def _load_tracer_configs(path: Path) -> Dict[str, Dict[str, object]]:
    """Load and validate ``tracers.yaml``; normalise keys to uppercase."""
    if not path.exists():
        raise FileNotFoundError(f"Tracer config file not found: {path}")

    with path.open("r") as f:
        raw = yaml.safe_load(f)

    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"Invalid or empty tracer config YAML: {path}")

    cleaned: Dict[str, Dict[str, object]] = {}
    for key, cfg in raw.items():
        if not isinstance(cfg, dict):
            raise ValueError(f"Tracer config for {key!r} must be a mapping")

        missing = _REQUIRED_TRACER_KEYS - set(cfg)
        if missing:
            raise ValueError(f"Tracer config for {key!r} missing keys: {sorted(missing)}")

        # Release-scoped values sit under a per-release block; every
        # release entry must carry z_eff, so a half-filled block fails at
        # import rather than at sampling time. The N_tracers box is not here:
        # util.ntracers_range derives it from design_budget.yaml.
        by_release = cfg.get("data_release")
        if by_release is not None:
            if not isinstance(by_release, dict) or not by_release:
                raise ValueError(
                    f"Tracer config for {key!r}: `data_release` must be a "
                    f"non-empty mapping of release -> values")
            for rel, vals in by_release.items():
                if not isinstance(vals, dict):
                    raise ValueError(
                        f"Tracer config for {key!r}: data_release/{rel} must be a mapping")
                # `area_deg2` is deliberately NOT required: the gated Lya block
                # has no footprint, since Lya bypasses the n(z) derivation.
                miss = {"z_eff"} - set(vals)
                if miss:
                    raise ValueError(
                        f"Tracer config for {key!r}: data_release/{rel} missing "
                        f"{sorted(miss)}")
                stale = {"low", "high"} & set(vals)
                if stale:
                    raise ValueError(
                        f"Tracer config for {key!r}: data_release/{rel} sets "
                        f"{sorted(stale)}; the N_tracers box comes from "
                        f"design_budget.yaml (util.ntracers_range)")

        zrange = cfg["zrange"]
        if not isinstance(zrange, (list, tuple)) or len(zrange) != 2:
            raise ValueError(f"Tracer config for {key!r} must have zrange as length-2 list")

        # Start from all yaml fields (preserves per-tracer extras like Lyα's
        # bF0, gamma_bF, Sigma_perp_fid, etc.), then coerce the mandatory ones.
        entry: Dict[str, object] = dict(cfg)
        entry["zrange"] = (float(zrange[0]), float(zrange[1]))
        def _coerce_release(v):
            out = dict(v)
            out["z_eff"] = float(v["z_eff"])
            if "area_deg2" in v:
                out["area_deg2"] = float(v["area_deg2"])
            return out

        entry["data_release"] = {str(rel): _coerce_release(v)
                                 for rel, v in cfg["data_release"].items()}
        if "bias_recon" in cfg:
            entry["bias_recon"] = float(cfg["bias_recon"])
        if "smoothing_scale" in cfg:
            entry["smoothing_scale"] = float(cfg["smoothing_scale"])
        entry["supported"] = bool(cfg.get("supported", True))
        cleaned[key] = entry

    return cleaned


TRACER_CONFIGS: Dict[str, Dict[str, object]] = _load_tracer_configs(_TRACER_CONFIG_PATH)
TRACER_TYPE_CHOICES = list(TRACER_CONFIGS.keys())


_HOD_CONFIG_PATH = _THIS_DIR / "hod.yaml"
_REQUIRED_HOD_KEYS = {
    "sigma_logM",
    "f_cen",
    "log_Mquench_over_Mcut",
    "eta_quench",
    "log_M_sat_over_Mcut",
    "log_M1_over_Mcut",
    "alpha_sat",
}
# Optional HOD keys that are strings (left as-is by the loader).
_OPTIONAL_HOD_STR_KEYS = {
    "central_form",               # "erf" (default in _hod_halo_props) or "gaussian"
}


def _load_hod_configs(path: Path) -> Dict[str, Dict[str, object]]:
    """Load and validate ``hod.yaml``.

    Returns a dict keyed by tracer_type ("BGS", "LRG", "ELG", "MIX", "QSO")
    with float-coerced shape parameters plus the optional
    ``central_form``. Cosmology-independent by
    construction; M_cut is solved per cosmology inside `_hod_halo_props`.
    """
    if not path.exists():
        raise FileNotFoundError(f"HOD config file not found: {path}")

    with path.open("r") as f:
        raw = yaml.safe_load(f)

    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"Invalid or empty HOD config YAML: {path}")

    cleaned: Dict[str, Dict[str, object]] = {}
    for key, cfg in raw.items():
        if not isinstance(cfg, dict):
            raise ValueError(f"HOD config for {key!r} must be a mapping")
        missing = _REQUIRED_HOD_KEYS - set(cfg)
        if missing:
            raise ValueError(f"HOD config for {key!r} missing keys: {sorted(missing)}")
        entry: Dict[str, object] = {k: float(cfg[k]) for k in _REQUIRED_HOD_KEYS}
        for k in _OPTIONAL_HOD_STR_KEYS:
            if k in cfg:
                entry[k] = str(cfg[k])
        cleaned[key] = entry
    return cleaned


HOD_CONFIGS: Dict[str, Dict[str, float]] = _load_hod_configs(_HOD_CONFIG_PATH)


def tracers_for(analysis: str) -> List[str]:
    """Tracer bins belonging to ``analysis``, in tracers.yaml order.

    A block with no ``analyses`` key belongs to every analysis. Exists because
    DESI's 0.8-1.1 bin differs between analyses: LRG3+ELG1 for BAO, LRG3-only
    for full shape (see the tracers.yaml header).
    """
    out = []
    for key, cfg in TRACER_CONFIGS.items():
        an = cfg.get("analyses")
        if an is None or analysis in an:
            out.append(key)
    return out


def get_tracer_config(tracer_bin: str, analysis: str | None = None,
                      data_release: str | None = None) -> Dict[str, object]:
    """Return validated tracer config dict.

    With ``analysis``/``data_release`` omitted this is exactly the historical
    behaviour — the base yaml block, minus bookkeeping keys — so existing
    callers (all of ``bao/``, which is regression-frozen) are untouched.

    Passing ``analysis`` validates the bin against the block's ``analyses``
    list. There is no per-analysis `overrides` merge: per-release deltas go
    under `data_release:`, and the bins that differ between analyses
    (LRG3_ELG1 vs LRG3) are separate blocks. An untested path that silently
    `cfg.update()`s would be a silent fallback waiting to happen.
    """
    key = tracer_bin.strip()
    if key not in TRACER_CONFIGS:
        raise ValueError(f"Unknown tracer bin {tracer_bin!r}. Choices: {TRACER_TYPE_CHOICES}")
    cfg = dict(TRACER_CONFIGS[key])
    if not cfg.get("supported", True):
        raise ValueError(f"Tracer bin {tracer_bin!r} is marked unsupported in tracers.yaml")

    if analysis is not None:
        allowed = cfg.get("analyses")
        if allowed is not None and analysis not in allowed:
            raise ValueError(
                f"Tracer bin {tracer_bin!r} is not part of the {analysis!r} analysis "
                f"(tracers.yaml declares analyses={list(allowed)}). "
                f"Valid bins: {tracers_for(analysis)}")

    # Per-release block. Selected, never merged-with-fallback: if the
    # requested release has no entry we RAISE, because the values are not
    # release-portable (the factors follow bedcosmo's per-class design bounds,
    # which differ between releases) and a silently-wrong N box changes every
    # label without any visible sign. Left unresolved when no release is requested, so the
    # many callers that never read these keys are untouched.
    by_release = cfg.pop("data_release", None)
    if by_release is not None and data_release is None:
        raise ValueError(
            f"get_tracer_config({tracer_bin!r}) needs `data_release=`: "
            f"z_eff, area_deg2 and the N_tracers box are RELEASE-scoped. "
            f"Available: {sorted(by_release)}.")
    if by_release is not None and data_release is not None:
        if data_release not in by_release:
            raise ValueError(
                f"Tracer bin {tracer_bin!r} has no {data_release!r} block under "
                f"`data_release:` in tracers.yaml (present: "
                f"{sorted(by_release)}). These values are release-specific -- "
                f"see the header note -- so there is deliberately no fallback.")
        cfg.update(dict(by_release[data_release]))
        cfg["data_release"] = data_release
    return cfg


_CSV_NAME_MAP = {"LRG3_ELG1": "LRG3+ELG1", "Lya_QSO": "Lya QSO"}
_NTRACERS_CACHE: Dict[str, Dict[str, float]] = {}  # data_release -> {csv_label: passed}
_AVAILABLE_CACHE: Dict[str, Dict[str, float]] = {}   # data_release -> {component: passed/comp}
_COMPONENTS_CACHE: Dict[str, Dict[str, float]] = {}  # data_release -> {component: passed}

_DATASET_AREA_FALLBACK = {"dr1": 7500.0, "dr2": 14000.0}

# Small DESI-derived reference tables live IN THE REPO, so a fresh
# checkout runs the forecast with no downloads: the n(z) slice tables, the
# {tracer}_desi_nx.csv summaries reduced from DESI's randoms (20.9 GB in, ~10 KB
# out), and the two N_tracers tables. 39 KB total.
#
# This is the SINGLE source of truth. There is deliberately no ~/data/desi
# fallback: two copies of a reference table is how you get a machine that
# silently disagrees with the repo, and the whole point of committing them is
# that what runs is what is version-controlled. Every file here is reproducible
# -- see data/dr1/PROVENANCE.md for what regenerates each one.
#
# Set DESI_REF_DATA_DIR to point elsewhere (a scratch regeneration, say).
PACKAGE_DATA_DIR = Path(os.environ.get(
    "DESI_REF_DATA_DIR", Path(__file__).resolve().parent / "data"))


def reference_table_path(data_release: str, *parts: str) -> Path:
    """Path to a vendored reference table, raising with the regeneration
    recipe rather than a bare FileNotFoundError."""
    p = PACKAGE_DATA_DIR.joinpath(str(data_release), *parts)
    if not p.exists():
        raise FileNotFoundError(
            f"Missing reference table {p}. These ship with the repo; if it is "
            "absent the checkout is incomplete or DESI_REF_DATA_DIR points "
            f"somewhere wrong (currently {PACKAGE_DATA_DIR}). Regeneration "
            "recipes are in data/dr1/PROVENANCE.md.")
    return p


def nz_slices_path(filename: str, data_release: str,
                   base_dir=None) -> Path:
    """Resolve a release-scoped n(z) file: ``{base}/{data_release}/{filename}``.

    Release-scoped because `ntracers`, `tracer_area` and
    `get_default_save_path` all switch on `data_release` -- a release-mixing bug in
    the n(z) layer would surface only as a subtly wrong covariance, with nothing
    raised.

    The base is the REPO's data/. There is no ~/data/desi fallback and no
    flat-layout fallback: those existed while the tables lived outside the repo,
    and keeping them would allow a stale local copy to shadow the committed one.
    `base_dir` overrides for a scratch regeneration.

    Lives here, beside `tracer_area`/`ntracers`, because it is the same kind of
    release-scoped lookup. It must NOT live in bao/core.py: `fkp_analytic_cov`
    needs it too, and a bare ``import core`` there resolves to shapefit/core.py
    whenever cwd is shapefit/.
    """
    if base_dir is not None:
        p = Path(base_dir) / str(data_release) / filename
        if not p.exists():
            raise FileNotFoundError(f"No n(z) file {filename!r} under {base_dir}/{data_release}")
        return p
    return reference_table_path(data_release, "nz_slices", filename)


def tracer_area(tracer_bin: str, data_release: str = "dr1") -> float:
    """Footprint in deg^2 for ``tracer_bin``: `area_deg2` from tracers.yaml.

    The area is NOT one number per release. DESI 2024 II Table 2 gives it per
    tracer CLASS, because priority vetoes remove sky from lower-priority
    samples (a QSO target can veto an LRG) and the imaging vetoes differ:

        BGS 7473    LRG 5740    ELG 5924    QSO 7249

    against the ~7500 nominal DR1 footprint. Using 7500 everywhere inflates V
    by 1.31x for LRG and 1.27x for ELG, which depresses nbar = N/V by the same
    factor, and inflates the covariance mode count. BGS (0.996) and QSO (0.967)
    are barely affected.

    ``area`` is survey GEOMETRY and is held fixed: `N_tracers` is the design
    variable and scales the DENSITY within this footprint. Scaling area with N
    instead would leave nbar invariant and the design axis inert.

    Falls back to the release footprint, with a warning, for bins carrying no
    `area_deg2` (e.g. Lya_QSO).
    """
    # area_deg2 moved under the per-release block; resolve through
    # get_tracer_config so the release actually selects it.
    try:
        cfg = get_tracer_config(tracer_bin, data_release=data_release)
    except ValueError:
        cfg = {}
    area = cfg.get("area_deg2")
    if area is not None:
        return float(area)
    try:
        fallback = _DATASET_AREA_FALLBACK[data_release]
    except KeyError:
        raise ValueError(
            f"Unknown data_release {data_release!r}; "
            f"known: {sorted(_DATASET_AREA_FALLBACK)}") from None
    warnings.warn(
        f"tracers.yaml has no `area_deg2` for {tracer_bin!r}; falling back to "
        f"the {data_release} footprint ({fallback:.0f} deg^2). Per-tracer areas are "
        "DESI 2024 II Table 2.")
    return float(fallback)


def ntracers(tracer_bin: str, data_release: str = "dr1") -> float:
    """Return the DESI 'passed' N_tracers for ``tracer_bin`` from
    ``data/{data_release}/desi_data.csv`` in the repo (data_release in {dr1, dr2}).

    Shot noise and the FKP weights depend on it, so any pipeline configuration
    that compares predictions against bundle data must use the actual sample
    size for that tracer/release — not a generic default.
    """
    # Bins declaring `components` are not in desi_data.csv, which only carries
    # the BAO combinations (there is no LRG3 row, only LRG3+ELG1). Sum the
    # per-component passed counts from desi_tracers.csv instead:
    #     passed = targets x comp x efficiency
    # verified to reproduce DESI 2024 V Table 1 for every tracer.
    cfg = TRACER_CONFIGS.get(tracer_bin.strip(), {})
    components = cfg.get("components")
    if components:
        if data_release not in _COMPONENTS_CACHE:
            import pandas as pd
            tdf = pd.read_csv(reference_table_path(data_release, "desi_tracers.csv"))
            _COMPONENTS_CACHE[data_release] = {
                str(r["tracer"]): float(r["targets"]) * float(r["comp"]) * float(r["efficiency"])
                for _, r in tdf.iterrows()}
        ccache = _COMPONENTS_CACHE[data_release]
        missing = [c for c in components if c not in ccache]
        if missing:
            raise KeyError(f"desi_tracers.csv ({data_release}) has no rows {missing} for "
                           f"{tracer_bin!r}; available: {sorted(ccache)}")
        return float(sum(ccache[c] for c in components))

    if data_release not in _NTRACERS_CACHE:
        import pandas as pd
        df = pd.read_csv(reference_table_path(data_release, "desi_data.csv"))[["tracer", "passed"]].drop_duplicates("tracer")
        _NTRACERS_CACHE[data_release] = {r["tracer"]: float(r["passed"]) for _, r in df.iterrows()}
    cache = _NTRACERS_CACHE[data_release]
    key = _CSV_NAME_MAP.get(tracer_bin, tracer_bin)
    if key not in cache:
        raise KeyError(f"No {data_release} N_tracers for {tracer_bin!r} (looked up as {key!r}). "
                       f"Available: {sorted(cache)}")
    return cache[key]


def available_ntracers(tracer_bin: str, data_release: str = "dr1") -> float:
    """Tracers in ``tracer_bin`` that a complete fiber assignment of the release's
    footprint would observe: passed / comp, summed over the bin's rows of
    ``desi_tracers.csv``. It describes the galaxies on the sky, so it does not
    depend on the design variable N_tracers."""
    import pandas as pd
    if data_release not in _AVAILABLE_CACHE:
        tdf = pd.read_csv(reference_table_path(data_release, "desi_tracers.csv"))
        _AVAILABLE_CACHE[data_release] = {
            str(r["tracer"]): float(r["targets"]) * float(r["efficiency"])
            for _, r in tdf.iterrows()}
    cache = _AVAILABLE_CACHE[data_release]
    missing = [c for c in _bin_components(tracer_bin) if c not in cache]
    if missing:
        raise KeyError(f"desi_tracers.csv ({data_release}) has no rows {missing} for "
                       f"{tracer_bin!r}; available: {sorted(cache)}")
    return float(sum(cache[c] for c in _bin_components(tracer_bin)))


def dr1_ntracers(tracer_bin: str) -> float:
    """Back-compat DR1 wrapper for :func:`ntracers`."""
    return ntracers(tracer_bin, "dr1")


_DESIGN_BUDGET_PATH = _THIS_DIR / "design_budget.yaml"
_LYA_ACCOUNTINGS = ("outside", "qso_coupled")


def design_budget(data_release: str = "dr1") -> Dict[str, object]:
    """The release's block of ``design_budget.yaml``, validated.

    Raises for a release with no block: a box from another release's budget is
    silently wrong, so there is no fallback."""
    with _DESIGN_BUDGET_PATH.open("r") as f:
        raw = yaml.safe_load(f) or {}
    if data_release not in raw:
        raise ValueError(f"design_budget.yaml has no {data_release!r} block; "
                         f"available: {sorted(raw)}")
    cfg = dict(raw[data_release])
    miss = {"lya_accounting", "floor", "margin"} - set(cfg)
    if miss:
        raise ValueError(f"design_budget.yaml/{data_release} missing {sorted(miss)}")
    if cfg["lya_accounting"] not in _LYA_ACCOUNTINGS:
        raise ValueError(f"design_budget.yaml/{data_release}: lya_accounting must be one of "
                         f"{_LYA_ACCOUNTINGS}; got {cfg['lya_accounting']!r}")
    if cfg["lya_accounting"] == "qso_coupled" and "lya_forest_tracers" not in cfg:
        raise ValueError(f"design_budget.yaml/{data_release}: qso_coupled needs lya_forest_tracers")
    cfg["floor"] = {str(k): float(v) for k, v in cfg["floor"].items()}
    cfg["margin"] = float(cfg["margin"])
    if cfg["margin"] < 1.0:
        raise ValueError(f"design_budget.yaml/{data_release}: margin must be >= 1")
    if sum(cfg["floor"].values()) >= 1.0:
        raise ValueError(f"design_budget.yaml/{data_release}: floors sum to >= 1")
    return cfg


def _budget_counts(data_release: str, cfg: Dict[str, object]):
    """(budget, observed count per tracer, class per tracer, efficiency per tracer,
    observed count per class) for the release's design budget."""
    import pandas as pd
    tdf = pd.read_csv(reference_table_path(data_release, "desi_tracers.csv")).set_index("tracer")
    ddf = pd.read_csv(reference_table_path(data_release, "desi_data.csv")).drop_duplicates("tracer")
    # desi_tracers' observed column is a fraction of all observed fibers, Lya QSO's
    # whole row included; desi_data carries the counts.
    total = float(ddf["observed"].sum())
    observed = tdf["observed"].astype(float) * total
    in_budget = observed.copy()
    lya = "Lya QSO"
    if cfg["lya_accounting"] == "outside":
        in_budget = in_budget.drop(lya)
    else:
        lya_passed = float(ddf.set_index("tracer").loc[lya, "passed"])
        in_budget[lya] *= float(cfg["lya_forest_tracers"]) / lya_passed
    klass = tdf["class"].astype(str)
    class_observed = in_budget.groupby(klass[in_budget.index]).sum()
    return (float(in_budget.sum()), observed, klass,
            tdf["efficiency"].astype(float), class_observed)


def _bin_components(tracer_bin: str) -> List[str]:
    """desi_tracers.csv rows making up ``tracer_bin``."""
    comps = TRACER_CONFIGS.get(tracer_bin.strip(), {}).get("components")
    if comps:
        return [str(c) for c in comps]
    return _CSV_NAME_MAP.get(tracer_bin, tracer_bin).split("+")


_BUDGET_COUNTS_CACHE: Dict[str, tuple] = {}


def design_ntracers(tracer_bin: str, fractions: Dict[str, float],
                    data_release: str = "dr1") -> float:
    """N_tracers in ``tracer_bin`` for a design giving each class ``fractions``
    of the release's fiber budget (see design_budget.yaml)."""
    if data_release not in _BUDGET_COUNTS_CACHE:
        _BUDGET_COUNTS_CACHE[data_release] = _budget_counts(
            data_release, design_budget(data_release))
    budget, observed, klass, eff, class_observed = _BUDGET_COUNTS_CACHE[data_release]
    n = 0.0
    for t in _bin_components(tracer_bin):
        if t not in observed.index:
            raise KeyError(f"desi_tracers.csv ({data_release}) has no row {t!r} for {tracer_bin!r}")
        c = klass[t]
        n += float(fractions[c]) * budget * observed[t] / class_observed[c] * eff[t]
    return n


def ntracers_range(tracer_bin: str, data_release: str = "dr1") -> Tuple[float, float]:
    """Absolute N_tracers training box for ``tracer_bin``: the range of N the bin
    takes over the release's design space (every class from its floor to the whole
    budget the other floors leave), widened by the margin. See design_budget.yaml.

    The release is required in substance: each has its own budget, floors and
    tables, and a missing block raises rather than borrowing another's."""
    cfg = design_budget(data_release)
    floor = cfg["floor"]
    classes = sorted(floor)
    # N is affine in the design, so its extremes over the simplex sit at vertices:
    # all floors (the minimum), or one class taking the rest (the maximum).
    vertices = []
    for c in classes:
        v = dict(floor)
        v[c] = 1.0 - sum(floor[k] for k in classes if k != c)
        vertices.append(v)
    lo = design_ntracers(tracer_bin, floor, data_release)
    hi = max(design_ntracers(tracer_bin, v, data_release) for v in vertices)
    return lo / cfg["margin"], hi * cfg["margin"]


_EFFECTIVE_REDSHIFT_TABLES: Dict[Tuple[str, str], Tuple[np.ndarray, ...]] = {}


def _effective_redshift_tables(tracer_bin: str, data_release: str) -> Tuple[np.ndarray, ...]:
    """(z_mid, S1, NX, P0, V_fid) per slice for `effective_redshift`, cached per tracer.

    Reads only the two vendored tables. `{tracer}_nz_slices.csv` supplies the
    slice centres and `Vol_bin_file`, which `survey/make_nz_slices.py` computes
    with DESI's fiducial cosmology (the sky fraction in it cancels in the
    weighted mean). `{tracer}_desi_nx.csv` supplies S1, NX and DESI's slice-mean
    FKP weight, row for row with the populated slices. Raises rather than
    falling back if either table is incomplete: a fallback would silently change
    the formula.

    The pivot is the CALIBRATED one, P0 = (1/<w_fkp> - 1) / <NX>: the value that
    reproduces DESI's own slice-mean FKP weight at this file's <NX>. It is NOT
    the vendored `p0_eff` column, a per-object average, which is wrong for a
    mixed bin where NX and P0 correlate within a slice (-2.37% on LRG3_ELG1). For single-tracer bins the two are identical.
    """
    key = (tracer_bin, str(data_release))
    if key not in _EFFECTIVE_REDSHIFT_TABLES:
        import pandas as pd
        sl = pd.read_csv(nz_slices_path(f"{tracer_bin}_nz_slices.csv", data_release))
        sl = sl[sl["slice_fraction"] > 0.0]
        nx = pd.read_csv(nz_slices_path(f"{tracer_bin}_desi_nx.csv", data_release))
        cols = {"S1_weight", "nbar_desi_nx", "w_fkp_mean"}
        if len(nx) != len(sl) or not cols <= set(nx.columns) or not np.all(
                np.isfinite(nx[sorted(cols)].to_numpy())):
            raise ValueError(
                f"{tracer_bin}: {tracer_bin}_desi_nx.csv must have finite "
                f"{sorted(cols)} for each of the {len(sl)} populated slices "
                f"(has {len(nx)} rows). Rebuild with survey/make_desi_nx.py.")
        nbar = nx["nbar_desi_nx"].to_numpy(dtype=np.float64)
        p0 = (1.0 / nx["w_fkp_mean"].to_numpy(dtype=np.float64) - 1.0) / nbar
        _EFFECTIVE_REDSHIFT_TABLES[key] = tuple(np.asarray(a, dtype=np.float64) for a in (
            sl["zmid"], nx["S1_weight"], nbar, p0, sl["Vol_bin_file"]))
    return _EFFECTIVE_REDSHIFT_TABLES[key]


# (tracer, release, device, dtype) -> (z_mid, S1^2/V, NX*P0) as tensors. The tensor
# path runs inside likelihood calls (bedcosmo's pyro_model), where rebuilding and
# uploading the tables on every call cost ~6% of the call on GPU.
_EFFECTIVE_REDSHIFT_TENSORS: Dict[tuple, tuple] = {}


def effective_redshift(tracer_bin: str, n_tracers=None, data_release: str = "dr1"):
    """DESI's effective redshift for a tracer bin at a design density.

    DESI 2024 III Eq. (2.1) -- z weighted by the squared weighted random
    density -- summed over the n(z) slices:

        z_eff = sum_i z_i W_i / sum_i W_i,
        W_i   = (S1_i * w_i)^2 / V_i,   w_i = 1 / (1 + alpha * NX_i * P0_i),
        P0_i  = (1 / <w_fkp>_i - 1) / NX_i   (DESI's calibrated per-slice pivot),

    with alpha = n_tracers / N_DR1 (`ntracers`). Every input is a
    fiducial-frame catalogue quantity, so z_eff depends on N_tracers (through
    the FKP weight, which is not linear in density) and NOT on the cosmology
    being forecast. At DR1's density it reproduces
    DESI's published values to <=0.12%.

    `n_tracers` may be None (DR1's own density), a scalar, a numpy array or a
    torch tensor; arrays broadcast and a tensor stays on its device and dtype,
    so gradients flow through it. Accepts `desi_data.csv` labels
    (``"LRG3+ELG1"``) as well as bin keys.

    This is the one implementation: the bao and shapefit pipelines call it, and
    so does bedcosmo, so the redshift a label describes and the redshift its
    mean is evaluated at cannot drift apart.
    """
    tracer_bin = {v: k for k, v in _CSV_NAME_MAP.items()}.get(tracer_bin, tracer_bin)
    zm, s1, nx, p0, v = _effective_redshift_tables(tracer_bin, data_release)
    if n_tracers is None:
        alpha = 1.0
    else:
        alpha = n_tracers / float(ntracers(tracer_bin, data_release))

    if _is_tensor(alpha):
        key = (tracer_bin, str(data_release), str(alpha.device), alpha.dtype)
        tabs = _EFFECTIVE_REDSHIFT_TENSORS.get(key)
        if tabs is None:
            import torch
            # Constants: built once per device/dtype, never part of the graph.
            tabs = tuple(torch.as_tensor(a, dtype=alpha.dtype, device=alpha.device)
                         for a in (zm, s1 ** 2 / v, nx * p0))
            _EFFECTIVE_REDSHIFT_TENSORS[key] = tabs
        zm_t, s1sq_over_v, nx_p0 = tabs
        w = s1sq_over_v / (1.0 + alpha[..., None] * nx_p0) ** 2
        return (w * zm_t).sum(-1) / w.sum(-1)

    alpha = np.asarray(alpha, dtype=np.float64)[..., None]
    w = (s1 / (1.0 + alpha * nx * p0)) ** 2 / v
    out = (w * zm).sum(-1) / w.sum(-1)
    return float(out) if out.ndim == 0 else out


def build_model(analysis: str, architecture: str, **kwargs) -> nn.Module:
    """Instantiate a model from architectures.ARCHITECTURE_REGISTRY using the YAML ``architecture`` field."""
    if analysis not in ARCHITECTURE_REGISTRY:
        raise ValueError(
            f"Unknown analysis '{analysis}'. Choose from: {list(ARCHITECTURE_REGISTRY.keys())}"
        )
    registry = ARCHITECTURE_REGISTRY[analysis]
    if architecture not in registry:
        raise ValueError(
            f"Unknown architecture '{architecture}' for analysis '{analysis}'. "
            f"Choose from: {list(registry.keys())}"
        )
    return registry[architecture](**kwargs)


# What a deployed model file is and what its outputs mean. Every file a consumer
# (bedcosmo) loads declares both: `kind` says how to evaluate it, `output` how to
# apply what it returns. "absolute": the targets are the forecast's own sigmas/rho.
# "ratio_to_nominal": sigma(N)/sigma(N_nominal) and rho(N) - rho(N_nominal), to be
# applied to a reference covariance (bao/lya.py's table). Checkpoints written
# before these keys existed have neither and are absolute networks.
MODEL_KINDS = ("network", "table")
MODEL_OUTPUTS = ("absolute", "ratio_to_nominal")
NETWORK_CHECKPOINT_IDENTITY = {"kind": "network", "output": "absolute"}


def checkpoint_output(ckpt) -> str:
    """A model file's declared `output`, "absolute" for files that predate the key."""
    out = str(ckpt["output"]) if "output" in ckpt else "absolute"
    if out not in MODEL_OUTPUTS:
        raise ValueError(f"unknown model output {out!r}; expected one of {MODEL_OUTPUTS}")
    return out


# How far beyond its training labels' range a network's normalized output may go,
# as a fraction of that range on each side. Generous on purpose: it only stops
# outputs no training row came near, which the exponential decode would otherwise
# turn into inf or 1e15-scale sigmas.
OUTPUT_CLAMP_MARGIN = 0.25


class OutputClamp(nn.Module):
    """A trained network whose normalized output is clamped to [lo, hi] per target."""

    def __init__(self, net: nn.Module, lo, hi):
        super().__init__()
        self.net = net
        self.register_buffer("lo", torch.as_tensor(lo, dtype=torch.float32).reshape(-1))
        self.register_buffer("hi", torch.as_tensor(hi, dtype=torch.float32).reshape(-1))

    def forward(self, x):
        out = self.net(x)
        return torch.minimum(torch.maximum(out, self.lo.to(out.dtype)), self.hi.to(out.dtype))


def output_clamp_bounds(ckpt: dict, margin: float = OUTPUT_CLAMP_MARGIN):
    """`(lo, hi)` the network's normalized output is clamped to, or None when the
    checkpoint does not record its training labels' range."""
    ymin, ymax = ckpt.get("y_train_norm_min"), ckpt.get("y_train_norm_max")
    if ymin is None or ymax is None:
        return None
    ymin = torch.as_tensor(ymin, dtype=torch.float32).reshape(-1)
    ymax = torch.as_tensor(ymax, dtype=torch.float32).reshape(-1)
    pad = margin * (ymax - ymin)
    return ymin - pad, ymax + pad


def load_model(ckpt: dict) -> nn.Module:
    """The trained network a checkpoint holds, weights loaded, in eval mode.

    The one place a consumer (eval, plotting, summarize, bedcosmo) turns a checkpoint
    back into a model. `model_kwargs` is passed through untouched, so the stored
    names are whatever the architecture's constructor takes: a caller never names
    them, and registering a new architecture changes no call site. Loading the
    weights here, strictly, means no caller can get a randomly initialised network
    by forgetting to.

    When the checkpoint records its normalized training labels' range
    (`y_train_norm_min`/`y_train_norm_max`), the network comes back wrapped in
    `OutputClamp`: its output stays within that range plus OUTPUT_CLAMP_MARGIN, so a
    network that is unstable somewhere in its input box cannot decode to inf there.
    Checkpoints without the range load unclamped.
    """
    if "model_kwargs" not in ckpt:
        raise ValueError(
            "checkpoint has no 'model_kwargs': it predates the architecture-owned "
            "layout. Its top-level hidden_dim, n_hidden, expand, dropout belong in "
            "ckpt['model_kwargs'] as width, n_blocks, expand, dropout.")
    model = build_model(
        analysis=ckpt.get("analysis", "bao"),
        architecture=ckpt.get("architecture", "resnet"),
        in_dim=len(ckpt["param_names"]),
        out_dim=len(ckpt["target_names"]),
        **ckpt["model_kwargs"],
    )
    model.load_state_dict(ckpt["state_dict"])
    bounds = output_clamp_bounds(ckpt)
    if bounds is not None:
        model = OutputClamp(model, *bounds)
    model.eval()
    return model


def model_label(architecture: str, model_kwargs: dict) -> str:
    """`resnet(width=24, n_blocks=6, expand=4, dropout=0.0)`: a model, named by its
    own kwargs, for logs and figure legends. Built from whatever kwargs exist, so
    it needs no change for a new architecture -- and, unlike a bare `24,6,4`, it
    cannot be read in the wrong order."""
    return f"{architecture}(" + ", ".join(f"{k}={v}" for k, v in model_kwargs.items()) + ")"

# ---------------------------------------------------------------------------
# Plotting conventions, shared by both analyses.
#
# These were four separate colour maps and three separate nbar*P0 dicts, and
# they had drifted: BGS was tab:purple in bao/plot_nz_cov_scaling, tab:green in
# both plot_frozen_kernel drivers and tab:red in shapefit/plot_ntracers_
# dependence, so one tracer took three colours across figures that sit in the
# same talk. LRG2 was orange or red for the same reason. The two
# plot_frozen_kernel drivers agreed only because they were consolidated onto
# plotting/frozen_kernel; this is that fix applied to the rest.
#
# Both spellings of the combined bin are present: bao fits LRG3_ELG1, shapefit
# fits LRG3 over the same redshifts, and they share a slot so a reader tracking
# "the 0.8-1.1 bin" across the two pipelines follows one colour.
TRACER_COLORS = {
    "BGS": "tab:green",
    "LRG1": "tab:blue",
    "LRG2": "tab:red",
    "LRG3_ELG1": "tab:orange",
    "LRG3": "tab:orange",
    "ELG2": "tab:purple",
    "QSO": "tab:brown",
}

# <nbar P0> per tracer, the FKP-weighted mean thecov reports when it builds a
# kernel ("<nP0> 3.668" in its log). Ordering figures by it is what makes the
# density trend legible, so it is a plotting convention rather than physics
# input -- nothing in the forecast reads these. Duplicated copies had LRG2 at
# 3.67 and 3.668; the measured value is kept.
NBAR_P0 = {
    "BGS": 2.37, "LRG1": 3.88, "LRG2": 3.668, "LRG3_ELG1": 2.76,
    "LRG3": 2.583, "ELG2": 0.593, "QSO": 0.165,
}


def jeffreys(A, B) -> float:
    """Jeffreys divergence between two zero-mean Gaussians.

        D_J = 0.5 [ tr(B^-1 A) + tr(A^-1 B) - 2k ]

    Symmetric, zero iff A == B, and roughly 2e^2 for a uniform fractional error
    e -- so D_J 0.02 is a ~10% covariance error. It is the only summary that
    sees SCALE and ORIENTATION together: an emulator consumer draws from the
    full matrix, not from sigmas and a rho separately.

    `k` is taken from `A.shape[0]`, never hardcoded. One of the five copies this
    replaces had `- 8.0` written in, correct only while shapefit carries four
    targets, and with a loop variable named `k` shadowing the dimension three
    lines above it.

    Solves rather than inverting: these are 100+ square and thecov's can be
    ill-conditioned at the sparse edge. RAISES `numpy.linalg.LinAlgError` on a
    singular input -- callers that want a gap in a figure rather than a failure
    catch it themselves, which keeps that choice visible at the call site
    instead of buried here.
    """
    import numpy as _np
    A = _np.asarray(A, dtype=_np.float64)
    B = _np.asarray(B, dtype=_np.float64)
    if A.shape != B.shape or A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"jeffreys needs two square matrices of equal shape, "
                         f"got {A.shape} and {B.shape}")
    return float(0.5 * (_np.trace(_np.linalg.solve(B, A))
                        + _np.trace(_np.linalg.solve(A, B)) - 2 * A.shape[0]))


def latin_hypercube_samples(
    priors: Dict[str, Dict[str, float]],
    n_samples: int,
    seed: int,
    sigma_clip: float = 4.0,
) -> List[Dict[str, float]]:
    keys = list(priors.keys())
    sampler = qmc.LatinHypercube(d=len(keys), seed=seed)
    unit_samples = sampler.random(n=n_samples)

    rows: List[Dict[str, float]] = []
    for urow in unit_samples:
        out: Dict[str, float] = {}
        for key, u in zip(keys, urow):
            spec = priors[key]
            dist = spec["dist"]
            if dist == "uniform":
                low = float(spec["low"])
                high = float(spec["high"])
                out[key] = low + (high - low) * float(u)
            elif dist == "loguniform":
                # Uniform in log: each decade of [low, high] gets equal weight.
                low = float(spec["low"])
                high = float(spec["high"])
                out[key] = float(low * (high / low) ** float(u))
            elif dist == "normal":
                mu = float(spec["mu"])
                sigma = float(spec["sigma"])
                a = -sigma_clip
                b = sigma_clip
                out[key] = float(truncnorm.ppf(u, a, b, loc=mu, scale=sigma))
            else:
                raise ValueError(f"Unsupported dist '{dist}' for '{key}'")
        rows.append(out)
    return rows


def to_extractor_params(sample: Dict[str, float]) -> Dict[str, float]:
    # omega_* are physical densities: omega_x = Omega_x * h^2
    # so Omega_m = (omega_cdm + omega_b) / h^2.
    # assumes fiducial values for omega_cdm, omega_b, h, ln10A_s, n_s
    omega_cdm = sample.get("omega_cdm", 0.12069)
    omega_b = sample.get("omega_b", 0.02218)
    h = sample.get("h", 0.6736)
    if h <= 0.0:
        raise ValueError("h must be > 0 to compute Omega_m")
    omega_m = (omega_cdm + omega_b) / (h * h)
    result = {
        "h": float(h),
        "Omega_m": float(omega_m),
        "omega_b": float(omega_b),
        "logA": float(sample.get("ln10A_s", 3.036394)),
        "n_s": float(sample.get("n_s", 0.9649)),
    }
    if "w0" in sample:
        # NB: historically emitted "w0_fde"/"wa_fde", which cosmoprimo does not
        # accept (the fluid params are w0_fld/wa_fld) — the old base_w_wa
        # shapefit path was silently broken.
        result["w0_fld"] = float(sample["w0"])
    if "wa" in sample:
        result["wa_fld"] = float(sample["wa"])
    return result


def save_dataset(
    save_path: str,
    param_names: List[str],
    X: np.ndarray,
    y: np.ndarray,
    target_names: List[str],
    test_size: float = 0.2,
    random_state: int = 1,
    name: str = "",
    version: int | None = None,
    extras: Dict[str, np.ndarray] | None = None,
    metadata: Dict | None = None,
) -> str:
    """`extras`: optional per-row arrays (e.g. the BAO fixed-template fit's
    `fit_chi2_min`) saved beside x/y under their own names, split with the same
    rows. Loaders reading only x/y ignore them.

    `metadata`: optional JSON-serialisable dict written beside the splits as
    `{name}_meta.json` (e.g. where the cosmology samples came from)."""
    if version is None:
        version = _next_version(save_path)
    versioned_path = os.path.join(save_path, f"v{version}")
    os.makedirs(versioned_path, exist_ok=True)
    extras = {k: np.asarray(v, dtype=np.float64) for k, v in (extras or {}).items()}
    for k, v in extras.items():
        if k in ("x", "y", "param_names", "target_names"):
            raise ValueError(f"extras key {k!r} collides with a dataset array")
        if len(v) != len(X):
            raise ValueError(f"extras[{k!r}] has {len(v)} rows, X has {len(X)}")
    idx_train, idx_test = train_test_split(
        np.arange(len(X)), test_size=test_size, random_state=random_state
    )
    prefix = f"{name}_" if name else ""
    for split, idx in (("train", idx_train), ("test", idx_test)):
        np.savez(
            f"{versioned_path}/{prefix}{split}.npz",
            x=X[idx],
            y=y[idx],
            param_names=np.array(param_names),
            target_names=np.array(target_names),
            **{k: v[idx] for k, v in extras.items()},
        )
    if metadata:
        with open(f"{versioned_path}/{prefix}meta.json", "w") as fh:
            json.dump(metadata, fh, indent=2)
    print(f"Saved {prefix}train/test files to: {versioned_path} (version {version})")
    return versioned_path

def _next_version(save_path: str) -> int:
    """Find the next available version number in save_path/v{N} directories."""
    if not os.path.isdir(save_path):
        return 1
    existing = [
        int(d[1:])
        for d in os.listdir(save_path)
        if d.startswith("v") and d[1:].isdigit()
    ]
    return max(existing, default=0) + 1

def parse_priors(priors_json: str) -> Dict[str, Dict[str, float]]:
    raw = json.loads(priors_json)
    if not isinstance(raw, dict):
        raise ValueError("Priors JSON must be a dictionary")
    for name, spec in raw.items():
        if not isinstance(spec, dict) or "dist" not in spec:
            raise ValueError(f"Prior '{name}' must be a dictionary with a 'dist' key")
        if spec["dist"] == "uniform":
            if "low" not in spec or "high" not in spec:
                raise ValueError(f"Uniform prior '{name}' needs 'low' and 'high'")
            if float(spec["low"]) >= float(spec["high"]):
                raise ValueError(f"Uniform prior '{name}' must satisfy low < high")
        elif spec["dist"] == "loguniform":
            if "low" not in spec or "high" not in spec:
                raise ValueError(f"Log-uniform prior '{name}' needs 'low' and 'high'")
            if not 0.0 < float(spec["low"]) < float(spec["high"]):
                raise ValueError(f"Log-uniform prior '{name}' must satisfy 0 < low < high")
        elif spec["dist"] == "normal":
            if "mu" not in spec or "sigma" not in spec:
                raise ValueError(f"Normal prior '{name}' needs 'mu' and 'sigma'")
            if float(spec["sigma"]) <= 0.0:
                raise ValueError(f"Normal prior '{name}' must have sigma > 0")
        else:
            raise ValueError(f"Unsupported dist '{spec['dist']}' for '{name}'")
    return raw


def fiducial_sample(analysis: str) -> Dict[str, float]:
    """Cosmology dict at the DESI fiducial, without ``N_tracers``.

    Same numbers the generators use when a sample omits (or does not vary) a
    parameter: bao's ``FID_COSMOLOGY`` + ``PARAM_DEFAULTS``, and the omega-basis
    equivalent for shapefit. Callers sweep ``N_tracers`` on top of this.
    """
    if analysis == "bao":
        from tracer_forecast_emulator.bao import core as bao_core
        return {**bao_core.PARAM_DEFAULTS, **bao_core.FID_COSMOLOGY}
    if analysis == "shapefit":
        # Derive omega_cdm from bao's Om/h fiducial so the two analyses sit on
        # the same DESI() point (assert_desi_fiducial), not a hand-copied float.
        from tracer_forecast_emulator.bao import core as bao_core
        from tracer_forecast_emulator.shapefit import core as sf_core
        h = float(bao_core._H_FID)
        om = float(bao_core.FID_COSMOLOGY["Om"])
        omega_b = float(bao_core._OMEGA_B_FID)
        omega_cdm = om * h * h - omega_b - float(bao_core._OMEGA_NU_FID)
        out = {
            "omega_cdm": omega_cdm,
            "omega_b": omega_b,
            "h": h,
            "ln10A_s": float(bao_core._LN10A_S_FID),
            "n_s": float(bao_core._N_S_FID),
        }
        out.update(dict(sf_core.PARAM_DEFAULTS))
        return out
    raise ValueError(f"Unknown analysis: {analysis!r}")


# The quantity the windowed Fourier labels are stored under
# (training_data/.../{quantity}/vN) and scored against, keyed by the coordinate
# system they are forecast in. The labels are in DESI's fiducial coordinates,
# the frame DESI lays its data out in and the one where the frozen thecov
# kernels and the window are exact.
COORDS_QUANTITY = {
    "bao": {"fiducial": "fourier"},
    "shapefit": {"fiducial": "covar"},
}
FOURIER_QUANTITY = COORDS_QUANTITY["bao"]


def quantity_coords(analysis: str, quantity: str) -> str | None:
    """The coordinate system an analysis' quantity is in; None for quantities
    without one (bao's config, lya, unwindowed covar; shapefit's mean)."""
    return {q: c for c, q in COORDS_QUANTITY.get(analysis, {}).items()}.get(quantity)


def fourier_coords(quantity: str) -> str | None:
    """The Fourier coordinate system a bao quantity is in; None for the others."""
    return quantity_coords("bao", quantity)


def check_checkpoint_coords(ckpt: dict, quantity: str, analysis: str | None = None) -> None:
    """Refuse a checkpoint whose recorded coordinates disagree with its quantity.

    In both analyses the plain quantity name (bao `fourier`, shapefit `covar`)
    once meant theta's coordinates and now means DESI's fiducial ones. train.py
    records `coords` beside `quantity`, so a checkpoint of a coordinate quantity
    without it predates the rename and its `quantity` cannot be trusted.
    """
    analysis = analysis or ckpt.get("analysis", "bao")
    want = quantity_coords(analysis, quantity)
    if want is None:
        return
    have = ckpt.get("coords")
    if have != want:
        raise ValueError(
            f"{analysis} checkpoint quantity {quantity!r} is in {want} "
            f"coordinates but the checkpoint records coords={have!r}. A "
            f"checkpoint without `coords` predates the quantity rename (when "
            f"{quantity!r} meant theta coordinates): migrate it (record its "
            f"coords), or pass the quantity it was really trained on with --quantity.")


# The fiducial D/r_d the bao generators converted sigma_q with. Returned beside
# the targets as bookkeeping, like shapefit's (z_eff, f_sigmar_fid, m_fid):
# callers read targets by name, and these are what turn the (DH, DM, rho) block
# into sigma(DV/r_d) at the same template (`sigma_dv_over_rd`).
_BAO_FID_KEYS = ("DH_over_rd_fid", "DM_over_rd_fid", "DV_over_rd_fid")


def _bao_fid_extras(out) -> Dict[str, float]:
    return {k: float(out[k]) for k in _BAO_FID_KEYS if k in out}


def get_pipeline(analysis: str, quantity: str, tracer_bin: str | None = None, param_names=None):
    """Return (default_priors, target_names, ground_truth_fn, setup) for the given analysis/quantity.

    If *tracer_bin* is given, overrides N_tracers prior bounds and passes the
    corresponding zrange/z_eff to the ground truth function. If *param_names* is
    given (e.g. a checkpoint's), the priors are restricted to exactly those
    parameters so the live ground truth varies the same params the model was
    trained on (the rest stay at their fiducial defaults).

    ``ground_truth_fn`` returns the targets by name plus bookkeeping keys that
    are not targets: shapefit covar's ``z_eff``, ``f_sigmar_fid``, ``m_fid``,
    ``f_sigmar_ref``;
    bao's ``{DH,DM,DV}_over_rd_fid``. Read targets through ``target_names``.
    """

    # The Lya forest has no galaxy-path tracer config (tracers.yaml marks it unsupported).
    tracer_bin_cfg = (get_tracer_config(tracer_bin, data_release="dr1")
                      if tracer_bin and not (analysis == "bao" and quantity == "lya") else None)

    if analysis == "shapefit":
        _sf_coords = quantity_coords("shapefit", quantity)
        if _sf_coords is None and quantity != "mean":
            raise ValueError(
                f"Unknown quantity for shapefit: {quantity!r} "
                "(expected 'covar' or 'mean')"
            )
        if not tracer_bin:
            raise ValueError(
                "shapefit eval requires a tracer_bin (per-tracer z_eff / N box)."
            )
        from tracer_forecast_emulator.shapefit import fourier_space as sf_fs
        sf_core = sf_fs.sf_core

        if _sf_coords is not None:
            target_names = list(sf_core.TARGET_NAMES)
            varied = [str(p) for p in param_names] if param_names is not None \
                else (["N_tracers"] + sf_core.COSMO_MODELS["base"])
            priors = {p: dict(sf_core.DEFAULT_PRIORS[p]) for p in varied}
            _nt_lo, _nt_hi = ntracers_range(tracer_bin)
            priors["N_tracers"] = {"dist": "uniform", "low": _nt_lo, "high": _nt_hi}

            # Match generate_covar_data.py's DEFAULT (--windowed): thecov survey
            # kernel + matching wmatrix together (the production cell), so eval
            # scores windowed-trained models against the windowed generator,
            # in DESI's fiducial coordinates.
            # z_eff stays None -> derived per sample inside the likelihood build.
            def ground_truth_fn(_setup, sample, _tracer=tracer_bin, _coords=_sf_coords):
                from tracer_forecast_emulator.shapefit import window_matrix as _wmx
                wmatrix = _wmx.fit_wmatrix(_tracer)
                return sf_fs.run_fisher(
                    sample, tracer_bin=_tracer,
                    windowed_cov=True, wmatrix=wmatrix, coords=_coords,
                )
            return priors, target_names, ground_truth_fn, None

        # quantity == "mean": per-tracer extractor, z_eff derived PER SAMPLE.
        target_names = list(sf_core.MEAN_TARGET_NAMES)
        varied = [str(p) for p in param_names] if param_names is not None \
            else list(sf_core.COSMO_MODELS["base"])
        priors = {p: dict(sf_core.DEFAULT_PRIORS[p])
                  for p in varied if p != "N_tracers"}
        # This call site must stay in step with the worker it calls:
        #
        #   1. the task tuple is 6 fields (sample, tracer, z_eff,
        #      param_defaults, area, data_release). A short tuple dies on the
        #      unpack in _worker_run_mean_targets -- BEFORE its try/except, so
        #      the failure is a hard ValueError, not the (None, None, traceback)
        #      the contract promises.
        #
        #   2. z_eff is None. z_eff depends on N_tracers, and the generator
        #      passes z_eff=None so the worker derives it per sample. Pinning it
        #      here would score the emulator against labels evaluated at a
        #      different redshift from the ones it was trained on.
        #
        # The area is this TRACER's footprint, not the release's; it
        # is the argument the worker hands to _fs_compute_z_eff. shapefit is
        # DR1-only (generate_covar_data.py restricts --data-release), so pin DR1
        # rather than thread a data_release argument through get_pipeline.
        _area = tracer_area(tracer_bin, "dr1")

        def ground_truth_fn(_setup, sample, _tracer=tracer_bin, _area=_area):
            _s, vals, tb = sf_fs._worker_run_mean_targets(
                (sample, _tracer, None, None, _area, "dr1"))
            if vals is None:
                raise RuntimeError(f"mean extractor failed:\n{tb}")
            return dict(zip(target_names, vals))
        return priors, target_names, ground_truth_fn, None

    elif analysis == "bao":
        if quantity not in ("config", "covar", *FOURIER_QUANTITY.values(), "lya"):
            raise ValueError(
                f"Unknown quantity for bao: {quantity!r} "
                "(expected 'config', 'covar', 'fourier' or 'lya')"
            )
        if not tracer_bin:
            raise ValueError(
                "bao eval requires a tracer_bin (the σ generator needs the tracer geometry)."
            )
        # Lazy + heavy: pulls desilike + the DESI bundles.
        from tracer_forecast_emulator.bao import core as bao_core

        target_names = list(bao_core.emulator_target_names(tracer_bin, data_release="dr1"))

        # Restrict priors to the trained model's varied params (param_names),
        # else default to N_tracers + the base cosmo set. N_tracers bounds come
        # from the tracer's DR1 box; non-varied cosmo params stay at fiducial
        # defaults inside the generator.
        varied = [str(p) for p in param_names] if param_names is not None \
            else (["N_tracers"] + bao_core.COSMO_MODELS["base"])
        priors = {p: dict(bao_core.DEFAULT_PRIORS[p]) for p in varied}
        _nt_lo, _nt_hi = ntracers_range(tracer_bin)
        priors["N_tracers"] = {"dist": "uniform", "low": _nt_lo, "high": _nt_hi}

        if quantity == "lya":
            # The Lya forest's own forecast: the label worker itself.
            from tracer_forecast_emulator.bao import lya as _lya
            _defaults = dict(bao_core.PARAM_DEFAULTS)
            def ground_truth_fn(_setup, sample, _d=_defaults):
                _s, vals, err, _diag = _lya._worker_lya_sigma((sample, _d, "dr1"))
                if vals is None:
                    raise RuntimeError(f"Lya forecast failed:\n{err}")
                return dict(zip(target_names, vals))
            return priors, target_names, ground_truth_fn, None

        if quantity == "config":
            # Config-space ξ-covariance σ — the emulator's training-data generator.
            from tracer_forecast_emulator.bao import config_space
            gen = config_space.XiSigmaGenerator(tracer_bin)  # built once, reused per sample
            def ground_truth_fn(_setup, sample, _gen=gen):
                cosmo = {k: v for k, v in sample.items() if k != "N_tracers"}
                s = _gen.sigma_triplet(N_tracers=sample["N_tracers"], **cosmo)
                vals = bao_core.fisher_sigmas_to_emulator_targets(s, tracer_bin, "dr1")
                return {**dict(zip(target_names, vals)), **_bao_fid_extras(s)}
            return priors, target_names, ground_truth_fn, gen

        # Fourier-space Fisher σ, in two flavours that are NOT interchangeable:
        #   'covar'   -- desilike's UNWINDOWED forecast.
        #   'fourier' -- the windowed thecov forecast in DESI's fiducial
        #                coordinates, matching the labels
        #                `generate_covar_data.py --space fourier` writes by
        #                default (and the directory it writes them to,
        #                core.FOURIER_QUANTITY).
        # Scoring a windowed-trained model under 'covar' compares it to a
        # different observable -- hence a separate quantity. 'covar' used to BE
        # unwindowed by inheriting run_fisher's default; that default is now the
        # production cell, so it asks for the unwindowed arm by name.
        from tracer_forecast_emulator.bao import fourier_space
        kw = {"tracer_bin": tracer_bin}
        if tracer_bin_cfg:
            # z_eff stays None -> derived per sample, matching the generator.
            # Pinning it here would score derived labels against a
            # ground truth evaluated at a different redshift.
            kw.update(zrange=tracer_bin_cfg["zrange"])
        # eval.py draws ONLY the varied params (`priors` above is restricted to
        # `param_names`), so the fixed cosmo params never reached run_fisher and
        # `_to_bao_cosmo_params` raised KeyError('Ok') on EVERY sample. eval.py's
        # collection loop catches every exception and retries, so the failure
        # never surfaced -- it spun forever at 100% CPU with no output. The
        # generator has always passed these (generate_covar_data.py builds
        # param_defaults from the non-varied keys); this path never did.
        # run_fisher merges as {**param_defaults, **sample}, so whatever the
        # cosmo model actually varies still wins.
        kw["param_defaults"] = dict(bao_core.PARAM_DEFAULTS)
        kw["windowed_cov"] = False          # 'covar' is the unwindowed quantity
        _coords = {q: c for c, q in FOURIER_QUANTITY.items()}
        if quantity in _coords:
            # The production cell: the label worker's window at the labels'
            # kmax, from their single definitions rather than a
            # re-derived apmode and a literal 0.30.
            kw.update(
                coords=_coords[quantity],
                windowed_cov=True,
                wmatrix=fourier_space.production_wmatrix(
                    tracer_bin, bao_core.LABEL_KMAX_COV, "dr1"),
                kmax_cov=bao_core.LABEL_KMAX_COV,
            )
        def ground_truth_fn(_setup, sample, _kw=kw):
            targets = fourier_space.run_fisher(sample, **_kw)
            vals = fourier_space._fisher_targets_to_emulator_targets(
                targets, tracer_bin, "dr1",
            )
            return {**dict(zip(target_names, vals)), **_bao_fid_extras(targets)}
        return priors, target_names, ground_truth_fn, None

    else:
        raise ValueError(f"Unknown analysis: {analysis}")


# What `forecast` computes when no quantity is named: the label quantity the
# deployed emulators of each analysis are trained on (bao's Lya_QSO bin has only
# `lya`).
DEFAULT_FORECAST_QUANTITY = {"bao": "fourier", "shapefit": "covar"}

# Every quantity `forecast` computes: the label sets a generator writes through
# `_backend`. bao's `covar` (an eval-only unwindowed arm) and shapefit's `mean`
# are not among them.
FORECAST_QUANTITIES = {
    "bao": (*FOURIER_QUANTITY.values(), "config", "lya"),
    "shapefit": tuple(COORDS_QUANTITY["shapefit"].values()),
}


@functools.lru_cache(maxsize=None)
def _label_backend(analysis: str, quantity: str, tracer: str):
    """``(worker, make_task, target_names)``: the training-data generator for one
    (analysis, quantity, tracer), resolved from its own CLI defaults.

    This is `generate_covar_data`'s `_task_inputs` + `_backend`, the pair the
    closure test also builds through, so a forecast is a training label by
    construction: any default the generator changes (windowing, kmax, coords,
    z_eff, the fixed cosmology parameters) reaches `forecast` with no edit here.
    Cached because the first build of a (tracer, quantity) is the slow part.
    """
    try:
        if analysis == "bao":
            from tracer_forecast_emulator.bao import core as bao_core
            from tracer_forecast_emulator.bao import generate_covar_data as gcd
            if quantity in ("config", "lya"):
                argv = ["--space", quantity]
            elif quantity == FOURIER_QUANTITY["fiducial"]:
                argv = ["--space", "fourier"]
            else:
                raise ValueError(
                    f"bao forecast quantity must be 'fourier', 'config' or 'lya' "
                    f"(a training-label quantity), got {quantity!r}")
            args = gcd._build_arg_parser().parse_args(
                argv + ["--tracer-bin", tracer, "--data-release", "dr1"])
            if gcd._quantity(args) != quantity:
                raise ValueError(
                    f"the bao generator writes {tracer} under {gcd._quantity(args)!r}, "
                    f"not {quantity!r}")
            worker, make_task = gcd._backend(args, *gcd._task_inputs(args))
            target_names = list(bao_core.emulator_target_names(tracer, data_release="dr1"))
        elif analysis == "shapefit":
            if quantity_coords("shapefit", quantity) is None:
                raise ValueError(
                    f"shapefit forecast computes the 'covar' labels, got {quantity!r}")
            from tracer_forecast_emulator.shapefit import fourier_space as sf_fs
            from tracer_forecast_emulator.shapefit import generate_covar_data as gcd
            args = gcd._build_arg_parser().parse_args(
                ["--tracer-bin", tracer, "--data-release", "dr1"])
            if gcd._quantity(args) != quantity:
                raise ValueError(
                    f"the shapefit generator writes {tracer} under "
                    f"{gcd._quantity(args)!r}, not {quantity!r}")
            worker, make_task = gcd._backend(args, *gcd._task_inputs(args))
            target_names = list(sf_fs.TARGET_NAMES)
        else:
            raise ValueError(f"analysis must be 'bao' or 'shapefit', got {analysis!r}")
    except SystemExit as exc:
        # The generators refuse a bad combination (or argparse a bad tracer) by
        # exiting; a library call raises instead.
        raise ValueError(f"cannot forecast {analysis}/{quantity} for {tracer!r}: {exc}") from None
    return worker, make_task, target_names


def forecast(analysis: str, tracer: str, N_tracers: float, *,
             quantity: str | None = None, **cosmology: float) -> Dict[str, float]:
    """One Fisher forecast: the emulator targets for one tracer bin at one
    (N_tracers, cosmology) point, computed exactly as the training labels are.

    analysis   'bao' or 'shapefit'.
    tracer     a DR1 tracer bin: BGS, LRG1, LRG2, LRG3_ELG1 (bao) / LRG3
               (shapefit), ELG2, QSO; bao also Lya_QSO.
    N_tracers  absolute number of tracers in the bin.
    quantity   the label quantity; default `DEFAULT_FORECAST_QUANTITY` (bao
               'fourier', shapefit 'covar'), and 'lya' for bao's Lya_QSO.
               bao also takes 'config'.
    cosmology  keyword overrides of `fiducial_sample(analysis)` (bao: Om,
               hrdrag, Ok, w0, wa; shapefit: omega_cdm, omega_b, h, ln10A_s,
               n_s, w0, wa). Anything not given stays at the DESI fiducial;
               an unknown name raises.

    Returns ``{target_name: value}`` with the names a checkpoint of the same
    (analysis, quantity, tracer) has as ``target_names``, so a forecast and
    `predict` compare key by key. It runs the label generator's own worker on
    the generator's own task (`_label_backend`), so it is a training label, not
    a reimplementation of one. The first call per (analysis, quantity, tracer)
    builds the pipeline; later calls reuse it.
    """
    if quantity is None:
        if analysis == "bao" and tracer == "Lya_QSO":
            quantity = "lya"
        elif analysis in DEFAULT_FORECAST_QUANTITY:
            quantity = DEFAULT_FORECAST_QUANTITY[analysis]
        else:
            raise ValueError(f"analysis must be 'bao' or 'shapefit', got {analysis!r}")
    fid = fiducial_sample(analysis)
    unknown = sorted(set(cosmology) - set(fid))
    if unknown:
        raise ValueError(
            f"unknown {analysis} cosmology parameters {unknown}; "
            f"expected any of {sorted(fid)}")
    worker, make_task, target_names = _label_backend(analysis, quantity, tracer)
    sample = {**fid, **{k: float(v) for k, v in cosmology.items()},
              "N_tracers": float(N_tracers)}
    result = worker(make_task(sample))
    vals, err = result[1], result[2]
    if vals is None:
        raise RuntimeError(
            f"{analysis}/{quantity} forecast failed for {tracer} at {sample}:\n{err}")
    return {t: float(v) for t, v in zip(target_names, vals)}


def subset_tag(tracers, all_tracers) -> str:
    """`""` for a full-tracer run, else a filename tag naming the subset.

    Every plotting entry point writes to a FIXED filename regardless of how many
    tracers it was handed, so without this `--tracers LRG2` -- the cheapest way
    to exercise a code path -- would silently overwrite the canonical six-tracer
    figure. A subset run is nearly always a smoke test, and a smoke test must not
    be able to destroy a deliverable, so it gets its own file instead.
    """
    keep = set(tracers)
    sel = [t for t in all_tracers if t in keep]
    if len(sel) >= len(all_tracers):
        return ""
    if len(sel) <= 3:
        return "_subset-" + "-".join(sel)
    return f"_subset-{len(sel)}tracers"


def _scratch_root() -> str:
    """$SCRATCH, or the local convention when it is unset.

    Falls back to ~/scratch rather than ~. The old fallback put the whole
    emulator tree at ~/bedcosmo, which on this box is an unrelated git repo --
    so an unset SCRATCH silently wrote analysis output into a source checkout,
    and (once the thecov kernels became a hard data dependency) produced
    file-not-found errors pointing at a path nothing had ever written to.
    SCRATCH is always set on NERSC; this only bites in shells that never
    sourced the profile.
    """
    return os.environ.get("SCRATCH") or os.path.expanduser("~/scratch")


def data_root(analysis: Optional[str] = None) -> Path:
    """Root of this package's run output and data, or one analysis's subtree.

    ``$TFE_DATA_ROOT`` if set, else ``$SCRATCH/tracer-forecast-emulator``.
    Each analysis owns ``{root}/{analysis}/`` with its training_data/, models/,
    mlruns/, logs/, chains/, regress_dumps/ and thecov_kernels/. Build every
    path under it through this function or the helpers below.
    """
    root = os.environ.get("TFE_DATA_ROOT") or os.path.join(
        _scratch_root(), "tracer-forecast-emulator")
    return Path(root) / analysis if analysis else Path(root)


# The checkout root when running from a source tree (src/ layout), else None.
_REPO_ROOT = _THIS_DIR.parents[1] if _THIS_DIR.parent.name == "src" else None


def plots_dir() -> Path:
    """Repo-level `plots/` directory, created on demand.

    That is `plots/` at the checkout root; for an install outside a source tree
    it is `plots/` under the current directory.

    Every diagnostic figure lands here rather than beside the script that made
    it, so the analysis directories stay code-only. The whole tree is
    gitignored (both `*.png` and `plots/`) — figures are regenerable, and
    large binaries in git history are not worth the pull cost on a public repo.

    Because the directory is shared across analyses, a figure name that names a
    concept more than one analysis has (covariance, forecast, scaling, training
    data, emulator-vs-DESI, ...) must carry its analysis as a prefix:
    `bao_forecast_comparison_*.png` vs `shapefit_rho_vs_desi.png`. Names that
    are already unambiguous (`alpha_sn_cov_compare`) are left alone.
    """
    d = (_REPO_ROOT or Path.cwd()) / "plots"
    d.mkdir(exist_ok=True)
    return d


def mlflow_tracking_dir(analysis: str) -> str:
    """Filesystem path of the per-analysis MLflow store.

    Each analysis owns its own store ({analysis}/mlruns) alongside its
    training_data/, models/ and logs/. Note the consequence: run IDs are only
    resolvable within one analysis, so cross-analysis run comparison needs two
    stores opened separately (two `mlflow ui` invocations).
    """
    return str(data_root(analysis) / "mlruns")


def git_provenance(repo_dir: Optional[str] = None) -> Dict[str, str]:
    """Branch / commit / dirty flag of a checkout, for tagging an MLflow run.

    Without this an MLflow run is only a name and a timestamp. That is not enough
    here: architecture searches run on per-campaign branches whose `experiments.md`
    never reaches main, and experiment names are free-form strings (the default,
    "default", is a junk drawer), so nothing otherwise connects a DEPLOYED
    checkpoint to the sweep that chose its architecture.

    `git_dirty` is the load-bearing field: a dirty tree means the checkpoint
    corresponds to no commit at all and cannot be reproduced from anything in git
    -- exactly what you want to know when a result will not replicate.

    It counts MODIFIED TRACKED FILES ONLY. An untracked file changes nothing the
    checkout computes unless it is imported, and a scratch note sitting in the
    tree is the common case: with untracked files counted, every artefact made
    beside one was stamped unreproducible, which trains the reader to ignore the
    flag. `git_untracked` keeps the information rather than discarding it -- read
    it when an untracked *module* could be shadowing something.

    Never raises: a missing git, a detached HEAD or a tarball checkout all degrade
    to "unknown", so this can never fail a training run.
    """
    import subprocess

    root = repo_dir or os.path.dirname(os.path.abspath(__file__))

    def _git(*a: str) -> str:
        try:
            return subprocess.run(("git", "-C", root) + a, capture_output=True,
                                  text=True, timeout=10, check=True).stdout.strip()
        except Exception:
            return ""

    return {
        "git_commit": _git("rev-parse", "HEAD") or "unknown",
        "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD") or "unknown",
        "git_dirty": ("true" if _git("status", "--porcelain",
                                     "--untracked-files=no") else "false"),
        "git_untracked": str(len([ln for ln in _git(
            "ls-files", "--others", "--exclude-standard").splitlines() if ln])),
    }


def pinned_dependency_provenance() -> Dict[str, str]:
    """The installed SHAs of the pinned, unversioned dependencies.

    desilike and cosmoprimo are installed from git and both report
    `Version: 1.0.0` forever, so `pip show` cannot tell two installs apart and a
    recorded version number is worthless. The SHA lives in `direct_url.json`
    inside the `.dist-info`, which is what AGENTS.md tells a human to read; this
    reads it for them.

    Never raises: anything unreadable degrades to "unknown", because this exists
    to annotate an artefact and must not be able to fail the run that writes it.
    """
    import importlib.metadata as md

    out: Dict[str, str] = {}
    for pkg in ("desilike", "cosmoprimo"):
        sha = "unknown"
        try:
            dist = md.distribution(pkg)
            raw = dist.read_text("direct_url.json")
            if raw:
                info = json.loads(raw).get("vcs_info", {})
                sha = info.get("commit_id") or "unknown"
            if sha == "unknown":
                sha = f"version:{dist.version}"
        except Exception:
            pass
        out[f"{pkg}_sha"] = sha
    for pkg in ("numpy", "scipy"):
        try:
            out[f"{pkg}_version"] = md.version(pkg)
        except Exception:
            out[f"{pkg}_version"] = "unknown"
    out["python"] = sys.version.split()[0]
    return out


def describe_value(v) -> str:
    """A stable, comparable string for one argument value.

    Classes and functions by qualified name; arrays, and objects that carry one
    as `.value` (pypower/lsstypes window matrices), by shape plus a SHA-1 of
    their bytes -- so a changed window is caught even when its grid is not.
    """
    import hashlib
    import inspect as _inspect

    if v is None or isinstance(v, (bool, int, float, str)):
        return repr(v)
    if _inspect.isclass(v) or _inspect.isfunction(v):
        return f"{v.__module__}.{v.__qualname__}"
    if isinstance(v, (tuple, list)):
        return "(" + ", ".join(describe_value(x) for x in v) + ")"
    if isinstance(v, dict):
        return "{" + ", ".join(f"{k!r}: {describe_value(v[k])}"
                               for k in sorted(v, key=str)) + "}"
    arr = v if isinstance(v, np.ndarray) else getattr(v, "value", None)
    if arr is not None:
        try:
            a = np.ascontiguousarray(np.asarray(arr, dtype=np.float64))
            digest = hashlib.sha1(a.tobytes()).hexdigest()[:16]
            kind = "" if isinstance(v, np.ndarray) else f"{type(v).__name__} "
            return f"{kind}array{a.shape} sha1:{digest}"
        except Exception:
            pass
    return f"<{type(v).__module__}.{type(v).__name__}>"


def resolved_call(func, kwargs: Dict, exclude=()) -> Dict[str, str]:
    """Every argument `func` will actually see for this call, defaults included.

    The regression harness used to describe its configuration in a hand-written
    sentence, which nothing checked against the build: a changed default would
    have left the sentence -- and `compare`'s check, which compared two
    copies of it -- unchanged. Binding the call against the
    real signature and applying its defaults records what the code resolved,
    including every default the caller never wrote down, which is exactly how
    the harnesses came to pin the unwindowed cell.

    `exclude` drops the per-sample arguments (N_tracers, the cosmology), which
    vary along the grid by design and do not define the build.
    """
    import inspect as _inspect

    bound = _inspect.signature(func).bind_partial(**kwargs)
    bound.apply_defaults()
    return {k: describe_value(v) for k, v in bound.arguments.items()
            if k not in set(exclude)}


def regression_provenance(description: str, repo_dir: Optional[str] = None) -> Dict[str, str]:
    """Everything needed to say WHAT a regression dump is a baseline OF.

    Without it a dump records its configuration nowhere: the `.log` beside it
    is captured stdout, and the only identification is whatever the person
    typed into the filename (`main_56cd920` names a commit, `post_areafix`
    names nothing). A baseline in the wrong cell (e.g. unwindowed) would then
    carry nothing saying so.

    `description` is a human-readable label for the dump. It is NOT the record
    of what was built -- that is `build_args`, which the harness takes from the
    builder itself (`resolved_call`); a sentence typed into the harness is a
    second copy of the configuration that nothing checks.
    """
    prov = {"description": str(description),
            "created": _dt.datetime.now().isoformat(timespec="seconds")}
    prov.update(git_provenance(repo_dir))
    prov.update(pinned_dependency_provenance())
    return prov



# ---------------------------------------------------------------------------
# Regression-dump provenance, shared by bao/ and shapefit/ regress_sigmas.py
# ---------------------------------------------------------------------------
_REGRESS_PROV = "provenance/"


def record_build_args(out: Dict, tracer: str, arm: str, rows) -> None:
    """Store one tracer's `build_args` in a regression dump.

    `rows` holds the `build_args` of every grid row. They must be identical --
    the grid varies only the sample -- and a row that differed would mean the
    harness is not dumping one configuration at all, so this refuses rather
    than recording the first.
    """
    rows = list(rows)
    for r in rows[1:]:
        if r != rows[0]:
            diff = sorted(k for k in rows[0] if r.get(k) != rows[0][k])
            raise RuntimeError(f"{tracer}: the build arguments vary across the "
                               f"grid ({diff}); refusing to record them")
    for k, v in rows[0].items():
        out[f"{_REGRESS_PROV}build_args/{tracer}/{arm}/{k}"] = np.array(v)


def report_provenance(a, b) -> bool:
    """Print what the two dumps ARE, and say whether they are comparable.

    Provenance is expected to differ -- a baseline and a check are taken at
    different commits -- so it is reported, never diffed. `build_args` is the
    exception: two dumps built with different arguments are forecasts of
    different objects, not a regression result, and saying so beats printing a
    thousand differing arrays.
    """
    keys = sorted({k[len(_REGRESS_PROV):] for k in list(a.files) + list(b.files)
                   if k.startswith(_REGRESS_PROV)})
    # Every argument the builder resolved (`build_args/<tracer>/<arm>/<arg>`):
    # too many to print, and the fields that DEFINE what was dumped. Reported by
    # difference, and decisive.
    arg_keys = [k for k in keys if k.startswith("build_args/")]
    keys = [k for k in keys if not k.startswith("build_args/")]
    if not keys and not arg_keys:
        print("PROVENANCE: neither dump records any -- written before the "
              "harness recorded what it dumped. "
              "Its configuration is whatever the code did then, which for a "
              "pre-fix dump is the UNWINDOWED forecast.\n")
        return True

    def _get(z, k):
        key = _REGRESS_PROV + k
        return str(z[key]) if key in z.files else "-"

    print("PROVENANCE")
    width = max((len(k) for k in keys), default=0)
    for k in keys:
        va, vb = _get(a, k), _get(b, k)
        mark = "  " if va == vb else " *"
        print(f" {mark} {k:{width}s}  A: {va}\n     {'':{width}s}  B: {vb}"
              if va != vb else f" {mark} {k:{width}s}  {va}")
    if arg_keys:
        has_a = any(_REGRESS_PROV + k in a.files for k in arg_keys)
        has_b = any(_REGRESS_PROV + k in b.files for k in arg_keys)
        if not (has_a and has_b):
            side = "A" if not has_a else "B"
            print(f"\n⚠ dump {side} records no build_args, so there is nothing "
                  "to check its configuration against. Regenerate it; a "
                  "baseline that cannot say what it was built with cannot "
                  "anchor a regression.")
            return False
        diff = [k for k in arg_keys if _get(a, k) != _get(b, k)]
        print(f"\nBUILD ARGS: {len(arg_keys) - len(diff)} of {len(arg_keys)} "
              "identical")
        for k in diff:
            print(f"  * {k}\n      A: {_get(a, k)}\n      B: {_get(b, k)}")
        if diff:
            print("\n⚠ DIFFERENT BUILD ARGUMENTS: an array-by-array comparison "
                  "would measure the configuration change, not a regression.")
            return False
    if "true" in (_get(a, "git_dirty"), _get(b, "git_dirty")):
        print("\n⚠ a dump was taken on a DIRTY tree: it corresponds to no "
              "commit and cannot be reproduced from git.")
    print()
    return True


BASELINE = "baseline"


def resolve_regress_dump(arg: str, dumps_dir) -> str:
    """The dump `compare` should load for `arg`: a path, or the word `baseline`.

    Nothing else records which baseline is current: dumps are gitignored, and a
    note naming a file goes stale the next time the baseline is
    regenerated. So the
    current baseline is derived from what each dump says about itself -- the
    `baseline_*.npz` in `dumps_dir` with the newest `provenance/created`, among
    those taken on main from a clean tree, the only ones whose commit is
    permanent and reproducible. Dumps too old to record
    provenance cannot anchor a comparison anyway. The choice is printed, so a
    run always says which file it compared against. To retire a baseline, rename
    it out of `baseline_*`.
    """
    if arg != BASELINE:
        return arg
    found, skipped = [], []
    for p in sorted(Path(dumps_dir).glob("baseline_*.npz")):
        with np.load(p) as z:
            prov = {k[len(_REGRESS_PROV):]: str(z[k]) for k in z.files
                    if k.startswith(_REGRESS_PROV) and "/" not in k[len(_REGRESS_PROV):]}
        if "created" not in prov:
            skipped.append(f"{p.name} (no provenance)")
        elif prov.get("git_branch") != "main" or prov.get("git_dirty") != "false":
            skipped.append(f"{p.name} (branch {prov.get('git_branch')}, "
                           f"dirty {prov.get('git_dirty')})")
        else:
            found.append((prov["created"], p, prov.get("git_commit", "?")))
    if not found:
        raise SystemExit(f"no baseline in {dumps_dir}: no baseline_*.npz there was "
                         f"taken on main from a clean tree"
                         + (f"; skipped {', '.join(skipped)}" if skipped else ""))
    created, path, commit = max(found)
    print(f"baseline = {path.name}  (created {created}, main @ {commit[:7]}; "
          f"newest of {len(found)})")
    return str(path)


def mlflow_tracking_uri(analysis: str) -> str:
    """``file:`` URI of the per-analysis MLflow store."""
    return f"file:{mlflow_tracking_dir(analysis)}"


def logs_dir(analysis: str) -> str:
    """Filesystem path of the per-analysis log directory, created on demand.

    Sibling of training_data/, models/ and mlruns/ under
    data_root(analysis). Exists so generation drivers write their logs
    somewhere discoverable instead of wherever the caller happened to
    redirect -- a run whose log lands in a scratch dir is a run nobody can
    audit later.
    """
    d = str(data_root(analysis) / "logs")
    os.makedirs(d, exist_ok=True)
    return d


def chains_dir(analysis: str) -> Path:
    """Directory holding raw MCMC chains and their in-flight checkpoints.

    Sibling of training_data/, models/, mlruns/ and logs/ under
    data_root(analysis), for the same reason as `logs_dir`: chains are RUN
    OUTPUT, not source. They previously landed in `bao/chains_fourier/` inside
    the working tree, where a single sweep's checkpoints reached 106 MB (headed
    for ~400 MB) and `.gitignore`'s `bao/*.npz` did not cover them, since that
    pattern matches only the top level -- so they showed up as untracked
    content in a PUBLIC repo.
    """
    d = data_root(analysis) / "chains"
    d.mkdir(parents=True, exist_ok=True)
    return d


def regress_dumps_dir(analysis: str) -> Path:
    """Directory holding `regress_sigmas.py` baselines, created on demand.

    Sibling of logs/ and chains/ under data_root(analysis). It sits in scratch,
    not beside the script, so every checkout and worktree on a machine resolves
    `compare baseline` to the same files. Dumps are only comparable within one
    machine anyway (XLA's reductions depend on the thread count).
    """
    d = data_root(analysis) / "regress_dumps"
    d.mkdir(parents=True, exist_ok=True)
    return d


def thecov_kernels_dir(analysis: str = "shapefit") -> Path:
    """Directory holding the cached thecov survey-window kernels.

    Sibling of training_data/, models/, mlruns/ and logs/ under
    data_root(analysis), so the kernels live in the analysis tree rather than
    beside the code that computes them.

    These are a REAL data dependency, not a cache: ~1.4 GB for the six
    production sets, and regenerating them is ~7h of Perlmutter wall clock
    across six parallel jobs. NERSC's $SCRATCH is purged on a
    rolling window, so the copies under this path are the only ones.
    """
    return data_root(analysis) / "thecov_kernels"


def thecov_kernel_path(tracer_bin: str, n_factor: float = 1.0,
                       kernel_kmin: float = 0.01,
                       analysis: str = "shapefit",
                       kmax: float = 0.2,
                       omega_m: float | None = None,
                       w0: float | None = None,
                       wa: float | None = None,
                       omega_k: float | None = None,
                       placement: str | None = None,
                       data_release: str = "dr1") -> Path:
    """Path of one cached kernel set.

    DR1's kernels sit at the top of the folder, any other release's in a subfolder of
    its own: the filename does not carry the release.

    The kernel-grid kmin is IN THE FILENAME and is correctness-critical, not
    decoration. thecov miscounts the first bin of its own k enumeration, so
    kernels built on the fit range's own kmin are wrong in a bin that is inside
    the fit -- ~1.9x low in the covariance and 12% in sigma(m), while passing
    every structural check. Encoding the grid keeps corrected
    and old sets from colliding, and stops a re-run resuming off the wrong one.

    `n_factor` is formatted the way the joblist writes it (1.0, not 1), so the
    names round-trip between the SLURM script and here.

    `kmax` joins it for exactly the same reason. `validate_kernel_grid` requires
    an EXACT kmax match, and shapefit fits to 0.2 while the BAO Fourier path fits
    to 0.30 (`core.py`'s `kmax_cov` default), so the two analyses need different
    kernels for the same tracer at the same n and kmin. Without kmax in the name
    they collide on one path, and the staleness guard in
    `scripts/nersc_thecov_kernels.sh` responds to a grid mismatch by RECOMPUTING
    -- i.e. a BAO run would silently overwrite shapefit's production set.

    Legacy files predate this and carry no kmax. They were all built on
    shapefit's 0.2 grid, so a kmax=0.2 request falls back to the old name when
    the new one is absent; nothing on disk has to move, and a wrong fallback
    still fails loudly, because `validate_kernel_grid` checks the grid recorded
    on the geometry itself rather than trusting the filename.
    """
    d = thecov_kernels_dir(analysis)
    if data_release != "dr1":
        d = d / data_release
    # ROUND before formatting. `n_factor` usually arrives as N_tracers / N_dr1,
    # and that division does not round-trip in binary: BGS's design low of 0.45
    # comes back as 0.44999999999999996, whose `!s` is that whole string, so the
    # lookup asked for `kernels_BGS_n0.44999999999999996_...` and a COMPLETE
    # kernel on disk was invisible. It failed as a plain FileNotFoundError, which
    # reads like a kernel that was never built.
    #
    # Six decimals is far finer than any design point (the joblists write 0.35,
    # 0.45, 1.35, 1.5, 1.6) and coarser than the float noise, and `!s` on the
    # rounded value still renders 1.0 as "1.0" and 0.45 as "0.45", so every
    # existing filename resolves unchanged.
    n_factor = round(float(n_factor), 6)
    stem = f"kernels_{tracer_bin}_n{float(n_factor)!s}_kmin{kernel_kmin:g}"
    # Off-fiducial kernels get their own suffix and NEVER fall back to a
    # fiducial file: a silent fallback would score the frozen-kernel
    # approximation against itself and report zero error. Fiducial requests keep
    # the existing names exactly, so nothing on disk moves -- and in particular
    # the multi-N sweep, which is the only per-density validation set there is.
    # w0/wa (CPL) add their own suffix, and only when given: a flat-LCDM
    # `omega_m` request keeps its name, and so its file. The two are built with
    # different Omega_m conventions (see `thecov_kernels._kernel_cosmology`), so
    # `omega_m=0.2` and `omega_m=0.2, w0=-1, wa=0` are different files on
    # purpose rather than aliases.
    # omega_k (curved) adds its own suffix with the radius the randoms were
    # placed at, chi or D_M (`thecov_kernels._kernel_cosmology`): a curved
    # survey has no exact placement in a Euclidean box, so each is one side of
    # a bracket rather than the kernel.
    if omega_k is not None or placement is not None:
        if omega_m is None or omega_k is None or placement not in ("chi", "dm") \
                or w0 is not None or wa is not None:
            raise ValueError("curved kernels need omega_m, omega_k and placement "
                             f"'chi' or 'dm', without w0/wa; got omega_m={omega_m}, "
                             f"omega_k={omega_k}, placement={placement!r}, w0={w0}, wa={wa}")
        return d / (f"{stem}_kmax{float(kmax):g}_om{float(omega_m):.4f}"
                    f"_ok{float(omega_k):+.4f}_{placement}.npz")
    if w0 is not None or wa is not None:
        if omega_m is None or w0 is None or wa is None:
            raise ValueError("w0wa kernels need omega_m, w0 and wa together; "
                             f"got omega_m={omega_m}, w0={w0}, wa={wa}")
        return d / (f"{stem}_kmax{float(kmax):g}_om{float(omega_m):.4f}"
                    f"_w0{float(w0):.4f}_wa{float(wa):.4f}.npz")
    if omega_m is not None:
        return d / f"{stem}_kmax{float(kmax):g}_om{float(omega_m):.4f}.npz"
    canonical = d / f"{stem}_kmax{float(kmax):g}.npz"
    if canonical.exists():
        return canonical
    legacy = d / f"{stem}.npz"
    if legacy.exists() and float(kmax) == 0.2:
        return legacy
    return canonical


def get_default_save_path(analysis: str = "shapefit", quantity: str = "mean",
                          cosmo_model: str | None = None,
                          data_release: str | None = None) -> str:
    # {analysis}/training_data/[{data_release}/][{cosmo_model}/]{quantity}
    # The analysis segment is the TOP level under data_root() so that each
    # pipeline owns its own training_data/, models/ and logs/ subtree. It must
    # stay above the quantity: 'covar' is a valid quantity for both bao (the
    # Fourier Fisher backend) and shapefit, so an analysis-last layout collides.
    parts = [str(data_root(analysis)), "training_data"]
    if data_release is not None:
        parts.append(data_release)
    if cosmo_model is not None:
        parts.append(cosmo_model)
    parts.append(quantity)
    return os.path.join(*parts)


def deploy_checkpoint_path(
    data_path: str,
    analysis: str,
    tracer_bin: str | None,
) -> str | None:
    """Deploy path for a per-tracer .pt mirroring training_data under models/.

    ``bao/training_data/dr1/base/config/v2`` + ``LRG1`` →
    ``bao/models/dr1/base/config/v2/LRG1.pt`` (under
    data_root()). The analysis segment is kept in the
    deploy path — dropping it made bao and shapefit collide whenever they shared
    a quantity name ('covar' is valid for both). Returns None if ``tracer_bin``
    is unset or ``data_path`` is not under ``{analysis}/training_data/``.
    """
    if not tracer_bin:
        return None
    marker = os.path.join(analysis, "training_data") + os.sep
    norm = os.path.normpath(data_path)
    idx = norm.find(marker)
    if idx < 0:
        return None
    rel = norm[idx + len(marker):]
    deploy_dir = os.path.join(str(data_root(analysis)), "models", rel)
    return os.path.join(deploy_dir, f"{tracer_bin}.pt")


def compare_losses(
        run_ids: list,
        labels: list | None = None,
        log_scale: bool = True,
        y_lim: tuple | None = None,
        per_step: bool = False,
        analysis: str = "bao",
        ) -> None:
    """Compare train/test loss curves across multiple MLflow runs.

    Args:
        run_ids: List of MLflow run IDs to compare.
        labels: Optional display labels for each run. Defaults to run IDs.
        log_scale: Use log scale for y-axis.
        y_lim: Tuple of (min, max) y-axis limits.
        per_step: If True, plot per-batch losses instead of epoch-averaged.
        analysis: Which per-analysis MLflow store the run IDs live in. Stores
            are separate, so all run_ids must come from the same analysis.
    """
    import mlflow
    from mlflow.tracking import MlflowClient

    mlflow.set_tracking_uri(mlflow_tracking_uri(analysis))
    client = MlflowClient()

    if labels is None:
        labels = run_ids

    if per_step:
        train_metric, test_metric = "batch_train_loss", "batch_test_loss"
        x_label = "Step"
    else:
        train_metric, test_metric = "epoch_train_loss", "epoch_test_loss"
        x_label = "Epoch"

    fig, (ax_train, ax_test) = plt.subplots(1, 2, figsize=(10, 4), sharey=True)

    for run_id, label in zip(run_ids, labels):
        train_hist = client.get_metric_history(run_id, train_metric)
        test_hist = client.get_metric_history(run_id, test_metric)

        color = None

        if train_hist:
            steps, vals = zip(
                *[(m.step, m.value) for m in train_hist if np.isfinite(m.value)]
            )
            line = ax_train.plot(
                steps,
                vals,
                label=label,
                alpha=0.8,
            )[0]
            color = line.get_color()

        if test_hist:
            steps, vals = zip(
                *[(m.step, m.value) for m in test_hist if np.isfinite(m.value)]
            )
            ax_test.plot(
                steps,
                vals,
                label=label,
                alpha=0.8,
                color=color,
            )

    ax_train.set_xlabel(x_label)
    ax_test.set_xlabel(x_label)
    ax_train.set_ylabel("MSE Loss")
    ax_train.set_title("Train")
    ax_test.set_title("Test")
    if log_scale:
        ax_train.set_yscale("log")
    if y_lim:
        ax_train.set_ylim(y_lim)
    ax_train.legend()
    ax_test.legend()

    fig.tight_layout()
    plt.show()


# Minimum σ(D/rd) applied at decode time for sigma_* emulator outputs.
DEFAULT_SIGMA_FLOOR = 1e-4
_RHO_CLIP = 1.0 - 1e-6
# Denominator floor for relative error, so a true sigma of 0 cannot divide by zero.
_SEVERITY_TINY = 1e-12


def _symlog_transform_np(y: np.ndarray, linthresh: np.ndarray) -> np.ndarray:
    return np.sign(y) * np.log1p(np.abs(y) / linthresh)


def transform_emulator_targets_forward(
    y: np.ndarray,
    target_names: List[str],
    *,
    log_normalize: bool = False,
    y_linthresh: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Map physical emulator targets to training space (before z-score).

    ``y_linthresh`` (the symlog scale) is derived from ``y`` when None, and returned
    so the caller can reuse it. Pass the TRAIN split's value when transforming any
    other split: linthresh is ``min|nonzero|``, an extreme order statistic that
    differs between splits, so re-deriving it per split puts each split on its own
    scale -- the model then predicts in train-space while the target sits in
    test-space, adding a spurious ~ln(lt_other/lt_train) offset to every large
    target. The inverse (``transform_emulator_targets_inverse``) already takes
    linthresh as an argument for the same reason.
    """
    y = np.array(y, dtype=np.float64, copy=True)
    if log_normalize and y_linthresh is None:
        y_linthresh = np.empty((1, y.shape[1]), dtype=np.float64)
        for col, name in enumerate(target_names):
            if not name.startswith("sigma_"):
                y_linthresh[0, col] = 1.0
                continue
            abs_nz = np.abs(y[:, col][y[:, col] != 0])
            y_linthresh[0, col] = float(np.min(abs_nz)) if len(abs_nz) > 0 else 1e-8
    elif not log_normalize:
        y_linthresh = None
    else:
        y_linthresh = np.asarray(y_linthresh, dtype=np.float64).reshape(1, -1)

    for col, name in enumerate(target_names):
        if name.startswith("sigma_"):
            if log_normalize and y_linthresh is not None:
                y[:, col] = _symlog_transform_np(y[:, col, None], y_linthresh[:, col, None])[:, 0]
        elif name.startswith("rho_"):
            y[:, col] = np.arctanh(np.clip(y[:, col], -_RHO_CLIP, _RHO_CLIP))
    return y.astype(np.float32), y_linthresh.astype(np.float32) if y_linthresh is not None else None


def emulator_per_target_error(
    y_pred: np.ndarray, y_true: np.ndarray, target_names: List[str]
) -> np.ndarray:
    """Per-sample, per-target error on the scale each target is meaningful on.

    ``sigma_*`` targets get a RELATIVE error ``|Δ|/|true|``; everything else
    (``rho_*``, a correlation coefficient) gets an ABSOLUTE error, because a
    relative error is ill-defined for a quantity that legitimately passes
    through zero and is bounded in (-1, 1).

    Returns an ``(N, T)`` array in the same column order as ``target_names``.

    This is the emulator's one definition of "physical error". It exists here,
    rather than inside a single consumer, because three places need it and had
    each grown their own copy: ``eval.py`` (corner-plot severity),
    ``train.py`` (checkpoint selection), and the ``autoresearch`` sandbox
    (architecture comparison, which program.md requires be decided in physical
    units). Score decoded, physical-unit predictions with it -- not
    standardized or symlog-space ones.
    """
    y_pred = np.asarray(y_pred)
    y_true = np.asarray(y_true)
    if y_pred.shape != y_true.shape:
        raise ValueError(f"shape mismatch: y_pred {y_pred.shape} vs y_true {y_true.shape}")
    if y_pred.shape[-1] != len(target_names):
        raise ValueError(
            f"{y_pred.shape[-1]} columns but {len(target_names)} target names"
        )
    diff = np.abs(y_pred - y_true)
    out = np.empty_like(diff, dtype=np.float64)
    for col, name in enumerate(target_names):
        if name.startswith("sigma_"):
            out[:, col] = diff[:, col] / np.maximum(np.abs(y_true[:, col]), _SEVERITY_TINY)
        else:
            out[:, col] = diff[:, col]
    return out


def emulator_severity(
    y_pred: np.ndarray, y_true: np.ndarray, target_names: List[str]
) -> np.ndarray:
    """Per-sample worst-target error: ``emulator_per_target_error(...).max(axis=1)``."""
    return emulator_per_target_error(y_pred, y_true, target_names).max(axis=1)


def _sigma_core(name: str) -> str:
    """`sigma_DH_over_rd` -> `DH`, `sigma_f_sigmar` -> `f_sigmar`: the part a rho name pairs."""
    core = name[len("sigma_"):]
    return core[:-len("_over_rd")] if core.endswith("_over_rd") else core


def covariance_layout(target_names: List[str]):
    """Where a target vector keeps its covariance: ``(sigma_cols, rho_cols)``.

    ``rho_cols`` lists ``(col, a, b)`` with ``a < b`` indexing ``sigma_cols``.
    The rho targets must be the full upper triangle of the sigma targets, in
    row-major order and named after them (`rho_DH_DM` pairs `sigma_DH_over_rd`
    with `sigma_DM_over_rd`; `rho_qiso_f_sigmar` pairs `sigma_qiso` with
    `sigma_f_sigmar`). A single sigma with no rho is a 1x1 covariance (BAO's
    `sigma_DV_over_rd` tracers).

    Returns ``None`` when the targets are not a covariance: no sigma at all (mean
    emulators, the legacy `cov_*` contract), or several sigmas with no rho (the
    three-sigma BAO DH/DM/DV layout). Raises ``ValueError`` when rho targets are present
    but do not match the sigmas, since the matrix built from them would be wrong.
    """
    sigma_cols = [j for j, t in enumerate(target_names) if t.startswith("sigma_")]
    rho_cols = [j for j, t in enumerate(target_names) if t.startswith("rho_")]
    n = len(sigma_cols)
    if n == 0 or (n > 1 and not rho_cols):
        return None
    cores = [_sigma_core(target_names[j]) for j in sigma_cols]
    pairs = [(a, b) for a in range(n) for b in range(a + 1, n)]
    expected = [f"rho_{cores[a]}_{cores[b]}" for a, b in pairs]
    got = [target_names[j] for j in rho_cols]
    if got != expected:
        raise ValueError(
            f"rho targets {got} are not the upper triangle of the sigma targets "
            f"{[target_names[j] for j in sigma_cols]} (expected {expected})")
    return sigma_cols, [(j, a, b) for j, (a, b) in zip(rho_cols, pairs)]


def _covariances(y: np.ndarray, layout) -> np.ndarray:
    """``(N, n, n)`` covariance matrices diag(sigma) R(rho) diag(sigma)."""
    sigma_cols, rho_cols = layout
    s = np.asarray(y[:, sigma_cols], dtype=np.float64)
    R = np.repeat(np.eye(len(sigma_cols))[None], len(y), axis=0)
    for col, a, b in rho_cols:
        R[:, a, b] = R[:, b, a] = y[:, col]
    return s[:, :, None] * R * s[:, None, :]


def emulator_covariance_error(
    y_pred: np.ndarray, y_true: np.ndarray, target_names: List[str]
) -> np.ndarray:
    """Per-sample error in the predicted covariance, as a log10 sigma ratio.

    The eigenvalues lambda_i of ``C_true^-1 C_pred`` are the predicted-to-true
    variance ratios along the principal axes of the error ellipse, so the score
    is ``mean_i |log10 lambda_i| / 2``: the same units as the sigma-only score
    score, which it equals per row when the predicted rho are exact and zero. It
    counts rho at the weight the covariance gives it -- little where |rho| is
    small and the sigmas differ, a lot where the true correlation matrix is near
    singular -- and is invariant to the units of the targets.

    Returns ``(N,)``: ``inf`` where the predicted matrix is not positive definite
    (it cannot be used as a covariance at all), ``nan`` where the TRUE one is not
    (no reference to score against). Raises ``ValueError`` if the targets are not
    a covariance (see ``covariance_layout``).
    """
    layout = covariance_layout(target_names)
    if layout is None:
        raise ValueError(f"targets {list(target_names)} are not a sigma/rho covariance")
    C_pred = _covariances(np.asarray(y_pred), layout)
    C_true = _covariances(np.asarray(y_true), layout)
    out = np.full(len(C_true), np.nan)
    finite = lambda C: np.isfinite(C).all(axis=(1, 2))
    true_pd = finite(C_true)
    true_pd[true_pd] = np.linalg.eigvalsh(C_true[true_pd])[:, 0] > 0
    out[true_pd & ~finite(C_pred)] = np.inf
    rows = true_pd & finite(C_pred)
    if not rows.any():
        return out
    L_inv = np.linalg.inv(np.linalg.cholesky(C_true[rows]))
    # Congruent to C_pred, so a non-positive lambda means C_pred is not PD.
    lam = np.linalg.eigvalsh(L_inv @ C_pred[rows] @ np.swapaxes(L_inv, 1, 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        score = np.mean(np.abs(np.log10(lam)), axis=1) / 2
    score[~(lam[:, 0] > 0)] = np.inf
    out[rows] = score
    return out


# Region of interest for emulator error, per analysis, in each analysis's OWN
# sampled inputs. bao samples Om directly; shapefit samples the full-shape basis
# (omega_cdm, omega_b, h, ...) and is judged there rather than on a derived Om --
# the box is bedcosmo's plot ranges for its two wide parameters
# (experiments/num_tracers/prior_args_fs.yaml). ~250-275 of ~4000 v4 test rows.
DEFAULT_BANDS = {
    "bao": ["Om:0.25,0.45"],
    "shapefit": ["omega_cdm:0.1,0.2", "h:0.6,0.8"],
}


def parse_band(specs) -> list:
    """`["Om:0.25,0.45"]` -> `[("Om", 0.25, 0.45)]`. A row is in the band when it
    is inside EVERY range. `None`, `[]` or `["none"]` mean no band."""
    if specs is None:
        return []
    if isinstance(specs, str):
        specs = [specs]
    out = []
    for spec in specs:
        if spec.lower() == "none":
            return []
        name, sep, rng = spec.partition(":")
        try:
            lo, hi = (float(v) for v in rng.split(","))
        except ValueError:
            sep = ""
        if not sep or not name:
            raise ValueError(f"band {spec!r}: expected PARAM:LO,HI, e.g. Om:0.25,0.45")
        out.append((name, lo, hi))
    return out


def band_mask(x: np.ndarray, param_names, band) -> Optional[np.ndarray]:
    """Rows of `x` inside every range of `band` (from `parse_band`); None for no
    band. A band naming an input that is not there RAISES: the previous
    behaviour, reporting the full box as if it were the band, silently dropped
    shapefit's band statistics for its whole v4 campaign."""
    if not band:
        return None
    names = [str(p) for p in param_names]
    missing = [b[0] for b in band if b[0] not in names]
    if missing:
        raise ValueError(f"band parameter(s) {missing} are not inputs here; have {names}")
    m = np.ones(len(x), dtype=bool)
    for name, lo, hi in band:
        col = np.asarray(x)[:, names.index(name)]
        m &= (col >= lo) & (col < hi)
    return m


def band_label(band) -> str:
    """`omega_cdm 0.1-0.2, h 0.6-0.8`, for printing and MLflow params."""
    return ", ".join(f"{n} {lo:g}-{hi:g}" for n, lo, hi in band) if band else "none"


def emulator_error_summary(
    y_pred: np.ndarray, y_true: np.ndarray, target_names: List[str]
) -> Dict[str, Dict[str, float]]:
    """Per-target p50/p90/max of ``emulator_per_target_error``, over samples.

    Returns ``{target_name: {"p50": ..., "p90": ..., "max": ..., "n": ...}}``.

    To restrict to a subset, slice the inputs before calling -- the usual subset
    being a cosmology band, e.g. ``y_pred[band], y_true[band]`` for the
    DESI-relevant Om range, since these emulators are trained over priors far
    wider than the region anyone forecasts in and the wide-box tail dominates any
    unrestricted statistic. ``n`` reports how many rows were summarised, so a
    band that selected too few to make a meaningful p90 is visible rather than
    silent.

    The percentiles are deliberately fixed. An earlier draft made them a
    parameter, which produced keys like "p95" that every existing caller then
    raised KeyError on -- configurability that could only break things.
    """
    per = emulator_per_target_error(y_pred, y_true, target_names)
    out: Dict[str, Dict[str, float]] = {}
    for col, name in enumerate(target_names):
        vals = per[:, col]
        stats: Dict[str, float] = {"n": int(vals.size)}
        if vals.size:
            stats["p50"] = float(np.percentile(vals, 50.0))
            stats["p90"] = float(np.percentile(vals, 90.0))
            stats["max"] = float(vals.max())
        out[name] = stats
    return out


def transform_emulator_targets_inverse(
    y: np.ndarray,
    target_names: List[str],
    *,
    log_normalize: bool = False,
    y_linthresh: np.ndarray | None = None,
    sigma_floor: float | None = DEFAULT_SIGMA_FLOOR,
    sigma_ceiling: float | None = None,
) -> np.ndarray:
    """Map denormalized training-space targets back to physical units.

    sigma bounds are two optional clamps, each disabled by passing ``None``:
    ``sigma_floor`` clamps from below (default ``DEFAULT_SIGMA_FLOOR``);
    ``sigma_ceiling`` clamps from above and maps inf/nan -> ceiling (default
    ``None`` = off, so training/eval see the raw, possibly overflowing tail). A
    covariance consumer that needs finite, well-conditioned blocks passes a
    finite ceiling to encode "no information" instead of +inf (see
    ``cov_block_from_marginals``). rho is always pulled strictly inside (-1, 1)
    via ``_RHO_CLIP`` -- mirroring the forward transform's arctanh clip -- so the
    decode never returns a saturated +-1 that would make a 2x2 block singular.
    """
    import torch

    # -inf sigma (from a negative symlog pre-image) collapses to the floor, or
    # to 0 when the floor is disabled -- sigma is a standard deviation, never < 0.
    neg_fill = sigma_floor if sigma_floor is not None else 0.0

    if isinstance(y, torch.Tensor):
        cols = []
        for col, name in enumerate(target_names):
            c = y[..., col]
            if name.startswith("rho_"):
                c = torch.clamp(torch.tanh(c), min=-_RHO_CLIP, max=_RHO_CLIP)
            elif name.startswith("sigma_"):
                if log_normalize and y_linthresh is not None:
                    c = torch.sign(c) * y_linthresh[..., col] * torch.expm1(torch.abs(c))
                if sigma_ceiling is not None:
                    c = torch.nan_to_num(
                        c, nan=sigma_ceiling, posinf=sigma_ceiling, neginf=neg_fill
                    )
                if sigma_floor is not None or sigma_ceiling is not None:
                    c = torch.clamp(c, min=sigma_floor, max=sigma_ceiling)
            cols.append(c)
        return torch.stack(cols, dim=-1)

    out = np.array(y, dtype=np.float64, copy=True)
    for col, name in enumerate(target_names):
        if name.startswith("rho_"):
            out[..., col] = np.clip(np.tanh(out[..., col]), -_RHO_CLIP, _RHO_CLIP)
        elif name.startswith("sigma_"):
            if log_normalize and y_linthresh is not None:
                lt = y_linthresh[..., col]
                out[..., col] = np.sign(out[..., col]) * lt * np.expm1(np.abs(out[..., col]))
            if sigma_ceiling is not None:
                out[..., col] = np.nan_to_num(
                    out[..., col], nan=sigma_ceiling, posinf=sigma_ceiling, neginf=neg_fill
                )
            if sigma_floor is not None:
                out[..., col] = np.maximum(out[..., col], sigma_floor)
            if sigma_ceiling is not None:
                out[..., col] = np.minimum(out[..., col], sigma_ceiling)
    return out


def decode_and_unscale(
    y_norm,
    y_mu,
    y_sigma,
    target_names: List[str],
    *,
    log_normalize: bool = False,
    y_linthresh=None,
    sigma_floor: float | None = DEFAULT_SIGMA_FLOOR,
    sigma_ceiling: float | None = None,
    scale_expressions=(),
    x_raw=None,
    param_names=None,
):
    """Emulator outputs -> PHYSICAL targets, undoing any scale_data.py scaling.

    Use this, not ``decode_emulator_outputs``, anywhere the result is compared
    against ground truth or plotted in physical units.

    The sigma floor/ceiling are applied AFTER unscaling, so they keep their
    physical meaning: a floor of 1e-4 applied in scaled space would really be
    1e-4/hrdrag, i.e. a different (and per-row varying) threshold, which would
    make a scaled run's tail incomparable to an unscaled one's.
    """
    if not scale_expressions:
        return decode_emulator_outputs(
            y_norm, y_mu, y_sigma, target_names,
            log_normalize=log_normalize, y_linthresh=y_linthresh,
            sigma_floor=sigma_floor, sigma_ceiling=sigma_ceiling,
        )
    if x_raw is None or param_names is None:
        raise ValueError(
            "decode_and_unscale needs x_raw and param_names to invert "
            f"scale expressions {list(scale_expressions)}"
        )
    y = decode_emulator_outputs(
        y_norm, y_mu, y_sigma, target_names,
        log_normalize=log_normalize, y_linthresh=y_linthresh,
        sigma_floor=None, sigma_ceiling=None,
    )
    y = unscale_targets(y, scale_expressions, x_raw, param_names, target_names)

    # Clamp the sigma columns WITHOUT writing into y in place: an in-place
    # `y[..., col] = ...` on a tensor that carries gradients makes autograd refuse
    # the backward pass ("a variable needed for gradient computation has been
    # modified by an inplace operation"), which would break exactly the
    # gradient-based likelihood this path exists to serve. `where` over a column
    # mask is out-of-place and reads identically in numpy and torch.
    if sigma_floor is None and sigma_ceiling is None:
        return y
    xp = sys.modules.get("torch") if _is_tensor(y) else np
    is_sigma = [str(name).startswith("sigma_") for name in target_names]
    mask = (
        xp.tensor(is_sigma, device=y.device) if xp is not np else np.array(is_sigma)
    )
    if sigma_ceiling is not None:
        filled = xp.nan_to_num(
            y, nan=sigma_ceiling, posinf=sigma_ceiling, neginf=0.0
        )
        y = xp.where(mask, filled.clip(max=sigma_ceiling), y)
    if sigma_floor is not None:
        y = xp.where(mask, y.clip(min=sigma_floor), y)
    return y


def transform_emulator_inputs(x, param_names, log_inputs=()):
    """Raw inputs -> the feature space the net is standardized in.

    Each column named in ``log_inputs`` is replaced by its natural log; the rest
    pass through. ``N_tracers`` spans decades in wide-N datasets, and σ is close
    to a power law in it, so a log input keeps the low-N end from being squeezed
    into a sliver of the standardized range. Works on numpy arrays and torch
    tensors, and never writes into ``x``.
    """
    if not log_inputs:
        return x
    names = [str(p) for p in param_names]
    unknown = [p for p in log_inputs if p not in names]
    if unknown:
        raise ValueError(f"log_inputs {unknown} not in param_names {names}")
    cols = [names.index(p) for p in log_inputs]
    if _is_tensor(x):
        import torch

        mask = torch.zeros(x.shape[-1], dtype=torch.bool, device=x.device)
        mask[cols] = True
        # where() evaluates log on every column; feed 1 to the pass-through ones
        # so a negative Om or w0 cannot put a NaN into the gradient.
        return torch.where(mask, torch.log(torch.where(mask, x, torch.ones_like(x))), x)
    x = np.array(x, copy=True)
    vals = x[..., cols]
    if np.any(~(vals > 0)):
        raise ValueError(f"log_inputs {list(log_inputs)} need strictly positive values")
    x[..., cols] = np.log(vals)
    return x


def standardize_emulator_inputs(x_raw, ckpt):
    """Raw inputs -> the net's standardized inputs, as recorded in a checkpoint.

    Applies the checkpoint's ``log_inputs`` (absent on older checkpoints, which
    standardize every input linearly) and then its ``x_mu``/``x_sigma``.
    """
    x = transform_emulator_inputs(x_raw, ckpt["param_names"], ckpt.get("log_inputs") or ())
    mu, sigma = ckpt["x_mu"], ckpt["x_sigma"]
    if not _is_tensor(x):
        mu = mu.cpu().numpy() if _is_tensor(mu) else np.asarray(mu)
        sigma = sigma.cpu().numpy() if _is_tensor(sigma) else np.asarray(sigma)
        return ((x - mu) / sigma).astype(np.asarray(x_raw).dtype, copy=False)
    return (x - mu.to(x)) / sigma.to(x)


class EmulatorExtrapolationWarning(UserWarning):
    """`predict` was asked for inputs outside the box the checkpoint trained on."""


def _ckpt_array(v):
    return v.detach().cpu().numpy() if _is_tensor(v) else np.asarray(v)


def _emulator_input_rows(inputs, param_names):
    """``(rows, batch_shape)``: float32 ``(n, n_params)`` rows from a dict or array."""
    if isinstance(inputs, dict):
        missing = [p for p in param_names if p not in inputs]
        if missing:
            raise KeyError(
                f"inputs missing {missing}; the checkpoint takes {list(param_names)}")
        cols = np.broadcast_arrays(*[np.asarray(inputs[p], dtype=np.float32)
                                     for p in param_names])
        batch_shape = cols[0].shape
        rows = np.stack([c.reshape(-1) for c in cols], axis=-1)
        return rows, batch_shape
    x = _ckpt_array(inputs).astype(np.float32, copy=False)
    if x.ndim == 0 or x.shape[-1] != len(param_names):
        raise ValueError(
            f"inputs array has shape {x.shape}; its last axis must be the "
            f"{len(param_names)} params {list(param_names)}, in that order")
    batch_shape = x.shape[:-1]
    return x.reshape(-1, len(param_names)), batch_shape


def _as_checkpoint(ckpt, device="cpu") -> dict:
    """A checkpoint dict from a dict (as is) or a ``.pt`` path."""
    if isinstance(ckpt, dict):
        return ckpt
    return torch.load(ckpt, map_location=device, weights_only=False)


def emulator_box(ckpt) -> Optional[Dict[str, Tuple[float, float]]]:
    """``{param: (low, high)}``: the raw-unit box a checkpoint's training inputs
    span (``x_train_min``/``x_train_max``), in ``param_names`` order; None on a
    checkpoint that does not record it. ``ckpt`` is a path or a loaded dict.
    """
    ckpt = _as_checkpoint(ckpt)
    lo, hi = ckpt.get("x_train_min"), ckpt.get("x_train_max")
    if lo is None or hi is None:
        return None
    lo, hi = _ckpt_array(lo).reshape(-1), _ckpt_array(hi).reshape(-1)
    return {str(p): (float(lo[j]), float(hi[j])) for j, p in enumerate(ckpt["param_names"])}


def _warn_outside_training_box(x_raw, ckpt):
    box = emulator_box(ckpt)
    if box is None:
        return
    outside = []
    for j, (p, (lo, hi)) in enumerate(box.items()):
        n_out = int(np.count_nonzero((x_raw[:, j] < lo) | (x_raw[:, j] > hi)))
        if n_out:
            outside.append(f"{p} ({n_out}/{len(x_raw)} rows outside "
                           f"[{lo:.6g}, {hi:.6g}])")
    if outside:
        warnings.warn(
            "emulator inputs outside the trained box, predictions there are "
            "extrapolated: " + "; ".join(outside),
            EmulatorExtrapolationWarning, stacklevel=3)


def predict(ckpt, inputs, *, device="cpu", model: Optional[nn.Module] = None,
            warn_outside_box: bool = True) -> Dict[str, np.ndarray]:
    """Physical emulator targets from a trained checkpoint, in one call.

    ckpt    path to a ``.pt`` checkpoint, or the dict ``torch.load`` returns for one.
    inputs  dict keyed by ``ckpt['param_names']`` (scalars or arrays that
            broadcast together; extra keys are ignored), or an array whose last
            axis is those params in that order.

    Returns ``{target_name: values}`` for every ``ckpt['target_names']``, each
    shaped like the inputs' broadcast (dict) or leading (array) shape, float64,
    in physical units: sigma in the units the forecast reports them, rho
    dimensionless. This is the full decode every consumer needs --
    ``load_model``, ``standardize_emulator_inputs`` (applies ``log_inputs``),
    forward under ``no_grad``, ``decode_and_unscale`` (inverts the target
    transforms and any ``scale_expressions``) -- so nothing in it can be skipped.

    ``model`` reuses a network already built from this checkpoint by
    ``load_model`` (and moved to ``device``) instead of building it again.

    Inputs are cast to float32, the precision the nets are trained in. Rows
    outside the checkpoint's training box (`emulator_box`) raise an
    ``EmulatorExtrapolationWarning`` (unless ``warn_outside_box=False``); they
    are predicted anyway, not clamped.
    """
    ckpt = _as_checkpoint(ckpt, device)
    param_names = list(ckpt["param_names"])
    target_names = list(ckpt["target_names"])
    x_raw, batch_shape = _emulator_input_rows(inputs, param_names)
    if warn_outside_box:
        _warn_outside_training_box(x_raw, ckpt)

    if model is None:
        model = load_model(ckpt).to(device)
    x_norm = standardize_emulator_inputs(x_raw, ckpt)
    with torch.no_grad():
        y_norm = model(torch.from_numpy(x_norm).to(device)).cpu().numpy()
    y_lin = ckpt.get("y_linthresh")
    y = decode_and_unscale(
        y_norm,
        _ckpt_array(ckpt["y_mu"]),
        _ckpt_array(ckpt["y_sigma"]),
        target_names,
        log_normalize=ckpt.get("log_normalize", False),
        y_linthresh=_ckpt_array(y_lin) if y_lin is not None else None,
        scale_expressions=ckpt.get("scale_expressions") or [],
        x_raw=x_raw,
        param_names=param_names,
    )
    y = np.asarray(y, dtype=np.float64)
    return {t: y[:, i].reshape(batch_shape) for i, t in enumerate(target_names)}


def sigma_dv_over_rd(s_dh, s_dm, rho, dh, dm, dv):
    """sigma(D_V/r_d) from the anisotropic (D_H/r_d, D_M/r_d) block.

    The AP combination D_V = (z D_M^2 D_H)^(1/3), linearised at the fiducial
    (dh, dm, dv), so d ln D_V = (1/3) d ln D_H + (2/3) d ln D_M:

        Var(ln D_V) = s_H^2/9 + 4 s_M^2/9 + 4 rho s_H s_M/9,   s_X = sigma_X / X.

    The same formula as `bao/fourier_space._cov_to_sigma_triplet`, written on
    the emulator's (sigma, sigma, rho) parametrisation instead of the 2x2
    covariance. Broadcasts over numpy arrays.
    """
    s_h = np.asarray(s_dh, dtype=np.float64) / np.asarray(dh, dtype=np.float64)
    s_m = np.asarray(s_dm, dtype=np.float64) / np.asarray(dm, dtype=np.float64)
    var = (s_h * s_h + 4.0 * s_m * s_m + 4.0 * np.asarray(rho, dtype=np.float64) * s_h * s_m) / 9.0
    out = np.asarray(dv, dtype=np.float64) * np.sqrt(np.maximum(var, 0.0))
    return float(out) if out.ndim == 0 else out


def desi_dr1_stat_sigmas(analysis: str, tracer_bin: str, fid: Dict[str, float]) -> Dict[str, float]:
    """DESI DR1's published stat-only sigma for one tracer, in emulator-target names.

    Each tree's `desi_reference` is the source; this only renames, so a plotting
    caller can reach it without importing either tree (plotting/README).

    bao: bao-recon stat-only sigma_q, converted to sigma(D/r_d) with OUR fiducial
        D/r_d -- `fid` carries `DH_over_rd_fid`, `DM_over_rd_fid`,
        `DV_over_rd_fid` from the forecast at DR1's N (`get_pipeline` returns
        them). Isotropic files (BGS, QSO) give one sigma_qiso, so their DH/DM
        entries are that dilation; only sigma_DV is the fitted quantity there.
    shapefit: DESI 2024 V Appendix A (ShapeFit-alone), via `sigma_targets`.
        sigma_qiso/qap are fractional and sigma_m absolute in both; DESI's
        f sigma_s8 error is a fraction of THEIR fiducial, so it is put back on
        OUR scale with `fid["f_sigmar_ref"]` (the f_sigmar our
        sigma_f_sigmar is an error on) -- the normalisation `compare_to_desi.py`
        uses.
    """
    if analysis == "bao":
        from tracer_forecast_emulator.bao import desi_reference as ref
        s = ref._recon_sigmas(tracer_bin, fid)
        return {
            "sigma_DH_over_rd": float(s["DH_over_rs"]),
            "sigma_DM_over_rd": float(s["DM_over_rs"]),
            "sigma_DV_over_rd": float(s["DV_over_rs"]),
            "rho_DH_DM": float(ref._recon_rho(tracer_bin)),
        }
    if analysis == "shapefit":
        from tracer_forecast_emulator.shapefit import desi_reference as ref
        t = dict(ref.sigma_targets(tracer_bin))
        t["sigma_f_sigmar"] = float(t.pop("sigma_f_sigmar_frac")) * float(fid["f_sigmar_ref"])
        return t
    raise ValueError(f"Unknown analysis: {analysis!r}")


def cov_block_from_marginals(s_DH, s_DM, rho):
    """2×2 (DH/rd, DM/rd) covariance from marginal σ and correlation (PSD if |ρ|≤1)."""
    import torch

    if isinstance(s_DH, torch.Tensor):
        c11 = s_DH * s_DH
        c22 = s_DM * s_DM
        c12 = rho * s_DH * s_DM
        return c11, c12, c22
    c11 = s_DH * s_DH
    c22 = s_DM * s_DM
    c12 = rho * s_DH * s_DM
    return c11, c12, c22


# --- training-data scaling: read the recipe, and divide it back out ---------
#
# scale_data.py can rewrite a dataset with y multiplied by a function of the
# inputs, to pull a known analytic dependence out of the targets before the net
# has to learn it. Everything downstream must then divide that factor back out,
# or it silently compares scaled predictions against physical ground truth.
# train.py records the expressions in the checkpoint; these helpers are the only
# place that knows how to undo them.


SCALE_INFO_FILENAME = "scale_info.json"


def _is_tensor(a) -> bool:
    """True for a torch tensor, without importing torch just to ask."""
    torch = sys.modules.get("torch")
    return torch is not None and torch.is_tensor(a)


def load_scale_expressions(data_path: str | None) -> List[str]:
    """Scale expressions recorded alongside a dataset; empty list if unscaled."""
    if not data_path:
        return []
    info_path = os.path.join(data_path, SCALE_INFO_FILENAME)
    if not os.path.exists(info_path):
        return []
    with open(info_path) as f:
        info = json.load(f)
    return [str(e) for e in info.get("scale_expressions", [])]


def load_sigma_cap(data_path: str | None) -> Optional[dict]:
    """The sigma cap ``scale_data.py --sigma-cap`` applied to a dataset, or None.

    A dict with ``value``, ``definition``, ``data_release`` and ``n_ref`` (the
    per-tracer reference counts), as recorded in ``scale_info.json``.
    """
    if not data_path:
        return None
    info_path = os.path.join(data_path, SCALE_INFO_FILENAME)
    if not os.path.exists(info_path):
        return None
    with open(info_path) as f:
        info = json.load(f)
    cap = info.get("sigma_cap")
    if cap is None:
        return None
    return {k: cap[k] for k in ("value", "definition", "data_release", "n_ref") if k in cap}


def scale_factors_for(
    scale_expressions,
    x_raw,
    param_names,
    target_names,
) -> Optional[np.ndarray]:
    """(n_rows, n_targets) factor that scale_data.py applied, or None if unscaled.

    ``x_raw`` must be the RAW (un-standardized) parameters, in ``param_names``
    order -- the expressions are functions of physical inputs.
    """
    if not scale_expressions:
        return None
    from tracer_forecast_emulator.scale_data import scale_factor_matrix

    return scale_factor_matrix(
        list(scale_expressions), x_raw, list(param_names), list(target_names),
    )


def unscale_targets(y, scale_expressions, x_raw, param_names, target_names):
    """Physical targets from scaled ones (inverse of scale_data.py). No-op if unscaled."""
    factor = scale_factors_for(scale_expressions, x_raw, param_names, target_names)
    if factor is None:
        return y
    if _is_tensor(y) or _is_tensor(factor):
        return y / factor
    return np.asarray(y, dtype=np.float64) / np.asarray(factor, dtype=np.float64)


def decode_emulator_outputs(
    y_norm,
    y_mu,
    y_sigma,
    target_names: List[str],
    *,
    log_normalize: bool = False,
    y_linthresh=None,
    sigma_floor: float | None = DEFAULT_SIGMA_FLOOR,
    sigma_ceiling: float | None = None,
):
    """Invert z-score and per-target transforms to physical emulator targets."""
    y = y_norm * y_sigma + y_mu
    return transform_emulator_targets_inverse(
        y,
        target_names,
        log_normalize=log_normalize,
        y_linthresh=y_linthresh,
        sigma_floor=sigma_floor,
        sigma_ceiling=sigma_ceiling,
    )
