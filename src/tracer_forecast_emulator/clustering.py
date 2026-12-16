"""Galaxy bias from the clustering strength a data release measured.

The covariance and the BAO signal depend on the height of the galaxy power
spectrum. That height is an observation: it belongs to the galaxies a survey
targets, and it does not change with how many of them get a fiber. So each bin's
is measured once (`data/<release>/clustering_amplitude.csv`, built by
`survey/make_clustering_amplitude.py`) and held fixed. At every sampled cosmology
`galaxy_bias` returns the b1 that gives the sampled matter field that height in
the coordinates it was measured in, DESI's fiducial ones. `N_tracers` enters the
shot noise, the FKP weights and reconstruction, never b1.

The height is the linear-theory monopole, Kaiser terms included, averaged over
`K_BAND` as a ratio to the reference monopole:

    < P0(k; b1, f, cosmology) / P0_ref(k) >_band = 1,
    P0(k) = int_0^1 dmu (b1 + f mu'^2)^2 P_lin(k') / (q'_par q'_per^2)

with (k', mu') the sampled field's wavevector behind the fiducial (k, mu). One
number cannot match the shape of P(k) as well, which moves with the cosmology, so
away from the fiducial b1 depends on the band chosen. The reference is constant
in redshift across a bin, so b1 follows growth there.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Dict, Tuple

import numpy as np

# h/Mpc in the fiducial frame, uniform in ln k. A choice, not a derived range: it
# covers the first three BAO wiggles and ends where the measurement's fit range
# does. BAO and ShapeFit share it, so a bin has one bias in both. At the fiducial
# cosmology b1 does not depend on it.
K_BAND = np.geomspace(0.06, 0.20, 48)

_x, _w = np.polynomial.legendre.leggauss(24)
_MU, _WMU = 0.5 * (_x + 1.0), 0.5 * _w          # over [0, 1]


@lru_cache(maxsize=None)
def _reference_table(data_release: str) -> Dict[str, Tuple[float, float]]:
    import pandas as pd
    from tracer_forecast_emulator.util import reference_table_path
    df = pd.read_csv(reference_table_path(data_release, "clustering_amplitude.csv"),
                     comment="#")
    return {str(r["tracer"]): (float(r["b1"]), float(r["z_ref"]))
            for _, r in df.iterrows()}


def reference_bias(tracer_bin: str, data_release: str = "dr1") -> Tuple[float, float]:
    """(b1, z_ref) measured for `tracer_bin`, at DESI's fiducial cosmology."""
    table = _reference_table(data_release)
    if tracer_bin not in table:
        raise KeyError(
            f"no measured clustering for {tracer_bin!r} in {data_release}'s "
            f"clustering_amplitude.csv (has {sorted(table)}). Measure it with "
            "survey/make_clustering_amplitude.py.")
    return table[tracer_bin]


def growth_rate(fo, z: float) -> float:
    """f(z) of CDM + baryons, as sigma8_theta / sigma8_delta."""
    return float(fo.sigma8_z(z, of="theta_cb")) / float(fo.sigma8_z(z, of="delta_cb"))


def monopole_moments(cosmo, z: float) -> np.ndarray:
    """(3, n_k) int_0^1 dmu mu'^(2n) P_lin(k') / (q'_par q'_per^2), n = 0, 1, 2, on
    `K_BAND`: the sampled field's monopole seen in fiducial coordinates is
    b1^2 m0 + 2 b1 f m1 + f^2 m2."""
    from tracer_forecast_emulator.bao import core
    qpar, qper = core.fiducial_frame_dilation(cosmo, z)
    kpar = K_BAND[:, None] * _MU / qpar
    kper = K_BAND[:, None] * np.sqrt(1.0 - _MU ** 2) / qper
    k = np.hypot(kpar, kper)
    mu2 = (kpar / k) ** 2
    p = core._linear_pk_1d(cosmo.get_fourier(), z)(k.ravel()).reshape(k.shape)
    p = p * _WMU / (qpar * qper ** 2)
    return np.array([(p * mu2 ** n).sum(axis=1) for n in range(3)])


def solve_bias(moments: np.ndarray, f: float, p0_ref: np.ndarray) -> float:
    """The positive b1 at which the monopole's band-averaged ratio to `p0_ref` is 1."""
    m0, m1, m2 = np.mean(np.asarray(moments) / p0_ref, axis=1)
    a, b, c = m0, f * m1, f * f * m2 - 1.0
    if not np.isfinite([a, b, c]).all() or c >= 0.0:
        raise ValueError(
            "no positive galaxy bias reproduces the measured clustering: the "
            f"velocity term alone gives {f * f * m2:.3g} of it")
    return float((-b + np.sqrt(b * b - a * c)) / a)


@lru_cache(maxsize=None)
def _reference_monopole(tracer_bin: str, data_release: str) -> np.ndarray:
    from tracer_forecast_emulator.bao import core
    b, z = reference_bias(tracer_bin, data_release)
    fid = core._fiducial_cosmo()
    f = growth_rate(fid.get_fourier(), z)
    m0, m1, m2 = monopole_moments(fid, z)
    return b * b * m0 + 2.0 * b * f * m1 + f * f * m2


def galaxy_bias(tracer_bin: str, cosmo, z: float, data_release: str = "dr1") -> float:
    """b1 at which `cosmo`'s galaxy power at `z` has the height the release measured."""
    return solve_bias(monopole_moments(cosmo, z),
                      growth_rate(cosmo.get_fourier(), z),
                      _reference_monopole(tracer_bin, data_release))
