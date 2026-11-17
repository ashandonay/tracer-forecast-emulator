"""BAO Fisher forecast for the Lya forest: auto (Lya x Lya) + cross (Lya x QSO).

The forest is not a point tracer, so it does not fit the galaxy path in core.py:
its RSD parameter beta_F is measured, not f/b; its noise is aliasing from sparse
sightlines, P_1D(k_par)/n_eff, not white; and DESI's measurement combines the
auto- and cross-correlations. This module is a direct (k, mu) Fisher calculation
in the McDonald & Eisenstein 2007 / Font-Ribera et al. 2014 form, at a fixed
cosmology (DESI's fiducial by default), that returns the same sigma(D_H/r_d),
sigma(D_M/r_d), rho triplet as the other bao tracers.

Model, per absorber-redshift bin of the vendored noise tables:

    P_FF = b_F^2 (1 + beta_F mu^2)^2 P_lin(k)
    P_FQ = b_F (1 + beta_F mu^2) b_Q (1 + beta_Q mu^2) P_lin(k) L(k mu sigma_z)
    P_QQ = b_Q^2 (1 + beta_Q mu^2)^2 P_lin(k) L^2
    N_FF = P_1D(k mu) / n_eff(k mu),   n_eff = (1/A_perp) sum_i P_1D / (P_1D + P_N,i)
    N_QQ = 1 / n_Q

with P_lin split into a no-wiggle part (Wallisch 2018, as core.py) and wiggles
damped by the pre-reconstruction Sigma_perp, Sigma_par of core._sigma_nl_pre_from_pk
(the forest is not reconstructed). L = 1/sqrt(1 + (k_par sigma_z)^2) is the quasar
velocity-dispersion kernel per quasar, as in DESI's fitting code (vega).
The forest is sampled by two sets of sightlines: region A (rest frame 1040-1205 A)
and region B (920-1020 A, noisier: Lyb absorption from higher redshift counts as
noise). They are one flux field F with separate noise, so the spectra are DESI's
four -- A x A, A x B (auto), A x Q, B x Q (cross); B x B and the QSO auto are not
part of DESI's Lya measurement and are excluded. The Fisher matrix in
(alpha_par, alpha_perp) uses BAO-only derivatives (only the wiggles move; Seo &
Eisenstein 2007) and the Gaussian covariance of the measured spectra per mode
(`pair_fisher`):

    Cov(P_fg, P_hl) = C_fh C_gl + C_fl C_gh,   C_fg = A_f A_g P_lin + delta_fg N_f
    F_ab = sum_z V_z / (4 pi^2) int k^2 dk int_{-1}^{1} dmu  dD_a^T Cov^-1 dD_b

INPUTS (all vendored in data/dr1/lya/ or fixed constants below):
  * pixel-noise histograms for regions A and B, and the footprint area
    (survey/make_lya_noise.py, DR1 deltas);
  * DR1 P_1D and beta_F(z) (survey/make_lya_p1d.py, Karacayli+2025);
  * b_F, beta_F, b_Q, sigma_z at z_eff = 2.33 from DESI 2024 IV Table 5 (combined fit),
    b_F's redshift exponent 2.96 from Karacayli+2025 -- nuisance parameters, which the
    no-fudge rule admits; DESI's Lya BAO sigma itself is never an input;
  * the quasar density: the DR1 Lya quasar catalog's 709,565 tracers at z > 1.77
    (DESI 2024 IV Table 1; survey/make_lya_qso_nz.py), per redshift bin.

N_TRACERS. A design changes the number of quasars by n_ratio = N / N_nominal. Both
populations scale with it: the sightline coverage (each sightline keeps its pixel
noise) and n_Q. Nothing else depends on N.

NOT MODELLED (each would move sigma by a few percent or less at BAO scales):
the Arinyo-i-Prats D_NL (its DR1 parameters are vendored but their mapping onto
the k_v/k_p form is unconfirmed), HCD and metal contamination, continuum-fitting
distortion, and sky inhomogeneity of the sightline density (with n_eff^2 weighting,
a uniform mean underestimates the information; see survey/make_lya_noise.py).
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Dict, Optional

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))

_DATA = Path(os.environ.get("DESI_REF_DATA_DIR", _HERE.parent / "data" / "dr1"))
_C_KMS = 299792.458
_LYA_REST = 1215.67

# DESI 2024 IV (arXiv:2404.03001) Table 5, combined fit, at z_eff = 2.33.
Z_EFF_DR1 = 2.33
B_F_ZEFF = -0.1078
BETA_F_ZEFF = 1.743
B_Q_ZEFF = 3.408
SIGMA_Z_QSO = 3.67          # h^-1 Mpc, Lorentzian quasar redshift-error scale
# Karacayli+2025 (arXiv:2505.07974): b_F(z) = -0.218 ((1+z)/4)^2.96.
B_F_GAMMA = 2.96
# DESI 2024 IV Table 1: quasar tracers at z > 1.77 (reproduced by the vendored counts).
N_QSO_TRACERS_DR1 = 709_565


@dataclass(frozen=True)
class LyaInputs:
    """The vendored DR1 tables, loaded once."""

    z_edges: np.ndarray
    logpn_edges: np.ndarray
    coverage_hist: np.ndarray
    coverage_hist_B: np.ndarray   # region B (rest 920-1020 A), same z and log10(P_N) bins
    area_deg2: float
    zq_edges: np.ndarray
    zq_counts: np.ndarray
    p1d_z: np.ndarray
    p1d_k: np.ndarray
    p1d: np.ndarray            # (nz_p1d, nk_p1d), km/s
    beta_z: np.ndarray
    beta: np.ndarray
    qso_z_lo: np.ndarray           # Lya x QSO tracer counts per redshift bin (zlya catalog)
    qso_z_hi: np.ndarray
    qso_counts: np.ndarray

    @classmethod
    def load(cls, data_dir: Path = _DATA) -> "LyaInputs":
        d = np.load(data_dir / "lya" / "Lya_QSO_forest_noise.npz")
        dB = np.load(data_dir / "lya" / "Lya_QSO_forest_noise_regionB.npz")
        for key in ("z_edges", "logpn_edges", "area_deg2"):
            if not np.array_equal(d[key], dB[key]):
                raise ValueError(f"region A and B noise tables differ in {key}")
        p = np.loadtxt(data_dir / "lya" / "dr1_p1d_smooth.csv", delimiter=",")
        zs = np.unique(p[:, 0])
        ks = [p[p[:, 0] == z, 1] for z in zs]
        n = min(len(k) for k in ks)
        if any(not np.allclose(k[:n], ks[0][:n]) for k in ks):
            raise ValueError("dr1_p1d_smooth.csv: k grids differ between redshifts")
        p1d = np.array([p[p[:, 0] == z, 2][:n] for z in zs])
        fp = np.loadtxt(data_dir / "lya" / "dr1_lya_flux_params.csv", delimiter=",")
        q = np.loadtxt(data_dir / "lya" / "dr1_lya_qso_tracer_counts.csv", delimiter=",")
        return cls(z_edges=d["z_edges"], logpn_edges=d["logpn_edges"],
                   coverage_hist=d["coverage_hist"], coverage_hist_B=dB["coverage_hist"],
                   area_deg2=float(d["area_deg2"]),
                   zq_edges=d["zq_edges"], zq_counts=d["zq_counts"].astype(float),
                   p1d_z=zs, p1d_k=ks[0][:n], p1d=p1d, beta_z=fp[:, 0], beta=fp[:, 1],
                   qso_z_lo=q[:, 0], qso_z_hi=q[:, 1], qso_counts=q[:, 2])


def _interp_clamped(x, xp, fp):
    return np.interp(x, xp, fp, left=fp[0], right=fp[-1])


def pair_fisher(K, MU, k, wmu, pnw, wig, dwig, *, g2, sigma_par, sigma_perp, amps, noise,
                pairs, volume):
    """BAO-only Fisher in (alpha_par, alpha_perp) from a set of measured pair spectra.

    `amps[f]` is field f's amplitude on the (k, mu) grid (bias times RSD, times any
    redshift-error kernel), `noise[f]` its noise power (fields' noises are
    uncorrelated), and `pairs` the measured spectra P_fg. With the field covariance
    C_fg = A_f A_g P_lin + delta_fg N_f, the Gaussian covariance of the measured
    spectra per mode is Cov(P_fg, P_hl) = C_fh C_gl + C_fl C_gh, so a single field's
    auto gives 2 C_ff^2. Only the wiggles move with alpha (BAO-only derivatives).
    """
    damp = np.exp(-0.5 * K ** 2 * (MU ** 2 * sigma_par ** 2 + (1 - MU ** 2) * sigma_perp ** 2))
    plin = g2 * (pnw[:, None] + wig[:, None] * damp)
    dP = -g2 * dwig[:, None] * damp * K                     # d wiggle / d k' * k
    dk = (MU ** 2, 1 - MU ** 2)                             # d k'/d alpha / (-k)

    def C(f, g):
        c = amps[f] * amps[g] * plin
        return c + noise[f] if f == g else c

    n = len(pairs)
    cov = np.empty(K.shape + (n, n))
    for p, (f, g) in enumerate(pairs):
        for q, (h, l) in enumerate(pairs):
            cov[..., p, q] = C(f, h) * C(g, l) + C(f, l) * C(g, h)
    icov = np.linalg.inv(cov)
    d = [np.stack([amps[f] * amps[g] * dP * dka for f, g in pairs], axis=-1) for dka in dk]
    F = np.zeros((2, 2))
    for a in range(2):
        for b in range(a, 2):
            integrand = np.einsum("...p,...pq,...q->...", d[a], icov, d[b])
            val = np.trapz(K[:, 0] ** 2 * (integrand * wmu).sum(1), k)
            F[a, b] = F[b, a] = volume / (4 * np.pi ** 2) * val
    return F


def bin_fisher(K, MU, k, wmu, pnw, wig, dwig, *, g2, sigma_par, sigma_perp, b_F, beta_F,
               noise_FF, volume, include_auto=True, include_cross=True, b_Q=np.nan,
               beta_Q=np.nan, n_Q=0.0, sigma_z=SIGMA_Z_QSO, noise_FF_B=None):
    """BAO-only Fisher for one redshift bin: the Lya forest and the quasars.

    `noise_FF` is region A's forest noise power on the grid; `noise_FF_B`, if
    given, is region B's (same Lya flux field, a separate set of sightlines), and
    the spectra are DESI's four: A x A and A x B (auto), A x Q and B x Q (cross).
    With `include_cross=False` and no region B this is the standard single-tracer
    Fisher of a field b_F (1 + beta_F mu^2) with noise `noise_FF`, which is how a
    galaxy tracer reduces to it (b_F -> b1, beta_F -> f/b1, noise_FF -> 1/nbar).
    """
    aF = b_F * (1 + beta_F * MU ** 2)
    amps = {"A": aF, "B": aF}
    noise = {"A": noise_FF, "B": noise_FF_B}
    pairs = []
    if include_auto:
        pairs += [("A", "A")] + ([("A", "B")] if noise_FF_B is not None else [])
    if include_cross and n_Q > 0:
        # vega's Lorentzian velocity dispersion: 1/sqrt(1 + (k_par sigma)^2) per discrete tracer.
        amps["Q"] = b_Q * (1 + beta_Q * MU ** 2) / np.sqrt(1.0 + (K * MU * sigma_z) ** 2)
        noise["Q"] = 1.0 / n_Q
        pairs += [("A", "Q")] + ([("B", "Q")] if noise_FF_B is not None else [])
    if not pairs:                     # cross only, in a bin with no quasars
        return np.zeros((2, 2))
    return pair_fisher(K, MU, k, wmu, pnw, wig, dwig, g2=g2, sigma_par=sigma_par,
                       sigma_perp=sigma_perp, amps=amps, noise=noise, pairs=pairs, volume=volume)


class LyaForecast:
    """Lya BAO Fisher at one cosmology; `sigmas(n_ratio)` is cheap once built."""

    def __init__(self, cosmo=None, inputs: Optional[LyaInputs] = None, *, kmin: float = 0.01,
                 kmax: float = 0.5, nk: int = 300, nmu: int = 64, include_auto: bool = True,
                 include_cross: bool = True, include_region_b: bool = True):
        if not (include_auto or include_cross):
            raise ValueError("need at least one of include_auto / include_cross")
        from tracer_forecast_emulator.bao import core

        self.core = core
        self.cosmo = core._fiducial_cosmo() if cosmo is None else cosmo
        self.inp = LyaInputs.load() if inputs is None else inputs
        self.include_auto, self.include_cross = include_auto, include_cross
        self.include_region_b = include_region_b
        self.k = np.geomspace(kmin, kmax, nk)
        x, w = np.polynomial.legendre.leggauss(nmu)
        self.mu, self.wmu = x, w                      # over [-1, 1]
        ze = self.inp.z_edges
        self.z = 0.5 * (ze[1:] + ze[:-1])
        keep = self.inp.coverage_hist.sum(1) > 0
        self.z, self._zlo, self._zhi = self.z[keep], ze[:-1][keep], ze[1:][keep]
        self._hist = self.inp.coverage_hist[keep]
        self._hist_B = self.inp.coverage_hist_B[keep]
        self._build()

    # ------------------------------------------------------------------ setup
    def _build(self):
        from cosmoprimo import PowerSpectrumBAOFilter

        c, core = self.cosmo, self.core
        fo = c.get_fourier()
        zref = Z_EFF_DR1
        pk_ref = fo.pk_interpolator(of="delta_cb").to_1d(z=zref)
        pnw_ref = PowerSpectrumBAOFilter(pk_ref, engine="wallish2018", cosmo=c,
                                         cosmo_fid=c).smooth_pk_interpolator()
        k = self.k
        p_ref, pnw = np.asarray(pk_ref(k)), np.asarray(pnw_ref(k))
        wig = p_ref - pnw
        dwig = np.gradient(wig, k)
        s8_ref = float(fo.sigma8_z(zref, of="delta_cb"))
        area_sr = self.inp.area_deg2 * (np.pi / 180) ** 2
        lam = _LYA_REST * (1 + self.z)

        self.f = np.array([float(c.growth_rate(z)) for z in self.z])
        g2 = np.array([(float(fo.sigma8_z(z, of="delta_cb")) / s8_ref) ** 2 for z in self.z])
        E = np.array([float(c.efunc(z)) for z in self.z])
        chi = np.array([float(c.comoving_radial_distance(z)) for z in self.z])
        self.E, self.chi = E, chi
        self.volume = np.array([core.comoving_shell_volume(c, (lo, hi), self.inp.area_deg2)
                                for lo, hi in zip(self._zlo, self._zhi)])
        self.a_perp = area_sr * chi ** 2                       # (Mpc/h)^2
        # Damping (pre-reconstruction) per z.
        sig = []
        for z, f in zip(self.z, self.f):
            sig.append(core._sigma_nl_pre_from_pk(core._linear_pk_1d(fo, z), f=f))
        self.sigma_perp, self.sigma_par = np.array(sig).T

        # Nuisance parameters per z.
        self.b_F = B_F_ZEFF * ((1 + self.z) / (1 + zref)) ** B_F_GAMMA
        beta_shape = _interp_clamped(self.z, self.inp.beta_z, self.inp.beta)
        self.beta_F = BETA_F_ZEFF * beta_shape / float(_interp_clamped(zref, self.inp.beta_z, self.inp.beta))
        self.b_Q = B_Q_ZEFF * np.ones_like(self.z)
        self.beta_Q = self.f / self.b_Q

        # Velocity <-> comoving conversions: dr/dv = (1+z) / (100 E) [h^-1 Mpc per km/s].
        self.drdv = (1 + self.z) / (100 * E)
        # Pixel-noise power in h^-1 Mpc: dr/dlambda = c / (100 E lambda_alpha).
        self.drdlam = _C_KMS / (100 * E * _LYA_REST)
        pn_A = 10 ** (0.5 * (self.inp.logpn_edges[1:] + self.inp.logpn_edges[:-1]))
        self._pn = pn_A[None, :] * self.drdlam[:, None]       # (nz, nbin) h^-1 Mpc

        self._nQ = self._qso_density()

        # Per-z arrays on the (k, mu) grid.
        K, MU = np.meshgrid(k, self.mu, indexing="ij")         # (nk, nmu)
        self._K, self._MU = K, MU
        kpar = np.abs(K * MU)
        self._wig, self._dwig, self._pnw = wig, dwig, pnw
        self._g2 = g2
        self._p1d_r = np.array([self._p1d_mpc(i, kpar) for i in range(len(self.z))])  # (nz, nk, nmu)

    def _p1d_mpc(self, i, kpar):
        """DR1 P_1D at z_i on k_par [h/Mpc], in h^-1 Mpc (log-interpolated, clamped)."""
        zp = self.inp.p1d_z
        z = float(np.clip(self.z[i], zp[0], zp[-1]))
        j = int(np.clip(np.searchsorted(zp, z) - 1, 0, len(zp) - 2))
        t = (z - zp[j]) / (zp[j + 1] - zp[j])
        kv = np.clip(kpar / self.drdv[i], self.inp.p1d_k[0], self.inp.p1d_k[-1])
        lk = np.log(kv.ravel())
        lp = [(np.interp(lk, np.log(self.inp.p1d_k), np.log(self.inp.p1d[jj]))) for jj in (j, j + 1)]
        return np.exp((1 - t) * lp[0] + t * lp[1]).reshape(kv.shape) * self.drdv[i]

    def _qso_density(self):
        """Quasar tracer density n_Q(z) [(h/Mpc)^3] at the forest redshifts, nominal N.

        The DR1 zlya catalog's z > 1.77 quasars (709,565, the cross-correlation's
        tracer sample) per redshift bin, over the footprint's comoving volume.
        """
        inp = self.inp
        vol = np.array([self.core.comoving_shell_volume(self.cosmo, (lo, hi), inp.area_deg2)
                        for lo, hi in zip(inp.qso_z_lo, inp.qso_z_hi)])
        mid = 0.5 * (inp.qso_z_lo + inp.qso_z_hi)
        return np.interp(self.z, mid, inp.qso_counts / vol)

    # ------------------------------------------------------------- forecast
    def n_eff(self, n_ratio: float = 1.0, region: str = "A") -> np.ndarray:
        """Effective sightline density per (h^-1 Mpc)^2 on (z, k, mu), for region A or B."""
        hist = {"A": self._hist, "B": self._hist_B}[region]
        p1d = self._p1d_r[:, :, :, None]
        w = p1d / (p1d + self._pn[:, None, None, :])
        return n_ratio * (w * hist[:, None, None, :]).sum(-1) / self.a_perp[:, None, None]

    def fisher(self, n_ratio: float = 1.0) -> Dict[str, np.ndarray]:
        """Fisher matrix in (alpha_par, alpha_perp), summed over z, and per-z pieces."""
        neff = self.n_eff(n_ratio)
        neff_B = self.n_eff(n_ratio, "B") if self.include_region_b else None
        F = np.zeros((len(self.z), 2, 2))
        for i in range(len(self.z)):
            noise_B = None
            if neff_B is not None:
                with np.errstate(divide="ignore"):
                    noise_B = self._p1d_r[i] / neff_B[i]
                if not np.all(np.isfinite(noise_B)):
                    noise_B = None          # no region-B sightlines in this bin
            F[i] = bin_fisher(
                self._K, self._MU, self.k, self.wmu, self._pnw, self._wig, self._dwig,
                g2=self._g2[i], sigma_par=self.sigma_par[i], sigma_perp=self.sigma_perp[i],
                b_F=self.b_F[i], beta_F=self.beta_F[i], noise_FF=self._p1d_r[i] / neff[i],
                volume=self.volume[i], include_auto=self.include_auto,
                include_cross=self.include_cross, b_Q=self.b_Q[i], beta_Q=self.beta_Q[i],
                n_Q=n_ratio * self._nQ[i], noise_FF_B=noise_B)
        return dict(F=F.sum(0), F_z=F)

    def sigmas(self, n_ratio: float = 1.0) -> Dict[str, float]:
        """sigma(alpha_par), sigma(alpha_perp), rho and the D/r_d triplet at z_eff."""
        out = self.fisher(n_ratio)
        F, Fz = out["F"], out["F_z"]
        C = np.linalg.inv(F)
        s_par, s_per = np.sqrt(np.diag(C))
        rho = C[0, 1] / (s_par * s_per)
        w = np.trace(Fz, axis1=1, axis2=2)
        z_eff = float((w * self.z).sum() / w.sum())
        c = self.cosmo
        rd = float(c.rs_drag)
        DH = _C_KMS / (100 * float(c.efunc(z_eff))) / rd
        DM = float(c.comoving_angular_distance(z_eff)) / rd
        return dict(sigma_alpha_par=float(s_par), sigma_alpha_perp=float(s_per), rho=float(rho),
                    z_eff=z_eff, DH_over_rd=DH, DM_over_rd=DM,
                    sigma_DH_over_rd=float(s_par) * DH, sigma_DM_over_rd=float(s_per) * DM)

    def effective_nbarP(self, z: float = Z_EFF_DR1, k: float = 0.14, mu: float = 0.6,
                        n_ratio: float = 1.0) -> float:
        """Font-Ribera+2014's x: forest signal over noise power, P_FF / N_FF, at one mode."""
        i = int(np.argmin(np.abs(self.z - z)))
        ik = int(np.argmin(np.abs(self.k - k)))
        imu = int(np.argmin(np.abs(self.mu - mu)))
        plin = self._g2[i] * (self._pnw[ik] + self._wig[ik])
        pF = (self.b_F[i] * (1 + self.beta_F[i] * self.mu[imu] ** 2)) ** 2 * plin
        noise = self._p1d_r[i, ik, imu] / self.n_eff(n_ratio)[i, ik, imu]
        return float(pF / noise)


# ---------------------------------------------------------------- deployable table
# The model-file vocabulary is util's (MODEL_KINDS, MODEL_OUTPUTS); a Lya table
# is kind "table" with output "ratio_to_nominal".
TABLE_KIND = "table"
RATIO_TARGETS = ("ratio_sigma_DH_over_rd", "ratio_sigma_DM_over_rd", "delta_rho")


def ratio_table(forecast: Optional[LyaForecast] = None,
                n_ratio: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
    """sigma(N)/sigma(N_nominal) per component, and rho(N) - rho(N_nominal), on a grid.

    At a fixed cosmology the forecast depends on N only through the sightline and
    quasar densities, so this one curve is the whole N-dependence; a consumer
    interpolates it in log(n_ratio) instead of evaluating the Fisher. The grid
    must contain 1 (the nominal point).
    """
    forecast = LyaForecast() if forecast is None else forecast
    r = np.logspace(-3, 2, 101) if n_ratio is None else np.asarray(n_ratio, float)
    if not np.any(np.isclose(r, 1.0, rtol=0, atol=1e-12)):
        raise ValueError("the n_ratio grid must contain 1")
    if np.any(np.diff(r) <= 0):
        raise ValueError("the n_ratio grid must be increasing")
    rows = [forecast.sigmas(float(x)) for x in r]
    nom = rows[int(np.argmin(np.abs(r - 1.0)))]
    vals = np.array([[s["sigma_alpha_par"] / nom["sigma_alpha_par"],
                      s["sigma_alpha_perp"] / nom["sigma_alpha_perp"],
                      s["rho"] - nom["rho"]] for s in rows])
    return dict(n_ratio=r, values=vals, nominal=nom)


def write_ratio_table(path, forecast: Optional[LyaForecast] = None,
                      n_ratio: Optional[np.ndarray] = None, provenance: str = "") -> Dict:
    """Write the self-describing Lya_QSO table bedcosmo loads in place of a checkpoint.

    Keys a consumer must honor: `kind` ("table"), `output` ("ratio_to_nominal":
    multiply a reference covariance's sigma_DH, sigma_DM by the two ratios and add
    delta_rho to its correlation), `param_names` (["N_tracers"]), `n_nominal` (the N
    the ratios are relative to), `target_names`, and the grid `log_n_ratio`/`values`.
    """
    forecast = LyaForecast() if forecast is None else forecast
    t = ratio_table(forecast, n_ratio)
    nom = t["nominal"]
    out = dict(
        kind=np.str_(TABLE_KIND), output=np.str_("ratio_to_nominal"), tracer_bin=np.str_("Lya_QSO"),
        param_names=np.array(["N_tracers"]), target_names=np.array(RATIO_TARGETS),
        n_nominal=np.float64(N_QSO_TRACERS_DR1), log_n_ratio=np.log(t["n_ratio"]), values=t["values"],
        cosmology=np.str_("DESI fiducial (core._fiducial_cosmo); no theta dependence"),
        spectra=np.str_("LyaA x LyaA, LyaA x LyaB, LyaA x QSO, LyaB x QSO"
                        if forecast.include_region_b else "LyaA x LyaA, LyaA x QSO"),
        kmax=np.float64(forecast.k[-1]),
        nominal_sigma_alpha_par=np.float64(nom["sigma_alpha_par"]),
        nominal_sigma_alpha_perp=np.float64(nom["sigma_alpha_perp"]),
        nominal_rho=np.float64(nom["rho"]), nominal_z_eff=np.float64(nom["z_eff"]),
        provenance=np.str_(provenance),
    )
    np.savez(path, **out)
    return out
