"""BAO Fisher forecast for the Lya forest: auto (Lya x Lya) + cross (Lya x QSO).

The forest is not a point tracer, so it does not fit the galaxy path in core.py:
its RSD parameter beta_F is measured, not f/b; its noise is aliasing from sparse
sightlines, P_1D(k_par)/n_eff, not white; and DESI's measurement combines the
auto- and cross-correlations. This module is a direct (k, mu) Fisher calculation
in the McDonald & Eisenstein 2007 / Font-Ribera et al. 2014 form, at a fixed
cosmology (DESI's fiducial by default), that returns the same sigma(D_H/r_d),
sigma(D_M/r_d), rho triplet as the other bao tracers.

Model, per absorber-redshift bin of the vendored noise tables:

    A_F  = b_F (1 + beta_F mu^2) + b_HCD exp(-L_HCD |k mu|) (1 + beta_HCD mu^2)
    P_FF = A_F^2 P_lin(k)
    P_FQ = A_F b_Q (1 + beta_Q mu^2) P_lin(k) L(k mu sigma_z)
    P_QQ = b_Q^2 (1 + beta_Q mu^2)^2 P_lin(k) L^2
    N_FF = P_1D(k mu) / n_eff(k mu),   n_eff = (1/A_perp) sum_i P_1D / (P_1D + P_N,i)
    N_QQ = 1 / n_Q

The HCD term is the unmasked high-column-density absorbers (LLS, sub-DLAs, missed
DLAs), as in DESI's fitting code (vega). It belongs in the signal because the
noise's P_1D (DR1, DLAs masked as in the BAO deltas) already contains their power;
`hcd_fiducial=False` drops it.

P_lin is split into a no-wiggle part (Wallisch 2018, as core.py) and wiggles
damped by exp(-k^2 (mu^2 Sigma_par^2 + (1 - mu^2) Sigma_perp^2) / 2), with Sigma =
sqrt(2) times core._sigma_nl_pre_from_pk's displacement dispersion (pre-reconstruction:
the forest is not reconstructed). L = 1/sqrt(1 + (k_par sigma_z)^2) is the quasar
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

INPUTS. The survey is the release's own (`data_release`); what the forest and the
quasars are is measured from DR1 for every release, as the galaxy bins' bias is.
From data/{release}/lya/:
  * pixel-noise histograms for regions A and B, and the footprint area
    (DR1: survey/make_lya_noise.py; DR2: survey/make_lya_dr2_tables.py, not shipped);
  * the Lya quasar catalog's tracer counts at z > 1.77 per redshift bin (DR1: 709,565,
    DESI 2024 IV Table 1, survey/make_lya_qso_nz.py; DR2: 1,289,874, arXiv:2503.14739).
From data/dr1/lya/ or the constants below:
  * DR1 P_1D and beta_F(z) (survey/make_lya_p1d.py, Karacayli+2025);
  * b_F, beta_F, b_Q, sigma_z, b_HCD, beta_HCD, L_HCD at z_eff = 2.33 from DESI 2024 IV
    Table 5 (combined fit),
    b_F's redshift exponent 2.96 from Karacayli+2025 and b_Q's 1.44 from DESI 2024 IV
    Sec. 4.2 -- nuisance parameters, which the
    no-fudge rule admits; DESI's Lya BAO sigma itself is never an input.

N_TRACERS. A design changes the number of quasars by n_ratio = N / N_nominal. Both
populations scale with it: the sightline coverage (each sightline keeps its pixel
noise) and n_Q. Nothing else depends on N.

NOT MODELLED (each would move sigma by a few percent or less at BAO scales):
the Arinyo-i-Prats D_NL (its DR1 parameters are vendored but their mapping onto
the k_v/k_p form is unconfirmed), metal contamination in the fiducial covariance
(`nuisance_fisher` marginalizes metals and the HCD parameters), the mixing of modes
by continuum fitting (its loss of information is modeled: `continuum_transfer`, the
mean-and-slope projection per forest, averaged over the release's forest lengths),
and sky inhomogeneity of the sightline density (bao/lya_sky_check.py measures it).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property, lru_cache
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from tracer_forecast_emulator.clustering import monopole_moments, solve_bias
from tracer_forecast_emulator.util import reference_table_path

_C_KMS = 299792.458
_LYA_REST = 1215.67

# DESI 2024 IV (arXiv:2404.03001) Table 5, combined fit, at z_eff = 2.33.
Z_EFF = 2.33                # DR2's Lya BAO too (arXiv:2503.14739)
B_F_ZEFF = -0.1078
BETA_F_ZEFF = 1.743
B_Q_ZEFF = 3.408
SIGMA_Z_QSO = 3.67          # h^-1 Mpc, Lorentzian quasar redshift-error scale
# Karacayli+2025 (arXiv:2505.07974): b_F(z) = -0.218 ((1+z)/4)^2.96.
B_F_GAMMA = 2.96
# DESI 2024 IV Sec. 4.2: b_Q(z) = b_Q(z_eff) ((1+z)/(1+z_eff))^1.44.
B_Q_GAMMA = 1.44
# Quasar tracers at z > 1.77, the nominal N of each release: DESI 2024 IV Table 1
# (reproduced by the vendored counts) and DESI DR2 I (arXiv:2503.14739) Sec. II B.
N_QSO_TRACERS = {"dr1": 709_565, "dr2": 1_289_874}


def lya_table_path(name: str, data_release: str = "dr1") -> Path:
    """A Lya table of `data_release`; a release that is not shipped raises."""
    return reference_table_path(data_release, "lya", name)


@dataclass(frozen=True)
class LyaInputs:
    """One release's survey tables and DR1's P_1D and beta_F(z), loaded once."""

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
    # DESI's pixel weights, 1 / (sigma2_N + offset), for weighting="desi": the noise
    # tables' var_lss_mod and var_lss nodes (region A = the Lya forest's own).
    dlambda_A: float = 0.8
    var_lss_mod: float = 1.0
    var_lss_A: Optional[tuple] = None        # (loglam nodes, var_lss)
    var_lss_B: Optional[tuple] = None
    # Coverage per (z bin, ln(lambda) extent of the hosting forest), for the
    # continuum-fitting transfer; region A and B.
    dlnlam_edges: Optional[np.ndarray] = None
    forest_dlnlam_hist: Optional[np.ndarray] = None
    forest_dlnlam_hist_B: Optional[np.ndarray] = None
    # Exact weighted transfer of picca's projection per z bin, at DESI's fiducial.
    transfer_k: Optional[np.ndarray] = None
    transfer: Optional[np.ndarray] = None
    transfer_B: Optional[np.ndarray] = None

    @classmethod
    def load(cls, data_release: str = "dr1") -> "LyaInputs":
        d = np.load(lya_table_path("Lya_QSO_forest_noise.npz", data_release))
        dB = np.load(lya_table_path("Lya_QSO_forest_noise_regionB.npz", data_release))
        for key in ("z_edges", "logpn_edges", "area_deg2"):
            if not np.array_equal(d[key], dB[key]):
                raise ValueError(f"region A and B noise tables differ in {key}")
        p = np.loadtxt(lya_table_path("dr1_p1d_smooth.csv"), delimiter=",")
        zs = np.unique(p[:, 0])
        ks = [p[p[:, 0] == z, 1] for z in zs]
        n = min(len(k) for k in ks)
        if any(not np.allclose(k[:n], ks[0][:n]) for k in ks):
            raise ValueError("dr1_p1d_smooth.csv: k grids differ between redshifts")
        p1d = np.array([p[p[:, 0] == z, 2][:n] for z in zs])
        fp = np.loadtxt(lya_table_path("dr1_lya_flux_params.csv"), delimiter=",")
        q = np.loadtxt(lya_table_path(f"{data_release}_lya_qso_tracer_counts.csv", data_release),
                       delimiter=",")
        return cls(z_edges=d["z_edges"], logpn_edges=d["logpn_edges"],
                   coverage_hist=d["coverage_hist"], coverage_hist_B=dB["coverage_hist"],
                   area_deg2=float(d["area_deg2"]),
                   zq_edges=d["zq_edges"], zq_counts=d["zq_counts"].astype(float),
                   p1d_z=zs, p1d_k=ks[0][:n], p1d=p1d, beta_z=fp[:, 0], beta=fp[:, 1],
                   qso_z_lo=q[:, 0], qso_z_hi=q[:, 1], qso_counts=q[:, 2],
                   dlambda_A=float(d["dlambda_A"]),
                   var_lss_mod=float(d["var_lss_mod"]) if "var_lss_mod" in d.files else 1.0,
                   var_lss_A=(d["var_func_loglam"], d["var_func_var_lss"]),
                   var_lss_B=(dB["var_func_loglam"], dB["var_func_var_lss"]),
                   dlnlam_edges=d["dlnlam_edges"] if "dlnlam_edges" in d.files else None,
                   forest_dlnlam_hist=d["forest_dlnlam_hist"] if "forest_dlnlam_hist" in d.files else None,
                   forest_dlnlam_hist_B=dB["forest_dlnlam_hist"] if "forest_dlnlam_hist" in dB.files else None,
                   transfer_k=d["continuum_transfer_k"] if "continuum_transfer_k" in d.files else None,
                   transfer=d["continuum_transfer"] if "continuum_transfer" in d.files else None,
                   transfer_B=dB["continuum_transfer"] if "continuum_transfer" in dB.files else None)


def continuum_transfer(kpar, length):
    """Fraction of a line-of-sight mode left after removing a forest's mean and slope.

    For a forest of comoving length L, the mode exp(i k_par x) overlaps the constant
    and linear modes by sin(q)/q and sqrt(3) (sin q - q cos q)/q^2, q = k_par L / 2, so
    the projected amplitude at k_par is

        T = 1 - (sin q / q)^2 - 3 (sin q - q cos q)^2 / q^4      (~ q^4 / 45 as q -> 0).
    """
    q = 0.5 * np.abs(kpar) * length
    small = q < 0.05
    qs = np.where(small, 1.0, q)
    t = 1.0 - (np.sin(qs) / qs) ** 2 - 3.0 * (np.sin(qs) - qs * np.cos(qs)) ** 2 / qs ** 4
    return np.clip(np.where(small, q ** 4 / 45.0, t), 0.0, 1.0)


def _interp_clamped(x, xp, fp):
    return np.interp(x, xp, fp, left=fp[0], right=fp[-1])


def pair_fisher(K, MU, k, wmu, pnw, wig, dwig, *, g2, sigma_par, sigma_perp, amps, noise,
                pairs, volume, kpar_min=0.0, remap=None):
    """BAO-only Fisher in (alpha_par, alpha_perp) from a set of measured pair spectra.

    `amps[f]` is field f's amplitude on the (k, mu) grid (bias times RSD, times any
    redshift-error kernel), `noise[f]` its noise power (fields' noises are
    uncorrelated), and `pairs` the measured spectra P_fg. With the field covariance
    C_fg = A_f A_g P_lin + delta_fg N_f, the Gaussian covariance of the measured
    spectra per mode is Cov(P_fg, P_hl) = C_fh C_gl + C_fl C_gh, so a single field's
    auto gives 2 C_ff^2. Only the wiggles move with alpha (BAO-only derivatives).

    Modes with |k_par| < `kpar_min` contribute nothing: a bound on what continuum
    fitting removes, since every measured spectrum here involves the forest.

    `remap` = (K_t, MU_t, jac, pnw_t, wig_t, dwig_t) makes (K, MU) fiducial
    coordinates: the field is the sampled cosmology's, seen at its own (K_t, MU_t)
    and scaled by the AP Jacobian jac (see `LyaForecast`), with its spectrum given
    on that grid. The alphas are then dilations of the sampled cosmology's
    distances, as in core's fiducial-coordinates forecast.
    """
    if remap is None:
        Kt, MUt, jac = K, MU, 1.0
        pnw_t, wig_t, dwig_t = pnw[:, None], wig[:, None], dwig[:, None]
    else:
        Kt, MUt, jac, pnw_t, wig_t, dwig_t = remap
    damp = np.exp(-0.5 * Kt ** 2 * (MUt ** 2 * sigma_par ** 2 + (1 - MUt ** 2) * sigma_perp ** 2))
    plin = jac * g2 * (pnw_t + wig_t * damp)
    dP = -jac * g2 * dwig_t * damp * Kt                     # d wiggle / d k' * k
    dk = (MUt ** 2, 1 - MUt ** 2)                           # d k'/d alpha / (-k)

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
            if kpar_min > 0:
                integrand = np.where(np.abs(K * MU) >= kpar_min, integrand, 0.0)
            val = np.trapz(K[:, 0] ** 2 * (integrand * wmu).sum(1), k)
            F[a, b] = F[b, a] = volume / (4 * np.pi ** 2) * val
    return F


def bin_fisher(K, MU, k, wmu, pnw, wig, dwig, *, g2, sigma_par, sigma_perp, b_F, beta_F,
               noise_FF, volume, include_auto=True, include_cross=True, b_Q=np.nan,
               beta_Q=np.nan, n_Q=0.0, sigma_z=SIGMA_Z_QSO, noise_FF_B=None, kpar_min=0.0,
               b_hcd=0.0, beta_hcd=0.0, l_hcd=0.0, transfer_A=None, transfer_B=None,
               remap=None):
    """BAO-only Fisher for one redshift bin: the Lya forest and the quasars.

    `transfer_A`, `transfer_B` (on the grid) are the continuum-fitting transfers of
    regions A and B (`continuum_transfer`, averaged over forest lengths): a projected
    forest's amplitude, and its own noise power, scale by T.

    The forest amplitude is b_F (1 + beta_F mu^2) + b_hcd exp(-l_hcd |k_par|)
    (1 + beta_hcd mu^2): unmasked high-column-density absorbers, as in vega.

    `noise_FF` is region A's forest noise power on the grid; `noise_FF_B`, if
    given, is region B's (same Lya flux field, a separate set of sightlines), and
    the spectra are DESI's four: A x A and A x B (auto), A x Q and B x Q (cross).
    With `include_cross=False` and no region B this is the standard single-tracer
    Fisher of a field b_F (1 + beta_F mu^2) with noise `noise_FF`, which is how a
    galaxy tracer reduces to it (b_F -> b1, beta_F -> f/b1, noise_FF -> 1/nbar).
    """
    # Bias, RSD, HCD and redshift-error terms belong to the field, so in fiducial
    # coordinates (`remap`) they are evaluated at the field's own (k, mu).
    Ka, MUa = (K, MU) if remap is None else (remap[0], remap[1])
    aF = b_F * (1 + beta_F * MUa ** 2)
    if b_hcd:
        aF = aF + b_hcd * np.exp(-l_hcd * np.abs(Ka * MUa)) * (1 + beta_hcd * MUa ** 2)
    tA = 1.0 if transfer_A is None else transfer_A
    tB = 1.0 if transfer_B is None else transfer_B
    amps = {"A": aF * tA, "B": aF * tB}
    noise = {"A": noise_FF * tA, "B": None if noise_FF_B is None else noise_FF_B * tB}
    pairs = []
    if include_auto:
        pairs += [("A", "A")] + ([("A", "B")] if noise_FF_B is not None else [])
    if include_cross and n_Q > 0:
        # vega's Lorentzian velocity dispersion: 1/sqrt(1 + (k_par sigma)^2) per discrete tracer.
        amps["Q"] = b_Q * (1 + beta_Q * MUa ** 2) / np.sqrt(1.0 + (Ka * MUa * sigma_z) ** 2)
        noise["Q"] = 1.0 / n_Q
        pairs += [("A", "Q")] + ([("B", "Q")] if noise_FF_B is not None else [])
    if not pairs:                     # cross only, in a bin with no quasars
        return np.zeros((2, 2))
    return pair_fisher(K, MU, k, wmu, pnw, wig, dwig, g2=g2, sigma_par=sigma_par,
                       sigma_perp=sigma_perp, amps=amps, noise=noise, pairs=pairs, volume=volume,
                       kpar_min=kpar_min, remap=remap)


# --------------------------------------------------------- nuisance marginalization
# DESI 2024 IV Table 5, combined fit: fiducials of the contaminants DESI marginalizes.
# Metal rest wavelengths [A] and biases; beta_metal = 0.5 as in vega.
METALS = {"SiII(1190)": (1190.42, -4.50e-3), "SiII(1193)": (1193.29, -3.05e-3),
          "SiII(1260)": (1260.42, -4.02e-3), "SiIII(1207)": (1206.50, -9.79e-3)}
BETA_METAL = 0.5
B_HCD_ZEFF, BETA_HCD, L_HCD = -0.0563, 0.625, 6.51      # L_HCD in h^-1 Mpc
XI_TP, LAMBDA_UV = 0.395, 300.0                         # transverse proximity, r0 = 1 h^-1 Mpc
# Gaussian priors (Table 5): beta_HCD always; b_Q only in the cross-only fit.
PRIOR_BETA_HCD, PRIOR_B_Q_CROSS = 0.09, 0.1


def nuisance_params(include_auto: bool, include_cross: bool):
    """The parameters DESI's DR1 fit of this spectrum set frees, and their Gaussian priors.

    Table 5: the auto frees b_F, beta_F, four Si biases, b_HCD, beta_HCD; the cross
    adds b_Q, Delta r_par, sigma_z, xi_TP; the combined also frees L_HCD. CIV (a tight
    prior, and its shift is far outside the fit range) and the auto's zero-separation
    a_noise are not modeled.
    """
    names = ["b_F", "beta_F", *METALS, "b_HCD", "beta_HCD"]
    priors = {"beta_HCD": PRIOR_BETA_HCD}
    if include_cross:
        names += ["b_Q", "dr_par", "sigma_z", "xi_TP"]
        if not include_auto:
            priors["b_Q"] = PRIOR_B_Q_CROSS
    if include_auto and include_cross:
        names += ["L_HCD"]
    return names, priors


def nuisance_bin_fisher(K, MU, k, wmu, pnw, wig, dwig, *, g2, sigma_par, sigma_perp, b_F,
                        beta_F, f, drdv, bias_scale, noise_FF, volume, params,
                        include_auto=True, include_cross=True, b_Q=np.nan, n_Q=0.0,
                        sigma_z=SIGMA_Z_QSO, noise_FF_B=None, kpar_min=0.0,
                        hcd_fiducial=False, transfer_A=None, transfer_B=None):
    """Fisher in (alpha_par, alpha_perp, *params) for one redshift bin, before priors.

    The observed forest field is the Lya flux plus high-column-density absorbers and
    metals, as in vega:

        A_F = b_F (1 + beta_F mu^2) + b_HCD F_HCD(k_par) (1 + beta_HCD mu^2)
              + sum_m b_m (1 + beta_m mu^2) exp(i k_par dr_m),   F_HCD = exp(-L_HCD |k_par|)

    with dr_m the comoving line-of-sight offset at which metal m is misplaced by
    being read as Lya; the quasar field is A_Q = (b_Q + f mu^2) L(k_par sigma_z)
    exp(i k_par dr_par), and the cross also carries the transverse proximity term
    xi_TP (r0/r)^2 exp(-r/lambda_UV), whose transform is 4 pi r0^2 arctan(k lambda)/k.
    The nuisance derivatives act on the whole model spectrum (DESI's baseline fit
    has no broadband terms); alpha moves only the wiggles, as in `pair_fisher`.

    The fiducial covariance has real amplitudes: the forest's is b_F (1 + beta_F mu^2),
    plus the HCD term if `hcd_fiducial`; metals, the offsets and the proximity term
    enter the derivatives only. Shifts make the cross-spectra complex. With a real
    fiducial their real parts (even in mu) carry the alpha information and their
    imaginary parts (odd in mu) only nuisance information, with
    Cov(Re P_fg, Re P_hl) proportional to C_fh C_gl + C_fl C_gh and
    Cov(Im P_fg, Im P_hl) to C_fh C_gl - C_fl C_gh.
    """
    KPAR = K * MU
    akp = np.abs(KPAR)
    damp = np.exp(-0.5 * K ** 2 * (MU ** 2 * sigma_par ** 2 + (1 - MU ** 2) * sigma_perp ** 2))
    plin = g2 * (pnw[:, None] + wig[:, None] * damp)
    dP = -g2 * dwig[:, None] * damp * K
    b_hcd = B_HCD_ZEFF * bias_scale
    F_hcd = np.exp(-L_HCD * akp)
    aF = b_F * (1 + beta_F * MU ** 2)
    if hcd_fiducial:
        aF = aF + b_hcd * F_hcd * (1 + BETA_HCD * MU ** 2)
    lor = 1.0 / np.sqrt(1.0 + (KPAR * sigma_z) ** 2)
    aQ = (b_Q + f * MU ** 2) * lor
    tr = {"A": 1.0 if transfer_A is None else transfer_A,
          "B": 1.0 if transfer_B is None else transfer_B, "Q": 1.0}
    amps = {"A": aF * tr["A"], "B": aF * tr["B"], "Q": aQ}
    noise = {"A": noise_FF * tr["A"], "B": None if noise_FF_B is None else noise_FF_B * tr["B"],
             "Q": (1.0 / n_Q) if n_Q > 0 else np.inf}

    pairs = []
    if include_auto:
        pairs += [("A", "A")] + ([("A", "B")] if noise_FF_B is not None else [])
    if include_cross and n_Q > 0:
        pairs += [("A", "Q")] + ([("B", "Q")] if noise_FF_B is not None else [])
    npar = 2 + len(params)
    if not pairs:
        return np.zeros((npar, npar))

    # Field-amplitude derivatives (complex); the forest's are shared by regions A and B.
    zero = np.zeros_like(K)
    dF, dQ = {}, {}
    dF["b_F"] = 1 + beta_F * MU ** 2
    dF["beta_F"] = b_F * MU ** 2
    for name, (lam, b_m) in METALS.items():
        dr_m = drdv * _C_KMS * np.log(lam / _LYA_REST)
        dF[name] = (1 + BETA_METAL * MU ** 2) * np.exp(1j * KPAR * dr_m)
    dF["b_HCD"] = F_hcd * (1 + BETA_HCD * MU ** 2)
    dF["beta_HCD"] = b_hcd * F_hcd * MU ** 2
    dF["L_HCD"] = -akp * b_hcd * F_hcd * (1 + BETA_HCD * MU ** 2)
    dQ["b_Q"] = lor
    dQ["sigma_z"] = (b_Q + f * MU ** 2) * (-(KPAR ** 2) * sigma_z) * lor ** 3
    dQ["dr_par"] = 1j * KPAR * aQ
    tp = 4 * np.pi * np.arctan(K * LAMBDA_UV) / K       # d P_FQ / d xi_TP, r0 = 1 h^-1 Mpc

    def dspec(name, f_, g_):
        """d P_fg / d name on the grid, P_fg = A_f conj(A_g) P_lin (+ proximity)."""
        df = dF.get(name, zero) * tr[f_] if f_ != "Q" else dQ.get(name, zero)
        dg = dF.get(name, zero) * tr[g_] if g_ != "Q" else dQ.get(name, zero)
        out = (df * amps[g_] + amps[f_] * np.conj(dg)) * plin
        if name == "xi_TP" and "Q" in (f_, g_) and f_ != g_:
            out = out + tp
        return out

    def C(f_, g_):
        c = amps[f_] * amps[g_] * plin
        return c + noise[f_] if f_ == g_ else c

    def inv_cov(sel, sign):
        n = len(sel)
        cov = np.empty(K.shape + (n, n))
        for p, (f_, g_) in enumerate(sel):
            for q, (h, l) in enumerate(sel):
                cov[..., p, q] = C(f_, h) * C(g_, l) + sign * C(f_, l) * C(g_, h)
        return np.linalg.inv(cov)

    dk = (MU ** 2, 1 - MU ** 2)
    dR = [np.stack([amps[f_] * amps[g_] * dP * dka for f_, g_ in pairs], -1) for dka in dk]
    dR += [np.stack([dspec(n, f_, g_).real for f_, g_ in pairs], -1) for n in params]
    sectors = [(dR, inv_cov(pairs, +1))]
    cross = [p for p in pairs if "Q" in p]
    if cross:
        dI = [np.zeros(K.shape + (len(cross),))] * 2
        dI += [np.stack([dspec(n, f_, g_).imag for f_, g_ in cross], -1) for n in params]
        sectors.append((dI, inv_cov(cross, -1)))

    F = np.zeros((npar, npar))
    mask = (akp >= kpar_min) if kpar_min > 0 else None
    for d, icov in sectors:
        for a in range(npar):
            for b in range(a, npar):
                integrand = np.einsum("...p,...pq,...q->...", d[a], icov, d[b])
                if mask is not None:
                    integrand = np.where(mask, integrand, 0.0)
                val = np.trapz(K[:, 0] ** 2 * (integrand * wmu).sum(1), k)
                F[a, b] += volume / (4 * np.pi ** 2) * val
                if b != a:
                    F[b, a] = F[a, b]
    return F


_FID_REF: Dict[str, np.ndarray] = {}


def _fiducial_reference() -> Dict[str, np.ndarray]:
    """dr/dv(z) at DESI's fiducial cosmology, once per process."""
    if not _FID_REF:
        from tracer_forecast_emulator.bao import core
        c = core._fiducial_cosmo()
        z = np.linspace(1.5, 4.5, 121)
        _FID_REF.update(z=z,
                        drdv=np.array([(1 + x) / (100 * float(c.efunc(x))) for x in z]))
    return _FID_REF


@lru_cache(maxsize=None)
def _fiducial_moments(z: float) -> np.ndarray:
    from tracer_forecast_emulator.bao import core
    return monopole_moments(core._fiducial_cosmo(), z)


def _worker_lya_sigma(task):
    """Label worker for `generate_covar_data.py --space lya`.

    task = (sample, param_defaults, data_release). The sample's cosmology is built as the other
    BAO generators build it (`core._to_bao_cosmo_params`: h fixed, h r_d free) and
    the forecast is run at n_ratio = N_tracers / the release's nominal count. Returns the emulator
    targets sigma(D_H/r_d), sigma(D_M/r_d), rho_DH_DM at DESI's Lya z_eff = 2.33,
    with D/r_d at the sampled h r_d (exactly 1/hrdrag), in the generator's
    (sample, targets, error, diagnostics) contract.
    """
    import traceback
    sample, param_defaults, data_release = task
    try:
        from tracer_forecast_emulator.bao import core
        theta, hrdrag = core._to_bao_cosmo_params({**param_defaults, **sample})
        cosmo = core.get_cosmo(("DESI", dict(theta)))
        fc = LyaForecast(cosmo=cosmo, data_release=data_release)
        s = fc.sigmas(float(sample["N_tracers"]) / N_QSO_TRACERS[data_release])
        dh = _C_KMS / (100 * float(cosmo.efunc(Z_EFF))) / hrdrag
        dm = float(cosmo.comoving_angular_distance(Z_EFF)) / hrdrag
        vals = [s["sigma_alpha_par"] * dh, s["sigma_alpha_perp"] * dm, s["rho"]]
        if not all(np.isfinite(v) for v in vals):
            return None, None, "non-finite target values"
        return sample, vals, None, {}
    except Exception:
        return None, None, traceback.format_exc()


class LyaForecast:
    """Lya BAO Fisher at one cosmology; `sigmas(n_ratio)` is cheap once built."""

    def __init__(self, cosmo=None, inputs: Optional[LyaInputs] = None, *, kmin: float = 0.01,
                 kmax: float = 0.5, nk: int = 300, nmu: int = 64, include_auto: bool = True,
                 include_cross: bool = True, include_region_b: bool = True,
                 kpar_min: float = 0.0, hcd_fiducial: bool = True,
                 weighting: str = "optimal", continuum: bool = True,
                 amplitude: str = "observed", coords: str = "fiducial",
                 data_release: str = "dr1"):
        if not (include_auto or include_cross):
            raise ValueError("need at least one of include_auto / include_cross")
        self.kpar_min = kpar_min
        self.hcd_fiducial = hcd_fiducial
        if weighting not in ("optimal", "desi"):
            raise ValueError("weighting must be 'optimal' or 'desi'")
        self.weighting = weighting
        self.continuum = continuum
        if amplitude not in ("observed", "bias"):
            raise ValueError("amplitude must be 'observed' or 'bias'")
        self.amplitude = amplitude
        if coords not in ("fiducial", "theta"):
            raise ValueError("coords must be 'fiducial' or 'theta'")
        self.coords = coords
        from tracer_forecast_emulator.bao import core

        self.core = core
        self.cosmo = core._fiducial_cosmo() if cosmo is None else cosmo
        self._cosmo_was_default = cosmo is None
        self.data_release = data_release
        self.inp = LyaInputs.load(data_release) if inputs is None else inputs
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
        self._keep = keep
        self._build()

    # ------------------------------------------------------------------ setup
    def _build(self):
        from cosmoprimo import PowerSpectrumBAOFilter

        c, core = self.cosmo, self.core
        # Geometry is the frame the data are laid out in: DESI's fiducial in fiducial
        # coordinates (as DESI's Lya fit does), the sampled cosmology in theta's.
        geo = core._fiducial_cosmo() if self.coords == "fiducial" else c
        self.geo = geo
        fo = c.get_fourier()
        zref = Z_EFF
        pk_ref = fo.pk_interpolator(of="delta_cb").to_1d(z=zref)
        pnw_ref = PowerSpectrumBAOFilter(pk_ref, engine="wallish2018", cosmo=c,
                                         cosmo_fid=c).smooth_pk_interpolator()
        k = self.k
        # The wiggles and their derivative on a fine grid (the forecast's own k grid is
        # too coarse for a finite-difference derivative: ~0.5% in sigma), then read
        # off at the grid points or, in fiducial coordinates, at the remapped k.
        kf = np.geomspace(k[0] / 4, k[-1] * 4, 4000)
        pf, pnwf = np.asarray(pk_ref(kf)), np.asarray(pnw_ref(kf))
        wigf = pf - pnwf
        dwigf = np.gradient(wigf, kf)
        lkf = np.log(kf)
        pnw = np.exp(np.interp(np.log(k), lkf, np.log(pnwf)))
        wig = np.interp(np.log(k), lkf, wigf)
        dwig = np.interp(np.log(k), lkf, dwigf)
        s8_ref = float(fo.sigma8_z(zref, of="delta_cb"))
        area_sr = self.inp.area_deg2 * (np.pi / 180) ** 2
        lam = _LYA_REST * (1 + self.z)

        self.f = np.array([float(c.growth_rate(z)) for z in self.z])
        s8_z = np.asarray(fo.sigma8_z(self.z, of="delta_cb"), float)
        g2 = (s8_z / s8_ref) ** 2
        E = np.array([float(geo.efunc(z)) for z in self.z])
        chi = np.array([float(geo.comoving_radial_distance(z)) for z in self.z])
        self.E, self.chi = E, chi
        self.volume = np.array([core.comoving_shell_volume(geo, (lo, hi), self.inp.area_deg2)
                                for lo, hi in zip(self._zlo, self._zhi)])
        self.a_perp = area_sr * chi ** 2                       # (Mpc/h)^2
        # Damping (pre-reconstruction) per z. core returns the Zel'dovich displacement
        # dispersion sigma_v (sigma_v^2 = int P dk / 6 pi^2, times (1 + f)^2 along the
        # line of sight). The wiggles decay as exp(-k^2 sigma_v^2), so in this module's
        # exp(-k^2 Sigma^2 / 2) form Sigma = sqrt(2) sigma_v (Eisenstein, Seo & White
        # 2007). At z = 2.33 that is Sigma_perp, Sigma_par = 3.14, 6.17 h^-1 Mpc, against
        # the 3.26, 6.42 of eBOSS DR16's Lya fit (du Mas des Bourboux+2020, Eq. 29).
        sig = []
        for z, f in zip(self.z, self.f):
            sig.append(core._sigma_nl_pre_from_pk(core._linear_pk_1d(fo, z), f=f))
        self.sigma_perp, self.sigma_par = np.sqrt(2.0) * np.array(sig).T

        # Nuisance parameters per z.
        self.b_F = B_F_ZEFF * ((1 + self.z) / (1 + zref)) ** B_F_GAMMA
        beta_shape = _interp_clamped(self.z, self.inp.beta_z, self.inp.beta)
        self.beta_F = BETA_F_ZEFF * beta_shape / float(_interp_clamped(zref, self.inp.beta_z, self.inp.beta))
        self.b_Q = B_Q_ZEFF * ((1 + self.z) / (1 + zref)) ** B_Q_GAMMA
        if self.amplitude == "observed" and not self._cosmo_was_default:
            # The biases are DESI's fits at its fiducial, and what DR1 measures is the
            # height of each field's power at BAO scales. Hold that fixed, as the
            # galaxy forecasts do (clustering.py): per z bin, b_F (and through it
            # b_HCD) and b_Q are those at which the sampled field, seen in fiducial
            # coordinates, has the fiducial band power. beta_F is measured directly
            # and stays; the quasars' f is the cosmology's.
            for i, z in enumerate(self.z):
                m, m_fid = monopole_moments(c, z), _fiducial_moments(float(z))
                beta = self.beta_F[i]
                rsd = np.array([1.0, 2.0 * beta, beta ** 2])
                self.b_F[i] /= np.sqrt(np.mean((rsd @ m) / (rsd @ m_fid)))
                f_fid = float(core._fiducial_cosmo().growth_rate(z))
                b = self.b_Q[i]
                self.b_Q[i] = solve_bias(
                    m, self.f[i], np.array([b * b, 2.0 * b * f_fid, f_fid ** 2]) @ m_fid)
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
        self._fiducial = self._cosmo_was_default
        # Fiducial coordinates: the sampled field, seen in DESI's frame. A fiducial
        # wavenumber k is the field's k / q' with q'_par = H_fid/H, q'_perp = D_M/D_M,fid
        # per z bin, and the power carries the AP Jacobian 1/(q'_par q'_perp^2).
        self._remap = [None] * len(self.z)
        if self.coords == "fiducial" and not self._cosmo_was_default:
            for i, z in enumerate(self.z):
                qpar = float(geo.efunc(z)) / float(c.efunc(z))
                qper = (float(c.comoving_angular_distance(z))
                        / float(geo.comoving_angular_distance(z)))
                kpar_t, kper_t = K * MU / qpar, K * np.sqrt(1 - MU ** 2) / qper
                Kt = np.sqrt(kpar_t ** 2 + kper_t ** 2)
                MUt = kpar_t / Kt
                lk = np.log(Kt)
                self._remap[i] = (Kt, MUt, 1.0 / (qpar * qper ** 2),
                                  np.exp(np.interp(lk, lkf, np.log(pnwf))),
                                  np.interp(lk, lkf, wigf), np.interp(lk, lkf, dwigf))
        self._transfer = {"A": None, "B": None}
        if self.continuum:
            self._transfer = {r: self._continuum_transfer(r, kpar) for r in ("A", "B")}

    def _continuum_transfer(self, region, kpar):
        """The continuum-fitting transfer per z bin on |k_par|.

        This is the noise tables' exact weighted transfer of picca's projection over
        every forest of the release (`survey/make_lya_noise.py`), interpolated in log k (below
        its grid it falls as k^4, the mean-and-slope limit). The table is computed at
        DESI's fiducial cosmology. The projection acts on the observed spectrum, so
        the same mode is the same velocity wavenumber k_par dr/dv: at another
        cosmology k_par maps onto the table at k_par (dr/dv) / (dr/dv)_fid, per z bin.
        Without the table it is the analytic `continuum_transfer` averaged over the
        coverage of forest lengths, which ignores the weights and mask gaps and runs
        0.5-3% high at BAO scales.
        """
        inp = self.inp
        table = inp.transfer if region == "A" else inp.transfer_B
        if table is not None and inp.transfer_k is not None:
            tk = inp.transfer_k
            fid = _fiducial_reference()
            stretch = self.drdv / np.interp(self.z, fid["z"], fid["drdv"])
            out = np.empty((len(self.z),) + kpar.shape)
            for i, row in enumerate(table[self._keep]):
                ak = np.abs(kpar) * stretch[i]
                lk = np.log(np.clip(ak, 1e-12, None))
                t = np.interp(lk, np.log(tk), row, right=row[-1])
                out[i] = np.where(ak < tk[0], row[0] * (ak / tk[0]) ** 4, t)
            return out
        hist = inp.forest_dlnlam_hist if region == "A" else inp.forest_dlnlam_hist_B
        if hist is None or inp.dlnlam_edges is None:
            raise ValueError("the noise tables carry no forest lengths; rebuild them or "
                             "pass continuum=False")
        hist = hist[self._keep]
        e = inp.dlnlam_edges
        dlnlam = 0.5 * (e[1:] + e[:-1])
        out = np.ones((len(self.z),) + kpar.shape)
        for i in range(len(self.z)):
            c = hist[i]
            if c.sum() <= 0:
                continue
            # Comoving length of a forest spanning dlnlam: dr = c (1 + z) dln(lambda) / H.
            lengths = self.drdv[i] * _C_KMS * dlnlam[c > 0]
            t = sum(w * continuum_transfer(kpar, L) for w, L in zip(c[c > 0], lengths))
            out[i] = t / c.sum()
        return out

    def _p1d_mpc(self, i, kpar):
        """DR1 P_1D at z_i on k_par [h/Mpc], in h^-1 Mpc (log-interpolated, clamped)."""
        zp = self.inp.p1d_z
        z = float(np.clip(self.z[i], zp[0], zp[-1]))
        j = int(np.clip(np.searchsorted(zp, z) - 1, 0, len(zp) - 2))
        t = (z - zp[j]) / (zp[j + 1] - zp[j])
        kv = np.clip(kpar * self.drdv[i], self.inp.p1d_k[0], self.inp.p1d_k[-1])
        lk = np.log(kv.ravel())
        lp = [(np.interp(lk, np.log(self.inp.p1d_k), np.log(self.inp.p1d[jj]))) for jj in (j, j + 1)]
        return np.exp((1 - t) * lp[0] + t * lp[1]).reshape(kv.shape) * self.drdv[i]

    def _qso_density(self):
        """Quasar tracer density n_Q(z) [(h/Mpc)^3] at the forest redshifts, nominal N.

        The release's z > 1.77 quasars (the cross-correlation's tracer sample) per
        redshift bin, over the footprint's comoving volume.
        """
        inp = self.inp
        vol = np.array([self.core.comoving_shell_volume(self.geo, (lo, hi), inp.area_deg2)
                        for lo, hi in zip(inp.qso_z_lo, inp.qso_z_hi)])
        mid = 0.5 * (inp.qso_z_lo + inp.qso_z_hi)
        return np.interp(self.z, mid, inp.qso_counts / vol)

    # ------------------------------------------------------------- forecast
    def n_eff(self, n_ratio: float = 1.0, region: str = "A") -> np.ndarray:
        """Effective sightline density per (h^-1 Mpc)^2 on (z, k, mu), for region A or B.

        With weights w_i on the sightlines, the weighted field's aliasing noise is
        P_1D / n_eff with

            n_eff = (sum_i w_i)^2 / (A sum_i w_i^2 (1 + P_N,i / P_1D)).

        `weighting="optimal"` takes w_i = P_1D / (P_1D + P_N,i), for which this is
        McDonald & Eisenstein's (1/A) sum_i P_1D / (P_1D + P_N,i): the Fisher bound.
        `weighting="desi"` takes DESI's picca pixel weights, 1 / (sigma2_N + m var_lss)
        (`var_lss_mod` m = 7.5 in DR1), which do not depend on k: what DESI's
        correlation estimator attains. Within a redshift bin the weights' (1 + z)
        factor is common and cancels.

        It depends on the mode only through k_par (P_1D is a function of k_par), so it
        is computed on a fine 1D k_par grid and interpolated in log k_par onto the
        (k, mu) grid; that matches the direct sum to ~1e-5.

        Linear in n_ratio, so the n_ratio = 1 density is computed once and cached.
        """
        cache = self.__dict__.setdefault("_neff1", {})
        if region not in cache:
            hist = {"A": self._hist, "B": self._hist_B}[region]
            kpar = np.abs(self._K * self._MU)
            lkp = np.log(np.clip(kpar, 1e-8, None))
            kq = np.geomspace(max(float(kpar.min()), 1e-8), float(kpar.max()), 512)
            lkq = np.log(kq)
            out = np.empty(self._p1d_r.shape)
            if self.weighting == "desi":
                inp = self.inp
                lam = _LYA_REST * (1 + self.z)
                v_lya = np.interp(np.log10(lam), *inp.var_lss_A)
                v_own = np.interp(np.log10(lam), *(inp.var_lss_A if region == "A" else inp.var_lss_B))
                # sigma2_N per pixel = P_N / dlambda; the weight adds m var_lss_own, less
                # region B's Lyb part, which the noise table already counts.
                offset = inp.var_lss_mod * v_own - (v_own - v_lya)
                pn_pix = self._pn / self.drdlam[:, None] / inp.dlambda_A
                wts = 1.0 / (pn_pix + offset[:, None])                     # (nz, nbin)
            for i in range(len(self.z)):
                occ = hist[i] > 0
                h = hist[i][occ][None, :]
                pn = self._pn[i][occ][None, :]
                p1d = self._p1d_mpc(i, kq)[:, None]                         # (nq, 1)
                if self.weighting == "optimal":
                    n1 = (h * p1d / (p1d + pn)).sum(-1)
                else:
                    w = wts[i][occ][None, :]
                    num = (h * w).sum(-1) ** 2
                    den = (h * w ** 2 * (1 + pn / p1d)).sum(-1)
                    with np.errstate(invalid="ignore", divide="ignore"):
                        n1 = np.where(den > 0, num / den, 0.0)
                out[i] = np.interp(lkp, lkq, n1)
            cache[region] = out / self.a_perp[:, None, None]
        return n_ratio * cache[region]

    def fisher(self, n_ratio: float = 1.0) -> Dict[str, np.ndarray]:
        """Fisher matrix in (alpha_par, alpha_perp), summed over z, and per-z pieces."""
        neff = self.n_eff(n_ratio)
        neff_B = self.n_eff(n_ratio, "B") if self.include_region_b else None
        F = np.zeros((len(self.z), 2, 2))
        for i in range(len(self.z)):
            if not np.all(neff[i] > 0):
                continue                    # no region-A sightlines here: no forest spectrum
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
                n_Q=n_ratio * self._nQ[i], noise_FF_B=noise_B, kpar_min=self.kpar_min,
                **self._hcd_kw(i), **self._transfer_kw(i), remap=self._remap[i])
        return dict(F=F.sum(0), F_z=F)

    def _transfer_kw(self, i):
        """The continuum-fitting transfers of regions A and B in bin i, if applied."""
        t = self._transfer
        return dict(transfer_A=None if t["A"] is None else t["A"][i],
                    transfer_B=None if t["B"] is None else t["B"][i])

    def _hcd_kw(self, i):
        """The HCD term of the forest amplitude in bin i, if this forecast includes it."""
        if not self.hcd_fiducial:
            return {}
        return dict(b_hcd=B_HCD_ZEFF * self.b_F[i] / B_F_ZEFF, beta_hcd=BETA_HCD, l_hcd=L_HCD)

    def nuisance_fisher(self, n_ratio: float = 1.0, *, hcd_fiducial: Optional[bool] = None,
                        params=None, priors=None) -> Dict[str, object]:
        """Fisher in (alpha_par, alpha_perp, *nuisances), summed over z, priors added.

        The nuisances default to what DESI's DR1 fit of this spectrum set frees
        (`nuisance_params`). Contaminant biases follow b_F's redshift evolution.
        """
        if any(r is not None for r in self._remap):
            raise NotImplementedError("nuisance_fisher is built in the sampled cosmology's own "
                                      "coordinates: pass coords='theta', or use the fiducial")
        dflt_names, dflt_priors = nuisance_params(self.include_auto, self.include_cross)
        params = list(dflt_names if params is None else params)
        priors = dict(dflt_priors if priors is None else priors)
        neff = self.n_eff(n_ratio)
        neff_B = self.n_eff(n_ratio, "B") if self.include_region_b else None
        F = np.zeros((2 + len(params),) * 2)
        for i in range(len(self.z)):
            if not np.all(neff[i] > 0):
                continue
            noise_B = None
            if neff_B is not None:
                with np.errstate(divide="ignore"):
                    noise_B = self._p1d_r[i] / neff_B[i]
                if not np.all(np.isfinite(noise_B)):
                    noise_B = None
            F += nuisance_bin_fisher(
                self._K, self._MU, self.k, self.wmu, self._pnw, self._wig, self._dwig,
                g2=self._g2[i], sigma_par=self.sigma_par[i], sigma_perp=self.sigma_perp[i],
                b_F=self.b_F[i], beta_F=self.beta_F[i], f=self.f[i], drdv=self.drdv[i],
                bias_scale=self.b_F[i] / B_F_ZEFF, noise_FF=self._p1d_r[i] / neff[i],
                volume=self.volume[i], params=params, include_auto=self.include_auto,
                include_cross=self.include_cross, b_Q=self.b_Q[i], n_Q=n_ratio * self._nQ[i],
                noise_FF_B=noise_B, kpar_min=self.kpar_min,
                hcd_fiducial=self.hcd_fiducial if hcd_fiducial is None else hcd_fiducial,
                **self._transfer_kw(i))
        for name, s in priors.items():
            if name in params:
                j = 2 + params.index(name)
                F[j, j] += 1.0 / s ** 2
        return dict(F=F, params=params)

    def marginalized_sigmas(self, n_ratio: float = 1.0, **kw) -> Dict[str, float]:
        """sigma(alpha_par), sigma(alpha_perp), rho: nuisances fixed and marginalized."""
        out = self.nuisance_fisher(n_ratio, **kw)
        F = out["F"]
        res = {}
        for tag, C in (("fixed", np.linalg.inv(F[:2, :2])), ("marg", np.linalg.inv(F)[:2, :2])):
            s = np.sqrt(np.diag(C))
            res.update({f"sigma_alpha_par_{tag}": float(s[0]),
                        f"sigma_alpha_perp_{tag}": float(s[1]),
                        f"rho_{tag}": float(C[0, 1] / (s[0] * s[1]))})
        return res

    def resurvey(self, coverage_hist, coverage_hist_B, area_deg2, qso_counts) -> "LyaForecast":
        """The same forecast on a different survey: one sky patch, say.

        Replaces the sightline coverage (regions A and B, on this forecast's z and
        log10 P_N bins), the area and the quasar counts per redshift bin, and
        recomputes what depends on them. The cosmology, P_1D and nuisances are
        shared, so this costs only the Fisher sums. Fisher matrices of disjoint
        patches add.
        """
        import copy
        from dataclasses import replace

        new = copy.copy(self)
        new.inp = replace(self.inp, coverage_hist=np.asarray(coverage_hist, float),
                          coverage_hist_B=np.asarray(coverage_hist_B, float),
                          area_deg2=float(area_deg2), qso_counts=np.asarray(qso_counts, float))
        keep = self.inp.coverage_hist.sum(1) > 0
        new._hist, new._hist_B = new.inp.coverage_hist[keep], new.inp.coverage_hist_B[keep]
        scale = new.inp.area_deg2 / self.inp.area_deg2
        new.a_perp, new.volume = self.a_perp * scale, self.volume * scale
        new._nQ = new._qso_density()
        new._neff1 = {}
        return new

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

    def effective_nbarP(self, z: float = Z_EFF, k: float = 0.14, mu: float = 0.6,
                        n_ratio: float = 1.0) -> float:
        """Font-Ribera+2014's x: forest signal over noise power, P_FF / N_FF, at one mode."""
        i = int(np.argmin(np.abs(self.z - z)))
        ik = int(np.argmin(np.abs(self.k - k)))
        imu = int(np.argmin(np.abs(self.mu - mu)))
        plin = self._g2[i] * (self._pnw[ik] + self._wig[ik])
        mu, kpar = self.mu[imu], abs(self.k[ik] * self.mu[imu])
        aF = self.b_F[i] * (1 + self.beta_F[i] * mu ** 2)
        if self.hcd_fiducial:
            h = self._hcd_kw(i)
            aF += h["b_hcd"] * np.exp(-h["l_hcd"] * kpar) * (1 + h["beta_hcd"] * mu ** 2)
        pF = aF ** 2 * plin
        noise = self._p1d_r[i, ik, imu] / self.n_eff(n_ratio)[i, ik, imu]
        return float(pF / noise)


# ---------------------------------------------------------------- deployable table
# The model-file vocabulary is util's (MODEL_KINDS, MODEL_OUTPUTS); a Lya table
# is kind "table" with output "absolute" (the forecast's own sigma and rho, as the
# other tracers' emulators give) or "ratio_to_nominal" (to rescale a reference block).
TABLE_KIND = "table"
ABSOLUTE_TARGETS = ("sigma_DH_over_rd", "sigma_DM_over_rd", "rho_DH_DM")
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
    # Absolute sigma(D/r_d) at DESI's Lya z_eff, where the data vector is evaluated.
    c = forecast.cosmo
    rd = float(c.rs_drag)
    dh = _C_KMS / (100 * float(c.efunc(Z_EFF))) / rd
    dm = float(c.comoving_angular_distance(Z_EFF)) / rd
    absolute = np.array([[s["sigma_alpha_par"] * dh, s["sigma_alpha_perp"] * dm, s["rho"]] for s in rows])
    return dict(n_ratio=r, values=vals, absolute=absolute, nominal=nom,
                DH_over_rd=dh, DM_over_rd=dm, hrdrag=rd)


def write_table(path, forecast: Optional[LyaForecast] = None, n_ratio: Optional[np.ndarray] = None,
                provenance: str = "", output: str = "absolute") -> Dict:
    """Write the self-describing Lya_QSO table bedcosmo loads in place of a checkpoint.

    Keys a consumer must honor: `kind` ("table"), `output`, `param_names`
    (["N_tracers"]), `n_nominal` (N = n_ratio * n_nominal, the release's count),
    `data_release`, `target_names`, and the grid `log_n_ratio`/`values`.

    output "absolute": sigma(D_H/r_d), sigma(D_M/r_d) and their correlation at DESI's
    Lya z_eff = 2.33, the forecast's own errors, as the other tracers' emulators give
    them. `hrdrag` is the fiducial h r_d [Mpc/h] they are in units of; sigma(D/r_d)
    scales exactly as 1/(h r_d) at fixed shape, so a consumer at another h r_d
    multiplies by hrdrag / its h r_d.

    output "ratio_to_nominal": multiply a reference covariance's sigma_DH, sigma_DM by
    the two ratios and add delta_rho to its correlation.
    """
    if output not in ("absolute", "ratio_to_nominal"):
        raise ValueError(f"unknown table output {output!r}")
    forecast = LyaForecast() if forecast is None else forecast
    t = ratio_table(forecast, n_ratio)
    nom = t["nominal"]
    absolute = output == "absolute"
    out = dict(
        kind=np.str_(TABLE_KIND), output=np.str_(output), tracer_bin=np.str_("Lya_QSO"),
        param_names=np.array(["N_tracers"]),
        target_names=np.array(ABSOLUTE_TARGETS if absolute else RATIO_TARGETS),
        n_nominal=np.float64(N_QSO_TRACERS[forecast.data_release]),
        data_release=np.str_(forecast.data_release), log_n_ratio=np.log(t["n_ratio"]),
        values=t["absolute"] if absolute else t["values"],
        z_eff=np.float64(Z_EFF), hrdrag=np.float64(t["hrdrag"]),
        DH_over_rd=np.float64(t["DH_over_rd"]), DM_over_rd=np.float64(t["DM_over_rd"]),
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
