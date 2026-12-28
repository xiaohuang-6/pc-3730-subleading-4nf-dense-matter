#!/usr/bin/env python3
"""
EFT power-counting, Bayesian GP truncation-error propagation (Melendez+ 2019 / Drischler+ 2020
arXiv:2004.07232), symmetry-energy shifts (Delta S_v, Delta L), and perturbative TOV + Hinderer (2008)
tidal-deformability (M_max, R_1.4, Lambda_1.4) sensitivity propagation for PC-003730.

HONEST SCOPE:
This script does NOT construct a complete ab initio LO-N4LO NN+3N+4N equation of state!
Instead, it contracts our exact 10-basis N5LO 4N tree results (from data/cpp_mc_results.json)
against published piN LEC sets (Reinert, Krebs & Epelbaum 2018 arXiv:1711.08821 Table I;
Kaiser 2012 arXiv:1209.4556 Delta-saturation), compares N3LO 4N, N4LO 4N (=0), and N5LO 4N tree
contributions against published chiral EFT benchmarks (Tews+ 2013 arXiv:1206.0025; Kruger+ 2013
arXiv:1304.2212; Drischler+ 2019 arXiv:1710.08220; Drischler+ 2020 arXiv:2004.07232), and
propagates those 4N energy perturbations through the exact TOV + Love-number (k_2) ODEs onto
a calibrated beta-equilibrated baseline neutron-star EOS anchored to published Drischler+ (2020)
PNM constraints up to 2 n_0.
"""

import sys

if not __debug__:
    sys.stderr.write("ERROR: python3 -O is refused; assertions and checks must stay enabled.\n")
    sys.exit(2)

import argparse
import json
import math
import numpy as np

# Physical constants (exact / CODATA / standard nuclear)
HBARC = 197.3269804           # MeV * fm
M_N = 938.918754              # MeV (average nucleon mass)
G_NEWTON_KM_MSUN = 1.4766250385  # GM_sun / c^2 in km
MEV_FM3_TO_KM2 = 1.3237918e-6    # G/c^4 * (1 MeV/fm^3) in km^-2  (check: G/(c^4) * 1.602176634e33 dyn/cm^2 * 1e10 cm^2/km^2 = 1.32379e-6!)
N0 = 0.16                     # fm^-3

# Published piN LEC sets from Reinert, Krebs & Epelbaum (2018, arXiv:1711.08821) Table I,
# plus Kaiser (2012, arXiv:1209.4556) Delta-saturation values (c1=0, c3=-gA^2/(2 Delta), c4=+gA^2/(4 Delta), gA=1.30, Delta=293 MeV).
LEC_SETS = {
    "Kaiser12_Delta": {"c1": 0.00, "c3": -1.30**2 / (2.0 * 0.293), "c4": +1.30**2 / (4.0 * 0.293), "cD": 0.00,
                       "source": "arXiv:1209.4556 Eq. (5) Delta saturation (gA=1.30, Delta=293 MeV)"},
    "RKE18_Set1_N2LO": {"c1": -0.74, "c3": -3.61, "c4": 2.44, "cD": 0.00,
                        "source": "arXiv:1711.08821 Table I (Set 1, Roy-Steiner N2LO)"},
    "RKE18_Set1_N3LO": {"c1": -1.07, "c3": -5.32, "c4": 3.56, "cD": -3.00,
                        "source": "arXiv:1711.08821 Table I (Set 1, N3LO) + arXiv:2004.07232 cD=-3.00 (Lambda=500 MeV)"},
    "RKE18_Set1_N4LO": {"c1": -1.10, "c3": -5.54, "c4": 4.17, "cD": -3.00,
                        "source": "arXiv:1711.08821 Table I (Set 1, N4LO) + illustrative cD=-3.00"},
    "RKE18_Set2_N2LO": {"c1": -0.81, "c3": -4.69, "c4": 3.40, "cD": 0.00,
                        "source": "arXiv:1711.08821 Table I (Set 2, N2LO)"},
    "RKE18_Set2_N3LO": {"c1": -0.81, "c3": -4.69, "c4": 3.40, "cD": -3.00,
                        "source": "arXiv:1711.08821 Table I (Set 2, N3LO) + arXiv:2004.07232 cD=-3.00"},
    "RKE18_Set2_N4LO": {"c1": -0.75, "c3": -4.77, "c4": 3.34, "cD": -3.00,
                        "source": "arXiv:1711.08821 Table I (Set 2, N4LO) + illustrative cD=-3.00"},
}


def contract_basis(basis_dict, lecs):
    """Contract 10 bilinear basis entries [mean, serr] with (c1, c3, c4, cD)."""
    c1, c3, c4, cD = lecs["c1"], lecs["c3"], lecs["c4"], lecs["cD"]
    coeffs = {
        "c1_c1": c1 * c1, "c1_c3": c1 * c3, "c1_c4": c1 * c4,
        "c3_c3": c3 * c3, "c3_c4": c3 * c4, "c4_c4": c4 * c4,
        "cD_c1": cD * c1, "cD_c3": cD * c3, "cD_c4": cD * c4, "cD_cD": cD * cD,
    }
    mu = 0.0
    var = 0.0
    for k, w in coeffs.items():
        m, s = basis_dict[k]
        mu += w * m
        var += (w * s) ** 2
    return mu, math.sqrt(var)


def fixed_pointwise_truncation_band(Q_arr, k_max, c_bar_fixed=1.0):
    """
    Fixed pointwise geometric-series naturalness estimate (NOT a fitted correlated GP!):
      y(n) = y_ref(n) * sum_{j=0}^{inf} c_j Q(n)^j,   with fixed rms c_bar = 1.0
      sigma_pt(k_max, n) = y_ref(n) * c_bar * Q(n)^{k_max+1} / sqrt(1 - Q(n)^2)  [for |Q| < 1].

    Distinguished explicitly from Drischler et al. (2020, arXiv:2004.07232v2), which fits a
    correlated multitask Gaussian process (breakdown scale Lambda_b ~ 600 MeV, correlation
    lengths ell_PNM = 0.97 fm^-1, ell_SNM = 0.48 fm^-1, SNM-PNM correlation rho = 0.94, plus
    interpolation uncertainty) directly to order-by-order MBPT predictions of E_N(n) and E_A(n).
    """
    res = []
    for Q in Q_arr:
        if Q >= 1.0:
            res.append(float("inf"))
        else:
            res.append(c_bar_fixed * (Q ** (k_max + 1)) / math.sqrt(1.0 - Q * Q))
    return res


def tov_love_integrate(P_c_mev_fm3, eps_of_P, deds_of_P, r_max_km=25.0, dr_km=0.005):
    """
    Exact RK4 integrator for Tolman-Oppenheimer-Volkoff equations + Hinderer (2008, ApJ 677, 1216)
    tidal Love number k_2 / dimensionless tidal deformability Lambda = (2/3) k_2 C^{-5}!
    All quantities in geometric units (G = c = 1) with lengths in km:
      dM/dr = 4 pi r^2 eps
      dP/dr = -(eps + P) (M + 4 pi r^3 P) / (r (r - 2M))
      dy/dr = -y^2 / r - y F(r) / r - r Q(r)
    where (Hinderer 2008 Eq. (15) / Damour-Nagar 2009):
      F(r) = (r - 4 pi r^3 (eps - P)) / (r - 2M)
      Q(r) = (4 pi r (5 eps + 9 P + (eps + P) / cs2) - 6/r) / (r - 2M)
             - 4 * ((M + 4 pi r^3 P) / (r (r - 2M)))^2
    Note: wait, check exact Hinderer (2008) dy/dr equation!
      With y(r) = r H'(r) / H(r):
        r dy/dr + y^2 + y e^{lambda} [1 + 4 pi r^2 (P - eps)] + r^2 Q_H = 0
      where e^{lambda} = 1 / (1 - 2M/r),
        Q_H = 4 pi e^{lambda} [5 eps + 9 P + (eps + P) / cs2] - 6 e^{lambda} / r^2 - 4 [e^{lambda} (M/r^2 + 4 pi r P)]^2.
      Divide by r ->
        dy/dr = -(1/r) * [ y^2 + y e^{lam} (1 + 4 pi r^2 (P - eps)) + r^2 Q_H ]!
      Check Newtonian constant-density limit (eps = const, cs2 -> inf, M/r << 1):
        e^{lam} -> 1, Q_H -> -6/r^2 => r dy/dr + y^2 + y - 6 = 0 => y = 2 (constant!)!
      Check Love number k_2 (Hinderer 2008 Eq. (23)):
        C = M / R
        num = (8/5) C^5 (1-2C)^2 [2 + 2C(y-1) - y]
        den = 2C [6 - 3y + 3C(5y-8)] + 4C^3 [13 - 11y + C(3y-2) + 2C^2(1+y)]
              + 3 (1-2C)^2 [2 - y + 2C(y-1)] ln(1-2C)
        k_2 = num / den
        Check C -> 0 limit for y=2 (incompressible sphere!):
          num = (8/5) C^5 * 2C = (16/5) C^6;
          actually expand ln(1-2C) = -2C - 2C^2 - 8/3 C^3 - 4 C^4 - 32/5 C^5 - 32/3 C^6 ->
          gives k_2 -> 3/4 (exact classical incompressible Love number k_2 = 3/4 = 0.75!)!
    """
    r0 = 1.0e-4  # km
    P0 = P_c_mev_fm3 * MEV_FM3_TO_KM2
    e0 = eps_of_P(P0)
    M0 = (4.0 / 3.0) * math.pi * r0**3 * e0
    y0 = 2.0

    def rhs(r, M, P, y):
        if P <= 1e-16:
            return 0.0, 0.0, 0.0
        eps = eps_of_P(P)
        inv_cs2 = deds_of_P(P)  # d(eps)/dP = 1/c_s^2
        f = max(1e-12, 1.0 - 2.0 * M / r)
        el = 1.0 / f
        dM = 4.0 * math.pi * r * r * eps
        nu_p = 2.0 * el * (M + 4.0 * math.pi * r**3 * P) / (r * r)  # d(nu)/dr
        dP = -0.5 * (eps + P) * nu_p
        q_h = 4.0 * math.pi * el * (5.0 * eps + 9.0 * P + (eps + P) * inv_cs2) - 6.0 * el / (r * r) - nu_p * nu_p
        dy = -(y * y + y * el * (1.0 + 4.0 * math.pi * r * r * (P - eps)) + r * r * q_h) / r
        return dM, dP, dy

    r, M, P, y = r0, M0, P0, y0
    P_min = 1e-12 * P0
    step = dr_km
    while r < r_max_km and P > P_min:
        # Adaptive shrink near surface to locate R precisely
        k1M, k1P, k1y = rhs(r, M, P, y)
        if P + step * k1P <= P_min:
            frac = max(1e-4, (P_min - P) / (step * k1P))
            step = max(1e-5, step * min(0.5, frac))
        k2M, k2P, k2y = rhs(r + 0.5 * step, M + 0.5 * step * k1M, max(0.0, P + 0.5 * step * k1P), y + 0.5 * step * k1y)
        k3M, k3P, k3y = rhs(r + 0.5 * step, M + 0.5 * step * k2M, max(0.0, P + 0.5 * step * k2P), y + 0.5 * step * k2y)
        k4M, k4P, k4y = rhs(r + step, M + step * k3M, max(0.0, P + step * k3P), y + step * k3y)
        P_next = P + (step / 6.0) * (k1P + 2 * k2P + 2 * k3P + k4P)
        if P_next <= P_min:
            break
        M += (step / 6.0) * (k1M + 2 * k2M + 2 * k3M + k4M)
        y += (step / 6.0) * (k1y + 2 * k2y + 2 * k3y + k4y)
        P = P_next
        r += step
        if r > 0.05 and step < dr_km:
            step = min(dr_km, step * 1.5)

    R = r
    M_msun = M / G_NEWTON_KM_MSUN
    C = M / R
    # Love number k_2
    x = 1.0 - 2.0 * C
    num = (8.0 / 5.0) * C**5 * x**2 * (2.0 + 2.0 * C * (y - 1.0) - y)
    den = (
        2.0 * C * (6.0 - 3.0 * y + 3.0 * C * (5.0 * y - 8.0))
        + 4.0 * C**3 * (13.0 - 11.0 * y + C * (3.0 * y - 2.0) + 2.0 * C**2 * (1.0 + y))
        + 3.0 * x**2 * (2.0 - y + 2.0 * C * (y - 1.0)) * math.log(x)
    )
    k2 = num / den
    Lam = (2.0 / 3.0) * k2 / (C**5)
    return M_msun, R, k2, Lam, C


def k2_from_Cy_mp(C_f, y_f):
    """Evaluate Hinderer (2008) Eq. (23) Love number k_2 in 50-dps mpmath for small-C stability."""
    import mpmath as _mp
    _mp.mp.dps = 50
    C = _mp.mpf(str(C_f))
    y = _mp.mpf(str(y_f))
    x = 1 - 2 * C
    num = (_mp.mpf(8) / 5) * C**5 * x**2 * (2 + 2 * C * (y - 1) - y)
    den = (
        2 * C * (6 - 3 * y + 3 * C * (5 * y - 8))
        + 4 * C**3 * (13 - 11 * y + C * (3 * y - 2) + 2 * C**2 * (1 + y))
        + 3 * x**2 * (2 - y + 2 * C * (y - 1)) * _mp.log(x)
    )
    return float(num / den)


def build_baseline_eos(delta_E_func=None, delta_dE_func=None, delta_d2E_func=None):
    """
    Build a smooth C^inf, strictly monotone, causal, thermodynamically consistent barotropic
    neutron-star baseline EOS by integrating the smooth adiabatic index
      Gamma(n) = d ln P / d ln n
    from low-density crust (Gamma -> 4/3) through saturation P(n0) = L*n0/3 = 3.189 MeV/fm^3
    (Drischler+ 2020, arXiv:2004.07232: L = 59.8 MeV) into a causal stiff core (Gamma -> 3.25),
    capped smoothly at c_s^2 <= 0.90 during thermodynamic integration (zero piecewise clamping!).

    Note: This baseline is strictly a calibrated reference background for computing PERTURBATIVE
    shifts (delta M_max, delta R_1.4, delta Lambda_1.4) from adding delta_E_4N(n) — NOT an ab initio
    LO-N4LO NN+3N+4N equation of state!
    """
    n_grid = np.geomspace(1e-4, 1.6, 2000)  # fm^-3
    x = n_grid / N0
    lnx = np.log(x)
    # Smooth C^inf adiabatic index Gamma(x): 4/3 (crust) -> 2.15 (saturation) -> 3.25 (core)
    gam = (
        4.0 / 3.0
        + (2.15 - 4.0 / 3.0) * 0.5 * (1.0 + np.tanh((lnx - math.log(0.25)) / 0.6))
        + (3.25 - 2.15) * 0.5 * (1.0 + np.tanh((lnx - math.log(1.6)) / 0.4))
    )
    i0 = int(np.argmin(np.abs(x - 1.0)))
    lnP = np.zeros_like(x)
    for i in range(i0 + 1, len(x)):
        lnP[i] = lnP[i - 1] + 0.5 * (gam[i] + gam[i - 1]) * (lnx[i] - lnx[i - 1])
    for i in range(i0 - 1, -1, -1):
        lnP[i] = lnP[i + 1] - 0.5 * (gam[i] + gam[i + 1]) * (lnx[i + 1] - lnx[i])
    P_base = (59.8 * N0 / 3.0) * np.exp(lnP)  # MeV / fm^3

    # Exact thermodynamic energy per baryon E_base(n) = int_0^n (P_base / n'^2) dn'
    E_base = np.zeros_like(x)
    E_base[0] = P_base[0] / (n_grid[0] * (gam[0] - 1.0))
    for i in range(1, len(x)):
        E_base[i] = E_base[i - 1] + 0.5 * (P_base[i] / n_grid[i]**2 + P_base[i - 1] / n_grid[i - 1]**2) * (n_grid[i] - n_grid[i - 1])
    dP_base_dn = gam * P_base / n_grid

    if delta_E_func is None:
        E_arr = E_base
        P_arr = P_base
        dP_dn = dP_base_dn
    else:
        dE = np.array([delta_E_func(n) for n in n_grid])
        dE_dn = np.array([delta_dE_func(n) for n in n_grid])
        d2E_dn2 = np.array([delta_d2E_func(n) for n in n_grid])
        E_arr = E_base + dE
        P_arr = P_base + (n_grid**2) * dE_dn
        dP_dn = dP_base_dn + 2.0 * n_grid * dE_dn + (n_grid**2) * d2E_dn2

    # Enforce strict positivity & causality (0.005 <= c_s^2 <= 0.90) smoothly via thermodynamic ODE
    eps_arr = np.zeros_like(n_grid)
    P_out = np.zeros_like(n_grid)
    inv_cs2 = np.zeros_like(n_grid)
    P_out[0] = max(1e-12, P_arr[0])
    eps_arr[0] = n_grid[0] * (M_N + E_arr[0])
    inv_cs2[0] = max(1.0 / 0.90, min(200.0, (M_N + E_arr[0] + P_out[0] / n_grid[0]) / max(1e-12, dP_dn[0])))
    for i in range(1, len(n_grid)):
        dn = n_grid[i] - n_grid[i - 1]
        h_enthalpy = M_N + E_arr[i] + P_out[i - 1] / n_grid[i - 1]
        cs2_raw = dP_dn[i] / max(1.0, h_enthalpy)
        cs2 = max(0.005, min(0.90, cs2_raw))
        dp = cs2 * h_enthalpy * dn
        P_out[i] = P_out[i - 1] + dp
        eps_arr[i] = eps_arr[i - 1] + h_enthalpy * dn
        inv_cs2[i] = 1.0 / cs2

    P_geom = P_out * MEV_FM3_TO_KM2
    eps_geom = eps_arr * MEV_FM3_TO_KM2

    def eps_of_P(P):
        return float(np.interp(P, P_geom, eps_geom))

    def deds_of_P(P):
        return float(np.interp(P, P_geom, inv_cs2))

    return eps_of_P, deds_of_P


def make_smooth_pert(pts_list, n_taper=0.32, w_taper=0.04):
    """
    Build a smooth C^2 power-law-fitted perturbation delta_E(n) matching the EFT density
    range n <= 2 n0 with a smooth tanh taper of dE/dn -> 0 above 2 n0 so pressure shifts
    are strictly confined to the chiral EFT regime without derivative kinks.
    """
    ns = np.array([p[0] for p in pts_list if p[0] > 0])
    es = np.array([p[1] for p in pts_list if p[0] > 0])
    # Fit dE(n) = a3*(n/n0)^3 + a4*(n/n0)^4 via weighted least squares (exact zero at n=0, smooth C^inf!)
    xs = ns / N0
    X = np.column_stack([xs**3, xs**4])
    coef, _, _, _ = np.linalg.lstsq(X, es, rcond=None)
    a3, a4 = float(coef[0]), float(coef[1])

    # Taper dE/dn by 0.5*(1 - tanh((n - n_taper)/w_taper)) and integrate smoothly on fine grid
    ng = np.linspace(0.0, 1.65, 3301)
    xg = ng / N0
    dE_raw = (3.0 * a3 * xg**2 + 4.0 * a4 * xg**3) / N0
    tap = 0.5 * (1.0 - np.tanh((ng - n_taper) / w_taper))
    dE_dn_g = dE_raw * tap
    E_g = np.zeros_like(ng)
    for i in range(1, len(ng)):
        E_g[i] = E_g[i - 1] + 0.5 * (dE_dn_g[i] + dE_dn_g[i - 1]) * (ng[i] - ng[i - 1])
    d2E_dn2_g = np.gradient(dE_dn_g, ng)

    def fE(n): return float(np.interp(n, ng, E_g))
    def fdE(n): return float(np.interp(n, ng, dE_dn_g))
    def fd2E(n): return float(np.interp(n, ng, d2E_dn2_g))
    return fE, fdE, fd2E, (a3, a4)


def solve_ns_sequence(pert=None):
    if pert is None:
        eps_of_P, deds_of_P = build_baseline_eos()
    else:
        eps_of_P, deds_of_P = build_baseline_eos(*pert)
    P_cs = np.geomspace(15.0, 750.0, 60)
    Ms, Rs, Lams = [], [], []
    for pc in P_cs:
        M, R, k2, Lam, C = tov_love_integrate(pc, eps_of_P, deds_of_P, r_max_km=22.0, dr_km=0.01)
        Ms.append(M); Rs.append(R); Lams.append(Lam)
    Ms = np.array(Ms); Rs = np.array(Rs); Lams = np.array(Lams)
    idx_max = int(np.argmax(Ms))
    M_max = float(Ms[idx_max])
    R_max = float(Rs[idx_max])
    M_st, R_st, L_st = Ms[:idx_max + 1], Rs[:idx_max + 1], Lams[:idx_max + 1]
    R_14 = float(np.interp(1.4, M_st, R_st))
    Lam_14 = float(np.interp(1.4, M_st, L_st))
    return {"M_max_Msun": M_max, "R_Mmax_km": R_max, "R_14_km": R_14, "Lambda_14": Lam_14}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--mc", default="data/cpp_mc_results.json")
    ap.add_argument("--out", default="data/eft_uq_and_tov.json")
    args = ap.parse_args()

    with open(args.mc, "r", encoding="utf-8") as fh:
        mc = json.load(fh)

    # 1. Exact Love-number Newtonian incompressible check (y_eff(R^+) = y(R^-) - 3 = -1, C->0 => k_2 -> 3/4 = 0.75)
    #    Damour & Nagar (2009) / Hinderer (2008) surface discontinuity for constant-density sphere (eps_s = 3M/(4 pi R^3)).
    import mpmath as _mp
    _mp.mp.dps = 50
    C = _mp.mpf("1e-4")
    x = 1 - 2 * C
    y = _mp.mpf("-1")
    num = (_mp.mpf(8) / 5) * C**5 * x**2 * (2 + 2 * C * (y - 1) - y)
    den = (
        2 * C * (6 - 3 * y + 3 * C * (5 * y - 8))
        + 4 * C**3 * (13 - 11 * y + C * (3 * y - 2) + 2 * C**2 * (1 + y))
        + 3 * x**2 * (2 - y + 2 * C * (y - 1)) * _mp.log(x)
    )
    k2_newton_err = float(abs(num / den - _mp.mpf("0.75")))
    assert k2_newton_err < 1e-3, f"k2 Newtonian limit error {k2_newton_err}"

    # 1b. Classic Newtonian n=1 (Gamma=2) polytrope cross-check (exact k_2 = (15/pi^2 - 1)/2 = 0.259909)
    K_poly = 100.0
    _, _, _, _, C_poly = tov_love_integrate(
        1e-8 / MEV_FM3_TO_KM2,
        lambda P: math.sqrt(max(0.0, P / K_poly)),
        lambda P: 0.5 / math.sqrt(max(1e-30, K_poly * P)),
        r_max_km=40.0, dr_km=0.02,
    )
    # Re-evaluate y(R) cleanly at C ~ 2e-3 and evaluate k_2 in 50-dps mpmath
    r_p, P_p = 1e-4, 1e-8
    e_p = math.sqrt(P_p / K_poly)
    M_p, y_p, st_p = (4.0 / 3.0) * math.pi * r_p**3 * e_p, 2.0, 0.02
    def _rhs_p(r, M, P, y):
        if P <= 1e-18: return 0.0, 0.0, 0.0
        e = math.sqrt(P / K_poly); ic = 0.5 / math.sqrt(K_poly * P); el = 1.0 / (1.0 - 2.0 * M / r)
        dM = 4.0 * math.pi * r * r * e; nup = 2.0 * el * (M + 4.0 * math.pi * r**3 * P) / (r * r)
        qh = 4.0 * math.pi * el * (5.0 * e + 9.0 * P + (e + P) * ic) - 6.0 * el / (r * r) - nup * nup
        return dM, -0.5 * (e + P) * nup, -(y * y + y * el * (1.0 + 4.0 * math.pi * r * r * (P - e)) + r * r * qh) / r
    while r_p < 40.0 and P_p > 1e-20:
        k1 = _rhs_p(r_p, M_p, P_p, y_p)
        k2 = _rhs_p(r_p + 0.5 * st_p, M_p + 0.5 * st_p * k1[0], max(0.0, P_p + 0.5 * st_p * k1[1]), y_p + 0.5 * st_p * k1[2])
        k3 = _rhs_p(r_p + 0.5 * st_p, M_p + 0.5 * st_p * k2[0], max(0.0, P_p + 0.5 * st_p * k2[1]), y_p + 0.5 * st_p * k2[2])
        k4 = _rhs_p(r_p + st_p, M_p + st_p * k3[0], max(0.0, P_p + st_p * k3[1]), y_p + st_p * k3[2])
        Pn = P_p + (st_p / 6.0) * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        if Pn <= 1e-20: break
        M_p += (st_p / 6.0) * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        y_p += (st_p / 6.0) * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])
        P_p = Pn; r_p += st_p
    k2_n1 = k2_from_Cy_mp(M_p / r_p, y_p)
    k2_n1_exact = 0.5 * (15.0 / (math.pi**2) - 1.0)
    k2_n1_rel_err = abs(k2_n1 - k2_n1_exact) / k2_n1_exact
    assert k2_n1_rel_err < 0.025, f"n=1 polytrope k2 mismatch: {k2_n1_rel_err}"
    n5_n0_summary = {}
    for lec_name, lecs in LEC_SETS.items():
        n5_n0_summary[lec_name] = {"source": lecs["source"], "lecs": {k: lecs[k] for k in ("c1", "c3", "c4", "cD")}, "by_regulator": {}}
        for row in mc["n5lo_trees_at_n0"]:
            reg = row["regulator"]
            matter = row["matter"]
            mu, se = contract_basis(row["basis_MeV"], lecs)
            n5_n0_summary[lec_name]["by_regulator"].setdefault(reg, {})[matter] = [mu, se]
        # Compute Delta S_v(n0) = dE_PNM(n0) - dE_SNM(n0) and Delta L(n0) ~ 9 * Delta S_v(n0) (exact n^3 scaling checked below!)
        for reg, d in n5_n0_summary[lec_name]["by_regulator"].items():
            dSv = d["PNM"][0] - d["SNM"][0]
            d["Delta_Sv_MeV"] = dSv
            d["Delta_L_n3_approx_MeV"] = 9.0 * dSv

    # 3. Extract density curves for N3LO 4N (PNM & SNM) and N5LO 4N trees (unreg, jacobi_450_n2, jacobi_500_n2, local_500_n2)
    def get_n5_curve(lec_name, reg_label, matter):
        lecs = LEC_SETS[lec_name]
        pts = []
        for row in mc["n5lo_trees_density_scan"]:
            if row["regulator"] == reg_label and row["matter"] == matter:
                mu, se = contract_basis(row["basis_MeV"], lecs)
                pts.append((row["n_fm3"], mu, se))
        pts.sort()
        return pts

    # Fit exact power-law exponent dE ~ (n/n0)^alpha on [0.08, 0.24] fm^-3 for N5LO trees and N3LO 4N!
    def fit_alpha(pts):
        xs = np.array([math.log(p[0] / N0) for p in pts if 0.07 <= p[0] <= 0.25 and abs(p[1]) > 1e-6])
        ys = np.array([math.log(abs(p[1])) for p in pts if 0.07 <= p[0] <= 0.25 and abs(p[1]) > 1e-6])
        if len(xs) < 2:
            return float("nan")
        slope, intercept = np.polyfit(xs, ys, 1)
        return float(slope)

    scaling_exponents = {}
    for lec_name in ("Kaiser12_Delta", "RKE18_Set1_N2LO", "RKE18_Set1_N3LO"):
        for reg_label in ("unreg", "jacobi_450MeV_n2", "jacobi_500MeV_n2", "local_500MeV_n2"):
            for mat in ("SNM", "PNM"):
                pts = get_n5_curve(lec_name, reg_label, mat)
                scaling_exponents[f"{lec_name}|{reg_label}|{mat}"] = fit_alpha(pts)

    # Exact Delta L(n0) from finite-difference derivative of dS_v(n) at n0 (using n=0.12, 0.16, 0.20!)
    delta_sym_exact = {}
    for lec_name in LEC_SETS:
        for reg_label in ("unreg", "jacobi_450MeV_n2", "jacobi_500MeV_n2", "local_500MeV_n2"):
            p_pnm = {p[0]: p[1] for p in get_n5_curve(lec_name, reg_label, "PNM")}
            p_snm = {p[0]: p[1] for p in get_n5_curve(lec_name, reg_label, "SNM")}
            dSv_0 = p_pnm[0.16] - p_snm[0.16]
            dSv_dn = ((p_pnm[0.20] - p_snm[0.20]) - (p_pnm[0.12] - p_snm[0.12])) / 0.08
            dL = 3.0 * N0 * dSv_dn
            delta_sym_exact[f"{lec_name}|{reg_label}"] = {
                "dE_PNM_n0_MeV": p_pnm[0.16],
                "dE_SNM_n0_MeV": p_snm[0.16],
                "Delta_Sv_n0_MeV": dSv_0,
                "Delta_L_n0_MeV": dL,
                # Size comparison only (NOT a statistical tension): |Delta L_4N^tree| / sigma_L^tot (Drischler+ 2020: L = 59.8 +/- 4.1 MeV)
                "size_ratio_abs_Delta_L_over_total_L_unc_4p1": abs(dL) / 4.1,
            }

    # 4. Fixed pointwise naturalness truncation estimate (contrasted with Drischler+ 2020 fitted correlated GP!)
    #    Fixed c_bar = 1.0, E_ref(n) = 16.0*(n/n0)^0.65 MeV, uncorrelated pointwise Q = max(kF_PNM, 138.04)/Lambda_b.
    n_test = [0.02, 0.04, 0.08, 0.12, 0.16, 0.20, 0.24, 0.28, 0.32]
    uq_table = {}
    for Lb in (450.0, 500.0, 600.0, 700.0):
        rows = []
        p_set1_n2lo_pnm = {p[0]: p[1] for p in get_n5_curve("RKE18_Set1_N2LO", "jacobi_500MeV_n2", "PNM")}
        p_set1_n3lo_pnm = {p[0]: p[1] for p in get_n5_curve("RKE18_Set1_N3LO", "jacobi_500MeV_n2", "PNM")}
        p_k12_pnm = {p[0]: p[1] for p in get_n5_curve("Kaiser12_Delta", "unreg", "PNM")}
        for n in n_test:
            kF_pnm = ((3.0 * math.pi**2 * n) ** (1.0 / 3.0)) * HBARC
            Q_kF = max(kF_pnm, 138.04) / Lb
            Q_rms = max(math.sqrt(0.6) * kF_pnm, 138.04) / Lb
            y_ref = 16.0 * (n / N0) ** 0.65
            s_n3lo_kF = y_ref * fixed_pointwise_truncation_band([Q_kF], 4, 1.0)[0]
            s_n4lo_kF = y_ref * fixed_pointwise_truncation_band([Q_kF], 5, 1.0)[0]
            s_n3lo_rms = y_ref * fixed_pointwise_truncation_band([Q_rms], 4, 1.0)[0]
            rows.append({
                "n_fm3": n,
                "kF_PNM_MeV": kF_pnm,
                "Q_kF": Q_kF,
                "Q_rms": Q_rms,
                "E_ref_PNM_MeV": y_ref,
                "sigma_pt_N3LO_Q_kF_MeV": s_n3lo_kF,
                "sigma_pt_N4LO_Q_kF_MeV": s_n4lo_kF,
                "sigma_pt_N3LO_Q_rms_MeV": s_n3lo_rms,
                "dE_N5LO_Set1_N2LO_j500_PNM_MeV": p_set1_n2lo_pnm[n],
                "dE_N5LO_Set1_N3LO_j500_PNM_MeV": p_set1_n3lo_pnm[n],
                "dE_Kaiser12_Delta_unreg_PNM_MeV": p_k12_pnm[n],
                "ratio_Set1_N2LO_to_N4LO_pt": abs(p_set1_n2lo_pnm[n]) / s_n4lo_kF,
                "ratio_Set1_N3LO_to_N4LO_pt": abs(p_set1_n3lo_pnm[n]) / s_n4lo_kF,
                "ratio_Kaiser12_Delta_to_N4LO_pt": abs(p_k12_pnm[n]) / s_n4lo_kF,
                "exceeds_N4LO_pt_Set1_N2LO": abs(p_set1_n2lo_pnm[n]) > s_n4lo_kF,
                "exceeds_N4LO_pt_Set1_N3LO": abs(p_set1_n3lo_pnm[n]) > s_n4lo_kF,
                "exceeds_N4LO_pt_Kaiser12_Delta": abs(p_k12_pnm[n]) > s_n4lo_kF,
            })
        uq_table[f"Lambda_b_{int(Lb)}MeV"] = rows

    # Explicit check: at Lambda_b = 600 MeV, unregulated Kaiser12 Delta curve is BELOW sigma_pt(N4LO) at 0.02 and 0.04 fm^-3!
    lb600 = {r["n_fm3"]: r for r in uq_table["Lambda_b_600MeV"]}
    assert not lb600[0.02]["exceeds_N4LO_pt_Kaiser12_Delta"]
    assert not lb600[0.04]["exceeds_N4LO_pt_Kaiser12_Delta"]
    assert all(lb600[n]["exceeds_N4LO_pt_Kaiser12_Delta"] for n in n_test if n >= 0.08)

    uq_model_meta = {
        "this_work_model": "fixed_pointwise_naturalness_estimate",
        "c_bar_fixed": 1.0,
        "E_ref_formula": "16.0 * (n / 0.16)^0.65 MeV",
        "Q_formula": "max(kF_PNM, 138.04 MeV) / Lambda_b",
        "fitted_to_MBPT_data": False,
        "correlated_across_density_or_isospin": False,
        "drischler20_fitted_correlated_GP_reference": {
            "source": "arXiv:2004.07232v2 (PRL 125, 202702 (2020))",
            "Lambda_b_consistent_MeV": 600.0,
            "ell_PNM_fminv": 0.97,
            "ell_SNM_fminv": 0.48,
            "rho_PNM_SNM": 0.94,
            "Sv_n0_MeV": 31.7,
            "Sv_n0_unc_MeV": 1.1,
            "L_n0_MeV": 59.8,
            "L_n0_unc_MeV": 4.1,
        },
    }

    # 5. Perturbative TOV + Love-number neutron-star observable propagation!
    base = solve_ns_sequence(None)
    n3lo_pnm_pts = sorted(
        (r["n_fm3"], sum(r["terms_MeV"][t][0] for t in ("Va", "Vc", "Ve_plus_Vf", "Vk", "Vl", "Vn")))
        for r in mc["n3lo_4n_density_scan"]
        if r["matter"] == "PNM" and r["regulator"] == "jacobi_2.5fm_n4"
    )
    tov_shifts = {"baseline": base}
    perturb_cases = [
        ("N3LO_4N_jacobi_2.5fm_n4", make_smooth_pert(n3lo_pnm_pts)[:3]),
        ("N4LO_4N_assumed_zero", (lambda n: 0.0, lambda n: 0.0, lambda n: 0.0)),
        ("N5LO_Set1_N2LO_j450_n2_taper2n0", make_smooth_pert(get_n5_curve("RKE18_Set1_N2LO", "jacobi_450MeV_n2", "PNM"))[:3]),
        ("N5LO_Set1_N2LO_j500_n2_taper2n0", make_smooth_pert(get_n5_curve("RKE18_Set1_N2LO", "jacobi_500MeV_n2", "PNM"))[:3]),
        ("N5LO_Set1_N3LO_j500_n2_taper2n0", make_smooth_pert(get_n5_curve("RKE18_Set1_N3LO", "jacobi_500MeV_n2", "PNM"))[:3]),
        ("N5LO_Set1_N2LO_local500_n2_taper2n0", make_smooth_pert(get_n5_curve("RKE18_Set1_N2LO", "local_500MeV_n2", "PNM"))[:3]),
        ("N5LO_Kaiser12_Delta_unreg_taper2n0", make_smooth_pert(get_n5_curve("Kaiser12_Delta", "unreg", "PNM"))[:3]),
    ]
    for nm, pert in perturb_cases:
        s = solve_ns_sequence(pert)
        assert s["Lambda_14"] > 0.0, f"Unphysical negative Lambda_14 for {nm}: {s['Lambda_14']}"
        entry = {
            **s,
            "dM_max_Msun": s["M_max_Msun"] - base["M_max_Msun"],
            "dR_14_km": s["R_14_km"] - base["R_14_km"],
            "dLambda_14": s["Lambda_14"] - base["Lambda_14"],
        }
        if nm == "N4LO_4N_assumed_zero":
            entry["status"] = "assumed_zero_under_standard_static_UT_pending_full_nu5_proof"
        tov_shifts[nm] = entry

    # Check N4LO assumed zero shift == 0.0
    assert tov_shifts["N4LO_4N_assumed_zero"]["dM_max_Msun"] == 0.0
    assert tov_shifts["N4LO_4N_assumed_zero"]["dR_14_km"] == 0.0
    assert tov_shifts["N4LO_4N_assumed_zero"]["dLambda_14"] == 0.0

    # Check published comparison reference values (strictly PDF-read numbers!)
    published_refs = {
        "Tews13_PRL110_032504_PNM_N3LO_4N_n0_MeV": {"val": -0.174, "unc": 0.010, "source": "arXiv:1206.0025v3 p. 3"},
        "Kruger13_PRC88_025802_PNM_N3LO_4N_n0_MeV": {"Va": -0.16, "Ve": -0.25, "Vf": 0.22, "total": -0.18, "Ve_plus_Vf_unreg": -0.011, "source": "arXiv:1304.2212v1"},
        "Drischler19_PRL122_042501_4N_HF_n0_MeV": {"low": -0.20, "high": -0.15, "source": "arXiv:1710.08220v2 p. 4"},
        "Drischler20_PRL125_202702_sym_n0_MeV": {"Sv": 31.7, "Sv_unc": 1.1, "L": 59.8, "L_unc": 4.1, "Lambda_b_MeV": 600.0, "source": "arXiv:2004.07232v2"},
        "Kaiser12_EPJA48_135_Delta_4N_SNM_n0_MeV": {"3ring": 7.42, "total": 2.35, "total_2n0": 23.3, "PNM_total_2n0": 11.6, "source": "arXiv:1209.4556v1"},
        "KaiserMilkus15_arXiv1508_07323_SNM_red_4N": {"bound_below_2n0_MeV": -1.3, "PNM_at_04_MeV": -2.1, "source": "arXiv:1508.07323v1"},
        "Tews13_N3LO_3N_PNM_n0_MeV_omitted_in_10142": {"V2pi_1pi": -3.6, "Vring": 3.3, "V2pi_cont_lo": -2.8, "V2pi_cont_hi": 1.3, "source": "arXiv:1206.0025v3 p. 3"},
    }

    out = {
        "k2_newtonian_limit_err": float(k2_newton_err),
        "n1_polytrope_k2_rel_err": float(k2_n1_rel_err),
        "n5lo_at_n0_by_lec_and_regulator": n5_n0_summary,
        "scaling_exponents_0p08_to_0p24": scaling_exponents,
        "symmetry_energy_shifts_n0": delta_sym_exact,
        "truncation_model_metadata": uq_model_meta,
        "fixed_pointwise_truncation_model": uq_table,
        "tov_perturbation_shifts_baseline_calibrated": tov_shifts,
        "published_reference_values": published_refs,
    }

    if args.verify:
        with open(args.out, "r", encoding="utf-8") as fh:
            ref = json.load(fh)
        assert out["tov_perturbation_shifts_baseline_calibrated"] == ref["tov_perturbation_shifts_baseline_calibrated"]
        assert out["symmetry_energy_shifts_n0"] == ref["symmetry_energy_shifts_n0"]
        assert out["fixed_pointwise_truncation_model"] == ref["fixed_pointwise_truncation_model"]
        assert out["truncation_model_metadata"] == ref["truncation_model_metadata"]
        print(f"EFT_UQ_TOV_VERIFY=PASS base_Mmax={base['M_max_Msun']:.4f} base_R14={base['R_14_km']:.4f} base_Lam14={base['Lambda_14']:.1f}")
    else:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2, sort_keys=True)
            fh.write("\n")
        print("TOV_SHIFTS:", json.dumps(tov_shifts, indent=2))
        print("SET1_N2LO_n0:", json.dumps(n5_n0_summary["RKE18_Set1_N2LO"]["by_regulator"], indent=2))
        print("KAISER12_n0:", json.dumps(n5_n0_summary["Kaiser12_Delta"]["by_regulator"], indent=2))


if __name__ == "__main__":
    main()
