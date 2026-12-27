# Subleading Four-Nucleon Forces and Convergence of the Dense-Matter Energy (`PC-003730`)

**Claim scope:** `partial result` (strictly scoped; does **not** construct a complete *ab initio* $\mathrm{LO}$–$\mathrm{N^4LO}$ $NN+3N+4N$ equation of state, nor derive N$^5$LO four-nucleon loop diagrams, short-range 4N contact terms, or sub-subleading $d_i$ contributions).

---

## 1. Prior Work, Open Issue `#10142`, and Scope Clarification

Problem **PC-003730** (*Subleading four-nucleon forces and convergence of the dense-matter energy*; `nuclear` / `hot-and-dense-qcd-matter`, `has_checker: false`) asks to quantify subleading four-nucleon forces (4NFs) and the chiral convergence of dense nuclear and neutron matter.

Prior open submission `OpenRSI-Foundation/physics-commons#10142` (`needs-changes`, author `TianyuCodings`) rightly identified the $\mathrm{N^4LO}$ ($\nu = 5$) vanishing of 4NFs in $\Delta$-less Weinberg counting, but its review identified two blocking shortcomings:

1. Its claimed "LO–N$^4$LO BHF EOS" was incomplete (omitting N$^4$LO pion-exchange structures, retaining only a subset of $Q^4$ NN contacts, approximating N$^4$LO 3NF shifts by a $2.29\%$ rescaling of $c_3, c_4$, and omitting leading N$^3$LO 3N contributions whose PNM Hartree–Fock sizes at $n_0 = 0.16\,\mathrm{fm}^{-3}$ are $V_{2\pi\text{-}1\pi} \approx -3.6\,\mathrm{MeV}$, $V_{\mathrm{ring}} \approx +3.3\,\mathrm{MeV}$, and $V_{2\pi\text{-}\mathrm{cont}} \approx -2.8$ to $+1.3\,\mathrm{MeV}$, `arXiv:1206.0025v3` p. 3).
2. It omitted citation and quantitative reconciliation with Kaiser (`arXiv:1209.4556v1`, EPJA **48**, 135 (2012)), which already evaluated long-range twofold-$\Delta$ and double-$\Delta$ 4NF energies in symmetric nuclear matter (SNM) and pure neutron matter (PNM) ($\bar{E}_{\mathrm{SNM}}(n_0) \approx 2.35\,\mathrm{MeV}$, $\bar{E}_{\mathrm{SNM}}(2n_0) \approx 23.3\,\mathrm{MeV}$, $\bar{E}_{\mathrm{PNM}}(2n_0) \approx 11.6\,\mathrm{MeV}$, scaling roughly as $\rho^3$).

**How this submission addresses both points:**
- We explicitly **withdraw** any claim of a complete *ab initio* $\mathrm{LO}$–$\mathrm{N^4LO}$ EOS and do **not** claim to be the first dense-matter 4NF benchmark.
- We explicitly cite, audit, and quantitatively reproduce **both** the leading N$^3$LO ($\nu = 4$) 4NFs (Epelbaum `nucl-th/0511025v1`, `0710.4250v1`; Tews+ `1206.0025v3`; Krüger+ `1304.2212v1`; Kaiser & Milkus `1508.07323v1`; Drischler+ `1710.08220v2`) **and** Kaiser's (`1209.4556v1`) $\Delta$-induced 4NF benchmarks via independent 80-digit outward-rounded `mpmath.iv` integration and a direct momentum-space ISO C++17 12D operator Monte Carlo engine.
- We isolate strictly the **10-basis tree-level N$^5$LO ($\nu = 6$) 4NF** sector ($c_i c_j$, $c_D c_i$, $c_D^2$) across densities and regulators, compare against published Drischler+ (`2004.07232v2`) Bayesian EFT truncation bands, and propagate perturbative shifts onto a calibrated reference neutron-star EOS (`M_max`, `R_1.4`, `Lambda_1.4`).

---

## 2. Forensic Audit of the Legacy `PC-3730` 32,768-Row Archive

Read-only inspection of the prior exploratory archive (`4` tasks $\times$ `8,192` rows = `32,768` rows; `data/legacy_jobs_audit.json`) together with deterministic quadrature-refinement replay (`src/four_nf_mc.cpp`, `legacy_solve_replay`) establishes five defects:

1. **Trivial density scaling (no genuine 3N or 4N physics):** Every single row across all `32,768` entries satisfies $p = \rho q$, $z = \rho p$, $D = \rho z$ with maximum absolute deviation `1.1476e-11` (the original solver overwrites $p, z, D$ from the pair integral $q$ and discards the higher-body inputs $l, h$).
2. **SNM degeneracy only:** Exclusively uses $g = 4$ ($\rho = 2 k_F^3 / (3\pi^2)$, exchange hole $1 - u^2/4$); zero PNM ($g = 2$) entries.
3. **No chiral physics or energy units:** Uses a scalar Gaussian kernel normalized in $\mathrm{fm}^{-3}$ with no spin, isospin, pion propagator, chiral LECs, or $\mathrm{MeV}$ scale.
4. **Exceeds chiral EFT validity:** $k_F = 0.6 + 2c \in [0.6, 2.6]\,\mathrm{fm}^{-1}$ drives $\rho_{\mathrm{SNM}} \in [0.01461, 1.18719]\,\mathrm{fm}^{-3}$ (`0.091–7.420 n_0`); **`15,164 / 32,768` rows (`46.3%`)** exceed $2 n_0 = 0.32\,\mathrm{fm}^{-3}$.
5. **Code quality issues:** Non-standard `<bits/stdc++.h>`, inner variable shadowing (`int n` vs `double n`), and unused `normal_distribution G()`.

Deterministic refinement replay (`N = 65,536` vs `524,288`) reproduces row 0 of all four tasks to `quad_diff <= 5.70e-15` (e.g., task 0: $q = 0.03968478021525$, $p = 0.005835558845028$, $z = 0.0008581059753659$, $D = 0.0001261825789977$, matching the archive's `0.0058355588452`, `0.00085810597538`, `0.000126182579` to `< 2e-12`).

---

## 3. Exact N$^4$LO ($\nu = 5$) 4NF Vanishing Theorem & Okubo Verification

All symbolic and finite-Fock-space proofs are computed in `src/symbolic_and_okubo.py` and frozen in `data/symbolic_proofs.json` (zero hardcoded verification booleans).

### 3.1 Connected Tree-Level Topology Enumeration (Weinberg Counting)
In Weinberg power counting (`arXiv:nucl-th/0511025v1` Eq. (3); `arXiv:2402.14032` Sec. 4.2 Eq. (4.6), p. 32), a connected $A$-nucleon diagram with $L$ loops and vertex chiral indices $\Delta_v = d_v + n_v/2 - 2$ carries order
$$\nu = -4 + 2A + 2L + \sum_v \Delta_v.$$
At tree level ($L = 0$), every connected graph satisfies the parity and derivative identities
$$I_N + N_\Pi \equiv A + \sum_v \Delta_v \pmod 2,$$
so time-reversal / Hermiticity forbids any connected non-loop potential with odd $A + \sum_v \Delta_v$. Exhaustive enumeration confirms `max_parity_identity_residual = 0` and `max_derivative_identity_residual = 0` across every sector:

| Sector | Order $\nu$ | $\sum \Delta_v$ | Topologies Checked | Parity Survivors |
| :--- | :---: | :---: | :---: | :---: |
| $A=2$ (recoil) | $1$ | $1$ | `1` | **`0`** |
| $A=3$ (static) | $2$ | $0$ | `4` | **`0`** |
| $A=4$ (static, leading) | $4$ (N$^3$LO) | $0$ | `10` | (even; survives) |
| $A=4$ (static, subleading) | $5$ (N$^4$LO) | $1$ | `20` | **`0`** |
| $A=4$ (recoil + $H_T$, subleading) | $5$ (N$^4$LO) | $1$ | `18` (`HT_kin`: `5`, `gA_recoil`: `9`, `WT_recoil`: `3`, `NN3pi_recoil`: `1`) | **`0`** |
| $A=4$ (total N$^4$LO) | $5$ | $1$ | **`38`** | **`0`** |
| $A=4$ ($c_i, c_D, c_E$ trees) | $6$ (N$^5$LO) | $2$ | `15` (`c_E` trees: **`0`**) | (even; survives) |

### 3.2 Finite-Fock-Space Okubo Unitary Transformation Checks
On an explicit base-3 multi-mode canonical pion Fock space $\{|0\rangle, |+q\rangle, |-q\rangle\}$ coupled to 2-, 3-, and 4-nucleon spin-isospin spaces (up to $A=4$ dimension `256`, every $H_r$ verified Hermitian to `< 1e-12`):

- **Controls verified nonzero / exact:** 2N LO OPE residual `4.97e-16`; 3N N$^2$LO $c_1$ exact match error `8.78e-17` (`norm = 0.2067`), $c_4$ `norm = 0.6956`; 4N N$^3$LO $V^a$ connected 4-body norm `0.6419`.
- **Lower-order cancellations:** 2N $\nu=1$ recoil `0.0`; 3N NLO WT `4.86e-17`, $g_A^4$ connected `1.80e-17`; 3N N$^2$LO $c_2$ ($\Pi^2$) static cancellation `1.24e-16`; 2N $H_T$ kinetic-energy insertion in OPE: on-shell **`2.22e-16`**, off-shell **`1.42e-16`**.
- **All 9 N$^4$LO ($\nu = 5$) 4N probes vanish in the connected 4-body sector:** `c1_4gA` (`1.53e-16`), `c2_4gA` (`8.36e-16`), `c3_4gA` (`5.51e-16`), `c4_4gA_noncomm` (`4.48e-16`), `c5_4gA_isobreak` (`1.16e-16`), `cD_3gA_noncomm` (`3.38e-16`), `cD_CT_gA` (`0.0`), `cE_2gA_noncomm` (`0.0`), and `recoil_1overM_Va` (`0.0`). Maximum connected 4-body residual: **`8.36e-16`**. (Repeated order-1 vertices generate disconnected $A \le 3, L \ge 1$ loop pieces where $A + \Delta$ is even, while the strictly connected 4-body part vanishes to machine precision.)
- **N$^5$LO ($\nu = 6$) 4N probes:** `c2_c3` vanishes globally (`max_abs_V = 4.54e-17`), while `c3_c3` (`max_abs_V = 0.2218`), `c1_c3` (`0.0986`), `c4_c4` (`0.2704`, connected 4B spin-isospin trace `0.2704`), `cD_c3` (`0.4647`), and `cD_cD` (`1.8011`) are strictly nonzero. (For `c3_c3`, `c1_c3`, `cD_c3`, `cD_cD`, spectator/scalar vertices carry spin-isospin identity $I_4$, so partial-trace subtraction removes the spin-isospin connected component even though the momentum-space 4-body operator is nonzero.)
- **Epelbaum (2007) footnote 5 sign check:** Comparing `arXiv:nucl-th/0511025v1` Eq. (4) vs `arXiv:0710.4250v1` Eqs. (3.41), (3.56), footnote 5 (p. 19), our Okubo projection reproduces the exact real negative sign coefficient for $V^l$ (`re = -3.761926`, `im = -1.10e-18`, `fit_err = 2.78e-17`). Note honestly that our single-mode `H_CT_01 + H_CT_23` probe for `footnote5_Vn_coeff_2007` vanishes (`re = -4.12e-16`, `fit_err = 6.97e-17`); $V^n$ itself is independently certified directly against Kaiser & Milkus (2015) Eqs. (1), (2), and (4) in Sec. 4 below.

### 3.3 Exact SymPy Pauli Spin-Isospin Theorems
- **Kaiser (2012) Eq. (5) $\Delta$-saturation map:** Exact match between the $\Delta$-less $\pi\pi NN$ vertex and `arXiv:1209.4556v1` Eq. (5) under $c_1 = 0$, $c_3 = -g_A^2/(2\Delta)$, $c_4 = +g_A^2/(4\Delta)$ with **`0`** matrix failures.
- **PNM exact selection rules:** $V^c$ ($\delta$-term `0`, $\epsilon^{abc}$ `0`), $V^l$ ($\epsilon^{abc}$ `0`), $V^k$ (`0` nonzero entries across all `p_2 <-> p_3` paired orbits), $V^n$ (`0` nonzero entries across `(0,1)`, `(2,3)`, and `p_2 <-> p_3`-paired `{0,2}+{0,3}`, `{1,2}+{1,3}` cosets; SNM 2-ring `(2,3,0,1)` trace = `+8`, PNM left+right 2-ring coset sum = `0`), and $c_D$-containing 3N/4N contacts (`A2_pnm * sigma_1 * A2_pnm = 0`, `A01 * sigma_1 * A01 = 0`).
- **Epelbaum (2007) Eq. (3.44) $\alpha$-cancellation & exact PNM/SNM ratios:** Setting $A_f / A_e = 2$ yields $\partial_\alpha(V^e + V^f) = 0$ identically in both SNM and PNM (`snm_orthog = +96 m_\pi^2 p^2 p'^2 / [(m_\pi^2+p^2)^2(m_\pi^2+p'^2)^2]`, `pnm_orthog = -8 m_\pi^2 p^2 p'^2 / [...]`). Dividing the energy-density ratio `-1/12` by $\rho_{\mathrm{PNM}}/\rho_{\mathrm{SNM}} = 1/2$ at equal $k_F$ gives $\bar{E}_{\mathrm{PNM}}/\bar{E}_{\mathrm{SNM}} = \mathbf{-1/6}$, matching Kaiser (2012) Eqs. (1)–(2) to `0.0` in 80-dps `mpmath.iv`. Likewise, N$^5$LO $c_i c_j$ 3-ring Hartree energy-density ratio `1/24` divided by `1/2` gives $\bar{E}_{\mathrm{PNM}}/\bar{E}_{\mathrm{SNM}} = \mathbf{1/12} = (4/27)/(16/9)$, matching Kaiser (2012) Eqs. (6)–(7).
- **Kaiser & Milkus (2015) Class VII Eq. (4) chiral limit:** Direct SymPy integration of Eq. (2) (confirming the PDF-printed coefficient $6x$, not OCR $6x^2$) yields **`-179/10 + 64 ln(2)/5`** (`difference = 0`).

---

## 4. Leading N$^3$LO ($\nu = 4$) 4NFs: 80-dps `mpmath.iv` vs Direct C++17 12D MC

Every equation in `src/interval_quadrature.py` was visually verified directly against rendered PDF PNG pages (catching OCR glitches in `G_S(x)` Eq. (10)/(14) [`4x`, not `4x^2`], `K_T(x)` Eq. (25) [`1/(4x^2), 1/(16x^3)`], `KM Eq. (2)` [`6x`, no `1/(1+4x^2)`], `KM Eq. (12)` [`G_V^2/x`], and `KM Eq. (23)` [`2G_S^2+G_T^2`, `G_T-4G_S`]). Self-checks at `80` dps (`data/mpmath_iv_results.json`):

- $|K_S - K_S^{\mathrm{diff}}| = 2.67\times 10^{-51}$, $|K_T - K_T^{\mathrm{diff}}| = 2.29\times 10^{-53}$ (exact mass-derivative identities).
- Class VII ($V^n$, $C_T = +0.22\,\mathrm{fm}^2$, $g_A = 1.29$, $m_\pi = 135\,\mathrm{MeV}$): `Eq. (4)` = `-0.013985220719024 MeV`, `|Eq. (4) - Eq. (2)| = 4.37e-16 MeV`, chiral limit at $u = 10^6$ relative error `1.97e-6`.
- Ratio Check Kaiser (2012) Eq. (2)/Eq. (1) $+ 1/6$: `0.0`.

### 4.1 Ring-by-Ring Cross-Check at $n_0 = 0.16\,\mathrm{fm}^{-3}$ (`g_A=1.29, m_pi=135 MeV, C_T=+0.22 fm^2`)

| Channel / Ring | `mpmath.iv` (80 dps, MeV) | ISO C++17 12D MC (MeV) | $|\Delta|/\sigma_{\mathrm{MC}}$ |
| :--- | :---: | :---: | :---: |
| $V^a$ SNM 2-ring (KM Eq. 20) | `-0.435982` | `-0.435138 ± 0.000507` | `1.66σ` |
| $V^a$ PNM 2-ring (KM Eq. 21) | `-0.165008` | `-0.165420 ± 0.000382` | `1.08σ` |
| $V^c$ SNM 2-ring (KM Eq. 11) | `+0.305545` | `+0.305453 ± 0.000427` | `0.22σ` |
| $V^k$ SNM 2-ring (KM Eq. 8) | `-0.041602` | `-0.041584 ± 0.000084` | `0.22σ` |
| $V^k$ SNM X-1-ring (KM Eq. 9) | `+0.089765` | `+0.089713 ± 0.000196` | `0.27σ` |
| $V^k$ SNM total (KM Eqs. 8+9) | `+0.048163` | `+0.048130 ± 0.000177` | `0.19σ` |
| $V^k$ SNM total ($C_T=-0.45$) | `-0.098516` | `-0.098413 ± 0.000364` | `0.28σ` |
| $V^l$ SNM X-1-ring (KM Eq. 6) | `-0.046511` | `-0.046318 ± 0.000106` | `1.83σ` |
| $V^n$ SNM 2-ring (KM Eq. 4) | `-0.013985` | `-0.013978 ± 0.000018` | `0.40σ` |
| $V^e+V^f$ SNM (`g_A=1.30` K12 Eqs. 1+3) | `+0.01772 - 0.07094 = -0.05323` | `-0.05169 ± 0.00006` (`g_A=1.29`; scaled `-0.05161`) | `~1.4σ` |
| $V^e+V^f$ PNM (`g_A=1.30` K12 Eqs. 2+4) | `-0.01533 + 0.00469 = -0.01064` | `-0.01026 ± 0.00001` (`g_A=1.29`; scaled `-0.01032`) | `~0.2%` |

*(Note: `K12 Eq. (3)` SNM 1-ring is `-0.070943 ± 0.000106 MeV` and `K12 Eq. (4)` PNM 1-ring is `+0.004687 ± 0.000039 MeV`, evaluated directly by 12D MC in `src/four_nf_mc.cpp`. Scaling $g_A^4$ from `1.30` to `1.29` gives `(1.29/1.30)^4 = 0.9696`.)*

### 4.2 Full N$^3$LO 4N Totals at $n_0 = 0.16\,\mathrm{fm}^{-3}$ (`data/cpp_mc_results.json`, `262,144` samples/point)

| Matter / Regulator ($C_T=+0.22\,\mathrm{fm}^2$) | $m_\pi$ (MeV) | $V^a$ | $V^c$ | $V^e$ | $V^f$ | $V^e+V^f$ | $V^k$ | $V^l$ | $V^n$ | **Total (MeV)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| SNM `unreg` | `135.00` | `-0.2967` | `+0.1935` | `-0.3627` | `+0.3110` | `-0.0517` | `+0.0481` | `-0.0463` | `-0.0140` | **`-0.1671`** |
| SNM `jacobi_2.5fm_n4` | `138.04` | `-0.2858` | `+0.1889` | `-0.3495` | `+0.2993` | `-0.0503` | `+0.0471` | `-0.0456` | `-0.0137` | **`-0.1593`** |
| SNM `jacobi_2.0fm_n4` | `138.04` | `-0.2819` | `+0.1863` | `-0.3450` | `+0.2955` | `-0.0495` | `+0.0464` | `-0.0448` | `-0.0135` | **`-0.1570`** |
| SNM `unreg` ($C_T=-0.45$) | `135.00` | `-0.2971` | `+0.1941` | `-0.3628` | `+0.3112` | `-0.0516` | `-0.0984` | `+0.0952` | `-0.0585` | **`-0.2162`** |
| PNM `unreg` | `135.00` | `-0.1613` | `0` | `-0.2284` | `+0.2182` | `-0.0103` | `-0.0002` | `0` | `0` | **`-0.1717`** |
| PNM `jacobi_2.5fm_n4` | `138.04` | `-0.1531` | `0` | `-0.2175` | `+0.2074` | `-0.0101` | `+0.0001` | `0` | `0` | **`-0.1631`** |
| PNM `jacobi_2.0fm_n4` | `138.04` | `-0.1397` | `0` | `-0.2020` | `+0.1925` | `-0.0095` | `-0.0001` | `0` | `0` | **`-0.1493`** |

**Published literature comparisons:**
- **Tews+ (2013, `arXiv:1206.0025v3` p. 3):** PNM N$^3$LO 4N at $n_0$ = **`-0.174 ± 0.010 MeV`** (our `unreg`: `-0.1717 MeV`; `jacobi_2.5fm_n4`: `-0.1631 MeV`, within `1.09σ`).
- **Krüger+ (2013, `arXiv:1304.2212v1`):** PNM $V^a = -0.16$ (ours: `-0.153`), $V^e = -0.25$ (`-0.217`), $V^f = +0.22$ (`+0.207`), `unreg` $V^e+V^f \approx -0.011$ (`-0.0103 MeV`).
- **Drischler+ (2019, `arXiv:1710.08220v2` p. 4):** N$^3$LO 4N HF **`-(0.150–0.200) MeV`** at $n_0$ in both SNM and PNM (our SNM: `-0.157` to `-0.167 MeV` at $C_T=+0.22$; PNM: `-0.149` to `-0.172 MeV`).
- **Jacobi regulator note (`arXiv:1304.2212v1` Eq. (3)):** The literal text formula $\sum p_i^2 - \sum_{i<j} \mathbf{p}_i\cdot\mathbf{p}_j$ is negative on parallel momenta ($4k^2 - 6k^2 = -2k^2 < 0$); our implementation uses the manifestly positive-definite Galilean-invariant form $Q^2 = \sum_{i=1}^4 (\mathbf{p}_i - \mathbf{p}_{\mathrm{cm}})^2 / (3\Lambda^2)$, tested by `T21` in `src/tamper_suite.py`.

---

## 5. Reconciliation with Kaiser (2012) Twofold-$\Delta$ & Double-$\Delta$ 4N Benchmarks

Using Kaiser's (`arXiv:1209.4556v1`) exact parameters ($g_A = 1.30$, $f_\pi = 92.4\,\mathrm{MeV}$, $m_\pi = 135\,\mathrm{MeV}$, $\Delta = 293\,\mathrm{MeV}$, $c_1 = 0$, $c_3 = -g_A^2/(2\Delta) = -2.8840\,\mathrm{GeV}^{-1}$, $c_4 = +g_A^2/(4\Delta) = +1.4420\,\mathrm{GeV}^{-1}$):

| Case | 3-ring (`iv` / MC, MeV) | 2-ring (`iv` / MC, MeV) | Sec. 3 1-ring (`U+Z` `iv` / total MC, MeV) | Sec. 4 $\Delta\Delta$ (`2r+1r` `iv`, MeV) | Sec. 3 MC + Sec. 4 `iv` | Kaiser (2012) Printed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| SNM $n_0$ | `+7.4279` / `+7.4301 ± 0.0067` | `-6.3197` / `-6.3231 ± 0.0050` | `+0.8571` / `+1.4415 ± 0.0011` | `-0.7166 + 0.5706 = -0.1460` | **`+2.4025 MeV`** | `~2.35 MeV` (`3r`: `7.42`) |
| SNM $2n_0$ | `+73.7287` / `+73.7509 ± 0.0537` | `-63.1855` / `-63.2025 ± 0.0414` | `+8.7631` / `+14.4357 ± 0.0094` | `-7.2973 + 5.9611 = -1.3363` | **`+23.6478 MeV`** | `~23.3 MeV` (`1r`: `14.4`) |
| PNM $n_0$ | `+6.1441` / `+6.1423 ± 0.0045` | `-7.0950` / `-7.0936 ± 0.0067` | `+1.1204` / `+2.2956 ± 0.0030` | `-0.2432 + 0.1230 = -0.1202` | **`+1.2240 MeV`** | — |
| PNM $2n_0$ | `+57.6095` / `+57.6848 ± 0.0336` | `-66.0042` / `-66.0960 ± 0.0572` | `+10.5312` / `+21.2033 ± 0.0271` | `-2.3226 + 1.1645 = -1.1581` | **`+11.6339 MeV`** | `~11.6 MeV` (`1r`: `21.2`) |

In SNM at $n_0$, `(3-ring + 2-ring) / 3-ring = +0.1492 = 1/6.70`, reproducing Kaiser's printed remark *"about 1/7"* (`arXiv:1209.4556v1` p. 10). All 2-ring sums agree between 80-dps `mpmath.iv` and 12D operator MC within `0.02%–0.14%`.

---

## 6. N$^5$LO ($\nu = 6$) Tree-Level 10-Basis Decomposition, UQ, and Perturbative TOV Propagation

### 6.1 Contraction Against Published $\pi N$ LECs (`arXiv:1711.08821` Table I)
Using `src/four_nf_mc.cpp` (`g_A = 1.29`, `m_pi = 138.04 MeV`, `Lambda_chi = 700 MeV`, `262,144` samples/point) and `src/eft_uq_and_tov.py`:

| LEC Set / Regulator | $\Delta E_{\mathrm{SNM}}(n_0)$ (MeV) | $\Delta E_{\mathrm{PNM}}(n_0)$ (MeV) | $\Delta S_v(n_0)$ (MeV) | $\Delta L(n_0)$ (MeV, FD) | $\alpha_{\mathrm{PNM}}$ ($[0.08,0.24]$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Kaiser12_Delta` `unreg` | `+2.4576` | `+1.2976` | `-1.1600` | `-12.15` | `3.316` |
| `Kaiser12_Delta` `jacobi_500MeV_n2` | `+2.2880` | `+1.0920` | `-1.1960` | `-12.78` | `3.115` |
| `Kaiser12_Delta` `local_500MeV_n2` | `+1.6074` | `+0.8460` | `-0.7614` | `-6.90` | `3.045` |
| `RKE18_Set1_N2LO` `unreg` | `+4.1884` | `+2.3968` | `-1.7916` | `-17.53` | `3.255` |
| `RKE18_Set1_N2LO` `jacobi_450MeV_n2` | `+3.7925` | `+1.8621` | `-1.9304` | `-19.47` | `2.967` |
| `RKE18_Set1_N2LO` `jacobi_500MeV_n2` | `+3.9133` | `+2.0253` | `-1.8880` | `-19.10` | `3.057` |
| `RKE18_Set1_N2LO` `local_500MeV_n2` | `+2.9523` | `+1.7179` | `-1.2344` | `-10.77` | `3.016` |
| `RKE18_Set1_N3LO` `jacobi_500MeV_n2` ($c_D=-3$) | `+5.9560` | `+4.3840` | `-1.5720` | `-17.33` | `3.059` |
| `RKE18_Set1_N4LO` `jacobi_500MeV_n2` ($c_D=-3$) | `+5.8535` | `+4.7440` | `-1.1095` | `-12.77` | — |
| `RKE18_Set2_N2LO` `jacobi_500MeV_n2` | `+6.0243` | `+3.3281` | `-2.6961` | `-27.60` | — |
| `RKE18_Set2_N3LO` `jacobi_500MeV_n2` ($c_D=-3$) | `+3.8616` | `+3.3278` | `-0.5338` | `-6.84` | — |

All tree-level N$^5$LO curves obey approximate $\sim n^{3.0\text{--}3.3}$ scaling over $n \in [0.08, 0.24]\,\mathrm{fm}^{-3}$, consistent with Kaiser (2012). Note that these **tree-level** shifts are uncompensated by omitted N$^5$LO 4N loops/contacts and higher-order $NN+3N$ terms; in particular, `Set 1 N3LO`/`Set 2` encode large resonance-saturated $c_3, c_4$ values that strongly motivate explicit $\Delta$-isobar resummation or consistent order-by-order 4N contact/loop evaluation.

### 6.2 Comparison to Bayesian GP Truncation Error Bands (`arXiv:2004.07232v2`, $\Lambda_b = 600\,\mathrm{MeV}$)
Using the pointwise naturalness formula $\sigma_{\mathrm{trunc}}(k_{\max}) = E_{\mathrm{ref}}(n)\, \bar{c}\, Q^{k_{\max}+1}/\sqrt{1 - Q^2}$ with $\bar{c} = 1$, $E_{\mathrm{ref}}(n) = 16.0\,(n/n_0)^{0.65}\,\mathrm{MeV}$, and $Q = \max(k_F^{\mathrm{PNM}}, 138.04\,\mathrm{MeV}) / \Lambda_b$:

- At $n_0 = 0.16\,\mathrm{fm}^{-3}$ ($Q = 0.552$): $\sigma_{\mathrm{N^3LO}} = 0.987\,\mathrm{MeV}$, $\sigma_{\mathrm{N^4LO}} = \mathbf{0.545\,\mathrm{MeV}}$, whereas uncompensated N$^5$LO tree PNM gives `+1.298 MeV` (`Kaiser12_Delta`), **`+2.025 MeV`** (`Set1_N2LO, j500`), and **`+4.384 MeV`** (`Set1_N3LO, j500`) — exceeding $\sigma_{\mathrm{N^4LO}}$ at **every** density $n \in [0.02, 0.32]\,\mathrm{fm}^{-3}$ for $\Lambda_b \ge 600\,\mathrm{MeV}$!
- At $2 n_0 = 0.32\,\mathrm{fm}^{-3}$ ($Q = 0.696$): $\sigma_{\mathrm{N^4LO}} = \mathbf{3.971\,\mathrm{MeV}}$, vs `+12.399 MeV` (`Kaiser12_Delta`), **`+14.770 MeV`** (`Set1_N2LO, j500`), and **`+31.984 MeV`** (`Set1_N3LO, j500`).
- Symmetry-energy slope shift $\Delta L(n_0)$: `-10.77` to `-19.47 MeV` (`Set1_N2LO`), **`2.6×–4.7×`** Drischler+ (2020)'s uncertainty ($\pm 4.1\,\mathrm{MeV}$, $L = 59.8 \pm 4.1\,\mathrm{MeV}$).

### 6.3 Perturbative TOV + Hinderer (2008) Tidal-Deformability Sensitivity
We integrate the TOV + Love-number $k_2$ ODEs (`Hinderer 2008, ApJ 677, 1216 Eq. (23)`) on a smooth $C^\infty$ adiabatic-index baseline EOS ($\Gamma(n): 4/3 \to 2.15 \to 3.25$, anchored to $P(n_0) = L n_0 / 3 = 3.189\,\mathrm{MeV/fm^3}$, smoothly capped at $c_s^2 \le 0.90$, zero piecewise clamping). Solver checks: incompressible Newtonian limit `k2_newtonian_limit_err = 4.37e-4` ($C = 10^{-4}$, 50-dps `mpmath`), and $n = 1$ ($\Gamma = 2$) polytrope `rel_err = 1.54%` at $C \approx 2\times 10^{-3}$ (pure $O(C)$ GR correction). Perturbations are smoothly fitted to $n \le 2 n_0$ with a $\tanh$ pressure taper above $2 n_0$ to isolate strictly the chiral EFT density window:

| Perturbation (tapered above $2 n_0$) | $M_{\max}\,(M_\odot)$ | $\Delta M_{\max}$ | $R_{1.4}\,(\mathrm{km})$ | $\Delta R_{1.4}$ | $\Lambda_{1.4}$ | $\Delta \Lambda_{1.4}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline` (calibrated reference) | `2.175` | `0` | `12.623` | `0` | `332.1` | `0` |
| `N3LO_4N_jacobi_2.5fm_n4` | `2.176` | `+0.0012` | `12.569` | `-0.054` | `327.0` | **`-5.04`** |
| `N4LO_4N_exact_zero` | `2.175` | `0.0000` | `12.623` | `0.000` | `332.1` | **`0.00`** |
| `N5LO_Set1_N2LO_j450_n2` | `2.163` | `-0.0123` | `13.355` | `+0.732` | `431.9` | **`+99.8`** |
| `N5LO_Set1_N2LO_j500_n2` | `2.161` | `-0.0143` | `13.555` | `+0.932` | `471.8` | **`+139.7`** |
| `N5LO_Set1_N2LO_local500_n2` | `2.163` | `-0.0124` | `13.400` | `+0.777` | `443.2` | **`+111.1`** |
| `N5LO_Kaiser12_Delta_unreg` | `2.164` | `-0.0116` | `13.410` | `+0.787` | `451.4` | **`+119.3`** |
| `N5LO_Set1_N3LO_j500_n2` | `2.154` | `-0.0215` | `15.401` | `+2.778` | `1125.1` | **`+793.1`** |

*(The modest negative $\Delta M_{\max} \approx -0.01$ to $-0.02\,M_\odot$ reflects increased $E/A$ energy density with tapered $\Delta P \to 0$ above $2 n_0$, while strong $n \le 2 n_0$ repulsion inflates $R_{1.4}$ and $\Lambda_{1.4}$ dramatically — underscoring again that uncompensated N$^5$LO trees cannot be naively added without consistent loops/contacts and $\Delta$ degrees of freedom.)*

---

## 7. Primary-Source Audit Summary (`data/literature_audit.json`)

- **`checked_by_calculation` (`14` entries, zero hardcoded booleans):** `C01`–`C14` computed live from frozen JSON outputs (`symbolic_proofs.json`, `mpmath_iv_results.json`, `cpp_mc_results.json`, `eft_uq_and_tov.json`).
- **`manual_reading_only` (`7` entries):** `M01`–`M07` covering qualitative/tabulated context read directly from PDF-printed pages (`arXiv:1707.04966v2`, `2402.14032`, `1710.08220v2`, `2004.07232v2`, `1206.0025v3`, `1711.08821` Table I, and `#10142` review).

## 8. Limitations & Open Work Left Unsolved

This submission is strictly a **`partial result`**. The following remain open for a complete solution to **PC-003730**:
1. Full derivation and many-body evaluation of N$^5$LO ($\nu = 6$) connected 4N **loop** diagrams, short-range 4N contact operators, and $d_i$/relativistic-correction 4N contributions.
2. Complete consistent *ab initio* $\mathrm{LO}$–$\mathrm{N^4LO}$/$N^5LO$ $NN + 3N + 4N$ many-body calculation (beyond Hartree–Fock, including correlated MBPT/CC/AFDMC iterations) with consistently refitted LECs.
3. Explicit $\Delta$-full chiral EFT resummation beyond the static mass-splitting approximation of Kaiser (`arXiv:1209.4556v1`).
4. Full finite-temperature, $\beta$-equilibrated, hyperonic/quark-matter phase-transition modeling above $2 n_0$.
