# Subleading Four-Nucleon Forces and Convergence of the Dense-Matter Energy (`PC-003730`)

Partial result advancing connected tree-level $\mathrm{N^4LO}$ ($\nu=5$) four-nucleon force (4NF) checks within the standard static Okubo unitary transformation (UT) scheme, leading $\mathrm{N^3LO}$ ($\nu=4$) 4NF cross-certification across all seven non-vanishing operators, quantitative reconciliation with Kaiser (`arXiv:1209.4556v1`) including matched Section 2 + 3 + 4 Figure 13 totals, 10-basis tree-level $\mathrm{N^5LO}$ ($\nu=6$) 4NF evaluation across densities and regulators, symmetry-energy and perturbative TOV/tidal-deformability sensitivity propagation, legacy 32,768-row archive audit, and primary-source verification core of PC-003730. This submission does **not** derive a general all-UT/recoil/iteration $\nu=5$ cancellation theorem, nor claim a complete *ab initio* $\mathrm{LO}$–$\mathrm{N^4LO}$ $NN+3N+4N$ equation of state, N$^5$LO 4NF loop diagrams, short-range 4NF contacts, or $d_i$ contributions.

---

## 1. Prior Work, Open Issue `#10142`, and Scope Clarification

Problem **PC-003730** (*Subleading four-nucleon forces and convergence of the dense-matter energy*; `nuclear` / `hot-and-dense-qcd-matter`, `has_checker: false`) asks to quantify subleading four-nucleon forces (4NFs) and the chiral convergence of dense nuclear and neutron matter.

Prior open submission `OpenRSI-Foundation/physics-commons#10142` (`needs-changes`, author `TianyuCodings`) rightly identified the $\mathrm{N^4LO}$ ($\nu = 5$) vanishing of 4NFs in $\Delta$-less Weinberg counting, but its review identified two blocking shortcomings:

1. Its claimed "LO–N$^4$LO BHF EOS" was incomplete (omitting N$^4$LO pion-exchange structures, retaining only a subset of $Q^4$ NN contacts, approximating N$^4$LO 3NF shifts by a $2.29\%$ rescaling of $c_3, c_4$, and omitting leading N$^3$LO 3N contributions whose PNM Hartree–Fock sizes at $n_0 = 0.16\,\mathrm{fm}^{-3}$ are $V_{2\pi\text{-}1\pi} \approx -3.6\,\mathrm{MeV}$, $V_{\mathrm{ring}} \approx +3.3\,\mathrm{MeV}$, and $V_{2\pi\text{-}\mathrm{cont}} \approx -2.8$ to $+1.3\,\mathrm{MeV}$, `arXiv:1206.0025v3` p. 3).
2. It omitted citation and quantitative reconciliation with Kaiser (`arXiv:1209.4556v1`, EPJA **48**, 135 (2012)), which already evaluated long-range twofold-$\Delta$ and double-$\Delta$ 4NF energies in symmetric nuclear matter (SNM) and pure neutron matter (PNM) ($\bar{E}_{\mathrm{SNM}}(n_0) \approx 2.35\,\mathrm{MeV}$, $\bar{E}_{\mathrm{SNM}}(2n_0) \approx 23.3\,\mathrm{MeV}$, $\bar{E}_{\mathrm{PNM}}(2n_0) \approx 11.6\,\mathrm{MeV}$, scaling roughly as $\rho^3$).

**How this submission addresses both points:**
- We explicitly **withdraw** any claim of a complete *ab initio* $\mathrm{LO}$–$\mathrm{N^4LO}$ EOS and do **not** claim to be the first dense-matter 4NF benchmark.
- We explicitly cite, audit, and quantitatively reproduce **both** the leading N$^3$LO ($\nu = 4$) 4NFs (Epelbaum `nucl-th/0511025v1`, `0710.4250v1`; Tews+ `1206.0025v3`; Krüger+ `1304.2212v1`; Kaiser & Milkus `1508.07323v1`; Drischler+ `1710.08220v2`) **and** Kaiser's (`1209.4556v1`) $\Delta$-induced 4NF benchmarks via independent 80-digit outward-rounded `mpmath.iv` integration and a direct momentum-space ISO C++17 12D operator Monte Carlo engine.
- We isolate strictly the **10-basis tree-level N$^5$LO ($\nu = 6$) 4NF** sector ($c_i c_j$, $c_D c_i$, $c_D^2$) across densities and regulators, compare against an uncorrelated fixed pointwise naturalness estimate (contrasted with Drischler+ `2004.07232v2`'s fitted correlated GP), and propagate perturbative shifts onto a calibrated reference neutron-star EOS (`M_max`, `R_1.4`, `Lambda_1.4`).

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

## 3. Connected Tree-Level N$^4$LO ($\nu = 5$) 4NF Checks in Standard Static Okubo UT

All symbolic, graph-theoretic, and Okubo UT checks are computed in `src/symbolic_and_okubo.py` and frozen in `data/symbolic_proofs.json` (zero hardcoded verification booleans).

**Scope caveat (`arXiv:0710.4250v1` Appendix A, p. 20):** The calculations below establish connected $\nu=5$ vanishing **for the explicitly enumerated tree-level topologies within the standard static Okubo unitary transformation** $U = (\eta + A)(\eta + A^\dagger A)^{-1/2}$ (with zero additional $\eta$-space UT generators). We do **not** derive a general $\nu = 5$ cancellation proof covering arbitrary $H_T$- or $\Delta=1$-dependent $\eta$-space unitary transformations, operator-ordering/regulator interplay, or full coupled-channel iteration subtraction for a specified potential. Accordingly, the zero $\mathrm{N^4LO}$ ($\nu=5$) shift in §6.3 is explicitly labeled **assumed** (`N4LO_4N_assumed_zero`).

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

### 3.2 Finite-Fock-Space & Momentum-Resolved Connected Okubo Checks
First, on a canonical base-3 multi-mode pion Fock space $\{|0\rangle, |+q\rangle, |-q\rangle\}$ coupled to 2-, 3-, and 4-nucleon spin-isospin spaces (every $H_r$ verified Hermitian to `< 1e-12`):

- **Controls verified nonzero / exact:** 2N LO OPE residual `4.97e-16`; 3N N$^2$LO $c_1$ exact match error `8.78e-17` (`norm = 0.2067`), $c_4$ `norm = 0.6956`; 4N N$^3$LO $V^a$ connected 4-body norm `0.6419`; N$^5$LO `c4_c4` spin-isospin connected 4-body norm `0.2704`.
- **Lower-order cancellations:** 2N $\nu=1$ recoil `0.0`; 3N NLO WT `4.86e-17`, $g_A^4$ connected `1.86e-17`; 3N N$^2$LO $c_2$ ($\Pi^2$) static cancellation `1.24e-16`; 2N $H_T$ kinetic-energy insertion in OPE: on-shell **`2.22e-16`**, off-shell **`1.78e-16`**.
- **Withdrawn legacy spin-isospin $\nu=5$ probes:** Our earlier partial spin-isospin trace-subtraction probes for `c1_4gA..c5_4gA`, `cD_3gA_noncomm`, `cD_CT_gA`, `cE_2gA_noncomm`, and `recoil_1overM_Va` are **explicitly withdrawn** as evidence of connected $\nu=5$ cancellation, because partial spin-isospin trace subtraction removes scalar legs ($I_4$ vertices such as $c_1, c_2, c_3$, which also erased nonzero N$^5$LO `c3_c3, c1_c3, cD_c3, cD_cD`) and the legacy `cE_2gA_noncomm` probe acted only on nucleons `(1,2)`, leaving nucleon `3` untouched.
- **Replacement — exact momentum-resolved multilinear Okubo word expansion (`momentum_resolved_okubo`):** Every vertex $v \in \{0,\dots,n-1\}$ is strictly Hermitian (summing $\pm q$ on the canonical 3-state pion Fock space with $\omega = (1.3, 1.9, 2.7)$), carries a distinct vertex label, and connects momentum legs so that **all four nucleons actively transfer momentum** $p_i \to p_i'$ (and `cE` explicitly touches all three nucleons `(1,2,3)` while `gA` connects `0` to `1`). Retaining words containing every label `{0..n-1}` once isolates the connected 4-body amplitude **without** removing scalar legs. For every pair $(A, B)$ sharing an internal nucleon line, we evaluate `sum(A left of B)` and `sum(B left of A)` **separately**, proving whether cancellation holds for arbitrary commuting or non-commuting spin-isospin operators $O_A, O_B$:
  - **Disconnected linked-cluster control (`V_2N(0,1) x V_2N(2,3)`):** Individual time-ordered words reach `max_word = 0.1062`, while the Okubo sum cancels to `abs_total = 1.18e-16` (`abs_AB = 3.47e-17`, `abs_BA = 1.60e-16`).
  - **N$^3$LO ($\nu=4$) nonzero controls:** `V^c` (`WT` + 4 `gA`): `abs_AB = abs_BA = 0.031618`, `abs_AB_plus_BA = 0.0`, **`abs_AB_minus_BA = 0.063237`** (isospin commutator survives!); `V^a` (6 `gA` chain `0-1-2-3`): all 4 ordering sectors `= 0.064610`.
  - **N$^5$LO ($\nu=6$) scalar-leg controls (proving scalar legs are NOT erased!):** `c3_c3` = `0.044969` vs analytic $2/(\omega_1^2 \omega_2^2 \omega_3^2)$ (`err = 6.94e-18`), `c1_c3` = `0.044969` (`err = 6.94e-18`), `c2_c3` = `0.0` (`err = 0.0`), `cD_c3` = `0.327820` vs $2/(\omega_1^2 \omega_2^2)$ (`err = 5.55e-17`), `cD_cD` = `1.183432` vs $2/\omega_1^2$ (`err = 2.22e-16`).
  - **All `11` connected $\nu=5$ momentum-resolved cases vanish (`max <= 1.60e-16`):** `c1_4gA` (`AB=2.31e-17, BA=2.60e-17`), `c2_4gA` (`7.37e-18, 4.64e-17`), `c3_4gA` (`2.31e-17, 2.60e-17`), `c4_4gA_noncomm_topology` (`2.31e-17, 2.60e-17`, shares the `(gphi,gphi)` pion structure of `c3`; separate `AB=0, BA=0` covers arbitrary non-commuting $O_A, O_B$), `c5_4gA_isobreak_topology` (`2.31e-17, 2.60e-17`, shares `(phi,phi)` of `c1` with $\tau_3$), `WT_recoil_3gA` (`0.0, 0.0`), `cD_3gA` (`2.08e-17, 1.60e-16`), `cD_CT_gA` (`0.0, 1.11e-16`), `cE_2gA_all4_nucleons` (`0.0, 1.11e-16`; shares the 3-vertex `[m0,-1; m0,+1; contact]` word algebra with `cD_CT_gA` while explicitly touching all 4 nucleons `0-1` and `1,2,3`), `NN3pi_recoil_3gA` (`abs_total = 0.0`), and `gA_recoil_Va_6v_sectors` (all 4 ordering sectors `= 0.0`).
- **Epelbaum (2007) footnote 5 sign check:** Comparing `arXiv:nucl-th/0511025v1` Eq. (4) vs `arXiv:0710.4250v1` Eqs. (3.41), (3.56), footnote 5 (p. 19), our Okubo projection reproduces the exact real negative sign coefficient for $V^l$ (`re = -3.761926`, `im = +5.83e-18`, `fit_err = 2.78e-17`). Note honestly that our single-mode `H_CT_01 + H_CT_23` probe for `footnote5_Vn_coeff_2007` vanishes (`re = -4.01e-16`, `fit_err = 7.64e-17`); $V^n$ itself is independently certified directly against Kaiser & Milkus (2015) Eqs. (1), (2), and (4) in Sec. 4 below.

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

## 5. Reconciliation with Kaiser (2012) Matching Diagram Sets (Secs. 2, 3, and 4 vs. Fig. 13)

Kaiser (`arXiv:1209.4556v1`) Figure 13 sums **all three** diagram sections: **Section 2** (leading-order $4\pi$/$NN3\pi$ $V^e+V^f$ Eqs. (1)–(4)), **Section 3** (twofold-$\Delta$ 3-ring, 2-ring, and 1-ring), and **Section 4** (double-$\Delta$ on one nucleon 2-ring and 1-ring). Using Kaiser's exact parameters ($g_A = 1.30$, $f_\pi = 92.4\,\mathrm{MeV}$, $m_\pi = 135\,\mathrm{MeV}$, $\Delta = 293\,\mathrm{MeV}$, $c_1 = 0$, $c_3 = -g_A^2/(2\Delta) = -2.8840\,\mathrm{GeV}^{-1}$, $c_4 = +g_A^2/(4\Delta) = +1.4420\,\mathrm{GeV}^{-1}$), we evaluate **both** individual ring classes and the **matched** `Sec. 2 + Sec. 3 + Sec. 4` totals (with Sec. 2 Eqs. (1)–(2) at 80-dps `mpmath.iv` and Eqs. (3)–(4) via direct 12D operator MC at both $n_0$ and $2n_0$):

| Case | Sec. 2 (`2r` `iv` + `1r` MC, MeV) | Sec. 3 3-ring (`iv` / MC, MeV) | Sec. 3 2-ring (`iv` / MC, MeV) | Sec. 3 1-ring (`U+Z` `iv` / total MC, MeV) | Sec. 4 $\Delta\Delta$ (`2r+1r` `iv`, MeV) | Sec. 3+4 Subtotal | **Matched `Sec. 2+3+4` (MeV)** | Kaiser (2012) Fig. 13 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| SNM $n_0$ | `+0.01772 - 0.07094 ± 0.00011 = -0.0532` | `+7.4279` / `+7.4249 ± 0.0067` | `-6.3197` / `-6.3177 ± 0.0050` | `+0.8571` / `+1.4402 ± 0.0011` | `-0.7166 + 0.5706 = -0.1460` | `+2.4014` | **`+2.3482`** | `~2.35` (`3r`: `7.42`) |
| SNM $2n_0$ | `+0.09198 - 0.42531 ± 0.00068 = -0.3333` | `+73.7287` / `+73.8398 ± 0.0536` | `-63.1855` / `-63.2694 ± 0.0414` | `+8.7631` / `+14.4480 ± 0.0093` | `-7.2973 + 5.9611 = -1.3363` | `+23.6821` | **`+23.3488`** | `~23.3` (`1r`: `14.4`) |
| PNM $n_0$ | `-0.01533 + 0.00469 ± 0.00004 = -0.0106` | `+6.1441` / `+6.1467 ± 0.0045` | `-7.0950` / `-7.0947 ± 0.0067` | `+1.1204` / `+2.2982 ± 0.0030` | `-0.2432 + 0.1230 = -0.1202` | `+1.2299` | **`+1.2193`** | — |
| PNM $2n_0$ | `-0.07281 + 0.01988 ± 0.00020 = -0.0529` | `+57.6095` / `+57.6388 ± 0.0337` | `-66.0042` / `-66.0577 ± 0.0572` | `+10.5312` / `+21.1976 ± 0.0271` | `-2.3226 + 1.1645 = -1.1581` | `+11.6207` | **`+11.5677`** | `~11.6` (`1r`: `21.2`) |

Including Kaiser's Section 2 terms removes the prior diagram-set mismatch and shifts the subtotal by **`-0.0532 MeV`** (SNM $n_0$, matching `~2.35 MeV` to `-0.0018 MeV`), **`-0.3333 MeV`** (SNM $2n_0$, matching `~23.3 MeV` to `+0.049 MeV`), **`-0.0106 MeV`** (PNM $n_0$), and **`-0.0529 MeV`** (PNM $2n_0$, matching `~11.6 MeV` to `-0.032 MeV`). In SNM at $n_0$, `(3-ring + 2-ring) / 3-ring = +0.1492 = 1/6.70`, reproducing Kaiser's printed remark *"about 1/7"* (`arXiv:1209.4556v1` p. 10). All Sec. 3 3-ring and 2-ring sums agree between 80-dps `mpmath.iv` and 12D operator MC within `0.004%–0.15%`.

---

## 6. N$^5$LO ($\nu = 6$) Tree-Level 10-Basis Decomposition, UQ, and Perturbative TOV Propagation

### 6.1 Contraction Against Published $\pi N$ LECs (`arXiv:1711.08821` Table I)
Using `src/four_nf_mc.cpp` (`g_A = 1.29`, `m_pi = 138.04 MeV`, `Lambda_chi = 700 MeV`, `262,144` samples/point) and `src/eft_uq_and_tov.py`:

| LEC Set / Regulator | $\Delta E_{\mathrm{SNM}}(n_0)$ (MeV) | $\Delta E_{\mathrm{PNM}}(n_0)$ (MeV) | $\Delta S_v(n_0)$ (MeV) | $\Delta L(n_0)$ (MeV, FD) | $\alpha_{\mathrm{PNM}}$ ($[0.08,0.24]$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Kaiser12_Delta` `unreg` | `+2.4520` | `+1.2990` | `-1.1530` | `-12.17` | `3.313` |
| `Kaiser12_Delta` `jacobi_500MeV_n2` | `+2.2896` | `+1.0910` | `-1.1985` | `-12.69` | `3.122` |
| `Kaiser12_Delta` `local_500MeV_n2` | `+1.6078` | `+0.8493` | `-0.7585` | `-6.80` | `3.051` |
| `RKE18_Set1_N2LO` `unreg` | `+4.1827` | `+2.4021` | `-1.7806` | `-17.53` | `3.253` |
| `RKE18_Set1_N2LO` `jacobi_450MeV_n2` | `+3.7915` | `+1.8571` | `-1.9344` | `-19.42` | `2.969` |
| `RKE18_Set1_N2LO` `jacobi_500MeV_n2` | `+3.9142` | `+2.0246` | `-1.8895` | `-18.94` | `3.065` |
| `RKE18_Set1_N2LO` `local_500MeV_n2` | `+2.9529` | `+1.7238` | `-1.2291` | `-10.59` | `3.022` |
| `RKE18_Set1_N3LO` `jacobi_500MeV_n2` ($c_D=-3$) | `+5.9585` | `+4.3852` | `-1.5733` | `-17.01` | `3.065` |
| `RKE18_Set1_N4LO` `jacobi_500MeV_n2` ($c_D=-3$) | `+5.8582` | `+4.7452` | `-1.1130` | `-12.43` | — |
| `RKE18_Set2_N2LO` `jacobi_500MeV_n2` | `+6.0276` | `+3.3268` | `-2.7008` | `-27.34` | — |
| `RKE18_Set2_N3LO` `jacobi_500MeV_n2` ($c_D=-3$) | `+3.8652` | `+3.3288` | `-0.5364` | `-6.60` | — |

All tree-level N$^5$LO curves obey approximate $\sim n^{3.0\text{--}3.3}$ scaling over $n \in [0.08, 0.24]\,\mathrm{fm}^{-3}$, consistent with Kaiser (2012). Note that these **tree-level** shifts are uncompensated by omitted N$^5$LO 4N loops/contacts and higher-order $NN+3N$ terms; in particular, `Set 1 N3LO`/`Set 2` encode large resonance-saturated $c_3, c_4$ values that strongly motivate explicit $\Delta$-isobar resummation or consistent order-by-order 4N contact/loop evaluation.

### 6.2 Comparison to Fixed Pointwise Naturalness Estimate (vs. `arXiv:2004.07232v2` Fitted Correlated GP)
**Model distinction:** Here we evaluate an **uncorrelated fixed pointwise geometric-series naturalness estimate** (`fixed_pointwise_truncation_model` in `data/eft_uq_and_tov.json`),
$$\sigma_{\mathrm{pt}}(k_{\max}, n) = E_{\mathrm{ref}}(n)\,\bar{c}\,\frac{Q(n)^{k_{\max}+1}}{\sqrt{1 - Q(n)^2}},$$
with **fixed** $\bar{c} = 1.0$, $E_{\mathrm{ref}}(n) = 16.0\,(n/n_0)^{0.65}\,\mathrm{MeV}$, and $Q(n) = \max(k_F^{\mathrm{PNM}}(n), 138.04\,\mathrm{MeV}) / \Lambda_b$. This is **not** a fitted correlated Gaussian process: by contrast, Drischler+ (2020, `arXiv:2004.07232v2`) fits a correlated multitask GP directly to order-by-order MBPT calculations of $E_N(n)$ and $E_A(n)$ (recovering $\Lambda_b$ consistent with `600 MeV`, correlation lengths $\ell_{\mathrm{PNM}} = 0.97\,\mathrm{fm}^{-1}$, $\ell_{\mathrm{SNM}} = 0.48\,\mathrm{fm}^{-1}$, and SNM–PNM correlation $\rho = 0.94$, yielding the joint posterior $S_v = 31.7 \pm 1.1\,\mathrm{MeV}$, $L = 59.8 \pm 4.1\,\mathrm{MeV}$).

At $\Lambda_b = 600\,\mathrm{MeV}$ across the 9 sampled densities $n \in [0.02, 0.32]\,\mathrm{fm}^{-3}$:
- **`Kaiser12_Delta unreg` does NOT exceed $\sigma_{\mathrm{pt}}(\mathrm{N^4LO})$ at every density:** it is **below** $\sigma_{\mathrm{pt}}(\mathrm{N^4LO})$ at $n = 0.02\,\mathrm{fm}^{-3}$ (`0.000998` vs `0.001912 MeV`, ratio `0.52`) and $n = 0.04\,\mathrm{fm}^{-3}$ (`0.011764` vs `0.012302 MeV`, ratio `0.96`), and exceeds it only for $n \ge 0.08\,\mathrm{fm}^{-3}$ (`0.1284` vs `0.0805 MeV`, ratio `1.59`, reaching `12.399` vs `3.971 MeV`, ratio `3.12`, at $2n_0$; **`7/9`** sampled densities).
- `RKE18_Set1_N2LO j500` exceeds $\sigma_{\mathrm{pt}}(\mathrm{N^4LO})$ at **`9/9`** sampled densities (`0.002146` vs `0.001912` at $0.02$; `2.025` vs `0.545 MeV` at $n_0$; `14.694` vs `3.971 MeV` at $2n_0$).
- `RKE18_Set1_N3LO j500` exceeds $\sigma_{\mathrm{pt}}(\mathrm{N^4LO})$ at **`9/9`** sampled densities (`0.004632` vs `0.001912` at $0.02$; `4.385` vs `0.545 MeV` at $n_0$; `31.844` vs `3.971 MeV` at $2n_0$).
- Sensitivity to $\Lambda_b$: at `700 MeV`, all three exceed at `9/9` points; at `500 MeV`, `Kaiser12_Delta` `0/9`, `Set1_N2LO` `5/9`, `Set1_N3LO` `8/9`; at `450 MeV`, `0/9`, `0/9`, `4/9`.
- **Slope shift size comparison:** For `RKE18_Set1_N2LO`, $\Delta L(n_0) = -10.59$ to $-19.42\,\mathrm{MeV}$ (`j500`: `-18.94 MeV`). As a **size comparison** (not a statistical significance / $\sigma$-tension ratio) against Drischler+ (2020)'s $1\sigma$ uncertainty $\sigma_L^{\mathrm{tot}} = 4.1\,\mathrm{MeV}$ in the *total* symmetry-energy slope $L = 59.8 \pm 4.1\,\mathrm{MeV}$, the ratio $|\Delta L_{\mathrm{4N}}^{\mathrm{tree}}| / \sigma_L^{\mathrm{tot}}$ is **`2.58×–4.74×`** (`4.62×` for `j500`).

### 6.3 Perturbative TOV + Hinderer (2008) Tidal-Deformability Sensitivity
We integrate the TOV + Love-number $k_2$ ODEs (`Hinderer 2008, ApJ 677, 1216 Eq. (23)`) on a smooth $C^\infty$ adiabatic-index baseline EOS ($\Gamma(n): 4/3 \to 2.15 \to 3.25$, anchored to $P(n_0) = L n_0 / 3 = 3.189\,\mathrm{MeV/fm^3}$, smoothly capped at $c_s^2 \le 0.90$, zero piecewise clamping). Solver checks: incompressible Newtonian limit `k2_newtonian_limit_err = 4.37e-4` ($C = 10^{-4}$, 50-dps `mpmath`), and $n = 1$ ($\Gamma = 2$) polytrope `rel_err = 1.54%` at $C \approx 2\times 10^{-3}$ (pure $O(C)$ GR correction). Perturbations are smoothly fitted to $n \le 2 n_0$ with a $\tanh$ pressure taper above $2 n_0$ to isolate strictly the chiral EFT density window:

| Perturbation (tapered above $2 n_0$) | $M_{\max}\,(M_\odot)$ | $\Delta M_{\max}$ | $R_{1.4}\,(\mathrm{km})$ | $\Delta R_{1.4}$ | $\Lambda_{1.4}$ | $\Delta \Lambda_{1.4}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline` (calibrated reference) | `2.175` | `0` | `12.623` | `0` | `332.1` | `0` |
| `N3LO_4N_jacobi_2.5fm_n4` | `2.176` | `+0.0012` | `12.569` | `-0.054` | `327.0` | **`-5.04`** |
| `N4LO_4N_assumed_zero` *(assumed)* | `2.175` | `0.0000` | `12.623` | `0.000` | `332.1` | **`0.00`** |
| `N5LO_Set1_N2LO_j450_n2` | `2.163` | `-0.0123` | `13.354` | `+0.731` | `431.4` | **`+99.4`** |
| `N5LO_Set1_N2LO_j500_n2` | `2.161` | `-0.0142` | `13.547` | `+0.924` | `469.5` | **`+137.5`** |
| `N5LO_Set1_N2LO_local500_n2` | `2.163` | `-0.0123` | `13.391` | `+0.768` | `441.1` | **`+109.1`** |
| `N5LO_Kaiser12_Delta_unreg` | `2.164` | `-0.0116` | `13.410` | `+0.787` | `451.4` | **`+119.3`** |
| `N5LO_Set1_N3LO_j500_n2` | `2.154` | `-0.0218` | `15.388` | `+2.765` | `1116.1` | **`+784.0`** |

*(The modest negative $\Delta M_{\max} \approx -0.01$ to $-0.02\,M_\odot$ reflects increased $E/A$ energy density with tapered $\Delta P \to 0$ above $2 n_0$, while strong $n \le 2 n_0$ repulsion inflates $R_{1.4}$ and $\Lambda_{1.4}$ dramatically — underscoring again that uncompensated N$^5$LO trees cannot be naively added without consistent loops/contacts and $\Delta$ degrees of freedom.)*

---

## 7. Primary-Source Audit Summary (`data/literature_audit.json`)

- **`checked_by_calculation` (`15` entries, zero hardcoded booleans):** `C01`–`C15` computed live from frozen JSON outputs (`symbolic_proofs.json`, `mpmath_iv_results.json`, `cpp_mc_results.json`, `eft_uq_and_tov.json`).
- **`manual_reading_only` (`7` entries):** `M01`–`M07` covering qualitative/tabulated context read directly from PDF-printed pages (`arXiv:1707.04966v2`, `2402.14032`, `1710.08220v2`, `2004.07232v2`, `1206.0025v3`, `1711.08821` Table I, and `#10142` review).

## 8. Limitations & Open Work Left Unsolved

This submission is strictly a **`partial result`**. The following remain open for a complete solution to **PC-003730**:
1. Full derivation and many-body evaluation of N$^5$LO ($\nu = 6$) connected 4N **loop** diagrams, short-range 4N contact operators, and $d_i$/relativistic-correction 4N contributions.
2. Complete consistent *ab initio* $\mathrm{LO}$–$\mathrm{N^4LO}$/$N^5LO$ $NN + 3N + 4N$ many-body calculation (beyond Hartree–Fock, including correlated MBPT/CC/AFDMC iterations) with consistently refitted LECs.
3. Explicit $\Delta$-full chiral EFT resummation beyond the static mass-splitting approximation of Kaiser (`arXiv:1209.4556v1`).
4. Full finite-temperature, $\beta$-equilibrated, hyperonic/quark-matter phase-transition modeling above $2 n_0$.
5. General $\nu = 5$ (N$^4$LO) 4NF cancellation proof covering arbitrary $H_T$- or $\Delta=1$-dependent $\eta$-space unitary transformations, operator-ordering/regulator interplay, and full coupled-channel iteration subtraction for a specified potential.
