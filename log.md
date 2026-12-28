# Engineering & Verification Log (`PC-003730`)

Chronological log including failed runs, OCR glitches caught by visual PDF inspection, sign/dimensional bugs fixed, and Slurm job provenance.

## 1. Literature & Prior-Work Check
- Searched `OpenRSI-Foundation/physics-commons` (`--state all`) for `PC-3730`, `003730`, and `four-nucleon`. Found prior open submission `#10142` (`needs-changes`, `TianyuCodings`), read review comments, and aligned claim scope strictly as `partial result` (no incomplete LO–N$^4$LO BHF EOS claim; explicit citation and quantitative comparison with Kaiser `arXiv:1209.4556v1`).
- Retrieved open-access arXiv PDFs locally (never redistributed in repo) and rendered equation pages via Ghostscript to PNGs for pixel-level visual verification.

## 2. Legacy Archive Audit (`jobs/PC-3730`, `32,768` rows)
- Audited all 4 tasks (`8,192` rows each): confirmed exact trivial scaling `p = rho*q`, `z = rho*p`, `D = rho*z` (`max_abs_err = 1.1476e-11`), SNM-only `g = 4`, no chiral/spin/isospin/MeV physics, `15,164` rows above `2 n_0 = 0.32 fm^-3`. Frozen in `data/legacy_jobs_audit.json`.

## 3. Caught & Fixed Bugs (Code, OCR, Signs, and Numerics)

1. **Ghostscript `txtwrite` OCR errors caught by visual PNG reading:**
   - Kaiser (2012) `arXiv:1209.4556v1` Eq. (10) & Kaiser–Milkus (2015) `arXiv:1508.07323v1` Eq. (14): `G_S(x)` has `+4x [arctan(u+x)+arctan(u-x)]`, not `4x^2`. Fixing this resolved the `-9.705 MeV` vs `-6.323 MeV` 2-ring mismatch, `K_S` derivative error (`5.14 -> 2.67e-51`), and `(3r+2r)/3r` (`-0.483 -> +0.1492`, matching printed *"about 1/7"*!).
   - Kaiser–Milkus (2015) Eq. (2): `6x` (not `6x^2`) and no `1/(1+4x^2)` factor; fixed `|Eq. (4) - Eq. (2)| = 4.37e-16 MeV` and SymPy chiral limit `(128 ln 2 - 179)/10` exact zero residual.
   - Kaiser–Milkus (2015) Eq. (4): `+7u/32` (not `7u/8`); removed spurious extra `/10` in asymptotic check and moved test point to `u = 10^6` (`rel_err = 1.97e-6`).
   - Kaiser–Milkus (2015) Eq. (12): `G_V^2(x)/x` (not `G_V(x)/x^2`).
   - Kaiser–Milkus (2015) Eq. (23): `[2 G_S^2 + G_T^2] K_S + [G_T - 4 G_S] G_T K_T`.
   - Kaiser–Milkus (2015) Eq. (25): `K_T(x)` denominators `4 x^2` and `16 x^3`; verified `|K_T - K_T_diff| = 2.29e-53`.
   - Kaiser (2012) Eqs. (12)–(13), (25)–(26), (28) verified visually (`5/2`, `(1+u^2)^2`, `6+1/(2u^2)`, `(1/5) G_T G_T`).
2. **ISO C++17 Monte Carlo engine (`src/four_nf_mc.cpp`):**
   - Fixed `q13, q23` scoping and removed unused `gt_func`; fixed `gs_func` (`4.0 * x`).
   - Fixed propagator powers/normalization in `V^k` (`Da*Db*Db`) and `V^n` (`Db*Db`, `+0.5/f2`).
   - Fixed `V^e + V^f` factor-of-3 overcounting over the 3 pairings (`0.25/3.0 * pf_Ve`).
   - Fixed `eval_kaiser12_eq3_4` density unit conversion (`n_fm3 * hbarc^3`).
   - Fixed `eval_n5lo_trees` `i_c4c4` sign (`t14_t23 - t13_t24`) and `w_c1c4 / w_c3c4` relative sign via SymPy check.
   - Fixed `V^k` Term 1/Term 2 relative sign (`iso.t13 * vk1.real() + iso.e123_im * (qa.q12) * vk2.imag()` with `+pf_Vk`); verified separately on 2-ring (`-0.04158` vs `-0.04160 MeV`, `0.22σ`) and X-1-ring (`+0.08971` vs `+0.08977 MeV`, `0.27σ`).
   - Added `ring2_MeV` output for `Va, Vc, Vk` for direct ring-by-ring cross-checking.
3. **Symbolic / Okubo suite (`src/symbolic_and_okubo.py`):**
   - Replaced `-Pi/w` with canonical `i q phi` on 3-state `{|0>, |+q>, |-q>}` pion Fock space for recoil and momentum-conserving `H_T` OPE checks (`2.22e-16` on-shell, `1.42e-16` off-shell).
   - Isolated `H3_piNN_pure` to remove 1-body `L=2` self-energy loops in `3N_NLO_WT`.
   - Switched N$^4$LO ($\nu=5$) vanishing assertions to strictly connected 4-body projection (`max <= 8.36e-16`).
   - Updated N$^5$LO ($\nu=6$) assertions to check `max_abs_V > 1e-3` when vertices carry `I_4` (`c3_c3, c1_c3, cD_c3, cD_cD`) and `max_abs_connected_4B > 1e-3` for `c4_c4`.
   - Fixed `V^n` SNM 2-ring witness permutation `(1,0,3,2) -> (2,3,0,1)` (`+8`) and proved `p_2 <-> p_3` coset cancellation for both `V^n` and `V^k` in PNM.
   - Distinguished energy-density ratio (`-1/12`) from energy-per-baryon ratio (`-1/6 = 2 * (-1/12)`) in `V^e + V^f`.
4. **EFT UQ & TOV/Love-number solver (`src/eft_uq_and_tov.py`):**
   - Replaced piecewise-clamped baseline EOS (which produced `1/c_s^2` spikes and negative `Lambda_14`) with a smooth $C^\infty$ adiabatic-index $\Gamma(n)$ thermodynamic integrator (`M_max = 2.175 M_sun`, `R_14 = 12.623 km`, `Lambda_14 = 332.1`, causal `c_s^2 <= 0.90`).
   - Verified `k_2` Newtonian incompressible limit (`4.37e-4` at 50-dps `mpmath` with surface jump `y_eff = -1`) and $n=1$ ($\Gamma=2$) polytrope (`1.54%` at $C \approx 2\times 10^{-3}$).
5. **Krüger+ (2013) Eq. (3) Jacobi regulator positivity:** Used manifestly positive-definite $\sum(\mathbf{p}_i-\mathbf{p}_{\mathrm{cm}})^2/(3\Lambda^2)$ instead of literal `sum p_i^2 - sum_{i<j} p_i.p_j` (negative on parallel momenta; tested in `T21`).

## 4. Slurm Provenance
- `64032154`, `64033633` (failed Stage 2/4 — fixed Fock space and `3N_NLO_WT`).
- `64034463`, `64034960` (passed Stages 1–2; fixed `mp.iv.atan2`, `k_2` surface jump, `H_T` momentum conservation).
- `64035592` (`nid004180`: Stages 1,2,3,5 passed; surfaced `c3_c3` `I_4`, `G_S` `4x^2`, `V^k` sign, and EOS kink).
- `64036094` (`nid005050`: Stages 1,2,3 passed with fixed `V^k`, `ring2_MeV`, and smooth `Gamma(n)` EOS; surfaced `vn_snm_2ring` coset and `u=10^4` chiral tail).
- `64036455` (`nid004156`: Stage 5 passed with `KS_err=2.67e-51`, `KT_err=2.29e-53`, `km4_chiral=1.97e-6`, `frac=0.1492`; surfaced `vk_pnm` `p_2<->p_3` coset).
- `64036739` (`nid005241`: Stage 5 passed; caught `vk_pnm` exact `p_2<->p_3` orbit decomposition).
- `64036987` (`nid004195`, `3m35s`, `COMPLETED 0:0`): **Stages 4, 5, 6 all passed (`FAIL=0`), certifying complete `data/*.json` suite!**
- `64037203` (`nid004162`, `11m01s`, `FAILED`): `RUN 1` passed `PY_O_REFUSED=True`, `PYC_COUNT_BEFORE=0`, `MANIFEST_OK=19/19`, `CPP17_ZERO_WARNING_BUILD=OK`, `SYMBOLIC_OKUBO_VERIFY=PASS`, `MPMATH_IV_VERIFY=PASS`, `CPP17_MC_BYTE_IDENTICAL=True`, `EFT_UQ_TOV_VERIFY=PASS`, `LIT_AUDIT_VERIFY=PASS`, and `T01`–`T17`; caught overly tight `1e-6` threshold on MC-zero channels `Vk`/`Vn`/`cD` in `T18`/`T22` (updated to exact `0` for `Vc, Vl, cD_c4` and `< 3*serr` statistical consistency for `Vk, Vn, cD_c1, cD_c3, cD_cD`). Bumped `run_dbl.slurm` to `00:30:00` and `run_clone.slurm` to `00:25:00`.
- Double-run & fresh remote clean-clone Slurm job IDs are recorded in the final issue notes after execution (avoiding circular SHA/manifest invalidation).

## 5. `revision-1` Reviewer Feedback Fixes (`2026-12-28`, Issue `#11192`)
Addressing all three points in Schuture review comment `id=8148929023`:
1. **$\nu = 5$ scope, withdrawn scalar/$c_E$ probes, and momentum-resolved cluster-subtraction upgrade (`src/symbolic_and_okubo.py`, `src/eft_uq_and_tov.py`, `proof.md`):**
   - Withdrew the legacy spin-isospin trace-subtraction $\nu=5$ probes (which removed scalar $I_4$ legs such as $c_1, c_2, c_3$) and the legacy `cE_2gA_noncomm` probe (which left nucleon 3 untouched).
   - Replaced them with an exact momentum-resolved multilinear Okubo word expansion (`run_momentum_resolved_okubo_tests`, bitmask-indexed, `0.91s` standalone) where all 4 nucleons actively transfer momentum (`cE` touches `(1,2,3)` with `gA` on `(0,1)`), recording `AB` and `BA` operator orderings separately. Verified disconnected `V_2N x V_2N` linked-cluster cancellation (`1.18e-16`), nonzero `nu=4` `V^c`/`V^a` controls, exact analytic nonzero `nu=6` scalar-leg controls (`c3_c3, c1_c3, cD_c3, cD_cD`, ratio `2.000000000000` after fixing initial `2**n_modes` prefactor caught by Slurm job `64072444`), and all `11` connected $\nu=5$ cases (`<= 1.60e-16`).
   - Removed the bogus `eta_UT_parity_rule` stub, explicitly documented the Epelbaum (2007) Appendix A p. 20 caveat (standard static Okubo UT only; extra $H_T$/$\Delta=1$-dependent $\eta$-space UT generators not included), and renamed `N4LO_4N_exact_zero` to `N4LO_4N_assumed_zero` (**assumed**).
2. **§6.2 truncation-scale crossings, fixed pointwise vs. fitted correlated GP, and $\Delta L$ size ratio (`src/eft_uq_and_tov.py`, `proof.md`):**
   - Renamed `bayesian_gp_truncation_model` to `fixed_pointwise_truncation_model` with explicit `truncation_model_metadata` contrasting our uncorrelated fixed pointwise estimate ($\bar{c}=1.0$, $E_{\mathrm{ref}}=16.0(n/n_0)^{0.65}\,\mathrm{MeV}$) against Drischler+ (2020)'s fitted correlated multitask GP ($\ell_{\mathrm{PNM}}=0.97\,\mathrm{fm}^{-1}$, $\ell_{\mathrm{SNM}}=0.48\,\mathrm{fm}^{-1}$, $\rho=0.94$).
   - Corrected the claim that every curve exceeds the scale at every density: at $\Lambda_b = 600\,\mathrm{MeV}$, `Kaiser12_Delta unreg` is below $\sigma_{\mathrm{pt}}(\mathrm{N^4LO})$ at `0.02` (`0.000998 < 0.001912`, ratio `0.52`) and `0.04 fm^-3` (`0.011764 < 0.012302`, ratio `0.96`), exceeding it only for $n \ge 0.08\,\mathrm{fm}^{-3}$ (`7/9`).
   - Labeled $|\Delta L_{\mathrm{4N}}^{\mathrm{tree}}| / 4.1$ explicitly as a **size comparison** to the $1\sigma$ uncertainty in the total slope $L = 59.8 \pm 4.1\,\mathrm{MeV}$.
3. **§5 matching Kaiser (2012) diagram sets (`src/interval_quadrature.py`, `src/four_nf_mc.cpp`, `src/audit_primary_sources.py`, `proof.md`):**
   - Visually verified Kaiser (2012) PDF pages 4–6 (Eqs. (3)–(4) and Figs. 2–3), added `sec2_2ring_VeVf_MeV` ($g_A=1.30$) in `interval_quadrature.py` and `SNM_eq3_2n0_MeV`/`PNM_eq4_2n0_MeV` in `four_nf_mc.cpp`, and reported matched `Sec. 2 + Sec. 3 + Sec. 4` Fig. 13 totals (`SNM n0`: `+2.4014 - 0.0532 = +2.3482 MeV` vs `~2.35`; `SNM 2n0`: `+23.6821 - 0.3333 = +23.3488 MeV` vs `~23.3`; `PNM 2n0`: `+11.6207 - 0.0529 = +11.5677 MeV` vs `~11.6`) plus individual ring classes.
4. **Verification hardening:** Added `PYTHONOPTIMIZE=1` refusal check to `verify.sh`, added `C15` (`15` computed + `7` manual), and expanded `tamper_suite.py` to `25/25` (`T23`–`T25`). Slurm `-q shared` job `64073373` (`nid004073`) completed all regeneration stages (`symbolic_and_okubo` `4m51s`, `interval_quadrature` `14.4s`, `four_nf_mc` `7m46s`, `eft_uq_and_tov` `14.6s`, `audit` `0.13s`, `MANIFEST_BUILT=19`) before hitting its `25:00` limit during `tamper_suite.py`; final double-run and clean-clone `-q shared` replay run with generous walltime.
