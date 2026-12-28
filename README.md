# PC-003730 — Subleading Four-Nucleon Forces and Convergence of the Dense-Matter Energy

**Physics Commons problem:** [PC-003730](https://openrsi.foundation/openrsi-physics/#commons/p/PC-003730) (`nuclear` / `hot-and-dense-qcd-matter`, `has_checker: false`).  
**Claim:** `partial result` (strictly scoped; does **not** claim a complete *ab initio* N$^4$LO NN+3N+4N equation of state or full N$^5$LO 4NF loop/contact derivation).

## Summary

This package provides an independent, reproducible verification and quantitative benchmark advancing **PC-003730** beyond prior exploratory archive `PC-3730` and prior open submission `OpenRSI-Foundation/physics-commons#10142` (`needs-changes`):

1. **Connected tree-level N$^4$LO ($\nu = 5$) 4NF checks in standard static Okubo UT** (`src/symbolic_and_okubo.py`, `data/symbolic_proofs.json`):
   - Exhaustive connected tree-level ($L = 0$) topology enumeration verifying $I_N + N_\Pi \equiv A + \sum_v \Delta_v \pmod 2$ across all `A=2 (nu=1)`, `A=3 (nu=2)`, `A=4 (nu=4,5)`, and `A=4 (nu=6, c_i/c_D/c_E)` topologies (also proving no connected $c_E$-containing tree exists at $A=4, L=0, \sum\Delta=2$).
   - Exact momentum-resolved multilinear Okubo word expansion on the canonical 3-state pion Fock space (replacing withdrawn spin-isospin-projected $\nu=5$ probes and the 3-nucleon `cE` probe) confirming vanishing of all `11` tested connected $\nu=5$ cases (`<= 1.60e-16`) for `AB` and `BA` operator orderings separately, disconnected `V_2N x V_2N` linked-cluster cancellation (`1.18e-16`), nonzero `nu=4` `V^c`/`V^a` controls, and exact analytic nonzero `nu=6` scalar-leg controls (`c3_c3, c1_c3, cD_c3, cD_cD`). Explicitly scoped to the standard static Okubo UT without additional $H_T$/$\Delta=1$-dependent $\eta$-space UT generators (`arXiv:0710.4250v1` Appendix A p. 20); zero $\mathrm{N^4LO}$ stellar shift is labeled **assumed**. Also confirms the published sign correction of Epelbaum (2007, `arXiv:0710.4250v1`) footnote 5 for $V^l$.
   - Exact SymPy Pauli spin-isospin proofs for PNM vanishing of $V^c, V^k, V^l, V^n$ (N$^3$LO) and $V_{4N}^{(c_D c_i)}, V_{4N}^{(c_D^2)}$ (N$^5$LO), plus the exact $\Delta$-resonance saturation mapping to Kaiser (2012, `arXiv:1209.4556v1`) Eq. (5).
2. **80-digit outward-rounded `mpmath.iv` evaluations** (`src/interval_quadrature.py`, `data/mpmath_iv_results.json`):
   - Visually PDF-verified closed-form, 1D, and 2D Fermi-sphere integrals from Kaiser (2012, `arXiv:1209.4556v1`) and Kaiser & Milkus (2015, `arXiv:1508.07323v1`), including chiral-limit checks, Class VII Eq. (4) vs Eq. (2), and twofold-/double-$\Delta$ 3-ring/2-ring/1-ring benchmarks.
3. **Zero-warning ISO C++17 deterministic 12D Monte Carlo engine** (`src/four_nf_mc.cpp`, `data/cpp_mc_results.json`):
   - Evaluates all 7 non-vanishing N$^3$LO 4N forces ($V^a, V^c, V^e, V^f, V^k, V^l, V^n$) directly from momentum-space spin-isospin operators in SNM and PNM across unregulated, nonlocal Jacobi, and local super-Gaussian regulators.
   - Evaluates the full 10-basis bilinear decomposition of N$^5$LO tree-level subleading 4N forces ($c_1^2, c_1 c_3, c_1 c_4, c_3^2, c_3 c_4, c_4^2, c_D c_1, c_D c_3, c_D c_4, c_D^2$) across densities $n \in [0.02, 0.32]\,\mathrm{fm}^{-3}$ and regulators, directly reconciled with Kaiser (2012) matched `Sec. 2 + Sec. 3 + Sec. 4` Figure 13 totals and individual ring classes.
   - Includes a deterministic quadrature-refinement replay auditing the legacy 32,768-row `PC-3730` exploratory archive (`data/legacy_jobs_audit.json`).
4. **Fixed pointwise naturalness estimate, symmetry-energy shifts, and perturbative TOV/Love-number sensitivity** (`src/eft_uq_and_tov.py`, `data/eft_uq_and_tov.json`):
   - Contracts the 10-basis N$^5$LO tree results against published Roy–Steiner / EKM $\pi N$ LEC sets (`arXiv:1711.08821` Table I) and Kaiser (2012) $\Delta$-saturation, computes $\Delta S_v(n_0)$ and $\Delta L(n_0)$ (reporting $|\Delta L_{\mathrm{4N}}^{\mathrm{tree}}|/\sigma_L^{\mathrm{tot}}$ explicitly as a size comparison to Drischler+ 2020's total-slope uncertainty $\pm 4.1\,\mathrm{MeV}$), compares against an uncorrelated **fixed pointwise naturalness estimate** (explicitly distinguished from Drischler+ 2020's fitted correlated multitask GP, noting `Kaiser12_Delta unreg` is below $\sigma_{\mathrm{pt}}(\mathrm{N^4LO})$ at `0.02` and `0.04 fm^-3` for $\Lambda_b = 600\,\mathrm{MeV}$), and propagates 4N perturbations (with `N4LO_4N_assumed_zero` labeled assumed) through RK4 TOV + Hinderer (2008) Love-number ($k_2, \Lambda_{1.4}, R_{1.4}, M_{\max}$) ODEs onto a baseline EOS anchored to published Drischler+ (2020) constraints (strictly a perturbation-sensitivity propagation, **not** an *ab initio* N$^4$LO EOS).
5. **Primary-source audit & 25 tamper/math tests** (`src/audit_primary_sources.py`, `src/tamper_suite.py`, `src/build_manifest.py`).

## Reproduction

Requires Python 3.13 (`sympy`, `mpmath`, `numpy`), `g++` with C++17 and OpenMP, and `bash`. No network access is used during verification.

```bash
bash verify.sh
```

Note: `python3 -O` and `PYTHONOPTIMIZE=1` are explicitly refused by every verification script; `verify.sh` verifies SHA-256 checksums (`manifest.json`), builds `src/four_nf_mc.cpp` with `-std=c++17 -O3 -fopenmp -Wall -Wextra -Wpedantic -Werror`, replays all calculations deterministically (byte-identical to `data/cpp_mc_results.json`), executes all 25 tamper/math rejection tests, scans for leaks, and removes the ephemeral compiled binary.

## Contents

- `proof.md` — Full derivation, quantitative tables, reconciliation with Kaiser (2012) and #10142, and honest scope statement.
- `src/` — All Python and ISO C++17 verification scripts.
- `data/` — Frozen, manifest-verified JSON outputs (`symbolic_proofs.json`, `mpmath_iv_results.json`, `cpp_mc_results.json`, `eft_uq_and_tov.json`, `literature_audit.json`, `legacy_jobs_audit.json`).
- `check_output.txt` — Captured output of `bash verify.sh`.
- `manifest.json` — SHA-256 checksums (`pc-manifest/1`).
- `log.md` — Chronological engineering log (including failed attempts and caught OCR/dimensional bugs).
- `trace/events.jsonl` — Redacted `pc-trace/1` trajectory log.
- `LICENSE` — Apache-2.0 (code) / CC BY 4.0 (text and data).
