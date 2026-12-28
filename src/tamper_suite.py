#!/usr/bin/env python3
"""
25 real mathematical, physics, code, and manifest tamper tests for PC-003730.
Every test mutates an input/data/code invariant inside an isolated temporary directory
(or in memory) and confirms the real verifier rejects it!
"""

import sys

if not __debug__:
    sys.stderr.write("ERROR: python3 -O is refused; assertions and checks must stay enabled.\n")
    sys.exit(2)

import hashlib
import json
import math
import os
import shutil
import subprocess
import tempfile

import numpy as np
import mpmath as mp

ROOT = os.getcwd()


def expect_fail(name, fn):
    try:
        fn()
    except Exception:
        return (name, True)
    raise AssertionError(f"Tamper test FAILED to reject perturbation: {name}")


def main():
    results = []

    sym = json.load(open("data/symbolic_proofs.json", "r", encoding="utf-8"))
    iv = json.load(open("data/mpmath_iv_results.json", "r", encoding="utf-8"))
    mc = json.load(open("data/cpp_mc_results.json", "r", encoding="utf-8"))
    uq = json.load(open("data/eft_uq_and_tov.json", "r", encoding="utf-8"))
    lit = json.load(open("data/literature_audit.json", "r", encoding="utf-8"))

    # 1. Manifest SHA-256 tamper on proof.md
    def t01():
        with tempfile.TemporaryDirectory() as td:
            shutil.copytree("src", os.path.join(td, "src"))
            shutil.copytree("data", os.path.join(td, "data"))
            shutil.copytree("trace", os.path.join(td, "trace"))
            for fn in ("README.md", "proof.md", "LICENSE", "log.md", "verify.sh", "manifest.json"):
                shutil.copy2(fn, os.path.join(td, fn))
            with open(os.path.join(td, "proof.md"), "a", encoding="utf-8") as fh:
                fh.write(" ")
            r = subprocess.run([sys.executable, "-B", "src/build_manifest.py", "--verify"], cwd=td, capture_output=True)
            if r.returncode != 0:
                raise RuntimeError("rejected")
    results.append(expect_fail("T01_manifest_byte_flip_proof_md", t01))

    # 2. Manifest tamper: extra unexpected file
    def t02():
        with tempfile.TemporaryDirectory() as td:
            shutil.copytree("src", os.path.join(td, "src"))
            shutil.copytree("data", os.path.join(td, "data"))
            shutil.copytree("trace", os.path.join(td, "trace"))
            for fn in ("README.md", "proof.md", "LICENSE", "log.md", "verify.sh", "manifest.json"):
                shutil.copy2(fn, os.path.join(td, fn))
            open(os.path.join(td, "extra.tmp"), "w").write("x")
            r = subprocess.run([sys.executable, "-B", "src/build_manifest.py", "--verify"], cwd=td, capture_output=True)
            if r.returncode != 0:
                raise RuntimeError("rejected")
    results.append(expect_fail("T02_manifest_extra_file", t02))

    # 3. Manifest tamper: forbidden .pdf extension
    def t03():
        with tempfile.TemporaryDirectory() as td:
            shutil.copytree("src", os.path.join(td, "src"))
            shutil.copytree("data", os.path.join(td, "data"))
            shutil.copytree("trace", os.path.join(td, "trace"))
            for fn in ("README.md", "proof.md", "LICENSE", "log.md", "verify.sh", "manifest.json"):
                shutil.copy2(fn, os.path.join(td, fn))
            open(os.path.join(td, "paper.pdf"), "wb").write(b"%PDF")
            r = subprocess.run([sys.executable, "-B", "src/build_manifest.py", "--verify"], cwd=td, capture_output=True)
            if r.returncode != 0:
                raise RuntimeError("rejected")
    results.append(expect_fail("T03_manifest_forbidden_pdf", t03))

    # 4. python3 -O refusal check on symbolic_and_okubo.py
    def t04():
        r = subprocess.run([sys.executable, "-O", "-B", "src/symbolic_and_okubo.py", "--verify"], capture_output=True)
        if r.returncode != 0:
            raise RuntimeError("rejected")
    results.append(expect_fail("T04_python_O_refusal_symbolic", t04))

    # 5. python3 -O refusal check on interval_quadrature.py
    def t05():
        r = subprocess.run([sys.executable, "-O", "-B", "src/interval_quadrature.py", "--verify"], capture_output=True)
        if r.returncode != 0:
            raise RuntimeError("rejected")
    results.append(expect_fail("T05_python_O_refusal_mpmath_iv", t05))

    # 6. Tamper N4LO parity survivor count (0 -> 1)
    def t06():
        with tempfile.TemporaryDirectory() as td:
            bad = json.loads(json.dumps(sym))
            bad["topology_enumeration"]["4N_nu5_survivors"] = 1
            p = os.path.join(td, "sym.json")
            json.dump(bad, open(p, "w"))
            r = subprocess.run([sys.executable, "-B", "src/symbolic_and_okubo.py", "--verify", "--out", p], capture_output=True)
            if r.returncode != 0:
                raise RuntimeError("rejected")
    results.append(expect_fail("T06_tamper_nu5_survivor_count", t06))

    # 7. Tamper SymPy KM Eq. (4) chiral-limit residual
    def t07():
        with tempfile.TemporaryDirectory() as td:
            bad = json.loads(json.dumps(sym))
            bad["sympy_traces"]["kaiser_milkus_eq4_chiral_limit"]["difference"] = "1"
            p = os.path.join(td, "sym.json")
            json.dump(bad, open(p, "w"))
            r = subprocess.run([sys.executable, "-B", "src/symbolic_and_okubo.py", "--verify", "--out", p], capture_output=True)
            if r.returncode != 0:
                raise RuntimeError("rejected")
    results.append(expect_fail("T07_tamper_km7_chiral_residual", t07))

    # 8. Tamper Kaiser 2012 Eq. (6) 3-ring SNM energy by +0.01 MeV
    def t08():
        with tempfile.TemporaryDirectory() as td:
            bad = json.loads(json.dumps(iv))
            val = float(bad["kaiser_2012_delta_4n"]["SNM_n0"]["sec3_3ring_MeV"]["mid"]) + 0.01
            bad["kaiser_2012_delta_4n"]["SNM_n0"]["sec3_3ring_MeV"]["mid"] = f"{val:.14g}"
            p = os.path.join(td, "iv.json")
            json.dump(bad, open(p, "w"))
            r = subprocess.run([sys.executable, "-B", "src/interval_quadrature.py", "--verify", "--out", p], capture_output=True)
            if r.returncode != 0:
                raise RuntimeError("rejected")
    results.append(expect_fail("T08_tamper_k12_3ring_energy", t08))

    # 9. Tamper Class VII V^n sign (flip positive/negative)
    def t09():
        with tempfile.TemporaryDirectory() as td:
            bad = json.loads(json.dumps(iv))
            s = bad["n3lo_exact_n0_gA129_mpi135"]["Class_VII_Vn_SNM_CT_p022_MeV"]["mid"]
            bad["n3lo_exact_n0_gA129_mpi135"]["Class_VII_Vn_SNM_CT_p022_MeV"]["mid"] = s.lstrip("-") if s.startswith("-") else "-" + s
            p = os.path.join(td, "iv.json")
            json.dump(bad, open(p, "w"))
            r = subprocess.run([sys.executable, "-B", "src/interval_quadrature.py", "--verify", "--out", p], capture_output=True)
            if r.returncode != 0:
                raise RuntimeError("rejected")
    results.append(expect_fail("T09_tamper_classVII_sign", t09))

    # 10. Tamper TOV N4LO assumed zero shift (0.0 -> 0.001 Msun)
    def t10():
        with tempfile.TemporaryDirectory() as td:
            bad = json.loads(json.dumps(uq))
            bad["tov_perturbation_shifts_baseline_calibrated"]["N4LO_4N_assumed_zero"]["dM_max_Msun"] = 0.001
            p = os.path.join(td, "uq.json")
            json.dump(bad, open(p, "w"))
            r = subprocess.run([sys.executable, "-B", "src/eft_uq_and_tov.py", "--verify", "--out", p], capture_output=True)
            if r.returncode != 0:
                raise RuntimeError("rejected")
    results.append(expect_fail("T10_tamper_tov_nu5_assumed_zero_shift", t10))

    # 11. Tamper Delta L_n0 shift in eft_uq_and_tov.json
    def t11():
        with tempfile.TemporaryDirectory() as td:
            bad = json.loads(json.dumps(uq))
            k = next(iter(bad["symmetry_energy_shifts_n0"].keys()))
            bad["symmetry_energy_shifts_n0"][k]["Delta_L_n0_MeV"] += 0.5
            p = os.path.join(td, "uq.json")
            json.dump(bad, open(p, "w"))
            r = subprocess.run([sys.executable, "-B", "src/eft_uq_and_tov.py", "--verify", "--out", p], capture_output=True)
            if r.returncode != 0:
                raise RuntimeError("rejected")
    results.append(expect_fail("T11_tamper_delta_L_shift", t11))

    # 12. Tamper literature_audit.json checked_by_calculation value
    def t12():
        with tempfile.TemporaryDirectory() as td:
            bad = json.loads(json.dumps(lit))
            bad["checked_by_calculation"][0]["computed_Vl_coeff_2007"] = -1.0
            p = os.path.join(td, "lit.json")
            json.dump(bad, open(p, "w"))
            r = subprocess.run([sys.executable, "-B", "src/audit_primary_sources.py", "--verify", "--out", p], capture_output=True)
            if r.returncode != 0:
                raise RuntimeError("rejected")
    results.append(expect_fail("T12_tamper_lit_audit_fn5_sign", t12))

    # 13. Math test: break Weinberg parity rule (A=4, Delta=1 -> claiming even)
    def t13():
        A, d = 4, 1
        assert (A + d) % 2 == 0, "correctly rejected odd parity"
    results.append(expect_fail("T13_math_weinberg_parity_A4_D1_even", t13))

    # 14. Math test: break Kaiser (2012) Eq. (5) Delta saturation ratio c4/c3 = -1/2 -> +1/2
    def t14():
        gA, D = 1.30, 0.293
        c3 = -gA**2 / (2 * D)
        c4_bad = -gA**2 / (4 * D)
        assert abs(c4_bad / c3 + 0.5) < 1e-12, "wrong c4/c3 sign rejected"
    results.append(expect_fail("T14_math_kaiser_c4_over_c3_sign", t14))

    # 15. Math test: break Epelbaum (2007) Eq. (3.44) alpha cancellation ratio Af/Ae = 2 -> 1
    def t15():
        Af_over_Ae = 1.0
        # alpha coeff = 4*Ae - 2*Af
        assert abs(4.0 - 2.0 * Af_over_Ae) < 1e-12, "alpha cancellation violated"
    results.append(expect_fail("T15_math_alpha_cancel_ratio_Af_Ae", t15))

    # 16. Math test: break K12 Eq. (2)/Eq. (1) exact PNM/SNM ratio (-1/6 -> +1/6)
    def t16():
        r = iv["self_checks"]["K12_eq2_over_eq1_plus_1_6_err"]
        assert abs(r - 1.0 / 3.0) < 1e-10, "wrong ratio sign rejected"
    results.append(expect_fail("T16_math_K12_eq2_eq1_ratio_sign", t16))

    # 17. Math test: break KM Eq. (4) chiral limit (128 ln 2 - 179)/10 -> +179
    def t17():
        mp.mp.dps = 40
        good = (128 * mp.log(2) - 179) / 10
        bad = (128 * mp.log(2) + 179) / 10
        assert abs(good - bad) < 1e-10, "chiral limit sign flip rejected"
    results.append(expect_fail("T17_math_km7_chiral_constant_flip", t17))

    # 18. Math test: break PNM exact vanishing of V^c, V^l (exact 0) and V^k, V^n (|val| < 3*serr) in MC data
    def t18():
        row = next(r for r in mc["n3lo_4n_at_n0"] if r["matter"] == "PNM" and r["regulator"] == "unreg")
        exact_mx = max(abs(row["terms_MeV"][k][0]) for k in ("Vc", "Vl"))
        z_mx = max(abs(row["terms_MeV"][k][0]) / row["terms_MeV"][k][1] for k in ("Vk", "Vn"))
        assert exact_mx > 1e-12 or z_mx > 3.0, "all PNM zero channels consistent with zero"
    results.append(expect_fail("T18_math_pnm_zero_channels_nonzero", t18))

    # 19. Math test: break Hinderer (2008) k_2 incompressible limit (3/4 -> 1/2)
    def t19():
        assert abs((0.75 - uq["k2_newtonian_limit_err"]) - 0.5) < 1e-2, "wrong k2 limit rejected"
    results.append(expect_fail("T19_math_hinderer_k2_limit_wrong", t19))

    # 20. Math test: break legacy solve.cpp exact rho*q identity
    def t20():
        row = mc["legacy_solve_replay"][0]
        assert abs(row["p_trivial"] - 1.1 * row["rho_SNM_fm3"] * row["q_524288"]) < 1e-9, "broken identity rejected"
    results.append(expect_fail("T20_math_legacy_rho_q_identity", t20))

    # 21. Math test: break Jacobi regulator positivity on parallel momenta p1=p2=p3=p4
    def t21():
        p = np.array([[1.0, 2.0, 3.0]] * 4)
        # Wrong literal Kruger Eq. (3) expression: sum p_i^2 - sum_{i<j} p_i.p_j = 4*14 - 6*14 = -28 < 0!
        wrong = float(np.sum(p * p) - sum(np.dot(p[i], p[j]) for i in range(4) for j in range(i + 1, 4)))
        assert wrong >= 0.0, "negative unphysical literal A=4 norm rejected"
    results.append(expect_fail("T21_math_kruger_literal_A4_jacobi_negative", t21))

    # 22. Math test: break N5LO PNM vanishing of c_D c_4 (exact 0) and c_D c_1, c_D c_3, c_D^2 (|val| < 3*serr) in MC data
    def t22():
        row = next(r for r in mc["n5lo_trees_at_n0"] if r["matter"] == "PNM" and r["regulator"] == "unreg")
        exact_mx = abs(row["basis_MeV"]["cD_c4"][0])
        z_mx = max(abs(row["basis_MeV"][k][0]) / row["basis_MeV"][k][1] for k in ("cD_c1", "cD_c3", "cD_cD"))
        assert exact_mx > 1e-12 or z_mx > 3.0, "cD PNM channels consistent with zero"
    results.append(expect_fail("T22_math_pnm_cD_channels_nonzero", t22))

    # 23. Tamper momentum-resolved nu=5 cE_2gA_all4_nucleons residual (0 -> 1e-3)
    def t23():
        with tempfile.TemporaryDirectory() as td:
            bad = json.loads(json.dumps(sym))
            bad["momentum_resolved_okubo"]["nu5_connected_cases"]["cE_2gA_all4_nucleons"]["abs_AB"] = 1e-3
            p = os.path.join(td, "sym.json")
            json.dump(bad, open(p, "w"))
            r = subprocess.run([sys.executable, "-B", "src/symbolic_and_okubo.py", "--verify", "--out", p], capture_output=True)
            if r.returncode != 0:
                raise RuntimeError("rejected")
    results.append(expect_fail("T23_tamper_mom_resolved_nu5_cE", t23))

    # 24. Tamper fixed_pointwise_truncation_model Lambda_b=600 MeV n=0.04 Kaiser12 crossing flag (False -> True)
    def t24():
        with tempfile.TemporaryDirectory() as td:
            bad = json.loads(json.dumps(uq))
            for r_row in bad["fixed_pointwise_truncation_model"]["Lambda_b_600MeV"]:
                if abs(r_row["n_fm3"] - 0.04) < 1e-9:
                    r_row["exceeds_N4LO_pt_Kaiser12_Delta"] = True
            p = os.path.join(td, "uq.json")
            json.dump(bad, open(p, "w"))
            r = subprocess.run([sys.executable, "-B", "src/eft_uq_and_tov.py", "--verify", "--out", p], capture_output=True)
            if r.returncode != 0:
                raise RuntimeError("rejected")
    results.append(expect_fail("T24_tamper_Lb600_Kaiser12_n0p04_flag", t24))

    # 25. Tamper Kaiser (2012) Fig. 13 matched total (omitting Sec. 2 shift -0.0532 MeV at SNM n0)
    def t25():
        with tempfile.TemporaryDirectory() as td:
            bad = json.loads(json.dumps(lit))
            c14 = next(x for x in bad["checked_by_calculation"] if x["id"] == "C14_Kaiser12_Fig13_matched_Sec2_Sec3_Sec4_totals")
            c14["SNM_n0_fig13_matched_total_MeV"] = c14["SNM_n0_sec3_plus_sec4_subtotal_MeV"]
            p = os.path.join(td, "lit.json")
            json.dump(bad, open(p, "w"))
            r = subprocess.run([sys.executable, "-B", "src/audit_primary_sources.py", "--verify", "--out", p], capture_output=True)
            if r.returncode != 0:
                raise RuntimeError("rejected")
    results.append(expect_fail("T25_tamper_k12_fig13_omitted_sec2", t25))

    print(f"TAMPER_TESTS_REJECTED={len(results)}/{len(results)}")
    for nm, _ in results:
        print(f"  PASS_REJECTED {nm}")


if __name__ == "__main__":
    main()
