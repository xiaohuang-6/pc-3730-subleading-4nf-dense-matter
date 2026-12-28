#!/usr/bin/env python3
"""
Primary-source audit for PC-003730.

Strictly splits claims into:
  - checked_by_calculation: numeric residuals computed live from data/*.json (zero hardcoded booleans!)
  - manual_reading_only: qualitative/text claims inspected directly in PDF-printed pages (no auto-check claimed)
"""

import sys

if not __debug__:
    sys.stderr.write("ERROR: python3 -O is refused; assertions and checks must stay enabled.\n")
    sys.exit(2)

import argparse
import json
import math


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--out", default="data/literature_audit.json")
    args = ap.parse_args()

    sym = json.load(open("data/symbolic_proofs.json", "r", encoding="utf-8"))
    iv = json.load(open("data/mpmath_iv_results.json", "r", encoding="utf-8"))
    mc = json.load(open("data/cpp_mc_results.json", "r", encoding="utf-8"))
    uq = json.load(open("data/eft_uq_and_tov.json", "r", encoding="utf-8"))

    def find_n3lo_row(matter, reg, ct):
        for r in mc["n3lo_4n_at_n0"]:
            if r["matter"] == matter and r["regulator"] == reg and abs(r["CT_fm2"] - ct) < 1e-6:
                return r
        raise KeyError((matter, reg, ct))

    def find_n3lo(matter, reg, ct):
        return find_n3lo_row(matter, reg, ct)["terms_MeV"]

    def find_k12_rec(matter, n_val):
        for r in mc["n5lo_kaiser_reconcile_n0"]:
            if r["matter"] == matter and abs(r["n_fm3"] - n_val) < 1e-6:
                return r
        raise KeyError((matter, n_val))

    # Extract computed values for direct comparison against PDF-printed literature numbers
    pnm_j25 = find_n3lo("PNM", "jacobi_2.5fm_n4", 0.22)
    pnm_j20 = find_n3lo("PNM", "jacobi_2.0fm_n4", 0.22)
    pnm_unr = find_n3lo("PNM", "unreg", 0.22)
    snm_unr_p022_row = find_n3lo_row("SNM", "unreg", 0.22)
    snm_unr_p022 = snm_unr_p022_row["terms_MeV"]
    snm_r2_p022 = snm_unr_p022_row["ring2_MeV"]
    pnm_unr_p022_row = find_n3lo_row("PNM", "unreg", 0.22)
    pnm_r2_p022 = pnm_unr_p022_row["ring2_MeV"]
    pnm_tot_j25 = sum(pnm_j25[k][0] for k in ("Va", "Vc", "Ve_plus_Vf", "Vk", "Vl", "Vn"))
    pnm_tot_j20 = sum(pnm_j20[k][0] for k in ("Va", "Vc", "Ve_plus_Vf", "Vk", "Vl", "Vn"))
    pnm_tot_unr = sum(pnm_unr[k][0] for k in ("Va", "Vc", "Ve_plus_Vf", "Vk", "Vl", "Vn"))

    # Kaiser (2012) Sec. 3 3-ring comparison (mpmath_iv vs MC vs PDF "7.42 MeV")
    k12_3r_iv = float(iv["kaiser_2012_delta_4n"]["SNM_n0"]["sec3_3ring_MeV"]["mid"])
    k12_rec_snm = find_k12_rec("SNM", 0.16)
    k12_3r_mc = k12_rec_snm["ring_3_2_1_MeV"][0][0]
    k12_3r_mc_se = k12_rec_snm["ring_3_2_1_MeV"][0][1]
    k12_2r_iv = float(iv["kaiser_2012_delta_4n"]["SNM_n0"]["sec3_2ring_sum_MeV"]["mid"])
    k12_2r_mc = k12_rec_snm["ring_3_2_1_MeV"][1][0]
    k12_2r_mc_se = k12_rec_snm["ring_3_2_1_MeV"][1][1]
    k12_tot_mc = sum(k12_rec_snm["ring_3_2_1_MeV"][i][0] for i in range(3))

    # Kaiser & Milkus (2015) Class VII Eq. (4) vs MC V^n (SNM, CT=0.22 fm^2)
    km7_iv = float(iv["n3lo_exact_n0_gA129_mpi135"]["Class_VII_Vn_SNM_CT_p022_MeV"]["mid"])
    km7_mc = snm_unr_p022["Vn"][0]
    km7_mc_se = snm_unr_p022["Vn"][1]
    km5_iv = float(iv["n3lo_exact_n0_gA129_mpi135"]["Class_V_Vl_SNM_CT_p022_MeV"]["mid"])
    km5_mc = snm_unr_p022["Vl"][0]
    km5_mc_se = snm_unr_p022["Vl"][1]
    km4_iv = float(iv["n3lo_exact_n0_gA129_mpi135"]["Class_IV_Vk_sum_SNM_CT_p022_MeV"]["mid"])
    km4_mc = snm_unr_p022["Vk"][0]
    km4_mc_se = snm_unr_p022["Vk"][1]

    # Kaiser (2012) Eqs. (1)+(3) & (2)+(4) vs MC Ve+Vf (unreg, n0)
    k12_e1_iv = float(iv["n3lo_exact_n0_gA129_mpi135"]["Ve_Vf_2ring_SNM_MeV"]["mid"])
    k12_e2_iv = float(iv["n3lo_exact_n0_gA129_mpi135"]["Ve_Vf_2ring_PNM_MeV"]["mid"])

    checked = [
        {
            "id": "C01_Epelbaum_2005_vs_2007_fn5_sign",
            "source": "arXiv:nucl-th/0511025v1 Eq. (4) vs arXiv:0710.4250v1 Eqs. (3.41), (3.56), fn. 5",
            "computed_Vl_coeff_2007": sym["okubo_matrix_tests"]["footnote5_Vl_coeff_2007"]["re"],
            "computed_Vn_coeff_2007": sym["okubo_matrix_tests"]["footnote5_Vn_coeff_2007"]["re"],
            "fit_err": max(sym["okubo_matrix_tests"]["footnote5_Vl_coeff_2007"]["fit_err"],
                           sym["okubo_matrix_tests"]["footnote5_Vn_coeff_2007"]["fit_err"]),
        },
        {
            "id": "C02_N4LO_nu5_vanishing_topology_and_Okubo",
            "source": "Weinberg counting (nucl-th/0511025v1 Eq. (3); 2402.14032 Sec. 4.2 Eq. (4.6)); momentum-resolved standard static Okubo UT",
            "nu5_topologies_checked": sym["topology_enumeration"]["4N_nu5_total_count"],
            "nu5_parity_survivors": sym["topology_enumeration"]["4N_nu5_survivors"],
            "max_parity_identity_residual": sym["topology_enumeration"]["max_parity_identity_residual"],
            "mom_resolved_nu5_cases_checked": len(sym["momentum_resolved_okubo"]["nu5_connected_cases"]),
            "max_mom_resolved_nu5_abs_V": max(
                v["abs_total"] if "abs_total" in v else (max(v["abs_AB"], v["abs_BA"]) if "abs_AB" in v else max(v.values()))
                for v in sym["momentum_resolved_okubo"]["nu5_connected_cases"].values()
            ),
            "nu6_c3_c3_scalar_leg_abs_err": sym["momentum_resolved_okubo"]["nu6_scalar_leg_controls"]["c3_c3"]["abs_err"],
            "nu6_cD_c3_scalar_leg_abs_err": sym["momentum_resolved_okubo"]["nu6_scalar_leg_controls"]["cD_c3"]["abs_err"],
            "nu6_cD_cD_scalar_leg_abs_err": sym["momentum_resolved_okubo"]["nu6_scalar_leg_controls"]["cD_cD"]["abs_err"],
            "disconnected_V2xV2_abs_total": sym["momentum_resolved_okubo"]["disconnected_control_V2_01_x_V2_23"]["abs_total"],
        },
        {
            "id": "C03_Tews13_PNM_N3LO_4N_n0",
            "source": "arXiv:1206.0025v3 p. 3 (-0.174 +- 0.010 MeV)",
            "paper_val_MeV": -0.174,
            "paper_unc_MeV": 0.010,
            "mc_jacobi_2.5fm_MeV": pnm_tot_j25,
            "mc_jacobi_2.0fm_MeV": pnm_tot_j20,
            "mc_unreg_MeV": pnm_tot_unr,
            "diff_j25_minus_paper_MeV": pnm_tot_j25 - (-0.174),
        },
        {
            "id": "C04_Kruger13_PNM_Va_Ve_Vf_n0",
            "source": "arXiv:1304.2212v1 (Va=-0.16, Ve=-0.25, Vf=+0.22, tot=-0.18 MeV)",
            "mc_Va_j25_MeV": pnm_j25["Va"][0],
            "mc_Ve_j25_MeV": pnm_j25["Ve"][0],
            "mc_Vf_j25_MeV": pnm_j25["Vf"][0],
            "mc_Ve_plus_Vf_unreg_MeV": pnm_unr["Ve_plus_Vf"][0],
            "paper_Ve_plus_Vf_unreg_MeV": -0.011,
            "diff_Va_MeV": pnm_j25["Va"][0] - (-0.16),
            "diff_Ve_MeV": pnm_j25["Ve"][0] - (-0.25),
            "diff_Vf_MeV": pnm_j25["Vf"][0] - 0.22,
        },
        {
            "id": "C05_Kaiser12_Eq5_Delta_saturation_map",
            "source": "arXiv:1209.4556v1 Eq. (5) vs Delta-less (c1=0, c3=-gA^2/(2 Delta), c4=+gA^2/(4 Delta))",
            "sympy_matrix_zero_failures": sym["sympy_traces"]["kaiser_eq5_delta_saturation_zero_failures"],
        },
        {
            "id": "C06_Kaiser12_Eq6_SNM_3ring_n0",
            "source": "arXiv:1209.4556v1 Eq. (6) & p. 7 (7.42 MeV)",
            "paper_MeV": 7.42,
            "mpmath_iv_MeV": k12_3r_iv,
            "cpp_mc_12d_MeV": k12_3r_mc,
            "cpp_mc_serr_MeV": k12_3r_mc_se,
            "iv_minus_mc_MeV": k12_3r_iv - k12_3r_mc,
            "iv_minus_mc_sigma": abs(k12_3r_iv - k12_3r_mc) / max(k12_3r_mc_se, 1e-12),
        },
        {
            "id": "C07_Kaiser12_Eq8_14_SNM_2ring_n0",
            "source": "arXiv:1209.4556v1 Eqs. (8), (14)",
            "mpmath_iv_MeV": k12_2r_iv,
            "cpp_mc_12d_MeV": k12_2r_mc,
            "cpp_mc_serr_MeV": k12_2r_mc_se,
            "iv_minus_mc_MeV": k12_2r_iv - k12_2r_mc,
            "iv_minus_mc_sigma": abs(k12_2r_iv - k12_2r_mc) / max(k12_2r_mc_se, 1e-12),
            "sec3_total_mc_3plus2plus1_MeV": k12_tot_mc,
        },
        {
            "id": "C08_Kaiser12_Eq1_Eq2_ratio",
            "source": "arXiv:1209.4556v1 Eqs. (1)-(2) (PNM/SNM = -1/6 at equal u)",
            "mpmath_iv_err": iv["self_checks"]["K12_eq2_over_eq1_plus_1_6_err"],
            "vef_2ring_snm_iv_MeV": k12_e1_iv,
            "vef_2ring_pnm_iv_MeV": k12_e2_iv,
        },
        {
            "id": "C09_KM15_ClassVII_Eq4_vs_Eq2_vs_MC",
            "source": "arXiv:1508.07323v1 Eqs. (1), (2), (4) (SNM, CT=0.22 fm^2, gA=1.29, mpi=135)",
            "mpmath_iv_eq4_MeV": km7_iv,
            "iv_eq4_minus_eq2_MeV": iv["self_checks"]["KM_eq4_vs_eq2_err_MeV"],
            "chiral_limit_rel_err_u1e6": iv["self_checks"]["KM_eq4_chiral_limit_rel_err_at_u1e6"],
            "cpp_mc_12d_MeV": km7_mc,
            "cpp_mc_serr_MeV": km7_mc_se,
            "iv_minus_mc_MeV": km7_iv - km7_mc,
            "iv_minus_mc_sigma": abs(km7_iv - km7_mc) / max(km7_mc_se, 1e-12),
        },
        {
            "id": "C10_KM15_ClassV_ClassIV_vs_MC",
            "source": "arXiv:1508.07323v1 Eqs. (6), (8), (9) (SNM, CT=0.22 fm^2)",
            "ClassV_iv_MeV": km5_iv,
            "ClassV_mc_MeV": km5_mc,
            "ClassV_sigma": abs(km5_iv - km5_mc) / max(km5_mc_se, 1e-12),
            "ClassIV_iv_MeV": km4_iv,
            "ClassIV_mc_MeV": km4_mc,
            "ClassIV_sigma": abs(km4_iv - km4_mc) / max(km4_mc_se, 1e-12),
        },
        {
            "id": "C11_PNM_exact_selection_rules",
            "source": "arXiv:1206.0025v3 p. 3; arXiv:1508.07323v1 Secs. 2.1-2.4",
            "sympy_Vn_nonzero": sym["sympy_traces"]["pnm_exact_zeros"]["Vn_pnm_all_coset_nonzero_entries"],
            "sympy_Vk_nonzero": sym["sympy_traces"]["pnm_exact_zeros"]["Vk_pnm_all_coset_nonzero_entries"],
            "sympy_Vc_delta": sym["sympy_traces"]["pnm_exact_zeros"]["Vc_pnm_delta_term"],
            "sympy_eps3": sym["sympy_traces"]["pnm_exact_zeros"]["eps3_pnm_isospin"],
            "sympy_cD_4N_nonzero": sym["sympy_traces"]["pnm_exact_zeros"]["cD_4N_pnm_A01_sigma_A01_entries"],
            "mc_pnm_max_abs_zero_channels_MeV": max(
                abs(pnm_unr[k][0]) for k in ("Vc", "Vk", "Vl", "Vn")
            ),
        },
        {
            "id": "C12_Hinderer08_k2_Newtonian_limit",
            "source": "Hinderer (2008) ApJ 677, 1216 Eq. (23) (y=2, C->0 => k_2 -> 3/4)",
            "abs_err_at_C_1e4": uq["k2_newtonian_limit_err"],
            "n1_polytrope_k2_rel_err": uq["n1_polytrope_k2_rel_err"],
        },
        {
            "id": "C13_KM15_ClassI_ClassII_ClassIV_2ring_vs_MC",
            "source": "arXiv:1508.07323v1 Eqs. (8), (9), (11), (20), (21) vs 12D operator MC",
            "Va_SNM_2r_iv_MeV": float(iv["n3lo_exact_n0_gA129_mpi135"]["Class_I_Va_2ring_SNM_MeV"]["mid"]),
            "Va_SNM_2r_mc_MeV": snm_r2_p022["Va"][0],
            "Va_PNM_2r_iv_MeV": float(iv["n3lo_exact_n0_gA129_mpi135"]["Class_I_Va_2ring_PNM_MeV"]["mid"]),
            "Va_PNM_2r_mc_MeV": pnm_r2_p022["Va"][0],
            "Vc_SNM_2r_iv_MeV": float(iv["n3lo_exact_n0_gA129_mpi135"]["Class_II_Vc_2ring_SNM_MeV"]["mid"]),
            "Vc_SNM_2r_mc_MeV": snm_r2_p022["Vc"][0],
            "Vk_SNM_2r_iv_MeV": float(iv["n3lo_exact_n0_gA129_mpi135"]["Class_IV_Vk_2ring_SNM_CT_p022_MeV"]["mid"]),
            "Vk_SNM_2r_mc_MeV": snm_r2_p022["Vk"][0],
            "Vk_SNM_X1r_iv_MeV": float(iv["n3lo_exact_n0_gA129_mpi135"]["Class_IV_Vk_X1ring_SNM_CT_p022_MeV"]["mid"]),
            "Vk_SNM_X1r_mc_MeV": snm_unr_p022["Vk"][0] - snm_r2_p022["Vk"][0],
        },
        {
            "id": "C14_Kaiser12_Fig13_matched_Sec2_Sec3_Sec4_totals",
            "source": "arXiv:1209.4556v1 Secs. 2-4 & Fig. 13 (2.35 MeV SNM n0; 23.3 MeV SNM 2n0; 11.6 MeV PNM 2n0)",
            "SNM_n0_3p2_over_3_frac": iv["self_checks"]["K12_SNM_3plus2_over_3_fraction"],
            "SNM_n0_sec2_MeV": float(iv["kaiser_2012_delta_4n"]["SNM_n0"]["sec2_2ring_VeVf_MeV"]["mid"]) + mc["kaiser12_eq3_4_check"]["SNM_eq3_n0_MeV"][0],
            "SNM_n0_sec3_plus_sec4_subtotal_MeV": k12_tot_mc + float(iv["kaiser_2012_delta_4n"]["SNM_n0"]["sec4_doubleDelta_sum_MeV"]["mid"]),
            "SNM_n0_fig13_matched_total_MeV": (
                float(iv["kaiser_2012_delta_4n"]["SNM_n0"]["sec2_2ring_VeVf_MeV"]["mid"])
                + mc["kaiser12_eq3_4_check"]["SNM_eq3_n0_MeV"][0]
                + k12_tot_mc
                + float(iv["kaiser_2012_delta_4n"]["SNM_n0"]["sec4_doubleDelta_sum_MeV"]["mid"])
            ),
            "PNM_n0_sec2_MeV": float(iv["kaiser_2012_delta_4n"]["PNM_n0"]["sec2_2ring_VeVf_MeV"]["mid"]) + mc["kaiser12_eq3_4_check"]["PNM_eq4_n0_MeV"][0],
            "PNM_n0_fig13_matched_total_MeV": (
                float(iv["kaiser_2012_delta_4n"]["PNM_n0"]["sec2_2ring_VeVf_MeV"]["mid"])
                + mc["kaiser12_eq3_4_check"]["PNM_eq4_n0_MeV"][0]
                + sum(find_k12_rec("PNM", 0.16)["ring_3_2_1_MeV"][i][0] for i in range(3))
                + float(iv["kaiser_2012_delta_4n"]["PNM_n0"]["sec4_doubleDelta_sum_MeV"]["mid"])
            ),
            "SNM_2n0_sec2_MeV": float(iv["kaiser_2012_delta_4n"]["SNM_2n0"]["sec2_2ring_VeVf_MeV"]["mid"]) + mc["kaiser12_eq3_4_check"]["SNM_eq3_2n0_MeV"][0],
            "SNM_2n0_sec3_plus_sec4_subtotal_MeV": sum(find_k12_rec("SNM", 0.32)["ring_3_2_1_MeV"][i][0] for i in range(3)) + float(iv["kaiser_2012_delta_4n"]["SNM_2n0"]["sec4_doubleDelta_sum_MeV"]["mid"]),
            "SNM_2n0_fig13_matched_total_MeV": (
                float(iv["kaiser_2012_delta_4n"]["SNM_2n0"]["sec2_2ring_VeVf_MeV"]["mid"])
                + mc["kaiser12_eq3_4_check"]["SNM_eq3_2n0_MeV"][0]
                + sum(find_k12_rec("SNM", 0.32)["ring_3_2_1_MeV"][i][0] for i in range(3))
                + float(iv["kaiser_2012_delta_4n"]["SNM_2n0"]["sec4_doubleDelta_sum_MeV"]["mid"])
            ),
            "PNM_2n0_sec2_MeV": float(iv["kaiser_2012_delta_4n"]["PNM_2n0"]["sec2_2ring_VeVf_MeV"]["mid"]) + mc["kaiser12_eq3_4_check"]["PNM_eq4_2n0_MeV"][0],
            "PNM_2n0_sec3_plus_sec4_subtotal_MeV": sum(find_k12_rec("PNM", 0.32)["ring_3_2_1_MeV"][i][0] for i in range(3)) + float(iv["kaiser_2012_delta_4n"]["PNM_2n0"]["sec4_doubleDelta_sum_MeV"]["mid"]),
            "PNM_2n0_fig13_matched_total_MeV": (
                float(iv["kaiser_2012_delta_4n"]["PNM_2n0"]["sec2_2ring_VeVf_MeV"]["mid"])
                + mc["kaiser12_eq3_4_check"]["PNM_eq4_2n0_MeV"][0]
                + sum(find_k12_rec("PNM", 0.32)["ring_3_2_1_MeV"][i][0] for i in range(3))
                + float(iv["kaiser_2012_delta_4n"]["PNM_2n0"]["sec4_doubleDelta_sum_MeV"]["mid"])
            ),
            "KS_diff_err": iv["self_checks"]["KS_analytic_vs_diff_err"],
            "KT_diff_err": iv["self_checks"]["KT_analytic_vs_diff_err"],
        },
        {
            "id": "C15_fixed_pointwise_truncation_Lb600_Kaiser12_crossings",
            "source": "Fixed pointwise naturalness estimate (c_bar=1, E_ref=16(n/n0)^0.65) vs Drischler+ 2020 (arXiv:2004.07232v2) Lambda_b=600 MeV",
            "n0p02_exceeds_Kaiser12": next(r for r in uq["fixed_pointwise_truncation_model"]["Lambda_b_600MeV"] if abs(r["n_fm3"] - 0.02) < 1e-9)["exceeds_N4LO_pt_Kaiser12_Delta"],
            "n0p02_ratio_Kaiser12": next(r for r in uq["fixed_pointwise_truncation_model"]["Lambda_b_600MeV"] if abs(r["n_fm3"] - 0.02) < 1e-9)["ratio_Kaiser12_Delta_to_N4LO_pt"],
            "n0p04_exceeds_Kaiser12": next(r for r in uq["fixed_pointwise_truncation_model"]["Lambda_b_600MeV"] if abs(r["n_fm3"] - 0.04) < 1e-9)["exceeds_N4LO_pt_Kaiser12_Delta"],
            "n0p04_ratio_Kaiser12": next(r for r in uq["fixed_pointwise_truncation_model"]["Lambda_b_600MeV"] if abs(r["n_fm3"] - 0.04) < 1e-9)["ratio_Kaiser12_Delta_to_N4LO_pt"],
            "n_ge_0p08_all_exceed_Kaiser12": all(
                r["exceeds_N4LO_pt_Kaiser12_Delta"]
                for r in uq["fixed_pointwise_truncation_model"]["Lambda_b_600MeV"]
                if r["n_fm3"] >= 0.08
            ),
            "Set1_N2LO_j500_n0_abs_Delta_L_over_4p1": uq["symmetry_energy_shifts_n0"]["RKE18_Set1_N2LO|jacobi_500MeV_n2"]["size_ratio_abs_Delta_L_over_total_L_unc_4p1"],
        },
    ]

    manual = [
        {
            "id": "M01_Baym18_posed_problem",
            "source": "arXiv:1707.04966v2 (Rep. Prog. Phys. 81, 056902 (2018))",
            "note": "Posed problem context for dense-matter EOS and multi-nucleon forces in neutron stars; read locally, not redistributed.",
        },
        {
            "id": "M02_MachleidtSammarruca24_Sec4_2",
            "source": "arXiv:2402.14032 (Prog. Part. Nucl. Phys. 137, 104117 (2024)) Sec. 4.2 Eq. (4.6) p. 32",
            "note": "States connected 4NF enters at nu=4 (N3LO) with no free parameters and cites Kaiser et al. [161, 162]; does not derive nu=5 vanishing.",
        },
        {
            "id": "M03_Drischler19_4N_HF_range",
            "source": "arXiv:1710.08220v2 (PRL 122, 042501 (2019)) p. 4",
            "note": "Reports N3LO 4N Hartree-Fock energies around -(150-200) keV at n0 in both PNM and SNM with nonlocal regulator.",
        },
        {
            "id": "M04_Drischler20_Bayesian_GP_constraints",
            "source": "arXiv:2004.07232v2 (PRL 125, 202702 (2020)) Eq. (5) and text",
            "note": "Reports Sv = 31.7 +/- 1.1 MeV, L = 59.8 +/- 4.1 MeV at n0, breakdown scale Lambda_b consistent with 600 MeV, and E_A(n0) = -15.86 +/- 0.57 MeV.",
        },
        {
            "id": "M05_Tews13_N3LO_3N_sizes",
            "source": "arXiv:1206.0025v3 (PRL 110, 032504 (2013)) p. 3",
            "note": "Reports N3LO 3N PNM HF sizes at n0: V_2pi-1pi ~ -3.6 MeV, V_ring ~ +3.3 MeV, V_2pi-cont ~ -2.8 to +1.3 MeV (why #10142 truncated EOS was incomplete).",
        },
        {
            "id": "M06_Reinert18_TableI_piN_LECs",
            "source": "arXiv:1711.08821 (EPJA 54, 86 (2018)) Table I p. 21",
            "note": "Roy-Steiner Set 1 and Set 2 piN LECs (c1, c2, c3, c4) at N2LO, N3LO, N4LO read directly from PDF Table I.",
        },
        {
            "id": "M07_Prior_issue_10142_and_review",
            "source": "OpenRSI-Foundation/physics-commons#10142 (OPEN, needs-changes)",
            "note": "Read issue body and Schuture review comment #8118583173; this submission withdraws any incomplete LO-N4LO EOS claim and explicitly cites/reconciles Kaiser (arXiv:1209.4556).",
        },
    ]

    report = {
        "checked_by_calculation": checked,
        "manual_reading_only": manual,
    }

    if args.verify:
        with open(args.out, "r", encoding="utf-8") as fh:
            ref = json.load(fh)
        assert report == ref, "Literature audit mismatch!"
        print(f"LIT_AUDIT_VERIFY=PASS checked={len(checked)} manual={len(manual)}")
    else:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, sort_keys=True)
            fh.write("\n")
        print(json.dumps(checked, indent=2))


if __name__ == "__main__":
    main()
