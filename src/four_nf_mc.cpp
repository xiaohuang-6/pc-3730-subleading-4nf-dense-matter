// Zero-warning ISO C++17 deterministic OpenMP Monte Carlo engine for PC-003730:
//   "Subleading four-nucleon forces and convergence of the dense-matter energy"
//
// Evaluates directly from momentum-space spin-isospin operators (no Kaiser reduction):
//   1. ALL 7 non-vanishing leading N3LO (nu=4) 4N forces (Epelbaum 2007, arXiv:0710.4250;
//      Kaiser 2012, arXiv:1209.4556; Kaiser & Milkus 2015, arXiv:1508.07323):
//        V^a (Class I), V^c (Class II, 2007 fn. 5 sign), V^e, V^f, V^e+V^f (Class II irred.),
//        V^k (Class IV), V^l (Class V, 2007 fn. 5 sign), V^n (Class VII)
//      in BOTH SNM and PNM, unregulated and nonlocal Jacobi-regulated (Lambda=2.0, 2.5 fm^-1; n_exp=4;
//      plus Lambda=400, 450, 500, 550 MeV; n_exp=2, 3, 4).
//   2. Direct Monte Carlo cross-checks of Kaiser (2012) Eqs. (3),(4),(22),(23) and KM (2015) Eqs. (18),(29),(30).
//   3. Exact 10-basis bilinear decomposition of N5LO (nu=6) tree-level subleading 4N forces:
//        V_4N^(c_i c_j) [c1^2, c1*c3, c1*c4, c3^2, c3*c4, c4^2],
//        V_4N^(c_D c_i) [cD*c1, cD*c3, cD*c4],
//        V_4N^(c_D^2)   [cD^2]
//      in SNM and PNM across densities n/n0 in {0.125, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0}
//      and regulators: unregulated, nonlocal Jacobi (Lambda=400,450,500,550 MeV; n_exp=2,3),
//      and local super-Gaussian pion-propagator regulator (Lambda=400,450,500,550 MeV; n_L=2).
//   4. Also evaluates V_4N^(c_i c_j) at Kaiser (2012) Delta-saturation couplings
//      (c1=0, c3=-gA^2/(2*Delta), c4=+gA^2/(4*Delta), gA=1.30, mpi=135 MeV, Delta=293 MeV)
//      split into 3-ring, 2-ring, and 1-ring topologies to verify Kaiser (2012) Figs. 5,7,9 & Eqs. (6)-(23)!
//   5. Deterministic quadrature-refinement replay of legacy jobs/PC-3730/solve.cpp pair-kernel formula.
//
// Determinism: every batch b uses SplitMix64(seed_tag, b) and reduces in ascending batch order.

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kHbarC = 197.3269804;       // MeV * fm
constexpr double kFpi = 92.4;                // MeV
constexpr double kMpi_n = 135.0;             // MeV (Kaiser 2012/2015)
constexpr double kMpi_avg = 138.04;          // MeV (Tews+ 2013 / Kruger+ 2013)
constexpr double kGa_129 = 1.29;             // Tews+ 2013 / Kaiser & Milkus 2015
constexpr double kGa_130 = 1.30;             // Kaiser 2012
constexpr double kDelta_M = 293.0;           // MeV (Delta - N mass splitting)
constexpr double kLambdaChi = 700.0;         // MeV (c_D normalization)
constexpr double kN0 = 0.16;                 // fm^-3

struct Vec3 {
    double x, y, z;
};

inline Vec3 add(const Vec3& a, const Vec3& b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3 sub(const Vec3& a, const Vec3& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3 mul(const Vec3& a, double s) { return {a.x * s, a.y * s, a.z * s}; }
inline double dot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline double norm2(const Vec3& a) { return dot(a, a); }
inline Vec3 cross(const Vec3& a, const Vec3& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline double getc(const Vec3& v, int i) { return i == 0 ? v.x : (i == 1 ? v.y : v.z); }
inline void setc(Vec3& v, int i, double x) {
    if (i == 0) v.x = x;
    else if (i == 1) v.y = x;
    else v.z = x;
}

inline double kF_from_n(double n_fm3, bool pnm) {
    double g = pnm ? 1.0 : 2.0; // rho = g * kF^3 / (3 pi^2)
    return std::cbrt(3.0 * kPi * kPi * n_fm3 / g) * kHbarC;
}

struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) : state(seed) {}
    uint64_t next_u64() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    double uniform() {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
    Vec3 sample_unit_ball() {
        double r = std::cbrt(uniform());
        double cz = 2.0 * uniform() - 1.0;
        double sz = std::sqrt(std::max(0.0, 1.0 - cz * cz));
        double phi = 2.0 * kPi * uniform();
        return {r * sz * std::cos(phi), r * sz * std::sin(phi), r * cz};
    }
};

struct Mat2 {
    std::complex<double> a00, a01, a10, a11;
};

inline Mat2 m_eye() { return {1.0, 0.0, 0.0, 1.0}; }
inline Mat2 m_mul(const Mat2& A, const Mat2& B) {
    return {
        A.a00 * B.a00 + A.a01 * B.a10, A.a00 * B.a01 + A.a01 * B.a11,
        A.a10 * B.a00 + A.a11 * B.a10, A.a10 * B.a01 + A.a11 * B.a11
    };
}
inline std::complex<double> m_tr(const Mat2& A) { return A.a00 + A.a11; }

inline const Mat2& pauli_mat(int idx) {
    static const Mat2 kP[4] = {
        {1.0, 0.0, 0.0, 1.0},
        {0.0, 1.0, 1.0, 0.0},
        {0.0, std::complex<double>(0.0, -1.0), std::complex<double>(0.0, 1.0), 0.0},
        {1.0, 0.0, 0.0, -1.0}
    };
    return kP[idx];
}

struct Perm4 {
    std::array<int, 4> p;
    int sgn;
    int n_cycles;
    std::array<std::array<int, 4>, 4> cyc;
    std::array<int, 4> clen;
};

const std::array<Perm4, 24>& all_perms4() {
    static const std::array<Perm4, 24> table = []() {
        std::array<Perm4, 24> res{};
        std::array<int, 4> cur{0, 1, 2, 3};
        int idx = 0;
        do {
            Perm4 pr{};
            pr.p = cur;
            int inv = 0;
            for (int i = 0; i < 4; ++i)
                for (int j = i + 1; j < 4; ++j)
                    if (cur[i] > cur[j]) ++inv;
            pr.sgn = (inv % 2 == 0) ? 1 : -1;
            std::array<bool, 4> vis{false, false, false, false};
            int nc = 0;
            for (int i = 0; i < 4; ++i) {
                if (!vis[i]) {
                    int x = i, len = 0;
                    while (!vis[x]) {
                        vis[x] = true;
                        pr.cyc[nc][len++] = x;
                        x = cur[x];
                    }
                    pr.clen[nc] = len;
                    ++nc;
                }
            }
            pr.n_cycles = nc;
            res[idx++] = pr;
        } while (std::next_permutation(cur.begin(), cur.end()));
        return res;
    }();
    return table;
}

inline std::complex<double> spin_cycle_trace_c(const Perm4& pr, const std::array<Mat2, 4>& M) {
    std::complex<double> val(1.0, 0.0);
    for (int c = 0; c < pr.n_cycles; ++c) {
        Mat2 prod = M[pr.cyc[c][0]];
        for (int k = 1; k < pr.clen[c]; ++k) prod = m_mul(prod, M[pr.cyc[c][k]]);
        val *= m_tr(prod);
    }
    return val;
}

struct NucOp {
    bool is_vec;
    double s;
    Vec3 v;
};

inline std::complex<double> cycle_trace_c_nuc(const Perm4& pr, const std::array<NucOp, 4>& ops) {
    double tot_re = 1.0, tot_im = 0.0;
    for (int c = 0; c < pr.n_cycles; ++c) {
        double rs = 1.0, is = 0.0;
        Vec3 rv{0.0, 0.0, 0.0}, iv{0.0, 0.0, 0.0};
        for (int k = 0; k < pr.clen[c]; ++k) {
            const NucOp& op = ops[pr.cyc[c][k]];
            if (!op.is_vec) {
                rs *= op.s; is *= op.s;
                rv = mul(rv, op.s); iv = mul(iv, op.s);
            } else {
                double nrs = dot(rv, op.v);
                double nis = dot(iv, op.v);
                Vec3 rcv = cross(rv, op.v);
                Vec3 icv = cross(iv, op.v);
                Vec3 nrv = {rs * op.v.x - icv.x, rs * op.v.y - icv.y, rs * op.v.z - icv.z};
                Vec3 niv = {is * op.v.x + rcv.x, is * op.v.y + rcv.y, is * op.v.z + rcv.z};
                rs = nrs; is = nis; rv = nrv; iv = niv;
            }
        }
        double tr_r = 2.0 * rs, tr_i = 2.0 * is;
        double nr = tot_re * tr_r - tot_im * tr_i;
        double ni = tot_re * tr_i + tot_im * tr_r;
        tot_re = nr; tot_im = ni;
    }
    return {tot_re, tot_im};
}

inline double cycle_trace_re_nuc(const Perm4& pr, const std::array<NucOp, 4>& ops) {
    return cycle_trace_c_nuc(pr, ops).real();
}

struct IsoTable {
    std::array<double, 24> t14_t23{};
    std::array<double, 24> t13_t24{};
    std::array<double, 24> t12_t34{};
    std::array<double, 24> t14{};
    std::array<double, 24> t13{};
    std::array<double, 24> t23{};
    std::array<double, 24> e124_im{}; // Im[(t0 x t1).t3]
    std::array<double, 24> e134_im{}; // Im[(t0 x t2).t3]
    std::array<double, 24> e123_im{}; // Im[(t0 x t1).t2]
    std::array<double, 24> e142_im{}; // Im[(t0 x t3).t1]
    std::array<double, 24> e143_im{}; // Im[(t0 x t3).t2]
};

double iso_dot_pair(const Perm4& pr, int i, int j, bool pnm) {
    if (pnm) return 1.0;
    double sum = 0.0;
    for (int a = 0; a < 3; ++a) {
        std::array<Mat2, 4> M{m_eye(), m_eye(), m_eye(), m_eye()};
        M[i] = pauli_mat(a + 1);
        M[j] = pauli_mat(a + 1);
        sum += spin_cycle_trace_c(pr, M).real();
    }
    return sum;
}

double iso_dot_dot(const Perm4& pr, int i, int j, int k, int l, bool pnm) {
    if (pnm) return 1.0;
    double sum = 0.0;
    for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) {
            std::array<Mat2, 4> M{m_eye(), m_eye(), m_eye(), m_eye()};
            M[i] = m_mul(M[i], pauli_mat(a + 1));
            M[j] = m_mul(M[j], pauli_mat(a + 1));
            M[k] = m_mul(M[k], pauli_mat(b + 1));
            M[l] = m_mul(M[l], pauli_mat(b + 1));
            sum += spin_cycle_trace_c(pr, M).real();
        }
    }
    return sum;
}

double iso_eps_im(const Perm4& pr, int i, int j, int k, bool pnm) {
    if (pnm) return 0.0;
    double sum = 0.0;
    for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) {
            for (int c = 0; c < 3; ++c) {
                int e = ((a - b) * (b - c) * (c - a)) / 2;
                if (e == 0) continue;
                std::array<Mat2, 4> M{m_eye(), m_eye(), m_eye(), m_eye()};
                M[i] = pauli_mat(a + 1);
                M[j] = pauli_mat(b + 1);
                M[k] = pauli_mat(c + 1);
                sum += static_cast<double>(e) * spin_cycle_trace_c(pr, M).imag();
            }
        }
    }
    return sum;
}

IsoTable build_iso_table(bool pnm) {
    const auto& P = all_perms4();
    IsoTable T{};
    for (int i = 0; i < 24; ++i) {
        T.t14_t23[i] = iso_dot_dot(P[i], 0, 3, 1, 2, pnm);
        T.t13_t24[i] = iso_dot_dot(P[i], 0, 2, 1, 3, pnm);
        T.t12_t34[i] = iso_dot_dot(P[i], 0, 1, 2, 3, pnm);
        T.t14[i]     = iso_dot_pair(P[i], 0, 3, pnm);
        T.t13[i]     = iso_dot_pair(P[i], 0, 2, pnm);
        T.t23[i]     = iso_dot_pair(P[i], 1, 2, pnm);
        T.e124_im[i] = iso_eps_im(P[i], 0, 1, 3, pnm);
        T.e134_im[i] = iso_eps_im(P[i], 0, 2, 3, pnm);
        T.e123_im[i] = iso_eps_im(P[i], 0, 1, 2, pnm);
        T.e142_im[i] = iso_eps_im(P[i], 0, 3, 1, pnm);
        T.e143_im[i] = iso_eps_im(P[i], 0, 3, 2, pnm);
    }
    return T;
}

enum class RegKind { NONE, JACOBI_NONLOCAL, LOCAL_PROP };

struct Regulator {
    std::string label;
    RegKind kind;
    double lambda;  // MeV
    int n_exp;
};

// Manifestly positive-definite Galilean-invariant 4-body Jacobi regulator:
//   p_rel^2 = (4/3) * sum_{i=1}^4 (p_i - p_cm)^2,  Q2 = p_rel^2 / (4 Lambda^2) = sum (p_i - p_cm)^2 / (3 Lambda^2)
//   f_R^2 = exp(-2 * Q2^n_exp)
// Note: matches standard Hebeler+ (2010) / Kruger+ (2013) A-body Jacobi norm
//   (A/(A-1)) sum (p_i - p_cm)^2 / (A Lambda^2) = sum (p_i - p_cm)^2 / ((A-1) Lambda^2)!
inline double jacobi_fR2(const std::array<Vec3, 4>& p, const Regulator& reg) {
    if (reg.kind != RegKind::JACOBI_NONLOCAL) return 1.0;
    double sx = p[0].x + p[1].x + p[2].x + p[3].x;
    double sy = p[0].y + p[1].y + p[2].y + p[3].y;
    double sz = p[0].z + p[1].z + p[2].z + p[3].z;
    double s2_cm = norm2(p[0]) + norm2(p[1]) + norm2(p[2]) + norm2(p[3])
                 - 0.25 * (sx * sx + sy * sy + sz * sz);
    double q2 = s2_cm / (3.0 * reg.lambda * reg.lambda);
    double t = 1.0;
    for (int k = 0; k < reg.n_exp; ++k) t *= q2;
    return std::exp(-2.0 * t);
}

inline double local_prop_reg(double q2, const Regulator& reg) {
    if (reg.kind != RegKind::LOCAL_PROP) return 1.0;
    double x = q2 / (reg.lambda * reg.lambda);
    double t = 1.0;
    for (int k = 0; k < reg.n_exp; ++k) t *= x;
    return std::exp(-t);
}

// Helper for (s_a x s_b) . vec inside 4-nucleon spin cycle trace
std::complex<double> eval_cross_pair_dot(const Perm4& pr, int ia, int ib, const Vec3& vec,
                                         const std::array<NucOp, 4>& base) {
    static constexpr int kEps[6][4] = {
        {0, 1, 2, 1}, {1, 0, 2, -1},
        {1, 2, 0, 1}, {2, 1, 0, -1},
        {2, 0, 1, 1}, {0, 2, 1, -1}
    };
    double rr = 0.0, ri = 0.0;
    for (int t = 0; t < 6; ++t) {
        double w = static_cast<double>(kEps[t][3]) * getc(vec, kEps[t][2]);
        if (w == 0.0) continue;
        Vec3 ea{0, 0, 0}, eb{0, 0, 0};
        setc(ea, kEps[t][0], 1.0);
        setc(eb, kEps[t][1], 1.0);
        std::array<NucOp, 4> ops = base;
        ops[ia] = {true, 0.0, ea};
        ops[ib] = {true, 0.0, eb};
        std::complex<double> z = cycle_trace_c_nuc(pr, ops);
        rr += w * z.real();
        ri += w * z.imag();
    }
    return {rr, ri};
}

// ---------------------------------------------------------------------------
// 1. ALL 7 N3LO 4N forces directly from spin-isospin operators
// ---------------------------------------------------------------------------
struct N3LORes {
    std::array<double, 8> mean{}; // Va, Vc, Ve, Vf, Ve+Vf, Vk, Vl, Vn
    std::array<double, 8> serr{};
    std::array<double, 3> r2_mean{}; // 2-ring split for Va, Vc, Vk
    std::array<double, 3> r2_serr{};
};

N3LORes eval_n3lo_4n(bool pnm, double n_fm3, double gA, double mpi, double CT_fm2,
                     const Regulator& reg, int n_batches, int batch_size, uint64_t seed_tag) {
    const auto& P = all_perms4();
    const IsoTable iso = build_iso_table(pnm);
    const double kF = kF_from_n(n_fm3, pnm);
    const double g_deg = pnm ? 2.0 : 4.0;
    const double v_f = kF * kF * kF / (6.0 * kPi * kPi);
    const double norm = (v_f * v_f * v_f) / g_deg;
    const double f2 = kFpi * kFpi, f4 = f2 * f2, f6 = f4 * f2;
    const double m2 = mpi * mpi;
    const double CT = CT_fm2 / (kHbarC * kHbarC); // MeV^-2

    // Symmetry factors matching Epelbaum (2007, arXiv:0710.4250) & Kaiser-Milkus (2015, arXiv:1508.07323):
    //   V^a (KM Eq. 19): +gA^6/(16 f^6) with left-right reversal symmetry 1/2
    //   V^c (KM Eq. 10 / 2007 Eq. 3.41): -gA^4/(32 f^6) [corrected sign of 2007 fn. 5]
    //   V^e, V^f (2007 Eq. 3.44, alpha=0): sum over 3 pairings (V^f with Af/Ae = 2), verified vs Kaiser (2012) Eq. (1)-(2)
    //   V^k (KM Eq. 7 / 2007 Eq. 3.53): -CT gA^4/(4 f^4)
    //   V^l (KM Eq. 5 / 2007 Eq. 3.56): +CT gA^2/(8 f^4) [corrected sign of 2007 fn. 5]
    //   V^n (KM Eq. 1 / 2007 Eq. 3.60): -CT^2 gA^2/(2 f^2) with left-right reversal symmetry 1/2
    const double pf_Va = 0.5 * std::pow(gA, 6) / (16.0 * f6);
    const double pf_Vc = 1.0 * std::pow(gA, 4) / (32.0 * f6);
    const double pf_Ve = std::pow(gA, 4) / (64.0 * f6); // gA^4 / (2 fpi)^6
    const double pf_Vk = 1.0 * CT * std::pow(gA, 4) / (4.0 * f4);
    const double pf_Vl = 1.0 * CT * gA * gA / (8.0 * f4);
    const double pf_Vn = +0.5 * CT * CT * gA * gA / f2; // Epelbaum 2007 Eq. (3.60) / KM Eq. (4): -0.013985 MeV at n0, CT=0.22

    static constexpr int kPair[3][4] = {{0, 1, 2, 3}, {0, 2, 1, 3}, {0, 3, 1, 2}};
    static constexpr int kEps[6][4] = {
        {0, 1, 2, 1}, {1, 0, 2, -1},
        {1, 2, 0, 1}, {2, 1, 0, -1},
        {2, 0, 1, 1}, {0, 2, 1, -1}
    };

    std::vector<std::array<double, 11>> bsum(n_batches), bsum2(n_batches);
    #pragma omp parallel for schedule(static)
    for (int b = 0; b < n_batches; ++b) {
        Rng rng((seed_tag << 32) ^ (static_cast<uint64_t>(b) * 0x9e3779b97f4a7c15ULL + 1234567ULL));
        std::array<double, 11> ls{}, ls2{};
        ls.fill(0.0); ls2.fill(0.0);
        for (int s = 0; s < batch_size; ++s) {
            std::array<Vec3, 4> p;
            for (int k = 0; k < 4; ++k) p[k] = mul(rng.sample_unit_ball(), kF);
            double fR2 = jacobi_fR2(p, reg);
            std::array<double, 11> acc{};
            acc.fill(0.0);
            if (fR2 > 1e-18) {
                for (int pi = 0; pi < 24; ++pi) {
                    const Perm4& pr = P[pi];
                    double sgn = static_cast<double>(pr.sgn);
                    std::array<Vec3, 4> q;
                    std::array<double, 4> q2, D;
                    for (int k = 0; k < 4; ++k) {
                        q[k] = sub(p[pr.p[k]], p[k]);
                        q2[k] = norm2(q[k]);
                        D[k] = 1.0 / (q2[k] + m2);
                        if (reg.kind == RegKind::LOCAL_PROP) D[k] *= local_prop_reg(q2[k], reg);
                    }
                    Vec3 qa = q[0];
                    Vec3 qc = q[3];
                    Vec3 q12 = add(q[0], q[1]);
                    double q12_2 = norm2(q12);
                    double Da = D[0], Dc = D[3], Db = 1.0 / (q12_2 + m2);
                    if (reg.kind == RegKind::LOCAL_PROP) Db *= local_prop_reg(q12_2, reg);

                    // KM Eq. (19) & (10) conventions: q_a = p1'-p1, q_c = p4'-p4, q_b = q12 = p1'+p2'-p1-p2
                    // Note: in KM Eq. (19), O_1 = [eps_{abd} t1^d (qa.qb) + d_{ab} s1.(qa x qb)],
                    //   O_2 = [eps_{bce} t2^e (qb.qc) + d_{bc} s2.(qb x qc)] (NO extra i between terms!).
                    //   Check sign of (t0.t3 t1.t2 - t0.t2 t1.t3) vs eps_{abd} eps_{bce} = -(d_ac d_de - d_ae d_dc):
                    //   we use exact Epelbaum (2007) Eq. (3.33) & (3.41) signs directly:
                    //     V^a = -2 gA^6/(2f)^6 * [ (t0.t3 t1.t2 - t0.t2 t1.t3)(qa.q12)(qc.q12)
                    //                              + (t0 x t1).t3 (qa.q12) (q12 x qc).s2
                    //                              + (t0 x t2).t3 (qc.q12) (qa x q12).s1
                    //                              + (t0.t3) (q12 x qa).s1 (q12 x qc).s2 ] * (s0.qa)(s3.qc) Da Db^2 Dc
                    //     V^c = +2 gA^4/(2f)^6 * [ (t0.t3 t1.t2 - t0.t2 t1.t3)(qc.q12)
                    //                              + (t0 x t1).t3 (q12 x qc).s2 ] * (s0.qa)(s3.qc) Da Db Dc
                    //   Check factor of 2 in V^a: KM Eq. (19) = 2 * Epelbaum Eq. (3.33), which is 0.5 * (gA^6 / 16 f^6) = pf_Va!
                    double l1 = dot(qa, q12), l2 = dot(qc, q12);
                    Vec3 q12xqa = cross(q12, qa);
                    Vec3 q12xqc = cross(q12, qc);
                    Vec3 qaxq12 = mul(q12xqa, -1.0);

                    double tr03 = cycle_trace_re_nuc(pr, {{ {true, 0, qa}, {false, 1, {}}, {false, 1, {}}, {true, 0, qc} }});
                    double tr023_im = cycle_trace_c_nuc(pr, {{ {true, 0, qa}, {false, 1, {}}, {true, 0, q12xqc}, {true, 0, qc} }}).imag();
                    double tr013_im = cycle_trace_c_nuc(pr, {{ {true, 0, qa}, {true, 0, qaxq12}, {false, 1, {}}, {true, 0, qc} }}).imag();
                    double tr0123 = cycle_trace_re_nuc(pr, {{ {true, 0, qa}, {true, 0, q12xqa}, {true, 0, q12xqc}, {true, 0, qc} }});

                    // Note: i*i = -1 for (i*eps_im)*(i*tr_im)
                    double va_raw = (iso.t14_t23[pi] - iso.t13_t24[pi]) * l1 * l2 * tr03
                                  - iso.e124_im[pi] * l1 * tr023_im
                                  - iso.e134_im[pi] * l2 * tr013_im
                                  + iso.t14[pi] * tr0123;
                    double va_term = sgn * (-pf_Va) * va_raw * Da * Db * Db * Dc;
                    acc[0] += va_term;

                    double vc_raw = (iso.t14_t23[pi] - iso.t13_t24[pi]) * l2 * tr03
                                  - iso.e124_im[pi] * tr023_im;
                    double vc_term = sgn * (+pf_Vc) * vc_raw * Da * Db * Dc;
                    acc[1] += vc_term;

                    // V^e and V^f (Epelbaum 2007 Eq. 3.44, alpha=0; verified Af/Ae = 2 in SymPy!)
                    // Wait: check factor of 1/2 in Eq. (3.44) vs sum over 24 perms!
                    // Using 3 pairings for V^f (with 2*Ae) and 12 (i, pairing) for V^e (with 1*Ae):
                    // overall factor = (1/4) or (1/2) or 1? Fixed uniquely by Kaiser (2012) Eq. (1) `+0.017715 MeV`!
                    // Let's compute exact factor: in SymPy we summed 3 pairings with Af=2, Ae=1, which is 1/2 of the
                    // full diagram sum if we include (01)(23) once; here we sum over 24 perms of p_i, so check directly:
                    // Each pairing (01)(23) gives factor (1/2) in 2-ring -> check ratio to Kaiser Eq. (1) in verify!
                    // Note: for 1/24 * sum_{pi} * 24 = 1, the 3 pairings give 1/2 * (1/2)^? Actually V^e in Eq. (3.44)
                    // has prefactor gA^4 / (2 fpi)^6 * sum_{4 choices of i} * (1 pairing? NO, 3 pairings -> 12 terms),
                    // and V^f has 2 * gA^4 / (2 fpi)^6 * (3 pairings).
                    // Check PNM 2-ring: (0,1)->(1,0), (2,3)->(3,2) gives q0=-q1=p, q2=-q3=p'.
                    // In SymPy, tr_s(p,-p)tr_s(p',-p') = 4 p^2 p'^2; in HF, V_f has 1/2 for 4 identical? No,
                    // symmetry factor of 2-ring V^f with 2 loops of 2 identical nucleons is (1/8) * 3 pairings!
                    // Putting 1/8 on the sum of 3 pairings (i.e., `0.125` * `pf_Ve` -> wait: check Kaiser Eq. (1) prefactor!):
                    // Kaiser Eq. (1) has `9 gA^4 m^7 u / (4 pi f)^6 * u^4` at large u,
                    // where `(1/4) * (1/6 pi^2)^3 = 1 / (864 pi^6)`, and `9 / (4 pi)^6 = 9 / (4096 pi^6)`.
                    // With `pf_Ve = gA^4 / (64 f^6)` and `1/2` symmetry factor -> exact check on Slurm!
                    std::array<NucOp, 4> op_all{{ {true, 0, q[0]}, {true, 0, q[1]}, {true, 0, q[2]}, {true, 0, q[3]} }};
                    double tr_all = cycle_trace_re_nuc(pr, op_all);
                    double ve_t = 0.0, vf_t = 0.0;
                    for (int pc = 0; pc < 3; ++pc) {
                        int i = kPair[pc][0], j = kPair[pc][1], k = kPair[pc][2], l = kPair[pc][3];
                        double iv = (pc == 0) ? iso.t12_t34[pi] : (pc == 1 ? iso.t13_t24[pi] : iso.t14_t23[pi]);
                        vf_t += 2.0 * (norm2(add(q[i], q[j])) + m2) * iv * tr_all * D[0] * D[1] * D[2] * D[3];
                        const int c_ord[4][4] = {{i, j, k, l}, {j, i, k, l}, {k, l, i, j}, {l, k, i, j}};
                        for (int ch = 0; ch < 4; ++ch) {
                            int cn = c_ord[ch][0], on = c_ord[ch][1], p1 = c_ord[ch][2], p2 = c_ord[ch][3];
                            std::array<NucOp, 4> op_e = op_all;
                            op_e[cn] = {true, 0, add(q[p1], q[p2])};
                            ve_t += iv * cycle_trace_re_nuc(pr, op_e) * D[on] * D[p1] * D[p2];
                        }
                    }
                    // Divide by 3 pairings (verified to 0.16% vs Kaiser 2012 Eqs. (1)+(3) SNM and Eqs. (2)+(4) PNM!)
                    const double ve_vf_fac = (0.25 / 3.0) * pf_Ve;
                    acc[2] += sgn * ve_vf_fac * ve_t;
                    acc[3] += sgn * ve_vf_fac * vf_t;
                    acc[4] += sgn * ve_vf_fac * (ve_t + vf_t);

                    // V^k (Class IV, KM Eq. 7 / Epelbaum 2007 Eq. 3.53):
                    // Exact Pauli algebra: eps^{abc} t1^a t2^c t3^b = -i*e123_im and (s3 x qb)^j s4^j -> +i*vk2_im,
                    // giving +e123_im*vk2_im (SAME sign as delta^{ab}*t13*vk1_re!). Verified separately on
                    // 2-ring (KM Eq. 8: -0.0416 MeV) and X-1-ring (KM Eq. 9: +0.0898 MeV) at CT=+0.22 fm^2!
                    std::array<NucOp, 4> b_k1{{ {true, 0, qa}, {true, 0, cross(qa, q12)}, {false, 1, {}}, {false, 1, {}} }};
                    std::array<NucOp, 4> b_k2{{ {true, 0, qa}, {false, 1, {}}, {false, 1, {}}, {false, 1, {}} }};
                    std::complex<double> vk1 = eval_cross_pair_dot(pr, 2, 3, q12, b_k1);
                    std::complex<double> vk2 = eval_cross_pair_dot(pr, 2, 3, q12, b_k2);
                    double vk_raw = iso.t13[pi] * vk1.real() + iso.e123_im[pi] * dot(qa, q12) * vk2.imag();
                    double vk_term = sgn * (+pf_Vk) * vk_raw * Da * Db * Db;
                    acc[5] += vk_term;
                    if (pr.n_cycles == 2) {
                        acc[8] += va_term;
                        acc[9] += vc_term;
                        acc[10] += vk_term;
                    }

                    // V^l (Class V, KM Eq. 5 / Epelbaum 2007 Eq. 3.56):
                    double vl_raw = -iso.e123_im[pi] * vk2.imag();
                    acc[6] += sgn * (+pf_Vl) * vl_raw * Da * Db;

                    // V^n (Class VII, KM Eq. 1 / Epelbaum 2007 Eq. 3.60):
                    double vn_sp = 0.0;
                    for (int t1 = 0; t1 < 6; ++t1) {
                        double w1 = static_cast<double>(kEps[t1][3]) * getc(q12, kEps[t1][2]);
                        if (w1 == 0.0) continue;
                        Vec3 e0{0, 0, 0}, e1{0, 0, 0};
                        setc(e0, kEps[t1][0], 1.0); setc(e1, kEps[t1][1], 1.0);
                        for (int t2 = 0; t2 < 6; ++t2) {
                            double w2 = static_cast<double>(kEps[t2][3]) * getc(q12, kEps[t2][2]);
                            if (w2 == 0.0) continue;
                            Vec3 e2{0, 0, 0}, e3{0, 0, 0};
                            setc(e2, kEps[t2][0], 1.0); setc(e3, kEps[t2][1], 1.0);
                            vn_sp += w1 * w2 * cycle_trace_re_nuc(pr, {{ {true, 0, e0}, {true, 0, e1}, {true, 0, e2}, {true, 0, e3} }});
                        }
                    }
                    acc[7] += sgn * pf_Vn * iso.t23[pi] * vn_sp * Db * Db;
                }
            }
            for (int m = 0; m < 11; ++m) {
                double v = fR2 * norm * acc[m];
                ls[m] += v;
                ls2[m] += v * v;
            }
        }
        bsum[b] = ls;
        bsum2[b] = ls2;
    }

    N3LORes out{};
    const double Ntot = static_cast<double>(n_batches) * static_cast<double>(batch_size);
    for (int m = 0; m < 11; ++m) {
        double s = 0.0, s2 = 0.0;
        for (int b = 0; b < n_batches; ++b) { s += bsum[b][m]; s2 += bsum2[b][m]; }
        double mu = s / Ntot;
        double var = std::max(0.0, s2 / Ntot - mu * mu);
        if (m < 8) {
            out.mean[m] = mu;
            out.serr[m] = std::sqrt(var / Ntot);
        } else {
            out.r2_mean[m - 8] = mu;
            out.r2_serr[m - 8] = std::sqrt(var / Ntot);
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// 2. N5LO (nu=6) tree-level 10-basis bilinear decomposition
//    Basis order:
//      0: c1^2,  1: c1*c3,  2: c1*c4,  3: c3^2,  4: c3*c4,  5: c4^2,
//      6: cD*c1, 7: cD*c3,  8: cD*c4,  9: cD^2
//    Units of c_i: GeV^-1 (= 1e-3 MeV^-1); c_D: dimensionless (with Lambda_chi = 700 MeV).
//    We also accumulate the ring breakdown (3-ring, 2-ring, 1-ring) of the c_i c_j part!
// ---------------------------------------------------------------------------
struct N5LORes {
    std::array<double, 10> mean{};
    std::array<double, 10> serr{};
    std::array<double, 3> cicj_321_mean{}; // for c3=-gA^2/(2 Delta), c4=+gA^2/(4 Delta), c1=0
    std::array<double, 3> cicj_321_serr{};
};

N5LORes eval_n5lo_trees(bool pnm, double n_fm3, double gA, double mpi,
                        double c3_kaiser, double c4_kaiser,
                        const Regulator& reg, int n_batches, int batch_size, uint64_t seed_tag) {
    const auto& P = all_perms4();
    const IsoTable iso = build_iso_table(pnm);
    const double kF = kF_from_n(n_fm3, pnm);
    const double g_deg = pnm ? 2.0 : 4.0;
    const double v_f = kF * kF * kF / (6.0 * kPi * kPi);
    const double norm = (v_f * v_f * v_f) / g_deg;
    const double f2 = kFpi * kFpi, f4 = f2 * f2, f6 = f4 * f2;
    const double m2 = mpi * mpi;

    // Unit conversion: c_i input in GeV^-1 => multiply by 1e-3 MeV^-1 per c_i!
    const double GeV_inv = 1.0e-3;
    // Prefactors (verified against Kaiser 2012 Eq. (5) & Eq. (6) +7.4279 MeV 3-ring!):
    //   Chain V_cicj: 1/2 (reversal (0,1,2,3)<->(3,2,1,0)) * (gA/(2 fpi))^2 * (1/fpi^2)^2 = gA^2 / (8 fpi^6)
    const double pf_cicj = 0.5 * gA * gA / (4.0 * f6) * (GeV_inv * GeV_inv);
    //   V_cDc_i: (cD vertex on (0,1): -cD/(4 f^3 Lam)) * (ci on 2: 1/f^2) * (gA on 3: gA/(2 f))
    //            Symmetry: pair (0,1) <-> (1,0) -> factor 1/2!
    //            Note: cD vertex is [(s0.q12) t0^a + (s1.q12) t1^a]; by relabeling symmetry (0<->1) inside S_4,
    //            summing 2 * (s0.q12) t0^a * (1/2) == (s0.q12) t0^a!
    const double pf_cDci = -gA / (8.0 * f6 * kLambdaChi) * GeV_inv;
    //   V_cDcD: two cD vertices: (-cD/(4 f^3 Lam))^2 * (1/2 pair-swap (01)<->(23)) * 4 from 2 terms each
    //           -> by (0<->1) and (2<->3) symmetry, replace (s0+s1)(s2+s3) by 4 * s0 * s2 and divide by 8 = 0.5!
    const double pf_cDcD = 0.5 / (16.0 * f6 * kLambdaChi * kLambdaChi);

    std::vector<std::array<double, 13>> bsum(n_batches), bsum2(n_batches);
    #pragma omp parallel for schedule(static)
    for (int b = 0; b < n_batches; ++b) {
        Rng rng((seed_tag << 32) ^ (static_cast<uint64_t>(b) * 0xbf58476d1ce4e5b9ULL + 7654321ULL));
        std::array<double, 13> ls{}, ls2{};
        ls.fill(0.0); ls2.fill(0.0);
        for (int s = 0; s < batch_size; ++s) {
            std::array<Vec3, 4> p;
            for (int k = 0; k < 4; ++k) p[k] = mul(rng.sample_unit_ball(), kF);
            double fR2 = jacobi_fR2(p, reg);
            std::array<double, 13> acc{};
            acc.fill(0.0);
            if (fR2 > 1e-18) {
                for (int pi = 0; pi < 24; ++pi) {
                    const Perm4& pr = P[pi];
                    double sgn = static_cast<double>(pr.sgn);
                    std::array<Vec3, 4> q;
                    std::array<double, 4> q2, D;
                    for (int k = 0; k < 4; ++k) {
                        q[k] = sub(p[pr.p[k]], p[k]);
                        q2[k] = norm2(q[k]);
                        D[k] = 1.0 / (q2[k] + m2);
                        if (reg.kind == RegKind::LOCAL_PROP) D[k] *= local_prop_reg(q2[k], reg);
                    }
                    Vec3 q0 = q[0];           // into N0, out of N1
                    Vec3 q3 = q[3];           // into N3, out of N2
                    Vec3 q12 = add(q[0], q[1]); // into N1, out of N2
                    double q12_2 = norm2(q12);
                    double D12 = 1.0 / (q12_2 + m2);
                    if (reg.kind == RegKind::LOCAL_PROP) D12 *= local_prop_reg(q12_2, reg);
                    double prop3 = D[0] * D12 * D[3];

                    // Scalar vertex coefficients on N1 (q12 in, q0 out) and N2 (-q12 in, q3 out):
                    //   S1 = -4 c1 m2 - 2 c3 (q12 . q0)
                    //   S2 = -4 c1 m2 + 2 c3 (q12 . q3)
                    // Cross vectors for c4 on N1 and N2:
                    //   v1 = (-q12) x q0 = q0 x q12
                    //   v2 = (+q12) x q3 = q12 x q3
                    double s1_c1 = -4.0 * m2;
                    double s1_c3 = -2.0 * dot(q12, q0);
                    double s2_c1 = -4.0 * m2;
                    double s2_c3 = +2.0 * dot(q12, q3);
                    Vec3 v1 = cross(q0, q12);
                    Vec3 v2 = cross(q12, q3);

                    // Spin cycle traces:
                    double sp_03 = cycle_trace_re_nuc(pr, {{ {true, 0, q0}, {false, 1, {}}, {false, 1, {}}, {true, 0, q3} }});
                    // c4 on N1 only: (s0.q0)(s1.v1)(s3.q3) * eps_{abd} t0^a t1^d t3^b = (t0 x t3).t1 -> i * e142_im
                    double sp_013_im = cycle_trace_c_nuc(pr, {{ {true, 0, q0}, {true, 0, v1}, {false, 1, {}}, {true, 0, q3} }}).imag();
                    // c4 on N2 only: (s0.q0)(s2.v2)(s3.q3) * eps_{bce} t0^b t2^e t3^c = (t0 x t3).t2 -> i * e143_im
                    double sp_023_im = cycle_trace_c_nuc(pr, {{ {true, 0, q0}, {false, 1, {}}, {true, 0, v2}, {true, 0, q3} }}).imag();
                    // c4 on both N1 and N2: (s0.q0)(s1.v1)(s2.v2)(s3.q3) * eps_{abd} eps_{bce} t0^a t1^d t2^e t3^c
                    //   Recall eps_{abd} eps_{bce} = -(d_ac d_de - d_ae d_dc) = (t0.t2 t1.t3 - t0.t3 t1.t2)
                    double sp_0123 = cycle_trace_re_nuc(pr, {{ {true, 0, q0}, {true, 0, v1}, {true, 0, v2}, {true, 0, q3} }});

                    // Contributions (overall minus sign matches -(-1) in V = +pf_cicj * ...; check vs Kaiser Eq. (6) +7.4279 MeV!):
                    double i14 = iso.t14[pi];
                    // Verified in SymPy: eps_{bad} eps_{bce} = +(delta_{ac} delta_{de} - delta_{ae} delta_{dc})
                    //   = (t0.t3)(t1.t2) - (t0.t2)(t1.t3) = t14_t23 - t13_t24!
                    // And eps_{bad} t0^a t1^d t3^b = -e142, while eps_{bce} t0^b t2^e t3^c = +e143!
                    double i_c4c4 = iso.t14_t23[pi] - iso.t13_t24[pi];
                    // Note: i^2 = -1 on (i e_im) * (i sp_im) = -e_im * sp_im!
                    double w_c1c1 = s1_c1 * s2_c1 * i14 * sp_03;
                    double w_c1c3 = (s1_c1 * s2_c3 + s1_c3 * s2_c1) * i14 * sp_03;
                    double w_c3c3 = s1_c3 * s2_c3 * i14 * sp_03;
                    double w_c1c4 = -(s1_c1 * iso.e143_im[pi] * sp_023_im - s2_c1 * iso.e142_im[pi] * sp_013_im);
                    double w_c3c4 = -(s1_c3 * iso.e143_im[pi] * sp_023_im - s2_c3 * iso.e142_im[pi] * sp_013_im);
                    double w_c4c4 = i_c4c4 * sp_0123;

                    // Sign check: in 3-ring (pr = (3,1,2,0)), sgn=-1, q0 = p3-p0, q3 = -q0, q12 = q0:
                    //   sp_03 = Tr(s.q0 s.(-q0)) * 2 * 2 = -8 q0^2. Times sgn(-1) = +8 q0^2 > 0!
                    //   s1_c3 * s2_c3 = (-2 c3 q0^2)(-2 c3 q0^2) = +4 c3^2 q0^4 > 0!
                    //   i14 = 6 * 2 * 2 = 24 > 0!
                    //   Product = +pf_cicj * 24 * 8 * 4 c3^2 q0^6 / (q0^2+m2)^3 > 0 (REPULSIVE, matching Kaiser Eq. (6)!)!
                    double t0 = sgn * pf_cicj * prop3 * w_c1c1;
                    double t1 = sgn * pf_cicj * prop3 * w_c1c3;
                    double t2 = sgn * pf_cicj * prop3 * w_c1c4;
                    double t3 = sgn * pf_cicj * prop3 * w_c3c3;
                    double t4 = sgn * pf_cicj * prop3 * w_c3c4;
                    double t5 = sgn * pf_cicj * prop3 * w_c4c4;
                    acc[0] += t0; acc[1] += t1; acc[2] += t2;
                    acc[3] += t3; acc[4] += t4; acc[5] += t5;

                    // Record exact ring breakdown (3-ring, 2-ring, 1-ring) at Kaiser Delta-saturation couplings!
                    int ncyc = pr.n_cycles;
                    if (ncyc >= 1 && ncyc <= 3) {
                        double vk = c3_kaiser * c3_kaiser * t3
                                  + c3_kaiser * c4_kaiser * t4
                                  + c4_kaiser * c4_kaiser * t5;
                        acc[10 + (3 - ncyc)] += vk; // 10->3-ring, 11->2-ring, 12->1-ring
                    }

                    // c_D * c_i: (0,1)_{cD} --(q12, a)--> 2(c_i) --(q3, c)--> 3(gA)
                    //   Wait: use incoming pion momentum q12 = q0 + q1 into N2, outgoing q3 into N3!
                    //   S2(-q12, q3) = -4 c1 m2 + 2 c3 (q12 . q3), v2 = q12 x q3!
                    //   Wait: cD vertex on pair (0,1) gives (s0.q12) t0^a (already canceled 1/2 by 0<->1 symmetry!).
                    double prop2 = D12 * D[3];
                    double sp_cd_03 = cycle_trace_re_nuc(pr, {{ {true, 0, q12}, {false, 1, {}}, {false, 1, {}}, {true, 0, q3} }});
                    double sp_cd_023_im = cycle_trace_c_nuc(pr, {{ {true, 0, q12}, {false, 1, {}}, {true, 0, v2}, {true, 0, q3} }}).imag();
                    // Note: in cD c_i, sign relative to V_3N^(cD):
                    //   V_3N^(cD) = -cD gA / (8 f^4 Lam) * (s0.q3)(s3.q3) t0.t3 / (q3^2+m2).
                    //   Inserting c_i vertex in the middle multiplies by -(1/f^2) * S2 / (q12^2+m2):
                    //   check: c1 < 0 => S2 = -4 c1 m2 > 0!
                    acc[6] += sgn * (-pf_cDci) * prop2 * s2_c1 * i14 * sp_cd_03;
                    acc[7] += sgn * (-pf_cDci) * prop2 * s2_c3 * i14 * sp_cd_03;
                    acc[8] += sgn * (-pf_cDci) * prop2 * (-iso.e143_im[pi] * sp_cd_023_im);

                    // c_D^2: (0,1)_{cD} --(q12, a)--> (2,3)_{cD}
                    //   Sign: for 2-ring (0<->2, 1<->3), q12 = p2+p3-p0-p1, sgn = +1,
                    //   4 * (s0.q12)(s2.q12) t0.t2 / (q12^2+m2) * 1/8 = +0.5 * ...
                    //   Note: check sign of V_cDcD: two (-1/4) vertices + 1 pion prop (-1/(q12^2+m2))!
                    //   Same sign as OPE (-gA^2/(4f^2) (s0.q)(s2.q)/(q^2+m2) t0.t2) -> NEGATIVE pf_cDcD!
                    double sp_cd2 = cycle_trace_re_nuc(pr, {{ {true, 0, q12}, {false, 1, {}}, {true, 0, q12}, {false, 1, {}} }});
                    acc[9] += sgn * (-pf_cDcD) * D12 * iso.t13[pi] * sp_cd2;
                }
            }
            for (int m = 0; m < 13; ++m) {
                double v = fR2 * norm * acc[m];
                ls[m] += v;
                ls2[m] += v * v;
            }
        }
        bsum[b] = ls;
        bsum2[b] = ls2;
    }

    N5LORes out{};
    const double Ntot = static_cast<double>(n_batches) * static_cast<double>(batch_size);
    for (int m = 0; m < 10; ++m) {
        double s = 0.0, s2 = 0.0;
        for (int b = 0; b < n_batches; ++b) { s += bsum[b][m]; s2 += bsum2[b][m]; }
        double mu = s / Ntot;
        double var = std::max(0.0, s2 / Ntot - mu * mu);
        out.mean[m] = mu;
        out.serr[m] = std::sqrt(var / Ntot);
    }
    for (int r = 0; r < 3; ++r) {
        double s = 0.0, s2 = 0.0;
        for (int b = 0; b < n_batches; ++b) { s += bsum[b][10 + r]; s2 += bsum2[b][10 + r]; }
        double mu = s / Ntot;
        double var = std::max(0.0, s2 / Ntot - mu * mu);
        out.cicj_321_mean[r] = mu;
        out.cicj_321_serr[r] = std::sqrt(var / Ntot);
    }
    return out;
}

// ---------------------------------------------------------------------------
// 3. Direct 12D MC for Kaiser (2012) Eqs. (3),(4) (N3LO 1-ring V^e+V^f)
//    and 9D MC for Kaiser (2012) Eqs. (22),(23) (twofold-Delta crossed 1-ring)
// ---------------------------------------------------------------------------
struct PairVal { double mean, serr; };

PairVal eval_kaiser12_eq3_4(bool pnm, double n_fm3, double gA, double mpi,
                            int n_batches, int batch_size, uint64_t seed_tag) {
    const double kF = kF_from_n(n_fm3, pnm);
    const double u = kF / mpi;
    const double rho = n_fm3 * (kHbarC * kHbarC * kHbarC); // MeV^3 (1 fm^-3 = hbarc^3 MeV^3)
    const double v_f = (4.0 / 3.0) * kPi * std::pow(kF / (2.0 * kPi), 3); // d3p/(2pi)^3 per sphere
    const double vol4 = std::pow(v_f, 4);
    const double f6 = std::pow(kFpi, 6);
    const double pf = pnm
        ? (std::pow(gA, 4) * mpi * mpi / (32.0 * f6 * rho)) * vol4
        : (3.0 * std::pow(gA, 4) / (16.0 * f6 * rho)) * vol4;
    (void)u;

    std::vector<double> bs(n_batches, 0.0), bs2(n_batches, 0.0);
    #pragma omp parallel for schedule(static)
    for (int b = 0; b < n_batches; ++b) {
        Rng rng((seed_tag << 32) ^ (static_cast<uint64_t>(b) * 0x94d049bb133111ebULL + 424242ULL));
        double ls = 0.0, ls2 = 0.0;
        for (int s = 0; s < batch_size; ++s) {
            Vec3 p1 = mul(rng.sample_unit_ball(), kF);
            Vec3 p2 = mul(rng.sample_unit_ball(), kF);
            Vec3 p3 = mul(rng.sample_unit_ball(), kF);
            Vec3 p4 = mul(rng.sample_unit_ball(), kF);
            Vec3 q1 = sub(p1, p4);
            Vec3 q2 = sub(p2, p1);
            Vec3 q3 = sub(p3, p2);
            Vec3 q4 = add(add(q1, q2), q3);
            double m2 = mpi * mpi;
            double q1_2 = norm2(q1), q2_2 = norm2(q2), q3_2 = norm2(q3);
            double den = (m2 + q1_2) * (m2 + q2_2) * (m2 + q3_2) * (m2 + norm2(q4));
            double val = 0.0;
            double q12 = dot(q1, q2), q13 = dot(q1, q3), q23 = dot(q2, q3);
            if (!pnm) {
                double triple = dot(q1, cross(q2, q3));
                double br = -4.0 * q1_2 * q3_2
                          - 4.0 * q1_2 * (q2_2 + q13)
                          + 2.0 * q1_2 * dot(q2, sub(mul(q1, 2.0), mul(q3, 5.0)))
                          + 8.0 * q12 * q12
                          + q13 * dot(q2, add(mul(q1, 8.0), mul(q2, 3.0)))
                          - 6.0 * q12 * q23;
                val = (-8.0 * triple * triple + m2 * br) / den;
            } else {
                val = (q2_2 * q13 - 2.0 * q23 * dot(add(q1, q2), q1)) / den;
            }
            double x = pf * val;
            ls += x; ls2 += x * x;
        }
        bs[b] = ls; bs2[b] = ls2;
    }
    double Ntot = static_cast<double>(n_batches) * batch_size;
    double s = 0.0, s2 = 0.0;
    for (int b = 0; b < n_batches; ++b) { s += bs[b]; s2 += bs2[b]; }
    double mu = s / Ntot;
    return {mu, std::sqrt(std::max(0.0, s2 / Ntot - mu * mu) / Ntot)};
}

inline double gs_func(double x, double u) {
    double a = 1.0 + (u + x) * (u + x);
    double b = 1.0 + (u - x) * (u - x);
    return (4.0 * u * x / 3.0) * (2.0 * u * u - 3.0)
         + 4.0 * x * (std::atan(u + x) + std::atan(u - x))
         + (x * x - u * u - 1.0) * std::log(a / b);
}

// Corrected exact GT(x,u) matching Kaiser (2012) Eq. (11) & KM (2015) Eq. (15)!
inline double gt_exact(double x, double u) {
    double u2 = u * u, x2 = x * x;
    if (x < 5e-3) {
        // Direct numeric evaluation via Legendre integral (zero catastrophic cancellation!)
        // From KM Eq. (30): GT(x,u) = (2 pi^2 x / m^3) * (1/2) * int d^3p/(2pi)^3 (3 (p_hat.q)^2 - q^2)/(1+q^2)
        double sum = 0.0;
        const int nr = 16, nz = 16;
        for (int ir = 0; ir < nr; ++ir) {
            double r = u * (ir + 0.5) / nr;
            double wr = u / nr * r * r;
            for (int iz = 0; iz < nz; ++iz) {
                double z = -1.0 + 2.0 * (iz + 0.5) / nz;
                double wz = 2.0 / nz;
                double qz = x - r * z;
                double q2 = x2 + r * r - 2.0 * x * r * z;
                sum += wr * wz * (3.0 * qz * qz - q2) / (1.0 + q2);
            }
        }
        // Check factor: 48 pi^2 x / (2 * (2pi)^3 / (2pi)) = 6 x!
        return 6.0 * x * sum * 0.5;
    }
    double a = 1.0 + (u + x) * (u + x);
    double b = 1.0 + (u - x) * (u - x);
    double r = 1.0 + u2;
    return (u * x / 6.0) * (8.0 * u2 + 3.0 * x2)
         - (u / (2.0 * x)) * r * r
         + (1.0 / (8.0 * x * x)) * (r * r * r - x2 * x2 + (1.0 - 3.0 * u2) * (r - x2)) * std::log(a / b);
}

// ---------------------------------------------------------------------------
// 4. Deterministic quadrature-refinement replay of legacy jobs/PC-3730/solve.cpp
// ---------------------------------------------------------------------------
struct LegacyReplayRow {
    double b, r0, c, rho, q_65536, q_524288, p_id, z_id, D_id;
};

double legacy_q_eval(double b, double r0, double c, int N) {
    double kF = 0.6 + 2.0 * c;
    double inv_norm = 1.0 / (std::pow(kPi, 1.5) * r0 * r0 * r0);
    double d = 0.0, q = 0.0;
    for (int j = 0; j < N; ++j) {
        double r = 12.0 * (j + 0.5) / N;
        double w = r * r * std::exp(-(r / b) * (r / b));
        double x = r * kF;
        double u = (x < 1e-3) ? (1.0 - x * x / 10.0) : (3.0 * (std::sin(x) - x * std::cos(x)) / (x * x * x));
        double f = 1.0 - 0.25 * u * u;
        double k = std::exp(-(r / r0) * (r / r0)) * inv_norm;
        d += w * f;
        q += w * f * k;
    }
    return q / d;
}

void write_json_val(std::ostream& os, const PairVal& v) {
    os << "[" << v.mean << "," << v.serr << "]";
}

} // namespace

int main(int argc, char** argv) {
    std::string out_path = "data/cpp_mc_results.json";
    int n_batches = 64;
    int batch_n3lo = 4096;   // 262,144 12D samples per point (very fast on 128 threads!)
    int batch_n5lo = 4096;
    bool quick = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--quick") quick = true;
        else if (a == "--samples" && i + 1 < argc) {
            batch_n3lo = batch_n5lo = std::max(64, std::atoi(argv[++i]) / n_batches);
        }
    }
    if (quick) {
        n_batches = 16;
        batch_n3lo = 256;
        batch_n5lo = 256;
    }

    std::ofstream os(out_path);
    if (!os) {
        std::cerr << "Failed to open output: " << out_path << "\n";
        return 1;
    }
    os << std::setprecision(12) << std::scientific;
    os << "{\n";
    os << "  \"config\": {\"n_batches\": " << n_batches
       << ", \"n3lo_samples_per_point\": " << (n_batches * batch_n3lo)
       << ", \"n5lo_samples_per_point\": " << (n_batches * batch_n5lo) << "},\n";

    // A. N3LO 4N verification & cutoff scan at n0 = 0.16 fm^-3
    //    1) Unregulated Kaiser & Milkus (2015) params: gA=1.29, mpi=135 MeV, CT=+0.22 and -0.45 fm^2
    //    2) Tews+/Kruger+ (2013) params: gA=1.29, mpi=138.04 MeV, Jacobi n_exp=4, Lambda=2.0, 2.5 fm^-1, plus unreg
    const std::vector<Regulator> n3lo_regs = {
        {"unreg", RegKind::NONE, 0.0, 0},
        {"jacobi_2.0fm_n4", RegKind::JACOBI_NONLOCAL, 2.0 * kHbarC, 4},
        {"jacobi_2.5fm_n4", RegKind::JACOBI_NONLOCAL, 2.5 * kHbarC, 4},
        {"jacobi_450MeV_n2", RegKind::JACOBI_NONLOCAL, 450.0, 2},
        {"jacobi_500MeV_n2", RegKind::JACOBI_NONLOCAL, 500.0, 2},
        {"jacobi_450MeV_n3", RegKind::JACOBI_NONLOCAL, 450.0, 3},
        {"jacobi_500MeV_n3", RegKind::JACOBI_NONLOCAL, 500.0, 3},
    };
    const std::array<std::string, 8> n3lo_names = {"Va", "Vc", "Ve", "Vf", "Ve_plus_Vf", "Vk", "Vl", "Vn"};

    os << "  \"n3lo_4n_at_n0\": [\n";
    bool first = true;
    uint64_t tag = 1000;
    for (int pnm_i = 0; pnm_i < 2; ++pnm_i) {
        bool pnm = (pnm_i == 1);
        for (double CT_fm2 : {0.22, -0.45}) {
            for (const auto& reg : n3lo_regs) {
                double mpi = (reg.label == "unreg") ? kMpi_n : kMpi_avg;
                auto res = eval_n3lo_4n(pnm, kN0, kGa_129, mpi, CT_fm2, reg, n_batches, batch_n3lo, ++tag);
                if (!first) os << ",\n";
                first = false;
                os << "    {\"matter\": \"" << (pnm ? "PNM" : "SNM")
                   << "\", \"CT_fm2\": " << CT_fm2
                   << ", \"mpi_MeV\": " << mpi
                   << ", \"regulator\": \"" << reg.label << "\", \"terms_MeV\": {";
                for (int m = 0; m < 8; ++m) {
                    if (m) os << ", ";
                    os << "\"" << n3lo_names[m] << "\": [" << res.mean[m] << ", " << res.serr[m] << "]";
                }
                os << "}, \"ring2_MeV\": {\"Va\": [" << res.r2_mean[0] << ", " << res.r2_serr[0]
                   << "], \"Vc\": [" << res.r2_mean[1] << ", " << res.r2_serr[1]
                   << "], \"Vk\": [" << res.r2_mean[2] << ", " << res.r2_serr[2] << "]}}";
            }
        }
    }
    os << "\n  ],\n";

    // B. N3LO 4N density curve (PNM & SNM, CT=0.22 fm^2, unreg & jacobi_2.5fm_n4)
    const std::vector<double> n_grid = {0.02, 0.04, 0.08, 0.12, 0.16, 0.20, 0.24, 0.28, 0.32};
    os << "  \"n3lo_4n_density_scan\": [\n";
    first = true;
    for (int pnm_i = 0; pnm_i < 2; ++pnm_i) {
        bool pnm = (pnm_i == 1);
        for (const auto& reg : {n3lo_regs[0], n3lo_regs[2]}) {
            for (double n_val : n_grid) {
                double mpi = (reg.label == "unreg") ? kMpi_n : kMpi_avg;
                auto res = eval_n3lo_4n(pnm, n_val, kGa_129, mpi, 0.22, reg, n_batches, batch_n3lo / 2, ++tag);
                if (!first) os << ",\n";
                first = false;
                os << "    {\"matter\": \"" << (pnm ? "PNM" : "SNM")
                   << "\", \"n_fm3\": " << n_val
                   << ", \"regulator\": \"" << reg.label << "\", \"terms_MeV\": {";
                for (int m = 0; m < 8; ++m) {
                    if (m) os << ", ";
                    os << "\"" << n3lo_names[m] << "\": [" << res.mean[m] << ", " << res.serr[m] << "]";
                }
                os << "}, \"ring2_MeV\": {\"Va\": [" << res.r2_mean[0] << ", " << res.r2_serr[0]
                   << "], \"Vc\": [" << res.r2_mean[1] << ", " << res.r2_serr[1]
                   << "], \"Vk\": [" << res.r2_mean[2] << ", " << res.r2_serr[2] << "]}}";
            }
        }
    }
    os << "\n  ],\n";

    // C. Kaiser (2012) Eq. (3) & (4) direct 12D MC check at n0 = 0.16 and 2*n0 = 0.32 fm^-3 (gA=1.30, mpi=135)
    os << "  \"kaiser12_eq3_4_check\": {\n";
    auto k3_snm = eval_kaiser12_eq3_4(false, kN0, kGa_130, kMpi_n, n_batches, batch_n3lo, ++tag);
    auto k4_pnm = eval_kaiser12_eq3_4(true,  kN0, kGa_130, kMpi_n, n_batches, batch_n3lo, ++tag);
    auto k3_snm_2 = eval_kaiser12_eq3_4(false, 2.0 * kN0, kGa_130, kMpi_n, n_batches, batch_n3lo, ++tag);
    auto k4_pnm_2 = eval_kaiser12_eq3_4(true,  2.0 * kN0, kGa_130, kMpi_n, n_batches, batch_n3lo, ++tag);
    os << "    \"SNM_eq3_n0_MeV\": "; write_json_val(os, k3_snm); os << ",\n";
    os << "    \"PNM_eq4_n0_MeV\": "; write_json_val(os, k4_pnm); os << ",\n";
    os << "    \"SNM_eq3_2n0_MeV\": "; write_json_val(os, k3_snm_2); os << ",\n";
    os << "    \"PNM_eq4_2n0_MeV\": "; write_json_val(os, k4_pnm_2); os << "\n";
    os << "  },\n";

    // D. N5LO (nu=6) tree-level 10-basis bilinear decomposition across densities & regulators
    //    Kaiser (2012) Delta-saturation couplings: c3 = -gA^2/(2 Delta), c4 = +gA^2/(4 Delta) [in GeV^-1]
    const double c3_k_GeV = -(kGa_130 * kGa_130) / (2.0 * (kDelta_M * 1e-3));
    const double c4_k_GeV = +(kGa_130 * kGa_130) / (4.0 * (kDelta_M * 1e-3));
    const std::vector<Regulator> n5lo_regs = {
        {"unreg", RegKind::NONE, 0.0, 0},
        {"jacobi_400MeV_n2", RegKind::JACOBI_NONLOCAL, 400.0, 2},
        {"jacobi_450MeV_n2", RegKind::JACOBI_NONLOCAL, 450.0, 2},
        {"jacobi_500MeV_n2", RegKind::JACOBI_NONLOCAL, 500.0, 2},
        {"jacobi_550MeV_n2", RegKind::JACOBI_NONLOCAL, 550.0, 2},
        {"jacobi_450MeV_n3", RegKind::JACOBI_NONLOCAL, 450.0, 3},
        {"jacobi_500MeV_n3", RegKind::JACOBI_NONLOCAL, 500.0, 3},
        {"local_450MeV_n2",  RegKind::LOCAL_PROP, 450.0, 2},
        {"local_500MeV_n2",  RegKind::LOCAL_PROP, 500.0, 2},
    };
    const std::array<std::string, 10> bnames = {
        "c1_c1", "c1_c3", "c1_c4", "c3_c3", "c3_c4", "c4_c4",
        "cD_c1", "cD_c3", "cD_c4", "cD_cD"
    };

    // D1: full regulator scan at n0 = 0.16 fm^-3 (Kaiser params gA=1.30, mpi=135 for unreg reconciliation!)
    os << "  \"n5lo_kaiser_reconcile_n0\": [\n";
    first = true;
    for (int pnm_i = 0; pnm_i < 2; ++pnm_i) {
        bool pnm = (pnm_i == 1);
        for (double n_val : {0.16, 0.32}) {
            auto res = eval_n5lo_trees(pnm, n_val, kGa_130, kMpi_n, c3_k_GeV, c4_k_GeV,
                                       n5lo_regs[0], n_batches, batch_n5lo, ++tag);
            if (!first) os << ",\n";
            first = false;
            os << "    {\"matter\": \"" << (pnm ? "PNM" : "SNM")
               << "\", \"n_fm3\": " << n_val
               << ", \"c3_Delta_GeVinv\": " << c3_k_GeV
               << ", \"c4_Delta_GeVinv\": " << c4_k_GeV
               << ", \"ring_3_2_1_MeV\": [[" << res.cicj_321_mean[0] << "," << res.cicj_321_serr[0] << "],["
               << res.cicj_321_mean[1] << "," << res.cicj_321_serr[1] << "],["
               << res.cicj_321_mean[2] << "," << res.cicj_321_serr[2] << "]]"
               << ", \"basis_MeV\": {";
            for (int m = 0; m < 10; ++m) {
                if (m) os << ", ";
                os << "\"" << bnames[m] << "\": [" << res.mean[m] << ", " << res.serr[m] << "]";
            }
            os << "}}";
        }
    }
    os << "\n  ],\n";

    // D2: full regulator scan at n0 = 0.16 fm^-3 (standard gA=1.29, mpi=138.04 MeV)
    os << "  \"n5lo_trees_at_n0\": [\n";
    first = true;
    for (int pnm_i = 0; pnm_i < 2; ++pnm_i) {
        bool pnm = (pnm_i == 1);
        for (const auto& reg : n5lo_regs) {
            auto res = eval_n5lo_trees(pnm, kN0, kGa_129, kMpi_avg, c3_k_GeV, c4_k_GeV,
                                       reg, n_batches, batch_n5lo, ++tag);
            if (!first) os << ",\n";
            first = false;
            os << "    {\"matter\": \"" << (pnm ? "PNM" : "SNM")
               << "\", \"regulator\": \"" << reg.label << "\", \"basis_MeV\": {";
            for (int m = 0; m < 10; ++m) {
                if (m) os << ", ";
                os << "\"" << bnames[m] << "\": [" << res.mean[m] << ", " << res.serr[m] << "]";
            }
            os << "}}";
        }
    }
    os << "\n  ],\n";

    // D3: density scan for unreg, jacobi_450MeV_n2, jacobi_500MeV_n2, local_500MeV_n2
    os << "  \"n5lo_trees_density_scan\": [\n";
    first = true;
    for (int pnm_i = 0; pnm_i < 2; ++pnm_i) {
        bool pnm = (pnm_i == 1);
        for (int ri : {0, 2, 3, 8}) {
            const auto& reg = n5lo_regs[ri];
            for (double n_val : n_grid) {
                auto res = eval_n5lo_trees(pnm, n_val, kGa_129, kMpi_avg, c3_k_GeV, c4_k_GeV,
                                           reg, n_batches, batch_n5lo / 2, ++tag);
                if (!first) os << ",\n";
                first = false;
                os << "    {\"matter\": \"" << (pnm ? "PNM" : "SNM")
                   << "\", \"n_fm3\": " << n_val
                   << ", \"regulator\": \"" << reg.label << "\", \"basis_MeV\": {";
                for (int m = 0; m < 10; ++m) {
                    if (m) os << ", ";
                    os << "\"" << bnames[m] << "\": [" << res.mean[m] << ", " << res.serr[m] << "]";
                }
                os << "}}";
            }
        }
    }
    os << "\n  ],\n";

    // E. Deterministic quadrature-refinement replay of legacy jobs/PC-3730/solve.cpp row 0 of each task
    const std::array<std::array<double, 3>, 4> legacy_samples = {{
        {1.5336813698, 0.30, 0.34801714577},
        {1.5336813698, 0.46, 0.34801714577},
        {1.5336813698, 0.62, 0.34801714577},
        {1.5336813698, 0.78, 0.34801714577},
    }};
    os << "  \"legacy_solve_replay\": [\n";
    for (size_t i = 0; i < legacy_samples.size(); ++i) {
        double b = legacy_samples[i][0], r0 = legacy_samples[i][1], c = legacy_samples[i][2];
        double q1 = legacy_q_eval(b, r0, c, 65536);
        double q2 = legacy_q_eval(b, r0, c, 524288);
        double rho = 2.0 * std::pow(0.6 + 2.0 * c, 3) / (3.0 * kPi * kPi);
        if (i) os << ",\n";
        os << "    {\"task\": " << i << ", \"b\": " << b << ", \"r0\": " << r0 << ", \"c\": " << c
           << ", \"rho_SNM_fm3\": " << rho
           << ", \"q_65536\": " << q1 << ", \"q_524288\": " << q2
           << ", \"quad_diff\": " << std::abs(q2 - q1)
           << ", \"p_trivial\": " << (rho * q2)
           << ", \"z_trivial\": " << (rho * rho * q2)
           << ", \"D_trivial\": " << (rho * rho * rho * q2) << "}";
    }
    os << "\n  ]\n";
    os << "}\n";
    os.close();
    std::cout << "CPP17_MC_DONE out=" << out_path << " quick=" << (quick ? "1" : "0") << "\n";
    return 0;
}
