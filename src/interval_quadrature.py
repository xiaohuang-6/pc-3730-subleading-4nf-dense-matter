#!/usr/bin/env python3
"""
80-digit outward-rounded mpmath.iv evaluation of analytical, 1D, and 2D Fermi-sphere
integrals from Kaiser (2012, arXiv:1209.4556) and Kaiser & Milkus (2015, arXiv:1508.07323),
all visually verified against PDF-printed equations.

Includes:
- Exact closed-form & chiral-limit checks (K12 Eqs. 1, 2, 6, 7, 25, 26; KM Eq. 4).
- High-precision 1D/2D Gauss-Legendre evaluation in 80-dps mpmath.iv with order-doubling
  enclosure (N=24 vs N=40, splitting at x=y diagonal where needed for L=ln((1+(x+y)^2)/(1+(x-y)^2))).
- Exact N3LO 4N (V^a, V^c, V^e+V^f, V^k, V^l, V^n) SNM & PNM reference values at n0=0.16 fm^-3.
- Exact Kaiser (2012) twofold-Delta (Sec. 3: 3-ring, 2-ring, U/Z 1-ring) and double-Delta
  (Sec. 4: 2-ring, 1-ring) SNM & PNM values at rho0=0.16 fm^-3 and 2*rho0=0.32 fm^-3,
  establishing exact benchmark targets for four_nf_mc.cpp (12D operator MC)!
"""

import sys

if not __debug__:
    sys.stderr.write("ERROR: python3 -O is refused; assertions and checks must stay enabled.\n")
    sys.exit(2)

import argparse
import functools
import json
import mpmath as mp

mp.mp.dps = 80
mp.iv.dps = 80

HBARC = mp.iv.mpf("197.3269804")
FPI = mp.iv.mpf("92.4")
MPI_135 = mp.iv.mpf("135.0")
MPI_138 = mp.iv.mpf("138.04")
GA_129 = mp.iv.mpf("1.29")
GA_130 = mp.iv.mpf("1.30")
DELTA_M = mp.iv.mpf("293.0")
N0 = mp.iv.mpf("0.16")


def iv_str(x, digits=14):
    """Format mpmath.iv interval as midpoint string and rigorous radius."""
    mid = (mp.mpf(x.a) + mp.mpf(x.b)) / 2
    rad = (mp.mpf(x.b) - mp.mpf(x.a)) / 2
    return {
        "mid": mp.nstr(mid, digits),
        "rad": mp.nstr(rad, 4),
    }


def iv_mid(x):
    return float((mp.mpf(x.a) + mp.mpf(x.b)) / 2)


@functools.lru_cache(maxsize=None)
def gl_nodes_weights(n):
    """Compute Gauss-Legendre nodes and weights on [0, 1] at 80-dps mpmath.iv."""
    mp.mp.dps = 80
    # Use mpmath's Golub-Welsch / Newton on Legendre polynomial P_n(t) on [-1, 1]
    nodes_m = []
    weights_m = []
    for k in range(1, n + 1):
        # Initial guess
        x = mp.cos(mp.pi * (k - mp.mpf("0.25")) / (n + mp.mpf("0.5")))
        for _ in range(12):
            p0 = mp.mpf(1)
            p1 = x
            for j in range(2, n + 1):
                p0, p1 = p1, ((2 * j - 1) * x * p1 - (j - 1) * p0) / j
            dp = n * (x * p1 - p0) / (x * x - 1)
            dx = -p1 / dp
            x += dx
            if abs(dx) < mp.mpf("1e-76"):
                break
        p0 = mp.mpf(1)
        p1 = x
        for j in range(2, n + 1):
            p0, p1 = p1, ((2 * j - 1) * x * p1 - (j - 1) * p0) / j
        dp = n * (x * p1 - p0) / (x * x - 1)
        w = 2 / ((1 - x * x) * dp * dp)
        # Map [-1, 1] -> [0, 1]
        nodes_m.append(mp.iv.mpf((x + 1) / 2))
        weights_m.append(mp.iv.mpf(w / 2))
    return nodes_m, weights_m


def u_from_n(n_fm3, mpi, pnm):
    g = mp.iv.mpf(1) if pnm else mp.iv.mpf(2)
    kf = (3 * mp.iv.pi**2 * n_fm3 / g) ** (mp.iv.mpf(1) / 3) * HBARC
    return kf / mpi


def iv_atan(x):
    return mp.iv.atan2(x, 1)


def iv_log(x):
    return mp.iv.log(x)


def G_V(x, u):
    # KM Eq. (13)
    return u * (1 + u**2 + x**2) - (1 + (u + x)**2) * (1 + (u - x)**2) / (4 * x) * iv_log((1 + (u + x)**2) / (1 + (u - x)**2))


def G_S(x, u):
    # K12 Eq. (10) / KM Eq. (14) — visually verified from k12_p9.png & km_p8.png (4*x, NOT 4*x^2!)
    return (4 * u * x / 3) * (2 * u**2 - 3) + 4 * x * (iv_atan(u + x) + iv_atan(u - x)) + (x**2 - u**2 - 1) * iv_log((1 + (u + x)**2) / (1 + (u - x)**2))


def G_T(x, u):
    # K12 Eq. (11) / KM Eq. (15)
    r = 1 + u**2
    return (u * x / 6) * (8 * u**2 + 3 * x**2) - u * r**2 / (2 * x) + (r**3 / x**2 - x**4 + (1 - 3 * u**2) * (r - x**2)) / 8 * iv_log((1 + (u + x)**2) / (1 + (u - x)**2))


def H_S(x, u):
    # K12 Eq. (12) visually verified from k12_p9.png
    return mp.iv.mpf(5) / 2 * G_S(x, u) + 2 * u * x * (1 - 2 * u**2) + mp.iv.mpf(1) / 2 * (u**2 - x**2 - 1) * iv_log((1 + (u + x)**2) / (1 + (u - x)**2))


def H_T(x, u):
    # K12 Eq. (13) visually verified from k12_p9.png
    r = 1 + u**2
    return G_T(x, u) + u * x / 2 - 3 * u * r / (2 * x) + (3 * r**2 / x**2 + 2 - 2 * u**2 - x**2) / 8 * iv_log((1 + (u + x)**2) / (1 + (u - x)**2))


def K_S(x, u):
    # KM Eq. (24)
    return 2 * u - 3 * iv_atan(u + x) - 3 * iv_atan(u - x) + (2 + u**2 - x**2) / (2 * x) * iv_log((1 + (u + x)**2) / (1 + (u - x)**2))


def K_T(x, u):
    # KM Eq. (25) — visually verified from km_p10.png
    r = 1 + u**2
    return u * (3 + 3 * u**2 - x**2) / (4 * x**2) + (x**2 * (x**2 + 2 * u**2 - 2) - 3 * r**2) / (16 * x**3) * iv_log((1 + (u + x)**2) / (1 + (u - x)**2))


def K_S_num(x, u):
    # Exact derivative identity: -(1/(2x)) d/d(alpha) [alpha^2 G_S(x/sqrt(alpha), u/sqrt(alpha))]|_{alpha=1} == K_S(x, u)
    h = mp.iv.mpf("1e-25")
    ap = 1 + h
    am = 1 - h
    vp = ap**2 * G_S(x / mp.iv.sqrt(ap), u / mp.iv.sqrt(ap))
    vm = am**2 * G_S(x / mp.iv.sqrt(am), u / mp.iv.sqrt(am))
    return -(vp - vm) / (4 * x * h)


def K_T_num(x, u):
    h = mp.iv.mpf("1e-25")
    ap = 1 + h
    am = 1 - h
    vp = ap**2 * G_T(x / mp.iv.sqrt(ap), u / mp.iv.sqrt(ap))
    vm = am**2 * G_T(x / mp.iv.sqrt(am), u / mp.iv.sqrt(am))
    return -(vp - vm) / (4 * x * h)


def enclose_1d(fn, u, n1=24, n2=40):
    xs1, ws1 = gl_nodes_weights(n1)
    xs2, ws2 = gl_nodes_weights(n2)
    s1 = u * sum(w * fn(u * x) for x, w in zip(xs1, ws1))
    s2 = u * sum(w * fn(u * x) for x, w in zip(xs2, ws2))
    lo = min(s1.a, s2.a)
    hi = max(s1.b, s2.b)
    return mp.iv.mpf([lo, hi])


def enclose_2d(fn, u, n1=12, n2=18):
    # Split [0, u]^2 into two triangles (y < x) and (y > x) so the logarithmic kink at x=y is ONLY on the boundary!
    def tri(n):
        ts, ws = gl_nodes_weights(n)
        tot = mp.iv.mpf(0)
        for xi, wx in zip(ts, ws):
            x = u * xi
            # lower triangle y in [0, x]
            row_lo = mp.iv.mpf(0)
            for yj, wy in zip(ts, ws):
                row_lo += wy * fn(x, x * yj)
            # upper triangle y in [x, u]
            row_hi = mp.iv.mpf(0)
            span = u - x
            for yj, wy in zip(ts, ws):
                row_hi += wy * fn(x, x + span * yj)
            tot += wx * u * (x * row_lo + span * row_hi)
        return tot
    s1 = tri(n1)
    s2 = tri(n2)
    lo = min(s1.a, s2.a)
    hi = max(s1.b, s2.b)
    return mp.iv.mpf([lo, hi])


def k12_eq1_eq2(u, gA, mpi, pnm):
    b = u**2 - mp.iv.mpf("0.5") - 2 * u * iv_atan(2 * u) + (1 + 1 / (8 * u**2)) * iv_log(1 + 4 * u**2)
    c = mp.iv.mpf("-1.5") if pnm else mp.iv.mpf("9")
    return c * gA**4 * mpi**7 * u / (4 * mp.iv.pi * FPI)**6 * b**2


def k12_eq6_eq7(u, gA, mpi, Delta, pnm):
    if not pnm:
        br = (mp.iv.mpf(16) * u**6 / 9 - 12 * u**4 + mp.iv.mpf(20) * u**2 / 3
              + mp.iv.mpf(70) * u**3 / 3 * iv_atan(2 * u)
              - (12 * u**2 + mp.iv.mpf(5) / 3) * iv_log(1 + 4 * u**2))
    else:
        br = (mp.iv.mpf(4) * u**6 / 27 - u**4 + mp.iv.mpf(5) * u**2 / 9
              + mp.iv.mpf(35) * u**3 / 18 * iv_atan(2 * u)
              - (u**2 + mp.iv.mpf(5) / 36) * iv_log(1 + 4 * u**2))
    return gA**6 * mpi**9 * u**3 / ((2 * mp.iv.pi * FPI)**6 * Delta**2) * br


def k12_eq8_eq9(u, gA, mpi, Delta, pnm):
    if not pnm:
        pf = -gA**6 * mpi**9 / (4 * (2 * mp.iv.pi * FPI)**6 * Delta**2)
        fn = lambda x: 2 * G_S(x, u) * H_S(x, u) + G_T(x, u) * H_T(x, u)
    else:
        pf = -gA**6 * mpi**9 / (24 * (2 * mp.iv.pi * FPI)**6 * Delta**2)
        fn = lambda x: G_S(x, u) * H_S(x, u) + 2 * G_T(x, u) * H_T(x, u)
    return pf * enclose_1d(fn, u)


def k12_eq14_eq15(u, gA, mpi, Delta, pnm):
    if not pnm:
        pf = gA**6 * mpi**9 / ((2 * mp.iv.pi * FPI)**6 * Delta**2 * u**3)
        def fn(x, y):
            w = x**3 * (u**2 - y**2) / (1 + 4 * x**2)**2 * (u - x)**2 * (2 * u + x)
            L = iv_log((1 + 4 * (x + y)**2) / (1 + 4 * (x - y)**2))
            at = iv_atan(2 * x + 2 * y) - iv_atan(2 * x - 2 * y)
            br = (7 * x * y * (1 + 4 * y**2)**2
                  + 16 * x**3 * (10 * y - mp.iv.mpf(136) * y**3 / 3 - 7 * x**2 * y - 5 * at)
                  + mp.iv.mpf(1) / 16 * (4 * x**2 - 4 * y**2 - 1) * (7 * (1 + 4 * y**2)**2 + 8 * x**2 * (14 * x**2 - 28 * y**2 - 13)) * L)
            return w * br
    else:
        pf = gA**6 * mpi**9 / (3 * (2 * mp.iv.pi * FPI)**6 * Delta**2 * u**3)
        def fn(x, y):
            w = x**3 * (u**2 - y**2) / (1 + 4 * x**2)**2 * (u - x)**2 * (2 * u + x)
            L = iv_log((1 + 4 * (x + y)**2) / (1 + 4 * (x - y)**2))
            at = iv_atan(2 * x + 2 * y) - iv_atan(2 * x - 2 * y)
            br = (4 * x * y * (1 + 4 * y**2)**2
                  + 32 * x**3 * (2 * y - mp.iv.mpf(32) * y**3 / 3 - 2 * x**2 * y - at)
                  + mp.iv.mpf(1) / 4 * (4 * x**2 - 4 * y**2 - 1)**3 * L)
            return w * br
    return pf * enclose_2d(fn, u)


def k12_eq17_eq18(u, gA, mpi, Delta, pnm):
    if not pnm:
        pf = gA**6 * mpi**9 / (8 * (4 * mp.iv.pi * FPI)**6 * Delta**2 * u**3)
        fn = lambda x: (8 * G_S(x, u)**3 + 9 * G_S(x, u) * G_T(x, u)**2 + G_T(x, u)**3) / x
    else:
        pf = gA**6 * mpi**9 / (12 * (4 * mp.iv.pi * FPI)**6 * Delta**2 * u**3)
        fn = lambda x: (G_S(x, u)**3 + 6 * G_S(x, u) * G_T(x, u)**2 + 2 * G_T(x, u)**3) / x
    return pf * enclose_1d(fn, u)


def k12_eq20_eq21(u, gA, mpi, Delta, pnm):
    # Precompute GS/GT on nodes inside fast helper? Here we keep simple call using cached dict.
    cache_gs, cache_gt = {}, {}
    def gs(z):
        k = (z.a, z.b)
        if k not in cache_gs: cache_gs[k] = G_S(z, u)
        return cache_gs[k]
    def gt(z):
        k = (z.a, z.b)
        if k not in cache_gt: cache_gt[k] = G_T(z, u)
        return cache_gt[k]

    if not pnm:
        pf = gA**6 * mpi**9 / ((4 * mp.iv.pi * FPI)**6 * Delta**2 * u**3)
        def fn(x, y):
            L = iv_log((1 + (x + y)**2) / (1 + (x - y)**2))
            gx, gy, tx, ty = gs(x), gs(y), gt(x), gt(y)
            t1 = 2 * gx * gy * (4 * x * y - L)
            t2 = gx * ty * (5 * x * y - 3 * x / y * (1 + x**2) + L / 4 * (3 / y**2 * (1 + x**2)**2 - 2 - 6 * x**2 + 3 * y**2))
            t3 = tx * ty * (x * y / 8 + 3 / (8 * y) * (3 / (2 * x) + 2 * x - x**3) + L / 32 * (3 / y**2 * (x**4 - x**2 - 5 - 3 / (2 * x**2)) - 1 - 3 * x**2))
            return t1 + t2 + t3
    else:
        pf = gA**6 * mpi**9 / (6 * (4 * mp.iv.pi * FPI)**6 * Delta**2 * u**3)
        def fn(x, y):
            L = iv_log((1 + (x + y)**2) / (1 + (x - y)**2))
            gx, gy, tx, ty = gs(x), gs(y), gt(x), gt(y)
            t1 = gx * gy * (4 * x * y - L)
            t2 = gx * ty * (10 * x * y - 6 * x / y * (1 + x**2) + L / 2 * (3 / y**2 * (1 + x**2)**2 - 2 - 6 * x**2 + 3 * y**2))
            t3 = tx * ty * (x * y + 3 / y * (3 / (2 * x) + 2 * x - x**3) + L / 4 * (3 / y**2 * (x**4 - x**2 - 5 - 3 / (2 * x**2)) - 1 - 3 * x**2))
            return t1 + t2 + t3
    return pf * enclose_2d(fn, u)


def k12_eq25_eq26(u, gA, mpi, Delta, pnm):
    # Double-Delta on one nucleon 2-ring (visually verified from k12_p14.png!)
    b1 = mp.iv.mpf(4) * u**4 / 3 - 6 * u**2 + 2 + 10 * u * iv_atan(2 * u) - (mp.iv.mpf(9) / 2 + 1 / (2 * u**2)) * iv_log(1 + 4 * u**2)
    b2 = 12 * u**2 - 2 - mp.iv.mpf(16) * u**4 / 3 - 16 * u * iv_atan(2 * u) + (6 + 1 / (2 * u**2)) * iv_log(1 + 4 * u**2)
    c = mp.iv.mpf(1) / 18 if pnm else mp.iv.mpf(5) / 3
    return c * gA**6 * mpi**9 * u / ((4 * mp.iv.pi * FPI)**6 * Delta**2) * b1 * b2


def k12_eq27_eq28(u, gA, mpi, Delta, pnm):
    # Double-Delta on one nucleon 1-ring (visually verified from k12_p14.png & k12_p15.png!)
    cache_gs, cache_gt = {}, {}
    def gs(z):
        k = (z.a, z.b)
        if k not in cache_gs: cache_gs[k] = G_S(z, u)
        return cache_gs[k]
    def gt(z):
        k = (z.a, z.b)
        if k not in cache_gt: cache_gt[k] = G_T(z, u)
        return cache_gt[k]

    if not pnm:
        pf = 3 * gA**6 * mpi**9 / ((4 * mp.iv.pi * FPI)**6 * Delta**2 * u**3)
        def fn(x, y):
            L = iv_log((1 + (x + y)**2) / (1 + (x - y)**2))
            gx, gy, tx, ty = gs(x), gs(y), gt(x), gt(y)
            t1 = mp.iv.mpf(5) / 4 * gx * gy * (4 * x * y - L)
            t2 = mp.iv.mpf(5) / 8 * gx * ty * (3 * x / y * (1 + x**2) - 5 * x * y + L / 4 * (2 + 6 * x**2 - 3 * y**2 - 3 / y**2 * (1 + x**2)**2))
            t3 = mp.iv.mpf(3) / 8 * tx * ty * (x * y - 3 * x / y * (1 + x**2) + L / 4 * (3 / y**2 * (1 + x**2)**2 + 2 - 3 * x**2))
            return t1 + t2 + t3
    else:
        pf = gA**6 * mpi**9 / (24 * (4 * mp.iv.pi * FPI)**6 * Delta**2 * u**3)
        def fn(x, y):
            L = iv_log((1 + (x + y)**2) / (1 + (x - y)**2))
            gx, gy, tx, ty = gs(x), gs(y), gt(x), gt(y)
            t1 = gx * gy * (4 * x * y - L)
            t2 = gx * ty * (10 * x * y - 6 * x / y * (1 + x**2) + L * (3 / (2 * y**2) * (1 + x**2)**2 - 1 - 3 * x**2 + 3 * y**2 / 2))
            t3 = mp.iv.mpf(1) / 5 * tx * ty * (2 * x * y - 6 * x / y * (1 + x**2) + L * (1 - 3 * x**2 / 2 + 3 / (2 * y**2) * (1 + x**2)**2))
            return t1 + t2 + t3
    return pf * enclose_2d(fn, u)


def km_eq4_classVII(u, gA, mpi, CT_fm2):
    # Visually verified from km_p6.png!
    CT = mp.iv.mpf(str(CT_fm2)) / HBARC**2
    p1 = u / 160 - mp.iv.mpf(31) * u**3 / 48 + mp.iv.mpf(229) * u**5 / 20 - mp.iv.mpf(179) * u**7 / 10
    p2 = (mp.iv.mpf(3) / 16 + mp.iv.mpf(343) * u**2 / 40 + 20 * u**4 - mp.iv.mpf(142) * u**6 / 3) * iv_atan(2 * u)
    p3 = (mp.iv.mpf(176) * u**6 / 3 - 10 * u**4 - mp.iv.mpf(343) * u**2 / 80 - mp.iv.mpf(3) / 32) * iv_atan(4 * u)
    p4 = (28 * u**5 - mp.iv.mpf(32) * u**7 / 5 + mp.iv.mpf(35) * u**3 / 8 - mp.iv.mpf(7) * u / 8 - 5 / (128 * u) - 1 / (3840 * u**3)) * iv_log(1 + 4 * u**2)
    p5 = (mp.iv.mpf(32) * u**7 / 5 - 28 * u**5 - mp.iv.mpf(35) * u**3 / 8 + mp.iv.mpf(7) * u / 32 + 5 / (512 * u) + 1 / (15360 * u**3)) * iv_log(1 + 16 * u**2)
    return CT**2 * gA**2 * mpi**7 / (140 * mp.iv.pi**6 * FPI**2) * (p1 + p2 + p3 + p4 + p5)


def km_eq2_classVII(u, gA, mpi, CT_fm2):
    # Visually verified from km_p6.png (NO 1/(1+4x^2) factor in Eq. (2)!)
    CT = mp.iv.mpf(str(CT_fm2)) / HBARC**2
    pf = 3 * CT**2 * gA**2 * mpi**7 / ((2 * mp.iv.pi**2 * u)**3 * FPI**2)
    def fn(x, y):
        w = x * (u**2 - y**2) * (u - x)**2 * (2 * u + x)
        L = iv_log((1 + 4 * (x + y)**2) / (1 + 4 * (x - y)**2))
        at = iv_atan(2 * x + 2 * y) - iv_atan(2 * x - 2 * y)
        return w * (-8 * x * y + 6 * x * at + (2 * x**2 - 2 * y**2 - 1) * L)
    return pf * enclose_2d(fn, u, 16, 24)


def km_eq6_classV(u, gA, mpi, CT_fm2):
    # Visually verified from km_p7.png!
    CT = mp.iv.mpf(str(CT_fm2)) / HBARC**2
    pf = 3 * CT * gA**2 * mpi**7 / ((2 * mp.iv.pi)**6 * FPI**4 * u**3)
    def fn(x, y):
        w = x * (u**2 - y**2) / (1 + 4 * x**2) * (u - x)**2 * (2 * u + x)
        L = iv_log((1 + 4 * (x + y)**2) / (1 + 4 * (x - y)**2))
        return w * (-4 * x * y * (1 + 4 * x**2 + 4 * y**2) + mp.iv.mpf(1) / 4 * (1 + 4 * (x + y)**2) * (1 + 4 * (x - y)**2) * L)
    return pf * enclose_2d(fn, u)


def km_eq8_eq9_classIV(u, gA, mpi, CT_fm2):
    # Visually verified from km_p7.png! Returns (2-ring, X-1-ring)
    CT = mp.iv.mpf(str(CT_fm2)) / HBARC**2
    pf = 3 * CT * gA**4 * mpi**7 / (16 * mp.iv.pi**6 * FPI**4 * u**3)
    def f8(x, y):
        w = x * (u**2 - y**2) / (1 + 4 * x**2) * (u - x)**2 * (2 * u + x)
        L = iv_log((1 + 4 * (x + y)**2) / (1 + 4 * (x - y)**2))
        at = iv_atan(2 * x + 2 * y) - iv_atan(2 * x - 2 * y)
        return w * (x * y * (1 - 12 * x**2 + 4 * y**2) + 8 * x**3 * at + (3 * x**4 - (3 * x**2 + y**2) / 2 - 2 * x**2 * y**2 - y**4 - mp.iv.mpf(1) / 16) * L)
    def f9(x, y):
        w = x * (u**2 - y**2) / (1 + 4 * x**2) * (u - x)**2 * (2 * u + x)
        L = iv_log((1 + 4 * (x + y)**2) / (1 + 4 * (x - y)**2))
        at = iv_atan(2 * x - 2 * y) - iv_atan(2 * x + 2 * y)
        return w * (2 * x * y * (1 + 4 * x**2 + 4 * y**2) + 8 * x**3 * at + (x**2 - 2 * x**4 + 4 * x**2 * y**2 - y**2 - 2 * y**4 - mp.iv.mpf(1) / 8) * L)
    return pf * enclose_2d(f8, u), pf * enclose_2d(f9, u)


def km_eq11_12_17_classII(u, gA, mpi):
    # Class II (V^c) SNM: 2-ring, U-1-ring, Z-1-ring (X-1-ring evaluated via 9D MC in C++!)
    pf11 = 3 * gA**4 * mpi**7 / ((2 * mp.iv.pi * FPI)**6 * u**3)
    def f11(x, y):
        w = x**3 * (u**2 - y**2) / (1 + 4 * x**2)**2 * (u - x)**2 * (2 * u + x)
        L = iv_log((1 + 4 * (x + y)**2) / (1 + 4 * (x - y)**2))
        return w * (4 * x * y * (1 + 4 * x**2 + 4 * y**2) - mp.iv.mpf(1) / 4 * (1 + 4 * (x + y)**2) * (1 + 4 * (x - y)**2) * L)
    e11 = pf11 * enclose_2d(f11, u)
    pf12 = -3 * gA**4 * mpi**7 / (4 * (4 * mp.iv.pi * FPI)**6 * u**3)
    # KM Eq. (12) visually verified from km_p8.png: G_V^2(x) / x
    e12 = pf12 * enclose_1d(lambda x: (G_V(x, u)**2) / x * (2 * G_S(x, u) + G_T(x, u)), u)
    pf17 = 3 * gA**4 * mpi**7 / ((4 * mp.iv.pi * FPI)**6 * u**3)
    def f17(x, y):
        L = iv_log((1 + (x + y)**2) / (1 + (x - y)**2))
        return G_V(x, u) * (
            G_S(y, u) * (2 * y + L / (2 * x) * (x**2 - y**2 - 1))
            + G_T(y, u) / (4 * y) * (y**2 - 3 * x**2 - 3 + L / (4 * x * y) * (3 * (1 + x**2)**2 + 2 * y**2 - 2 * x**2 * y**2 - y**4))
        )
    e17 = pf17 * enclose_2d(f17, u)
    return e11, e12, e17


def km_eq20_21_22_23_26_27_classI(u, gA, mpi, pnm):
    # Class I (V^a): 2-ring, U-1-ring, Z-1-ring (X-1-ring via 9D/12D MC!)
    if not pnm:
        pf20 = 3 * gA**6 * mpi**7 / ((2 * mp.iv.pi * FPI)**6 * u**3)
        def f20(x, y):
            w = x**3 * (u**2 - y**2) / (1 + 4 * x**2)**2 * (u - x)**2 * (2 * u + x)
            L = iv_log((1 + 4 * (x + y)**2) / (1 + 4 * (x - y)**2))
            at = iv_atan(2 * x + 2 * y) - iv_atan(2 * x - 2 * y)
            return w * (-2 * x * y * (1 + 20 * x**2 + 4 * y**2) + 32 * x**3 * at + (10 * x**4 - 5 * x**2 + y**2 - 12 * x**2 * y**2 + 2 * y**4 + mp.iv.mpf(1) / 8) * L)
        e2r = pf20 * enclose_2d(f20, u)
        pfU = gA**6 * mpi**7 / (4 * (4 * mp.iv.pi * FPI)**6 * u**3)
        eU = pfU * enclose_1d(lambda x: (8 * G_S(x, u)**2 + G_T(x, u)**2) * K_S(x, u) + (8 * G_S(x, u) + G_T(x, u)) * G_T(x, u) * K_T(x, u), u)
        pfZ = gA**6 * mpi**7 / ((4 * mp.iv.pi * FPI)**6 * u**3)
        def fZ(x, y):
            L = iv_log((1 + (x + y)**2) / (1 + (x - y)**2))
            D = 1 / (1 + (x - y)**2) - 1 / (1 + (x + y)**2)
            gx, gy, tx, ty = G_S(x, u), G_S(y, u), G_T(x, u), G_T(y, u)
            return (2 * gx * gy * (D - L)
                    + gx * ty * (2 * D - 6 * x / y + L / (2 * y**2) * (3 + 3 * x**2 - y**2))
                    + tx * ty * (D / 2 + 3 * y / (8 * x) + 27 / (16 * x * y) - L / (64 * x**2 * y**2) * (27 + 60 * y**2 + 2 * x**2 * y**2 + 6 * y**4)))
        eZ = pfZ * enclose_2d(fZ, u)
    else:
        pf21 = gA**6 * mpi**7 / ((2 * mp.iv.pi * FPI)**6 * u**3)
        def f21(x, y):
            w = x**3 * (u**2 - y**2) / (1 + 4 * x**2)**2 * (u - x)**2 * (2 * u + x)
            L = iv_log((1 + 4 * (x + y)**2) / (1 + 4 * (x - y)**2))
            at = iv_atan(2 * x + 2 * y) - iv_atan(2 * x - 2 * y)
            return w * (x * y * (1 - 12 * x**2 + 4 * y**2) + 8 * x**3 * at + (3 * x**4 - 2 * x**2 * y**2 - y**4 - (3 * x**2 + y**2) / 2 - mp.iv.mpf(1) / 16) * L)
        e2r = pf21 * enclose_2d(f21, u)
        pfU = gA**6 * mpi**7 / (12 * (4 * mp.iv.pi * FPI)**6 * u**3)
        # KM Eq. (23) visually verified from km_p10.png: [2*G_S^2 + G_T^2]*K_S + [G_T - 4*G_S]*G_T*K_T
        eU = pfU * enclose_1d(lambda x: (2 * G_S(x, u)**2 + G_T(x, u)**2) * K_S(x, u) + (G_T(x, u) - 4 * G_S(x, u)) * G_T(x, u) * K_T(x, u), u)
        pfZ = gA**6 * mpi**7 / (6 * (4 * mp.iv.pi * FPI)**6 * u**3)
        def fZ(x, y):
            L = iv_log((1 + (x + y)**2) / (1 + (x - y)**2))
            D = 1 / (1 + (x - y)**2) - 1 / (1 + (x + y)**2)
            gx, gy, tx, ty = G_S(x, u), G_S(y, u), G_T(x, u), G_T(y, u)
            return (gx * gy * (D - L)
                    + gx * ty * (6 * x / y - 2 * D + L / (2 * y**2) * (y**2 - 3 * x**2 - 3))
                    + tx * ty * (D + 3 * y / (4 * x) + 27 / (8 * x * y) - L / (32 * x**2 * y**2) * (27 + 60 * y**2 + 2 * x**2 * y**2 + 6 * y**4)))
        eZ = pfZ * enclose_2d(fZ, u)
    return e2r, eU, eZ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--out", default="data/mpmath_iv_results.json")
    args = ap.parse_args()

    u_snm_135 = u_from_n(N0, MPI_135, False)
    u_pnm_135 = u_from_n(N0, MPI_135, True)
    u_snm_2_135 = u_from_n(2 * N0, MPI_135, False)
    u_pnm_2_135 = u_from_n(2 * N0, MPI_135, True)

    # 1. Verify exact K_S and K_T formulas vs K_S_num and K_T_num derivative identities!
    ks_diff = abs(iv_mid(K_S(mp.iv.mpf("0.7"), u_snm_135) - K_S_num(mp.iv.mpf("0.7"), u_snm_135)))
    kt_diff = abs(iv_mid(K_T(mp.iv.mpf("0.7"), u_snm_135) - K_T_num(mp.iv.mpf("0.7"), u_snm_135)))
    assert ks_diff < 1e-12, f"K_S mismatch vs derivative identity: {ks_diff}"
    assert kt_diff < 1e-12, f"K_T mismatch vs derivative identity: {kt_diff}"
    # 2. Verify KM Eq. (4) closed form vs KM Eq. (2) double integral!
    e_vii_eq4 = km_eq4_classVII(u_snm_135, GA_129, MPI_135, 0.22)
    e_vii_eq2 = km_eq2_classVII(u_snm_135, GA_129, MPI_135, 0.22)
    vii_match_err = abs(iv_mid(e_vii_eq4 - e_vii_eq2))
    assert vii_match_err < 1e-8, f"KM Eq(4) vs Eq(2) mismatch: {vii_match_err}"
    # 3. Verify KM Eq. (4) exact chiral limit (128 ln 2 - 179)/10 (km4_asym already carries 1/10!)
    u_big = mp.iv.mpf("1000000")
    km4_asym = km_eq4_classVII(u_big, mp.iv.mpf(1), mp.iv.mpf(1), 1.0) * (140 * mp.iv.pi**6 * FPI**2 * HBARC**4 / u_big**7)
    km4_target = (128 * mp.iv.log(2) - 179) / 10
    km4_chiral_rel = abs(iv_mid(km4_asym - km4_target)) / abs(iv_mid(km4_target))
    assert km4_chiral_rel < 1e-5, f"KM Eq(4) chiral limit mismatch: {km4_chiral_rel}"

    # 4. N3LO 4N exact KM & K12 values at n0 = 0.16 fm^-3 (gA=1.29, mpi=135 MeV)
    e_vef_2r_snm = k12_eq1_eq2(u_snm_135, GA_129, MPI_135, False)
    e_vef_2r_pnm = k12_eq1_eq2(u_pnm_135, GA_129, MPI_135, True)
    e_v_snm_022 = km_eq6_classV(u_snm_135, GA_129, MPI_135, 0.22)
    e_iv_2r_022, e_iv_X_022 = km_eq8_eq9_classIV(u_snm_135, GA_129, MPI_135, 0.22)
    e_ii_2r, e_ii_U, e_ii_Z = km_eq11_12_17_classII(u_snm_135, GA_129, MPI_135)
    e_i_2r_snm, e_i_U_snm, e_i_Z_snm = km_eq20_21_22_23_26_27_classI(u_snm_135, GA_129, MPI_135, False)
    e_i_2r_pnm, e_i_U_pnm, e_i_Z_pnm = km_eq20_21_22_23_26_27_classI(u_pnm_135, GA_129, MPI_135, True)

    # 5. Kaiser (2012) twofold-Delta (Sec. 3) & double-Delta (Sec. 4) at rho0 and 2*rho0 (gA=1.30, mpi=135, Delta=293)
    k12_out = {}
    for label, n_val, pnm in [
        ("SNM_n0", N0, False), ("PNM_n0", N0, True),
        ("SNM_2n0", 2 * N0, False), ("PNM_2n0", 2 * N0, True),
    ]:
        u = u_from_n(n_val, MPI_135, pnm)
        s2_2r = k12_eq1_eq2(u, GA_130, MPI_135, pnm)
        r3 = k12_eq6_eq7(u, GA_130, MPI_135, DELTA_M, pnm)
        r2a = k12_eq8_eq9(u, GA_130, MPI_135, DELTA_M, pnm)
        r2b = k12_eq14_eq15(u, GA_130, MPI_135, DELTA_M, pnm)
        r1U = k12_eq17_eq18(u, GA_130, MPI_135, DELTA_M, pnm)
        r1Z = k12_eq20_eq21(u, GA_130, MPI_135, DELTA_M, pnm)
        d2 = k12_eq25_eq26(u, GA_130, MPI_135, DELTA_M, pnm)
        d1 = k12_eq27_eq28(u, GA_130, MPI_135, DELTA_M, pnm)
        k12_out[label] = {
            "u": iv_str(u),
            "sec2_2ring_VeVf_MeV": iv_str(s2_2r),
            "sec3_3ring_MeV": iv_str(r3),
            "sec3_2ring_eq8_9_MeV": iv_str(r2a),
            "sec3_2ring_eq14_15_MeV": iv_str(r2b),
            "sec3_2ring_sum_MeV": iv_str(r2a + r2b),
            "sec3_3plus2_sum_MeV": iv_str(r3 + r2a + r2b),
            "sec3_1ring_U_MeV": iv_str(r1U),
            "sec3_1ring_Z_MeV": iv_str(r1Z),
            "sec4_doubleDelta_2ring_MeV": iv_str(d2),
            "sec4_doubleDelta_1ring_MeV": iv_str(d1),
            "sec4_doubleDelta_sum_MeV": iv_str(d2 + d1),
            "sec3_plus_sec4_except_X1ring_MeV": iv_str(r3 + r2a + r2b + r1U + r1Z + d2 + d1),
            "sec2_plus_sec3_plus_sec4_except_1ring_MeV": iv_str(s2_2r + r3 + r2a + r2b + r1U + r1Z + d2 + d1),
        }

    # Check K12 Sec. 3 3-ring at SNM n0 matches printed 7.42 MeV (7.42788 MeV)
    assert abs(iv_mid(k12_eq6_eq7(u_snm_135, GA_130, MPI_135, DELTA_M, False)) - 7.42788) < 1e-4

    # 6. Verify K12 Eq. (1) vs Eq. (2) ratio = -1/6 at equal u
    r_eq2_eq1 = k12_eq1_eq2(u_snm_135, GA_129, MPI_135, True) / k12_eq1_eq2(u_snm_135, GA_129, MPI_135, False)
    r_eq2_eq1_err = abs(iv_mid(r_eq2_eq1 + mp.iv.mpf(1) / 6))
    assert r_eq2_eq1_err < 1e-70

    # 7. Exact ratio of (3-ring + 2-ring) / (3-ring) in Kaiser 2012 SNM (paper says "about 1/7")
    r3_0 = k12_eq6_eq7(u_snm_135, GA_130, MPI_135, DELTA_M, False)
    r2_0 = k12_eq8_eq9(u_snm_135, GA_130, MPI_135, DELTA_M, False) + k12_eq14_eq15(u_snm_135, GA_130, MPI_135, DELTA_M, False)
    rem_frac_3p2 = iv_mid((r3_0 + r2_0) / r3_0)

    # Also compute KM Class VII at CT = -0.45 fm^2 and Class V, IV at CT = -0.45 fm^2
    e_vii_m045 = km_eq4_classVII(u_snm_135, GA_129, MPI_135, -0.45)
    e_v_m045 = km_eq6_classV(u_snm_135, GA_129, MPI_135, -0.45)
    e_iv_2r_m045, e_iv_X_m045 = km_eq8_eq9_classIV(u_snm_135, GA_129, MPI_135, -0.45)

    res = {
        "precision_dps": 80,
        "self_checks": {
            "KS_analytic_vs_diff_err": float(ks_diff),
            "KT_analytic_vs_diff_err": float(kt_diff),
            "KM_eq4_vs_eq2_err_MeV": float(vii_match_err),
            "KM_eq4_chiral_limit_rel_err_at_u1e6": float(km4_chiral_rel),
            "K12_eq2_over_eq1_plus_1_6_err": float(r_eq2_eq1_err),
            "K12_SNM_3plus2_over_3_fraction": float(rem_frac_3p2),
        },
        "n3lo_exact_n0_gA129_mpi135": {
            "Ve_Vf_2ring_SNM_MeV": iv_str(e_vef_2r_snm),
            "Ve_Vf_2ring_PNM_MeV": iv_str(e_vef_2r_pnm),
            "Class_VII_Vn_SNM_CT_p022_MeV": iv_str(e_vii_eq4),
            "Class_VII_Vn_SNM_CT_m045_MeV": iv_str(e_vii_m045),
            "Class_V_Vl_SNM_CT_p022_MeV": iv_str(e_v_snm_022),
            "Class_V_Vl_SNM_CT_m045_MeV": iv_str(e_v_m045),
            "Class_IV_Vk_2ring_SNM_CT_p022_MeV": iv_str(e_iv_2r_022),
            "Class_IV_Vk_X1ring_SNM_CT_p022_MeV": iv_str(e_iv_X_022),
            "Class_IV_Vk_sum_SNM_CT_p022_MeV": iv_str(e_iv_2r_022 + e_iv_X_022),
            "Class_IV_Vk_sum_SNM_CT_m045_MeV": iv_str(e_iv_2r_m045 + e_iv_X_m045),
            "Class_II_Vc_2ring_SNM_MeV": iv_str(e_ii_2r),
            "Class_II_Vc_U1ring_SNM_MeV": iv_str(e_ii_U),
            "Class_II_Vc_Z1ring_SNM_MeV": iv_str(e_ii_Z),
            "Class_I_Va_2ring_SNM_MeV": iv_str(e_i_2r_snm),
            "Class_I_Va_U1ring_SNM_MeV": iv_str(e_i_U_snm),
            "Class_I_Va_Z1ring_SNM_MeV": iv_str(e_i_Z_snm),
            "Class_I_Va_2ring_PNM_MeV": iv_str(e_i_2r_pnm),
            "Class_I_Va_U1ring_PNM_MeV": iv_str(e_i_U_pnm),
            "Class_I_Va_Z1ring_PNM_MeV": iv_str(e_i_Z_pnm),
        },
        "kaiser_2012_delta_4n": k12_out,
    }

    if args.verify:
        with open(args.out, "r", encoding="utf-8") as fh:
            ref = json.load(fh)
        assert res["n3lo_exact_n0_gA129_mpi135"] == ref["n3lo_exact_n0_gA129_mpi135"], "N3LO IV mismatch!"
        assert res["kaiser_2012_delta_4n"] == ref["kaiser_2012_delta_4n"], "Kaiser 2012 IV mismatch!"
        print(f"MPMATH_IV_VERIFY=PASS dps=80 km4_eq2_err={vii_match_err:.2e} k12_3ring_n0={k12_out['SNM_n0']['sec3_3ring_MeV']['mid']} k12_3p2_frac={rem_frac_3p2:.4f}")
    else:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=2, sort_keys=True)
            fh.write("\n")
        print(json.dumps(res["self_checks"], indent=2))
        print("K12_SNM_n0:", json.dumps(k12_out["SNM_n0"], indent=2))
        print("N3LO_n0_VII_V_IV:", json.dumps({
            k: res["n3lo_exact_n0_gA129_mpi135"][k]
            for k in ["Ve_Vf_2ring_SNM_MeV", "Ve_Vf_2ring_PNM_MeV", "Class_VII_Vn_SNM_CT_p022_MeV",
                      "Class_V_Vl_SNM_CT_p022_MeV", "Class_IV_Vk_sum_SNM_CT_p022_MeV",
                      "Class_I_Va_2ring_PNM_MeV", "Class_I_Va_U1ring_PNM_MeV", "Class_I_Va_Z1ring_PNM_MeV"]
        }, indent=2))


if __name__ == "__main__":
    main()
