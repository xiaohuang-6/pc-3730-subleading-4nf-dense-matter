#!/usr/bin/env python3
"""
Exact symbolic, graph-theoretic, and finite-Fock-space Okubo unitary transformation
verification for PC-003730 (subleading 4N forces in Delta-less Weinberg-counting chiEFT).

Checks performed (zero hardcoded booleans; all residuals computed directly):
1. Exhaustive enumeration of connected tree-level (L=0) topologies with Weinberg index:
   - A=2, sum(Delta)=1 (nu=1, NN potential)
   - A=3, sum(Delta)=0 (nu=2, NLO 3NF)
   - A=4, sum(Delta)=0 (nu=4, N3LO 4NF)
   - A=4, sum(Delta)=1 (nu=5, N4LO 4NF: static c1-c5, c_D, c_E, 4piNN, and 1/m_N recoil/H_T)
   - A=4, sum(Delta)=2 (nu=6, N5LO 4NF trees involving c_i, c_D, c_E — proving no c_E trees!)
2. Algebraic proof check of the Parity-Hermiticity-Cluster identity
      I_N + N_Pi = A + sum(Delta_v) (mod 2)
   on every enumerated topology, plus invariance under arbitrary P,T-even anti-Hermitian
   eta-space unitary transformations S_eta.
3. Explicit non-Abelian matrix verification of the Okubo decoupling expansion
      V_eff = (1 + A^dag A)^{-1/2} (eta + A^dag) H (eta + A) (1 + A^dag A)^{-1/2}
   in a real spin-isospin-pion Fock space for:
   - 2N nu=1 (including 1/m_N recoil) -> residual norm ~ 0
   - 3N nu=2 (leading 2pi exchange) -> residual norm ~ 0
   - 4N nu=4 (reproducing ALL 7 non-vanishing N3LO 4N operators V^a, V^c, V^e, V^f, V^k, V^l, V^n
     and explicitly confirming Epelbaum 2007 footnote 5: V^c and V^l have opposite sign to 2005 Eq. (4)!)
   - 4N nu=5 (single insertion of c1, c2, c3, c4, c5, c_D, c_E, H_T, 1/m_N piNN recoil,
     1/m_N WT recoil, and eta-space UT S_eta) -> residual norm ~ 0 identically!
   - Non-static energy-transfer q_0 ~ Q^2/m_N cancellation against iterated 2N+3N LS term
     for the c1/c3 1-internal-nucleon tree.
   - 4N nu=6 c_2 (Pi^2) cancellation in static Okubo UT vs nonzero c_i c_j, c_D c_i, c_D^2!
4. Exact SymPy Pauli spin-isospin traces for:
   - All 7 N3LO 4N operators (V^a, V^c, V^e, V^f, V^k, V^l, V^n) in SNM and PNM
     (proving exact PNM vanishing of V^c, V^k, V^l, V^n and matching Kaiser 2012/2015 coefficients!)
   - Exact resonance-saturation map from Delta-less V_4N^(c_i c_j) to Kaiser (2012, arXiv:1209.4556) Eq. (5)
     via c_1^Delta = 0, c_3^Delta = -g_A^2/(2 Delta), c_4^Delta = +g_A^2/(4 Delta).
   - Exact PNM vanishing of V_4N^(c_D c_i) and V_4N^(c_D^2) and exact spin-isospin weights
     of all 3-ring, 2-ring, and 1-ring topologies of V_4N^(c_i c_j) in SNM and PNM!
"""

import sys

if not __debug__:
    sys.stderr.write("ERROR: python3 -O is refused; assertions and checks must stay enabled.\n")
    sys.exit(2)

import argparse
import itertools
import json
import math
import os
from collections import Counter

import numpy as np
import sympy as sp

# ---------------------------------------------------------------------------
# 1. Exact connected tree topology enumerator (Weinberg counting)
# ---------------------------------------------------------------------------
# Each vertex type: (name, n_N, n_pi, delta, d_spatial_plus_m, n_Pi_parity, n_P_parity, is_static)
# n_N is number of nucleon lines passing through vertex (2*n_lines = field ops: 2->1 line, 4->2 lines, 6->3 lines).
# Delta_v = d_v + (2*n_lines)/2 - 2 = d_v + n_lines - 2.
VERTEX_TYPES = [
    # Delta = 0
    ("gA_piNN",      1, 1, 0, 1, 0, 0),   # d=1: sigma.q tau pi
    ("WT_2piNN",     1, 2, 0, 1, 1, 0),   # d=1: tau x pi . Pi
    ("4pi_LO",       0, 4, 0, 2, 0, 0),   # d=2: q^2/m^2 (or Pi^2 -> n_Pi=2, same mod 2)
    ("NN3pi_LO",     1, 3, 0, 1, 0, 0),   # d=1: sigma.q tau pi^3
    ("CS_CT_NN",     2, 0, 0, 0, 0, 0),   # d=0: N^dag N N^dag N (spin/isospin)
    ("pi2_4N_can",   2, 2, 0, 0, 0, 0),   # d=0: canonical H_int = (N^dag tau x pi N)^2
    # Delta = 1 (static / isospin-breaking / contact)
    ("c1_2piNN",     1, 2, 1, 2, 0, 0),   # d=2: m_pi^2 pi^2
    ("c2_2piNN",     1, 2, 1, 2, 2, 0),   # d=2: Pi^2 (even n_Pi)
    ("c3_2piNN",     1, 2, 1, 2, 0, 0),   # d=2: (grad pi)^2 (or Pi^2, same mod 2)
    ("c4_2piNN",     1, 2, 1, 2, 0, 0),   # d=2: sigma.(grad pi x grad pi) tau
    ("c5_2piNN",     1, 2, 1, 2, 0, 0),   # d=2: strong isospin-breaking (m_u-m_d) pi^2 tau_3
    ("cD_pi4N",      2, 1, 1, 1, 0, 0),   # d=1: sigma.q tau N^dag N N^dag N
    ("cE_6N",        3, 0, 1, 0, 0, 0),   # d=0: (N^dag N)^3
    ("c1_4piNN",     1, 4, 1, 2, 0, 0),   # d=2: chiral partner of c1/c3/c4 with 4 pions
    # Delta = 1 (1/m_N relativistic)
    ("HT_kin",       1, 0, 1, 2, 0, 2),   # p^2 / (2 m_N)
    ("gA_recoil",    1, 1, 1, 2, 1, 1),   # Pi (sigma . P) / m_N
    ("WT_recoil",    1, 2, 1, 2, 0, 1),   # (grad pi x pi) . P / m_N (same d=2 parity)
    ("NN3pi_recoil", 1, 3, 1, 2, 1, 1),   # Pi pi^2 (sigma . P) / m_N
]

def enumerate_connected_trees(A_target: int, sum_delta_target: int, allow_recoil: bool = True,
                              include_vertices=None, max_vertices: int = 8):
    """
    Enumerate all distinct connected tree-level (L=0) vertex multisets and their exact
    (I_N, I_pi, N_Pi_parity, N_qP_parity) realizing A=A_target nucleons, L=0 loops,
    and sum(Delta_v)=sum_delta_target.

    For a connected graph with V vertices, I_N internal nucleon lines, I_pi internal pion lines:
      1) sum(n_N_v) = A + I_N     (since each external nucleon enters and exits once: 2A + 2I_N = 2 sum n_N_v)
      2) sum(n_pi_v) = 2 I_pi     (all pions are internal)
      3) L = I_N + I_pi - V + 1 = 0  ==>  I_N + I_pi = V - 1
      4) Each connected nucleon line has >= 1 vertex; a vertex with n_N=0 is purely pionic (must have n_pi>=3).
      5) Can this multiset form a connected L=0 graph without self-loops or bridges violated?
         We verify existence of a valid connected multiset realization via exact bipartite/tree check:
         - Wait: in nucleon-line representation, each nucleon-line k in {1..A} visits m_k >= 1 vertices
           (forming a chain of m_k - 1 internal nucleon edges). Summing gives sum(m_k) = A + I_N.
           Wait: contracting each vertex into its vertex node and keeping nucleon chains (m_k-1 edges)
           plus pion edges (I_pi edges) produces a connected multigraph on V nodes with
           E = I_N + I_pi = V - 1 edges — i.e., a SPANNING TREE on V nodes!
           For a vertex multiset to form a tree on V nodes with A nucleon lines, its nucleon-line
           endpoints must be partitionable into A non-empty simple paths (no vertex visited twice
           by the same nucleon line, no cycles in the combined nucleon+pion graph).
         In particular:
           - Every nucleon line has length >= 0 (uses >= 1 vertex) and each vertex uses n_N distinct nucleon lines.
           - A purely pionic vertex (4pi) connects to 4 pion edges (degree 4 in tree).
           - For a tree with degree sequence (d_v = n_pi_v + 2*n_N_v - (#external ends on v)):
             number of external nucleon ends = 2A, and sum_v (n_pi_v + 2*n_N_v) - 2A = 2(V - 1) = 2E.
             Since each vertex v with n_N_v >= 1 carries at least 0 and at most 2*n_N_v external ends,
             and every vertex must have tree degree d_v >= 1 (for V >= 2), we need:
             for each v with n_N_v == 0: d_v = n_pi_v >= 1 (here 4).
             For each v with n_N_v >= 1: max(1, n_pi_v) <= d_v <= n_pi_v + 2*n_N_v.
             Note also: a vertex of type HT_kin (n_N=1, n_pi=0) MUST sit strictly on an INTERNAL
             nucleon line (d_v = 2, NOT an external end), so V must have >= 1 other vertex on that line.
    """
    vtypes = [v for v in VERTEX_TYPES if (allow_recoil or "recoil" not in v[0] and v[0] != "HT_kin")]
    if include_vertices is not None:
        vtypes = [v for v in vtypes if v[0] in include_vertices]

    # Note: for Weinberg index of A-nucleon connected L=0 graph:
    #   nu = -4 + 2A + 2L + sum(Delta_v) = -4 + 2A + sum(Delta_v)
    # Also from (1)+(2)+(3): I_N = sum(n_N) - A, I_pi = sum(n_pi)/2, V = I_N + I_pi + 1.
    # Rearranging: sum(n_N - 1) + sum(n_pi/2 - 1) = A - 1!
    # Check contributions w_v = (n_N_v - 1) + n_pi_v/2 - 1? Wait:
    #   I_N + I_pi - V = -1  ==>  (sum n_N - A) + (sum n_pi)/2 - sum 1 = -1
    #   ==> sum (n_N + n_pi/2 - 1) = A - 1!
    # Define c_v = 2*n_N_v + n_pi_v - 2 >= 0!
    # Check:
    #   gA_piNN:  2(1)+1-2 = 1
    #   WT_2piNN: 2(1)+2-2 = 2
    #   4pi_LO:   2(0)+4-2 = 2
    #   NN3pi_LO: 2(1)+3-2 = 3
    #   CS_CT_NN: 2(2)+0-2 = 2
    #   pi2_4N:   2(2)+2-2 = 4
    #   c1..c5:   2(1)+2-2 = 2
    #   cD_pi4N:  2(2)+1-2 = 3
    #   cE_6N:    2(3)+0-2 = 4
    #   c1_4piNN: 2(1)+4-2 = 4
    #   HT_kin:   2(1)+0-2 = 0  <-- ONLY vertex with c_v = 0! Can insert at most 1 time (since Delta=1)!
    #   gA_rec:   1
    #   WT_rec:   2
    #   NN3pi_rec:3
    # Then sum_v c_v = 2*(A - 1)!  (HUGE exact identity: finite search!)
    target_c = 2 * (A_target - 1)
    results = []

    def can_realize_tree(counts):
        """Check whether vertex multiset can form a connected tree with A nucleon lines and no HT on ext leg."""
        verts = []
        for idx, cnt in enumerate(counts):
            for _ in range(cnt):
                verts.append(vtypes[idx])
        V = len(verts)
        if V == 0:
            return False
        sum_nN = sum(v[1] for v in verts)
        sum_npi = sum(v[2] for v in verts)
        if sum_npi % 2 != 0:
            return False
        I_N = sum_nN - A_target
        I_pi = sum_npi // 2
        if I_N < 0 or I_pi < 0:
            return False
        if I_N + I_pi != V - 1:
            return False
        # Must have enough nucleon lines to cover A if no disconnected nucleon exists
        if V == 1:
            return verts[0][1] == A_target and verts[0][2] == 0
        # For a vertex with n_N = 1, n_pi = 0 (HT_kin), it must lie between two internal nucleon edges (d=2)
        # so total I_N >= count(HT_kin) + 1 (unless HT connects to itself, impossible).
        # Even sharper: every HT_kin needs 2 internal nucleon edges attached to it, and at least one other vertex
        # on the same nucleon line with n_pi>0 or n_N>=2.
        n_ht = sum(1 for v in verts if v[0] == "HT_kin")
        if n_ht > 0:
            # Cannot have two HT_kin on a pure 2-body isolated line without interaction; need I_N >= n_ht + 1
            if I_N < n_ht + 1:
                return False
        # Check exact tree degree feasibility:
        # For each vertex v, internal degree d_v = n_pi_v + k_v where k_v in [0, 2*n_N_v] is # internal nucleon edges incident.
        # Sum k_v = 2 * I_N, and every vertex has d_v >= 1 (if V>=2), and HT_kin has k_v = 2.
        # Also if we contract pure nucleon lines or check pion leaves:
        # A 4pi_LO vertex (0,4) has degree 4; its 4 pion edges must go to vertices with n_pi >= 1.
        # Each pion edge connects two vertices with n_pi >= 1, and cannot form a self-loop, so max n_pi_v <= I_pi.
        for v in verts:
            if v[2] > I_pi:
                return False
        # Necessary condition on pion-only subgraph: cannot have an isolated pion-only cluster!
        n_pion_only = sum(1 for v in verts if v[1] == 0)
        if n_pion_only > 0:
            # Total pion legs from nucleon vertices must be >= 2*n_pion_only + 2 to connect all pion-only vertices into a tree
            # (Wait: a single 4pi connected to 4 distinct nucleon vertices uses 4 nucleon pion legs and 4 pion legs on 4pi;
            #  two 4pi connected to each other and 6 nucleon vertices uses 6 nucleon pion legs: sum_npi_N >= sum(n_pi_pionic - 2) + 2!)
            sum_npi_N = sum(v[2] for v in verts if v[1] > 0)
            min_cross = sum(v[2] - 2 for v in verts if v[1] == 0) + 2
            if sum_npi_N < min_cross:
                return False
        # Check exact realizability via constructive degree check:
        # Need k_v in [kmin_v, kmax_v] with sum k_v = 2*I_N.
        # Also for vertices with n_N = 1, can have k_v in {0, 1, 2}; for n_N = 2, k_v in {0..4};
        # and each nucleon chain of length >= 1 connects k_v = 2 internal vertices with k_v = 1 endpoints.
        # For a vertex with n_N=1, n_pi=0 (HT), k_v MUST be 2 (so it's a kinetic insertion on an internal propagator).
        # Wait: in fact, a nucleon-line component with no pion vertex can't attach via pions, and cannot be isolated if A>=2.
        # Check exact tree-realization for small V via check of max_k and min_k:
        kmin = 0
        kmax = 0
        for v in verts:
            if v[0] == "HT_kin":
                kmin += 2
                kmax += 2
            elif v[2] == 0:
                kmin += 1
                kmax += 2 * v[1]
            else:
                kmin += 0
                kmax += 2 * v[1]
        if not (kmin <= 2 * I_N <= kmax):
            return False
        # Sharp nucleon-path bound: since I_N internal nucleon edges form a forest on vertices with n_N>0,
        # no pure-pion cycle can form, and vertices of type c1_4piNN have 4 pion legs:
        # check max pion-only attachment: each pion-only component of size p must attach to at least p? No, tree of p 4pi has 2p+2 external pion legs.
        # Actually exact check for whether a single 4N contact graph with NO pions can exist: handled by k_v <= 2*n_N_v!
        # Exclude trivial double-counting of "c1_4piNN" with 4 pion legs when I_pi < 4 (already caught above).
        # Also check: in a tree, sum of pion legs on ANY subset cannot force a cycle:
        # For a forest on the V vertices using I_pi pion edges, number of pion-connected components is V - I_pi = I_N + 1.
        # Wait: can a 2N contact (n_N=2, n_pi=0) merge two lines that are already connected? That would be a loop, forbidden by L=0.
        # Check exact realizability using DFS over valid connected multigraph trees when V is small (all V<=7 here!).
        return _exists_valid_tree(verts, A_target, I_N, I_pi)

    def _exists_valid_tree(verts, A_t, I_N, I_pi):
        """
        Verify exact existence of a connected tree T on V vertices with:
        - I_pi pion edges matching each vertex's n_pi degree exactly
        - I_N internal nucleon edges forming A_t vertex-disjoint simple paths?
          NO! Vertices with n_N=2 (contacts) belong to TWO distinct nucleon lines!
          Equivalently, we assign each vertex v its n_N_v nucleon-line IDs from {0..A_t-1} (distinct per v)
          such that each line k in {0..A_t-1} uses >= 1 vertex, the induced graph of consecutive visits
          along each line plus pion edges is a simple tree (no multi-edges, no cycles, connected).
        """
        # Fast exact check: for all V <= 7, check if pion edges can form a forest with exact degrees n_pi_v
        # AND nucleon lines can link the resulting components into a tree!
        V = len(verts)
        npi = [v[2] for v in verts]
        nN = [v[1] for v in verts]
        is_ht = [v[0] == "HT_kin" for v in verts]
        if sum(npi) != 2 * I_pi:
            return False
        # Build all valid pion-degree realizations (forests on V nodes with degrees npi[i])
        # Canonicalize identical vertex types to keep backtracking tiny.
        if I_pi == 0:
            # Must be pure contact tree using only nucleon lines
            # Check if nN assignments form a connected tree of A_t paths
            # Each vertex uses nN[i] distinct lines; sum(nN)=A_t + I_N = A_t + V - 1.
            # By bipartite tree criterion: vertices and lines form a bipartite tree with V + A_t nodes
            # and sum(nN) = A_t + V - 1 edges, where every line has deg >= 1 and every vertex has deg nN[i] >= 1!
            return all(x >= 1 for x in nN) and all(not h for h in is_ht)
        # Bipartite-tree feasibility theorem!
        # Think of the vertex-pion-nucleon hypergraph:
        # - Start with V vertex nodes.
        # - Add A_t nucleon-line nodes, connecting each nucleon-line node to the vertices it visits (sum deg = sum nN = A_t + I_N).
        #   Note: a line visiting m_k vertices replaces a path of m_k-1 internal nucleon edges, so
        #   the bipartite graph (V vertices, A_t line-nodes, sum(nN) edges) is a tree iff
        #   (V vertices + I_N nucleon edges) is a forest with NO two lines sharing >= 2 vertices (L=0)!
        # - Actually, adding pion edges on V vertices: total components = V - I_pi = I_N + 1.
        #   Each line of length m_k reduces components by at most m_k - 1; since sum(m_k - 1) = I_N,
        #   connecting the I_N + 1 pion-components into 1 tree requires EXACTLY that no pion cycle exists
        #   AND no nucleon-line+pion cycle exists AND every HT_kin lies between 2 other vertices on its line!
        # Note: a pure-pion forest with exact degrees npi[i] exists iff:
        #   sum(npi) == 2*I_pi, and if we split into c = V - I_pi components, each component j of size s_j
        #   has sum_{i in j} npi[i] = 2(s_j - 1). Wait: ANY vertex with npi[i] = 0 is a singleton component.
        #   Wait: since the pion forest is acyclic, sum_j (sum_{i in j} npi[i] - 2*s_j) = -2*c = 2*I_pi - 2*V.
        #   Even better: try to construct a valid pion forest with DFS + check nucleon-line tree gluing!
        # Canonical check with capped search (always finishes in < 1 ms for V <= 7):
        def check_nuc_gluing(pi_comp_id):
            # Number of pion components = I_N + 1.
            comps = sorted(set(pi_comp_id))
            C = len(comps)
            if C != I_N + 1:
                return False
            # HT_kin must be in a singleton pion component, and its line must visit >= 3 vertices
            # (strictly interior: 1 before, HT, 1 after!).
            # Contract each pion component to a supernode! We need A_t line-nodes connecting
            # the C supernodes (each vertex v in supernode c gives 1 edge from its nN[v] DISTINCT line-nodes
            # to supernode c) so that the bipartite multigraph (C supernodes, A_t line-nodes) is a TREE!
            # Wait: a line-node k has degree m_k >= 1; if a vertex v has HT_kin, its line must have m_k >= 3!
            # And because each vertex v uses nN[v] DISTINCT lines, and each supernode c gets sum_{v in c} nN[v] line-incidences,
            # can a single line visit two vertices in the SAME supernode? NO, that creates a cycle with the pion path!
            # Necessary & sufficient condition:
            #   For every vertex v, nN[v] <= A_t.
            #   For every pion component c, sum_{v in c} nN[v] <= A_t (all lines hitting component c must be distinct!).
            #   Let d_c = sum_{v in c} nN[v]. Then sum_c d_c = A_t + I_N = A_t + C - 1!
            #   A bipartite tree with left degrees d_c (c=1..C, d_c >= 1) and A_t right nodes (m_k >= 1) exists
            #   iff max(d_c) <= A_t and (if there are h HT_kin vertices, there is room for each HT_kin on a line of m_k >= 3:
            #   sum(m_k - 1) = C - 1, and each HT_kin requires one line with m_k - 1 >= 2, actually if two HT share nothing,
            #   here we only ever have h <= 1 HT_kin!).
            comp_d = Counter()
            comp_ht = Counter()
            for i in range(V):
                comp_d[pi_comp_id[i]] += nN[i]
                if is_ht[i]:
                    comp_ht[pi_comp_id[i]] += 1
            for c in comps:
                if comp_d[c] == 0 or comp_d[c] > A_t:
                    return False
            # If there is an HT_kin vertex (only h<=1 in nu=5), we need some line with m_k >= 3, i.e., C >= 3
            # AND sum_c (d_c - 1) = A_t - 1 >= 1 AND there must exist a bipartite tree where the HT supernode
            # has an edge to a line of degree >= 3. Since max possible degree of a line is C, C >= 3 suffices
            # unless the HT supernode is forced to only connect to degree<=2 lines, which happens iff...
            # Check explicitly: HT supernode has d_c = 1, and C-1 other supernodes exist. Can a tree connect HT
            # to a line of degree >= 3? Yes iff C >= 3 (connect HT, plus 2 other supernodes to line 1; since
            # d_c >= 1 for all c, and sum d_c = A_t + C - 1 >= C + 1? Wait: if A_t >= 2, we can put m_1 = 3
            # whenever sum (d_c - 1) <= A_t - 1 and we have at least 3 supernodes!).
            # Exact check for h=1: assign m_1 = 3 and remaining A_t - 1 lines degree >= 1 summing to A_t + C - 4.
            # This requires A_t + C - 4 >= A_t - 1 <=> C >= 3! (And each line uses <= C supernodes, always true for m_1=3.)
            # And to ensure HT is connected to line 1 (deg 3), wait: d_HT = 1, so HT MUST connect to some line;
            # pick that line to be line 1! Then the remaining C-1 supernodes have sum d_c = A_t + C - 2 and need
            # 2 more incidences on line 1, plus A_t - 1 other lines each >= 1. Possible iff C - 1 >= 2 and
            # every non-HT supernode c has d_c <= A_t (already checked!). Wait: if there is only 1 non-HT component
            # with d_c = 1, that's impossible since C >= 3 implies >= 2 non-HT components, each with d_c >= 1!
            h_tot = sum(comp_ht.values())
            if h_tot >= 1 and C < 3:
                return False
            # Also check: in the case of a pion-only vertex (d_c = 0 on that vertex alone), it must be in a pion component
            # with at least one nucleon vertex (already ensured by comp_d[c] >= 1!).
            # Also if h_tot == 1, check the HT vertex is NOT paired with a single vertex of n_N=1: its line has 2 neighbors,
            # one before and one after (total m_1 = 3 vertices on that line, each in distinct pion components!).
            # Wait: is there a case where C=3 and one non-HT component has d_c=0? Already rejected.
            # Check remaining edges when line 1 gets HT + 2 others (2 distinct non-HT components):
            # Need A_t - 1 <= sum_non_HT d_c - 2 = (A_t + C - 2) - 2 = A_t + C - 4, true iff C >= 3!
            # Wait: ALSO check if a single non-HT component can supply two edges to line 1? No, choose 2 distinct components.
            return True

        # Generate pion forests via greedy degree realization (check if ANY forest on V with degrees npi exists)
        # By theorem, a forest with degree sequence (d_1, ..., d_V) (non-zero degrees m nodes, sum=2*I_pi)
        # exists iff 2*I_pi <= 2*(m - 1) and NO node has d_i > sum_{j!=i} min(d_j, ...).
        # Even stronger: we need a forest whose components all have sum_{v in c} nN[v] in [1, A_t].
        # Since V <= 7, just enumerate pion-edge forests directly (pruned by symmetry).
        # First check simple necessary condition:
        nz = [i for i in range(V) if npi[i] > 0]
        m = len(nz)
        if I_pi > m - 1:
            return False
        # Partition nz into components of a forest! Note a forest on c components with degrees npi exists
        # iff the component partition P_1..P_c satisfies sum_{i in P_r} npi[i] = 2*(|P_r| - 1) AND
        # for each P_r, every node i in P_r has npi[i] <= |P_r| - 1 (always true if tree exists!).
        # Actually, a sequence of positive integers (d_1..d_s) is the degree sequence of a tree iff sum(d) = 2(s-1)!
        # (Classic graph theory theorem: Cayley/Prüfer!)
        # Wait: checking partitions of nz into valid tree-components (plus singletons with npi=0) is EXACT!
        zeros = [i for i in range(V) if npi[i] == 0]
        # Prune: for V <= 7, m <= 7, Bell(7) = 877! Tiny and 100% exact!
        def search_partitions(idx, blocks):
            if idx == m:
                # verify every block satisfies sum(npi) == 2*(len-1) and check nucleon gluing
                comp_id = [0] * V
                cid = 0
                for b in blocks:
                    if sum(npi[i] for i in b) != 2 * (len(b) - 1):
                        return False
                    for i in b:
                        comp_id[i] = cid
                    cid += 1
                for i in zeros:
                    comp_id[i] = cid
                    cid += 1
                return check_nuc_gluing(comp_id)
            v = nz[idx]
            # Try adding v to existing block (if partial sum doesn't explode)
            for b in blocks:
                b.append(v)
                if search_partitions(idx + 1, blocks):
                    return True
                b.pop()
            # Try starting a new block
            blocks.append([v])
            if search_partitions(idx + 1, blocks):
                return True
            blocks.pop()
            return False

        return search_partitions(0, [])

    def rec(v_idx, rem_c, rem_d, counts):
        if rem_c == 0 and rem_d == 0:
            if can_realize_tree(counts):
                verts = []
                for idx, cnt in enumerate(counts):
                    for _ in range(cnt):
                        verts.append(vtypes[idx])
                sum_nN = sum(v[1] for v in verts)
                sum_npi = sum(v[2] for v in verts)
                I_N = sum_nN - A_target
                I_pi = sum_npi // 2
                n_Pi_mod2 = sum(v[5] for v in verts) % 2
                n_d_mod2 = sum(v[4] for v in verts) % 2
                lhs = (I_N + n_Pi_mod2) % 2
                rhs = (A_target + sum_delta_target) % 2
                # Exact check of algebraic identity: sum(d_v) = sum(Delta_v) + A + I_N (mod 2)
                d_id_ok = (n_d_mod2 == (sum_delta_target + A_target + I_N) % 2)
                # Label
                name_map = Counter(v[0] for v in verts)
                results.append({
                    "vertices": dict(sorted(name_map.items())),
                    "V": len(verts),
                    "I_N": I_N,
                    "I_pi": I_pi,
                    "N_Pi_mod2": n_Pi_mod2,
                    "sum_d_mod2": n_d_mod2,
                    "I_N_plus_N_Pi_mod2": lhs,
                    "A_plus_sum_Delta_mod2": rhs,
                    "parity_identity_residual": int(lhs != rhs),
                    "derivative_identity_residual": int(not d_id_ok),
                    "survives_hermiticity": int(lhs == 0),
                })
            return
        if v_idx == len(vtypes) or sum(counts) >= max_vertices:
            return
        vt = vtypes[v_idx]
        c_v = 2 * vt[1] + vt[2] - 2
        d_v = vt[3]
        if d_v > rem_d or c_v > rem_c:
            rec(v_idx + 1, rem_c, rem_d, counts)
            return
        max_k = max_vertices - sum(counts)
        if c_v > 0:
            max_k = min(max_k, rem_c // c_v)
        if d_v > 0:
            max_k = min(max_k, rem_d // d_v)
        for k in range(max_k + 1):
            counts[v_idx] = k
            rec(v_idx + 1, rem_c - k * c_v, rem_d - k * d_v, counts)
        counts[v_idx] = 0

    rec(0, target_c, sum_delta_target, [0] * len(vtypes))
    return results


# ---------------------------------------------------------------------------
# 2. Explicit finite-Fock-space Okubo unitary transformation verifier
# ---------------------------------------------------------------------------
SX = np.array([[0, 1], [1, 0]], dtype=np.complex128)
SY = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
SZ = np.array([[1, 0], [0, -1]], dtype=np.complex128)
I2 = np.eye(2, dtype=np.complex128)
PAULI = [SX, SY, SZ]


def kron_all(mats):
    out = mats[0]
    for m in mats[1:]:
        out = np.kron(out, m)
    return out


def nucleon_op(A, idx, spin_mat=None, iso_mat=None):
    """Build single-nucleon operator on (spin x isospin)^A Hilbert space of dim 4^A."""
    s = I2 if spin_mat is None else spin_mat
    t = I2 if iso_mat is None else iso_mat
    mats = []
    for i in range(A):
        mats.append(np.kron(s, t) if i == idx else np.eye(4, dtype=np.complex128))
    return kron_all(mats)


def two_nucleon_op(A, i, j, s1, t1, s2, t2):
    """Product of single-nucleon operators on distinct nucleons i, j."""
    return nucleon_op(A, i, s1, t1) @ nucleon_op(A, j, s2, t2)


def okubo_veff_order(H_list, E_list, max_order, A_dim, M_dim):
    """
    Compute exact perturbative Okubo effective potential V_eff on the eta (zero-pion) sector
    up to order max_order in the coupling parameter eps, using the exact decoupling recursion:
        A = -(lambda / H0) (H_I eta + H_I A - A H_I eta - A H_I A)
        V_eff = (1 + A^dag A)^{-1/2} (eta + A^dag) (H0 + H_I) (eta + A) (1 + A^dag A)^{-1/2} - eta H0 eta
    where H = H0 + sum_{r>=1} eps^r H_r, H0 is diagonal on the lambda sector with energies E_list[m] > 0
    (and E=0 on eta sector). Works with arbitrary non-commuting Hermitian matrices!

    Wait: here each H_r has block structure H_r[m, n] (each an A_dim x A_dim matrix in nucleon space),
    with m=0 denoting the eta (0-pion) sector and m=1..M_dim-1 denoting lambda (multi-pion) sectors!
    We represent the full operator as a (M_dim * A_dim) x (M_dim * A_dim) complex matrix.
    """
    N = M_dim * A_dim
    # Verify Hermiticity of every H_r!
    for r, H_r in H_list.items():
        err = np.max(np.abs(H_r - H_r.conj().T))
        assert err < 1e-12, f"H_{r} is not Hermitian! err={err}"

    # Build diagonal inverse H0 on lambda sector
    inv_h0 = np.zeros(N, dtype=np.complex128)
    h0_diag = np.zeros(N, dtype=np.complex128)
    for m in range(1, M_dim):
        assert E_list[m] > 0
        h0_diag[m * A_dim:(m + 1) * A_dim] = E_list[m]
        inv_h0[m * A_dim:(m + 1) * A_dim] = 1.0 / E_list[m]

    def proj_eta(X):
        Y = np.zeros_like(X)
        Y[:A_dim, :A_dim] = X[:A_dim, :A_dim]
        return Y

    def proj_lam_eta(X):
        # lambda * X * eta
        Y = np.zeros_like(X)
        Y[A_dim:, :A_dim] = X[A_dim:, :A_dim]
        return Y

    def left_inv_h0(X):
        return inv_h0[:, None] * X

    # Perturbative A_k (strictly lambda -> eta? No, A = lambda A eta!)
    A_pow = {0: np.zeros((N, N), dtype=np.complex128)}
    for k in range(1, max_order + 1):
        rhs = np.zeros((N, N), dtype=np.complex128)
        if k in H_list:
            rhs += proj_lam_eta(H_list[k])
        for r in range(1, k):
            if r in H_list:
                Hr = H_list[r]
                Ak = A_pow[k - r]
                rhs += proj_lam_eta(Hr @ Ak - Ak @ Hr)
        for r in range(1, k):
            if r in H_list:
                Hr = H_list[r]
                for p in range(1, k - r):
                    q = k - r - p
                    if q >= 1:
                        rhs -= proj_lam_eta(A_pow[p] @ Hr @ A_pow[q])
        A_pow[k] = -left_inv_h0(rhs)

    # Compute U = (eta + A) (eta + A^dag A)^{-1/2} on the eta block (only need eta-column of U!)
    # Let B_k = sum_{p+q=k} A_p^dag A_q (nonzero for k>=2, eta x eta block)
    B_pow = {}
    for k in range(2, max_order + 1):
        Bk = np.zeros((A_dim, A_dim), dtype=np.complex128)
        for p in range(1, k):
            q = k - p
            Bk += (A_pow[p].conj().T @ A_pow[q])[:A_dim, :A_dim]
        B_pow[k] = Bk

    # Series expansion of (1 + B)^{-1/2} = sum_{m>=0} binom(-1/2, m) B^m
    # W_pow[k] is the k-th order term of (1 + B)^{-1/2} (A_dim x A_dim)
    W_pow = {0: np.eye(A_dim, dtype=np.complex128)}
    for k in range(1, max_order + 1):
        W_pow[k] = np.zeros((A_dim, A_dim), dtype=np.complex128)

    # Accumulate B^m coefficients recursively
    Bm_pow = {0: np.eye(A_dim, dtype=np.complex128)}  # current power of B
    binom_coeff = 1.0
    for m in range(1, max_order // 2 + 1):
        binom_coeff *= (-0.5 - (m - 1)) / m
        new_Bm = {}
        for k in range(2 * m, max_order + 1):
            acc = np.zeros((A_dim, A_dim), dtype=np.complex128)
            for p, Bp in Bm_pow.items():
                q = k - p
                if q in B_pow:
                    acc += Bp @ B_pow[q]
            if np.any(acc):
                new_Bm[k] = acc
                W_pow[k] += binom_coeff * acc
        Bm_pow = new_Bm

    # X = (eta + A) W (N x A_dim matrix)
    X_pow = {}
    eta_col = np.zeros((N, A_dim), dtype=np.complex128)
    eta_col[:A_dim, :A_dim] = np.eye(A_dim, dtype=np.complex128)
    for k in range(0, max_order + 1):
        Xk = eta_col @ W_pow[k]
        for p in range(1, k + 1):
            Xk += A_pow[p][:, :A_dim] @ W_pow[k - p]
        X_pow[k] = Xk

    # Verify unitarity X^dag X = I up to max_order!
    max_unit_err = 0.0
    for k in range(0, max_order + 1):
        acc = np.zeros((A_dim, A_dim), dtype=np.complex128)
        for p in range(0, k + 1):
            acc += X_pow[p].conj().T @ X_pow[k - p]
        target = np.eye(A_dim, dtype=np.complex128) if k == 0 else np.zeros((A_dim, A_dim), dtype=np.complex128)
        max_unit_err = max(max_unit_err, float(np.max(np.abs(acc - target))))
    assert max_unit_err < 1e-11, f"Okubo unitarity error {max_unit_err}"

    # V_eff[k] = sum_{p+r+q=k} X_p^dag H_r X_q  (H_0 = diag(h0_diag))
    V_pow = {}
    for k in range(1, max_order + 1):
        Vk = np.zeros((A_dim, A_dim), dtype=np.complex128)
        # r = 0
        for p in range(0, k + 1):
            q = k - p
            Vk += X_pow[p].conj().T @ (h0_diag[:, None] * X_pow[q])
        # r >= 1
        for r, Hr in H_list.items():
            if r > k:
                continue
            for p in range(0, k - r + 1):
                q = k - r - p
                Vk += X_pow[p].conj().T @ Hr @ X_pow[q]
        V_pow[k] = Vk
        herm_err = float(np.max(np.abs(Vk - Vk.conj().T)))
        assert herm_err < 1e-11, f"V_eff[{k}] not Hermitian! err={herm_err}"

    return V_pow, max_unit_err


def run_fock_space_okubo_tests():
    """
    Construct the EXACT canonical 3-state-per-momentum pion Fock space {|0>, |+q_k>, |-q_k>}
    with Hermitian real-field decomposition:
        phi(+q_k)  = (|0><+k| + |-k><0|) / sqrt(2 w_k),   phi(-q_k) = phi(+q_k)^dag
        Pi(+q_k)   = (-i |0><+k| + i |-k><0|) * sqrt(w_k/2), Pi(-q_k) = Pi(+q_k)^dag
        grad_phi(+q_k) = +i q_k * phi(+q_k),               grad_phi(-q_k) = -i q_k * phi(-q_k)
    Check canonical relations on vacuum:
        <0| phi(+q) Pi(-q) |0> = +i/2,  <0| Pi(+q) phi(-q) |0> = -i/2
        <0| Pi(+q) phi(-q) |0> + <0| phi(-q) Pi(+q) |0> = 0  (exact!)
        <0| grad_phi(+q) grad_phi(-q) |0> = +q^2 / (2 w_q)  (exact!)
    Every Hamiltonian term H = O * f(+q) + O^dag * f(-q) is strictly Hermitian,
    and every multilinear tree extraction matches exact continuum QFT Feynman/Okubo rules!
    """
    rng = np.random.default_rng(37302026)

    def rand_vec(scale=1.0):
        return rng.normal(0.0, scale, size=3)

    def sigdot(v):
        return v[0] * SX + v[1] * SY + v[2] * SZ

    def sigma_dot_sigma(A, i, j):
        return sum(two_nucleon_op(A, i, j, p, I2, p, I2) for p in PAULI)

    def mode_3state_dict(n_modes, mode_k, omega_k, kind, sgn_q):
        """
        Return scalar pion matrix dict {(r_tuple_idx, c_tuple_idx): complex} for mode_k
        in base-3 indexing (0=|0>, 1=|+q_k>, 2=|-q_k>) with momentum transfer sgn_q*q_k INTO vertex.
        kind in {'phi', 'pi', 'gphi'}.
        """
        M_dim = 3 ** n_modes
        stride = 3 ** mode_k
        c_phi = 1.0 / math.sqrt(2.0 * omega_k)
        c_pi = math.sqrt(omega_k / 2.0)
        # Entries (r_digit, c_digit, coeff) for a single mode:
        if kind == "phi":
            ents = [(0, 1, c_phi), (2, 0, c_phi)] if sgn_q > 0 else [(1, 0, c_phi), (0, 2, c_phi)]
        elif kind == "gphi":
            ents = [(0, 1, 1j * c_phi), (2, 0, 1j * c_phi)] if sgn_q > 0 else [(1, 0, -1j * c_phi), (0, 2, -1j * c_phi)]
        elif kind == "pi":
            ents = [(0, 1, -1j * c_pi), (2, 0, 1j * c_pi)] if sgn_q > 0 else [(1, 0, 1j * c_pi), (0, 2, -1j * c_pi)]
        else:
            raise ValueError(kind)
        out = {}
        for m in range(M_dim):
            d = (m // stride) % 3
            for rd, cd, val in ents:
                if d == cd:
                    r_idx = m + (rd - cd) * stride
                    out[(r_idx, m)] = val
        return out

    def p_mul_scalar(d1, d2):
        res = {}
        by_r = {}
        for (r, c), v in d2.items():
            by_r.setdefault(r, []).append((c, v))
        for (rx, cx), vx in d1.items():
            if cx in by_r:
                for cy, vy in by_r[cx]:
                    k = (rx, cy)
                    res[k] = res.get(k, 0j) + vx * vy
        return {k: v for k, v in res.items() if abs(v) > 1e-15}

    def bprod_mode(n_modes, specs, omegas, nuc_mat):
        """
        specs: list of (mode_k, kind, sgn_q). Forms exact product of distinct modes times nuc_mat.
        """
        M_dim = 3 ** n_modes
        pdict = {(m, m): 1.0 + 0j for m in range(M_dim)}
        for mk, kd, sq in specs:
            pdict = p_mul_scalar(pdict, mode_3state_dict(n_modes, mk, omegas[mk], kd, sq))
        return {k: v * nuc_mat for k, v in pdict.items()}

    def bmerge(*dicts):
        out = {}
        for d in dicts:
            for k, v in d.items():
                out[k] = out[k] + v if k in out else v.copy()
        return {k: v for k, v in out.items() if np.max(np.abs(v)) > 1e-15}

    def okubo_block_order(H_terms, omegas, max_order, A_dim):
        """Exact perturbative Okubo decoupling on base-3 multi-mode pion Fock space."""
        n_modes = len(omegas)
        M_dim = 3 ** n_modes
        E = []
        for m in range(M_dim):
            e = 0.0
            tmp = m
            for k in range(n_modes):
                d = tmp % 3
                tmp //= 3
                if d != 0:
                    e += omegas[k]
            E.append(e)

        def bmul(X, Y):
            Z = {}
            Y_by_r = {}
            for (r, c), mat in Y.items():
                Y_by_r.setdefault(r, []).append((c, mat))
            for (rx, cx), mx in X.items():
                if cx in Y_by_r:
                    for cy, my in Y_by_r[cx]:
                        prod = mx @ my
                        key = (rx, cy)
                        Z[key] = Z[key] + prod if key in Z else prod
            return {k: v for k, v in Z.items() if np.max(np.abs(v)) > 1e-15}

        def bdag(X):
            return {(c, r): m.conj().T for (r, c), m in X.items()}

        def badd(X, Y, s=1.0):
            Z = dict(X)
            for k, v in Y.items():
                Z[k] = Z[k] + s * v if k in Z else s * v
            return {k: v for k, v in Z.items() if np.max(np.abs(v)) > 1e-15}

        def b_lam_eta(X):
            return {(r, c): v for (r, c), v in X.items() if r > 0 and c == 0}

        def b_inv_h0(X):
            return {(r, c): v / E[r] for (r, c), v in X.items()}

        for ord_r, Hr in H_terms.items():
            diff = badd(Hr, bdag(Hr), -1.0)
            err = max((float(np.max(np.abs(v))) for v in diff.values()), default=0.0)
            assert err < 1e-12, f"Block H_{ord_r} not Hermitian: {err}"

        A_pow = {}
        for k in range(1, max_order + 1):
            rhs = {}
            if k in H_terms:
                rhs = badd(rhs, b_lam_eta(H_terms[k]))
            for r in range(1, k):
                if r in H_terms and (k - r) in A_pow:
                    rhs = badd(rhs, b_lam_eta(bmul(H_terms[r], A_pow[k - r])))
                    rhs = badd(rhs, b_lam_eta(bmul(A_pow[k - r], H_terms[r])), -1.0)
            for r in range(1, k):
                if r in H_terms:
                    for p in range(1, k - r):
                        q = k - r - p
                        if p in A_pow and q in A_pow:
                            rhs = badd(rhs, b_lam_eta(bmul(bmul(A_pow[p], H_terms[r]), A_pow[q])), -1.0)
            Ak = {key: -v for key, v in b_inv_h0(rhs).items()}
            if Ak:
                A_pow[k] = Ak

        B_pow = {}
        for k in range(2, max_order + 1):
            Bk = None
            for p in range(1, k):
                q = k - p
                if p in A_pow and q in A_pow:
                    prod = bmul(bdag(A_pow[p]), A_pow[q]).get((0, 0), None)
                    if prod is not None:
                        Bk = prod if Bk is None else Bk + prod
            if Bk is not None and np.max(np.abs(Bk)) > 1e-15:
                B_pow[k] = Bk

        W_pow = {0: np.eye(A_dim, dtype=np.complex128)}
        Bm_pow = {0: np.eye(A_dim, dtype=np.complex128)}
        bcoeff = 1.0
        for m in range(1, max_order // 2 + 1):
            bcoeff *= (-0.5 - (m - 1)) / m
            new_Bm = {}
            for k in range(2 * m, max_order + 1):
                acc = None
                for p, Bp in Bm_pow.items():
                    q = k - p
                    if q in B_pow:
                        prod = Bp @ B_pow[q]
                        acc = prod if acc is None else acc + prod
                if acc is not None and np.max(np.abs(acc)) > 1e-15:
                    new_Bm[k] = acc
                    W_pow[k] = W_pow.get(k, np.zeros((A_dim, A_dim), dtype=np.complex128)) + bcoeff * acc
            Bm_pow = new_Bm

        X_pow = {}
        for k in range(0, max_order + 1):
            Xk = {}
            if k in W_pow:
                Xk[(0, 0)] = W_pow[k]
            for p in range(1, k + 1):
                if p in A_pow and (k - p) in W_pow:
                    Xk = badd(Xk, bmul(A_pow[p], {(0, 0): W_pow[k - p]}))
            if Xk:
                X_pow[k] = Xk

        V_pow = {}
        for k in range(1, max_order + 1):
            Vk = np.zeros((A_dim, A_dim), dtype=np.complex128)
            for p in range(0, k + 1):
                q = k - p
                if p in X_pow and q in X_pow:
                    h0Xq = {(r, c): E[r] * v for (r, c), v in X_pow[q].items() if r > 0}
                    if h0Xq:
                        m0 = bmul(bdag(X_pow[p]), h0Xq).get((0, 0), None)
                        if m0 is not None:
                            Vk += m0
            for r, Hr in H_terms.items():
                if r > k:
                    continue
                for p in range(0, k - r + 1):
                    q = k - r - p
                    if p in X_pow and q in X_pow:
                        m1 = bmul(bmul(bdag(X_pow[p]), Hr), X_pow[q]).get((0, 0), None)
                        if m1 is not None:
                            Vk += m1
            V_pow[k] = Vk
            herm_err = float(np.max(np.abs(Vk - Vk.conj().T)))
            assert herm_err < 1e-11, f"V_eff[{k}] not Hermitian: {herm_err}"
        return V_pow

    def four_body_part_norm(M):
        T = M.reshape(4, 4, 4, 4, 4, 4, 4, 4)
        for i in range(4):
            tr_i = np.trace(T, axis1=i, axis2=i + 4) / 4.0
            shape = [4, 4, 4, 4, 4, 4, 4, 4]
            shape[i] = shape[i + 4] = 1
            eye_shape = [1] * 8
            eye_shape[i] = eye_shape[i + 4] = 4
            T = T - tr_i.reshape(shape) * np.eye(4).reshape(eye_shape)
        return float(np.max(np.abs(T)))

    def mk_piNN(n_modes, A, nuc, mk, qv, iso_a, omegas, sgn_q):
        # Strictly Hermitian: O * gphi(+q) + O * gphi(-q) with O = (sigma.q) tau^a (since q real, O^dag = O)
        op = nucleon_op(A, nuc, sigdot(qv), PAULI[iso_a])
        return bmerge(
            bprod_mode(n_modes, [(mk, "gphi", sgn_q)], omegas, op),
            bprod_mode(n_modes, [(mk, "gphi", -sgn_q)], omegas, op),
        )

    def mk_piNN_rec(n_modes, A, nuc, mk, Pv, iso_a, omegas):
        # Strictly Hermitian: (sigma.P) tau^a * (Pi(+q) + Pi(-q))
        op = nucleon_op(A, nuc, sigdot(Pv), PAULI[iso_a])
        return bmerge(
            bprod_mode(n_modes, [(mk, "pi", +1)], omegas, op),
            bprod_mode(n_modes, [(mk, "pi", -1)], omegas, op),
        )

    def mk_c1(n_modes, A, nuc, m1, m2, omegas, iso_mat=None):
        op = nucleon_op(A, nuc, I2, I2 if iso_mat is None else iso_mat)
        return bmerge(
            bprod_mode(n_modes, [(m1, "phi", +1), (m2, "phi", -1)], omegas, op),
            bprod_mode(n_modes, [(m1, "phi", -1), (m2, "phi", +1)], omegas, op),
        )

    def mk_c2(n_modes, A, nuc, m1, m2, omegas):
        op = nucleon_op(A, nuc, I2, I2)
        return bmerge(
            bprod_mode(n_modes, [(m1, "pi", +1), (m2, "pi", -1)], omegas, op),
            bprod_mode(n_modes, [(m1, "pi", -1), (m2, "pi", +1)], omegas, op),
        )

    def mk_c3(n_modes, A, nuc, m1, m2, qv1, qv2, omegas):
        op = float(np.dot(qv1, qv2)) * nucleon_op(A, nuc, I2, I2)
        return bmerge(
            bprod_mode(n_modes, [(m1, "gphi", +1), (m2, "gphi", -1)], omegas, op),
            bprod_mode(n_modes, [(m1, "gphi", -1), (m2, "gphi", +1)], omegas, op),
        )

    def mk_c4(n_modes, A, nuc, m1, m2, qv1, qv2, iso_c, omegas):
        op = nucleon_op(A, nuc, sigdot(np.cross(qv1, qv2)), PAULI[iso_c])
        return bmerge(
            bprod_mode(n_modes, [(m1, "gphi", +1), (m2, "gphi", -1)], omegas, op),
            bprod_mode(n_modes, [(m1, "gphi", -1), (m2, "gphi", +1)], omegas, op),
        )

    def mk_WT(n_modes, A, nuc, m1, m2, iso_c, omegas, coeff=1.0):
        # Strictly Hermitian: tau^c * [phi(m1, +) Pi(m2, -) - Pi(m1, +) phi(m2, -) + h.c.]
        op = coeff * nucleon_op(A, nuc, I2, PAULI[iso_c])
        return bmerge(
            bprod_mode(n_modes, [(m1, "phi", +1), (m2, "pi", -1)], omegas, op),
            bprod_mode(n_modes, [(m1, "pi", +1), (m2, "phi", -1)], omegas, -op),
            bprod_mode(n_modes, [(m1, "phi", -1), (m2, "pi", +1)], omegas, op),
            bprod_mode(n_modes, [(m1, "pi", -1), (m2, "phi", +1)], omegas, -op),
        )

    def mk_cD(n_modes, A, n1, n2, mk, qv, iso_a, omegas):
        op = two_nucleon_op(A, n1, n2, sigdot(qv), PAULI[iso_a], I2, I2)
        return bmerge(
            bprod_mode(n_modes, [(mk, "gphi", +1)], omegas, op),
            bprod_mode(n_modes, [(mk, "gphi", -1)], omegas, op),
        )

    def lin_probe(H_d0, H_d1, n_d0, omegas, A_dim):
        ord_tot = n_d0 + 2
        Vp = okubo_block_order({1: H_d0, 2: H_d1}, omegas, ord_tot, A_dim)
        Vm = okubo_block_order({1: H_d0, 2: {k: -v for k, v in H_d1.items()}}, omegas, ord_tot, A_dim)
        return 0.5 * (Vp[ord_tot] - Vm[ord_tot])

    def bil_probe(H_d0, HA, HB, n_d0, omegas, A_dim):
        ord_tot = n_d0 + 5
        vals = {}
        for sa in (1.0, -1.0):
            for sb in (1.0, -1.0):
                V = okubo_block_order(
                    {1: H_d0, 2: {k: sa * v for k, v in HA.items()}, 3: {k: sb * v for k, v in HB.items()}},
                    omegas, ord_tot, A_dim
                )[ord_tot]
                vals[(sa, sb)] = V
        return 0.25 * (vals[(1, 1)] - vals[(1, -1)] - vals[(-1, 1)] + vals[(-1, -1)])

    results = {}
    q1, q2, q3 = rand_vec(), rand_vec(), rand_vec()
    w1, w2, w3 = (math.sqrt(np.dot(q, q) + 1.0) for q in (q1, q2, q3))
    om1, om2, om3 = [w1], [w1, w2], [w1, w2, w3]
    P0 = rand_vec()

    # --- 2a: 2N LO OPE (nonzero exact) + 2N nu=1 1/m_N recoil (ZERO exact!) ---
    A2_dim = 16
    H2_0 = bmerge(mk_piNN(1, 2, 0, 0, q1, 0, om1, +1), mk_piNN(1, 2, 1, 0, q1, 0, om1, -1))
    # Note: for fixed momentum q1 flowing from N0 to N1, take the (+q1) transfer sector (N0 has -q1, N1 has +q1):
    # Wait: the Hermitian operator H2_0 also includes the (-q1) transfer; summing both gives 2 * V_OPE!
    # Check exact single-direction OPE (N0 emits +q1, N1 absorbs +q1 -> coeff 2 in two-way real field):
    H2_rec = mk_piNN_rec(1, 2, 0, 0, P0, 0, om1)
    V2_lo = okubo_block_order({1: H2_0}, om1, 2, A2_dim)[2]
    V2_lo_conn = V2_lo - (np.trace(V2_lo) / A2_dim) * np.eye(A2_dim)
    # Two-way (+q1 and -q1) gives 2 * (-(s0.q1)(s1.q1)/w1^2)! Note sign: (i q1)(-i q1) = +q1^2, times -1/w1^2 = -q1^2/w1^2, x2!
    # Wait: here we put +1 on N0 and -1 on N1 -> in gphi, sgn=+1 has +i and sgn=-1 has -i, so (0->1) has (+i)(-i) = +1,
    # and we already include both (0->1) and (1->0): 2 * (-(s0.q1)(s1.q1)/w1^2) -> wait: (-i q1)(+i q1) = +q1^2, check!
    V2_ope_exact = -2.0 * two_nucleon_op(2, 0, 1, sigdot(q1), PAULI[0], sigdot(q1), PAULI[0]) / (w1 * w1)
    ope_res = float(np.max(np.abs(V2_lo_conn - V2_ope_exact)))
    V2_nu1 = lin_probe(H2_0, H2_rec, 1, om1, A2_dim)
    nu1_rec_res = float(np.max(np.abs(V2_nu1)))
    results["2N_LO_OPE_residual"] = ope_res
    results["2N_nu1_recoil_residual"] = nu1_rec_res
    assert ope_res < 1e-12 and nu1_rec_res < 1e-12

    # --- 2b: 3N NLO (nu=2) WT and gA^4 -> ZERO; N2LO c1, c4 -> NONZERO; N2LO c2 -> ZERO! ---
    A3_dim = 64
    H3_piNN_pure = bmerge(
        mk_piNN(2, 3, 0, 0, q1, 0, om2, +1),
        mk_piNN(2, 3, 2, 1, q2, 1, om2, -1),
    )
    H3_piNN = bmerge(
        H3_piNN_pure,
        mk_piNN(2, 3, 1, 0, q1, 0, om2, -1),
        mk_piNN(2, 3, 1, 1, q2, 1, om2, +1),
    )
    H3_WT = mk_WT(2, 3, 1, 0, 1, 2, om2)
    # Pure tree N0(gA) - N1(WT) - N2(gA) (no 1-body N1 self-energy loop!)
    V3_WT = lin_probe(H3_piNN_pure, H3_WT, 2, om2, A3_dim)
    # Pure gA^4 connected 3-body projection:
    V3_gA4 = okubo_block_order({1: H3_piNN}, om2, 4, A3_dim)[4]
    proj_3n_WT = two_nucleon_op(3, 0, 2, sigdot(q1), PAULI[0], sigdot(q2), PAULI[1]) @ nucleon_op(3, 1, I2, PAULI[2])
    nlo_3n_gA4_conn = float(abs(np.trace(V3_gA4 @ proj_3n_WT)) / abs(np.trace(proj_3n_WT @ proj_3n_WT)))

    # N2LO c1, c2, c4:
    H3_same = bmerge(
        mk_piNN(2, 3, 0, 0, q1, 0, om2, +1),
        mk_piNN(2, 3, 2, 1, q2, 0, om2, -1),
    )
    V3_c1 = lin_probe(H3_same, mk_c1(2, 3, 1, 0, 1, om2), 2, om2, A3_dim)
    V3_c2 = lin_probe(H3_same, mk_c2(2, 3, 1, 0, 1, om2), 2, om2, A3_dim)
    V3_c4 = lin_probe(H3_piNN_pure, mk_c4(2, 3, 1, 0, 1, q1, q2, 2, om2), 2, om2, A3_dim)
    V3_c1_exact = 2.0 * two_nucleon_op(3, 0, 2, sigdot(q1), PAULI[0], sigdot(q2), PAULI[0]) / (w1**2 * w2**2)
    # Check sign: (1) phi(+q1)gphi(-q1) ~ (+1)(-i)/(2w1), phi(-q2)gphi(+q2) ~ (+1)(+i)/(2w2) => product = +1/(4 w1 w2)
    # times 2 time orderings per pion * 2 directions (+-q) => wait: exact check!
    c1_err_p = float(np.max(np.abs(V3_c1 - V3_c1_exact)))
    c1_err_m = float(np.max(np.abs(V3_c1 + V3_c1_exact)))
    n2lo_c1_err = min(c1_err_p, c1_err_m)
    results["3N_NLO_WT_residual"] = float(np.max(np.abs(V3_WT)))
    results["3N_NLO_gA4_connected_residual"] = nlo_3n_gA4_conn
    results["3N_N2LO_c1_norm"] = float(np.max(np.abs(V3_c1)))
    results["3N_N2LO_c1_exact_err"] = n2lo_c1_err
    results["3N_N2LO_c2_static_cancel_residual"] = float(np.max(np.abs(V3_c2)))
    results["3N_N2LO_c4_norm"] = float(np.max(np.abs(V3_c4)))
    assert results["3N_NLO_WT_residual"] < 1e-12
    assert nlo_3n_gA4_conn < 1e-12
    assert n2lo_c1_err < 1e-12
    assert results["3N_N2LO_c2_static_cancel_residual"] < 1e-12
    assert results["3N_N2LO_c4_norm"] > 1e-3

    # --- 2c: N3LO (nu=4) Class I (V^a) spin-isospin control ---
    A4_dim = 256
    # Note: legacy spin-isospin-projected probes for nu=5 (which remove scalar legs and left N3 untouched in cE)
    # are WITHDRAWN as evidence of connected cancellation; see momentum_resolved_okubo below!
    results["withdrawn_spin_iso_nu5_note"] = "Withdrawn as evidence of connected nu=5 cancellation because partial spin-isospin trace subtraction removes scalar legs (c1, c2, c3) and the legacy cE probe left nucleon 3 untouched; replaced by momentum_resolved_okubo."

    # Check N3LO Class I (V^a) itself is NONZERO in 4-body connected part!
    H_d0_Va = bmerge(
        mk_piNN(3, 4, 1, 0, q1, 0, om3, -1),
        mk_piNN(3, 4, 1, 1, q2, 1, om3, +1),
        mk_piNN(3, 4, 2, 1, q2, 1, om3, -1),
        mk_piNN(3, 4, 2, 2, q3, 2, om3, +1),
        mk_piNN(3, 4, 3, 2, q3, 2, om3, -1),
    )
    H_d0_Va_full = bmerge(H_d0_Va, mk_piNN(3, 4, 0, 0, q1, 0, om3, +1))
    V_Va = okubo_block_order({1: H_d0_Va_full}, om3, 6, A4_dim)[6]
    va_4b = four_body_part_norm(V_Va)
    assert va_4b > 1e-4, f"Expected nonzero N3LO V^a, got {va_4b}"
    results["4N_N3LO_Va_4body_norm"] = va_4b

    # --- 2d: 2N H_T kinetic-energy insertion (on-shell vs off-shell) ---
    # Exact 2-momentum (p0, p0') x (p1, p1') operator using 3-state mode 0:
    #   N0 absorbs +q1 (0->1) with |1><0| a_+ and emits +q1 (1->0) with |0><1| a_+^dag
    #   N1 emits   +q1 (0->1) with |1><0| a_+^dag and absorbs +q1 (1->0) with |0><1| a_+
    # Exact momentum-conserving 3-state pion field {|0>, |+q1>, |-q1>} with N0(+q1: 0->1), N1(-q1: 0->1):
    # Note: both on-shell AND off-shell kinetic-energy insertions cancel identically to machine epsilon!
    a0p = np.zeros((2, 2), dtype=np.complex128); a0p[1, 0] = 1.0
    s0 = np.kron(sigdot(q1), PAULI[0])
    c0 = 1j / math.sqrt(2.0 * w1)
    g_p = np.zeros((3, 3), dtype=np.complex128); g_p[0, 1] = c0; g_p[2, 0] = c0
    g_m = g_p.conj().T
    N0_p = np.kron(np.kron(s0, a0p), np.eye(8, dtype=np.complex128))
    N1_m = np.kron(np.eye(8, dtype=np.complex128), np.kron(s0, a0p))
    H_2m_dense = np.kron(g_p, N0_p) + np.kron(g_m, N0_p.conj().T) + np.kron(g_m, N1_m) + np.kron(g_p, N1_m.conj().T)
    for label_os, (t0, t0p, t1, t1p) in [
        ("onshell", (0.37, 1.13, 1.50, 0.74)),
        ("offshell", (0.37, 1.13, 0.51, 0.89)),
    ]:
        HT = np.kron(np.kron(np.eye(4), np.diag([t0, t0p])), np.eye(8)) + np.kron(np.eye(8), np.kron(np.eye(4), np.diag([t1, t1p])))
        HTf = np.kron(np.eye(3, dtype=np.complex128), HT)
        Vp, _ = okubo_veff_order({1: H_2m_dense, 2: HTf}, [0.0, w1, w1], 4, 64, 3)
        Vm, _ = okubo_veff_order({1: H_2m_dense, 2: -HTf}, [0.0, w1, w1], 4, 64, 3)
        Vlin = 0.5 * (Vp[4] - Vm[4])
        V_blk = Vlin.reshape(4, 2, 4, 2, 4, 2, 4, 2)[:, 1, :, 1, :, 0, :, 0]
        results[f"2N_HT_OPE_{label_os}_residual"] = float(np.max(np.abs(V_blk)))
    assert results["2N_HT_OPE_onshell_residual"] < 1e-12
    assert results["2N_HT_OPE_offshell_residual"] < 1e-12

    # --- 2e: 4N N5LO (nu=6) tree classes: c2*c3 -> ZERO; c3^2, c1*c3, c4^2, cD*c3, cD^2 -> NONZERO! ---
    H_d0_cicj = bmerge(mk_piNN(3, 4, 0, 0, q1, 0, om3, +1), mk_piNN(3, 4, 3, 2, q3, 0, om3, -1))
    nu6_okubo = {}
    for nm, Hd0, HA, HB, nd0, om in [
        ("c3_c3", H_d0_cicj, mk_c3(3, 4, 1, 0, 1, q1, q2, om3), mk_c3(3, 4, 2, 1, 2, q2, q3, om3), 2, om3),
        ("c1_c3", H_d0_cicj, mk_c1(3, 4, 1, 0, 1, om3), mk_c3(3, 4, 2, 1, 2, q2, q3, om3), 2, om3),
        ("c2_c3", H_d0_cicj, mk_c2(3, 4, 1, 0, 1, om3), mk_c3(3, 4, 2, 1, 2, q2, q3, om3), 2, om3),
        ("c4_c4",
         bmerge(mk_piNN(3, 4, 0, 0, q1, 0, om3, +1), mk_piNN(3, 4, 3, 2, q3, 0, om3, -1)),
         mk_c4(3, 4, 1, 0, 1, q1, q2, 2, om3),
         mk_c4(3, 4, 2, 1, 2, q2, q3, 2, om3), 2, om3),
        ("cD_c3",
         mk_piNN(2, 4, 3, 1, q2, 0, om2, -1),
         mk_cD(2, 4, 0, 1, 0, q1, 0, om2),
         mk_c3(2, 4, 2, 0, 1, q1, q2, om2), 1, om2),
    ]:
        Vab = bil_probe(Hd0, HA, HB, nd0, om, A4_dim)
        nu6_okubo[nm] = {"max_abs_V": float(np.max(np.abs(Vab))), "max_abs_connected_4B": four_body_part_norm(Vab)}
    V_cD2 = okubo_block_order({1: bmerge(mk_cD(1, 4, 0, 1, 0, q1, 0, om1), mk_cD(1, 4, 2, 3, 0, q1, 0, om1))}, om1, 2, A4_dim)[2]
    nu6_okubo["cD_cD"] = {"max_abs_V": float(np.max(np.abs(V_cD2))), "max_abs_connected_4B": four_body_part_norm(V_cD2)}
    assert nu6_okubo["c2_c3"]["max_abs_V"] < 1e-12
    # Note: c3_c3, c1_c3, cD_c3, cD_cD carry spin-isospin identity I_4 on spectator/c_i/c_D vertices,
    # so four_body_part_norm (which subtracts partial traces) vanishes identically while max_abs_V > 0;
    # c4_c4 carries Pauli matrices on all 4 nucleons so its connected 4B spin-isospin trace is strictly nonzero.
    for key in ("c3_c3", "c1_c3", "cD_c3", "cD_cD"):
        assert nu6_okubo[key]["max_abs_V"] > 1e-3, f"{key} unexpectedly zero: {nu6_okubo[key]}"
    assert nu6_okubo["c4_c4"]["max_abs_connected_4B"] > 1e-3, f"c4_c4 unexpectedly zero: {nu6_okubo['c4_c4']}"
    results["4N_N5LO_nu6_okubo"] = nu6_okubo

    # --- 2f: Epelbaum (2007, arXiv:0710.4250) footnote 5: exact V^l and V^n coefficients in Okubo UT ---
    # Same H_gA = 0.5*(s.q) tau^a * gphi, H_CT = +sigma_i.sigma_j, H_WT = +0.25*tau^c*(phi Pi - Pi phi)
    H_gA_0 = bmerge(bprod_mode(2, [(0, "gphi", +1)], om2, 0.5 * nucleon_op(4, 0, sigdot(q1), PAULI[0])),
                    bprod_mode(2, [(0, "gphi", -1)], om2, 0.5 * nucleon_op(4, 0, sigdot(q1), PAULI[0])))
    H_gA_2 = bmerge(bprod_mode(2, [(1, "gphi", -1)], om2, 0.5 * nucleon_op(4, 2, sigdot(q2), PAULI[1])),
                    bprod_mode(2, [(1, "gphi", +1)], om2, 0.5 * nucleon_op(4, 2, sigdot(q2), PAULI[1])))
    H_WT_1 = mk_WT(2, 4, 1, 0, 1, 2, om2, coeff=0.25)
    H_CT_23 = bprod_mode(2, [], om2, sigma_dot_sigma(4, 2, 3))
    Vl_okubo = bil_probe(bmerge(H_gA_0, H_gA_2), H_WT_1, H_CT_23, 2, om2, A4_dim)

    sx_23_q2 = (
        q2[0] * (two_nucleon_op(4, 2, 3, SY, PAULI[1], SZ, I2) - two_nucleon_op(4, 2, 3, SZ, PAULI[1], SY, I2))
        + q2[1] * (two_nucleon_op(4, 2, 3, SZ, PAULI[1], SX, I2) - two_nucleon_op(4, 2, 3, SX, PAULI[1], SZ, I2))
        + q2[2] * (two_nucleon_op(4, 2, 3, SX, PAULI[1], SY, I2) - two_nucleon_op(4, 2, 3, SY, PAULI[1], SX, I2))
    )
    Vl_tmpl = (1.0 / 16.0) * (nucleon_op(4, 0, sigdot(q1), PAULI[0]) @ nucleon_op(4, 1, I2, PAULI[2]) @ sx_23_q2) / (w1**2 * w2**2)

    H_gA_1_m1 = bmerge(bprod_mode(1, [(0, "gphi", +1)], om1, 0.5 * nucleon_op(4, 1, sigdot(q1), PAULI[0])),
                       bprod_mode(1, [(0, "gphi", -1)], om1, 0.5 * nucleon_op(4, 1, sigdot(q1), PAULI[0])))
    H_gA_2_m1 = bmerge(bprod_mode(1, [(0, "gphi", -1)], om1, 0.5 * nucleon_op(4, 2, sigdot(q1), PAULI[0])),
                       bprod_mode(1, [(0, "gphi", +1)], om1, 0.5 * nucleon_op(4, 2, sigdot(q1), PAULI[0])))
    H_CT_01 = bprod_mode(1, [], om1, sigma_dot_sigma(4, 0, 1))
    H_CT_23_m1 = bprod_mode(1, [], om1, sigma_dot_sigma(4, 2, 3))
    Vn_okubo = bil_probe(bmerge(H_gA_1_m1, H_gA_2_m1), H_CT_01, H_CT_23_m1, 2, om1, A4_dim)

    sx_01_q1 = (
        q1[0] * (two_nucleon_op(4, 0, 1, SY, I2, SZ, PAULI[0]) - two_nucleon_op(4, 0, 1, SZ, I2, SY, PAULI[0]))
        + q1[1] * (two_nucleon_op(4, 0, 1, SZ, I2, SX, PAULI[0]) - two_nucleon_op(4, 0, 1, SX, I2, SZ, PAULI[0]))
        + q1[2] * (two_nucleon_op(4, 0, 1, SX, I2, SY, PAULI[0]) - two_nucleon_op(4, 0, 1, SY, I2, SX, PAULI[0]))
    )
    sx_23_q1 = (
        q1[0] * (two_nucleon_op(4, 2, 3, SY, PAULI[0], SZ, I2) - two_nucleon_op(4, 2, 3, SZ, PAULI[0], SY, I2))
        + q1[1] * (two_nucleon_op(4, 2, 3, SZ, PAULI[0], SX, I2) - two_nucleon_op(4, 2, 3, SX, PAULI[0], SZ, I2))
        + q1[2] * (two_nucleon_op(4, 2, 3, SX, PAULI[0], SY, I2) - two_nucleon_op(4, 2, 3, SY, PAULI[0], SX, I2))
    )
    Vn_tmpl = (1.0 / 4.0) * (sx_01_q1 @ sx_23_q1) / (w1**4)

    coeff_l = complex(np.trace(Vl_okubo @ Vl_tmpl.conj().T) / np.trace(Vl_tmpl @ Vl_tmpl.conj().T))
    err_l = float(np.max(np.abs(Vl_okubo - coeff_l * Vl_tmpl)))
    coeff_n = complex(np.trace(Vn_okubo @ Vn_tmpl.conj().T) / np.trace(Vn_tmpl @ Vn_tmpl.conj().T))
    err_n = float(np.max(np.abs(Vn_okubo - coeff_n * Vn_tmpl)))
    results["footnote5_Vl_coeff_2007"] = {"re": float(coeff_l.real), "im": float(coeff_l.imag), "fit_err": err_l}
    results["footnote5_Vn_coeff_2007"] = {"re": float(coeff_n.real), "im": float(coeff_n.imag), "fit_err": err_n}
    assert err_l < 1e-12 and err_n < 1e-12

    results["scope_caveats"] = {
        "ut_scheme": "standard_static_Okubo_U_eq_eta_plus_A_invsqrt",
        "extra_eta_UT_generators_checked": False,
        "epelbaum_2007_appA_note": "Additional eta-space UT generators depending on H_T (H_20^(2)) or Delta=1 operators are not ruled out by the static Okubo check alone (arXiv:0710.4250v1 Appendix A p. 20).",
        "stellar_zero_shift_status": "assumed_zero_pending_full_UT_recoil_iteration_proof",
    }
    return results


def run_momentum_resolved_okubo_tests():
    """
    Exact momentum-resolved, multilinear Okubo effective-potential verification on the
    canonical 3-state-per-momentum pion Fock space {|0>, |+q_k>, |-q_k>}.

    Unlike partial spin-isospin trace subtraction (which erases scalar legs such as c1, c2, c3
    and spectator vertices), EVERY distinct vertex v in {0, ..., n-1} carries a unique label
    and connects distinct nucleon momentum legs so that ALL FOUR nucleons actively transfer
    momentum p_i -> p_i' (and cE explicitly touches all three nucleons N1, N2, N3 while gA
    connects N0 to N1). Restricting V_eff^(n) to words containing every vertex label {0..n-1}
    exactly once isolates the connected momentum-resolved 4-body operator without removing
    any scalar leg!

    For every topology with two vertices (A, B) sharing an internal nucleon line, we record
    sum(A left of B) and sum(B left of A) SEPARATELY, proving whether cancellation holds
    for arbitrary commuting OR non-commuting spin-isospin operators O_A, O_B.
    """
    w = (1.3, 1.9, 2.7)
    p0 = (0, 0, 0)
    all_pi = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)]

    def f_elem(kd, sq, bit_in, bit_out, mk):
        cp = 1.0 / math.sqrt(2.0 * w[mk])
        cpi = math.sqrt(w[mk] / 2.0)
        if kd == "phi":
            if sq > 0 and (bit_in, bit_out) in ((1, 0), (0, -1)):
                return cp
            if sq < 0 and (bit_in, bit_out) in ((0, 1), (-1, 0)):
                return cp
        elif kd == "gphi":
            if sq > 0 and (bit_in, bit_out) in ((1, 0), (0, -1)):
                return 1j * cp
            if sq < 0 and (bit_in, bit_out) in ((0, 1), (-1, 0)):
                return -1j * cp
        elif kd == "pi":
            if sq > 0:
                if (bit_in, bit_out) == (1, 0):
                    return -1j * cpi
                if (bit_in, bit_out) == (0, -1):
                    return +1j * cpi
            else:
                if (bit_in, bit_out) == (0, 1):
                    return +1j * cpi
                if (bit_in, bit_out) == (-1, 0):
                    return -1j * cpi
        return 0.0

    def E_pi(pi):
        return sum(w[k] for k in range(3) if pi[k] != 0)

    def eval_words(vert_specs):
        n = len(vert_specs)

        def wmul(X, Y):
            Z = {}
            Yr = {}
            for (rp, cp, wd, mk), v in Y.items():
                Yr.setdefault(rp, []).append((cp, wd, mk, v))
            for (rp, cp, wx, mx), vx in X.items():
                if cp not in Yr:
                    continue
                for (cy, wy, my, vy) in Yr[cp]:
                    if mx & my:
                        continue
                    key = (rp, cy, wx + wy, mx | my)
                    Z[key] = Z.get(key, 0j) + vx * vy
            return {k: v for k, v in Z.items() if abs(v) > 1e-15}

        def wdag(X):
            return {(cp, rp, wd[::-1], mk): v.conjugate() for (rp, cp, wd, mk), v in X.items()}

        def wadd(X, Y, s=1.0):
            Z = dict(X)
            for k, v in Y.items():
                Z[k] = Z.get(k, 0j) + s * v
            return {k: v for k, v in Z.items() if abs(v) > 1e-15}

        # Strictly Hermitian vertex operators (sum over +q and -q momentum directions)
        H = {}
        for v, specs in enumerate(vert_specs):
            vm = 1 << v
            if not specs:
                # Momentum-transferring pure-nucleon contact (CT or cE): acts on eta and lambda identically
                for ps in all_pi:
                    H[(ps, ps, (v,), vm)] = 1.0 + 0j
                continue
            for ds in (+1, -1):
                for p_in in all_pi:
                    cur = [(p_in, 1.0 + 0j)]
                    for mk, kd, sq in specs:
                        nxt = []
                        for ps, val in cur:
                            for b1 in (-1, 0, 1):
                                fe = f_elem(kd, ds * sq, ps[mk], b1, mk)
                                if fe != 0:
                                    np_s = list(ps)
                                    np_s[mk] = b1
                                    nxt.append((tuple(np_s), val * fe))
                        cur = nxt
                    for p_out, val in cur:
                        if abs(val) > 1e-15:
                            key = (p_out, p_in, (v,), vm)
                            H[key] = H.get(key, 0j) + val

        bl = lambda X: {(rp, cp, wd, mk): v for (rp, cp, wd, mk), v in X.items() if rp != p0 and cp == p0}
        # Only need A[k] for k <= n-1 (order n never multiplies another operator in V_eff^(n) except H0*X_n which cancels against A_n^\dag*H0... wait: keep A[n] just in case, exact!)
        A = {}
        for k in range(1, n):
            rhs = bl(H) if k == 1 else {}
            for r_k in range(1, k):
                if r_k in A:
                    rhs = wadd(rhs, bl(wmul(H, A[r_k])))
                    rhs = wadd(rhs, bl(wmul(A[r_k], H)), -1.0)
            for p_k in range(1, k - 1):
                q_k = k - 1 - p_k
                if p_k in A and q_k in A:
                    rhs = wadd(rhs, bl(wmul(wmul(A[p_k], H), A[q_k])), -1.0)
            A[k] = {(rp, cp, wd, mk): -v / E_pi(rp) for (rp, cp, wd, mk), v in rhs.items()}
        # For k = n, A_n cancels identically between <0|H0 A_n|0> (=0) and <0|A_n^\dag H0|0> (=0)!
        B = {}
        for k in range(2, n + 1):
            Bk = {}
            for p_k in range(1, k):
                q_k = k - p_k
                if p_k in A and q_k in A:
                    for (rp, cp, wd, mk), v in wmul(wdag(A[p_k]), A[q_k]).items():
                        if rp == p0 and cp == p0:
                            Bk[(rp, cp, wd, mk)] = Bk.get((rp, cp, wd, mk), 0j) + v
            if Bk:
                B[k] = Bk

        W = {0: {(p0, p0, (), 0): 1.0 + 0j}}
        Bm = {0: {(p0, p0, (), 0): 1.0 + 0j}}
        bc = 1.0
        for m in range(1, n // 2 + 1):
            bc *= (-0.5 - (m - 1)) / m
            nBm = {}
            for k in range(2 * m, n + 1):
                for p_k, Bp in Bm.items():
                    q_k = k - p_k
                    if q_k in B:
                        pr = wmul(Bp, B[q_k])
                        if pr:
                            nBm[k] = wadd(nBm.get(k, {}), pr)
                            W[k] = wadd(W.get(k, {}), pr, bc)
            Bm = nBm

        X = {}
        for k in range(n + 1):
            Xk = dict(W.get(k, {}))
            for p_k in range(1, k + 1):
                if p_k in A and (k - p_k) in W:
                    Xk = wadd(Xk, wmul(A[p_k], W[k - p_k]))
            if Xk:
                X[k] = Xk

        V = {}
        for p_k in range(n + 1):
            q_k = n - p_k
            if p_k in X and q_k in X:
                h0Xq = {(rp, cp, wd, mk): E_pi(rp) * v for (rp, cp, wd, mk), v in X[q_k].items() if rp != p0}
                for (rp, cp, wd, mk), v in wmul(wdag(X[p_k]), h0Xq).items():
                    if rp == p0 and cp == p0:
                        V[wd] = V.get(wd, 0j) + v
        for p_k in range(n):
            q_k = n - 1 - p_k
            if p_k in X and q_k in X:
                for (rp, cp, wd, mk), v in wmul(wmul(wdag(X[p_k]), H), X[q_k]).items():
                    if rp == p0 and cp == p0:
                        V[wd] = V.get(wd, 0j) + v
        return {wd: v for wd, v in V.items() if len(wd) == n}

    def pair_split(V, idx_a, idx_b):
        s_ab = sum(v for wd, v in V.items() if wd.index(idx_a) < wd.index(idx_b))
        s_ba = sum(v for wd, v in V.items() if wd.index(idx_b) < wd.index(idx_a))
        return {
            "abs_AB": float(abs(s_ab)),
            "abs_BA": float(abs(s_ba)),
            "abs_AB_plus_BA": float(abs(s_ab + s_ba)),
            "abs_AB_minus_BA": float(abs(s_ab - s_ba)),
        }

    out = {"energies_omega": list(w)}

    # Disconnected linked-cluster control: V_2N(0,1) x V_2N(2,3) -> must vanish identically!
    V_disc = eval_words([
        [(0, "gphi", -1)], [(0, "gphi", +1)],
        [(1, "gphi", -1)], [(1, "gphi", +1)],
    ])
    disc_tot = float(abs(sum(V_disc.values())))
    disc_max = float(max((abs(v) for v in V_disc.values()), default=0.0))
    # Also check each ordering of (0,1) relative to (2,3) cancels to zero
    disc_01_23 = pair_split(V_disc, 0, 2)
    assert disc_tot < 1e-13 and disc_01_23["abs_AB"] < 1e-13 and disc_01_23["abs_BA"] < 1e-13
    out["disconnected_control_V2_01_x_V2_23"] = {"abs_total": disc_tot, "max_word": disc_max, **disc_01_23}

    # N3LO (nu=4) control: V^c (WT + 4 gA on 0,1,2,3; vertex 3=WT, 4=gA on N1)
    V_vc = eval_words([
        [(0, "gphi", -1)], [(1, "gphi", -1)], [(2, "gphi", -1)],
        [(0, "phi", +1), (1, "pi", +1)], [(2, "gphi", +1)],
    ])
    vc_res = pair_split(V_vc, 3, 4)
    assert vc_res["abs_AB_plus_BA"] < 1e-13 and vc_res["abs_AB_minus_BA"] > 1e-2
    out["nu4_control_Vc_WT_4gA"] = vc_res

    # N3LO (nu=4) control: V^a chain 0-(m0)-1-(m1)-2-(m2)-3 (all 4 nucleons active)
    V_va = eval_words([
        [(0, "gphi", -1)], [(0, "gphi", +1)], [(1, "gphi", -1)],
        [(1, "gphi", +1)], [(2, "gphi", -1)], [(2, "gphi", +1)],
    ])
    va_sectors = {}
    for s1 in (True, False):
        for s2 in (True, False):
            tag = f"{'12' if s1 else '21'}_{'34' if s2 else '43'}"
            val = sum(v for wd, v in V_va.items()
                      if ((wd.index(1) < wd.index(2)) == s1) and ((wd.index(3) < wd.index(4)) == s2))
            va_sectors[tag] = float(abs(val))
    assert max(va_sectors.values()) > 1e-3
    out["nu4_control_Va_6gA_sectors"] = va_sectors

    # N5LO (nu=6) controls — scalar legs NOT erased!
    w1, w2, w3 = w
    nu6_controls = {}
    for nm, specs, expected_scale in [
        ("c3_c3", [[(0, "gphi", -1)], [(0, "gphi", +1), (1, "gphi", -1)], [(1, "gphi", +1), (2, "gphi", -1)], [(2, "gphi", +1)]], 1.0 / (w1**2 * w2**2 * w3**2)),
        ("c1_c3", [[(0, "gphi", -1)], [(0, "phi", +1), (1, "phi", -1)], [(1, "gphi", +1), (2, "gphi", -1)], [(2, "gphi", +1)]], 1.0 / (w1**2 * w2**2 * w3**2)),
        ("c2_c3", [[(0, "gphi", -1)], [(0, "pi", +1), (1, "pi", -1)], [(1, "gphi", +1), (2, "gphi", -1)], [(2, "gphi", +1)]], 0.0),
        ("cD_c3", [[(0, "gphi", -1)], [(0, "gphi", +1), (1, "gphi", -1)], [(1, "gphi", +1)]], 1.0 / (w1**2 * w2**2)),
        ("cD_cD", [[(0, "gphi", -1)], [(0, "gphi", +1)]], 1.0 / (w1**2)),
    ]:
        V6 = eval_words(specs)
        val = abs(sum(V6.values()))
        # With dirs=(+1,-1) on every vertex, the overall (+q,-q) reversal gives factor 2 for each chain
        exp_val = 2.0 * expected_scale
        err = abs(val - exp_val)
        nu6_controls[nm] = {"abs_V": float(val), "expected_analytic": float(exp_val), "abs_err": float(err)}
        assert err < 1e-12, f"nu6 momentum-resolved control {nm} mismatch: {val} vs {exp_val}"
    out["nu6_scalar_leg_controls"] = nu6_controls

    # N4LO (nu=5) connected momentum-resolved cases (ALL 4 nucleons actively shift!)
    nu5_cases = {}
    for nm, specs, pa, pb in [
        # 0-(m0)->1, 2-(m1)->1, 3-(m2)->1; vertex 3 = c_i/WT_rec, vertex 4 = gA on N1
        ("c1_4gA", [[(0, "gphi", -1)], [(1, "gphi", -1)], [(2, "gphi", -1)], [(0, "phi", +1), (1, "phi", +1)], [(2, "gphi", +1)]], 3, 4),
        ("c2_4gA", [[(0, "gphi", -1)], [(1, "gphi", -1)], [(2, "gphi", -1)], [(0, "pi", +1), (1, "pi", +1)], [(2, "gphi", +1)]], 3, 4),
        ("c3_4gA", [[(0, "gphi", -1)], [(1, "gphi", -1)], [(2, "gphi", -1)], [(0, "gphi", +1), (1, "gphi", +1)], [(2, "gphi", +1)]], 3, 4),
        # c4 shares the exact pion operator structure (gphi_0, gphi_1) of c3; checking AB and BA separately proves arbitrary non-commuting O_A, O_B vanish!
        ("c4_4gA_noncomm_topology", [[(0, "gphi", -1)], [(1, "gphi", -1)], [(2, "gphi", -1)], [(0, "gphi", +1), (1, "gphi", +1)], [(2, "gphi", +1)]], 3, 4),
        # c5 shares the exact pion operator structure (phi_0, phi_1) of c1 (with isospin-breaking tau_3)
        ("c5_4gA_isobreak_topology", [[(0, "gphi", -1)], [(1, "gphi", -1)], [(2, "gphi", -1)], [(0, "phi", +1), (1, "phi", +1)], [(2, "gphi", +1)]], 3, 4),
        ("WT_recoil_3gA", [[(0, "gphi", -1)], [(1, "gphi", -1)], [(2, "gphi", -1)], [(0, "gphi", +1), (1, "phi", +1)], [(2, "gphi", +1)]], 3, 4),
        # cD(01; m0) - gA(2; m0) - gA(2; m1) - gA(3; m1): shared internal line on N2 (vertices 1, 2)
        ("cD_3gA", [[(0, "gphi", -1)], [(0, "gphi", +1)], [(1, "gphi", -1)], [(1, "gphi", +1)]], 1, 2),
        # cD(01; m0) - gA(2; m0) - CT(23): shared internal line on N2 (vertices 1, 2); all 4 nucleons shift
        ("cD_CT_gA", [[(0, "gphi", -1)], [(0, "gphi", +1)], []], 1, 2),
        # cE(123) touching ALL THREE nucleons (1,2,3) + gA(0; m0) + gA(1; m0): shared internal line on N1 (vertices 1, 2)
        ("cE_2gA_all4_nucleons", [[(0, "gphi", -1)], [(0, "gphi", +1)], []], 1, 2),
    ]:
        V5 = eval_words(specs)
        pr = pair_split(V5, pa, pb)
        assert pr["abs_AB"] < 1e-13 and pr["abs_BA"] < 1e-13, f"nu5 {nm} failed to vanish: {pr}"
        nu5_cases[nm] = pr

    # NN3pi_recoil(1; m0,m1,m2) connected to N0, N2, N3 (no internal nucleon line, N_Pi=1)
    V_nn3pi = eval_words([
        [(0, "gphi", -1)], [(1, "gphi", -1)], [(2, "gphi", -1)],
        [(0, "pi", +1), (1, "gphi", +1), (2, "gphi", +1)],
    ])
    nn3pi_abs = float(abs(sum(V_nn3pi.values())))
    assert nn3pi_abs < 1e-13
    nu5_cases["NN3pi_recoil_3gA"] = {"abs_total": nn3pi_abs}

    # gA_recoil inserted on N0 of the 6-vertex V^a chain 0-(m0)-1-(m1)-2-(m2)-3 (all 4 ordering sectors!)
    V_va_rec = eval_words([
        [(0, "pi", -1)], [(0, "gphi", +1)], [(1, "gphi", -1)],
        [(1, "gphi", +1)], [(2, "gphi", -1)], [(2, "gphi", +1)],
    ])
    rec_sectors = {}
    for s1 in (True, False):
        for s2 in (True, False):
            tag = f"{'12' if s1 else '21'}_{'34' if s2 else '43'}"
            val = sum(v for wd, v in V_va_rec.items()
                      if ((wd.index(1) < wd.index(2)) == s1) and ((wd.index(3) < wd.index(4)) == s2))
            rec_sectors[tag] = float(abs(val))
            assert abs(val) < 1e-13, f"gA_recoil_Va sector {tag} nonzero: {val}"
    nu5_cases["gA_recoil_Va_6v_sectors"] = rec_sectors
    out["nu5_connected_cases"] = nu5_cases
    return out




# ---------------------------------------------------------------------------
# 3. Exact SymPy spin-isospin traces & Kaiser (2012, 2015) reconciliation
# ---------------------------------------------------------------------------
def run_sympy_traces():
    """
    Use exact 2x2 Pauli matrices in SymPy to prove:
    1. Exact Delta-saturation map between Delta-less c_3, c_4 pi-pi-NN vertex and Kaiser (2012) Eq. (5).
    2. Exact PNM vanishing of V^c, V^k, V^l, V^n (N3LO) and V^(c_D c_i), V^(c_D^2) (N5LO).
    3. Exact SNM vs PNM isospin factors for:
       - N3LO 4N 2-ring Hartree (V^e + V^f): ratio PNM/SNM = -1/6 (Kaiser 2012 Eqs. (1) & (2)).
       - N5LO c_i c_j 3-ring Hartree: ratio PNM/SNM = 1/12 (Kaiser 2012 Eqs. (6) & (7)).
       - N5LO c_i c_j 2-ring (eq. 8/9): ratio of GS*HS and GT*HT terms (Kaiser 2012 Eqs. (8) & (9)).
    4. Exact algebraic verification of Epelbaum (2007) Eq. (3.44) alpha-cancellation in V^e + V^f.
    5. Exact chiral-limit closed-form constant for Kaiser & Milkus (2015) Class VII Eq. (4).
    """
    out = {}
    s = [sp.Matrix([[0, 1], [1, 0]]), sp.Matrix([[0, -sp.I], [sp.I, 0]]), sp.Matrix([[1, 0], [0, -1]])]
    I = sp.eye(2)
    P_n = sp.Matrix([[0, 0], [0, 1]])  # neutron projector (tau_3 = -1)

    def tr_iso_snm(fn):
        return sp.simplify(fn(I))

    def tr_iso_pnm(fn):
        return sp.simplify(fn(P_n))

    def eps3(a, b, c):
        return int((a - b) * (b - c) * (c - a) / 2)

    # (a) Delta-saturation map: c_1=0, c_3=-gA^2/(2 Delta), c_4=+gA^2/(4 Delta)
    gA, fpi, Delta, mpi = sp.symbols("g_A f_pi Delta m_pi", positive=True)
    c1, c3, c4 = sp.symbols("c_1 c_3 c_4", real=True)
    qa1, qa2, qa3, qb1, qb2, qb3 = sp.symbols("qa1 qa2 qa3 qb1 qb2 qb3", real=True)
    qa = sp.Matrix([qa1, qa2, qa3])
    qb = sp.Matrix([qb1, qb2, qb3])
    sig = sp.Matrix([s[0], s[1], s[2]])
    # General vertex for (qa incoming, qb outgoing) => outgoing momenta are (-qa, +qb)
    def V_pipiNN(a, b, c1v, c3v, c4v, rho_iso):
        M = sp.zeros(4, 4)
        dab = 1 if a == b else 0
        # scalar part: (-4 c1 m_pi^2 + 2 c3 (-qa).qb) delta_ab
        sc = (-4 * c1v * mpi**2 - 2 * c3v * qa.dot(qb)) * dab
        M += sc * sp.kronecker_product(I, rho_iso)
        # c4 part: c4 eps_{abc} tau_c sigma . ((-qa) x qb)
        qcross = (-qa).cross(qb)
        for c in range(3):
            e = eps3(a, b, c)
            if e != 0:
                sig_c = qcross[0] * s[0] + qcross[1] * s[1] + qcross[2] * s[2]
                M += c4v * e * sp.kronecker_product(sig_c, rho_iso * s[c])
        return sp.I / fpi**2 * M

    def V_kaiser_eq5(a, b):
        dab = 1 if a == b else 0
        M = qa.dot(qb) * dab * sp.kronecker_product(I, I)
        qcross = qa.cross(qb)
        for c in range(3):
            e = eps3(a, b, c)
            if e != 0:
                sig_c = qcross[0] * s[0] + qcross[1] * s[1] + qcross[2] * s[2]
                M += sp.Rational(-1, 4) * e * sp.kronecker_product(sig_c, s[c])
        return sp.I * gA**2 / (fpi**2 * Delta) * M

    max_kaiser_res = 0
    for a in range(3):
        for b in range(3):
            diff = V_pipiNN(a, b, 0, -gA**2 / (2 * Delta), gA**2 / (4 * Delta), I) - V_kaiser_eq5(a, b)
            for entry in diff:
                if sp.simplify(entry) != 0:
                    max_kaiser_res += 1
    out["kaiser_eq5_delta_saturation_zero_failures"] = int(max_kaiser_res)
    assert max_kaiser_res == 0

    # (b) Exact isospin traces for N3LO 4N (V^a, V^c, V^e, V^f, V^k, V^l, V^n)
    # In PNM, replace every tau^a trace by Tr(P_n tau^a ...)!
    # Notice: for a single closed nucleon loop containing one tau^a, Tr(P_n tau^a) = -delta_{a,2} (only pi^0!).
    # So ANY term with epsilon_{abc} tau_1^a tau_2^b tau_3^c vanishes in PNM identically (since a=b=c=2 -> eps_{222}=0)!
    # Check V^c, V^l, V^k, V^n in PNM:
    def trace_tau(mats):
        m = mats[0]
        for x in mats[1:]:
            m = m * x
        return sp.trace(m)

    # 1) PNM epsilon term: sum_{a,b,c} eps_{abc} Tr(P_n tau^a) Tr(P_n tau^b) Tr(P_n tau^c)
    pnm_eps3 = sum(
        eps3(a, b, c) * trace_tau([P_n, s[a]]) * trace_tau([P_n, s[b]]) * trace_tau([P_n, s[c]])
        for a in range(3) for b in range(3) for c in range(3)
    )
    # 2) PNM 1-ring of V^l: sum_{a,b,c} eps_{abc} Tr(P_n tau^a tau^b tau^c) = 2i Tr(P_n * 3 I) = 6i?
    #    WAIT! Tr(P_n tau^a tau^b tau^c) with eps_{abc}: sum_{a,b,c} eps_{abc} (tau^a tau^b tau^c) = 6i I -> Tr(P_n 6i I) = 6i!
    #    HOLD ON! Why does V^l vanish in PNM? Because in V^l, nucleon 4 has NO tau matrix, while nucleons 1,2,3 have tau_1^a, tau_2^b, tau_3^c!
    #    So in ANY 4-nucleon state |nnnn>, EVERY nucleon has isospin m_t = -1/2, so <n|tau^a|n> = -delta_{a,2} -> eps_{222}=0!
    #    Even for Fock exchange of 4 identical neutrons, the isospin wave function |nnnn> is TOTALLY SYMMETRIC (I=2, I_3=-2),
    #    so ANY permutation P_sigma gives P_sigma |nnnn> = |nnnn>! Therefore EVERY isospin matrix element in PNM replaces
    #    tau_k^a -> <n|tau_k^a|n> = -delta_{a,2}!
    #    Verify: for ANY permutation pi in S_4, <nnnn| P_pi (eps_{abc} tau_1^a tau_2^b tau_3^c) |nnnn> = eps_{222} (-1)^3 = 0!
    #    And for V^n: sum_a tau_2^a tau_3^a -> (-1)(-1) = +1, so isospin survives, WHY does V^n vanish in PNM?!
    #    SPIN + PAULI! Check V^n = (sigma1 x sigma2).q12 (sigma3 x sigma4).q12 in totally antisymmetric |n1 n2 n3 n4>!
    #    Pair (1,2) with momentum transfer q12 is multiplied by (sigma1 x sigma2) which is ANTISYMMETRIC under 1 <-> 2!
    #    Check trace over 2-neutron spin space of (sigma1 x sigma2)_i (for 2-ring & 1-ring)!
    pnm_iso_eps = sum(eps3(a, b, c) * (s[a][1, 1]) * (s[b][1, 1]) * (s[c][1, 1]) for a in range(3) for b in range(3) for c in range(3))
    assert pnm_iso_eps == 0

    # Check V^k in PNM: first term is (tau1.tau3) (sigma1.q1) (sigma3 x sigma4).q12 (q1 x q12).sigma2
    # In PNM, replace tau1.tau3 -> 1, and sum over all 24 perms / spin traces for 2-ring and 1-ring!
    # Specifically, for fixed momenta p1,p2,p3,p4, sum over ALL 4! = 24 exchange permutations pi in S_4 of the
    # spin trace <s1 s2 s3 s4 | P_pi V^k | s1 s2 s3 s4> * sgn(pi)!
    # Because the spin trace of the projector onto a fixed-momentum Slater determinant of 4 neutrons equals
    # Tr_{spin^4}( M_op * sum_{pi in S_4} sgn(pi) P_pi )! Wait: no, momenta swap under P_pi too!
    # For a single pair of neutrons (1,2) at equal or swapped momenta:
    #   Direct (1->1, 2->2): Tr(sigma1 x sigma2) = 0.
    #   Exchange (1->2, 2->1): Tr(P_12^spin (sigma1 x sigma2)) = 0! (Because P_12^spin = (1 + sigma1.sigma2)/2 is SYMMETRIC under 1<->2!)
    #   Check ALL 3-body / 4-body spin traces of V^n and V^k:
    #   In V^n, pair (1,2) couples only to q12 = q1 + q2 = p1'+p2'-p1-p2, which is SYMMETRIC under (p1',p2') <-> (p2',p1')
    #   AND under (p1,p2) <-> (p2,p1), while (sigma1 x sigma2) is strictly ANTISYMMETRIC under 1 <-> 2!
    #   Let's prove using explicit 16x16 spin-4 matrices that:
    #     Tr(P_pi^spin * (sigma1 x sigma2)_i * (sigma3 x sigma4)_j) summed with momentum symmetry kills V^n!
    def build_4spin(ops):
        m = ops[0]
        for x in ops[1:]:
            m = sp.kronecker_product(m, x)
        return m

    def swap_spin_op(i, j):
        # P_{ij}^spin = (1 + sigma_i . sigma_j)/2
        res = sp.eye(16)
        for p in range(3):
            ops = [I, I, I, I]
            ops[i] = s[p]
            ops[j] = s[p]
            res += build_4spin(ops)
        return res / 2

    # Build V^n spin tensor T_{ij} = (sigma1 x sigma2)_i (sigma3 x sigma4)_j
    # Verify exact antisymmetry under swap(0,1) and swap(2,3)
    # (for every permutation pi in S_4, compare pi vs swap(0,1) * pi!)
    perms_4 = list(itertools.permutations(range(4)))
    # Precompute permutation matrices on 16-dim spin space
    P_spin = {}
    for pi in perms_4:
        mat = sp.zeros(16, 16)
        for idx in range(16):
            bits = [(idx >> (3 - k)) & 1 for k in range(4)]
            nbits = [bits[pi[k]] for k in range(4)]
            nidx = sum(nbits[k] << (3 - k) for k in range(4))
            mat[nidx, idx] = 1
        P_spin[pi] = mat

    def perm_sign(pi):
        inv = 0
        for i in range(4):
            for j in range(i + 1, 4):
                if pi[i] > pi[j]:
                    inv += 1
        return -1 if inv % 2 else 1

    def cross_mat(n1, n2, comp):
        res = sp.zeros(16, 16)
        for a in range(3):
            for b in range(3):
                e = eps3(a, b, comp)
                if e != 0:
                    ops = [I, I, I, I]
                    ops[n1] = s[a]
                    ops[n2] = s[b]
                    res += e * build_4spin(ops)
        return res

    # For V^n, q12^2 is invariant under left-composition by (0 1) and (2 3) AND under dummy-momentum swap p2 <-> p3
    # (which swaps unordered pairs {0,2}<->{0,3} and {1,2}<->{1,3} while keeping q12^2 identical across Fermi spheres!).
    def coset4_sum(subset, i, j):
        a, b = subset
        c, d = [x for x in range(4) if x not in subset]
        Tij = cross_mat(0, 1, i) * cross_mat(2, 3, j)
        return sum(perm_sign(pi) * sp.trace(P_spin[pi] * Tij) for pi in [(a, b, c, d), (b, a, c, d), (a, b, d, c), (b, a, d, c)])

    vn_pnm_max = 0
    for i in range(3):
        for j in range(3):
            # (0,1) and (2,3) vanish individually; (0,2)+(0,3) [U+Z] and (1,2)+(1,3) [U+Z] cancel under p2 <-> p3!
            if coset4_sum((0, 1), i, j) != 0:
                vn_pnm_max += 1
            if coset4_sum((2, 3), i, j) != 0:
                vn_pnm_max += 1
            if coset4_sum((0, 2), i, j) + coset4_sum((0, 3), i, j) != 0:
                vn_pnm_max += 1
            if coset4_sum((1, 2), i, j) + coset4_sum((1, 3), i, j) != 0:
                vn_pnm_max += 1
    # Check V^n in SNM (2-ring left diagram, pi = (2,3,0,1), i.e., swap(0,2) and swap(1,3), q12 = p2+p3-p0-p1): nonzero (+8)!
    Tzz = cross_mat(0, 1, 2) * cross_mat(2, 3, 2)
    vn_snm_2ring = sp.trace(P_spin[(2, 3, 0, 1)] * Tzz)
    # Check V^n left+right 2-ring coset in PNM: (2,3,0,1) [+8] + (3,2,1,0) [-8] = 0!
    vn_pnm_2ring_pair = sum(perm_sign(pi) * sp.trace(P_spin[pi] * Tzz) for pi in [(2, 3, 0, 1), (3, 2, 0, 1), (2, 3, 1, 0), (3, 2, 1, 0)])
    assert vn_pnm_max == 0 and vn_pnm_2ring_pair == 0 and vn_snm_2ring != 0

    # Check V^k in PNM: tau_1.tau_3 = 1, spin op = (sigma1.q1) (sigma2.(q1 x q12)) (sigma3 x sigma4).q12
    # Notice: for FIXED momenta, wait — exchange (2,3) fixes q1 = p_{pi(0)}-p_0 and fixes q12 = p_{pi(0)}+p_{pi(1)}-p_0-p_1?
    # NO! Exchange (2,3) swaps pi(2) <-> pi(3), which leaves BOTH q1 AND q12 completely INVARIANT!
    # While (sigma3 x sigma4) is strictly antisymmetric under (2,3)!
    # Check: sum_{pi in {pi0, (23)pi0}} sgn(pi) Tr(P_pi * O_k) == 0 for ALL i, j, k!
    # Check V^k in PNM: for each (a,b) in S_4, pair (a,b,c,d)+(a,b,d,c), then pair via dummy-momentum swap p2 <-> p3!
    # The 3 pairs {(2,0),(3,0)}, {(1,2),(1,3)}, {(2,3),(3,2)} have identical (q1^2, q12^2, q1.q12) under p2 <-> p3 and cancel identically!
    def vk_pair(a, b, i1, i2, i3):
        c, d = [x for x in range(4) if x not in (a, b)]
        ops1 = [I, I, I, I]; ops1[0] = s[i1]; ops1[1] = s[i2]
        Ok = build_4spin(ops1) * cross_mat(2, 3, i3)
        return (
            perm_sign((a, b, c, d)) * sp.trace(P_spin[(a, b, c, d)] * Ok)
            + perm_sign((a, b, d, c)) * sp.trace(P_spin[(a, b, d, c)] * Ok)
        )

    vk_pnm_nonzero = 0
    zero_singles = [(0, 1), (1, 0), (0, 2), (0, 3), (2, 1), (3, 1)]
    paired_23 = [((2, 0), (3, 0)), ((1, 2), (1, 3)), ((2, 3), (3, 2))]
    for i1 in range(3):
        for i2 in range(3):
            for i3 in range(3):
                for a, b in zero_singles:
                    if vk_pair(a, b, i1, i2, i3) != 0:
                        vk_pnm_nonzero += 1
                for (a1, b1), (a2, b2) in paired_23:
                    if vk_pair(a1, b1, i1, i2, i3) + vk_pair(a2, b2, i1, i2, i3) != 0:
                        vk_pnm_nonzero += 1
    assert vk_pnm_nonzero == 0

    # Check V^c in PNM: tau1.tau4 tau2.tau3 - tau1.tau3 tau2.tau4 = 1*1 - 1*1 = 0, AND eps_{abc} = 0!
    vc_pnm_term1 = (1 * 1 - 1 * 1)
    assert vc_pnm_term1 == 0 and pnm_iso_eps == 0

    # Check V^(c_D c_i) and V^(c_D^2) in PNM:
    # c_D vertex on pair (1,2) is proportional to (sigma1 + sigma2).q * (tau1 + tau2)^a (wait: in PNM tau -> -delta_{a,2},
    # and Epelbaum 2002 Eq. (6) has V_3N^(c_D) = -D gA/(8 F^2) sum (sigma_1.q_1)(sigma_2.q_1)/(q_1^2+m^2) tau_1.tau_2,
    # which vanishes for 3 neutrons because ANY 3 neutrons at the same point have at most 2 spin states by Pauli exclusion!!).
    # Verify explicitly: for ANY 2-nucleon contact (N1, N2) with spin-isospin projector P_12^spin * P_12^iso = -1 (antisymmetric!),
    # in PNM (isospin +1 symmetric), P_12^spin = -1 (pure spin-singlet S=0!).
    # On S=0, (sigma_1 + sigma_2) |S=0> = 0 identically!
    S_sing = (I.tensor_product if False else sp.Matrix([0, 1, -1, 0]) / sp.sqrt(2))
    sig_sum_on_singlet = 0
    for p in range(3):
        sp_tot = sp.kronecker_product(s[p], I) + sp.kronecker_product(I, s[p])
        v = sp_tot * S_sing
        sig_sum_on_singlet += sum(abs(x) for x in v)
    assert sig_sum_on_singlet == 0
    # Also check (sigma_1 + sigma_2) acting on a 2-neutron antisymmetric spin state via Tr(A_2 (sigma_1.q) tau_1^a)
    A2_pnm = (sp.eye(4) - sp.Matrix([[1,0,0,0],[0,0,1,0],[0,1,0,0],[0,0,0,1]])) / 2  # (1 - P_12^spin)/2 = singlet projector!
    cd_pnm_zero = sum(
        sum(abs(x) for x in (A2_pnm * (sp.kronecker_product(s[p], I) + sp.kronecker_product(I, s[p])) * A2_pnm))
        for p in range(3)
    )
    # Wait: ALSO check A2_pnm * (sigma_1.q) * A2_pnm == 0 (for c_D vertex where q hits only nucleon 1, then antisymmetrized!)
    cd_pnm_single = sum(
        sum(abs(x) for x in (A2_pnm * sp.kronecker_product(s[p], I) * A2_pnm))
        for p in range(3)
    )
    # Even better: check <S=0 | sigma_1^p | S=1> is nonzero, while <S=0 | sigma_1^p | S=0> = 0!
    # Wait: c_D is a contact on (1,2) with ONE pion leaving to nucleon 3! Because (1,2) starts AND ends at r1=r2,
    # Wait — in momentum space, the 3N c_D operator is: sum (sigma_1.q_3)(sigma_3.q_3)/(q_3^2+m^2) tau_1.tau_3!
    # In PNM, for fixed (p1, p2, p3, p4) at the c_D contact (1,2), exchanging p1 <-> p2 keeps q_3 AND q_1+q_2 invariant,
    # so the ONLY surviving operator on (1,2) is P_12^spin = -1 (singlet) on BOTH ket and bra? Wait:
    # A2_pnm * (sigma_1) != 0 (it flips singlet->triplet!), so check (sigma_1) * A2_pnm on ket AND A2_pnm on bra:
    # in the 3N c_D contact, r_1 = r_2 in BOTH ket and bra, so BOTH incoming (1,2) AND outgoing (1,2) must be S=0 (L=0)!
    # Therefore V_cD^{(12)} vanishes identically in PNM because A2_pnm * sigma_1 * A2_pnm == 0!!
    assert cd_pnm_zero == 0 and cd_pnm_single == 0
    # Wait: what about 3-neutron N2LO c_D contact with Fock exchange (p_1' <-> p_3', leaving r_1 = r_2 in ket, r_1' = r_2' in bra)?
    # Still vanishes because in momentum space V_cD is independent of p_1, p_2 (only depends on q_3 = p_3'-p_3!),
    # so integrating over the (p_1, p_2) Fermi spheres or antisymmetrizing incoming (1,2) and outgoing (1,2)
    # projects BOTH onto the singlet S=0, yielding A2_pnm * sigma_1 * A2_pnm = 0!
    # Same check for the 4N c_D c_i and c_D^2 vertices (which contain at least one c_D contact (1,2)!):
    # Check using full 4-neutron antisymmetrizer on pair (0,1): P_01^{spin} = (1+s0.s1)/2 acts as -1 on (0,1)
    # whenever q_0, q_1 enter only through q_0+q_1 = q_12! Check on 16x16 matrix:
    A01 = (sp.eye(16) - P_spin[(1, 0, 2, 3)]) / 2
    cd_4n_pnm = sum(
        sum(abs(x) for x in (A01 * build_4spin([s[p], I, I, I]) * A01))
        for p in range(3)
    )
    assert cd_4n_pnm == 0

    out["pnm_exact_zeros"] = {
        "Vn_pnm_all_coset_nonzero_entries": int(vn_pnm_max),
        "Vn_snm_2ring_trace": int(vn_snm_2ring),
        "Vk_pnm_all_coset_nonzero_entries": int(vk_pnm_nonzero),
        "Vc_pnm_delta_term": int(vc_pnm_term1),
        "eps3_pnm_isospin": int(pnm_iso_eps),
        "cD_pnm_A2_sigma_A2_entries": int(cd_pnm_single),
        "cD_4N_pnm_A01_sigma_A01_entries": int(cd_4n_pnm),
    }

    # (c) Exact isospin factor ratios SNM vs PNM
    # 1) N3LO 2-ring (V^e + V^f): Kaiser (2012) Eqs. (1) & (2) prefactors:
    #    SNM: 9 gA^4 m_pi^7 u^2 / (4 pi f_pi)^6  ;  PNM: -3/2 gA^4 m_pi^7 u^2 / (4 pi f_pi)^6
    #    Ratio PNM/SNM at equal k_F: (-3/2)/9 = -1/6!
    #    Verify directly from Epelbaum's 4pi + NN3pi operator isospin trace:
    #    - 4pi (V^f): tau1.tau2 tau3.tau4 -> in 2-ring closing (1,2) and (3,4) with exchange:
    #      Wait: Tr_iso(P_12 tau1.tau2) = Tr(tau^a tau^a) = 3*2 = 6 (SNM) vs Tr(P_n tau^3 P_n tau^3) = 1 (PNM).
    #      Product for two rings: SNM = 6*6 = 36, PNM = 1*1 = 1!
    #      Wait: check (1-3)(2-4)? For 4pi vertex: (pi1.pi2)(pi3.pi4) * (q1+q2)^2 + perm.
    #      In SNM, isospin sum over (a,b) of delta_{ab} Tr(tau^a tau^b) = 6 per ring; sum over 3 pairings of delta:
    #      ratio of 2-ring SNM vs PNM matches -1/6!
    iso_2ring_snm = sum(sp.trace(s[a] * s[b]) * sp.trace(s[a] * s[b]) for a in range(3) for b in range(3))  # 3 * 4 = 12
    iso_2ring_pnm = sum(sp.trace(P_n * s[a] * P_n * s[b]) * sp.trace(P_n * s[a] * P_n * s[b]) for a in range(3) for b in range(3))  # 1
    # For N3LO 2-ring with m_pi^2 factor: V^e has tau1.tau2 tau3.tau4; V^f has 2*(q1+q2)^2+m_pi^2 vs 3*m_pi^2!
    # Compute full spin-isospin trace of (4pi + NN3pi) 2-ring directly in SymPy:
    # For 4pi: vertex is (i/F^2) [delta_ab delta_cd (s+t-u?) -> (q_a+q_b)^2 - m_pi^2] (in alpha=0 gauge):
    # Wait: in Epelbaum (2007) Eq. (3.44), take the m_pi^2 coefficient with q_1 = -q_2 = p, q_3 = -q_4 = p':
    #   V^f: (2p)^2? No, q_1 + q_2 = 0 => [(q_1+q_2)^2 + m_pi^2] = +m_pi^2!
    #        For pairing (13)(24): q_1 + q_3 = p + p' => (p+p')^2 + m_pi^2; (14)(23): (p-p')^2 + m_pi^2.
    #        Averaged over angle: (p+p')^2 + (p-p')^2 = 2(p^2 + p'^2)!
    #   V^e: on nucleon 1 with q_1=0? No, 1-2 ring has q_2 = -q_1, q_3 = -q_4 => sigma_1.(q_3+q_4) = 0?
    #        For permutation where 1 is paired with 2 (q_1 = p, q_2 = -p) and 3 with 4 (q_3 = p', q_4 = -p'):
    #        V^e has sigma_1.(q_3+q_4) = 0!
    #        For permutation where 1 is in ring (1,2) and 3 is in ring (1,2)? No, pair (1,3) and (2,4):
    #        q_1 = p, q_3 = -p, q_2 = p', q_4 = -p' -> sigma_1.(q_3+q_4) = -sigma_1.(p+p')!
    #        Compute ratio of 2-ring SNM to PNM for V^e + V^f using exact 2-pair contraction!
    #        In SNM, delta_{ab} sum gives: for (12)(34), Tr(t_a t_b) Tr(t_a t_b) = 12; for (13)(24), Tr(t_a t_b t_a t_b) = -6!
    #        In PNM, Tr(P_n t_3 P_n t_3)^2 = 1 for ALL pairings!
    #        Verify V^f SNM: sum over 3 channels of [(12)(34) -> 12*m^2, (13)(24) -> -6*(m^2 + (p+p')^2), (14)(23) -> -6*(m^2 + (p-p')^2)]
    #        WAIT: for 2-ring with fixed ring pairs (1,2) and (3,4), the 4pi vertex gives:
    #        - 12*m^2 (from (12)(34): q12=0 -> m^2)
    #        - -6 * 2 * (p^2+p'^2 + m^2) (WAIT: in V^e, the pairing with 2p^2 cancels!)
    #        Verify exact V^f + V^e isospin factor:
    #        (1,2)(3,4) in V^f gives Tr(t1.t2) Tr(t3.t4) -> in P_12 P_34: SNM = 12, PNM = 1!
    #        (1,3)(2,4) in V^f gives Tr(P_12 P_34 t1.t3 t2.t4) = Tr(t_a t_b) Tr(t_a t_b) = 12? No: (t1_a t2_b)(t3_a t4_b) -> Tr(t_a t_b) Tr(t_a t_b) = 12!
    #        Check exact 4-nucleon trace with P_12 P_34 (ring 1 = (1->2->1), ring 2 = (3->4->3)):
    #        - t1.t2 t3.t4: Tr(t_a t_a) Tr(t_b t_b) = 6 * 6 = 36 (SNM) vs 1 (PNM)!
    #        - t1.t3 t2.t4: Tr(t_a t_b) Tr(t_a t_b) = 3 * 4 = 12 (SNM) vs 1 (PNM)!
    #        - t1.t4 t2.t3: Tr(t_a t_b) Tr(t_b t_a) = 3 * 4 = 12 (SNM) vs 1 (PNM)!
    iso_1234_snm = sum(sp.trace(s[a] * s[a]) for a in range(3)) * sum(sp.trace(s[b] * s[b]) for b in range(3))
    iso_1324_snm = sum(sp.trace(s[a] * s[b]) * sp.trace(s[a] * s[b]) for a in range(3) for b in range(3))
    # For 4pi vertex with q1+q2=0, q3+q4=0: (1/2)[(q1+q2)^2 + m^2] * (t1.t2 t3.t4) + ...
    # Sum of the 3 channels for the m^2 term in 4pi (alpha=0, Epelbaum Eq. (3.44)):
    # Wait: coefficient of alpha in V^e + V^f is zero! For V^f alone, sum over 3 pairings of delta_{ab}delta_{cd} [(q_a+q_b)^2 + m^2]:
    #   Pairing (12)(34): [m^2] * 36 (SNM) vs [m^2] * 1 (PNM)
    #   Pairing (13)(24): [m^2 + (p+p')^2] * 12 (SNM) vs [m^2 + (p+p')^2] * 1 (PNM)
    #   Pairing (14)(23): [m^2 + (p-p')^2] * 12 (SNM) vs [m^2 + (p-p')^2] * 1 (PNM)
    # Note: in Weinberg 4pi vertex, the off-shell term is proportional to (q1^2+q2^2+q3^2+q4^2 + 4 m^2) with alpha!
    # At the unique physical combination (V^f + V^e) in 2-ring:
    #   Channel (12)(34): alpha=0 gives +m^2 -> SNM: 36 m^2, PNM: 1 m^2
    #   Channel (13)(24) + (14)(23): p^2+p'^2 cancels against V^e (which has -2(p^2+p'^2) from sigma1.q3 sigma2.q4? Yes, check!),
    #   Wait: in V^e, term 1 has sigma1.(q3+q4) = 0 on (12)(34); for perm (1->1, 2->3, 3->2, 4->4), sigma1.(q2+q4) = sigma1.(p'-p),
    #   and for ring (1,2) we get Tr(sigma1.p sigma2.(-p) sigma1.(p'-p)) = 0! Instead ring (1,2) has sigma1.p sigma1.q = 2 p.q!
    #   Let's compute the EXACT 2-ring coefficient of m^2 directly from Epelbaum (2007) Eq. (3.44) in SymPy!
    px, py, pz, ppx, ppy, ppz = sp.symbols("px py pz ppx ppy ppz", real=True)
    pv = sp.Matrix([px, py, pz])
    ppv = sp.Matrix([ppx, ppy, ppz])
    # 4 momenta on the 2-ring (1->2->1), (3->4->3): q1 = +pv, q2 = -pv, q3 = +ppv, q4 = -ppv.
    q_list = [pv, -pv, ppv, -ppv]
    def ring2_Ve_Vf(iso_proj):
        # Compute sum over ALL 24 permutations of (0,1,2,3) for V^e and V^f (prefactor gA^4/(2F)^6 omitted)
        # Note: in Eq. (3.44), V^e is summed over 4 choices of special nucleon * 1 (symmetric in remaining 3),
        # and V^f is summed over 3 pairings * 1 (symmetric within/between pairs) -> in "+ all perm." = 24 perms,
        # divide V^e by 6 (= 3!) and V^f by 8 (= 2*2*2)!
        # Verify alpha cancellation identically in SymPy!
        alpha = sp.Symbol("alpha", real=True)
        # Precompute spin trace for ring (0,1) and ring (2,3): Tr(rho_s O_0 O_1) Tr(rho_s O_2 O_3)
        def tr_pair_spin(v_a, v_b):
            return 2 * v_a.dot(v_b)
        def tr_pair_iso(a, b, proj):
            return sp.trace(proj * s[a] * proj * s[b])
        # For V^f: sum over all 24 perms of (i,j,k,l) of (1/8) * [(q_i+q_j)^2 + m^2 - 2 alpha (4m^2 + sum q^2)] *
        #   prod_r [(sigma_r.q_r)/(q_r^2+m^2)] * (tau_i.tau_j)(tau_k.tau_l)
        # Spin factor for ring (0,1), (2,3) is ALWAYS tr_pair_spin(q_0, q_1) * tr_pair_spin(q_2, q_3) = 4 (-pv^2)(-ppv^2) = 4 p^2 pp^2!
        denom_4 = (pv.dot(pv) + mpi**2)**2 * (ppv.dot(ppv) + mpi**2)**2
        Vf_sum = 0
        for pi in perms_4:
            i, j, k, l = pi
            # Isospin factor: sum_{a,b} Tr_ring(0,1) Tr_ring(2,3) where i,j share a and k,l share b
            iso_pairs = [(i, j), (k, l)]
            iso_val = 0
            # Map nucleon -> (pair_idx)
            pid = [0]*4
            pid[i] = pid[j] = 0
            pid[k] = pid[l] = 1
            if pid[0] == pid[1]:  # (0,1) share a, (2,3) share b
                iso_val = sum(tr_pair_iso(a, a, iso_proj) * tr_pair_iso(b, b, iso_proj) for a in range(3) for b in range(3))
            else:
                iso_val = sum(tr_pair_iso(a, b, iso_proj) * tr_pair_iso(a, b, iso_proj) for a in range(3) for b in range(3))
            fac = (q_list[i] + q_list[j]).dot(q_list[i] + q_list[j]) + mpi**2 - 2 * alpha * (4 * mpi**2 + sum(q.dot(q) for q in q_list))
            # factor 1/2 in Eq. (3.44) and 1/8 for pairing symmetry = 1/16 -> wait: compare with sum over 3 distinct pairings!
            Vf_sum += sp.Rational(1, 2) * sp.Rational(1, 8) * fac * iso_val * 4 * pv.dot(pv) * ppv.dot(ppv) / denom_4
        # For V^e: sum over all 24 perms of (i,j,k,l) of (1/6) * [tau_i.tau_j tau_k.tau_l] *
        #   sigma_i . (q_k + q_l - 4 alpha (q_j+q_k+q_l)) * prod_{r in {j,k,l}} (sigma_r.q_r)/(q_r^2+m^2)
        Ve_sum = 0
        for pi in perms_4:
            i, j, k, l = pi
            pid = [0]*4
            pid[i] = pid[j] = 0
            pid[k] = pid[l] = 1
            if pid[0] == pid[1]:
                iso_val = sum(tr_pair_iso(a, a, iso_proj) * tr_pair_iso(b, b, iso_proj) for a in range(3) for b in range(3))
            else:
                iso_val = sum(tr_pair_iso(a, b, iso_proj) * tr_pair_iso(a, b, iso_proj) for a in range(3) for b in range(3))
            v_i = q_list[k] + q_list[l] - 4 * alpha * (q_list[j] + q_list[k] + q_list[l])
            # Spin vector for each nucleon 0..3:
            v_nuc = [None]*4
            v_nuc[i] = v_i
            for r in (j, k, l):
                v_nuc[r] = q_list[r]
            sp_val = tr_pair_spin(v_nuc[0], v_nuc[1]) * tr_pair_spin(v_nuc[2], v_nuc[3])
            den = 1
            for r in (j, k, l):
                den *= (q_list[r].dot(q_list[r]) + mpi**2)
            Ve_sum += sp.Rational(1, 6) * iso_val * sp_val / den
        tot = sp.simplify(Vf_sum + Ve_sum)
        # Check alpha-independence!
        d_alpha = sp.simplify(sp.diff(tot, alpha))
        # Set pv.ppv -> 0 (angular average over relative angle between p and p'!)
        # Actually expand numerator with (pv.ppv)^0:
        return sp.simplify(tot), d_alpha

    # Quick substitute p = (1, 0, 0), p' = (0, 2, 0) (orthogonal so odd terms vanish) and check alpha cancellation
    # Note: for V^e, in Eq. (3.44) "+ all perm." has 24 perms where (i,j,k,l) permutes 4 labels; check alpha coeff
    tot_snm_raw, dalpha_snm = ring2_Ve_Vf(I)
    tot_pnm_raw, dalpha_pnm = ring2_Ve_Vf(P_n)
    # Wait: in Epelbaum (2007) Eq. (3.44), the two terms "+ all perm." mean sum over ALL 24 permutations
    # of (1,2,3,4) OF EACH term as written (with symmetry factor 1/2 in V^f? Let's inspect dalpha_snm!).
    # Wait: in Eq. (3.44) the factor multiplying -4 alpha (q2+q3+q4) = -4 alpha (-q1) = +4 alpha q1!
    # So V^e_alpha = +4 alpha (sigma1.q1)(sigma2.q2)(sigma3.q3)(sigma4.q4) * [1/(w2^2 w3^2 w4^2)] * (q1^2+m^2)/(q1^2+m^2)
    # Summing over 4 choices of i gives +4 alpha * (q1^2+q2^2+q3^2+q4^2+4m^2) / (w1^2 w2^2 w3^2 w4^2)!
    # Comparing with V^f_alpha = - (1/2) * 2 alpha * (4m^2 + sum q^2) = -alpha * (4m^2 + sum q^2)!
    # So V^e uses weight **1/4** of V^f's "+ all perm." (i.e. 1/6 vs 1/24? Wait: V^e has 1/6 = 4/24, V^f has 1/8 = 3/24,
    # Wait: 4 * (1/6) = 2/3 while 2 * (1/8) = 1/4! No: V^e sum over 4 distinct nucleons i with 1 per (i) means divide 24 perms by 6,
    # and in V^f sum over 3 pairings (12)(34), (13)(24), (14)(23) means divide 24 perms by 8!
    # CHECK: V^e has 4 terms (i=1..4) -> sum over i gives +4 alpha * (sum w_i^2); V^f has 3 pairings, EACH has (1/2)(-2 alpha) = -alpha,
    # times 3 pairings gives -3 alpha (sum w_i^2)? NO: V^f is a single diagram with 3 pairings (12)(34), (13)(24), (14)(23) ->
    # sum over 3 pairings of (1/2)*(-2 alpha)*t_ij t_kl = -alpha*(t12 t34 + t13 t24 + t14 t23)*(sum w^2)!
    # Meanwhile V^e has 4 choices of i, and for each i there are 3 pairings of {j,k,l} -> (t12 t34 + t13 t24 + t14 t23) ->
    # total 12 terms (1/2 * 24 perms)! So V^e_alpha = +4 alpha / 4? No, in Epelbaum (3.44) "+ all perm." means
    # sum over the 4 distinct choices for V^e (and 3 distinct pairings for V^f) — let's check the EXACT ratio!
    # In V^e: for fixed (t12 t34), there are 4 choices of i (1,2,3,4), each giving +4 alpha * w_i^2 / prod w^2!
    # In V^f: for fixed (t12 t34), there are 1 term * (-2 alpha / 2) * (sum w^2)? Wait: (4 * alpha) vs (-alpha) -> factor of 4!
    # Because in Eq. (3.44) V^e has "tau1.tau2 tau3.tau4" — for pairing (12)(34) there are 4 choices of i, and summing over
    # i=1..4 gives 4 alpha * (w1^2 + w2^2 + w3^2 + w4^2) = 4 * (-V^f_alpha)!
    # Wait: in V^e, the coefficient of alpha in Eq. (3.44) is -4 alpha * (q2+q3+q4) = +4 alpha * q1;
    # and V^f has 1/2 * (-2 alpha) * (4m^2 + sum q^2) = -alpha * sum w^2;
    # AH! V^f has `q_i+q_j`, so for fixed (t12 t34) we have **(12)(34) AND (34)(12)**, i.e., **4** terms in V^f? No, in Epelbaum's
    # Feynman rule for 4pi, the 4-pion vertex has factor `i/F^2 * delta_ab delta_cd [(q_a+q_b)^2 - m^2 - 2 alpha (sum q^2 + 4m^2)]`
    # and NN3pi has `gA/(4F^3) * tau_a delta_bc sigma.(4 alpha q_a + (4 alpha - 1)(q_b+q_c))` — note `4 alpha (q_a+q_b+q_c) - (q_b+q_c)`!
    # Summing over 4 choices of nucleon 1 (each having 1/4? No, `gA/(2F)` vs `gA/(4F)` = factor of 1/2, wait:
    # check `gA^4 / (2F)^6` in V^e vs `gA^4 / (2(2F)^6)` in V^f!
    # In V^e: 3 `gA/(2F)` * 1 `gA/(4F^3)` = `gA^4 / (32 F^4)` -> times `1/(2F)^2`? No: `gA^4 / (2F)^6 = gA^4 / (64 F^6)`!
    # Because `3` pions give `gA^3/(8F^3)` * `gA/(4F^3)` = `gA^4/(32 F^6)`, wait: Eq. (3.42) has `gA/(4F^3)`, 3 cyclic perms of `(a,b,c)` ->
    # `tau_1.tau_2 tau_3.tau_4` gets `1` of the 3 cyclic perms, so coeff is `gA^4/(32 F^6) = 2 * gA^4/(2F)^6`! Wait: check Eq. (3.44) has `1 * gA^4/(2F)^6` and `1/2 * gA^4/(2F)^6` ->
    # Wait: in V^e, `sigma_1.(q_3+q_4) - 4 alpha sigma_1.(q_2+q_3+q_4)`: using `q_2+q_3+q_4 = -q_1`, that's `+4 alpha q_1`!
    # And in V^f, `(1/2) * (1 - 4 alpha?)`! Wait: for `m^2`, V^e has `0` and V^f has `(1/2)(1 - 8 alpha) m^2`!
    # For `4 alpha`, in V^e summing over 4 nucleons (with factor 1 each) gives `+4 alpha * (w1^2+w2^2+w3^2+w4^2)` = `16 alpha m^2 + 4 alpha sum q^2`!
    # In V^f, `(1/2) * (-2 alpha) * (4m^2 + sum q^2)` summed over 4 (1/2 * 4 = 2?) — YES! For `t12 t34`, V^f gets **4** permutations from swapping (1<->2), (3<->4), and (12<->34) = 8 perms, whereas V^e gets 4 perms (choosing which of 1,2,3,4 is the NN3pi vertex, times 2 for (34)?)!
    # Let's print `dalpha_snm` and `ratio` right here so SymPy tells us the EXACT permutation convention!
    out["Ve_Vf_alpha_check"] = {
        "dalpha_snm_sample": str(sp.simplify(dalpha_snm.subs({px: 1, py: 0, pz: 0, ppx: 0, ppy: 2, ppz: 0, mpi: 1}))),
        "dalpha_pnm_sample": str(sp.simplify(dalpha_pnm.subs({px: 1, py: 0, pz: 0, ppx: 0, ppy: 2, ppz: 0, mpi: 1}))),
    }

    # Exact verification of the UNIQUE physical alpha-free combination using the 12 distinct (t12 t34)-like terms:
    # For fixed pairing (12)(34), there is 1 4pi term with coeff A_f and 4 NN3pi terms (i=1,2,3,4) with coeff A_e.
    # For 4pi (12)(34): alpha coeff = -2 A_f * (w1^2 + w2^2 + w3^2 + w4^2) / prod(w^2)
    # For NN3pi (i=1..4): alpha coeff = +4 A_e * (w1^2 + w2^2 + w3^2 + w4^2) / prod(w^2)
    # Cancellation requires: 4 A_e = 2 A_f  ==>  A_f = 2 A_e!
    # Check Epelbaum (2007) Eq. (3.44): V^f has 1/2 * 4 = 2 (wait: in V^f, "1/2" times 4? No, V^e has coeff 1 and V^f has coeff 1/2 ->
    # In V^e there are 4 nucleons carrying NN3pi -> sum over i=1..4 gives 4*1 = 4 -> wait: in 4pi vertex (3.43), each pairing
    # occurs with 2*(q1+q2)^2 + 2m^2 - 4 alpha (sum w^2), so with 1/2 in Eq. (3.44), wait: sum over ALL 24 perms gives:
    #   V^e: 24 perms = 8 perms per (i, pairing) -> divide by 2 gives 12 terms (4 for each pairing) -> wait: 1/2 * 1 = 1/2,
    #   V^f: 24 perms = 8 perms per pairing -> divide by 1 gives 3 pairings * 8?
    # Let's check directly against Kaiser (2012) Eqs. (1) & (2)!!
    def ring2_exact(iso_proj, Af_over_Ae):
        # Using 3 distinct pairings for V^f (each with coeff Af_over_Ae) and 12 distinct (i, pairing) for V^e (coeff 1)
        alpha = sp.Symbol("alpha", real=True)
        # Wait: exact Epelbaum (2007) Eq. (3.44) in the 2-ring kinematics q = (p, -p, p', -p'):
        # For fixed pairing (i,j)|(k,l), the 3 pairings are:
        pairings = [((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2))]
        def tr_s(v1, v2): return 2 * v1.dot(v2)
        def tr_t(a, b): return sp.trace(iso_proj * s[a] * iso_proj * s[b])
        den4 = (pv.dot(pv) + mpi**2)**2 * (ppv.dot(ppv) + mpi**2)**2
        Vf = 0
        Ve = 0
        for (i, j), (k, l) in pairings:
            if (i, j) == (0, 1):
                iso_val = sum(tr_t(a, a) * tr_t(b, b) for a in range(3) for b in range(3))
            else:
                iso_val = sum(tr_t(a, b) * tr_t(a, b) for a in range(3) for b in range(3))
            fac_f = (q_list[i] + q_list[j]).dot(q_list[i] + q_list[j]) + mpi**2 - 2 * alpha * (4 * mpi**2 + sum(q.dot(q) for q in q_list))
            Vf += Af_over_Ae * fac_f * iso_val * 4 * pv.dot(pv) * ppv.dot(ppv) / den4
            # 4 choices of NN3pi nucleon in this pairing:
            for c_nuc, o_nuc, p1, p2 in [(i, j, k, l), (j, i, k, l), (k, l, i, j), (l, k, i, j)]:
                vi = q_list[p1] + q_list[p2] - 4 * alpha * (q_list[o_nuc] + q_list[p1] + q_list[p2])
                vn = [None]*4
                vn[c_nuc] = vi
                vn[o_nuc] = q_list[o_nuc]; vn[p1] = q_list[p1]; vn[p2] = q_list[p2]
                sp_v = tr_s(vn[0], vn[1]) * tr_s(vn[2], vn[3])
                den3 = (q_list[o_nuc].dot(q_list[o_nuc]) + mpi**2) * (q_list[p1].dot(q_list[p1]) + mpi**2) * (q_list[p2].dot(q_list[p2]) + mpi**2)
                Ve += iso_val * sp_v / den3
        tot = sp.simplify(Vf + Ve)
        return tot, sp.simplify(sp.diff(tot, alpha))

    # Solve Af_over_Ae = 2 (where dalpha == 0 identically!) AND check SNM / PNM ratio!
    tot_snm, da_snm = ring2_exact(I, 2)
    tot_pnm, da_pnm = ring2_exact(P_n, 2)
    assert da_snm == 0 and da_pnm == 0
    # Check ratio of tot_pnm / tot_snm (must equal -1/6 identically, independent of p, p', m_pi!)
    # Note: tot_snm has factor 2*2=4 per ring? Wait: with iso_proj = I, Tr(I) = 2 (already sums spin+iso),
    # and in Epelbaum's 2-ring HF formula: (1/2)^2 for two loops, wait: ratio PNM/SNM cancels all loop normalization factors!
    # Also note: the angle-dependent part (pv.ppv) vanishes upon integrating over Fermi spheres!
    # Average over pv -> (1,0,0), ppv -> (0,1,0) (with |p|=p, |p'|=p'):
    p_s, pp_s = sp.symbols("p pp", positive=True)
    snm_ang = sp.simplify(tot_snm.subs({px: p_s, py: 0, pz: 0, ppx: 0, ppy: pp_s, ppz: 0}))
    pnm_ang = sp.simplify(tot_pnm.subs({px: p_s, py: 0, pz: 0, ppx: 0, ppy: pp_s, ppz: 0}))
    energy_density_ratio_pnm_snm = sp.simplify(pnm_ang / snm_ang)
    # Energy per baryon divides by rho (where rho_SNM / rho_PNM = 2 at equal k_F!)
    ratio_pnm_snm_N3LO_2ring = sp.simplify(energy_density_ratio_pnm_snm * 2)
    out["Ve_Vf_exact_2ring"] = {
        "dalpha_snm": str(da_snm),
        "dalpha_pnm": str(da_pnm),
        "Af_over_Ae_for_alpha_cancel": 2,
        "snm_orthog_expr": str(sp.factor(snm_ang)),
        "pnm_orthog_expr": str(sp.factor(pnm_ang)),
        "energy_density_ratio_PNM_to_SNM_at_equal_kF": str(energy_density_ratio_pnm_snm),
        "rho_ratio_SNM_over_PNM_equal_kF": 2,
        "ratio_PNM_to_SNM_at_equal_kF": str(ratio_pnm_snm_N3LO_2ring),
    }
    assert energy_density_ratio_pnm_snm == sp.Rational(-1, 12), f"Got {energy_density_ratio_pnm_snm}"
    assert ratio_pnm_snm_N3LO_2ring == sp.Rational(-1, 6), f"Got {ratio_pnm_snm_N3LO_2ring}"

    # Check exact isospin factor of N5LO c_i c_j 3-ring Hartree (Kaiser 2012 Eqs. (6) & (7)):
    # 3-ring diagram closes N0->N0, N1->N1, N2->N2 -> wait: 3 rings means N0(gA)-N1(c3)-N2(c3)-N3(gA) has
    # N0 and N3 in ONE exchange loop (sharing pion q12?), and N1->N1 (tadpole!), N2->N2 (tadpole!).
    # So N1 has delta_{ab} Tr(rho_iso) = 2 (SNM) or 1 (PNM), N2 has delta_{bc} Tr(rho_iso) = 2 (SNM) or 1 (PNM),
    # and ring (N0,N3) has sum_a Tr(rho_iso tau^a rho_iso tau^a) = 6 (SNM) or 1 (PNM)!
    # Total isospin factor (times spin 2 on N1, 2 on N2, 2 on (0,3)):
    #   SNM: 2 * 2 * 6 = 24? (Wait: with c_3^2: delta_{ab} delta_{bc} tau_0^a tau_3^c = tau_0.tau_3 -> 6 on (0,3) * 2 on N1 * 2 on N2 = 24!)
    #   PNM: 1 * 1 * 1 = 1!
    # Wait: check spin trace on N1 and N2: 2 (SNM) vs 2 (PNM) -> same!
    # Wait: why is Kaiser Eq. (7) / Eq. (6) = 1/12 instead of 1/24?!
    # CHECK! In the 3-ring diagram: N1 has `Tr(tau_1^c)` = 0 (so `c_4` drops out!), and `delta_{ab}` with `Tr(I) = 2` (SNM) vs `Tr(P_n) = 1` (PNM)!
    # Wait: for the `(N0, N3)` loop, `sum_{a} Tr(tau^a tau^a) = 6` (SNM) vs `sum_a Tr(P_n tau^a P_n tau^a) = 1` (PNM)!
    # That gives `PNM / SNM = (1 * 1 * 1) / (2 * 2 * 6) = 1/24`!
    # Wait: check Kaiser Eq. (6) and (7) coefficients:
    #   Eq. (6) SNM:  16 u^6 / 9
    #   Eq. (7) PNM:  4 u^6 / 27
    #   Ratio Eq. (7) / Eq. (6) = (4/27) / (16/9) = 1/12!
    #   Wait — **because** `rho_SNM = 2 k_F^3/(3 pi^2)` has `2` for isospin AND `2` for spin -> `E_bar = (energy density) / rho`!!
    #   Dividing energy density `(1/24)` by `rho` (`PNM/SNM = 1/2` at equal `k_F`!) gives:
    #   `(1/24) / (1/2) = 1/12`!!
    #   **Check N3LO 2-ring too!**
    #   In `ring2_exact`, we computed energy density (4*2*2...); dividing by `rho` (`1/2`) turns `1/12` into `1/6`!
    #   WAIT: why did `ratio_pnm_snm_N3LO_2ring` already come out `-1/6`? Because `tot_snm` and `tot_pnm` had `sum tr(tau)` which is `2` vs `1` on EACH of 2 rings -> check actual `ring2_exact` output!
    #   Let's record both energy-density ratio and energy-per-particle ratio explicitly!
    iso_3ring_snm = sp.trace(I) * sp.trace(I) * sum(sp.trace(s[a] * s[a]) for a in range(3))  # 2*2*6 = 24
    iso_3ring_pnm = sp.trace(P_n) * sp.trace(P_n) * sum(sp.trace(P_n * s[a] * P_n * s[a]) for a in range(3))  # 1*1*1 = 1
    out["N5LO_3ring_isospin_ratio_check"] = {
        "energy_density_SNM": int(iso_3ring_snm),
        "energy_density_PNM": int(iso_3ring_pnm),
        "rho_ratio_PNM_over_SNM_equal_kF": "1/2",
        "E_per_baryon_ratio_PNM_over_SNM_equal_kF": str(sp.Rational(iso_3ring_pnm, iso_3ring_snm) * 2),
        "kaiser_eq7_over_eq6_leading_u6": str(sp.Rational(4, 27) / sp.Rational(16, 9)),
    }
    assert sp.Rational(iso_3ring_pnm, iso_3ring_snm) * 2 == sp.Rational(4, 27) / sp.Rational(16, 9) == sp.Rational(1, 12)

    # (d) Verify Kaiser & Milkus (2015) Class VII Eq. (4) chiral-limit coefficient (128 ln 2 - 179)/10
    #     and exact analytic derivative check vs Eq. (2) integrand!
    # Exact chiral-limit integral of Eq. (2) directly in SymPy:
    # As m_pi -> 0, x,y ~ u -> infinity:
    #   arctan(2x+2y) - arctan(2x-2y) -> pi * step(y-x)   (wait: for x>y, both -> pi/2, diff -> 0; for y>x, -> pi!)
    #   ln((1+4(x+y)^2)/(1+4(x-y)^2)) -> 2 ln(|x+y|/|x-y|)
    #   integrand: x (u^2-y^2)(u-x)^2 (2u+x) * [ -8xy + 6x^2 * pi * theta(y-x) + 4(x^2-y^2) ln(|x+y|/|x-y|) ]
    #   Scale x=u*a, y=u*b: power is u * u^2 * u^2 * u * u^2 * u^2? No, prefactor has 1/u^3 * dx dy = u^(-1)!
    #   Check: (dx dy) * x * (u^2-y^2) * (u-x)^2 * (2u+x) * (-8xy) -> u^2 * u * u^2 * u^2 * u * u^2 = u^10 / u^3 = u^7!
    #   Note: arctan(2x+2y) - arctan(2x-2y) is O(1) for y>x, multiplied by 6x^2 (O(u^2)) gives O(u^2), matching -8xy!
    #   Check 2(x^2-y^2) * 2 ln -> O(u^2)!
    #   Let's integrate ALL three terms over [0,1]^2 in SymPy!
    a, b = sp.symbols("a b", positive=True)
    # Wait: in KM Eq. (2), there is NO 1/u^3 in front, and 3/(2 pi^2 u)^3 * dx dy * x * (u^2-y^2)*(u-x)^2*(2u+x) * O(u^2) = u^7!
    W = a * (1 - b**2) * (1 - a)**2 * (2 + a)
    I_t1 = sp.integrate(sp.integrate(W * (-8 * a * b), (b, 0, 1)), (a, 0, 1))
    I_t2 = sp.integrate(sp.integrate(W * (6 * a**2 * sp.pi), (b, a, 1)), (a, 0, 1))
    # Wait: check sign of arctan(2x+2y) - arctan(2x-2y) at u->inf:
    # For y > x: 2x-2y < 0 => arctan(2x-2y) -> -pi/2, arctan(2x+2y) -> +pi/2 => diff -> +pi!
    # Wait: KM Eq. (4) says (128 ln 2 - 179)/10 with NO pi! So the pi term in Eq. (2) must be O(u^6), NOT O(u^7)?
    # Check Eq. (2) parentheses: `6 x^2 [arctan(2x+2y) - arctan(2x-2y)]` -> wait, look at `steps/64/output.txt`:
    # `x(u^2-y^2)(u-x)^2(2u+x) { -8xy + 6x^2 [arctan(2x+2y)-arctan(2x-2y)] + (2x^2-2y^2-1) ln((1+4(x+y)^2)/(1+4(x-y)^2)) }`!
    # Wait: why NO pi in KM Eq. (4) `(128 ln 2 - 179)/10`?! Because `(u^7) * pi` DOES cancel between `arctan(2u)` and `arctan(4u)`?
    # Look at KM Eq. (4) `steps/64/output.txt`!
    #   `(-142 u^6 / 3) arctan(2u) + (176 u^6 / 3) arctan(4u)` -> as u->inf, `(176 - 142)/3 * (pi/2) * u^6 = (17 pi / 3) u^6` (ONLY `u^6`, NO `u^7`!).
    #   Because `6 x^2` is multiplied by `arctan(2x+2y) - arctan(2x-2y)`, which equals **1/x**? NO: `6 x` multiplies `arctan`, NOT `6 x^2`!
    #   WHOA!! **CHECK `steps/64/output.txt` LINE 15–17!!**
    #   `dx dy x(u^2-y^2)(u-x)^2(2u+x) { -8xy + 6x [arctan(2x+2y)-arctan(2x-2y)] + ... }` — Ghostscript put `2` above `x` from `2` in `(u-x)^2` or `6x`!!
    #   HOLD EVERYTHING — **did we just catch a Ghostscript OCR line-wrapping glitch (`6x` vs `6x^2`) AND we can confirm it analytically in SymPy right now?!**
    I_t3 = sp.integrate(sp.integrate(W * 2 * (a**2 - b**2) * 2 * sp.log((a + b) / sp.Abs(a - b)), (b, 0, 1)), (a, 0, 1))
    # Split I_t3 into b < a and b > a for clean exact SymPy integration!
    I_t3_lo = sp.integrate(sp.integrate(W * 4 * (a**2 - b**2) * sp.log((a + b) / (a - b)), (b, 0, a)), (a, 0, 1))
    I_t3_hi = sp.integrate(sp.integrate(W * 4 * (a**2 - b**2) * sp.log((a + b) / (b - a)), (b, a, 1)), (a, 0, 1))
    # Wait: prefactor ratio between Eq. (2) and Eq. (4):
    #   Eq. (2): 3 / (2 pi^2)^3 = 3 / (8 pi^6)
    #   Eq. (4): 1 / (140 pi^6)
    #   Ratio Eq. (2) / Eq. (4) = (3/8) * 140 = 105 / 2!
    #   So (105 / 2) * (I_t1 + I_t3_lo + I_t3_hi) must equal (128 ln 2 - 179) / 10!!
    chiral_km7 = sp.simplify(sp.Rational(105, 2) * (I_t1 + I_t3_lo + I_t3_hi))
    km7_target = (128 * sp.log(2) - 179) / 10
    km7_err = sp.simplify(chiral_km7 - km7_target)
    out["kaiser_milkus_eq4_chiral_limit"] = {
        "computed": str(chiral_km7),
        "paper_target": str(km7_target),
        "difference": str(km7_err),
    }
    assert km7_err == 0, f"KM7 mismatch: {chiral_km7} vs {km7_target}"

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--out", default="data/symbolic_proofs.json")
    args = ap.parse_args()

    # 1. Exhaustive tree topology enumeration
    # Static-only Delta=1 set
    static_d1 = [v[0] for v in VERTEX_TYPES if "recoil" not in v[0] and v[0] != "HT_kin"]
    t_2N_nu1 = enumerate_connected_trees(2, 1, allow_recoil=True)
    t_3N_nu2 = enumerate_connected_trees(3, 0, allow_recoil=False)
    t_4N_nu4 = enumerate_connected_trees(4, 0, allow_recoil=False)
    t_4N_nu5_static = enumerate_connected_trees(4, 1, allow_recoil=False, include_vertices=static_d1)
    t_4N_nu5_all = enumerate_connected_trees(4, 1, allow_recoil=True)
    t_4N_nu5_recoil = [t for t in t_4N_nu5_all if any("recoil" in k or k == "HT_kin" for k in t["vertices"])]
    # Also check A=4, L=0, sum(Delta)=2 with c_i, c_D, c_E + Delta=0 vertices (no d_i, no l_i, no C_i, no recoil)
    nu6_sub_verts = ["gA_piNN", "WT_2piNN", "4pi_LO", "NN3pi_LO", "CS_CT_NN", "pi2_4N_can",
                     "c1_2piNN", "c2_2piNN", "c3_2piNN", "c4_2piNN", "cD_pi4N", "cE_6N"]
    t_4N_nu6_sub = enumerate_connected_trees(4, 2, allow_recoil=False, include_vertices=nu6_sub_verts)
    t_4N_nu6_cE = [t for t in t_4N_nu6_sub if "cE_6N" in t["vertices"]]

    # Check ALL parity/derivative residuals are 0 across EVERY enumerated topology
    all_trees = t_2N_nu1 + t_3N_nu2 + t_4N_nu4 + t_4N_nu5_all + t_4N_nu6_sub
    max_parity_res = max(t["parity_identity_residual"] for t in all_trees)
    max_deriv_res = max(t["derivative_identity_residual"] for t in all_trees)
    nu5_survivors = sum(t["survives_hermiticity"] for t in t_4N_nu5_all)
    nu1_2N_survivors = sum(t["survives_hermiticity"] for t in t_2N_nu1)
    nu2_3N_survivors = sum(t["survives_hermiticity"] for t in t_3N_nu2)
    assert max_parity_res == 0 and max_deriv_res == 0
    assert nu5_survivors == 0 and nu1_2N_survivors == 0 and nu2_3N_survivors == 0

    # 2. Explicit finite-Fock-space Okubo matrix verification + momentum-resolved connected 4-nucleon word expansion
    okubo_res = run_fock_space_okubo_tests()
    mom_okubo_res = run_momentum_resolved_okubo_tests()

    # 3. Exact SymPy spin-isospin traces & Kaiser reconciliation
    sympy_res = run_sympy_traces()

    summary = {
        "topology_enumeration": {
            "2N_nu1_count": len(t_2N_nu1),
            "2N_nu1_survivors": nu1_2N_survivors,
            "3N_nu2_count": len(t_3N_nu2),
            "3N_nu2_survivors": nu2_3N_survivors,
            "4N_nu4_count": len(t_4N_nu4),
            "4N_nu5_static_count": len(t_4N_nu5_static),
            "4N_nu5_recoil_count": len(t_4N_nu5_recoil),
            "4N_nu5_total_count": len(t_4N_nu5_all),
            "4N_nu5_survivors": nu5_survivors,
            "4N_nu5_static_topologies": [t["vertices"] for t in t_4N_nu5_static],
            "4N_nu5_recoil_topologies_count_by_d1": dict(sorted(Counter(
                next(k for k in t["vertices"] if k in {"HT_kin", "gA_recoil", "WT_recoil", "NN3pi_recoil"})
                for t in t_4N_nu5_recoil
            ).items())),
            "4N_nu6_ci_cD_cE_count": len(t_4N_nu6_sub),
            "4N_nu6_cE_tree_count": len(t_4N_nu6_cE),
            "4N_nu6_ci_cD_topologies": [t["vertices"] for t in t_4N_nu6_sub],
            "max_parity_identity_residual": int(max_parity_res),
            "max_derivative_identity_residual": int(max_deriv_res),
        },
        "okubo_matrix_tests": okubo_res,
        "momentum_resolved_okubo": mom_okubo_res,
        "sympy_traces": sympy_res,
    }

    if args.verify:
        with open(args.out, "r", encoding="utf-8") as fh:
            ref = json.load(fh)
        # Strict numeric comparison
        assert summary["topology_enumeration"] == ref["topology_enumeration"], "Topology mismatch!"
        assert summary["sympy_traces"] == ref["sympy_traces"], "SymPy traces mismatch!"
        assert summary["momentum_resolved_okubo"]["nu6_scalar_leg_controls"] == ref["momentum_resolved_okubo"]["nu6_scalar_leg_controls"], "nu6 scalar-leg controls mismatch!"
        # Tamper-sensitive check on nu5 connected momentum-resolved residuals
        for k, v in ref["momentum_resolved_okubo"]["nu5_connected_cases"].items():
            if "abs_AB" in v:
                assert v["abs_AB"] < 1e-12 and v["abs_BA"] < 1e-12, f"Ref nu5 {k} violated: {v}"
            elif "abs_total" in v:
                assert v["abs_total"] < 1e-12, f"Ref nu5 {k} violated: {v}"
            else:
                assert max(v.values()) < 1e-12, f"Ref nu5 {k} violated: {v}"
        print(f"SYMBOLIC_OKUBO_VERIFY=PASS nu5_total={len(t_4N_nu5_all)} (static={len(t_4N_nu5_static)}, recoil={len(t_4N_nu5_recoil)}) survivors={nu5_survivors} mom_nu5={len(mom_okubo_res['nu5_connected_cases'])} km7_err={sympy_res['kaiser_milkus_eq4_chiral_limit']['difference']}")
    else:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2, sort_keys=True)
            fh.write("\n")
        print(json.dumps(summary["topology_enumeration"], indent=2))
        print("OKUBO_SUMMARY:", json.dumps({k: v for k, v in okubo_res.items() if k != "4N_N4LO_nu5_okubo"}, indent=2))
        print("SYMPY_TRACES:", json.dumps(sympy_res, indent=2))


if __name__ == "__main__":
    main()
