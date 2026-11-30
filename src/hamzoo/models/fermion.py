"""Fermionic models mapped to qubits with the Jordan-Wigner transformation.

The Jordan-Wigner map is implemented here from scratch (no OpenFermion), so that
OpenFermion can serve as an independent cross-check in the verification suite.
    a_p = Z_0 ... Z_{p-1} (X_p + i Y_p) / 2
"""
from __future__ import annotations

import math

import numpy as np

from ..pauli import PauliSum, pauli_product


# ---------------------------------------------------------------------- Jordan-Wigner core
def _ladder(p, dagger):
    zs = {k: "Z" for k in range(p)}
    s = -1j if dagger else 1j
    return [(0.5, {**zs, p: "X"}), (0.5 * s, {**zs, p: "Y"})]

def _mul(A, B):
    out = []
    for ca, pa in A:
        for cb, pb in B:
            ph, P = pauli_product(pa, pb)
            out.append((ca * cb * ph, P))
    return out

def fermion_term(ops):
    """Jordan-Wigner image of a product of ladder operators, ops = [(mode, dagger), ...]."""
    acc = [(1.0, {})]
    for p, d in ops:
        acc = _mul(acc, _ladder(p, d))
    return acc

class FermionHamiltonian:
    """Accumulates terms c * prod(ladder ops) and maps them to a PauliSum."""

    def __init__(self, n_modes):
        self.n, self.pairs, self.constant = n_modes, [], 0.0

    def add(self, coeff, ops):
        if not ops:
            self.constant += coeff
            return self
        for c, P in fermion_term(ops):
            self.pairs.append((coeff * c, list(P.items())))
        return self

    def hop(self, t, p, q):
        """t (a+_p a_q + a+_q a_p)."""
        return self.add(t, [(p, True), (q, False)]).add(t, [(q, True), (p, False)])

    def number(self, e, p):
        return self.add(e, [(p, True), (p, False)])

    def density_density(self, v, p, q):
        return self.add(v, [(p, True), (p, False), (q, True), (q, False)])

    def to_pauli(self):
        return PauliSum.from_pairs(self.n, self.pairs, self.constant)


# ---------------------------------------------------------------------- lattices
def chain_bonds(L, periodic=False):
    b = [(i, i + 1) for i in range(L - 1)]
    if periodic and L > 2:
        b.append((L - 1, 0))
    return b

def square_bonds(Lx, Ly, periodic=False):
    idx = lambda x, y: x + Lx * y
    b = []
    for y in range(Ly):
        for x in range(Lx):
            if x + 1 < Lx or (periodic and Lx > 2): b.append((idx(x, y), idx((x + 1) % Lx, y)))
            if y + 1 < Ly or (periodic and Ly > 2): b.append((idx(x, y), idx(x, (y + 1) % Ly)))
    return b


# ---------------------------------------------------------------------- Fermi-Hubbard
def hubbard(Lx, Ly=1, t=1.0, U=4.0, periodic=False, mu=0.0):
    """H = -t sum_<ij>,s (a+_is a_js + h.c.) + U sum_i n_iu n_id - mu sum n.
    Spin-interleaved qubit order: mode 2i = site i spin up, 2i+1 = spin down."""
    bonds = chain_bonds(Lx, periodic) if Ly == 1 else square_bonds(Lx, Ly, periodic)
    n_sites = Lx * Ly
    F = FermionHamiltonian(2 * n_sites)
    for i, j in bonds:
        for s in (0, 1):
            F.hop(-t, 2 * i + s, 2 * j + s)
    for i in range(n_sites):
        F.density_density(U, 2 * i, 2 * i + 1)
        if mu:
            F.number(-mu, 2 * i); F.number(-mu, 2 * i + 1)
    return F.to_pauli()

def hubbard_spin_groups(n_sites):
    return list(range(0, 2 * n_sites, 2)), list(range(1, 2 * n_sites, 2))


# ---------------------------------------------------------------------- SSH chain (spinless)
def ssh(n_cells, v=0.5, w=1.0):
    """Su-Schrieffer-Heeger chain: intra-cell hopping v, inter-cell hopping w (open)."""
    L = 2 * n_cells
    F = FermionHamiltonian(L)
    for i in range(L - 1):
        F.hop(-(v if i % 2 == 0 else w), i, i + 1)
    return F.to_pauli()

def ssh_hopping_matrix(n_cells, v=0.5, w=1.0):
    L = 2 * n_cells
    h = np.zeros((L, L))
    for i in range(L - 1):
        h[i, i + 1] = h[i + 1, i] = -(v if i % 2 == 0 else w)
    return h


# ---------------------------------------------------------------------- PPP pi-electron model
def _zigzag(n, short=1.35, long=1.46):
    pts, ang = [np.zeros(2)], math.radians(30)
    for k in range(n - 1):
        d = short if k % 2 == 0 else long
        a = ang if k % 2 == 0 else -ang
        pts.append(pts[-1] + d * np.array([math.cos(a), math.sin(a)]))
    return np.array(pts), [(k, k + 1) for k in range(n - 1)]

def _ring(n, r_bond=1.40):
    R = r_bond / (2 * math.sin(math.pi / n))
    pts = np.array([[R * math.cos(2 * math.pi * k / n), R * math.sin(2 * math.pi * k / n)] for k in range(n)])
    return pts, [(k, (k + 1) % n) for k in range(n)]

def _rectangle(a=1.55, b=1.35):
    return np.array([[0.0, 0.0], [a, 0.0], [a, b], [0.0, b]]), [(0, 1), (1, 2), (2, 3), (3, 0)]

def _naphthalene(r=1.40):
    hexa = lambda cx: [np.array([cx + r * math.cos(math.radians(30 + 60 * k)),
                                 r * math.sin(math.radians(30 + 60 * k))]) for k in range(6)]
    pts = hexa(0.0)
    for p in hexa(r * math.sqrt(3)):
        if min(np.linalg.norm(p - q) for q in pts) > 0.1:
            pts.append(p)
    pts = np.array(pts)
    bonds = [(i, j) for i in range(len(pts)) for j in range(i + 1, len(pts))
             if abs(np.linalg.norm(pts[i] - pts[j]) - r) < 0.05]
    return pts, bonds

PPP_GEOMETRY = {
    "ethylene": lambda: (np.array([[0.0, 0.0], [1.339, 0.0]]), [(0, 1)]),
    "allyl": lambda: _zigzag(3, 1.40, 1.40),
    "butadiene": lambda: _zigzag(4),
    "cyclobutadiene": lambda: _rectangle(),
    "hexatriene": lambda: _zigzag(6),
    "benzene": lambda: _ring(6),
    "naphthalene": lambda: _naphthalene(),
}

def ppp_parameters(molecule, U=11.13, ohno=14.397):
    pts, bonds = PPP_GEOMETRY[molecule]()
    n = len(pts)
    V = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i != j:
                V[i, j] = U / math.sqrt(1 + (U * np.linalg.norm(pts[i] - pts[j]) / ohno) ** 2)
    return pts, bonds, V

def ppp(molecule="butadiene", t=-2.4, U=11.13, site_energy=0.03, flip_z=True, ohno=14.397):
    """Pariser-Parr-Pople model with Ohno interaction (energies in eV, distances in Angstrom):

        H = t sum_<ij>,s (a+_is a_js + h.c.) + U sum_i n_iu n_id
            + sum_{i<j} V_ij (n_i - 1)(n_j - 1) + site_energy sum_{i,s} n_is

    Spin-block qubit order: qubits 0..n-1 = sites spin up, n..2n-1 = sites spin down.
    ``flip_z`` conjugates by X on every qubit (exchanging particles and holes), the
    convention of the PPPToolbox export; with the defaults the 2-site case reproduces
    the PPPToolbox ethylene Hamiltonian exactly.
    """
    pts, bonds, V = ppp_parameters(molecule, U, ohno)
    n = len(pts)
    q = lambda i, s: i + s * n
    F = FermionHamiltonian(2 * n)
    for i, j in bonds:
        for s in (0, 1):
            F.hop(t, q(i, s), q(j, s))
    for i in range(n):
        F.density_density(U, q(i, 0), q(i, 1))
        for s in (0, 1):
            F.number(site_energy, q(i, s))
    for i in range(n):                        # V (n_i - 1)(n_j - 1) = V (n_i n_j - n_i - n_j + 1)
        for j in range(i + 1, n):
            for s in (0, 1):
                for s2 in (0, 1):
                    F.density_density(V[i, j], q(i, s), q(j, s2))
                F.number(-V[i, j], q(i, s)); F.number(-V[i, j], q(j, s))
            F.add(V[i, j], [])
    H = F.to_pauli()
    if flip_z:
        H = PauliSum(H.n_qubits, [(-c if all(p == "Z" for _, p in o) and len(o) % 2 else c, o)
                                  for c, o in H.terms], H.constant)
    return H

def ppp_spin_groups(molecule):
    n = len(PPP_GEOMETRY[molecule]()[0])
    return list(range(n)), list(range(n, 2 * n))

def huckel_matrix(molecule, t=-2.4):
    pts, bonds = PPP_GEOMETRY[molecule]()
    h = np.zeros((len(pts), len(pts)))
    for i, j in bonds:
        h[i, j] = h[j, i] = t
    return h


# ---------------------------------------------------------------------- lattice Schwinger model
def schwinger(N=8, w=1.0, m=0.5, J=1.0, eps0=0.0):
    """Lattice Schwinger model (Kogut-Susskind staggered fermions, open boundaries,
    gauge field eliminated with Gauss's law), as in Martinez et al., Nature 534, 516 (2016):

        H = w sum_n (s+_n s-_{n+1} + h.c.) + (m/2) sum_n (-1)^n Z_n + J sum_{n<N} L_n^2,
        L_n = eps0 + (1/2) sum_{l<=n} (Z_l + (-1)^l).
    """
    pairs = []
    for n in range(N - 1):                    # s+ s- + h.c. = (XX + YY) / 2
        pairs += [(w / 2, [(n, "X"), (n + 1, "X")]), (w / 2, [(n, "Y"), (n + 1, "Y")])]
    for n in range(N):
        pairs.append((m / 2 * (-1) ** n, [(n, "Z")]))
    for n in range(N - 1):                    # L_n = a_n + (1/2) sum_{l<=n} Z_l
        a = eps0 + 0.5 * sum((-1) ** l for l in range(n + 1))
        pairs.append((J * a * a, []))
        for l in range(n + 1):
            pairs.append((J * a, [(l, "Z")]))
            for k in range(n + 1):
                pairs.append((J / 4, [(l, "Z"), (k, "Z")] if k != l else []))
    return PauliSum.from_pairs(N, pairs)
