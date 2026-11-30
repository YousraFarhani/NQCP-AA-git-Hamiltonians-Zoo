"""Spin-1/2 models written directly in Pauli operators (Pauli units: S = sigma / 2)."""
from __future__ import annotations

from ..pauli import PauliSum
from .fermion import chain_bonds, square_bonds


def _bonds(L, Ly=1, periodic=False):
    return chain_bonds(L, periodic) if Ly == 1 else square_bonds(L, Ly, periodic)


def ising(L, Ly=1, J=1.0, h=1.0, periodic=False):
    """Transverse-field Ising model  H = -J sum_<ij> Z_i Z_j - h sum_i X_i."""
    n = L * Ly
    pairs = [(-J, [(i, "Z"), (j, "Z")]) for i, j in _bonds(L, Ly, periodic)]
    pairs += [(-h, [(i, "X")]) for i in range(n)]
    return PauliSum.from_pairs(n, pairs)


def xxz(L, Ly=1, J=1.0, delta=1.0, h=0.0, periodic=False):
    """XXZ model  H = J sum_<ij> (X_i X_j + Y_i Y_j + delta Z_i Z_j) + h sum_i Z_i.
    delta = 1: Heisenberg; delta = 0: XY model. In spin units H = 4J sum S.S (delta = 1)."""
    n = L * Ly
    pairs = []
    for i, j in _bonds(L, Ly, periodic):
        pairs += [(J, [(i, "X"), (j, "X")]), (J, [(i, "Y"), (j, "Y")])]
        if delta:
            pairs.append((J * delta, [(i, "Z"), (j, "Z")]))
    if h:
        pairs += [(h, [(i, "Z")]) for i in range(n)]
    return PauliSum.from_pairs(n, pairs)


def j1j2_chain(L, J1=1.0, J2=0.5, periodic=True):
    """Frustrated J1-J2 Heisenberg chain; J2 = J1/2 is the Majumdar-Ghosh point."""
    pairs = []
    for d, J in ((1, J1), (2, J2)):
        for i in range(L if periodic else L - d):
            j = (i + d) % L
            pairs += [(J, [(i, p), (j, p)]) for p in "XYZ"]
    return PauliSum.from_pairs(L, pairs)


def toric_code(Lx, Ly):
    """Kitaev's toric code on an Lx x Ly torus, qubits on edges:
    H = - sum_v A_v - sum_p B_p with A_v = prod X (star), B_p = prod Z (plaquette)."""
    h = lambda x, y: (x % Lx) + Lx * (y % Ly)                 # horizontal edge right of (x, y)
    v = lambda x, y: Lx * Ly + (x % Lx) + Lx * (y % Ly)       # vertical edge above (x, y)
    pairs = []
    for y in range(Ly):
        for x in range(Lx):
            star = [h(x, y), h(x - 1, y), v(x, y), v(x, y - 1)]
            plaq = [h(x, y), h(x, y + 1), v(x, y), v(x + 1, y)]
            pairs.append((-1.0, [(e, "X") for e in star]))
            pairs.append((-1.0, [(e, "Z") for e in plaq]))
    return PauliSum.from_pairs(2 * Lx * Ly, pairs)


