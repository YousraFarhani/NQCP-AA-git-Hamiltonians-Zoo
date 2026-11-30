"""Independent reference solvers used to verify the zoo.

None of these functions reads a PauliSum: each one starts from the physical model
(couplings, lattices, couplings tensors) so that it checks the qubit Hamiltonian
through a different code path.
"""
from __future__ import annotations

import itertools
import math

import numpy as np


def free_fermion_ground_energy(h, constant=0.0):
    """Number-conserving quadratic H = sum_ij h_ij a+_i a_j + const: fill all negative levels."""
    e = np.linalg.eigvalsh(h)
    return float(constant + e[e < 0].sum())


def free_fermion_fixed_n(h, n_particles, constant=0.0):
    e = np.sort(np.linalg.eigvalsh(h))
    return float(constant + e[:n_particles].sum())


def majorana_ground_energy(M, constant=0.0):
    """H = (i/4) sum_ab M_ab g_a g_b with real antisymmetric M: E_0 = -(1/4) sum |eig(iM)|."""
    w = np.linalg.eigvalsh(1j * M)
    return float(constant - 0.25 * np.abs(w).sum())


def tfim_chain_majorana(L, J=1.0, h=1.0):
    """Open transverse-field Ising chain -J sum ZZ - h sum X as Majoranas (Pfeuty 1970).
    After a Hadamard on every site: -h Z_j = i h a_j b_j and -J X_j X_{j+1} = i J b_j a_{j+1}."""
    M = np.zeros((2 * L, 2 * L))
    a, b = (lambda j: 2 * j), (lambda j: 2 * j + 1)
    for j in range(L):
        M[a(j), b(j)] += 2 * h; M[b(j), a(j)] -= 2 * h
    for j in range(L - 1):
        M[b(j), a(j + 1)] += 2 * J; M[a(j + 1), b(j)] -= 2 * J
    return M


def xy_chain_hopping(L, J=1.0):
    """Open XY chain J sum (XX + YY) = 2J sum (a+_i a_{i+1} + h.c.) (Lieb-Schultz-Mattis 1961)."""
    h = np.zeros((L, L))
    for i in range(L - 1):
        h[i, i + 1] = h[i + 1, i] = 2 * J
    return h


def bethe_xxx_ground_energy(N, tol=1e-14, max_iter=200000):
    """Ground-state energy of the periodic spin-1/2 Heisenberg ring sum S_n . S_{n+1}
    (J = 1, N even) from the Bethe ansatz (Bethe 1931), logarithmic form:
        N arctan(2 l_j) = pi I_j + sum_k arctan(l_j - l_k),  I_j = -(M-1)/2 .. (M-1)/2,
        E = N/4 - sum_j 2 / (1 + 4 l_j^2),  M = N/2.
    """
    M = N // 2
    I = np.arange(M) - (M - 1) / 2
    lam = 0.5 * np.tan(np.pi * I / N)
    for _ in range(max_iter):
        new = 0.5 * np.tan((np.pi * I + np.arctan(lam[:, None] - lam[None, :]).sum(axis=1)) / N)
        if np.max(np.abs(new - lam)) < tol:
            lam = new
            break
        lam = 0.5 * lam + 0.5 * new
    return float(N / 4 - (2 / (1 + 4 * lam**2)).sum())


def hubbard_dimer_energy(t=1.0, U=4.0):
    """Two-site Hubbard model at half filling, S_z = 0: E_0 = (U - sqrt(U^2 + 16 t^2)) / 2."""
    return (U - math.sqrt(U * U + 16 * t * t)) / 2


def gamma_matrices(n_majorana):
    """Majorana operators as dense matrices from explicit Kronecker products."""
    I2 = np.eye(2); X = np.array([[0, 1], [1, 0]]); Y = np.array([[0, -1j], [1j, 0]]); Z = np.diag([1, -1])
    nq = n_majorana // 2
    def kron_list(ops):               # qubit 0 = least significant = rightmost factor
        out = np.array([[1.0]])
        for op in reversed(ops):
            out = np.kron(out, op)
        return out
    g = []
    for k in range(n_majorana):
        j, s = divmod(k, 2)
        ops = [Z] * j + [X if s == 0 else Y] + [I2] * (nq - j - 1)
        g.append(kron_list(ops))
    return g


def syk_dense(couplings, n_majorana):
    g = gamma_matrices(n_majorana)
    H = np.zeros_like(g[0], dtype=complex)
    for (a, b, c, d), J in couplings.items():
        H += J * g[a] @ g[b] @ g[c] @ g[d]
    return H


def schwinger_diagonal(N, m=0.5, J=1.0, eps0=0.0):
    """Diagonal (mass + electric) energy of every basis state from the electric fields
    L_n = eps0 + sum_{l<=n} (Z_l + (-1)^l) / 2, computed state by state."""
    out = np.empty(2**N)
    for idx in range(2**N):
        z = [1 - 2 * ((idx >> l) & 1) for l in range(N)]
        e = sum(m / 2 * (-1) ** n * z[n] for n in range(N))
        L = eps0
        for n in range(N - 1):
            L += (z[n] + (-1) ** n) / 2
            e += J * L * L
        out[idx] = e
    return out
