"""Models without spatial structure: SYK and random Pauli sums."""
from __future__ import annotations

import itertools
import math

import numpy as np

from ..pauli import PauliSum, pauli_product


def majorana_string(k):
    """Jordan-Wigner Majorana gamma_k as {qubit: letter}: gamma_{2j} = Z..Z X_j, gamma_{2j+1} = Z..Z Y_j."""
    j, s = divmod(k, 2)
    d = {i: "Z" for i in range(j)}
    d[j] = "X" if s == 0 else "Y"
    return d


def syk_couplings(n_majorana, J=1.0, seed=0):
    rng = np.random.default_rng(seed)
    sigma = math.sqrt(6 * J**2 / n_majorana**3)                # <J_abcd^2> = 3! J^2 / N^3
    return {abcd: rng.normal(0, sigma) for abcd in itertools.combinations(range(n_majorana), 4)}


def syk(n_majorana=8, J=1.0, seed=0):
    """Sachdev-Ye-Kitaev model  H = sum_{a<b<c<d} J_abcd gamma_a gamma_b gamma_c gamma_d,
    gamma_a^2 = 1, with Gaussian couplings of variance 3! J^2 / N^3 (Maldacena-Stanford)."""
    assert n_majorana % 2 == 0
    pairs = []
    for abcd, Jc in syk_couplings(n_majorana, J, seed).items():
        ph, P = 1, {}
        for k in abcd:
            p2, P = pauli_product(P, majorana_string(k)); ph *= p2
        pairs.append((Jc * ph, list(P.items())))
    return PauliSum.from_pairs(n_majorana // 2, pairs)


def random_pauli(n=12, L=120, max_weight=4, seed=0):
    """Random Pauli sum: L terms with weight 1..max_weight on random qubits, normal coefficients."""
    rng = np.random.default_rng(seed)
    pairs = []
    for _ in range(L):
        w = int(rng.integers(1, max_weight + 1))
        qs = rng.choice(n, w, replace=False)
        pairs.append((float(rng.normal()), [(int(q), "XYZ"[rng.integers(3)]) for q in qs]))
    return PauliSum.from_pairs(n, pairs)
