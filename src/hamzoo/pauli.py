"""Pauli-sum representation used throughout the zoo.

A Hamiltonian is a list of terms ``(coeff, ops)`` where ``ops`` is a tuple of
``(qubit, 'X'|'Y'|'Z')`` pairs sorted by qubit. Identity terms are kept separately
as a constant. Qubit ``q`` is bit ``q`` of a computational-basis index
(little-endian, the Qiskit convention).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

_MUL = {("X", "X"): (1, None), ("Y", "Y"): (1, None), ("Z", "Z"): (1, None),
        ("X", "Y"): (1j, "Z"), ("Y", "X"): (-1j, "Z"), ("Y", "Z"): (1j, "X"),
        ("Z", "Y"): (-1j, "X"), ("Z", "X"): (1j, "Y"), ("X", "Z"): (-1j, "Y")}


def pauli_product(a: dict, b: dict):
    """Product of Pauli strings ``a * b`` given as {qubit: letter}; returns (phase, dict)."""
    phase, out = 1, dict(a)
    for q, p in b.items():
        if q not in out:
            out[q] = p
            continue
        ph, r = _MUL[(out[q], p)]
        phase *= ph
        if r is None:
            del out[q]
        else:
            out[q] = r
    return phase, out


@dataclass
class PauliSum:
    n_qubits: int
    terms: list = field(default_factory=list)      # [(float, tuple[(int, str), ...])]
    constant: float = 0.0

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_pairs(cls, n_qubits, pairs, constant=0.0, tol=1e-12):
        """Collect ``[(coeff, ops), ...]`` with possibly complex coefficients and repeated
        strings into a Hermitian PauliSum (raises if a coefficient stays imaginary)."""
        acc: dict = {}
        const = complex(constant)
        for c, ops in pairs:
            key = tuple(sorted((int(q), p) for q, p in ops if p != "I"))
            if not key:
                const += c
                continue
            acc[key] = acc.get(key, 0) + c
        terms = []
        for key, c in acc.items():
            if abs(c) < tol:
                continue
            if abs(np.imag(c)) > 1e-9 * max(1.0, abs(c)):
                raise ValueError(f"non-Hermitian coefficient {c} on {key}")
            terms.append((float(np.real(c)), key))
        if abs(np.imag(const)) > 1e-9:
            raise ValueError("non-Hermitian constant")
        terms.sort(key=lambda t: (len(t[1]), t[1]))
        return cls(n_qubits, terms, float(np.real(const)))

    def __add__(self, other: "PauliSum"):
        n = max(self.n_qubits, other.n_qubits)
        return PauliSum.from_pairs(n, self.terms + other.terms, self.constant + other.constant)

    def scaled(self, s):
        return PauliSum(self.n_qubits, [(s * c, o) for c, o in self.terms], s * self.constant)

    # ------------------------------------------------------------------ views
    def __len__(self):
        return len(self.terms)

    def masks(self):
        """Integer bit masks (x, z) per term; Y sets both bits."""
        xs, zs = [], []
        for _, ops in self.terms:
            x = z = 0
            for q, p in ops:
                if p in "XY": x |= 1 << q
                if p in "YZ": z |= 1 << q
            xs.append(x); zs.append(z)
        return xs, zs

    def coeffs(self):
        return np.array([c for c, _ in self.terms])

    def one_norm(self):
        return float(np.abs(self.coeffs()).sum())

    def as_list(self):
        """Plain ``[(coeff, [(q, 'P'), ...]), ...]`` (the format used by rotation_selector)."""
        return [(c, [tuple(x) for x in ops]) for c, ops in self.terms]

    def to_dict(self):
        return {"n_qubits": self.n_qubits, "constant": self.constant,
                "terms": [[c, ["".join(f"{p}{q}" for q, p in ops)]] for c, ops in self.terms]}

    def to_openfermion_string(self):
        lines = [f"{self.constant:+.16e} []"] if self.constant else []
        lines += [f"{c:+.16e} [{' '.join(f'{p}{q}' for q, p in ops)}]" for c, ops in self.terms]
        return " +\n".join(lines)

    def to_qiskit(self):
        from qiskit.quantum_info import SparsePauliOp
        lst = [("".join(p for _, p in ops), [q for q, _ in ops], c) for c, ops in self.terms]
        if self.constant:
            lst.append(("", [], self.constant))
        return SparsePauliOp.from_sparse_list(lst, num_qubits=self.n_qubits)

    # ------------------------------------------------------------------ matrices
    def matrix(self, basis=None):
        """Sparse matrix in the computational basis, or restricted to ``basis``
        (sorted array of basis indices spanning an invariant subspace).

        Terms with the same X pattern map every basis state to the same target, so their
        amplitudes are summed per pattern first; in a sector, any amplitude that leaves the
        sector must then vanish, which is checked."""
        full = basis is None
        b = np.arange(2**self.n_qubits, dtype=np.int64) if full else np.asarray(basis, dtype=np.int64)
        dim = len(b)
        xs, zs = self.masks()
        by_x: dict = {}
        for (c, _), x, z in zip(self.terms, xs, zs):
            by_x.setdefault(x, []).append((c, z, bin(x & z).count("1")))
        M = sp.csr_matrix((dim, dim), dtype=complex)
        rows, cols, vals, held = [], [], [], 0
        for x, items in by_x.items():
            amp = np.zeros(dim, dtype=complex)
            for c, z, ny in items:
                amp += (c * (1j ** ny)) * (1.0 - 2.0 * (np.bitwise_count(b & z) & 1))
            tgt = b ^ x
            if full:
                pos, ok = tgt, None
            else:
                pos = np.searchsorted(b, tgt)
                pos[pos >= dim] = 0
                ok = b[pos] == tgt
                if not ok.all():
                    if np.abs(amp[~ok]).max(initial=0.0) > 1e-9:
                        raise ValueError("the Hamiltonian does not conserve this sector")
                    pos, amp_k, col = pos[ok], amp[ok], np.nonzero(ok)[0]
                else:
                    amp_k, col = amp, np.arange(dim)
            if full:
                amp_k, col = amp, np.arange(dim)
            nz = np.abs(amp_k) > 0
            rows.append(pos[nz]); cols.append(col[nz]); vals.append(amp_k[nz]); held += int(nz.sum())
            if held > 4_000_000:
                M = M + sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                                      shape=(dim, dim))
                rows, cols, vals, held = [], [], [], 0
        if self.constant:
            rows.append(np.arange(dim)); cols.append(np.arange(dim)); vals.append(np.full(dim, self.constant, complex))
        if vals:
            M = M + sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                                  shape=(dim, dim))
        return M

    def expectation_basis_state(self, index: int):
        """<b|H|b> for a computational basis state (only diagonal Z strings contribute)."""
        e = self.constant
        for c, ops in self.terms:
            if all(p == "Z" for _, p in ops):
                e += c * (-1) ** sum((index >> q) & 1 for q, _ in ops)
        return e


# ---------------------------------------------------------------------- sectors and ED
def sector_basis(n_qubits, groups):
    """Basis indices with a fixed number of 1s inside each qubit group.

    ``groups`` is a list of (qubits, count); e.g. spin-up and spin-down orbitals with
    their electron numbers, or all qubits with a magnetisation sector."""
    idx = np.arange(2**n_qubits, dtype=np.int64)
    keep = np.ones(len(idx), dtype=bool)
    for qubits, count in groups:
        m = 0
        for q in qubits: m |= 1 << q
        keep &= np.bitwise_count(idx & m) == count
    return idx[keep]


def ground_energy(H: PauliSum, basis=None, k=1):
    """Lowest eigenvalue(s), in the full space or an invariant sector."""
    M = H.matrix(basis)
    dim = M.shape[0]
    if dim <= 3000:
        w = np.linalg.eigvalsh(M.toarray())
        return w[:k] if k > 1 else float(w[0])
    from scipy.sparse.linalg import eigsh
    w = eigsh(M, k=max(k, 1), which="SA", tol=1e-12)[0]
    w.sort()
    return w[:k] if k > 1 else float(w[0])


def is_hermitian_check(H: PauliSum, tol=1e-12):
    return all(abs(np.imag(c)) < tol for c, _ in H.terms)
