"""Symbolic hygiene and symmetry audit for any qubit Hamiltonian.

The audit works on the Pauli strings directly, so it costs O(terms x weight) and needs no
matrices: it applies to 100-qubit operators as easily as to 4-qubit ones. It is meant for
Hamiltonians that come from outside the zoo (HamLib, OpenFermion, Qiskit Nature, ...)
before they are used as benchmarks.

Checks
    hermiticity        largest |Im c| (Pauli strings are Hermitian, so H is Hermitian
                       iff every collected coefficient is real)
    duplicates         strings that appear more than once before collection
    charge leaks       for each charge Q = sum_{q in S} n_q, with n_q = (1 - Z_q)/2, the
                       commutator [H, Q] = -1/2 sum_{q in S} [H, Z_q] is computed exactly as
                       a Pauli sum. Its 1-norm bounds ||[H, Q]|| from above and its largest
                       coefficient bounds it from below (a Pauli sum with coefficients c_k
                       has operator norm >= max |c_k|, because the c_k are its normalised
                       Hilbert-Schmidt components).

Why a commutator: a single term need not conserve Q (X0 X1 alone does not), only the sum
does (X0 X1 + Y0 Y1 does). Collecting the commutator captures these cancellations exactly.
"""
from __future__ import annotations

import re

import numpy as np

from .pauli import PauliSum

_TERM = re.compile(r"(\([^)]*\)|[-+]?[0-9.eE+-]+j?)\s*\[([^\]]*)\]")


def parse_openfermion(text: str):
    """Parse the ``str()`` form of an OpenFermion ``QubitOperator`` (also the format stored
    in HamLib files and written by ``PauliSum.to_openfermion_string``).

    Returns ``(n_qubits, terms)`` with ``terms = [(complex, ((q, 'P'), ...)), ...]``
    *uncollected*, so that duplicates and imaginary parts stay visible to the audit."""
    terms, n = [], 0
    for coeff, ops in _TERM.findall(text):
        c = complex(coeff.replace(" ", ""))
        key = []
        for tok in ops.split():
            p, q = tok[0].upper(), int(tok[1:])
            if p not in "XYZ":
                raise ValueError(f"unknown Pauli letter in {tok!r}")
            key.append((q, p))
            n = max(n, q + 1)
        terms.append((c, tuple(sorted(key))))
    return n, terms


def _raw_terms(H):
    if isinstance(H, PauliSum):
        return H.n_qubits, [(complex(c), tuple(o)) for c, o in H.terms]
    if isinstance(H, str):
        return parse_openfermion(H)
    n, terms = H
    return n, [(complex(c), tuple(sorted(o))) for c, o in terms]


def _collect(terms):
    acc: dict = {}
    counts: dict = {}
    for c, ops in terms:
        if not ops:
            continue
        acc[ops] = acc.get(ops, 0) + c
        counts[ops] = counts.get(ops, 0) + 1
    return acc, sum(1 for v in counts.values() if v > 1)


_TIMES_Z = {"X": (-1j, "Y"), "Y": (1j, "X")}   # P_q Z_q for P = X, Y


def charge_commutator(collected: dict, qubits):
    """[H, sum_{q in qubits} Z_q] as {string: coeff}. For a Pauli P with X or Y on q,
    [P, Z_q] = 2 P Z_q; for I or Z on q it vanishes."""
    S = set(qubits)
    out: dict = {}
    for ops, c in collected.items():
        for i, (q, p) in enumerate(ops):
            if q not in S or p == "Z":
                continue
            ph, r = _TIMES_Z[p]
            new = ops[:i] + ((q, r),) + ops[i + 1:]
            out[new] = out.get(new, 0) + 2 * c * ph
    return out


def audit(H, charges=None, tol=1e-12):
    """Audit a Hamiltonian given as a PauliSum, an OpenFermion string, or (n, terms).

    ``charges`` maps a name to a qubit set, e.g. ``{"N": range(n), "N_up": range(0, n, 2)}``.
    Returns a dict with the hygiene numbers and, per charge, the upper and lower bounds
    on ||[H, Q]|| (both exactly zero for a conserved charge)."""
    n, terms = _raw_terms(H)
    collected, dup = _collect(terms)
    imag = max((abs(c.imag) for c in collected.values()), default=0.0)
    real = {k: v.real for k, v in collected.items() if abs(v.real) > 0}
    out = dict(n_qubits=n, n_terms=len(collected), duplicate_strings=dup, max_imag=float(imag),
               hermitian=bool(imag <= tol), charges={})
    for name, qubits in (charges or {}).items():
        com = charge_commutator(real, qubits)
        mags = np.abs(np.fromiter(com.values(), dtype=complex, count=len(com))) / 2  # [H,Q] = -1/2 [H, sum Z]
        out["charges"][name] = dict(upper=float(mags.sum()), lower=float(mags.max(initial=0.0)),
                                    conserved=bool(mags.max(initial=0.0) <= tol))
    out["passed"] = out["hermitian"] and all(v["conserved"] for v in out["charges"].values())
    return out


def fermion_charges(n_qubits, spin_order="interleaved"):
    """Standard charges of a Jordan-Wigner molecular Hamiltonian: total N, N_up, N_down.

    ``interleaved``: spin-orbitals alternate up, down (OpenFermion and the zoo);
    ``blocked``: all up orbitals first (Qiskit Nature)."""
    q = list(range(n_qubits))
    if spin_order == "interleaved":
        up, dn = q[0::2], q[1::2]
    elif spin_order == "blocked":
        up, dn = q[: n_qubits // 2], q[n_qubits // 2:]
    else:
        raise ValueError("spin_order must be 'interleaved' or 'blocked'")
    return {"N": q, "N_up": up, "N_down": dn}


def load_hamlib(path, key):
    """Read one operator from a HamLib HDF5 file as an OpenFermion string (pass it to
    ``audit``). HamLib stores each operator as a UTF-8 byte string at ``key``; its own
    ``read_openfermion_hdf5`` snippet decodes ``f[key][()]`` the same way. Needs h5py."""
    import h5py
    with h5py.File(path, "r") as f:
        raw = f[key][()]
    return raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
