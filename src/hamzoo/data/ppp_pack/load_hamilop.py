"""Load a Hamiltonian file (format hamilop/0.4) into a Qiskit SparsePauliOp.

    from load_hamilop import load_hamilop, sector_indices
    op, header = load_hamilop("hamiltonians/naphthalene_site.hamilop")
    op.num_qubits                     # 20
    header["num_up"], header["one_norm"]

Conventions of the files (also in README.md):
  - coefficients in eV; the identity term is kept (it is a global phase in e^{-iHt});
  - qubit k of the file is qubit k of the SparsePauliOp (built from explicit indices,
    so Qiskit's little-endian label order does not matter);
  - spin-block order: qubit i is site i spin up, qubit N + i is site i spin down
    (N sites, 2N qubits); |1> is an occupied spin orbital, n_k = (I - Z_k) / 2.
"""

import re

import numpy as np
from qiskit.quantum_info import SparsePauliOp

_TERM = re.compile(r"^([-+]?[0-9.]+(?:[eE][-+]?[0-9]+)?)\s*\[([^\]]*)\]\s*\+?$")
_OP = re.compile(r"^([XYZ])([0-9]+)$")


def load_hamilop(path):
    """Return (SparsePauliOp, header dict) for one Hamiltonian file."""
    header = {}
    terms = []
    with open(path) as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s.startswith("#"):
                key, sep, value = s[1:].partition("=")
                if sep:
                    header[key.strip()] = value.strip()
                continue
            m = _TERM.match(s)
            if m is None:
                raise ValueError(f"{path}: cannot read the term line {line!r}")
            coeff = float(m.group(1))
            labels, indices = [], []
            for token in m.group(2).split():
                t = _OP.match(token)
                if t is None:
                    raise ValueError(f"{path}: cannot read the Pauli factor {token!r}")
                labels.append(t.group(1))
                indices.append(int(t.group(2)))
            if len(set(indices)) != len(indices):
                raise ValueError(f"{path}: a qubit occurs twice in {m.group(2)!r}")
            terms.append(("".join(labels), indices, coeff))
    if header.get("format") != "hamilop/0.4":
        raise ValueError(f"{path}: format {header.get('format')!r}, expected hamilop/0.4")
    n = int(header["num_qubits"])
    for key in ("num_qubits", "num_up", "num_down", "num_terms", "sector_dimension"):
        header[key] = int(header[key])
    header["one_norm"] = float(header["one_norm"])
    num_nonidentity = sum(1 for p, _, _ in terms if p)
    if num_nonidentity != header["num_terms"]:
        raise ValueError(
            f"{path}: {num_nonidentity} non-identity terms, header says {header['num_terms']}"
        )
    return SparsePauliOp.from_sparse_list(terms, num_qubits=n), header


def qubit(site, spin, num_sites):
    """Qubit index of a spin orbital: site in 0..num_sites-1, spin 'up' or 'down'."""
    return site + (0 if spin == "up" else num_sites)


def sector_indices(num_qubits, num_up, num_down):
    """Basis-state indices (Qiskit order: bit k of the index is qubit k) of the sector
    with num_up electrons in qubits 0..N-1 and num_down electrons in qubits N..2N-1."""
    n = num_qubits // 2
    x = np.arange(1 << num_qubits, dtype=np.int64)
    up = x & ((1 << n) - 1)
    down = x >> n

    def popcount(v):
        c = np.zeros_like(v)
        while np.any(v):
            c += v & 1
            v = v >> 1
        return c

    return x[(popcount(up) == num_up) & (popcount(down) == num_down)]
