"""Test the Qiskit loader and the conventions stated in README.md.

Run from this folder:
    uv run --python 3.13 --with qiskit --with scipy python test_loader.py

Checks, for every file in index.csv:
  1. parse: term count, one-norm and identity coefficient equal the header and the index, and
     every Pauli string and coefficient of the Qiskit operator equals the file text (all sizes);
  2. spectrum (files up to 16 qubits): the lowest and highest eigenvalue of the Qiskit
     operator in the sector of sector_indices equal E0 and Emax of the index (1e-8 eV);
  3. qubit map (site and BLISS files): for sector determinants, the diagonal element
     <x|H|x> of the Qiskit operator equals the determinant energy from the FCIDUMP file
     (written by another ConjuGate code path, in hartree), with qubit(site, spin) of
     load_hamilop.py.  Check 2 cannot see a relabeling that is a symmetry of the spectrum
     (for example the reversal of all qubits); check 3 can.
Negative controls show that checks 2 and 3 fail for a wrong operator or a wrong map.
"""

import csv
import sys

import numpy as np
import scipy.sparse
from qiskit.quantum_info import SparsePauliOp

from load_hamilop import load_hamilop, qubit, sector_indices

HARTREE_EV = 27.211386245988  # ConjuGate.HARTREE_EV (v0.19.0)
TOL = 1e-8
MAX_SPECTRUM_QUBITS = 16
DETERMINANTS_PER_FILE = 25
rng = np.random.default_rng(20261127)


def sector_extremes(op, header):
    idx = sector_indices(op.num_qubits, header["num_up"], header["num_down"])
    if len(idx) != header["sector_dimension"]:
        raise AssertionError(f"sector has {len(idx)} states, header says {header['sector_dimension']}")
    m = op.to_matrix(sparse=True)
    block = scipy.sparse.csr_matrix(m)[idx][:, idx].toarray()
    if np.abs(block.imag).max() > 1e-12:
        raise AssertionError("sector block is not real")
    ev = np.linalg.eigvalsh(block.real)
    return ev[0], ev[-1]


def read_fcidump(path):
    with open(path) as f:
        text = f.read()
    head, body = text.split("&END")
    norb = int(head.split("NORB=")[1].split(",")[0])
    h1 = np.zeros((norb, norb))
    h2 = np.zeros((norb, norb, norb, norb))
    core = 0.0
    for line in body.strip().splitlines():
        v, p, q, r, s = line.split()
        v, p, q, r, s = float(v), int(p), int(q), int(r), int(s)
        if p == q == r == s == 0:
            core = v
        elif r == s == 0:
            h1[p - 1, q - 1] = h1[q - 1, p - 1] = v
        else:
            p, q, r, s = p - 1, q - 1, r - 1, s - 1
            for a, b, c, d in ((p, q, r, s), (q, p, r, s), (p, q, s, r), (q, p, s, r)):
                h2[a, b, c, d] = h2[c, d, a, b] = v
    return core, h1, h2


def determinant_energy(fcidump, occ_up, occ_down):
    """Energy (eV) of one determinant from FCIDUMP integrals (chemist notation)."""
    core, h1, h2 = fcidump
    e = core + sum(h1[i, i] for i in occ_up) + sum(h1[i, i] for i in occ_down)
    occ = [(i, 0) for i in occ_up] + [(i, 1) for i in occ_down]
    for i, si in occ:
        for j, sj in occ:
            e += 0.5 * h2[i, i, j, j]
            if si == sj:
                e -= 0.5 * h2[i, j, j, i]
    return e * HARTREE_EV


def diagonal_elements(op, states):
    """<x|op|x> for basis states x (Qiskit order), from the Z-only terms of op."""
    x_part = op.paulis.x
    z_part = op.paulis.z
    keep = ~x_part.any(axis=1)
    if np.any(op.paulis.phase[keep] != 0):
        raise AssertionError("a Z-only term carries a phase")
    z = z_part[keep]
    c = op.coeffs[keep].real
    n = op.num_qubits
    out = []
    for s in states:
        bits = np.array([(s >> k) & 1 for k in range(n)], dtype=bool)
        parity = (z & bits).sum(axis=1) % 2
        out.append(float(np.sum(c * (1 - 2 * parity))))
    return np.array(out)


def check_qubit_map(op, header, fcidump):
    n_sites = op.num_qubits // 2
    nu, nd = header["num_up"], header["num_down"]
    states, expected = [], []
    for _ in range(DETERMINANTS_PER_FILE):
        up = sorted(rng.choice(n_sites, nu, replace=False).tolist())
        down = sorted(rng.choice(n_sites, nd, replace=False).tolist())
        x = sum(1 << qubit(i, "up", n_sites) for i in up) + sum(1 << qubit(i, "down", n_sites) for i in down)
        states.append(x)
        expected.append(determinant_energy(fcidump, up, down))
    got = diagonal_elements(op, states)
    return float(np.max(np.abs(got - np.array(expected))))


def main():
    with open("index.csv") as f:
        rows = list(csv.DictReader(f))
    failures = 0
    fcidumps = {}
    for row in rows:
        op, header = load_hamilop(row["file"])
        msg = []
        nonid = [c for p, c in zip(op.paulis.to_labels(), op.coeffs) if set(p) != {"I"}]
        ident = sum(c.real for p, c in zip(op.paulis.to_labels(), op.coeffs) if set(p) == {"I"})
        if np.abs(op.coeffs.imag).max() > 0:
            msg.append("complex coefficient")
        if len(nonid) != int(row["terms_nonidentity"]):
            msg.append("term count")
        if abs(sum(abs(c) for c in nonid) - header["one_norm"]) > 1e-9:
            msg.append("one-norm vs header")
        if abs(ident - float(row["identity_eV"])) > 1e-8:
            msg.append("identity vs index")
        # Every term of the Qiskit operator equals the file text (read here without Qiskit).
        text = {}
        for line in open(row["file"]):
            s = line.strip()
            if s and not s.startswith("#"):
                c, rest = s.split("[", 1)
                text[tuple(sorted((int(t[1:]), t[0]) for t in rest.split("]")[0].split()))] = float(c)
        qisk = {tuple(sorted((k, ch) for k, ch in enumerate(reversed(lab)) if ch != "I")): c.real
                for lab, c in zip(op.paulis.to_labels(), op.coeffs)}
        if set(qisk) != set(text) or max(abs(qisk[k] - text[k]) for k in text) > 0.0:
            msg.append("Qiskit terms differ from the file text")
        report = f"{row['file']:<42} parse ok"
        if op.num_qubits <= MAX_SPECTRUM_QUBITS:
            e0, emax = sector_extremes(op, header)
            d = max(abs(e0 - float(row["E0_eV"])), abs(emax - float(row["Emax_eV"])))
            if d > TOL:
                msg.append(f"spectrum off by {d:.2e} eV")
            report += f"  spectrum Δ={d:.1e}"
        if row["variant"] in ("site", "bliss"):
            fd = fcidumps.setdefault(row["id"], read_fcidump(f"fcidump/{row['id']}.fcidump"))
            d = check_qubit_map(op, header, fd)
            if d > TOL:
                msg.append(f"qubit map off by {d:.2e} eV")
            report += f"  map Δ={d:.1e}"
        print(report + ("  FAIL: " + "; ".join(msg) if msg else ""))
        failures += bool(msg)

    # Negative controls: each must make its check fail.
    op, header = load_hamilop("hamiltonians/ring6_site.hamilop")
    labels = op.paulis.to_labels()
    k = next(i for i, p in enumerate(labels) if "X" in p)
    dropped = SparsePauliOp([p for i, p in enumerate(labels) if i != k], np.delete(op.coeffs, k))
    e0_dropped, _ = sector_extremes(dropped, header)
    e0_index = float(next(r for r in rows if r["file"] == "hamiltonians/ring6_site.hamilop")["E0_eV"])
    control_1 = abs(e0_dropped - e0_index)
    print(f"control 1 (ring6, one hopping term removed): spectrum moves {control_1:.3f} eV")

    op, header = load_hamilop("hamiltonians/azulene_site.hamilop")
    perm = list(range(op.num_qubits))
    perm[0], perm[1] = 1, 0  # site 0 up <-> site 1 up: a wrong site map
    sparse = []
    for p, c in zip(op.paulis.to_labels(), op.coeffs.real):
        factors = [(ch, perm[q]) for q, ch in enumerate(reversed(p)) if ch != "I"]  # label is little-endian
        sparse.append(("".join(ch for ch, _ in factors), [q for _, q in factors], c))
    swapped = SparsePauliOp.from_sparse_list(sparse, num_qubits=op.num_qubits)
    control_2 = check_qubit_map(swapped, header, read_fcidump("fcidump/azulene.fcidump"))
    print(f"control 2 (azulene, qubits 0 and 1 swapped): qubit map off by {control_2:.3f} eV")

    ok_controls = control_1 > 1e-3 and control_2 > 1e-3
    if not ok_controls:
        print("FAIL: a negative control did not fail its check")
    print(f"{len(rows)} files, {failures} failed")
    sys.exit(1 if failures or not ok_controls else 0)


if __name__ == "__main__":
    main()
