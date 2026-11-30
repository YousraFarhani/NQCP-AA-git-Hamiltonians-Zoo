"""Ab initio electronic-structure Hamiltonians (STO-3G, restricted Hartree-Fock orbitals,
Jordan-Wigner, spin-orbital order: mode 2p = orbital p spin up, 2p+1 = spin down).

Integrals come from PySCF; the qubit operator is built with the zoo's own exact
Jordan-Wigner map. OpenFermion's jordan_wigner output for NH3 carries imaginary
residues up to 1.5e-8 and, once they are discarded, violates particle-number
conservation by 5.7e-8 (its default tolerance for small coefficients is 1e-8);
the exact map conserves particle number to 1e-16.

Hamiltonians are read from data/molecular.json. ``build_cache()`` regenerates that file
with PySCF and OpenFermion, and stores for each molecule the Hartree-Fock energy and the
full-CI energy from PySCF's own FCI solver, which the verification suite compares against.
"""
from __future__ import annotations

import json
import os

import numpy as np

from ..pauli import PauliSum

GEOMETRIES = {        # Angstrom; STO-3G; neutral closed-shell unless charge is given
    "HeH+": dict(atom="He 0 0 0; H 0 0 0.772", charge=1),
    "H2":   dict(atom="H 0 0 0; H 0 0 0.7414"),
    "H4":   dict(atom="H 0 0 0; H 0 0 0.9; H 0 0 1.8; H 0 0 2.7"),
    "H6":   dict(atom="; ".join(f"H 0 0 {1.0 * k}" for k in range(6))),
    "LiH":  dict(atom="Li 0 0 0; H 0 0 1.595"),
    "BeH2": dict(atom="Be 0 0 0; H 0 0 1.326; H 0 0 -1.326"),
    "H2O":  dict(atom="O 0 0 0; H 0.7571 0.5861 0; H -0.7571 0.5861 0"),
    "NH3":  dict(atom="N 0 0 0.1173; H 0 0.9377 -0.2737; H 0.8121 -0.4689 -0.2737; H -0.8121 -0.4689 -0.2737"),
    "CH4":  dict(atom="C 0 0 0; H 0.6276 0.6276 0.6276; H -0.6276 -0.6276 0.6276; "
                      "H -0.6276 0.6276 -0.6276; H 0.6276 -0.6276 -0.6276"),
    "N2":   dict(atom="N 0 0 0; N 0 0 1.0977"),
}
DATA = os.path.join(os.path.dirname(__file__), "..", "data", "molecular.json")


def fix_orbital_signs(C):
    """Make every molecular orbital's largest-magnitude coefficient positive, so that a
    rebuild gives the same qubit Hamiltonian (orbital signs are otherwise arbitrary)."""
    C = C.copy()
    for k in range(C.shape[1]):
        i = np.argmax(np.abs(C[:, k]))
        if C[i, k] < 0:
            C[:, k] *= -1
    return C


def cached_integrals(name):
    r = _record(name)
    n = r["n_orbitals"]
    return r["e_nuc"], np.array(r["h1"]), np.array(r["eri"]).reshape(n, n, n, n)


def spin_orbital_integrals(h1, eri_chem):
    """Spin-orbital one- and two-body tensors (OpenFermion's InteractionOperator convention,
    H = const + sum h_pq a+_p a_q + sum h_pqrs a+_p a+_q a_r a_s with h_pqrs = <pq|sr>/2),
    built without any truncation of small integrals."""
    n = h1.shape[0]
    g = np.asarray(eri_chem.transpose(0, 2, 3, 1), order="C")      # physicists' order
    one = np.zeros((2 * n, 2 * n)); two = np.zeros((2 * n,) * 4)
    for s in (0, 1):
        one[s::2, s::2] = h1
    for s in (0, 1):
        for t in (0, 1):
            two[s::2, t::2, t::2, s::2] = g
    return one, 0.5 * two


def qubit_hamiltonian(constant, one, two, tol=0.0):
    """Exact Jordan-Wigner image (no coefficient truncation) of a molecular Hamiltonian."""
    from .fermion import FermionHamiltonian
    F = FermionHamiltonian(one.shape[0])
    F.add(constant, [])
    for p, q in zip(*np.nonzero(np.abs(one) > tol)):
        F.add(one[p, q], [(p, True), (q, False)])
    for p, q, r, s in zip(*np.nonzero(np.abs(two) > tol)):
        if p == q or r == s:
            continue
        F.add(two[p, q, r, s], [(p, True), (q, True), (r, False), (s, False)])
    return F.to_pauli()


def _build_one(name, basis="sto-3g"):
    from pyscf import gto, scf, ao2mo, fci
    g = GEOMETRIES[name]
    mol = gto.M(atom=g["atom"], basis=basis, charge=g.get("charge", 0), verbose=0)
    mf = scf.RHF(mol).run()
    C = fix_orbital_signs(mf.mo_coeff)
    n_orb = C.shape[1]
    h1 = C.T @ mf.get_hcore() @ C
    eri = ao2mo.restore(1, ao2mo.kernel(mol, C), n_orb)
    one, two = spin_orbital_integrals(h1, eri)
    H = qubit_hamiltonian(mol.energy_nuc(), one, two)
    e_fci = fci.FCI(mf).kernel()[0]
    na, nb = mol.nelec
    return dict(atom=g["atom"], charge=g.get("charge", 0), basis=basis, n_orbitals=n_orb,
                n_alpha=int(na), n_beta=int(nb), constant=H.constant,
                e_hf=float(mf.e_tot), e_fci=float(e_fci), e_nuc=float(mol.energy_nuc()),
                h1=h1.tolist(), eri=eri.reshape(-1).tolist(),
                terms=[[c, [[q, p] for q, p in ops]] for c, ops in H.terms])


def build_cache(names=None, path=DATA):
    data = {}
    if os.path.exists(path):
        with open(path) as fh:
            data = json.load(fh)
    for name in names or GEOMETRIES:
        data[name] = _build_one(name)
    with open(path, "w") as fh:
        json.dump(data, fh)
    return data


def _record(name, path=DATA):
    with open(path) as fh:
        return json.load(fh)[name]


def molecule(name):
    r = _record(name)
    n = 2 * r["n_orbitals"]
    return PauliSum.from_pairs(n, [(c, [tuple(x) for x in P]) for c, P in r["terms"]], r["constant"])


def molecule_info(name):
    r = _record(name)
    return {k: v for k, v in r.items() if k not in ("terms", "h1", "eri")}


def hf_basis_index(name):
    """Computational-basis index of the Hartree-Fock determinant (lowest orbitals filled)."""
    r = _record(name)
    idx = 0
    for p in range(r["n_alpha"]): idx |= 1 << (2 * p)
    for p in range(r["n_beta"]): idx |= 1 << (2 * p + 1)
    return idx
