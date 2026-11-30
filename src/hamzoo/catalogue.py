"""The catalogue: every Hamiltonian in the zoo with its metadata, references and check.

Verification levels
    exact        exactly solvable model or closed form (free fermions, Bethe ansatz, analytic)
    independent  independent solver or implementation (PySCF FCI, OpenFermion, dense
                 Majorana matrices, direct evaluation of the electric field)
    literature   published numerical value
    consistency  limiting cases and algebraic properties only
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .pauli import PauliSum, sector_basis, ground_energy
from . import reference as ref
from .models import spin, fermion, molecular, random_models


@dataclass
class Check:
    level: str
    method: str
    reference: float | None
    computed: float | None
    passed: bool
    note: str = ""

    @property
    def error(self):
        if self.reference is None or self.computed is None:
            return None
        return abs(self.reference - self.computed)


@dataclass
class Instance:
    name: str
    family: str
    description: str
    build: Callable[[], PauliSum]
    refs: list
    verify: Callable[["Instance"], list]
    sector: Callable[[], list] | None = None      # (qubits, count) groups for the physical sector
    tags: list = field(default_factory=list)
    collection: str = "core"                     # "core" (the 42 instances of the paper) or a pack name

    def hamiltonian(self) -> PauliSum:
        if not hasattr(self, "_H"):
            self._H = self.build()
        return self._H

    def sector_basis(self):
        if self.sector is None:
            return None
        return sector_basis(self.hamiltonian().n_qubits, self.sector())


def _cmp(level, method, reference, computed, tol=1e-8, note=""):
    return Check(level, method, float(reference), float(computed), abs(reference - computed) <= tol, note)


def _same_terms(A: PauliSum, B: PauliSum, tol=1e-10):
    a = {o: c for c, o in A.terms}; b = {o: c for c, o in B.terms}
    if a.keys() != b.keys():
        return math.inf
    return max([abs(a[k] - b[k]) for k in a] + [abs(A.constant - B.constant)])


# ====================================================================== spin models
def _ising_chain(L, h):
    def verify(inst):
        H = inst.hamiltonian()
        e = ground_energy(H)
        return [_cmp("exact", "free fermions (Majorana, Pfeuty 1970)",
                     ref.majorana_ground_energy(ref.tfim_chain_majorana(L, 1.0, h)), e)]
    return Instance(f"ising_chain_{L}" + ("" if h == 1.0 else f"_h{h:g}"), "spin",
                    f"Transverse-field Ising chain, {L} sites, open, J = 1, h = {h:g}",
                    lambda: spin.ising(L, h=h), ["Ising1925", "Pfeuty1970"], verify,
                    tags=["local", "stoquastic"])

def _ising_square(L, h):
    def verify(inst):
        n = L * L
        bonds = 2 * L * (L - 1)
        e_cl = ground_energy(spin.ising(L, L, h=0.0))
        e_pm = ground_energy(spin.ising(L, L, J=0.0, h=h))
        e = ground_energy(inst.hamiltonian())
        return [_cmp("consistency", "classical limit h = 0: -J x bonds", -bonds, e_cl),
                _cmp("consistency", "paramagnetic limit J = 0: -h n", -h * n, e_pm),
                Check("consistency", "variational bound E0 <= min(limits)", None, e,
                      e <= min(-bonds, -h * n) + 1e-9)]
    return Instance(f"ising_square_{L}x{L}", "spin",
                    f"Transverse-field Ising model, {L}x{L} square lattice, open, J = 1, h = {h:g}",
                    lambda: spin.ising(L, L, h=h), ["Ising1925", "Pfeuty1970"], verify,
                    tags=["local", "2D", "stoquastic"])

def _heisenberg_ring(N):
    def verify(inst):
        e = ground_energy(inst.hamiltonian(), inst.sector_basis())
        return [_cmp("exact", "Bethe ansatz (Bethe 1931), Pauli units = 4 x S.S", 4 * ref.bethe_xxx_ground_energy(N), e)]
    return Instance(f"heisenberg_ring_{N}", "spin",
                    f"Antiferromagnetic Heisenberg ring, {N} sites, J = 1",
                    lambda: spin.xxz(N, periodic=True), ["Heisenberg1928", "Bethe1931"], verify,
                    sector=lambda: [(range(N), N // 2)], tags=["local", "SU(2)"])

def _heisenberg_square4():
    def verify(inst):
        e = ground_energy(inst.hamiltonian(), inst.sector_basis())
        return [_cmp("literature", "Schulz, Ziman, Poilblanc (1996): E0/N = -0.701780 (S.S units, Table 2)",
                     4 * 16 * -0.701780, e, tol=4 * 16 * 1e-6)]
    return Instance("heisenberg_square_4x4", "spin",
                    "Antiferromagnetic Heisenberg model, 4x4 periodic square lattice, J = 1",
                    lambda: spin.xxz(4, 4, periodic=True), ["Heisenberg1928", "Schulz1996"], verify,
                    sector=lambda: [(range(16), 8)], tags=["local", "2D", "SU(2)"])

def _xy_chain(L):
    def verify(inst):
        return [_cmp("exact", "free fermions (Lieb, Schultz, Mattis 1961)",
                     ref.free_fermion_ground_energy(ref.xy_chain_hopping(L)), ground_energy(inst.hamiltonian()))]
    return Instance(f"xy_chain_{L}", "spin", f"XY chain, {L} sites, open, J = 1",
                    lambda: spin.xxz(L, delta=0.0), ["LiebSchultzMattis1961"], verify,
                    tags=["local", "free-fermion"])

def _xxz_ring(N, delta):
    def verify(inst):
        e = ground_energy(inst.hamiltonian(), inst.sector_basis())
        e_xy = ground_energy(spin.xxz(N, delta=0.0, periodic=True), inst.sector_basis())
        e_xxx = ground_energy(spin.xxz(N, delta=1.0, periodic=True), inst.sector_basis())
        return [_cmp("exact", "delta = 1 limit equals the Bethe ansatz", 4 * ref.bethe_xxx_ground_energy(N), e_xxx),
                Check("consistency", "E0(XXX) <= E0 <= E0(XY): dE0/d(delta) = <ZZ> < 0 for the antiferromagnet",
                      None, e, e_xxx - 1e-9 <= e <= e_xy + 1e-9)]
    return Instance(f"xxz_ring_{N}", "spin", f"XXZ ring, {N} sites, J = 1, anisotropy {delta:g}",
                    lambda: spin.xxz(N, delta=delta, periodic=True), ["Heisenberg1928", "Bethe1931"], verify,
                    sector=lambda: [(range(N), N // 2)], tags=["local", "U(1)"])

def _mg_ring(N):
    def verify(inst):
        e = ground_energy(inst.hamiltonian(), inst.sector_basis())
        return [_cmp("exact", "Majumdar-Ghosh dimer state: E0 = -3N/8 (S.S) = -3N/2 (Pauli)", -1.5 * N, e)]
    return Instance(f"majumdar_ghosh_ring_{N}", "spin",
                    f"J1-J2 Heisenberg ring at the Majumdar-Ghosh point, {N} sites, J2 = J1/2",
                    lambda: spin.j1j2_chain(N), ["MajumdarGhosh1969"], verify,
                    sector=lambda: [(range(N), N // 2)], tags=["frustrated", "SU(2)"])

def _toric(L):
    def verify(inst):
        H = inst.hamiltonian()
        xs, zs = H.masks()
        commute = all(bin((xs[i] & zs[j]) ^ (zs[i] & xs[j])).count("1") % 2 == 0
                      for i in range(len(xs)) for j in range(len(xs)))
        e = ground_energy(H)
        return [Check("exact", "all stabilizers commute", None, None, commute),
                _cmp("exact", "E0 = -(stars + plaquettes) (Kitaev 2003)", -2 * L * L, e)]
    return Instance(f"toric_code_{L}x{L}", "spin", f"Toric code on an {L}x{L} torus ({2*L*L} edge qubits)",
                    lambda: spin.toric_code(L, L), ["Kitaev2003"], verify, tags=["stabilizer", "topological"])


# ====================================================================== lattice fermions
def _hubbard_dimer():
    def verify(inst):
        e = ground_energy(inst.hamiltonian(), inst.sector_basis())
        return [_cmp("exact", "Hubbard dimer: (U - sqrt(U^2 + 16 t^2)) / 2", ref.hubbard_dimer_energy(1.0, 4.0), e)]
    return Instance("hubbard_dimer", "lattice-fermion", "Hubbard dimer, t = 1, U = 4, half filling",
                    lambda: fermion.hubbard(2, t=1.0, U=4.0), ["Hubbard1963"], verify,
                    sector=lambda: [(fermion.hubbard_spin_groups(2)[0], 1), (fermion.hubbard_spin_groups(2)[1], 1)],
                    tags=["Jordan-Wigner"])

def _hubbard(Lx, Ly, periodic=False):
    n = Lx * Ly
    def verify(inst):
        from openfermion import fermi_hubbard, jordan_wigner
        qop = jordan_wigner(fermi_hubbard(Lx, Ly, 1.0, 4.0, periodic=periodic, spinless=False))
        other = PauliSum.from_pairs(2 * n, [(c, list(k)) for k, c in qop.terms.items()])
        h = np.zeros((n, n))
        bonds = fermion.chain_bonds(Lx, periodic) if Ly == 1 else fermion.square_bonds(Lx, Ly, periodic)
        for i, j in bonds: h[i, j] = h[j, i] = -1.0
        free = ground_energy(fermion.hubbard(Lx, Ly, U=0.0, periodic=periodic), inst.sector_basis())
        up, dn = fermion.hubbard_spin_groups(n)
        return [Check("independent", "identical to OpenFermion fermi_hubbard + jordan_wigner", 0.0,
                      _same_terms(inst.hamiltonian(), other), _same_terms(inst.hamiltonian(), other) < 1e-10),
                _cmp("exact", "U = 0 limit: free fermions at half filling",
                     2 * ref.free_fermion_fixed_n(h, n // 2), free)]
    up, dn = fermion.hubbard_spin_groups(n)
    shape = f"{Lx}" if Ly == 1 else f"{Lx}x{Ly}"
    return Instance(f"hubbard_{'chain' if Ly == 1 else 'square' if Lx == Ly else 'ladder'}_{shape}",
                    "lattice-fermion", f"Fermi-Hubbard model, {shape} {'chain' if Ly == 1 else 'lattice'}, "
                    f"{'periodic' if periodic else 'open'}, t = 1, U = 4",
                    lambda: fermion.hubbard(Lx, Ly, 1.0, 4.0, periodic), ["Hubbard1963", "LiebWu1968"], verify,
                    sector=lambda: [(up, n // 2), (dn, n // 2)], tags=["Jordan-Wigner", "2D" if Ly > 1 else "1D"])

def _ssh(cells):
    def verify(inst):
        return [_cmp("exact", "free fermions (single-particle SSH matrix)",
                     ref.free_fermion_ground_energy(fermion.ssh_hopping_matrix(cells)), ground_energy(inst.hamiltonian()))]
    return Instance(f"ssh_chain_{2*cells}", "lattice-fermion",
                    f"Su-Schrieffer-Heeger chain, {cells} cells, v = 0.5, w = 1 (topological)",
                    lambda: fermion.ssh(cells), ["SSH1979"], verify, tags=["free-fermion", "topological"])


# ====================================================================== PPP pi-electron models
ETHYLENE_PPPTOOLBOX = [   # the PPPToolbox export used throughout the compilation notebook
    (2.7975, [(0, 'Z')]), (-1.2, [(0, 'X'), (1, 'X')]), (-1.2, [(0, 'Y'), (1, 'Y')]), (2.7975, [(1, 'Z')]),
    (1.9332532442193833, [(0, 'Z'), (1, 'Z')]), (2.7975, [(2, 'Z')]), (2.7825, [(0, 'Z'), (2, 'Z')]),
    (1.9332532442193833, [(1, 'Z'), (2, 'Z')]), (-1.2, [(2, 'X'), (3, 'X')]), (-1.2, [(2, 'Y'), (3, 'Y')]),
    (2.7975, [(3, 'Z')]), (1.9332532442193833, [(0, 'Z'), (3, 'Z')]), (2.7825, [(1, 'Z'), (3, 'Z')]),
    (1.9332532442193833, [(2, 'Z'), (3, 'Z')])]

def _ppp_openfermion(molecule):
    """Independent construction with OpenFermion's own Jordan-Wigner map."""
    from openfermion import FermionOperator, jordan_wigner, normal_ordered
    pts, bonds, V = fermion.ppp_parameters(molecule)
    n = len(pts)
    q = lambda i, s: i + s * n
    num = lambda i, s: FermionOperator(((q(i, s), 1), (q(i, s), 0)))
    F = FermionOperator()
    for i, j in bonds:
        for s in (0, 1):
            F += FermionOperator(((q(i, s), 1), (q(j, s), 0)), -2.4) + FermionOperator(((q(j, s), 1), (q(i, s), 0)), -2.4)
    for i in range(n):
        F += 11.13 * num(i, 0) * num(i, 1) + 0.03 * (num(i, 0) + num(i, 1))
        for j in range(i + 1, n):
            F += V[i, j] * (num(i, 0) + num(i, 1) - 1) * (num(j, 0) + num(j, 1) - 1)
    qop = jordan_wigner(normal_ordered(F))
    H = PauliSum.from_pairs(2 * n, [(c, list(k)) for k, c in qop.terms.items()])
    return PauliSum(H.n_qubits, [(-c if all(p == "Z" for _, p in o) and len(o) % 2 else c, o) for c, o in H.terms],
                    H.constant)

def _ppp(molecule, n_el=None):
    n = len(fermion.PPP_GEOMETRY[molecule]()[0])
    ne = n if n_el is None else n_el
    up, dn = fermion.ppp_spin_groups(molecule)
    na, nb = (ne + 1) // 2, ne // 2
    def verify(inst):
        checks = []
        H = inst.hamiltonian()
        d = _same_terms(H, _ppp_openfermion(molecule))
        checks.append(Check("independent", "identical to an OpenFermion construction", 0.0, d, d < 1e-10))
        if molecule == "ethylene":
            d2 = _same_terms(PauliSum(H.n_qubits, H.terms, 0.0), PauliSum.from_pairs(4, ETHYLENE_PPPTOOLBOX))
            checks.append(Check("independent", "identical to the PPPToolbox ethylene export", 0.0, d2, d2 < 1e-12))
        # Hueckel limit: U = 0 removes all interactions (V is proportional to U)
        hu = fermion.huckel_matrix(molecule)
        e_ref = ref.free_fermion_fixed_n(hu, na) + ref.free_fermion_fixed_n(hu, nb)
        H0 = fermion.ppp(molecule, U=0.0, site_energy=0.0)
        e_h = ground_energy(H0, inst.sector_basis())
        checks.append(_cmp("exact", "Hueckel limit (U = 0) equals the filled Hueckel orbitals", e_ref, e_h))
        if molecule == "benzene":
            checks.append(_cmp("exact", "Hueckel benzene pi energy 6 alpha + 8 beta (beta = -2.4 eV)", 8 * -2.4, e_h))
        return checks
    return Instance(f"ppp_{molecule}", "pi-electron",
                    f"Pariser-Parr-Pople model of {molecule} ({n} pi orbitals, {ne} electrons, Ohno interaction)",
                    lambda: fermion.ppp(molecule), ["PariserParr1953", "Pople1953", "Ohno1964", "Huckel1931"], verify,
                    sector=lambda: [(up, nb), (dn, na)], tags=["Jordan-Wigner", "long-range"])


# ====================================================================== ab initio molecules
def _openfermion_molecule_deviation(name, H):
    from openfermion import InteractionOperator, get_fermion_operator, jordan_wigner
    e_nuc, h1, eri = molecular.cached_integrals(name)          # the same integrals as the cache
    one, two = molecular.spin_orbital_integrals(h1, eri)
    q = jordan_wigner(get_fermion_operator(InteractionOperator(e_nuc, one, two)))
    b = {tuple(k): float(np.real(c)) for k, c in q.terms.items() if k}
    a = {o: c for c, o in H.terms}
    keys = set(a) | set(b)
    return max(abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in keys)


def _molecule(name):
    info = molecular.molecule_info(name)
    n_q = 2 * info["n_orbitals"]
    up, dn = list(range(0, n_q, 2)), list(range(1, n_q, 2))
    def verify(inst):
        H = inst.hamiltonian()
        e_hf = H.expectation_basis_state(molecular.hf_basis_index(name))
        e = ground_energy(H, inst.sector_basis())
        checks = []
        if H.n_qubits <= 16:                    # OpenFermion route (truncates below 1e-8)
            d = _openfermion_molecule_deviation(name, H)
            checks.append(Check("independent", "agrees with OpenFermion's Jordan-Wigner map (it truncates "
                                "below 1e-8)", 0.0, d, d < 1e-7))
        return checks + [_cmp("independent", "<HF|H|HF> equals the PySCF Hartree-Fock energy", info["e_hf"], e_hf, tol=1e-8),
                _cmp("independent", "ground state in the (N_alpha, N_beta) sector equals PySCF FCI", info["e_fci"], e,
                     tol=1e-7)]
    return Instance(f"mol_{name.replace('+', 'p')}", "ab-initio",
                    f"{name}, STO-3G, {info['n_alpha'] + info['n_beta']} electrons in {info['n_orbitals']} orbitals",
                    lambda: molecular.molecule(name), ["Hehre1969", "PySCF2020", "OpenFermion2020", "JordanWigner1928"]
                    + (["Peruzzo2014"] if name == "HeH+" else []), verify,
                    sector=lambda: [(up, info["n_alpha"]), (dn, info["n_beta"])], tags=["Jordan-Wigner", "dense"])


# ====================================================================== lattice gauge theory
def _schwinger(N):
    def verify(inst):
        H = inst.hamiltonian()
        diag = H.matrix().diagonal().real
        d = float(np.max(np.abs(diag - ref.schwinger_diagonal(N, 0.5, 1.0))))
        h = np.zeros((N, N))
        for i in range(N - 1): h[i, i + 1] = h[i + 1, i] = 1.0
        H0 = fermion.schwinger(N, m=0.5, J=0.0)
        # free limit: Z_n = 1 - 2 n_n, so (m/2)(-1)^n Z_n = (m/2)(-1)^n - m (-1)^n n_n
        for i in range(N): h[i, i] = -0.5 * (-1) ** i
        const = sum(0.5 / 2 * (-1) ** i for i in range(N))
        return [Check("independent", "diagonal equals mass + electric energy from Gauss's law, state by state",
                      0.0, d, d < 1e-10),
                _cmp("exact", "J = 0 limit: free staggered fermions", ref.free_fermion_ground_energy(h, const),
                     ground_energy(H0))]
    return Instance(f"schwinger_{N}", "gauge", f"Lattice Schwinger model, {N} staggered sites, w = 1, m = 0.5, J = 1",
                    lambda: fermion.schwinger(N), ["Schwinger1962", "KogutSusskind1975", "Martinez2016"], verify,
                    sector=lambda: [(range(N), N // 2)], tags=["long-range", "gauge"])


# ====================================================================== unstructured
def _syk(nm):
    def verify(inst):
        e_dense = np.linalg.eigvalsh(ref.syk_dense(random_models.syk_couplings(nm), nm))
        e = np.linalg.eigvalsh(inst.hamiltonian().matrix().toarray())
        return [_cmp("independent", "spectrum equals dense Majorana-matrix construction (max deviation)", 0.0,
                     float(np.max(np.abs(np.sort(e) - np.sort(e_dense)))))]
    return Instance(f"syk_{nm}", "random", f"SYK model, {nm} Majoranas ({nm // 2} qubits), J = 1, seed 0",
                    lambda: random_models.syk(nm), ["SachdevYe1993", "MaldacenaStanford2016"], verify,
                    tags=["all-to-all", "random"])

def _random12():
    def verify(inst):
        H = inst.hamiltonian()
        M = H.matrix()
        herm = float(abs(M - M.conj().T).max()) if M.nnz else 0.0
        return [Check("consistency", "Hermitian matrix", 0.0, herm, herm < 1e-12)]
    return Instance("random_pauli_12", "random", "Random Pauli sum: 12 qubits, 120 terms of weight 1-4, seed 0",
                    lambda: random_models.random_pauli(12, 120), [], verify, tags=["random"])


# ====================================================================== the zoo
def build_catalogue():
    cat = [
        # electronic-structure Hamiltonians
        *[_molecule(m) for m in molecular.GEOMETRIES],
        _ppp("ethylene"), _ppp("allyl", 3), _ppp("butadiene"), _ppp("cyclobutadiene"), _ppp("hexatriene"),
        _ppp("benzene"), _ppp("naphthalene"),
        _hubbard_dimer(), _hubbard(6, 1), _hubbard(2, 2), _hubbard(3, 2), _ssh(5),
        # reference models
        _ising_chain(8, 1.0), _ising_chain(16, 0.5), _ising_square(3, 1.0),
        _xy_chain(10), _heisenberg_ring(8), _heisenberg_ring(12), _heisenberg_ring(16), _heisenberg_square4(),
        _xxz_ring(10, 0.5), _mg_ring(10), _mg_ring(12), _toric(2), _toric(3),
        _schwinger(8), _schwinger(12),
        _syk(8), _syk(12), _syk(16), _random12(),
    ]
    from . import ppp_pack
    cat += ppp_pack.instances()
    return {inst.name: inst for inst in cat}

CATALOGUE = build_catalogue()

def get(name) -> PauliSum:
    return CATALOGUE[name].hamiltonian()

def names(family=None, collection=None):
    """Instance names, optionally restricted to a family and/or a collection
    ("core" or "ppp_pack"; see ``collections()``)."""
    return [k for k, v in CATALOGUE.items()
            if (family is None or v.family == family) and (collection is None or v.collection == collection)]


def collections():
    out = {}
    for v in CATALOGUE.values():
        out[v.collection] = out.get(v.collection, 0) + 1
    return out
