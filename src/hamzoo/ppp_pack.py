"""The PPP Pauli pack (v1.1): 19 pi-electron systems, 39 Hamiltonian files.

The files are shipped byte for byte as released (``data/ppp_pack``), so structure and
parameters are exactly those of the pack: Schulten-1976 PPP parameters in eV, spin-block
Jordan-Wigner order (qubit i = site i up, qubit N + i = site i down), identity term kept.

    from hamzoo import ppp_pack
    ppp_pack.systems()                          # ['chain2', 'chain4', ...]
    H, header = ppp_pack.load("naphthalene", "bliss")
    ppp_pack.row("naphthalene", "bliss")        # the index.csv row (E0, lambda, ...)

Every file is also registered in the zoo catalogue as ``ppp_pack.<system>_<variant>``
(e.g. ``hamzoo.get("ppp_pack.chain4_site")``), with the checks of ``checks()``.
"""
from __future__ import annotations

import csv
from functools import lru_cache
from pathlib import Path

import numpy as np

from .audit import audit
from .hamilop import read_hamilop
from .pauli import PauliSum, sector_basis

PACK_DIR = Path(__file__).parent / "data" / "ppp_pack"
VERSION = "1.1"
HARTREE_EV = 27.211386245988          # the conversion used by the pack's generator
VARIANTS = ("site", "bliss", "huckel")

# Schulten, Ohmine and Karplus, J. Chem. Phys. 64, 4422 (1976), as stated in the pack README
U_EV, ALPHA_EV, OHNO_EV_ANGSTROM = 11.13, -11.16, 14.397
BETA0_EV, BETA_SLOPE_EV_PER_A, R0_A = -2.60, 3.21, 1.397

_NUM = ("sites", "qubits", "num_up", "num_down", "sector_dim", "terms_nonidentity", "terms_diagonal",
        "terms_offdiagonal", "distinct_abs_coeff", "max_weight")
_FLT = ("one_norm_eV", "identity_eV", "max_abs_hopping_eV", "E0_eV", "Emax_eV")


@lru_cache(maxsize=None)
def index():
    """Rows of index.csv with numeric columns converted, keyed by (system, variant)."""
    rows = {}
    with open(PACK_DIR / "index.csv", newline="") as f:
        for r in csv.DictReader(f):
            for k in _NUM:
                r[k] = int(r[k])
            for k in _FLT:
                r[k] = float(r[k])
            rows[(r["id"], r["variant"])] = r
    return rows


def systems():
    return sorted({sid for sid, _ in index()}, key=lambda s: list(index()).index((s, "site")))


def variants(system):
    return [v for v in VARIANTS if (system, v) in index()]


def row(system, variant="site"):
    return index()[(system, variant)]


@lru_cache(maxsize=None)
def load(system, variant="site"):
    """``(PauliSum, header)`` of one file, coefficients exactly as written (eV)."""
    return read_hamilop(PACK_DIR / row(system, variant)["file"])


def spin_groups(system):
    """Sector of the pack: num_up electrons on qubits 0..N-1, num_down on N..2N-1."""
    r = row(system)
    N = r["sites"]
    return [(list(range(N)), r["num_up"]), (list(range(N, 2 * N)), r["num_down"])]


# ---------------------------------------------------------------------- FCIDUMP
def read_fcidump(path):
    """Minimal FCIDUMP reader (real orbitals, 8-fold symmetry, chemist notation (pq|rs)).
    Returns norb, nelec, ms2, h1 (norb x norb), eri (norb^4) and the core energy, in hartree."""
    text = Path(path).read_text()
    head, _, body = text.partition("&END")
    if not body:
        head, _, body = text.partition("/")
    hd = head.replace("&FCI", "").replace("\n", " ")
    vals = {}
    for part in hd.split(","):
        if "=" in part:
            k, v = part.split("=", 1)
            vals[k.strip().upper()] = v.strip()
    n = int(vals["NORB"])
    h1 = np.zeros((n, n)); eri = np.zeros((n,) * 4); ecore = 0.0
    for line in body.split("\n"):
        f = line.split()
        if len(f) != 5:
            continue
        v = float(f[0].replace("D", "E")); i, j, k, l = (int(x) for x in f[1:])
        if i == j == k == l == 0:
            ecore = v
        elif k == l == 0:
            h1[i - 1, j - 1] = h1[j - 1, i - 1] = v
        else:
            p, q, r, s = i - 1, j - 1, k - 1, l - 1
            for a, b, c, d in ((p, q, r, s), (q, p, r, s), (p, q, s, r), (q, p, s, r),
                               (r, s, p, q), (s, r, p, q), (r, s, q, p), (s, r, q, p)):
                eri[a, b, c, d] = v
    return dict(norb=n, nelec=int(vals.get("NELEC", 0)), ms2=int(vals.get("MS2", 0)),
                h1=h1, eri=eri, ecore=ecore)


def fcidump(system):
    return read_fcidump(PACK_DIR / "fcidump" / f"{system}.fcidump")


def qubit_operator_from_fcidump(system):
    """Independent rebuild: the zoo's own exact Jordan-Wigner map applied to the FCIDUMP
    integrals, with the spin orbitals reordered into spin blocks *before* the mapping
    (permuting qubits after Jordan-Wigner would change the Z strings). In eV."""
    from .models.molecular import qubit_hamiltonian, spin_orbital_integrals
    d = fcidump(system)
    n = d["norb"]
    one, two = spin_orbital_integrals(d["h1"], d["eri"])           # interleaved: 2p up, 2p+1 down
    order = [2 * i for i in range(n)] + [2 * i + 1 for i in range(n)]
    one = one[np.ix_(order, order)]
    two = two[np.ix_(order, order, order, order)]
    H = qubit_hamiltonian(d["ecore"], one, two)
    return PauliSum(H.n_qubits, [(c * HARTREE_EV, o) for c, o in H.terms], H.constant * HARTREE_EV)


# ---------------------------------------------------------------------- independent checks
def parameter_deviation(system):
    """Largest deviation of the FCIDUMP model from the published PPP formulas.

    From the integrals alone: on-site U; zero-differential-overlap (only (ii|jj) nonzero);
    for PPP models, the distance r_ij obtained by inverting the Ohno law must (i) equal the
    distance obtained by inverting Schulten's beta(r) on every bonded pair, (ii) form a planar
    point set (third classical-MDS eigenvalue zero), and the on-site energies must equal
    alpha - sum_j gamma_ij and the core constant sum_{i<j} gamma_ij (one pi electron and unit
    core charge per site). For Hubbard twins the intersite Coulomb terms must vanish and the
    on-site energies equal alpha. Returns (max deviation in eV or Angstrom, bond lengths)."""
    d = fcidump(system)
    n = d["norb"]
    h = d["h1"] * HARTREE_EV
    g = d["eri"] * HARTREE_EV
    gam = np.einsum("iijj->ij", g)
    off = ~np.eye(n, dtype=bool)
    zdo = g.copy()
    for i in range(n):
        for j in range(n):
            zdo[i, i, j, j] = 0.0
    devs = [np.abs(np.diag(gam) - U_EV).max(), np.abs(zdo).max()]
    bonds = [(i, j) for i in range(n) for j in range(i + 1, n) if abs(h[i, j]) > 0]
    r_beta = np.array([R0_A + (h[i, j] - BETA0_EV) / BETA_SLOPE_EV_PER_A for i, j in bonds])
    if "hubbard" in system:
        devs += [np.abs(gam[off]).max(), np.abs(np.diag(h) - ALPHA_EV).max(), abs(d["ecore"])]
    else:
        R = np.zeros((n, n))
        R[off] = OHNO_EV_ANGSTROM / U_EV * np.sqrt((U_EV / gam[off]) ** 2 - 1)
        devs.append(max(abs(r_beta[k] - R[i, j]) for k, (i, j) in enumerate(bonds)))
        if n > 2:
            J = np.eye(n) - 1.0 / n
            ev = np.sort(np.linalg.eigvalsh(-0.5 * J @ (R ** 2) @ J))[::-1]
            devs.append(abs(ev[2]) / ev[0])
        devs.append(np.abs(np.diag(h) - (ALPHA_EV - (gam * off).sum(1))).max())
        devs.append(abs(d["ecore"] * HARTREE_EV - 0.5 * (gam * off).sum()))
    return float(max(devs)), sorted({round(float(r), 4) for r in r_beta})


def fci_energy(system):
    """Lowest energy of the (num_up, num_down) sector by PySCF FCI on the FCIDUMP (eV).
    This solver never sees a qubit operator."""
    from pyscf import fci
    d = fcidump(system)
    r = row(system)
    s = fci.direct_spin1.FCI()
    s.conv_tol = 1e-13
    e, _ = s.kernel(d["h1"], d["eri"], d["norb"], (r["num_up"], r["num_down"]), ecore=d["ecore"])
    return float(e) * HARTREE_EV


def _number_ops(n_qubits):
    """N as (constant, {Z_q: coeff}) and N^2 as a Pauli dict, for the BLISS identity."""
    N = {(): n_qubits / 2}
    for q in range(n_qubits):
        N[((q, "Z"),)] = -0.5
    N2 = {}
    for a, ca in N.items():
        for b, cb in N.items():
            key = tuple(sorted(set(a) ^ set(b)))
            N2[key] = N2.get(key, 0.0) + ca * cb
    return N, N2


def bliss_identity_deviation(system):
    """BLISS file minus site file must equal a (N - Ne) + b (N^2 - Ne^2) with (a, b) the
    header's ``shift``: then both agree on the Ne-electron sector at any size, which this
    proves symbolically. Returns the largest coefficient mismatch (eV)."""
    S, _ = load(system, "site")
    B, hb = load(system, "bliss")
    a, b = hb["shift"]
    r = row(system)
    Ne = r["num_up"] + r["num_down"]
    N, N2 = _number_ops(S.n_qubits)
    s = {o: c for c, o in S.terms}; s[()] = S.constant
    t = {o: c for c, o in B.terms}; t[()] = B.constant
    keys = set(s) | set(t) | set(N2)
    def shift(k):
        return a * (N.get(k, 0.0) - (Ne if k == () else 0.0)) + b * (N2.get(k, 0.0) - (Ne ** 2 if k == () else 0.0))
    return float(max(abs(t.get(k, 0.0) - s.get(k, 0.0) - shift(k)) for k in keys))


def sector_extremes(H: PauliSum, groups, dense_max=1000):
    """Lowest and highest eigenvalue of H in a sector (dense up to dense_max states)."""
    from scipy.sparse.linalg import eigsh
    basis = sector_basis(H.n_qubits, groups)
    M = H.matrix(basis)
    if len(basis) <= dense_max:
        w = np.linalg.eigvalsh(M.toarray())
        return float(w[0]), float(w[-1])
    lo = eigsh(M, k=1, which="SA", tol=1e-13)[0][0]
    hi = eigsh(M, k=1, which="LA", tol=1e-13)[0][0]
    return float(lo), float(hi)


def checks(system, variant, max_ed_qubits=16):
    """The verification of one file, as hamzoo Check records."""
    from .catalogue import Check, _cmp
    H, hdr = load(system, variant)
    r = row(system, variant)
    out = []
    # 1. file integrity against index.csv (counts, one-norm, identity)
    diag = sum(1 for _, o in H.terms if all(p == "Z" for _, p in o))
    c = np.sort(np.abs(H.coeffs()))
    distinct = 1 + int(np.sum(np.diff(c) > 1e-10))            # the index's 1e-10 eV tolerance
    bad = [k for k, ok in (("terms", len(H) == r["terms_nonidentity"]), ("diagonal", diag == r["terms_diagonal"]),
                           ("distinct |c|", distinct == r["distinct_abs_coeff"]),
                           ("max weight", max(len(o) for _, o in H.terms) == r["max_weight"]),
                           ("qubits", H.n_qubits == r["qubits"])) if not ok]
    dev = max(abs(H.one_norm() - r["one_norm_eV"]), abs(H.constant - r["identity_eV"]))
    out.append(Check("consistency", "file matches index.csv (terms, diagonal terms, distinct |c|, weight, one-norm, identity)",
                     0.0, dev, not bad and dev < 1e-8, ", ".join(bad)))
    # 2. symmetry audit: real, Hermitian, N_up and N_down conserved
    g = spin_groups(system)
    a = audit(H, {"N_up": g[0][0], "N_down": g[1][0]})
    real = all(sum(p == "Y" for _, p in o) % 2 == 0 for _, o in H.terms)
    worst = max(v["upper"] for v in a["charges"].values())
    out.append(Check("consistency", "audit: real, Hermitian, N_up and N_down conserved (bound on ||[H,N_s]||)",
                     0.0, worst, a["passed"] and real))
    # 3. operator: site/huckel against independent sources
    if variant == "site":
        F = qubit_operator_from_fcidump(system)
        f = {o: c for c, o in F.terms if abs(c) > 1e-12}
        h = {o: c for c, o in H.terms}
        dev = max(abs(f.get(k, 0.0) - h.get(k, 0.0)) for k in set(f) | set(h))
        dev = max(dev, abs(F.constant - H.constant))
        out.append(_cmp("independent", "term by term against the zoo's own Jordan-Wigner map of the FCIDUMP integrals (eV)",
                        0.0, dev, tol=1e-9))
        pdev, rb = parameter_deviation(system)
        out.append(_cmp("independent", "integrals reproduce U, alpha, Schulten beta(r) and Ohno gamma(r) on a planar geometry"
                        if "hubbard" not in system else "integrals reproduce U, alpha and Schulten beta(r); no intersite Coulomb",
                        0.0, pdev, tol=1e-9, note=f"bond lengths {rb} A"))
    elif variant == "bliss":
        out.append(_cmp("exact", "BLISS = site + a(N - Ne) + b(N^2 - Ne^2), (a, b) from the header: equal on the sector at any size",
                        0.0, bliss_identity_deviation(system), tol=1e-9))
    elif variant == "huckel" and H.n_qubits <= 14:
        # the full register splits into (N_up, N_down) blocks; compare every block's spectrum
        S, _ = load(system, "site")
        N = r["sites"]
        dev = 0.0
        for nu in range(N + 1):
            for nd in range(N + 1):
                gg = [(list(range(N)), nu), (list(range(N, 2 * N)), nd)]
                b = sector_basis(S.n_qubits, gg)
                ws = np.linalg.eigvalsh(S.matrix(b).toarray()); wh = np.linalg.eigvalsh(H.matrix(b).toarray())
                dev = max(dev, float(np.abs(ws - wh).max()))
        out.append(_cmp("independent", "spectrum equals the site file in every (N_up, N_down) block of the full register",
                        0.0, dev, tol=1e-8))
    # 4. ground energy: PySCF FCI (no qubit operator involved) against the pack's E0
    try:
        e_fci = fci_energy(system)
        out.append(_cmp("independent", "PySCF FCI on the FCIDUMP equals E0 of index.csv (12 digits)", r["E0_eV"], e_fci,
                        tol=1e-11 * abs(r["E0_eV"]) + 1e-9))
    except ImportError:
        pass
    # 5. exact diagonalization of this file in the sector, up to max_ed_qubits
    if H.n_qubits <= max_ed_qubits:
        lo, hi = sector_extremes(H, g)
        out.append(_cmp("independent", "sector E0 and Emax of this file equal index.csv (max deviation)", 0.0,
                        max(abs(lo - r["E0_eV"]), abs(hi - r["Emax_eV"])), tol=1e-8))
    return out


# ---------------------------------------------------------------------- catalogue entries
FAMILY_NAMES = {"A1": "polyene chain", "A2": "annulene ring", "B": "Hubbard twin (no intersite Coulomb)",
                "C": "diradical", "D": "naphthalene/azulene symmetry pair"}
VARIANT_NAMES = {"site": "site basis", "bliss": "site basis, BLISS shift of least one-norm",
                 "huckel": "Hueckel-orbital basis"}


def instances():
    """Catalogue entries ``ppp_pack.<system>_<variant>`` for every file of the pack."""
    from .catalogue import Instance
    out = []
    for (sid, var), r in index().items():
        desc = (f"PPP pack v{VERSION}: {r['system']} ({FAMILY_NAMES.get(r['family'], r['family'])}), "
                f"{VARIANT_NAMES[var]}; {r['sites']} sites, Schulten-1976 parameters, eV, spin-block JW")
        out.append(Instance(
            name=f"ppp_pack.{sid}_{var}", family="pi-electron", description=desc,
            build=(lambda s=sid, v=var: load(s, v)[0]),
            refs=["Schulten1976", "PariserParr1953", "Pople1953", "Ohno1964"] + (["Loaiza2023"] if var == "bliss" else []),
            verify=(lambda inst, s=sid, v=var: checks(s, v)),
            sector=(lambda s=sid: spin_groups(s)),
            tags=["ppp_pack", var, r["family"], r["ground_spin"]],
            collection="ppp_pack"))
    return out
