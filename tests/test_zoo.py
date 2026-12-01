"""Verification suite: every Hamiltonian must pass all of its independent checks.

    pytest -q                      # full suite, about half a minute
"""
import numpy as np
import pytest

import hamzoo
from hamzoo.pauli import PauliSum, sector_basis, ground_energy
from hamzoo.properties import commuting_groups, anticommutation_matrix

@pytest.mark.parametrize("name", hamzoo.names())
def test_instance_verifies(name):
    checks = hamzoo.verify(name)
    assert checks, "every instance must carry at least one check"
    failed = [(c.method, c.reference, c.computed) for c in checks if not c.passed]
    assert not failed, failed


def test_catalogue_size_and_families():
    assert len(hamzoo.names(collection="core")) == 41
    assert len(hamzoo.names(collection="ppp_pack")) == 25
    assert hamzoo.collections() == {"core": 41, "ppp_pack": 25}
    assert {hamzoo.info(n)["family"] for n in hamzoo.names()} == set(hamzoo.FAMILIES)


def test_matrix_matches_qiskit():
    qiskit = pytest.importorskip("qiskit")
    rng = np.random.default_rng(3)
    pairs = [(rng.normal(), [(int(q), "XYZ"[rng.integers(3)]) for q in rng.choice(5, rng.integers(1, 4), replace=False)])
             for _ in range(25)]
    H = PauliSum.from_pairs(5, pairs, 0.3)
    assert np.allclose(H.matrix().toarray(), H.to_qiskit().to_matrix())


def test_sector_leak_is_detected():
    H = PauliSum.from_pairs(2, [(1.0, [(0, "X")])])          # flips particle number
    with pytest.raises(ValueError):
        H.matrix(sector_basis(2, [(range(2), 1)]))


def test_commuting_groups_are_valid():
    for name in ["mol_H4", "syk_12", "ppp_benzene", "hubbard_square_2x2"]:
        H = hamzoo.get(name)
        A = anticommutation_matrix(H)
        for g in commuting_groups(H):
            assert not A[np.ix_(g, g)].any()


def test_ethylene_matches_ppptoolbox_export():
    from hamzoo.catalogue import ETHYLENE_PPPTOOLBOX
    H = hamzoo.get("ppp_ethylene")
    ref = PauliSum.from_pairs(4, ETHYLENE_PPPTOOLBOX)
    assert {o: round(c, 12) for c, o in H.terms} == {o: round(c, 12) for c, o in ref.terms}


# ---------------------------------------------------------------------- audit
from hamzoo.audit import audit, parse_openfermion, fermion_charges   # noqa: E402
from hamzoo.catalogue import CATALOGUE                                # noqa: E402
from hamzoo.pauli import PauliSum as _PS                             # noqa: E402


@pytest.mark.parametrize("name", [n for n, i in CATALOGUE.items() if i.sector])
def test_audit_sector_charges_conserved(name):
    inst = CATALOGUE[name]
    charges = {f"g{k}": list(q) for k, (q, _) in enumerate(inst.sector())}
    assert audit(inst.hamiltonian(), charges)["passed"]


def test_audit_bounds_bracket_exact_commutator_norm():
    H = hamzoo.get("hubbard_square_2x2")
    leak = _PS.from_pairs(8, [(1e-3, ((0, "X"), (1, "Z"))), (2e-3, ((2, "X"), (3, "X")))])
    a = audit(H + leak, {"N": range(8)})["charges"]["N"]
    M = (H + leak).matrix().toarray()
    Q = np.diag([bin(b).count("1") for b in range(256)]).astype(float)
    exact = np.linalg.norm(M @ Q - Q @ M, 2)
    assert a["lower"] - 1e-12 <= exact <= a["upper"] + 1e-12 and not a["conserved"]


def test_audit_hopping_cancellation_and_parser():
    n, terms = parse_openfermion("(0.5+0j) [X0 X1] +\n0.5 [Y0 Y1] +\n(0.1+1e-6j) [Z0]")
    assert n == 2 and len(terms) == 3
    a = audit((n, terms), {"N": [0, 1]})
    assert a["charges"]["N"]["conserved"] and not a["hermitian"] and abs(a["max_imag"] - 1e-6) < 1e-15
    assert not audit((2, [(1.0, ((0, "X"), (1, "X")))]), {"N": [0, 1]})["charges"]["N"]["conserved"]


def test_audit_openfermion_roundtrip():
    H = hamzoo.get("mol_LiH")
    assert audit(H.to_openfermion_string(), fermion_charges(H.n_qubits))["passed"]


# ---------------------------------------------------------------------- eigenphase Trotter errors
def test_first_order_energy_error_is_second_order_for_real_H():
    inst = CATALOGUE["ppp_butadiene"]
    r = hamzoo.trotter_energy_errors(inst.hamiltonian(), basis=inst.sector_basis(),
                                     orderings={"lex": hamzoo.properties.term_orderings(inst.hamiltonian())["lexicographic"]})
    e = np.array(r["orderings"]["lex"]["first"])
    assert r["real"] and abs(hamzoo.properties.loglog_slope(r["taus"], e) - 2) < 0.02


def test_two_block_ordering_gives_identical_lie_and_strang_spectra():
    # H2 has exactly two commuting groups; any ordering keeping them contiguous makes the
    # second-order formula a similarity transform of the first-order one.
    inst = CATALOGUE["mol_H2"]
    H = inst.hamiltonian()
    assert len(hamzoo.commuting_groups(H)) == 2
    r = hamzoo.trotter_energy_errors(H, basis=inst.sector_basis(),
                                     orderings={"g": hamzoo.properties.term_orderings(H)["grouped"]})
    np.testing.assert_allclose(r["orderings"]["g"]["first"], r["orderings"]["g"]["second"], rtol=1e-8)


# ---------------------------------------------------------------------- PPP Pauli pack and hamilop format
import hashlib                                                         # noqa: E402
from hamzoo import ppp_pack                                            # noqa: E402
from hamzoo.hamilop import parse_hamilop, to_hamilop                   # noqa: E402


def test_pack_files_are_byte_identical_to_the_release():
    for line in (ppp_pack.PACK_DIR / "SHA256SUMS").read_text().splitlines():
        digest, rel = line.split()
        assert hashlib.sha256((ppp_pack.PACK_DIR / rel).read_bytes()).hexdigest() == digest, rel


@pytest.mark.parametrize("name", hamzoo.names(collection="ppp_pack"))
def test_hamilop_roundtrip_is_exact(name):
    H = hamzoo.get(name)
    H2, _ = parse_hamilop(to_hamilop(H))
    assert H2.terms == H.terms and H2.constant == H.constant


@pytest.mark.parametrize("name", ["hubbard_square_2x2", "ppp_butadiene", "mol_LiH", "heisenberg_ring_8"])
def test_export_core_instances(name):
    H2, hdr = parse_hamilop(hamzoo.export_hamilop(name))
    H = hamzoo.get(name)
    assert H2.terms == H.terms and H2.constant == H.constant
    if hamzoo.info(name)["family"] in ("lattice-fermion", "pi-electron", "ab-initio"):
        assert hdr["num_up"] is not None and hdr["mode_order"] in ("spin-block", "interleaved")


def test_fcidump_reader_matches_pyscf():
    tools = pytest.importorskip("pyscf.tools.fcidump")
    from pyscf import ao2mo
    for sid in ("chain4", "m_xylylene", "azulene"):
        a = ppp_pack.fcidump(sid)
        b = tools.read(str(ppp_pack.PACK_DIR / "fcidump" / f"{sid}.fcidump"), verbose=0)
        assert np.array_equal(a["h1"], b["H1"]) and a["ecore"] == b["ECORE"]
        assert np.array_equal(a["eri"], ao2mo.restore(1, b["H2"], a["norb"]))


def test_pack_negative_controls():
    # a BLISS file with a perturbed shift must fail the identity; a site file with a swapped
    # pair of qubits must fail the term-by-term FCIDUMP rebuild
    S, _ = ppp_pack.load("chain4", "site")
    B, hb = ppp_pack.load("chain4", "bliss")
    a, b = hb["shift"]
    ppp_pack.load.cache_clear()
    try:
        orig = ppp_pack.load
        def fake(system, variant="site"):
            H, h = orig(system, variant)
            if variant == "bliss":
                h = dict(h, shift=(a * (1 + 1e-6), b))
            return H, h
        ppp_pack.load = fake
        assert ppp_pack.bliss_identity_deviation("chain4") > 1e-6
    finally:
        ppp_pack.load = orig
    swap = {0: 1, 1: 0}
    Hs = PauliSum(S.n_qubits, [(c, tuple(sorted((swap.get(q, q), p) for q, p in o))) for c, o in S.terms], S.constant)
    F = ppp_pack.qubit_operator_from_fcidump("chain4")
    f = {o: c for c, o in F.terms if abs(c) > 1e-12}; h = {o: c for c, o in Hs.terms}
    assert max(abs(f.get(k, 0) - h.get(k, 0)) for k in set(f) | set(h)) > 0.1
