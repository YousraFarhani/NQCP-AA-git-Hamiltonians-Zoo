# hamiltonian-zoo

**Verified, structure-annotated qubit Hamiltonians for electronic-structure simulation on quantum computers.**

Two collections, 80 Hamiltonians in all:

- **core**: 41 Hamiltonians on 4 to 20 qubits. At the centre are electronic-structure Hamiltonians: *ab initio* molecules, π-electron (Pariser–Parr–Pople) models and Hubbard-type lattice fermions. Around them are reference models chosen to bracket electronic structure: exactly solvable spin chains, the lattice Schwinger model (long-range diagonal terms, like the Coulomb interaction) and SYK and random models (dense, all-to-all terms, the limit of *ab initio* Hamiltonians).
- **ppp_pack**: the 39 files of the **PPP Pauli pack v1.1**, 19 π-electron systems on 4 to 20 qubits (Schulten-1976 parameters, eV, spin-block Jordan–Wigner, site / BLISS / Hückel bases), shipped byte for byte as released.

Every instance is **checked against a reference that shares no code with its construction**: free-fermion and Bethe-ansatz solutions, closed-form ground states, full CI from PySCF, an independent Jordan–Wigner implementation (OpenFermion), or a published exact-diagonalization value. Every instance is also **profiled by the properties that decide how to simulate it**: locality, diagonal fraction, coefficient diversity, commuting and qubit-wise commuting groups, anticommutation density, a commutator weight bounding Trotter error, the 1-norm-to-spectral-norm ratio, and exact product-formula errors.

```python
import hamzoo

H = hamzoo.get("ppp_benzene")          # a PauliSum: 12 qubits, 102 terms
H.terms[:3]                            # [(coeff, ((qubit, 'X'|'Y'|'Z'), ...)), ...]
H.to_qiskit()                          # SparsePauliOp (needs qiskit)
H.matrix()                             # scipy sparse matrix
hamzoo.structure(H)                    # structural profile
hamzoo.verify("ppp_benzene")           # run its independent checks
hamzoo.names("ab-initio")              # all instances of one family
hamzoo.names(collection="ppp_pack")    # the 39 PPP-pack files
hamzoo.get("ppp_pack.naphthalene_bliss")
```

## Why another Hamiltonian library?

Large libraries such as [HamLib](https://doi.org/10.22331/q-2024-12-11-1559) (2–1000 qubits) and PennyLane Datasets emphasise breadth. This zoo is small and deliberately **trustworthy**:

- **Verified:** 280 checks (78 on the core, 202 on the pack); all pass, most to 10⁻¹². A sign error, a dropped term or a broken symmetry fails the suite.
- **Annotated:** structural and time-evolution properties for every instance, in machine-readable JSON.
- **Chemistry-aware:** includes the Pariser–Parr–Pople model of conjugated molecules (ethylene → naphthalene), which sits between lattice models and *ab initio* chemistry.
- **Audits other people's Hamiltonians:** `hamzoo.audit` checks Hermiticity and conserved charges (e.g. electron numbers) symbolically, with rigorous lower and upper bounds on ‖[H, Q]‖, for any number of qubits. It reads OpenFermion strings and HamLib HDF5 files.
- **Eigenphase (QPE) Trotter data:** ground-state eigenphase errors of first- and second-order product formulas under seven term orderings, for every instance with n ≤ 10 (`data/trotter_energy.json`). Two findings: for real Hamiltonians with a nondegenerate ground state, first-order formulas converge as δt², so second order costs a median of 1.85× more exponentials at equal error; and term ordering changes the error by up to 70× with no universal winner.
- **Exact particle-number conservation for molecules:** qubit operators are built from the PySCF integrals with an exact Jordan–Wigner map. OpenFermion's `jordan_wigner` output for NH₃ carries imaginary residues up to 1.5×10⁻⁸ and, once they are discarded, breaks particle-number conservation by 5.7×10⁻⁸ (its default tolerance is 10⁻⁸); the exact map conserves it to 10⁻¹⁶.

## The Hamiltonians

| Instance | Qubits | Terms | Verified against | Level |
|---|---:|---:|---|---|
| **Spin models** | | | | |
| `ising_chain_8` | 8 | 15 | free fermions (Majorana) | exact |
| `ising_chain_16_h0.5` | 16 | 31 | free fermions (Majorana) | exact |
| `ising_square_3x3` | 9 | 21 | classical / paramagnetic limits | consistency |
| `xy_chain_10` | 10 | 18 | free fermions | exact |
| `heisenberg_ring_8` | 8 | 24 | Bethe ansatz | exact |
| `heisenberg_ring_12` | 12 | 36 | Bethe ansatz | exact |
| `heisenberg_ring_16` | 16 | 48 | Bethe ansatz | exact |
| `heisenberg_square_4x4` | 16 | 96 | ED value, Schulz et al. | literature |
| `xxz_ring_10` | 10 | 30 | Bethe ansatz limit + bounds | exact |
| `majumdar_ghosh_ring_10` | 10 | 60 | dimer ground state | exact |
| `majumdar_ghosh_ring_12` | 12 | 72 | dimer ground state | exact |
| `toric_code_2x2` | 8 | 8 | stabilizer ground energy | exact |
| `toric_code_3x3` | 18 | 18 | stabilizer ground energy | exact |
| **Lattice fermions** | | | | |
| `hubbard_dimer` | 4 | 10 | closed form | exact |
| `hubbard_chain_6` | 12 | 38 | OpenFermion; U = 0 limit | independent |
| `hubbard_square_2x2` | 8 | 28 | OpenFermion; U = 0 limit | independent |
| `hubbard_ladder_3x2` | 12 | 46 | OpenFermion; U = 0 limit | independent |
| `ssh_chain_10` | 10 | 18 | free fermions | exact |
| **π-electron (PPP)** | | | | |
| `ppp_ethylene` | 4 | 14 | PPPToolbox export; Hückel | independent |
| `ppp_allyl` | 6 | 29 | OpenFermion; Hückel limit | independent |
| `ppp_butadiene` | 8 | 48 | OpenFermion; Hückel limit | independent |
| `ppp_cyclobutadiene` | 8 | 52 | OpenFermion; Hückel limit | independent |
| `ppp_hexatriene` | 12 | 98 | OpenFermion; Hückel limit | independent |
| `ppp_benzene` | 12 | 102 | Hückel 6α + 8β; OpenFermion | exact |
| `ppp_naphthalene` | 20 | 254 | OpenFermion; Hückel limit | independent |
| **Ab initio molecules (STO-3G)** | | | | |
| `mol_HeHp` | 4 | 26 | PySCF FCI and HF | independent |
| `mol_H2` | 4 | 14 | PySCF FCI and HF | independent |
| `mol_H4` | 8 | 184 | PySCF FCI and HF | independent |
| `mol_H6` | 12 | 918 | PySCF FCI and HF | independent |
| `mol_LiH` | 12 | 630 | PySCF FCI and HF | independent |
| `mol_BeH2` | 14 | 665 | PySCF FCI and HF | independent |
| `mol_H2O` | 14 | 1085 | PySCF FCI and HF | independent |
| `mol_NH3` | 16 | 3096 | PySCF FCI and HF | independent |
| `mol_CH4` | 18 | 6891 | PySCF FCI and HF | independent |
| `mol_N2` | 20 | 3154 | PySCF FCI and HF | independent |
| **Lattice gauge theory** | | | | |
| `schwinger_8` | 8 | 43 | Gauss-law diagonal; J = 0 limit | independent |
| `schwinger_12` | 12 | 89 | Gauss-law diagonal; J = 0 limit | independent |
| **SYK and random** | | | | |
| `syk_8` | 4 | 70 | dense Majorana matrices | independent |
| `syk_12` | 6 | 495 | dense Majorana matrices | independent |
| `syk_16` | 8 | 1820 | dense Majorana matrices | independent |
| `random_pauli_12` | 12 | 106 | Hermiticity | consistency |

Levels: **exact** = exactly solvable or closed form; **independent** = independent solver or implementation; **literature** = published value; **consistency** = limits and algebraic properties only. Each instance also has a JSON file in [`data/hamiltonians/`](data/hamiltonians) with its terms, metadata, structure, spectrum and the outcome of every check.

## The PPP Pauli pack

The pack's files live unchanged in [`src/hamzoo/data/ppp_pack/`](src/hamzoo/data/ppp_pack) with its own [README](src/hamzoo/data/ppp_pack/README.md), `index.csv`, FCIDUMP files and Qiskit loader; `SHA256SUMS` pins every file to the release, and a test fails if one byte changes. Structure, parameters, coefficient digits and term order are therefore exactly those of the pack.

```python
from hamzoo import ppp_pack
ppp_pack.systems()                                  # ['chain2', 'chain4', ..., 'azulene']
H, header = ppp_pack.load("tmm_1a1", "bliss")       # PauliSum (eV) + typed header (shift, num_up, ...)
ppp_pack.row("tmm_1a1", "bliss")                     # index.csv row: E0, Emax, lambda, ground spin, ...
ppp_pack.spin_groups("tmm_1a1")                      # sector: num_up on qubits 0..N-1, num_down on N..2N-1
hamzoo.verify("ppp_pack.tmm_1a1_bliss")              # its checks
```

| System | Family | Qubits | Variants (terms) | λ site → BLISS (eV) | E0 (eV) | Ground spin |
|---|---|---:|---|---|---:|---|
| `chain2` (ethylene) | A1 polyene chains | 4 | site (14), bliss (6) | 30.0 → 7.2 | -26.367924 | singlet |
| `chain4` (butadiene) | A1 polyene chains | 8 | site (48), bliss (36) | 86.2 → 28.2 | -53.485975 | singlet |
| `chain6` (hexatriene) | A1 polyene chains | 12 | site (98), bliss (70) | 154.2 → 59.0 | -80.645623 | singlet |
| `chain8` (octatetraene) | A1 polyene chains | 16 | site (164), bliss (148) | 230.0 → 100.7 | -107.814470 | singlet |
| `chain10` (decapentaene) | A1 polyene chains | 20 | site (246), bliss (214) | 311.6 → 144.5 | -134.986139 | singlet |
| `ring4` (square cyclobutadiene) | A2 rings | 8 | site (52), bliss (28) | 96.6 → 27.2 | -52.628152 | singlet |
| `ring6` (benzene) | A2 rings | 12 | site (102), bliss (66), huckel (406) | 172.1 → 55.5 | -82.553924 | singlet |
| `ring8` (planar cyclooctatetraene ([8]annulene)) | A2 rings | 16 | site (168), bliss (120) | 255.4 → 87.4 | -107.925035 | singlet |
| `ring10` (planar [10]annulene) | A2 rings | 20 | site (250), bliss (190) | 344.1 → 128.7 | -136.175304 | singlet |
| `chain4_hubbard` (butadiene, Hubbard twin (no intersite Coulomb)) | B Hubbard twins | 8 | site (24), bliss (16) | 49.3 → 26.9 | -49.751670 | singlet |
| `ring4_hubbard` (square cyclobutadiene, Hubbard twin (no intersite Coulomb)) | B Hubbard twins | 8 | site (28), bliss (20) | 54.2 → 31.9 | -49.873065 | singlet |
| `chain10_hubbard` (decapentaene, Hubbard twin (no intersite Coulomb)) | B Hubbard twins | 20 | site (66), bliss (46) | 130.5 → 74.5 | -125.325826 | singlet |
| `ring10_hubbard` (planar [10]annulene, Hubbard twin (no intersite Coulomb)) | B Hubbard twins | 20 | site (70), bliss (50) | 135.6 → 79.6 | -125.947609 | singlet |
| `tmm` (trimethylenemethane, ground triplet 3A2' (D3h)) | C diradicals | 8 | site (48), bliss (28) | 87.2 → 25.9 | -51.194881 | triplet |
| `tmm_1a1` (trimethylenemethane, singlet 1A1 geometry (planar C2v)) | C diradicals | 8 | site (48), bliss (32) | 86.9 → 25.9 | -51.151686 | triplet |
| `tmm_1b1` (trimethylenemethane, singlet 1B1 geometry (CH2 twisted 90°)) | C diradicals | 8 | site (44), bliss (32) | 82.4 → 21.4 | -50.160281 | triplet, degenerate with a singlet |
| `m_xylylene` (m-xylylene) | C diradicals | 16 | site (168), bliss (112) | 259.4 → 86.0 | -107.488604 | triplet |
| `naphthalene` (naphthalene (idealised)) | D symmetry pair | 20 | site (254), bliss (178) | 371.6 → 127.6 | -138.306933 | singlet |
| `azulene` (azulene (idealised)) | D symmetry pair | 20 | site (254), bliss (206) | 370.4 → 131.0 | -137.184394 | singlet |

**Verification (202 checks, all pass, largest deviation 5×10⁻¹⁰ eV = the 12-digit rounding of `index.csv`):**

1. file integrity against `index.csv` (terms, diagonal terms, distinct |c|, weight, one-norm, identity);
2. symmetry audit: real operator, `N_up` and `N_down` conserved;
3. every site file rebuilt term by term from its FCIDUMP with the zoo's own Jordan–Wigner map (agreement 3×10⁻¹² eV);
4. the integrals reproduce U, α, Schulten β(r) and Ohno γ(r) on a planar geometry, *without any geometry file*: distances from inverting γ equal distances from inverting β on every bond (10⁻¹⁶ Å);
5. every BLISS file equals site + a(N̂ − Nₑ) + b(N̂² − Nₑ²) with (a, b) the header's `shift`, which proves sector equivalence symbolically at any size; the Hückel file matches the site file in every (N↑, N↓) block;
6. PySCF FCI on the FCIDUMP (no qubit operator involved) reproduces E0, and exact diagonalization reproduces E0 and Emax up to 16 qubits.

`Manifest.toml` of the pack is not redistributed: it pins ConjuGate.jl from a local path on the authors' machine. `Project.toml`, `generate.jl` and the commit (`f0fdfd0`) in the pack README record the provenance.

## The hamilop format for every Hamiltonian

`hamilop/0.4` (header `# key = value`, then `coeff [X0 Y3] +` per term) is the zoo's exchange format. Any instance can be written in it, so tools built for the pack (for example a T/Toffoli-count optimizer) accept every Hamiltonian of the zoo:

```python
hamzoo.export_hamilop("hubbard_square_2x2", "hubbard.hamilop")   # header carries num_up, num_down, mode_order
H, header = hamzoo.read_hamilop("hubbard.hamilop")               # exact round trip (shortest-repr floats)
```

Fermionic instances get `num_up`, `num_down` and `mode_order` (`spin-block` or `interleaved`). The pack's own `load_hamilop.py` reads every exported file, but its `sector_indices` assumes spin-block order; for `interleaved` files use `hamzoo.CATALOGUE[name].sector_basis()`. Spin, gauge and random models have `num_up = none`.

`PauliSum.terms` is `[(coeff, ((qubit, 'X'|'Y'|'Z'), ...)), ...]` with the identity in `PauliSum.constant`, which is the input format of `rotation_selector.TrotterProblem(H.terms, H.n_qubits, t)`.

**Comparing site and BLISS costs.** BLISS and site operators agree only on the target sector. Compare them at the same evolution time *t* (not at t = π/λ, which differs between the two) and with an error measured on the sector, ‖(U − e^{−iHt})P‖, as the pack README recommends. An error measured on the full register treats the BLISS file as a different operator.

## Install

```bash
pip install -e .                       # numpy + scipy only
pip install -e ".[verify,qiskit,figures]"   # + OpenFermion, PySCF, pytest, Qiskit, matplotlib
```

## Verify

```bash
pytest -q                              # all tests, about 50 s
python scripts/verify_all.py           # human-readable report -> data/verification.json
```

## Audit a Hamiltonian from anywhere

```python
import hamzoo
text = hamzoo.load_hamlib("ham_file.hdf5", key)       # or any str(openfermion.QubitOperator)
report = hamzoo.audit(text, hamzoo.fermion_charges(n_qubits, spin_order="interleaved"))
report["max_imag"], report["charges"]["N"]           # {'upper': ..., 'lower': ..., 'conserved': ...}
```

`lower ≤ ‖[H, N]‖ ≤ upper`; both are exactly zero when the charge is conserved. `load_hamlib` needs `h5py`; it decodes the dataset at `key` the same way as HamLib's own `read_openfermion_hdf5` snippet.

## Conventions

- `H = c0·I + Σ_j c_j P_j` with real `c_j`; qubit `q` is bit `q` of a basis index (little-endian, as in Qiskit).
- Spin models use Pauli operators (`X_iX_j + Y_iY_j + Z_iZ_j = 4 S_i·S_j`).
- Fermions use Jordan–Wigner, `a_p = Z_0…Z_(p-1) (X_p + iY_p)/2`, `n_p = (1 − Z_p)/2`.
  Hubbard and molecules interleave spin orbitals (`2p` up, `2p+1` down); PPP uses spin blocks (sites up, then sites down).
- Ground energies are reported in the physical symmetry sector stored with each instance (`CATALOGUE[name].sector_basis()`).

## Reproduce the data and the paper

```bash
python scripts/verify_all.py           # checks          -> data/verification.json
python scripts/build_data.py           # properties      -> data/catalogue.json, data/hamiltonians/*.json,
                                       #                    paper/figures/*.pdf, paper/tables/*.tex  (~6 min)
python -c "from hamzoo.models import molecular; molecular.build_cache()"   # rebuild molecules (PySCF)
python scripts/trotter_energy.py       # eigenphase errors -> data/trotter_energy.json, Fig. 4  (~12 min)
cd paper && latexmk -pdf main.tex      # the paper
```

## Repository layout

```
src/hamzoo/
  pauli.py            Pauli sums, sparse matrices, symmetry sectors, exact diagonalization
  catalogue.py        the 41 core instances with references and verification
  reference.py        independent solvers (free fermions, Bethe ansatz, Majorana matrices, ...)
  properties.py       structure, spectra, Trotter errors (operator norm and eigenphase), term orderings
  audit.py            symbolic Hermiticity / conserved-charge audit, OpenFermion and HamLib readers
  hamilop.py          hamilop/0.4 reader and writer, export of any instance
  ppp_pack.py         the PPP Pauli pack: loader, FCIDUMP reader, its six checks
  data/ppp_pack/      the pack v1.1, unchanged (hamiltonians/, fcidump/, index.csv, README.md, SHA256SUMS)
  models/             spin, fermion (Hubbard, SSH, PPP, Schwinger), molecular, random (SYK)
  data/molecular.json molecular Hamiltonians, integrals, HF and FCI energies
data/                 catalogue.json, verification.json, trotter_energy.json, hamiltonians/*.json
scripts/              verify_all.py, build_data.py, trotter_energy.py
tests/                pytest suite
paper/                manuscript, figures, tables, bibliography
```

## Contributing

New Hamiltonians are welcome if they come with **at least one reference that does not reuse the code that builds them** (an exact solution, an independent solver or implementation, or a published value). See `catalogue.py` for examples.

## Citation

See [`CITATION.cff`](CITATION.cff). If you use the molecular Hamiltonians, please also cite PySCF; for individual models, cite the original references listed for each instance.

## License

MIT
