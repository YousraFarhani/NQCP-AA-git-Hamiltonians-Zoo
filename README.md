# Hamiltonians-Zoo

**A dataset of 66 qubit Hamiltonians for benchmarking quantum simulation**

Every Hamiltonian comes ready to use: one documented convention, its symmetry sector, an exact ground-state energy validated against an independent reference, and a profile of the properties that set its simulation cost (commuting groups, pauli 1-norm, locality, diagonal fraction, coefficient diversity, exact product-formula Trotter errors, commutator weight). 

All of this is stored in one JSON file per instance.

## Install

```bash
pip install -e .                        # core: numpy + scipy
pip install -e ".[qiskit]"              # + Qiskit export
pip install -e ".[verify,figures]"      # + tests, PySCF/OpenFermion cross-checks, plotting
```

## Quick start

```python
import hamzoo

H = hamzoo.get("ppp_benzene")          # 12 qubits, 102 Pauli terms
H.to_qiskit()                          # SparsePauliOp
H.matrix()                             # scipy sparse matrix
hamzoo.structure(H)                    # commuting groups, 1-norm, diagonal fraction, ...

hamzoo.names("ab-initio")              # all molecules
hamzoo.names(collection="ppp_pack")    # the 25 PPP-pack Hamiltonians
hamzoo.export_hamilop("mol_LiH", "LiH.hamilop")   # plain-text export
```

## What's inside

**Core collection: 41 Hamiltonians on 4 to 20 qubits**

| Family | Instances | Examples |
|---|---:|---|
| *Ab initio* molecules (STO-3G) | 10 | H₂, LiH, H₂O, NH₃, CH₄, N₂ |
| π-electron (Pariser–Parr–Pople) | 7 | ethylene, butadiene, benzene, naphthalene |
| Lattice fermions | 5 | Hubbard dimer, chain, 2×2, ladder; SSH chain |
| Spin models | 13 | Ising, Heisenberg, XXZ, Majumdar–Ghosh, toric code |
| Lattice gauge | 2 | Schwinger model, 8 and 12 sites |
| SYK and random | 4 | SYK with 8, 12, 16 Majoranas; random Pauli sum |

Electronic-structure Hamiltonians are at the centre. The other families are reference models with known solutions, chosen to isolate features of electronic structure.

**PPP Pauli pack: 25 Hamiltonians.** 12 π-electron molecules (polyene chains, rings, m-xylylene, naphthalene/azulene) with Schulten parameters, in site, BLISS and Hückel bases.

```python
from hamzoo import ppp_pack
H, header = ppp_pack.load("naphthalene", "bliss")
```

## Validation

Each reference value is checked against an exact solution (free fermions, Bethe ansatz, closed forms), an independent solver (PySCF full CI, OpenFermion) or a published value.

```bash
pytest -q                               # 163 tests, under a minute
```

## Conventions

- `H = c0·I + Σ c_j P_j`, real coefficients; qubit `q` is bit `q` of a basis index (as in Qiskit).
- Fermions use Jordan–Wigner. Molecules and Hubbard interleave spins; PPP models put all spin-up orbitals first.
- Ground energies refer to the physical symmetry sector: `hamzoo.CATALOGUE[name].sector_basis()`.
- Units: Hartree (molecules), eV (PPP), coupling constants (all others).

## Data files

| Path | Content |
|---|---|
| `data/hamiltonians/*.json` | one file per instance: terms, metadata, structure, spectrum, checks |
| `data/catalogue.json` | summary of all instances |
| `data/trotter_energy.json` | product-formula energy errors (instances up to 10 qubits) |
| `src/hamzoo/data/ppp_pack/` | the PPP Pauli pack files, integrals and index |

To regenerate all data, figures and tables, run `scripts/verify_all.py`, `scripts/build_data.py` and `scripts/trotter_energy.py`.

## Contributing

New Hamiltonians are welcome if they come with an independent reference: an exact solution, an independent solver or implementation, or a published value. See `catalogue.py` for examples.

## Citation

If you use Hamiltonians-Zoo in your work, please cite:

```bibtex
@misc{hamiltonianzoo2026,
  author       = {Farhani, Yousra and Fabian, Marcel D. and Solomon, Gemma C.},
  title        = {hamiltonian-zoo: a verified, structure-annotated collection of benchmark qubit {H}amiltonians},
  year         = {2026},
  month        = nov,
  note         = {Version 0.3.0, released 2026-11-29},
  howpublished = {\url{https://github.com/YousraFarhani/NQCP-AA-git-Hamiltonians-Zoo}}
}
```

If you use the molecular Hamiltonians, please also cite [PySCF](https://pyscf.org/about.html#how-to-cite).

## License

Released under the [MIT License](LICENSE).
