# PPP Pauli pack

Qubit Hamiltonians of π-electron molecules, as Pauli strings with real coefficients, for Trotter compilation studies. There are 19 systems from 4 to 20 qubits: 15 Pariser–Parr–Pople (PPP) models and Hubbard twins of 4 of them. Each system has a site-basis file and a BLISS-shifted file; benzene also has a Hückel-basis file. There are 39 Hamiltonian files.

## Changes in v1.1

Use v1.1 in place of v1. In v1, three geometries were not literature geometries: azulene and m-xylylene were force-field structures (RDKit MMFF), and trimethylenemethane came from a file of unknown origin. v1.1 replaces them and adds two TMM geometries:

- `tmm`: now D3h, C–C 1.4074 Å (CCSD(T)/cc-pVTZ).
- `tmm_1a1`, `tmm_1b1`: new; the geometries of the two lowest singlet states (see item 8 below).
- `m_xylylene`: now the geometry of Döhnert & Koutecký 1980.
- `azulene`: now idealised (regular polygons, 1.397 Å). In v1 its force-field geometry gave 58 distinct |c|; now 15.

All other files are unchanged.

## Choices we made — please confirm

We made these choices for you. Please tell us if one does not suit your study.

1. **Error metric (provisional).** My assumption how you measure the error for inputs in the N-electron sector: ε = ‖(U_circuit − e^{−iHt}) P‖, where P projects onto the sector of `num_up` (up electron) and `num_down` (down electron), the norm is the spectral norm on the full register, and a global phase is allowed. The output is not restricted to the sector, because a compiled circuit can leave it (see "Structure of the operators"). The BLISS files are equal to the site files only in this sector, so they have the same target under this metric. If you measure on the full register without P, a BLISS file evolves a different operator than the site file; then use only the rows of `index.csv` with `same_target_full_register = yes`.
2. **Time and error target.** You choose t and ε. For the scales, `index.csv` gives the one-norm λ, the sector range [E0, Emax] and the largest hopping |β| of each system.
3. **Parameters.** All PPP models use the Schulten 1976 parameters: U = 11.13 eV, α = −11.16 eV, hopping β(r) = −2.60 eV + 3.21 eV/Å · (r − 1.397 Å) on bonded pairs, Ohno Coulomb law γ(r) = U / √(1 + (U r / 14.397 eV·Å)²) between all pairs.
4. **Sector.** Half filling with S_z = 0: `num_up = num_down = N/2` for N sites. The lowest state of this sector is a singlet for all systems except the diradicals (column `ground_spin`): for `tmm`, `tmm_1a1` and `m_xylylene` it is the M_s = 0 member of the triplet ground state; for `tmm_1b1` the triplet and a singlet have the same energy.
5. **Hubbard twins.** A Hubbard twin is the same PPP model with the intersite Coulomb set to zero. U and β(r) do not change, so U/|β| = 4.0–4.6.
6. **Equal coefficients.** Coefficients that are equal by symmetry can differ in the last digits (ethylene: `Z0` 2.7974999999999985, `Z1` 2.7974999999999977). The column `distinct_abs_coeff` counts distinct |c| with a tolerance of 1e-10 eV.
7. **No tapered files.** Two Z₂ symmetries (the parities of the spin-up and spin-down electron numbers) let you remove 2 qubits from any file. For the files of 12 qubits and more that we checked, this does not change the number of terms; in small systems terms merge (ethylene 14 → 5, butadiene 48 → 42).
8. **Geometries.** All are planar model geometries from the literature. Each row of `index.csv` names its source (column `geometry_source`).
   - Chains, rings and naphthalene: the idealised geometries of PPP literature that ConjuGate reproduces (chains 1.35/1.46 Å as in the Schulten 1976 set; rings 1.40 Å as in the Bendazzoli 1991 set; naphthalene 1.40 Å, 120°, as in Sony & Shukla 2007).
   - `m_xylylene`: hexagon 1.40 Å with the two CH2 carbons radial at 1.40 Å (Döhnert & Koutecký 1980, entry 20).
   - `azulene`: regular pentagon and heptagon of side 1.397 Å (Valentim et al. 2020).
   - `tmm`: D3h, C–C 1.4074 Å (CCSD(T)/cc-pVTZ, Slipchenko & Krylov 2003, Fig. 4a).
   - `tmm_1a1`: the planar C2v minimum of the singlet 1A1 state (SF-DFT/6-31G*, Slipchenko & Krylov 2002, Fig. 6).
   - `tmm_1b1`: the C2v minimum of the lowest singlet 1B1, One turned CH2 has no π overlap with the centre, so that bond has hopping 0 (the header gives one hopping value per bond) and no XX/YY terms: 44 terms against 48. The PPP model keeps the Coulomb terms of that site.
   - The TMM geometries are ab initio geometries; they are not part of a PPP literature reproduction.

## Systems

| Family | Files (`<id>_<variant>.hamilop`) | Sites | Qubits | Purpose |
|---|---|---|---|---|
| A1 polyene chains | `chain2` … `chain10` (ethylene, butadiene, hexatriene, octatetraene, decapentaene) | 2–10 | 4–20 | size series; bond lengths 1.35/1.46 Å |
| A2 rings | `ring4` … `ring10` (square cyclobutadiene, benzene, planar [8]- and [10]annulene) | 4–10 | 8–20 | size series; high symmetry; C–C 1.40 Å |
| B Hubbard twins | `chain4_hubbard`, `ring4_hubbard`, `chain10_hubbard`, `ring10_hubbard` | 4, 10 | 8, 20 | the cost of the long-range Coulomb terms |
| C diradicals | `tmm`, `tmm_1a1`, `tmm_1b1` (trimethylenemethane at three geometries), `m_xylylene` | 4, 8 | 8, 16 | triplet ground states; how geometry changes the operator |
| D symmetry pair | `naphthalene` (1.40 Å), `azulene` (1.397 Å), both idealised | 10 | 20 | same size and term count, different number of distinct angles |

Variants: `site` (site basis), `bliss` (site basis with the BLISS shift of least one-norm, Loaiza & Izmaylov 2023), `huckel` (Hückel-orbital basis; `ring6` only).

## Conventions

- **Format.** `hamilop/0.4`: header lines `# key = value`, then one term per line in OpenFermion text notation, for example `-1.375435 [X0 X1] +`. `[]` is the identity term. OpenFermion's `QubitOperator` reads the body as written (tested with OpenFermion 1.8.1).
- **Units.** Coefficients in eV. With ħ = 1, the time t of `e^{−iHt}` is in ħ/eV (1 ħ/eV = 0.6582 fs). Chemical accuracy, 1 kcal/mol (1.6 mHa), is 0.0434 eV.
- **Qubits.** Jordan–Wigner mapping, spin-block order: qubit i is site i with spin up, qubit N + i is site i with spin down. |1⟩ is an occupied spin orbital, n_k = (I − Z_k)/2.
- **Identity term.** Kept in every file. It is a global phase of `e^{−iHt}`. In the BLISS files it also holds the constant part of the shift.
- **Real operator.** All coefficients are real, and every Pauli string has an even number of Y factors.
- **FCIDUMP.** `fcidump/<id>.fcidump` holds the same model as one- and two-electron integrals in the site basis, in **hartree** (1 hartree = 27.211386245988 eV), chemist notation (pq|rs). It gives the diagonal part as a function of the occupations directly: on-site energies, U, and the intersite Coulomb matrix.

## Load in Qiskit

```python
from load_hamilop import load_hamilop, sector_indices

op, header = load_hamilop("hamiltonians/naphthalene_site.hamilop")   # SparsePauliOp
idx = sector_indices(op.num_qubits, header["num_up"], header["num_down"])
```

`load_hamilop` builds the operator from explicit qubit indices, so qubit k of the file is qubit k in Qiskit (Qiskit's label strings are little-endian; the loader does not use them). `sector_indices` gives the basis-state indices of the sector, with bit k of the index for qubit k. Tested with Qiskit 2.6.2, Python 3.13.

## index.csv

One row per Hamiltonian file.

| Column | Meaning |
|---|---|
| `id`, `family`, `system`, `variant`, `file` | identification |
| `geometry_source` | how the site coordinates were made |
| `sites`, `qubits`, `num_up`, `num_down`, `sector_dim` | register and sector |
| `terms_nonidentity`, `terms_diagonal`, `terms_offdiagonal` | Pauli terms without the identity; diagonal = only I and Z |
| `distinct_abs_coeff` | distinct \|c\| of the non-identity terms, tolerance 1e-10 eV |
| `max_weight` | largest Pauli weight |
| `one_norm_eV`, `identity_eV` | Σ\|c\| without the identity; the identity coefficient |
| `max_abs_hopping_eV` | largest \|β\| over the bonds |
| `E0_eV`, `Emax_eV` | lowest and highest eigenvalue in the sector (the same for all variants of a system). The file headers also carry E0 as `reference_ground_energy` up to 16 qubits; the 20-qubit headers say `none`, and their E0 (Lanczos) is only here |
| `ground_spin` | spin of the lowest sector state, from the lowest energies of the S_z = 0, 1, 2 sectors; "degenerate with a singlet" when the lowest S_z = 0 level occurs more often than the lowest S_z = 1 level (checked up to 16 qubits) |
| `same_target_full_register` | `yes`: the operator equals the site operator on the full register, up to an orbital rotation; `no`: equal only in the sector (BLISS) |

## Structure of the operators

- **Diagonal terms dominate in PPP.** The Ohno Coulomb term is density–density, so every pair of qubits has a ZZ term. At 20 qubits, 210 of 246–254 terms are diagonal, and all diagonal terms commute. The 20-qubit Hubbard twins have 30 diagonal terms of 66–70.
- **Few distinct coefficients in symmetric geometries.** Naphthalene and azulene both have 254 terms; naphthalene has 10 distinct |c|, azulene 15.
- **Geometry changes the coefficients, not the term count.** The Coulomb term couples every pair of sites, and the hopping follows the bonds, so a planar geometry change moves only the values: `tmm` (D3h) has 5 distinct |c|, `tmm_1a1` 8, both with 48 terms. Only the turned CH2 of `tmm_1b1` removes terms (44).
- **BLISS removes terms.** It does not add Pauli strings, and it drives some diagonal coefficients to zero: naphthalene 254 → 178, ring10 250 → 190, chain10 246 → 214, azulene 254 → 206, `tmm` 48 → 28. The hopping terms do not change.
- **Hopping terms come in pairs.** Each bond and spin gives X_iZ…ZX_j and Y_iZ…ZY_j with the same coefficient. Only the pair conserves the electron number; one string alone does not. On the `chain4` register (sector 2, 2): e^{−i0.3 X0X1} alone moves weight 0.296 out of the sector, e^{−i0.3(X0X1+Y0Y1)} moves 0, and X0X1 at angle 0.3 with Y0Y1 at 0.3001 moves 1.0e-4. A circuit that synthesises the two angles with different errors therefore leaves the sector by about the synthesis error.
- **Pauli weight.** Chains have weight 2. A ring of N sites has weight N, from the Jordan–Wigner string of the bond that closes the ring.
- **Hückel basis.** `ring6_huckel` has 406 terms (78 diagonal, 328 off-diagonal) against 102 in `ring6_site`.

## Reproduce (for the authors)

`generate.jl` needs read access to the private ConjuGate.jl repository; `Manifest.toml` pins it from a local clone. The loader and its test need only Python.

```
julia --project=. generate.jl                                                 # about 75 s
uv run --python 3.13 --with qiskit --with scipy python test_loader.py          # about 55 s
```

`generate.jl` writes all files and stops if a check fails: the dense sector solver against ConjuGate's exact energy, dense against Lanczos on the 16-qubit sectors (agreement ≤ 3e-13 eV), and the sector spectrum of every BLISS and Hückel file against its site file (1e-8 eV). Two runs give identical bytes.

`test_loader.py` checks every file through the Qiskit loader: term count, one-norm and identity coefficient; every Pauli string and coefficient against the file text; the sector spectrum against `index.csv` for files up to 16 qubits; and the qubit map, by comparing diagonal elements of 25 random sector determinants with the determinant energies from the FCIDUMP file. Two negative controls (one hopping term removed; two qubits swapped) must fail.

## Provenance

- Generator: [ConjuGate.jl](https://github.com/fn-Alt-Down/ConjuGate.jl) v0.19.0, commit `f0fdfd0`, pinned in `Manifest.toml`; Julia 1.12.5; KrylovKit 0.10.4.
- Geometries: built in `generate.jl` (item 8 of "Choices we made"); the pack has no geometry files.
- Parameters: K. Schulten, I. Ohmine, M. Karplus, *J. Chem. Phys.* 64, 4422 (1976).
- Geometry sources: D. Döhnert, J. Koutecký, *J. Am. Chem. Soc.* 102, 1789 (1980); L. V. Slipchenko, A. I. Krylov, *J. Chem. Phys.* 117, 4694 (2002) and 118, 6874 (2003); A. Valentim et al., *Phys. Chem. Chem. Phys.* 22, 5882 (2020); P. Sony, A. Shukla, *Phys. Rev. B* 75, 155208 (2007).
