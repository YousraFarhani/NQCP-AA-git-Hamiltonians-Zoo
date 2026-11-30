"""Structural and time-evolution properties of a Pauli-sum Hamiltonian.

Structure (cheap, any size)
    locality              maximum and mean Pauli weight
    diagonal_fraction     share of terms that are products of Z only
    coefficient classes   number of distinct |c| and size of the largest equal class
    commuting groups      greedy partition into fully commuting groups (diagonal first)
    qwc groups            greedy partition into qubit-wise commuting groups
    anticommuting density fraction of term pairs that anticommute
    commutator weight     W = sum over anticommuting pairs in different groups of 2|c_i c_j|,
                          which bounds sum_{g<h} ||[H_g, H_h]|| (first-order Trotter error)

Spectrum and evolution (dense, small systems)
    spectral norm, ground energy, lambda / ||H||, exact Trotter errors of grouped
    first- and second-order product formulas.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import expm

from .pauli import PauliSum


def _arrays(H: PauliSum):
    xs, zs = H.masks()
    return np.array(xs, dtype=np.uint64), np.array(zs, dtype=np.uint64)


def anticommutation_matrix(H: PauliSum, rows=None):
    x, z = _arrays(H)
    r = slice(None) if rows is None else rows
    s = np.bitwise_count((x[r, None] & z[None, :]) ^ (z[r, None] & x[None, :]))
    return (s & 1).astype(bool)


def commuting_groups(H: PauliSum, qubit_wise=False):
    """Greedy grouping in order of decreasing |c|; diagonal terms form the first group
    (full commutation only). Returns a list of lists of term indices."""
    x, z = _arrays(H)
    c = np.abs(H.coeffs())
    diag = [i for i in range(len(H)) if x[i] == 0]
    order = sorted((i for i in range(len(H)) if x[i] != 0 or qubit_wise), key=lambda i: -c[i])
    groups = [] if qubit_wise or not diag else [diag]
    reps = [] if qubit_wise or not diag else [(np.uint64(0), np.bitwise_or.reduce(z[diag]))]
    members_x = [] if qubit_wise or not diag else [x[diag]]
    members_z = [] if qubit_wise or not diag else [z[diag]]
    for i in order:
        placed = False
        for g in range(len(groups)):
            if qubit_wise:
                gx, gz = reps[g]
                # qubit-wise: on every shared qubit the single-qubit Paulis must be equal
                both = (x[i] | z[i]) & (gx | gz)
                if ((x[i] ^ gx) & both) == 0 and ((z[i] ^ gz) & both) == 0:
                    groups[g].append(i); reps[g] = (gx | x[i], gz | z[i]); placed = True; break
            else:
                s = np.bitwise_count((x[i] & members_z[g]) ^ (z[i] & members_x[g]))
                if not (s & 1).any():
                    groups[g].append(i)
                    members_x[g] = np.append(members_x[g], x[i]); members_z[g] = np.append(members_z[g], z[i])
                    placed = True; break
        if not placed:
            groups.append([i])
            if qubit_wise:
                reps.append((x[i], z[i]))
            else:
                members_x.append(np.array([x[i]], dtype=np.uint64)); members_z.append(np.array([z[i]], dtype=np.uint64))
    return groups


def commutator_weight(H: PauliSum, groups):
    """sum over anticommuting term pairs (i < j) in different groups of 2 |c_i c_j|, and the
    fraction of all term pairs that anticommute."""
    c = np.abs(H.coeffs())
    label = np.empty(len(H), dtype=int)
    for g, idx in enumerate(groups):
        label[idx] = g
    W, anti, L = 0.0, 0, len(H)
    for start in range(0, L, 256):
        rows = slice(start, min(start + 256, L))
        A = anticommutation_matrix(H, rows)
        ii = np.arange(rows.start, rows.stop)[:, None]
        upper = np.arange(L)[None, :] > ii
        A &= upper
        anti += int(A.sum())
        diff = label[rows.start:rows.stop, None] != label[None, :]
        W += float((2 * c[rows.start:rows.stop, None] * c[None, :])[A & diff].sum())
    pairs = L * (L - 1) / 2
    return W, (anti / pairs if pairs else 0.0)


def structure(H: PauliSum):
    w = np.array([len(o) for _, o in H.terms])
    x, z = _arrays(H)
    cls: dict = {}
    for cc in np.abs(H.coeffs()):
        key = round(float(cc), 9)
        cls[key] = cls.get(key, 0) + 1
    groups = commuting_groups(H)
    qwc = commuting_groups(H, qubit_wise=True)
    W, anti = commutator_weight(H, groups)
    supports = [bin(int(np.bitwise_or.reduce(x[g] | z[g]))).count("1") for g in groups]
    return dict(n_qubits=H.n_qubits, n_terms=len(H), one_norm=H.one_norm(),
                max_weight=int(w.max()), mean_weight=float(w.mean()),
                diagonal_fraction=float((x == 0).mean()),
                distinct_coefficients=len(cls), largest_equal_class=max(cls.values()),
                commuting_groups=len(groups), largest_group=max(len(g) for g in groups),
                max_group_support=max(supports), qwc_groups=len(qwc),
                anticommuting_density=anti, commutator_weight=W)


# ---------------------------------------------------------------------- spectrum and evolution
def spectrum_summary(H: PauliSum, max_qubits=16):
    if H.n_qubits > max_qubits:
        return {}
    M = H.matrix()
    if H.n_qubits <= 12:
        w = np.linalg.eigvalsh(M.toarray())
        lo, hi = w[0], w[-1]
    else:
        from scipy.sparse.linalg import eigsh
        lo = eigsh(M, k=1, which="SA", tol=1e-10)[0][0]
        hi = eigsh(M, k=1, which="LA", tol=1e-10)[0][0]
    norm = max(abs(lo), abs(hi))
    # without the identity part: ||H - c I||
    lo0, hi0 = lo - H.constant, hi - H.constant
    norm0 = max(abs(lo0), abs(hi0))
    return dict(e_min=float(lo), e_max=float(hi), spectral_norm=float(norm),
                spectral_norm_traceless=float(norm0),
                lambda_over_norm=float(H.one_norm() / norm0) if norm0 else None)


def group_matrices(H: PauliSum, groups):
    out = []
    for g in groups:
        sub = PauliSum(H.n_qubits, [H.terms[i] for i in g], 0.0)
        out.append(sub.matrix().toarray())
    return out


def trotter_errors(H: PauliSum, t, rs=(1, 2, 4, 8, 16, 32), groups=None, max_qubits=10):
    """Exact spectral-norm errors ||U_k(t/r)^r - exp(-iHt)|| (up to global phase) of the
    first- (k = 1) and second-order (k = 2) product formulas over commuting groups."""
    if H.n_qubits > max_qubits:
        return {}
    groups = groups or commuting_groups(H)
    mats = group_matrices(H, groups)
    eig = [np.linalg.eigh(m) for m in mats]
    Htot = sum(mats)
    U = expm(-1j * t * Htot)
    def gexp(k, tau):
        w, V = eig[k]
        return (V * np.exp(-1j * tau * w)) @ V.conj().T
    def dist(A, B):
        ph = np.angle(np.trace(B.conj().T @ A))
        return float(np.linalg.norm(A - np.exp(1j * ph) * B, 2))
    out = {1: [], 2: []}
    G = len(mats)
    for r in rs:
        dt = t / r
        S1 = np.eye(len(U), dtype=complex)
        for k in range(G):
            S1 = gexp(k, dt) @ S1
        S2 = np.eye(len(U), dtype=complex)
        for k in list(range(G - 1)):
            S2 = gexp(k, dt / 2) @ S2
        S2 = gexp(G - 1, dt) @ S2
        for k in reversed(range(G - 1)):
            S2 = gexp(k, dt / 2) @ S2
        out[1].append(dist(np.linalg.matrix_power(S1, r), U))
        out[2].append(dist(np.linalg.matrix_power(S2, r), U))
    return dict(t=t, r=list(rs), first_order=out[1], second_order=out[2], groups=G)


# ---------------------------------------------------------------------- eigenphase (QPE) errors
def _label(ops, n):
    s = ["I"] * n
    for q, p in ops:
        s[q] = p
    return "".join(s)


def term_orderings(H: PauliSum, n_random=3, seed=0):
    """Per-Pauli-string orderings of a product formula (indices into H.terms).

    magnitude      decreasing |c|
    lexicographic  string labels with qubit 0 first and I < X < Y < Z
    diagonal_first Z-only strings first, then increasing Pauli weight, ties lexicographic
    grouped        the commuting groups of ``commuting_groups`` (diagonal group first)
    random_k       uniformly random permutations (fixed seeds)"""
    n, L = H.n_qubits, len(H)
    lab = [_label(o, n) for _, o in H.terms]
    c = np.abs(H.coeffs())
    out = {"magnitude": sorted(range(L), key=lambda i: (-c[i], lab[i])),
           "lexicographic": sorted(range(L), key=lambda i: lab[i]),
           "diagonal_first": sorted(range(L), key=lambda i: (any(p != "Z" for _, p in H.terms[i][1]),
                                                             len(H.terms[i][1]), lab[i])),
           "grouped": [i for g in commuting_groups(H) for i in g]}
    rng = np.random.default_rng(seed)
    for k in range(n_random):
        out[f"random_{k}"] = list(rng.permutation(L))
    return out


def _step(term_mats, coeffs, order, dt, second):
    d = term_mats[0].shape[0]
    S = np.eye(d, dtype=complex)
    seq = [(i, dt) for i in order]
    if second:
        seq = [(i, dt / 2) for i in order] + [(i, dt / 2) for i in reversed(order)]
    for i, tau in seq:                      # exp(-i c tau P) = cos(c tau) - i sin(c tau) P
        th = coeffs[i] * tau
        S = np.cos(th) * S - 1j * np.sin(th) * (term_mats[i] @ S)
    return S


def trotter_energy_errors(H: PauliSum, taus=(0.5, 0.25, 0.125, 0.0625), orderings=None, basis=None,
                          max_qubits=10, degeneracy_tol=1e-8):
    """Ground-state eigenphase errors of per-term first- and second-order product formulas.

    For a step dt = tau / lambda (lambda = 1-norm, so |E| dt < pi and no phase wraps), the
    product formula S(dt) is built exactly, diagonalised, and the eigenvectors with the
    largest weight on the exact ground space are selected (as many as its degeneracy).
    ``basis`` (sorted basis indices of the physical symmetry sector) restricts the reference
    ground space to that sector, which is the state QPE would be given.
    Their energies E = -arg(eigenvalue) / dt are compared with the exact ground energy;
    the error reported is the largest deviation. This is the error that QPE on S(dt)
    sees for an exact ground-state input. For comparison, the operator error rate
    ||S(dt) - exp(-i H dt)|| / dt, which bounds the energy error from above, is returned for
    the first-order formula as well."""
    n = H.n_qubits
    if n > max_qubits:
        return {}
    orderings = orderings or term_orderings(H)
    mats = [PauliSum(n, [(1.0, o)], 0.0).matrix().tocsr() for _, o in H.terms]   # one entry per row
    coeffs = H.coeffs()
    Hm = H.matrix().toarray() - H.constant * np.eye(2**n)
    w, V = np.linalg.eigh(Hm)
    if basis is None:
        ws, G = w, V
    else:
        ws, Vs = np.linalg.eigh(Hm[np.ix_(basis, basis)])
        G = np.zeros((len(w), len(ws)), dtype=complex)
        G[basis, :] = Vs
    g = int(np.sum(ws < ws[0] + degeneracy_tol))
    G = G[:, :g]
    e0 = ws[0]
    lam = float(np.abs(coeffs).sum())
    real = all(sum(p == "Y" for _, p in o) % 2 == 0 for _, o in H.terms)
    res = dict(n_qubits=n, one_norm=lam, ground_degeneracy=g, real=real, taus=list(taus),
               e0=float(e0), orderings={})
    for name, order in orderings.items():
        row = {}
        for second in (False, True):
            errs, op = [], []
            for tau in taus:
                dt = tau / lam
                S = _step(mats, coeffs, order, dt, second)
                ev, U = np.linalg.eig(S)
                U /= np.linalg.norm(U, axis=0)
                weight = np.linalg.norm(G.conj().T @ U, axis=0) ** 2
                pick = np.argsort(-weight)[:g]
                E = -np.angle(ev[pick]) / dt
                errs.append(float(np.max(np.abs(E - e0))))
                if not second and name == "grouped":
                    exact = (V * np.exp(-1j * dt * w)) @ V.conj().T
                    op.append(float(np.linalg.norm(S - exact, 2) / dt))
            row["second" if second else "first"] = errs
            if op:
                row["operator_rate_first"] = op
        res["orderings"][name] = row
    return res


def loglog_slope(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = y > 1e-10          # below this the eigenphase error is numerical noise
    if ok.sum() < 2:
        return None
    return float(np.polyfit(np.log(x[ok]), np.log(y[ok]), 1)[0])
