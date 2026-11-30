"""Read and write the ``hamilop/0.4`` text format.

The format (defined by the PPP Pauli pack, see ``data/ppp_pack/README.md``): header lines
``# key = value``, then one Pauli term per line in OpenFermion text notation, e.g.
``-1.375435 [X0 X1] +``, where ``[]`` is the identity. Qubit k of the file is qubit k of the
PauliSum. Coefficients are kept exactly as written: no rounding, no merging of terms that are
equal only by symmetry.
"""
from __future__ import annotations

import re
from pathlib import Path

from .pauli import PauliSum

FORMAT = "hamilop/0.4"
_TERM = re.compile(r"^([-+]?[0-9.]+(?:[eE][-+]?[0-9]+)?)\s*\[([^\]]*)\]\s*\+?$")
_OP = re.compile(r"^([XYZ])([0-9]+)$")
_INT = ("num_qubits", "num_up", "num_down", "num_terms", "sector_dimension")
_FLOAT = ("one_norm", "reference_ground_energy", "U", "alpha", "Z")


def _typed(key, value):
    if value == "none":
        return None
    if key in _INT:
        return int(value)
    if key in _FLOAT:
        return float(value)
    if key == "shift":
        return tuple(float(v) for v in value.split())
    return value


def parse_hamilop(text: str, source: str = "<string>"):
    """Return ``(PauliSum, header)``; raises ValueError on any malformed line or on a
    header that disagrees with the body (format, term count, one-norm)."""
    header, pairs, constant = {}, [], 0.0
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("#"):
            key, sep, value = s[1:].partition("=")
            if sep:
                header[key.strip()] = _typed(key.strip(), value.strip())
            continue
        m = _TERM.match(s)
        if m is None:
            raise ValueError(f"{source}: cannot read the term line {line!r}")
        c = float(m.group(1))
        ops = []
        for tok in m.group(2).split():
            t = _OP.match(tok)
            if t is None:
                raise ValueError(f"{source}: cannot read the Pauli factor {tok!r}")
            ops.append((int(t.group(2)), t.group(1)))
        if len({q for q, _ in ops}) != len(ops):
            raise ValueError(f"{source}: a qubit occurs twice in {m.group(2)!r}")
        if ops:
            pairs.append((c, tuple(sorted(ops))))
        else:
            constant += c
    if header.get("format") != FORMAT:
        raise ValueError(f"{source}: format {header.get('format')!r}, expected {FORMAT}")
    if len({o for _, o in pairs}) != len(pairs):
        raise ValueError(f"{source}: a Pauli string occurs twice")
    H = PauliSum(header["num_qubits"], pairs, constant)
    if header.get("num_terms") is not None and len(pairs) != header["num_terms"]:
        raise ValueError(f"{source}: {len(pairs)} non-identity terms, header says {header['num_terms']}")
    if header.get("one_norm") is not None and abs(H.one_norm() - header["one_norm"]) > 1e-9 * max(1.0, header["one_norm"]):
        raise ValueError(f"{source}: one-norm {H.one_norm()!r}, header says {header['one_norm']!r}")
    return H, header


def read_hamilop(path):
    """Read a ``.hamilop`` file: ``(PauliSum, header)``."""
    path = Path(path)
    return parse_hamilop(path.read_text(), str(path))


def to_hamilop(H: PauliSum, header: dict | None = None) -> str:
    """Write a PauliSum in hamilop/0.4. ``format``, ``num_qubits``, ``num_terms`` and
    ``one_norm`` are filled in; other keys of ``header`` are written in the given order.
    Coefficients use Python's shortest round-trip repr, so reading gives identical floats."""
    head = {"format": FORMAT, "num_qubits": H.n_qubits}
    head.update({k: v for k, v in (header or {}).items() if k not in ("format", "num_qubits", "num_terms", "one_norm")})
    head["num_terms"] = len(H)
    head["one_norm"] = repr(float(H.one_norm()))
    lines = []
    for k, v in head.items():
        if v is None:
            v = "none"
        elif isinstance(v, (tuple, list)):
            v = " ".join(repr(float(x)) if isinstance(x, float) else str(x) for x in v)
        lines.append(f"# {k} = {v}")
    lines.append(f"{float(H.constant)!r} [] +")
    for c, ops in H.terms:
        lines.append(f"{float(c)!r} [{' '.join(f'{p}{q}' for q, p in ops)}] +")
    return "\n".join(lines) + "\n"


def write_hamilop(H: PauliSum, path, header: dict | None = None):
    Path(path).write_text(to_hamilop(H, header))


_UNITS = {"spin": "dimensionless", "gauge": "dimensionless",
          "random": "dimensionless", "lattice-fermion": "hopping t = 1", "pi-electron": "ev",
          "ab-initio": "hartree"}


def instance_header(name):
    """hamilop header for a catalogue instance. num_up/num_down and mode_order are written
    when the instance's sector is two electron-number groups (spin up, spin down), so the
    file also loads with the pack's own Qiskit loader; otherwise they are ``none``."""
    from .catalogue import CATALOGUE
    inst = CATALOGUE[name]
    if inst.collection == "ppp_pack":
        from . import ppp_pack
        sid, _, var = name.split(".", 1)[1].rpartition("_")
        return dict(ppp_pack.load(sid, var)[1])
    H = inst.hamiltonian()
    head = {"writer": "hamzoo", "model": name, "description": inst.description,
            "family": inst.family, "units": _UNITS.get(inst.family, "none"), "mapping": "none",
            "num_up": None, "num_down": None, "mode_order": None, "sector_dimension": 2 ** H.n_qubits}
    if inst.family in ("lattice-fermion", "pi-electron", "ab-initio"):
        head["mapping"] = "jordan-wigner"
    if inst.sector is not None:
        groups = inst.sector()
        head["sector_dimension"] = len(inst.sector_basis())
        head["sector"] = "; ".join(f"{cnt} in {{{','.join(map(str, q))}}}" for q, cnt in groups)
        if len(groups) == 2 and head["mapping"] == "jordan-wigner":
            (qa, na), (qb, nb) = groups
            n = H.n_qubits
            if list(qa) == list(range(n // 2)) and list(qb) == list(range(n // 2, n)):
                head["mode_order"] = "spin-block"
            elif list(qa) == list(range(0, n, 2)) and list(qb) == list(range(1, n, 2)):
                head["mode_order"] = "interleaved"
            if head["mode_order"]:
                head["num_up"], head["num_down"] = na, nb
    return head


def export_hamilop(name, path=None):
    """Write catalogue instance ``name`` as hamilop/0.4 (to ``path`` if given); returns the text.
    For ``ppp_pack.*`` instances this returns the file exactly as shipped."""
    from .catalogue import CATALOGUE
    inst = CATALOGUE[name]
    if inst.collection == "ppp_pack":
        from . import ppp_pack
        sid, _, var = name.split(".", 1)[1].rpartition("_")
        text = (ppp_pack.PACK_DIR / ppp_pack.row(sid, var)["file"]).read_text()
    else:
        text = to_hamilop(inst.hamiltonian(), instance_header(name))
    if path is not None:
        Path(path).write_text(text)
    return text
