"""hamzoo: a verified, structure-annotated collection of benchmark qubit Hamiltonians.

    >>> import hamzoo
    >>> H = hamzoo.get("ppp_benzene")           # PauliSum
    >>> H.n_qubits, len(H), H.one_norm()
    >>> hamzoo.names("ab-initio")               # instances of one family
    >>> hamzoo.verify("heisenberg_ring_12")     # run its independent checks
    >>> hamzoo.structure(H)                     # structural profile
    >>> hamzoo.audit(text, hamzoo.fermion_charges(n))  # symmetry audit of any external operator
"""
from .pauli import PauliSum, ground_energy, sector_basis
from .catalogue import CATALOGUE, get, names, collections
from .hamilop import read_hamilop, write_hamilop, to_hamilop, export_hamilop
from . import ppp_pack
from .properties import structure, spectrum_summary, trotter_errors, trotter_energy_errors, commuting_groups
from .audit import audit, fermion_charges, parse_openfermion, load_hamlib

__version__ = "0.3.0"

FAMILIES = ("ab-initio", "pi-electron", "lattice-fermion", "spin", "gauge", "random")   # electronic structure first


def info(name):
    """Metadata of one instance (family, description, references, tags)."""
    inst = CATALOGUE[name]
    return dict(name=name, family=inst.family, collection=inst.collection, description=inst.description,
                references=inst.refs, tags=inst.tags)


def verify(name):
    """Run the independent checks of one instance; returns a list of Check records."""
    inst = CATALOGUE[name]
    return inst.verify(inst)


__all__ = ["PauliSum", "ground_energy", "sector_basis", "CATALOGUE", "get", "names", "info", "verify",
           "structure", "spectrum_summary", "trotter_errors", "trotter_energy_errors", "commuting_groups",
           "audit", "fermion_charges", "parse_openfermion", "load_hamlib", "FAMILIES",
           "collections", "read_hamilop", "write_hamilop", "to_hamilop", "export_hamilop", "ppp_pack"]
