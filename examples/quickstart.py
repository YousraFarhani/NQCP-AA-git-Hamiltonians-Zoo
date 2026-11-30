"""Tour of hamiltonian-zoo: list, inspect, verify and evolve a few Hamiltonians."""
import math
import hamzoo

for family in hamzoo.FAMILIES:
    print(f"{family:16s}", ", ".join(hamzoo.names(family)))

H = hamzoo.get("ppp_butadiene")
print("\nppp_butadiene:", H.n_qubits, "qubits,", len(H), "terms, 1-norm", round(H.one_norm(), 3))
for k, v in hamzoo.structure(H).items():
    print(f"  {k:24s} {v}")

print("\nchecks:")
for c in hamzoo.verify("ppp_butadiene"):
    print(f"  [{c.level}] {c.method}: {'pass' if c.passed else 'FAIL'}")

tr = hamzoo.trotter_errors(H, t=math.pi / H.one_norm())
print("\nsecond-order Trotter error vs steps:", dict(zip(tr["r"], (f"{e:.1e}" for e in tr["second_order"]))))

inst = hamzoo.CATALOGUE["ppp_butadiene"]
ee = hamzoo.trotter_energy_errors(H, basis=inst.sector_basis())
print("\nfirst-order eigenphase error at tau = 1/2 by ordering:",
      {k: f"{v['first'][0]:.1e}" for k, v in ee["orderings"].items()})

print("\naudit:", hamzoo.audit(H.to_openfermion_string(), {"N": range(H.n_qubits)})["charges"])
