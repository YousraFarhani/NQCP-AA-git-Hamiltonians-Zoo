"""Run every verification in the catalogue and write data/verification.json."""
import json, sys, time
sys.path.insert(0, "src")
from hamzoo.catalogue import CATALOGUE

def main(names=None):
    out, ok_all = {}, True
    for name, inst in CATALOGUE.items():
        if names and name not in names:
            continue
        t0 = time.time()
        checks = inst.verify(inst)
        H = inst.hamiltonian()
        ok = all(c.passed for c in checks)
        ok_all &= ok
        out[name] = dict(family=inst.family, collection=inst.collection, qubits=H.n_qubits, terms=len(H), passed=ok,
                         checks=[dict(level=c.level, method=c.method, reference=c.reference, computed=c.computed,
                                      error=c.error, passed=c.passed) for c in checks])
        worst = max([c.error for c in checks if c.error is not None] or [0.0])
        print(f"{'PASS' if ok else 'FAIL'}  {name:<26} {H.n_qubits:>3} q {len(H):>5} terms  "
              f"max dev {worst:.1e}  {time.time() - t0:5.1f} s", flush=True)
    return out, ok_all

if __name__ == "__main__":
    out, ok = main(sys.argv[1:] or None)
    if len(sys.argv) == 1:
        with open("data/verification.json", "w") as fh:
            json.dump(out, fh, indent=1)
    print("ALL PASSED" if ok else "SOME CHECKS FAILED")
