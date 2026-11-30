"""Eigenphase (QPE) Trotter errors for every instance with n <= 10 qubits.

Writes data/trotter_energy.json. For each instance and term ordering: ground-state energy
errors of first- and second-order per-term product formulas at tau = lambda dt in TAUS,
fitted coefficients eps ~ alpha dt^2, and the first-order operator error rate."""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hamzoo.catalogue import CATALOGUE                              # noqa: E402
from hamzoo.properties import trotter_energy_errors, loglog_slope   # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main():
    out = {}
    for name, inst in CATALOGUE.items():
        if inst.collection != "core":
            continue
        H = inst.hamiltonian()
        if H.n_qubits > 10:
            continue
        t0 = time.time()
        basis = inst.sector_basis() if inst.sector else None
        r = trotter_energy_errors(H, basis=basis)
        lam, taus = r["one_norm"], np.array(r["taus"])
        dts = taus / lam
        for row in r["orderings"].values():
            for k in ("first", "second"):
                e = np.array(row[k])
                row[f"slope_{k}"] = loglog_slope(taus, e)
                # alpha from the smallest step (asymptotic regime): eps = alpha dt^2
                row[f"alpha_{k}"] = float(e[-1] / dts[-1] ** 2)
            if "operator_rate_first" in row:
                row["beta_first"] = float(row["operator_rate_first"][-1] / dts[-1])
        r["family"] = inst.family
        r["n_terms"] = len(H)
        out[name] = r
        print(f"{name:24s} n={H.n_qubits:2d} L={len(H):4d} {time.time() - t0:6.1f}s", flush=True)
    (ROOT / "data" / "trotter_energy.json").write_text(json.dumps(out, indent=1))


SHORT = {"ising_chain_8": "Ising 8", "ising_square_3x3": "Ising 3x3", "xy_chain_10": "XY 10",
         "heisenberg_ring_8": "Heis. 8", "xxz_ring_10": "XXZ 10", "majumdar_ghosh_ring_10": "MG 10",
         "hubbard_dimer": "Hub. dimer", "hubbard_square_2x2": "Hub. 2x2", "ssh_chain_10": "SSH 10",
         "ppp_ethylene": "ethylene", "ppp_allyl": "allyl", "ppp_butadiene": "butadiene",
         "ppp_cyclobutadiene": "cyclobut.", "mol_HeHp": "HeH+", "mol_H2": "H2", "mol_H4": "H4",
         "schwinger_8": "Schwinger 8", "syk_8": "SYK 8", "syk_12": "SYK 12", "syk_16": "SYK 16"}
DET = ["lexicographic", "diagonal_first", "magnitude", "grouped"]


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker
    sys.path.insert(0, str(ROOT / "scripts"))
    from build_data import style, COLOR, MARKER
    style()
    d = json.loads((ROOT / "data" / "trotter_energy.json").read_text())
    active = {k: r for k, r in d.items() if max(max(o["first"]) for o in r["orderings"].values()) > 1e-10}
    fig = plt.figure(figsize=(7.0, 5.0))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.35], height_ratios=[1, 1])
    ax_a, ax_b, ax_c = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])

    # (a) first-order eigenphase error versus step
    for nm in ["heisenberg_ring_8", "hubbard_square_2x2", "ppp_cyclobutadiene", "mol_H4", "schwinger_8", "syk_16", "syk_12"]:
        r = d[nm]; f = r["family"]; t = np.array(r["taus"])
        y = np.array(r["orderings"]["grouped"]["first"]) / r["one_norm"]
        ax_a.plot(t, y, marker=MARKER[f], color=COLOR[f], ms=3.5, ls="--" if r["ground_degeneracy"] > 1 else "-",
                  label=SHORT[nm] + (" (degenerate)" if r["ground_degeneracy"] > 1 else ""))
    t = np.array([0.125, 0.5])                   # slope triangle in the empty lower-right corner
    for p in (1, 2):
        ax_a.plot(t, 1.5e-9 * (t / t[0]) ** p, color="#52514e", lw=0.8)
        ax_a.text(t[1] * 1.06, 1.5e-9 * 4 ** p, f"$\\tau^{p}$", fontsize=7, color="#52514e", va="center")
    ax_a.set_xscale("log", base=2); ax_a.set_yscale("log"); ax_a.set_xlim(0.05, 0.75); ax_a.set_ylim(8e-10, 3e-1)
    ax_a.set_xlabel("step $\\tau = \\lambda\\,\\delta t$"); ax_a.set_ylabel("$|E_{\\rm PF} - E_0| / \\lambda$")
    ax_a.set_title("(a) first-order eigenphase error", loc="left")
    ax_a.legend(frameon=False, fontsize=6, loc="upper left", handlelength=1.6, ncol=2, columnspacing=0.8)

    # (b) cost of second order relative to first order at equal energy error
    rows = []
    for k, r in active.items():
        if r["ground_degeneracy"] > 1:
            continue
        o, L = r["orderings"], r["n_terms"]
        a1 = min(o[n]["alpha_first"] for n in DET); a2 = min(o[n]["alpha_second"] for n in DET)
        rows.append((2 * (L - 1) / L * np.sqrt(a2 / a1), k))
    rows.sort()
    for i, (c, k) in enumerate(rows):
        f = d[k]["family"]
        ax_b.scatter(i, c, marker=MARKER[f], color=COLOR[f], s=22, edgecolor="white", linewidth=0.4, zorder=3)
    ax_b.axhline(1, color="#8c8b85", ls=":", lw=0.8); ax_b.axhline(2, color="#8c8b85", ls=":", lw=0.8)
    ax_b.text(len(rows) - 0.5, 1.03, "equal cost", fontsize=6.5, color="#52514e", ha="right", va="bottom")
    ax_b.set_xticks(range(len(rows))); ax_b.set_xticklabels([SHORT[k] for _, k in rows], rotation=90, fontsize=6)
    ax_b.set_yscale("log"); ax_b.set_ylim(0.7, 7); ax_b.grid(axis="x", visible=False)
    ax_b.set_yticks([1, 2, 4]); ax_b.set_yticklabels(["1", "2", "4"])
    ax_b.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax_b.set_ylabel("exponentials, 2nd / 1st order")
    ax_b.set_title("(b) cost at equal eigenphase error", loc="left")

    # (c) ordering sensitivity
    keys = [k for k in active if k != "majumdar_ghosh_ring_10"]
    marks = {"lexicographic": ("o", "#eb6834", True), "diagonal_first": ("^", "#52514e", False),
             "magnitude": ("s", "#52514e", False), "grouped": ("D", "#52514e", False)}
    for i, k in enumerate(keys):
        o = d[k]["orderings"]
        rm = np.median([o[n]["alpha_first"] for n in o if n.startswith("random")])
        lo = min(o[n]["alpha_first"] for n in o if n.startswith("random")) / rm
        hi = max(o[n]["alpha_first"] for n in o if n.startswith("random")) / rm
        ax_c.plot([i, i], [lo, hi], color="#c9c8c2", lw=3, solid_capstyle="round", zorder=1)
        for j, n in enumerate(DET):
            m, col, fill = marks[n]
            ax_c.scatter(i + (j - 1.5) * 0.13, o[n]["alpha_first"] / rm, marker=m, s=16, zorder=3,
                         facecolor=col if fill else "white", edgecolor=col, linewidth=0.8)
    ax_c.axhline(1, color="#8c8b85", ls=":", lw=0.8)
    ax_c.set_yscale("log"); ax_c.set_xticks(range(len(keys)))
    ax_c.set_xticklabels([SHORT[k] for k in keys], rotation=90, fontsize=6); ax_c.grid(axis="x", visible=False)
    ax_c.set_ylabel("$\\alpha_1$ / median random")
    ax_c.set_title("(c) first-order error coefficient by term ordering (grey bar: 3 random orderings)", loc="left")
    h = [plt.Line2D([], [], ls="", marker=marks[n][0], markerfacecolor=marks[n][1] if marks[n][2] else "white",
                    markeredgecolor=marks[n][1], markersize=5, label=n.replace("_", "-")) for n in DET]
    ax_c.legend(handles=h, frameon=False, fontsize=6.5, ncol=4, loc="upper left")
    fig.tight_layout()
    fig.savefig(ROOT / "paper" / "figures" / "trotter_energy.pdf", bbox_inches="tight")
    fig.savefig("/tmp/trotter_energy.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    if "--figure-only" not in sys.argv:
        main()
    figure()
