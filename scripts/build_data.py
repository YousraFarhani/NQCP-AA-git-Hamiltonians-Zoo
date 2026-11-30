"""Build data/catalogue.json, one JSON file per Hamiltonian, and the paper's figures and tables.

    python scripts/build_data.py            (after scripts/verify_all.py)
"""
import json, math, os, sys
sys.path.insert(0, "src")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from hamzoo.catalogue import CATALOGUE
from hamzoo.properties import structure, spectrum_summary, trotter_errors

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAMILIES = ["ab-initio", "pi-electron", "lattice-fermion", "spin", "gauge", "random"]   # electronic structure first
LABEL = {"ab-initio": "ab initio molecules", "pi-electron": "$\\pi$-electron (PPP)", "lattice-fermion": "lattice fermions",
         "spin": "spin models", "gauge": "lattice gauge", "random": "random / SYK"}
# colours and markers stay attached to their family
COLOR = {"spin": "#2a78d6", "lattice-fermion": "#1baf7a", "pi-electron": "#eda100", "ab-initio": "#e87ba4",
         "gauge": "#008300", "random": "#6250d6"}
MARKER = {"spin": "o", "lattice-fermion": "D", "pi-electron": "^", "ab-initio": "v", "gauge": "P", "random": "X"}
BIBKEYS = {}

def check_label(name, inst):
    fam = inst.family
    if inst.collection == "ppp_pack":
        if name.endswith("_bliss"): return "exact", "BLISS identity; PySCF FCI"
        if name.endswith("_huckel"): return "independent", "block spectra; PySCF FCI"
        return "independent", "FCIDUMP rebuild; parameters; PySCF FCI"
    if name.startswith("ising_chain"): return "exact", "free fermions (Majorana)"
    if name.startswith("ising_square"): return "consistency", "classical / paramagnetic limits"
    if name.startswith("xy_chain"): return "exact", "free fermions"
    if name.startswith("heisenberg_ring"): return "exact", "Bethe ansatz"
    if name.startswith("heisenberg_square"): return "literature", "ED value, Schulz et al."
    if name.startswith("xxz"): return "exact", "Bethe ansatz limit + bounds"
    if name.startswith("majumdar"): return "exact", "dimer ground state"
    if name.startswith("toric"): return "exact", "stabilizer ground energy"
    if name == "hubbard_dimer": return "exact", "closed form"
    if name.startswith("hubbard"): return "independent", "OpenFermion; $U=0$ limit"
    if name.startswith("ssh"): return "exact", "free fermions"
    if name == "ppp_ethylene": return "independent", "PPPToolbox export; Hückel"
    if name == "ppp_benzene": return "exact", "Hückel $6\\alpha+8\\beta$; OpenFermion"
    if name.startswith("ppp"): return "independent", "OpenFermion; Hückel limit"
    if fam == "ab-initio": return "independent", "PySCF FCI and HF"
    if fam == "gauge": return "independent", "Gauss-law diagonal; $J=0$ limit"
    if name.startswith("syk"): return "independent", "dense Majorana matrices"
    return "consistency", "Hermiticity"

def tex_name(name):
    return name.replace("_", "\\_")

def main():
    with open(os.path.join(ROOT, "data", "verification.json")) as fh:
        ver = json.load(fh)
    rows = []
    os.makedirs(os.path.join(ROOT, "data", "hamiltonians"), exist_ok=True)
    for name, inst in CATALOGUE.items():
        H = inst.hamiltonian()
        s = structure(H)
        spec = spectrum_summary(H, max_qubits=16)
        trot = trotter_errors(H, math.pi / H.one_norm(), max_qubits=10)
        level, short = check_label(name, inst)
        v = ver[name]
        devs = [c["error"] for c in v["checks"] if c["error"] is not None]
        row = dict(name=name, family=inst.family, collection=inst.collection, description=inst.description, references=inst.refs,
                   tags=inst.tags, structure=s, spectrum=spec, trotter=trot, check_level=level,
                   check_summary=short, verified=v["passed"], max_deviation=max(devs) if devs else None,
                   checks=v["checks"])
        rows.append(row)
        with open(os.path.join(ROOT, "data", "hamiltonians", f"{name}.json"), "w") as fh:
            json.dump(dict(name=name, family=inst.family, collection=inst.collection, description=inst.description,
                           references=inst.refs, n_qubits=H.n_qubits, constant=H.constant,
                           terms=[[c, " ".join(f"{p}{q}" for q, p in o)] for c, o in H.terms],
                           structure=s, spectrum=spec, checks=v["checks"]), fh, indent=1)
        print(f"{name:<26} groups {s['commuting_groups']:>4}  W {s['commutator_weight']:10.3g}", flush=True)
    with open(os.path.join(ROOT, "data", "catalogue.json"), "w") as fh:
        json.dump(rows, fh, indent=1)
    core = [r for r in rows if r["collection"] == "core"]     # the paper's statistics use the 42 core instances
    write_tables(core)
    write_pack_table([r for r in rows if r["collection"] == "ppp_pack"])
    write_figures(core)


PACK_SHORT = {"chain2": "ethylene", "chain4": "butadiene", "chain6": "hexatriene", "chain8": "octatetraene",
              "chain10": "decapentaene", "ring4": "cyclobutadiene", "ring6": "benzene", "ring8": "[8]annulene",
              "ring10": "[10]annulene", "chain4_hubbard": "butadiene, Hubbard", "ring4_hubbard": "cyclobutadiene, Hubbard",
              "chain10_hubbard": "decapentaene, Hubbard", "ring10_hubbard": "[10]annulene, Hubbard",
              "tmm": "TMM, $D_{3h}$", "tmm_1a1": "TMM, $^1A_1$ geometry", "tmm_1b1": "TMM, $^1B_1$ geometry",
              "m_xylylene": "$m$-xylylene", "naphthalene": "naphthalene", "azulene": "azulene"}

def write_pack_table(rows):
    """PPP Pauli pack: one row per system, site and BLISS values side by side."""
    from hamzoo import ppp_pack
    by = {r["name"]: r for r in rows}
    head = ("File & Molecule & $n$ & $L$ & $|c|$ & $G$ & $\\lambda$ (eV) & $E_0$ (eV) & Ground state \\\\")
    out = ["\\begin{table}[H]", "\\centering", "\\small",
           "\\caption{The PPP Pauli pack. Pairs give site / BLISS values; $L$: Pauli terms; $|c|$: distinct coefficient "
           "magnitudes (tolerance $10^{-10}$~eV); $G$: commuting groups (equal for both variants); $\\lambda$: Pauli 1-norm; "
           "$E_0$: lowest energy of the $(N/2, N/2)$ sector. Benzene (ring6) also has a H\\\"uckel-basis file with "
           "406 terms and 20 groups.}",
           "\\label{tab:ppppack}", "\\begin{tabular}{@{}l l r r r r r r l@{}}", "\\toprule", head, "\\midrule"]
    fam = None
    for sid in ppp_pack.systems():
        r = ppp_pack.row(sid)
        if r["family"] != fam:
            if fam is not None:
                out.append("\\addlinespace[2pt]")
            fam = r["family"]
        s_, b_ = by[f"ppp_pack.{sid}_site"]["structure"], by[f"ppp_pack.{sid}_bliss"]["structure"]
        rb = ppp_pack.row(sid, "bliss")
        gs = r["ground_spin"].replace("degenerate with a singlet", "+ singlet")
        out.append(f"\\texttt{{{tex_name(sid)}}} & {PACK_SHORT[sid]} & {r['qubits']} & {s_['n_terms']}/{b_['n_terms']} & "
                   f"{r['distinct_abs_coeff']}/{rb['distinct_abs_coeff']} & {s_['commuting_groups']} & "
                   f"{s_['one_norm']:.1f}/{b_['one_norm']:.1f} & {r['E0_eV']:.4f} & {gs} \\\\")
    out += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    open(os.path.join(ROOT, "paper", "tables", "ppp_pack.tex"), "w").write("\n".join(out))


# ------------------------------------------------------------------ tables
LEVEL_ABBR = {"exact": "E", "independent": "I", "literature": "L", "consistency": "C"}

def sci(x):
    """Compact LaTeX scientific notation for deviations and large numbers."""
    if x is None:
        return "--"
    if x == 0:
        return "$0$"
    m, e = f"{x:.0e}".split("e")
    return f"$10^{{{int(e)}}}$" if m == "1" else f"${m}{{\\times}}10^{{{int(e)}}}$"

def num(x):
    return f"{x:.3g}" if x < 1e3 else f"{x:.0f}"


def write_tables(rows):
    head = ("Instance & $n$ & $L$ & $\\lambda$ & diag. & $|c|$ & $G$ & QWC & $W$ & $\\lambda/\\|H\\|$ & Lvl & Dev. \\\\")
    out = ["\\begin{longtable}{@{}l r r r r r r r r r c r@{}}",
           f"\\caption{{The {len(rows)} core instances. $n$: qubits; $L$: Pauli terms (identity excluded); $\\lambda$: Pauli 1-norm; "
           "diag.: fraction of $Z$-only terms; $|c|$: distinct coefficient magnitudes; $G$ and QWC: commuting and "
           "qubit-wise commuting groups; $W$: commutator weight (Eq.~\\eqref{eq:W}); $\\lambda/\\|H\\|$: 1-norm over the "
           "spectral norm of the traceless part ($n\\le16$); Lvl: strongest validation level (E exact, I independent, "
           "L literature, C consistency); Dev.: largest deviation over all checks.}",
           "\\label{tab:catalogue}\\\\", "\\toprule", head, "\\midrule", "\\endfirsthead",
           "\\toprule", head, "\\midrule", "\\endhead", "\\bottomrule", "\\endfoot"]
    fam = None
    for r in rows:
        if r["family"] != fam:
            fam = r["family"]
            out.append(f"\\multicolumn{{12}}{{@{{}}l}}{{\\emph{{{LABEL[fam]}}}}} \\\\")
        st, sp = r["structure"], r["spectrum"]
        ratio = f"{sp['lambda_over_norm']:.2f}" if sp and sp.get("lambda_over_norm") else "--"
        out.append(f"\\quad {tex_name(r['name'])} & {st['n_qubits']} & {st['n_terms']} & {num(st['one_norm'])} & "
                   f"{st['diagonal_fraction']:.2f} & {st['distinct_coefficients']} & {st['commuting_groups']} & "
                   f"{st['qwc_groups']} & {num(st['commutator_weight'])} & {ratio} & {LEVEL_ABBR[r['check_level']]} & "
                   f"{sci(r['max_deviation'])} \\\\")
    out += ["\\end{longtable}"]
    open(os.path.join(ROOT, "paper", "tables", "catalogue.tex"), "w").write("\n".join(out))

    # summary by family
    fams = {}
    for r in rows:
        f = fams.setdefault(r["family"], dict(n=0, qmin=99, qmax=0, levels=set(), dev=0.0))
        f["n"] += 1; f["qmin"] = min(f["qmin"], r["structure"]["n_qubits"]); f["qmax"] = max(f["qmax"], r["structure"]["n_qubits"])
        f["levels"].add(r["check_level"]); f["dev"] = max(f["dev"], r["max_deviation"] or 0.0)
    out = ["\\begin{tabular}{@{}l r r l@{}}", "\\toprule", "Family & Instances & Qubits & Validation levels \\\\", "\\midrule"]
    for k in FAMILIES:
        f = fams[k]
        q = f"{f['qmin']}" if f["qmin"] == f["qmax"] else f"{f['qmin']}--{f['qmax']}"
        out.append(f"{LABEL[k]} & {f['n']} & {q} & {', '.join(sorted(f['levels']))} \\\\")
    nchk = sum(len(r["checks"]) for r in rows)
    with open(os.path.join(ROOT, "data", "verification.json")) as fh:
        PACK_CHECKS = sum(len(v["checks"]) for v in json.load(fh).values() if v.get("collection") == "ppp_pack")
    out += ["\\midrule", f"core total & {len(rows)} & 4--20 & {nchk} checks, all pass \\\\",
            f"PPP Pauli pack (Sec.~\\ref{{sec:pack}}) & 39 & 4--20 & exact, independent; {PACK_CHECKS} checks, all pass \\\\",
            "\\bottomrule", "\\end{tabular}"]
    open(os.path.join(ROOT, "paper", "tables", "families.tex"), "w").write("\n".join(out))

# ------------------------------------------------------------------ figures
def style():
    plt.rcParams.update({"font.size": 8.5, "axes.labelsize": 8.5, "legend.fontsize": 7, "axes.titlesize": 9,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#8c8b85",
                         "axes.grid": True, "grid.color": "#e6e5df", "grid.linewidth": 0.5,
                         "lines.linewidth": 1.4, "pdf.fonttype": 42, "font.family": "serif"})

def legend_handles():
    return [plt.Line2D([], [], ls="", marker=MARKER[f], color=COLOR[f], markersize=5, label=LABEL[f]) for f in FAMILIES]

def write_figures(rows):
    style()
    figdir = os.path.join(ROOT, "paper", "figures")
    # Fig. 1: size and structure map
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.9))
    for r in rows:
        s, f = r["structure"], r["family"]
        ax[0].scatter(s["n_qubits"], s["n_terms"], marker=MARKER[f], color=COLOR[f], s=22, edgecolor="white", linewidth=0.4, zorder=3)
        ax[1].scatter(s["distinct_coefficients"] / s["n_terms"], s["diagonal_fraction"], marker=MARKER[f], color=COLOR[f],
                      s=10 + 4 * min(s["commuting_groups"], 40), edgecolor="white", linewidth=0.4, zorder=3, alpha=0.9)
    n = np.linspace(4, 20, 50)
    for p, lab in ((1, "$n$"), (2, "$n^2$"), (4, "$n^4/40$")):
        ax[0].plot(n, (n**p) / (40 if p == 4 else 1), color="#8c8b85", lw=0.8, ls=":", zorder=1)
        ax[0].text(20.4, (20**p) / (40 if p == 4 else 1), lab, fontsize=7, color="#52514e", va="center")
    ax[0].set_yscale("log"); ax[0].set_xlabel("qubits $n$"); ax[0].set_ylabel("Pauli terms $L$")
    ax[0].set_title("(a) size", loc="left"); ax[0].set_xlim(2.5, 23)
    ax[1].set_xscale("log"); ax[1].set_xlabel("distinct $|c|$ / $L$ (coefficient diversity)")
    ax[1].set_ylabel("diagonal fraction"); ax[1].set_title("(b) structure (area $\\propto$ groups)", loc="left")
    fig.legend(handles=legend_handles(), loc="lower center", ncol=7, frameon=False, bbox_to_anchor=(0.5, -0.02),
               handletextpad=0.2, columnspacing=0.9)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(os.path.join(figdir, "zoo_map.pdf"), bbox_inches="tight"); plt.close(fig)

    # Fig. 2: grouping
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.7))
    for r in rows:
        s, f = r["structure"], r["family"]
        ax[0].scatter(s["n_terms"], s["commuting_groups"], marker=MARKER[f], color=COLOR[f], s=22, edgecolor="white", linewidth=0.4, zorder=3)
        ax[0].scatter(s["n_terms"], s["qwc_groups"], marker=MARKER[f], facecolor="none", edgecolor=COLOR[f], s=22, linewidth=0.8, zorder=2)
        ax[1].scatter(s["one_norm"] ** 2, s["commutator_weight"], marker=MARKER[f], color=COLOR[f], s=22, edgecolor="white", linewidth=0.4, zorder=3)
    L = np.logspace(0.8, 4, 20)
    ax[0].plot(L, L, color="#8c8b85", ls=":", lw=0.8); ax[0].text(3e3, 5e3, "$G=L$", fontsize=7, color="#52514e")
    ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlabel("Pauli terms $L$"); ax[0].set_ylabel("groups")
    ax[0].set_title("(a) commuting (filled) and QWC (open) groups", loc="left")
    lam2 = np.logspace(0, 8, 20)
    ax[1].plot(lam2, lam2, color="#8c8b85", ls=":", lw=0.8); ax[1].text(2e5, 6e5, "$W=\\lambda^2$", fontsize=7, color="#52514e")
    ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].set_xlabel("$\\lambda^2$"); ax[1].set_ylabel("commutator weight $W$")
    ax[1].set_title("(b) non-commutativity versus 1-norm", loc="left")
    fig.legend(handles=legend_handles(), loc="lower center", ncol=7, frameon=False, bbox_to_anchor=(0.5, -0.02),
               handletextpad=0.2, columnspacing=0.9)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(os.path.join(figdir, "groups.pdf"), bbox_inches="tight"); plt.close(fig)

    # Fig. 3: Trotter errors (one representative per family)
    reps = ["ising_chain_8", "heisenberg_ring_8", "hubbard_square_2x2", "ppp_butadiene", "mol_H4", "schwinger_8", "syk_16"]
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True)
    byname = {r["name"]: r for r in rows}
    for nm in reps:
        r = byname[nm]; tr = r["trotter"]; f = r["family"]
        if not tr: continue
        rr = np.array(tr["r"])
        for k, key in ((0, "first_order"), (1, "second_order")):
            y = np.array(tr[key]); y = np.where(y < 1e-15, np.nan, y)
            ax[k].plot(rr, y, marker=MARKER[f], color=COLOR[f], ms=3.5, label=nm.replace("_", " "),
                       ls="--" if nm.startswith("ising") else "-")
    for k, p in ((0, 1), (1, 2)):
        ax[k].plot([1, 32], [1e-1, 1e-1 / 32**p], color="#8c8b85", ls=":", lw=0.8)
        ax[k].text(5, 1e-1 / 5**p * 1.8, f"$\\propto r^{{-{p}}}$", fontsize=7, color="#52514e")
        ax[k].set_xscale("log", base=2); ax[k].set_yscale("log"); ax[k].set_xlabel("Trotter steps $r$")
    ax[0].set_ylabel("$\\|U_r - e^{-iHt}\\|$, $t=\\pi/\\lambda$")
    ax[0].set_title("(a) first order", loc="left"); ax[1].set_title("(b) second order (symmetric)", loc="left")
    ax[0].legend(frameon=False, fontsize=6.5, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "trotter.pdf"), bbox_inches="tight"); plt.close(fig)

    # Fig. 4: one-norm versus spectral norm
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for r in rows:
        sp = r["spectrum"]
        if not sp or not sp.get("lambda_over_norm"): continue
        f = r["family"]
        ax.scatter(r["structure"]["n_qubits"], sp["lambda_over_norm"], marker=MARKER[f], color=COLOR[f], s=22,
                   edgecolor="white", linewidth=0.4, zorder=3)
    ax.axhline(1, color="#8c8b85", ls=":", lw=0.8)
    ax.set_yscale("log"); ax.set_xlabel("qubits $n$"); ax.set_ylabel("$\\lambda / \\|H - \\mathrm{tr}(H)/2^n\\|$")
    ax.legend(handles=legend_handles(), frameon=False, fontsize=6, loc="upper left", ncol=1)
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "norms.pdf"), bbox_inches="tight"); plt.close(fig)

if __name__ == "__main__":
    if "--figures-only" in sys.argv:            # reuse data/catalogue.json
        with open(os.path.join(ROOT, "data", "catalogue.json")) as fh:
            rows = json.load(fh)
        core = [r for r in rows if r.get("collection", "core") == "core"]
        write_tables(core); write_figures(core)
        write_pack_table([r for r in rows if r.get("collection") == "ppp_pack"])
    else:
        main()
