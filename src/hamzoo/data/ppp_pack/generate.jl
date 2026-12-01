# Build the PPP Pauli pack: qubit Hamiltonians (Pauli strings with coefficients, eV) for
# Trotter compilation studies, with FCIDUMP files and an index.
#
# Run from this folder:  julia --project=. generate.jl
#
# All models use the Schulten 1976 PPP parameters (U 11.13 eV, alpha -11.16 eV, Ohno
# Coulomb, distance-dependent hopping).  ConjuGate is pinned in Manifest.toml (v0.19.0, f0fdfd0).

using ConjuGate, KrylovKit, LinearAlgebra, SparseArrays, Printf

const P = SCHULTEN_1976.parameters
const ROOT = @__DIR__
const ANGLE_TOL = 1e-10      # eV; coefficients closer than this count as one angle
const DENSE_MAX = 5_000      # sectors up to this size are solved densely
const ENERGY_TOL = 1e-8      # eV; every cross-check must agree to this
const CHAIN_BONDS = (1.35, 1.46)
const RING_BOND = 1.40

struct System
    id::String
    family::String
    name::String
    geometry_source::String
    build::Function          # (num_up, num_down) -> FermionicHamiltonian
    huckel::Bool             # also write the Hückel-basis file
end

function model(g, id)
    return (nu, nd) -> ppp(g, P; name=id, num_up=nu, num_down=nd)
end

# m-xylylene by the rule of Döhnert & Koutecký, J. Am. Chem. Soc. 102, 1789 (1980), entry 20:
# regular hexagon, C–C 1.40 Å, the two CH2 carbons radial at 1.40 Å from ring sites 2 and 6.
function m_xylylene_geometry()
    a = 1.40
    ring = [(a * cosd(90 + 60k), a * sind(90 + 60k)) for k in 0:5]
    pts = vcat(ring, [2 .* ring[2], 2 .* ring[6]])
    coords = [p[i] for p in pts, i in 1:2]
    bonds = [(1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (1, 6), (2, 7), (6, 8)]
    return Geometry(hcat(coords, zeros(8)), bonds, "m_xylylene")
end

# Azulene by the rule of Valentim et al., Phys. Chem. Chem. Phys. 22, 5882 (2020): regular
# pentagon and regular heptagon of side 1.397 Å that share one bond.  Site order as in the
# fused-polygon probe of the ConjuGate paper: the pentagon first, then the heptagon.
function regular_polygon(p, q, n)
    b = norm(q .- p); d = (q .- p) ./ b
    pts = [p, q]
    for k in 1:(n - 2)
        a = 2π * k / n
        push!(pts, pts[end] .+ b .* (cos(a) * d[1] - sin(a) * d[2], sin(a) * d[1] + cos(a) * d[2]))
    end
    return pts
end
function azulene_geometry(b)
    pts = regular_polygon((0.0, 0.0), (b, 0.0), 5)
    seven = regular_polygon((b, 0.0), (0.0, 0.0), 7)
    index7 = Int[]
    for p in seven
        j = findfirst(q -> hypot(q[1] - p[1], q[2] - p[2]) < 1e-9, pts)
        j === nothing && (push!(pts, p); j = length(pts))
        push!(index7, j)
    end
    bonds = Tuple{Int,Int}[]
    for ring in (collect(1:5), index7), k in eachindex(ring)
        i, j = ring[k], ring[mod1(k + 1, length(ring))]
        (min(i, j), max(i, j)) in bonds || push!(bonds, (min(i, j), max(i, j)))
    end
    coords = hcat([p[i] for p in pts, i in 1:2], zeros(length(pts)))
    return Geometry(coords, bonds, "azulene")
end

const CHAIN_NAMES = Dict(
    2 => "ethylene", 4 => "butadiene", 6 => "hexatriene", 8 => "octatetraene", 10 => "decapentaene"
)
const RING_NAMES = Dict(
    4 => "square cyclobutadiene",
    6 => "benzene",
    8 => "planar cyclooctatetraene ([8]annulene)",
    10 => "planar [10]annulene",
)

function systems()
    s = System[]
    for N in 2:2:10
        g = chain(N; bond_length=CHAIN_BONDS)
        src = "ConjuGate chain($N; bond_length=(1.35, 1.46))"
        push!(s, System("chain$N", "A1", CHAIN_NAMES[N], src, model(g, "chain$N"), false))
    end
    for N in 4:2:10
        g = ring(N; bond_length=RING_BOND)
        src = "ConjuGate ring($N; bond_length=1.40)"
        push!(s, System("ring$N", "A2", RING_NAMES[N], src, model(g, "ring$N"), N == 6))
    end
    push!(s, System("m_xylylene", "C", "m-xylylene",
                    "hexagon 1.40 Å + radial CH2 at 1.40 Å (Döhnert & Koutecký 1980, entry 20)",
                    model(m_xylylene_geometry(), "m_xylylene"), false))
    push!(s, System("naphthalene", "D", "naphthalene (idealised)",
                    "ConjuGate acene(2; bond_length=1.40) = geometry of Sony & Shukla 2007 (1.40 Å, 120°)",
                    model(acene(2; bond_length=RING_BOND), "naphthalene"), false))
    push!(s, System("azulene", "D", "azulene (idealised)",
                    "regular pentagon + heptagon, side 1.397 Å (Valentim et al. 2020)",
                    model(azulene_geometry(1.397), "azulene"), false))
    return s
end

# ---------------------------------------------------------------------------------------
# Sector spectrum: lowest and highest eigenvalue of the operator in its own sector.

function start_vector(n)
    v = [sin(1.0 + 0.7k) for k in 1:n]
    return v / norm(v)
end

function lanczos_extreme(H::SparseMatrixCSC, which::Symbol)
    vals, _, info = eigsolve(H, start_vector(size(H, 1)), 1, which;
                             ishermitian=true, tol=1e-12, krylovdim=60, maxiter=500)
    info.converged >= 1 || error("Lanczos did not converge ($which)")
    return vals[1]
end

function sector_extremes(q::QubitHamiltonian; method=:auto)
    H = hamiltonian_matrix(q).H
    n = size(H, 1)
    dense = method == :dense || (method == :auto && n <= DENSE_MAX)
    if dense
        ev = eigvals(Symmetric(Matrix(H)))
        return ev[1], ev[end]
    end
    return lanczos_extreme(H, :SR), lanczos_extreme(H, :LR)
end

ground_energy(q) = sector_extremes(q)[1]

# Spin of the lowest state of the Sz = 0 sector, from the lowest energies of the
# Sz = 0, 1, 2 sectors (even site counts only).
function ground_spin(sys::System, N::Int, e0::Float64)
    isodd(N) && return "n/a"
    h1 = sys.build(N ÷ 2 + 1, N ÷ 2 - 1)
    e1 = ground_energy(qubit_hamiltonian(h1, :site))
    e1 - e0 > ENERGY_TOL && return "singlet"
    abs(e1 - e0) <= ENERGY_TOL || error("$(sys.id): Sz=1 lies below Sz=0")
    spin = "triplet"
    if N >= 4
        h2 = sys.build(N ÷ 2 + 2, N ÷ 2 - 2)
        e2 = ground_energy(qubit_hamiltonian(h2, :site))
        e2 - e0 > ENERGY_TOL || return "quintet or higher"
    end
    # A singlet at the same energy shows as a lowest Sz = 0 level that occurs more often than
    # the lowest Sz = 1 level (checked for sectors small enough for the dense solver).
    q0, q1 = qubit_hamiltonian(sys.build(N ÷ 2, N ÷ 2), :site), qubit_hamiltonian(h1, :site)
    if sector_dimension(q0) <= DENSE_MAX
        count_low(q) = (ev = eigvals(Symmetric(Matrix(hamiltonian_matrix(q).H))); count(<=(ev[1] + ENERGY_TOL), ev))
        count_low(q0) > count_low(q1) && (spin = "triplet, degenerate with a singlet")
    end
    return spin
end

# ---------------------------------------------------------------------------------------
# Structure of one operator.

function distinct_count(values; tol=ANGLE_TOL)
    v = sort(abs.(values))
    isempty(v) && return 0
    return 1 + count(i -> v[i] - v[i - 1] > tol, 2:length(v))
end

function structure(q::QubitHamiltonian)
    t = terms(q)
    identity = sum((c for (p, c) in t if isempty(p)); init=0.0)
    nonid = [(p, c) for (p, c) in t if !isempty(p)]
    diag = count(((p, c),) -> !occursin(r"[XY]", p), nonid)
    return (; terms=length(nonid), diag, offdiag=length(nonid) - diag,
            distinct=distinct_count(last.(nonid)), weight=max_weight(q),
            one_norm=one_norm(q), identity)
end

max_hopping(h) = maximum(abs(h.h1[i, j]) for (i, j) in h.geometry.bonds)

# ---------------------------------------------------------------------------------------

const COLUMNS = [
    "id", "family", "system", "variant", "file", "geometry_source", "sites", "qubits",
    "num_up", "num_down", "sector_dim", "terms_nonidentity", "terms_diagonal",
    "terms_offdiagonal", "distinct_abs_coeff", "max_weight", "one_norm_eV", "identity_eV",
    "max_abs_hopping_eV", "E0_eV", "Emax_eV", "ground_spin", "same_target_full_register",
]

csv(x::AbstractString) = occursin(r"[,\"]", x) ? "\"" * replace(x, "\"" => "\"\"") * "\"" : x
csv(x::Integer) = string(x)
csv(x::Float64) = @sprintf("%.12g", x)

function main()
    rows = Vector{Vector{String}}()
    for sys in systems()
        h = sys.build(nothing, nothing)
        N = size(h.h1, 1)
        q_site = qubit_hamiltonian(h, :site)
        variants = [("site", q_site), ("bliss", shift(q_site))]
        sys.huckel && push!(variants, ("huckel", qubit_hamiltonian(h, :huckel)))

        ref = reference_energies(h)
        e0, emax = sector_extremes(q_site)

        # Cross-checks: the solver against ConjuGate's exact energy, and dense against
        # Lanczos on the sectors where both run.
        if ref.ground_energy !== nothing
            abs(ref.ground_energy - e0) <= ENERGY_TOL ||
                error("$(sys.id): E0 $e0 differs from ConjuGate exact $(ref.ground_energy)")
        end
        if 1_000 <= size(hamiltonian_matrix(q_site).H, 1) <= DENSE_MAX
            l0, lmax = sector_extremes(q_site; method=:lanczos)
            (abs(l0 - e0) <= ENERGY_TOL && abs(lmax - emax) <= ENERGY_TOL) ||
                error("$(sys.id): Lanczos ($l0, $lmax) vs dense ($e0, $emax)")
            @printf("  %-18s Lanczos = dense to %.1e eV\n", sys.id, max(abs(l0 - e0), abs(lmax - emax)))
        end
        spin = ground_spin(sys, N, e0)

        write_fcidump(joinpath(ROOT, "fcidump", "$(sys.id).fcidump"), h, :site)
        for (variant, q) in variants
            # Every variant must have the sector spectrum of the site operator.
            v0, vmax = sector_extremes(q)
            (abs(v0 - e0) <= ENERGY_TOL && abs(vmax - emax) <= ENERGY_TOL) ||
                error("$(sys.id) $variant: sector spectrum ($v0, $vmax) ≠ site ($e0, $emax)")
            file = "hamiltonians/$(sys.id)_$(variant).hamilop"
            write_hamilop(joinpath(ROOT, file), q; reference=ref)
            st = structure(q)
            push!(rows, [
                csv(sys.id), csv(sys.family), csv(sys.name), csv(variant), csv(file),
                csv(sys.geometry_source), csv(N), csv(num_qubits(q)), csv(h.num_up),
                csv(h.num_down), csv(Int(sector_dimension(h))), csv(st.terms), csv(st.diag),
                csv(st.offdiag), csv(st.distinct), csv(st.weight), csv(st.one_norm),
                csv(st.identity), csv(max_hopping(h)), csv(e0), csv(emax), csv(spin),
                csv(variant == "bliss" ? "no" : "yes"),
            ])
            @printf("%-18s %-6s q=%2d terms=%4d (%4d/%3d) distinct=%3d λ=%7.2f E0=%.8f Emax=%.6f %s\n",
                    sys.id, variant, num_qubits(q), st.terms, st.diag, st.offdiag, st.distinct,
                    st.one_norm, e0, emax, spin)
        end
    end
    open(joinpath(ROOT, "index.csv"), "w") do io
        println(io, join(COLUMNS, ","))
        foreach(r -> println(io, join(r, ",")), rows)
    end
    println("wrote ", length(rows), " Hamiltonian files and index.csv")
end

# Run only as a script, so that docs/export_coords.jl can include the system list.
abspath(PROGRAM_FILE) == (@__FILE__) && main()
