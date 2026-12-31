# How well FUKA's solution satisfies the constraints by itself: the floor of what the start's
# constraints can converge to. No mesh of ours: `ℋ − 16πρ` and `ℳ_i − 8πS_i` at random points
# of each region, from eighth-order differences of the evaluated solution at a spacing `δ`
# far below any mesh's; where two `δ` agree, the number is the solution's.
#
#     ENTROPYEOS_TABLE_DIR=… julia --project=bns bns/fuka_truncation.jl info=….info [n=150] [δ=0.05,0.1]
#
# The slice is conformally flat and maximal, `γ_ij = ψ⁴δ_ij` and `K = 0`, so
# `ℋ = −8ψ⁻⁵∇²ψ − K_ijK^ij` and `ℳ_i = ψ⁻⁶ ∂_j(ψ² K_ij)`. The matter is FUKA's own
# `(ρ, ε, p)`, and beside it the table's cold state at the same `ρ`, which is what the start
# evolves: the difference is the EOS's, not the solution's.

include(joinpath(@__DIR__, "start.jl"))
using Random

const D1W = (4 / 5, -1 / 5, 4 / 105, -1 / 280)        # ± at 1 … 4
const D2W = (8 / 5, -1 / 5, 8 / 315, -1 / 560)        # and −205/72 at 0

function solution_constraints(evaluate, X, δ, eos, thermo)
    off = [(0, 0, 0); [ntuple(e -> e == d ? s * k : 0, 3) for d in 1:3 for k in 1:4 for s in (1, -1)]]
    at(d, k, s) = 1 + 8(d - 1) + 2(k - 1) + (s == 1 ? 1 : 2)
    P = [x .+ δ .* o for x in X for o in off]
    s = evaluate(getindex.(P, 1), getindex.(P, 2), getindex.(P, 3))
    nK = ((:kxx, :kxy, :kxz), (:kxy, :kyy, :kyz), (:kxz, :kyz, :kzz))
    return map(eachindex(X)) do q
        I = (q - 1) * length(off) .+ eachindex(off)
        ψ = s.gxx[I] .^ (1 / 4)
        lap = sum(sum(D2W[k] * (ψ[at(d, k, 1)] + ψ[at(d, k, -1)]) for k in 1:4) -
                  205 / 72 * ψ[1] for d in 1:3) / δ^2
        i = I[1]
        KK = sum(getfield(s, nK[a][b])[i]^2 for a in 1:3, b in 1:3) / ψ[1]^8
        div = [sum(sum(D1W[k] * (ψ[at(d, k, 1)]^2 * getfield(s, nK[a][d])[I[at(d, k, 1)]] -
                                 ψ[at(d, k, -1)]^2 * getfield(s, nK[a][d])[I[at(d, k, -1)]])
                       for k in 1:4) for d in 1:3) / δ for a in 1:3] ./ ψ[1]^6
        v = [s.velx[i], s.vely[i], s.velz[i]]
        matter(ρ, ρh, p) = begin
            ρ > 0 || return 0.0, zeros(3)
            W² = 1 / (1 - ψ[1]^4 * sum(abs2, v))
            ρh * W² - p, ρh * W² * ψ[1]^4 * v
        end
        ρ = s.rho[i]
        e, S = matter(ρ, ρ * (1 + s.eps[i]) + s.press[i], s.press[i])
        th = ρ > 1e-12 ? E.evaluate(eos, ρ, thermo(ρ)..., NaN) : (; h=1.0, p=0.0)
        et, St = matter(ρ, ρ * th.h, th.p)
        ℋ = -8 * lap / ψ[1]^5 - KK
        (; ham=ℋ - 16π * e, mom=norm(div - 8π * S), ham_table=ℋ - 16π * et,
         mom_table=norm(div - 8π * St), scale=16π * e)
    end
end

function truncation_main(args)
    kw = Dict{String,String}(split(a, '='; limit=2) for a in args)
    info = abspath(expanduser(kw["info"]))
    n = parse(Int, get(kw, "n", "150"))
    δs = parse.(Float64, split(get(kw, "δ", "0.05,0.1"), ','))
    table, facts = dd2(), solution_facts(info)
    g = star_regions(facts, MESHES["smoke"])
    ev(x, y, z) = FUKA.read_solution(FUKA.BNS, info, x, y, z)
    rng = Xoshiro(1)
    pick(k, L) = begin
        X = NTuple{3,Float64}[]
        while length(X) < n
            x = ntuple(d -> (2rand(rng) - 1) * L[d], 3)
            region(g, x) === k && push!(X, x)
        end
        X
    end
    for (k, L) in ((:stars, (24, 8, 8)), (:surface, (26, 10, 10)), (:between, (8, 8, 8)),
                   (:cube, (54, 54, 54)), (:shells, (190, 190, 190)), (:blend, (350, 350, 350)))
        X = pick(k, L)
        for δ in δs
            c = solution_constraints(ev, X, δ, table.eos, table.thermo)
            f(name) = (a = abs.(getfield.(c, name)); (sqrt(sum(abs2, a) / n), maximum(a)))
            @printf("%-8s δ = %-5g rms, max: H %.2e %.2e  M_i %.2e %.2e | table's matter: H %.2e %.2e  M_i %.2e %.2e | 16 pi rho %.1e\n",
                    k, δ, f(:ham)..., f(:mom)..., f(:ham_table)..., f(:mom_table)..., f(:scale)[2])
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    truncation_main(ARGS)
end
