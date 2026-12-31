# The constraints of a binary's state region by region, and where its stars are: folds over
# the mesh, on any backend and over any ranks.

using Printf

"""
    Regions(; centres, core, skin, waist, Lc, r₀, r₁, guard)

A partition of the ball, the same at every resolution, so that a norm over a region has a
rate. With `s` the distance to the nearer of `centres`: `:stars` is `s < core`, `:surface`
`core ≤ s < skin`; of the rest of the cube `[−Lc, Lc]³`, `:between` lies between the planes
through the centres normal to the line joining them, within `waist` of it, `:glue` is the
layer within `guard` of the cube's faces, on both sides, and `:cube` what is left; outside
it `:shells` out to `r₀`, `:blend` `r₀ ≤ r ≤ r₁`, and `:beyond` out to the sphere. `isbits`.
"""
struct Regions{T}
    centres::NTuple{2,SVector{3,T}}
    core::T
    skin::T
    waist::T
    Lc::T
    r₀::T
    r₁::T
    guard::T
end
function Regions(::Type{T}=Float64; centres, core, skin, waist, Lc, r₀, r₁, guard) where {T}
    return Regions{T}(Tuple(SVector{3,T}(c) for c in centres), core, skin, waist, Lc, r₀, r₁,
                      guard)
end
"The regions about stars that have moved."
follow(g::Regions{T}, a, b) where {T} =
    Regions{T}((SVector{3,T}(a), SVector{3,T}(b)), g.core, g.skin, g.waist, g.Lc, g.r₀, g.r₁,
               g.guard)

const REGIONS = (:stars, :surface, :between, :cube, :glue, :shells, :blend, :beyond)

# The region of a point, as its place in `REGIONS`.
@inline function region_index(g::Regions, x::SVector{3})
    a, b = g.centres
    norm²(v) = sum(abs2, v)
    s² = min(norm²(x - a), norm²(x - b))
    s² < g.core^2 && return 1
    s² < g.skin^2 && return 2
    r = sqrt(norm²(x))
    m = max(abs(x[1]), abs(x[2]), abs(x[3]))
    if m ≤ g.Lc - g.guard
        l = b - a
        f = sum((x - a) .* l) / norm²(l)
        return 0 < f < 1 && norm²(x - a - f * l) < g.waist^2 ? 3 : 4
    end
    r > g.r₁ && return 8
    r ≥ g.r₀ && return 7
    return m ≤ g.Lc + g.guard ? 5 : 6
end
region(g::Regions{T}, x) where {T} = REGIONS[region_index(g, SVector{3,T}(x))]

# The stars' surfaces lie between 0.96 and 1 `R★` from their centres; within 0.6 `R★` every
# cell of a mesh with `h ≤ 0.6` has its fourth-order average.
star_regions(facts, mesh) =
    Regions(; facts.centres, core=0.6facts.R★, skin=1.2facts.R★, waist=facts.R★,
            Lc=mesh.ball[1], r₀=mesh.blend[1], r₁=mesh.blend[2], guard=mesh.ball[1] / 10)

# A magnitude with the place it is at: the larger of two, a `NaN` before any number.
struct Peak{T}
    value::T
    x::SVector{3,T}
end
@inline larger(a::Peak, b::Peak) =
    isnan(a.value) ? a : isnan(b.value) || b.value > a.value ? b : a

# One region's volume, and the sums of squares and the peaks of three quantities.
struct Norms{T}
    volume::T
    s2::NTuple{3,T}
    peak::NTuple{3,Peak{T}}
end
Norms(::Type{T}) where {T} =
    Norms{T}(zero(T), ntuple(_ -> zero(T), Val(3)),
             ntuple(_ -> Peak{T}(zero(T), zero(SVector{3,T})), Val(3)))
@inline combine_norms(a::Norms{T}, b::Norms{T}) where {T} =
    Norms{T}(a.volume + b.volume, a.s2 .+ b.s2, map(larger, a.peak, b.peak))

# The fold of the constraints over region `k`, from `C_a`, `ℋ` and `ℳ_i` in this order: a
# point weighs `|𝒥| h³`. A region a fold keeps the accumulator small enough for a device.
struct RegionFold{T,L}
    regions::Regions{T}
    layout::L
    k::Int
end
@inline function (f::RegionFold{T})(acc, p) where {T}
    q = Int(p.tag)
    x = SVector{3,T}(TreeAMR.chart_map(f.layout, p.x, q))
    region_index(f.regions, x) == f.k || return acc
    w = T(TreeMultiPatch.volume_element(f.layout, p.x, q)) * p.h^3
    u = p.u
    a = (abs(u[5]), sqrt(u[6]^2 + u[7]^2 + u[8]^2), sqrt(u[1]^2 + u[2]^2 + u[3]^2 + u[4]^2))
    return combine_norms(acc, Norms{T}(w, map(c -> w * c^2, a), map(c -> Peak{T}(c, x), a)))
end

"""
    constraint_report(run, regions; t = 0) -> Dict(region => (; volume, l2, max, at))

`ℋ − 16πρ`, `|ℳ_i − 8πS_i|` and `|C_a|` (Euclidean over their components) of the coupled
state by region, from TreeGH's monitors with this package's matter: the L2 over the
region's coordinate volume, the largest, and where. A vertex weighs as a cell of its block,
one that blocks share once and one on the sphere like any other. On any backend; collective.
"""
function constraint_report(run, regions::Regions; t=0.0)
    (; p, u) = run
    T = eltype(u)
    metric = metric_at(p, u, T(t))
    MHD.update_primitives!(p.mhd, view(u, p.s[2]), T(t); metric)
    m = matter(p)
    ug = view(u, p.s[1])
    GH.gh_constraint!(p.gh, ug, T(t))
    GH.adm_constraint!(p.gh, ug, T(t); matter=m)
    forget_fill!(p)                                  # TreeGH was prepared by another verb
    return region_norms(p.gh.diag, run.case.layout, regions)
end

function region_norms(diag, l, regions::Regions)
    T = eltype(diag.work)
    forest = diag.forest
    g = Regions{T}((map(SVector{3,T}, regions.centres)), regions.core, regions.skin,
                   regions.waist, regions.Lc, regions.r₀, regions.r₁, regions.guard)
    out = Dict{Symbol,Any}()
    for (k, name) in enumerate(REGIONS)
        r = mesh_fold(RegionFold(g, l, k), combine_norms, Norms(T), diag;
                      vars=GH.DIAG_CGH:(GH.DIAG_MOM + 2), primaries=true,
                      tag=key -> Int32(TreeAMR.patch(forest, key)))
        r.volume > 0 || continue
        out[name] = (; r.volume, l2=map(s -> sqrt(s / r.volume), r.s2),
                     max=map(q -> q.value, r.peak), at=map(q -> Tuple(q.x), r.peak))
    end
    return out
end

const CONSTRAINTS = ("H - 16 pi rho", "M_i - 8 pi S_i", "C_a")

function print_report(io, r)
    @printf(io, "%-9s %10s", "region", "volume")
    foreach(n -> @printf(io, "  %14s L2     max", n), CONSTRAINTS)
    println(io)
    for k in REGIONS
        haskey(r, k) || continue
        q = r[k]
        @printf(io, "%-9s %10.3e", k, q.volume)
        foreach(c -> @printf(io, "       %10.3e %9.2e", q.l2[c], q.max[c]), 1:3)
        println(io)
    end
end

"The rates of two reports' norms at spacings of ratio `coarse/fine`."
function print_rates(io, coarse, fine, ratio)
    @printf(io, "%-9s", "rate")
    foreach(n -> @printf(io, "  %14s L2   max", n), CONSTRAINTS)
    println(io)
    for k in REGIONS
        haskey(coarse, k) && haskey(fine, k) || continue
        a, b = coarse[k], fine[k]
        @printf(io, "%-9s", k)
        foreach(c -> @printf(io, "       %10.2f %6.2f", log(a.l2[c] / b.l2[c]) / log(ratio),
                             log(a.max[c] / b.max[c]) / log(ratio)), 1:3)
        println(io)
    end
end

# --- the stars ----------------------------------------------------------------------------

# One star's sums: its rest mass above the cut and the mass times the position; its densest
# cell, with the lapse there.
struct StarSums{T}
    m::T
    mx::SVector{3,T}
    peak::Peak{T}
    α::T
end
StarSums(::Type{T}) where {T} =
    StarSums{T}(zero(T), zero(SVector{3,T}), Peak{T}(zero(T), zero(SVector{3,T})), zero(T))
@inline function join_star(a::StarSums{T}, b::StarSums{T}) where {T}
    q = larger(a.peak, b.peak)
    return StarSums{T}(a.m + b.m, a.mx + b.mx, q, q === a.peak ? a.α : b.α)
end
@inline join_stars(a, b) = map(join_star, a, b)

# The fold over the primitives of the cube's cells denser than `cut`, those on the positive
# side of the plane through the origin normal to `n` the first star's.
struct StarFold{T,L}
    n::SVector{3,T}
    cut::T
    layout::L
end
@inline function (f::StarFold{T})(acc, p) where {T}
    ρ = p.u[MHD.P_RHO]
    (p.tag == 1 && !(ρ ≤ f.cut)) || return acc
    x = SVector{3,T}(TreeAMR.chart_map(f.layout, p.x, 1))
    m = p.u[MHD.P_SQRTG] * ρ * cosh(p.u[MHD.P_W]) * p.h^3 *
        T(TreeMultiPatch.volume_element(f.layout, p.x, 1))
    s = StarSums{T}(m, m * x, Peak{T}(ρ, x), p.u[MHD.P_ALPHA])
    return sum(x .* f.n) ≥ 0 ? (join_star(acc[1], s), acc[2]) : (acc[1], join_star(acc[2], s))
end

"""
    find_stars(run; t = 0, phase = 0, cut = 1e-5) -> (first, second)

The two stars of the state, each `(; m, x, ρ, x_ρ, α)`: the rest mass of its cells denser
than `cut`, their centre of rest mass, and the densest cell's density, place and lapse. The
stars are told apart by the plane through the origin normal to the direction `phase` in the
orbit's plane, where the first is expected; all matter of theirs is in the cube. On any
backend; collective.
"""
function find_stars(run; t=0.0, phase=0.0, cut=1e-5)
    (; p, u, case) = run
    T = eltype(u)
    P = MHD.update_primitives!(p.mhd, view(u, p.s[2]), T(t); metric=metric_at(p, u, T(t)))
    n = SVector{3,T}(cos(phase), sin(phase), 0)
    r = mesh_fold(StarFold(n, T(cut), case.layout), join_stars,
                  (StarSums(T), StarSums(T)), P; vars=1:MHD.NP,
                  tag=key -> Int32(TreeAMR.patch(P.forest, key)))
    return map(s -> (; s.m, x=Tuple(s.mx / s.m), ρ=s.peak.value, x_ρ=Tuple(s.peak.x), s.α), r)
end
