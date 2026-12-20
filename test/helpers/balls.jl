# The balls of rung P5 (step 29, "Every patch: the ladder" in `CODE.md`): the cases that run
# on TreeMultiPatch's seven-patch ball and on the brick beside it, and what the tests read
# of a run. A helper, not a test file: every test process includes it first (`TEST_HELPERS`
# in `test_groups.jl`), and `device_tests.jl` and `checkpoint_tests.jl` use its blast.
#
# Two balls. The blast's, `SevenPatchBall(1, 3, (2, 1))`: the cube `[−1, 1]³` of `2³` roots,
# `N = 8` a block, so `h = 1/8`, six shells of one radial root out to `|x| = 3`, whose radial
# cells (`1/4` over a face's centre, `0.16` over a corner) are no smaller than the cube's,
# so that the cube binds `Δt`; the brick beside it is `[−2, 2]³` of `4³` roots at the same
# `h`. The stars', `SevenPatchBall(16, 40, (4, 1))`: the cube `[−16, 16]³` of `4³` roots,
# `h = 1` at `N = 8`, the suite's Cowling star's lattice (`tov_star.jl`: `[−16, 16]³` at
# `h = 1`) and the magnetized star's spacing, and shells out to `|x| = 40`. A ball's sphere
# must clear the cube's corner ghosts, `√3 (Lc + G h)` (with `R1 = 32` a ghost of the
# cube's corner, at `|x| = 32.04`, lay in no patch).

using TreeMultiPatch: SevenPatchBall, layout_forest
using StaticArrays: SVector

const BL = TreeGRRMHD
const BL_BLAST_BALL = SevenPatchBall(1.0, 3.0, (2, 1))
const BL_STAR_BALL = SevenPatchBall(16.0, 40.0, (4, 1))
# The coupling's ball (step 30): a cube `[−2, 2]³` smaller than the Cowling star
# (`R̄ = 8.1`), so that the shells hold matter, out to `|x| = 12`, two radial roots.
const BL_SMALL_CUBE_BALL = SevenPatchBall(2.0, 12.0, (2, 2))

# A case's callbacks moved to `c` at `λ` times the size, `f((x − c)/λ, t/λ)`: the same
# solution `λ` times as large about `c`, for a case whose potential is static.
struct BLScaled{F,T}
    f::F
    c::SVector{3,T}
    λ::T
end
@inline (s::BLScaled{F,T})(x::SVector{3,T}, t) where {F,T} = s.f((x - s.c) / s.λ, t / s.λ)

"""
The spherical explosion (`cylindrical_explosion_case(Val(3); spherical = true)`,
Komissarov's weak-field case: `p = 1`, `ρ = 10⁻²` inside `r = 0.8`, `ρ = 10⁻⁴`, `p = 3·10⁻⁵`
outside `r = 1`, a uniform `𝔅̄ = (1/10, 0, 0)`) at half its size, centred on the cube, on
`layout` or on the brick `[−L, L]³` of `roots³` roots. Its potential is zero, declared
static, so that the sphere's hook takes the patch (AMR-21).
"""
function bl_blast_case(::Type{T}=Float64; layout=nothing, λ=1 // 2, L=2, roots=4) where {T}
    c = cylindrical_explosion_case(T, Val(3); spherical=true)
    z = zero(SVector{3,T})
    return MHDCase(T, Val(3); fields=BLScaled(c.fields, z, T(λ)),
                   potential=BLScaled(c.potential, z, T(λ)), eos=c.eos, opts=c.opts,
                   proj=c.proj, pol=c.pol, model=c.model, 𝔅̄=c.𝔅̄, periodic=false,
                   static_potential=true, extents=ntuple(_ -> (-T(L), T(L)), 3), roots,
                   layout=layout === nothing ? nothing : SevenPatchBall{T}(layout))
end

"""
`gauge_pulse_case`'s pure gauge pulse in 3D (`Φ̃ = exp(−r²/w²)`, `A = 0`, no field, a
uniform gas at rest under `Vacuum`) about the cube's corner `(1, 1, 1)` of `layout`, where
the cube and three shells meet; its potential is static at the sphere, which it never
reaches.
"""
function bl_gauge_pulse_case(; layout=BL_BLAST_BALL, w=3 // 10)
    c = gauge_pulse_case(Float64; w)
    ctr = SVector(1.0, 1.0, 1.0)
    return MHDCase(Float64, Val(3); fields=BLScaled(c.fields, ctr, 1.0),
                   potential=BLScaled(c.potential, ctr, 1.0), eos=c.eos, opts=c.opts,
                   proj=c.proj, pol=c.pol, model=c.model, periodic=false,
                   static_potential=true, extents=ntuple(_ -> (-2.0, 2.0), 3), roots=4,
                   layout)
end

# The owned cells' centres of `p`, physical through the geometry provider, with a callback
# `f(x, b, I)` at each: `I` the cell's index in `statearray`'s block.
function bl_each_cell(f, p::MHDProblem{T,D}) where {T,D}
    o, h = Array(p.origins), Array(p.spacings)
    pa = p.patches === nothing ? nothing : Array(p.patches)
    N = p.f.U.forest.N
    for b in eachindex(o), I in CartesianIndices(ntuple(_ -> N, Val(D)))
        x = BL.point_position(p.geometry, pa, o[b], h[b], Tuple(I), Val(ntuple(_ -> 0, D)), b)
        f(SVector{3,T}(x...), b, I)
    end
    return nothing
end

# The blast's dense shell along the unit direction `d`: the radius and the value of the
# largest `D` among the owned cells within the cone `x̂ · d ≥ 0.98` about it.
function bl_peak(p, u, d)
    a = Array(statearray(u, p.sets, 1))
    best = (0.0, 0.0)
    bl_each_cell(p) do x, b, I
        r = sqrt(sum(abs2, x))
        (r > 0 && sum(x .* d) / r ≥ 0.98) || return
        D = Float64(a[Tuple(I)..., BL.U_D, b])
        D > best[2] && (best = (Float64(r), D))
    end
    return best
end

# The directions the blast is read along: the six axes, through the centres of the cube's
# faces into one shell; six of the twelve diagonals of a pair of axes, through the cube's
# edges, where two shells meet; and the eight diagonals of the cube, through its corners,
# where three shells meet the cube.
const BL_AXES = [SVector(ntuple(e -> e == i ? s : 0.0, 3)) for i in 1:3 for s in (1.0, -1.0)]
const BL_EDGES = [SVector(1.0, 1.0, 0.0), SVector(-1.0, 1.0, 0.0), SVector(0.0, 1.0, 1.0),
                  SVector(0.0, -1.0, -1.0), SVector(1.0, 0.0, 1.0), SVector(1.0, 0.0, -1.0)] ./
                 sqrt(2.0)
const BL_CORNERS = [SVector(a, b, c) / sqrt(3.0) for a in (1.0, -1.0) for b in (1.0, -1.0)
                    for c in (1.0, -1.0)]

# The largest `|S|/(τ + D)` over the owned cells of the shells and of the cube: a speed, in
# the units of the state, which a state at rest has zero.
function bl_speeds(p, u)
    a = Array(statearray(u, p.sets, 1))
    pa = Array(p.patches)
    shells, cube = 0.0, 0.0
    bl_each_cell(p) do x, b, I
        c = Tuple(I)
        S = sqrt(sum(k -> a[c..., BL.U_S + k, b]^2, 0:2))
        v = S / (a[c..., BL.U_TAU, b] + a[c..., BL.U_D, b])
        pa[b] == 1 ? (cube = max(cube, v)) : (shells = max(shells, v))
    end
    return (; shells, cube)
end

# The magnetized star on the stars' ball, the suite's at `h = 1` (`magnetized_tov_tests.jl`:
# `σ₀ = 10⁶`, `μ_max = 10`), in the box `[−16, 16]³` whose lattice is the cube's.
bl_magnetized_star() =
    computed_once(() -> magnetized_tov_case(Float64; σ₀=1e6, μ_max=10, L=16, roots=4),
                  :bl_magnetized_star)

# The largest `|𝔅^d|` over the owned faces, after `max_div_B` (or anything that computed
# `𝔅` from the state) left it in `p.f.B`.
function bl_max_field(p::MHDProblem{T,D}) where {T,D}
    m = zero(T)
    for d in 1:3
        fd = p.f.B[d]
        N = fd.forest.N
        w = Array(fd.work)
        m = max(m, maximum(abs, view(w, ntuple(e -> fd.G[e] .+ (1:(N + (e == d))), D)...,
                                     :, :)))
    end
    return m
end
