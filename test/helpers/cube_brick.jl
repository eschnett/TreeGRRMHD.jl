# The cube of the seven-patch ball against the brick (step 27, rung P3 of "Every patch: the
# ladder" in `CODE.md`): the case, the two problems and the comparison that step 27 made on
# the CPU and on a device under TreeAMR 0.3.3. A helper, not a test file: every test
# process includes it first (`TEST_HELPERS` in `test_groups.jl`), and `device_tests.jl`
# includes it when it runs by itself.
#
# **Since TreeAMR 0.3.5 `cb_problems()` is refused** at the ball's first edge set, a set
# staggered by axis across a glue that exchanges two axes (AMR-16). Until AMR-16 lands the
# two test files assert that refusal **(proposed)**; step 28 makes the claims again with the
# helpers below, which are kept for it (`PLAN.md`).
#
# The ball is `SevenPatchBall(1, 4, (4, 1))`: the cube `[−1, 1]³` of `n = 4` roots a side
# (patch 1, `affine_map(ball, 1)`, `s₀ = 2Lc/n = 1/2`), six shells of one radial root out
# to the sphere `|x| = 4`, `N = 8` cells a block: 64 blocks in the cube and 96 in the
# shells. The brick is `[−1, 1]³` of `4³` roots with the same leaves. `Lc` and `n` are
# powers of two, so the cube's per-block corners `o + s·lo` and spacings `s·h` are the
# brick's to the bit ("On a forest of patches" in `CODE.md`). Every set is interpolated
# across the ball's glues (`glue = :interpolate`; `:copy` is refused at the patch
# corners), at the default operators' orders ("Across a glue").
#
# **What is claimed, and where.** A block of the cube **whose stencils reach no glue** is
# one whose stored points, its `G` ghost layers included, all lie inside the cube: then
# every ghost it reads is a copy of another cube block's own point, as on the brick, and
# every point it shares with another block is shared with a cube block. On the ball of
# this file that is the cube's 8 inner blocks (of 64): a block `N = 8` cells wide whose
# corner lies at `8` or `16` cells from the cube's low face along every axis, `G = 3`.
# Everywhere else a block reads ghosts interpolated in the shells, or shares a point on a
# glue, whose numbers are not the brick's: the cells' interpolated values, and the
# staggered sets', whose members across a glue that exchanges two axes are taken for the
# same members (TreeAMR 0.3.3 and 0.3.4 build them so, without a word; 0.3.5 refuses them)
# — wrong until AMR-16. Nothing is claimed there.

using TreeMultiPatch: SevenPatchBall, layout_forest
using SpacetimeMetrics: KerrSchild, translate
using StaticArrays: SVector

const CB = TreeGRRMHD
const CB_BALL = SevenPatchBall(1.0, 4.0, (4, 1))
const CB_N = 8

# The case's fields: a smooth state with structure along every axis — density, pressure,
# velocity and electric field varying, `Yₑ = 1/2` — and the magnetic field of the static
# potential below with the background `𝔅̄`, `B = (𝔅̄ + curl A)/√γ` in the case's metric, so
# that the cells' field and the potentials' curl agree. Not a solution of anything: what is
# compared is the arithmetic, the same on the cube and on the brick.
struct CBFields{P,T}
    provider::P
    k::T
    a::T
    s₀::T
    Γ::T
    𝔅̄::SVector{3,T}
end

@inline function (f::CBFields{P,T})(x::SVector{3,T}, t) where {P,T}
    k = f.k
    ρ = 1 + T(1 // 5) * sin(k * (x[1] + 2 * x[2] - x[3]) + T(1 // 3))
    p = 1 + T(1 // 10) * cos(k * (x[1] - x[2] + 2 * x[3]))
    v = T(1 // 5) * SVector(sin(k * x[2]), cos(k * x[3]), sin(k * (x[1] + x[2])))
    s = f.s₀ + log(p / ρ^f.Γ) / (f.Γ - 1)      # the ideal gas's, `K₀ = 1`
    m = CB.point_metric(f.provider, t, x)
    curl = -f.a * k * SVector(cos(k * x[3] + T(7 // 10)), cos(k * x[1] + T(11 // 10)),
                              cos(k * x[2] + T(3 // 10)))
    E = T(1 // 10) * SVector(cos(k * x[1]), sin(k * x[2] + 1), cos(k * x[3] - 1))
    return ρ, v, s, T(1 // 2), E, (f.𝔅̄ + curl) / m.sqrtγ
end

# The static potential `A = a (sin(k y + 3/10), sin(k z + 7/10), sin(k x + 11/10))`, whose
# curl is the field above, and `Φ̃ = sin(k (x − z))/20`.
struct CBPotential{T}
    k::T
    a::T
end

@inline function (q::CBPotential{T})(x::SVector{3,T}, t) where {T}
    k = q.k
    A = q.a * SVector(sin(k * x[2] + T(3 // 10)), sin(k * x[3] + T(7 // 10)),
                      sin(k * x[1] + T(11 // 10)))
    return A, T(1 // 20) * sin(k * (x[1] - x[3]))
end

const CB_GAS = CB.case_gas(Float64, 5 // 3)

# The metric: a spinning Kerr-Schild hole (`M = 1/4`, `a = 0.15`) at `(6, 1, 1/2)`, outside
# the ball, so that the lapse, the shift, a non-diagonal `γ_ij` and their derivatives vary
# over every cell (`M/r` from 0.024 to 0.12 on the ball). On the ball the sphere is an
# outer face, under the case's Dirichlet hooks, its potential static (AMR-21); on the
# brick every face is.
function cb_case(; layout=nothing)
    provider = Analytic(translate(KerrSchild(0.25, 0.15), SVector(0.0, 6.0, 1.0, 0.5)))
    𝔅̄ = SVector(0.3, -0.2, 0.25)
    s₀ = CB.EntropyEOS.polytropic_entropy(CB_GAS, 1.0)
    fields = CBFields(provider, Float64(π), 0.1, s₀, 5 / 3, 𝔅̄)
    return MHDCase(Float64, Val(3); fields, potential=CBPotential(Float64(π), 0.1),
                   eos=CB_GAS, CB.recovery_options(CB_GAS, 1e-9)..., model=Constant(10.0),
                   provider, 𝔅̄, periodic=false, static_potential=true,
                   extents=ntuple(_ -> (-1.0, 1.0), 3), roots=(4, 4, 4), layout)
end

# The brick's problem and the ball's, the same case on each, `:ppm`, on `backend`.
function cb_problems(; backend=CB.CPU())
    case = cb_case()
    fb = Forest{Float64}(case.roots; N=CB_N, periodic=case.periodic, extents=case.extents)
    fl = layout_forest(Float64, CB_BALL; N=CB_N)
    lc = MHDCase(case; layout=CB_BALL)
    pb = MHDProblem(mhd_fields(Float64, fb; backend), case; limiter=:ppm)
    pl = MHDProblem(mhd_fields(Float64, fl; backend, layout=CB_BALL, glue=:interpolate), lc;
                    limiter=:ppm)
    return (; pb, pl, case, lc)
end

# The first owned cell's position of a block, from its corner and spacing.
cb_first_cell(o, h) = CB.point_x(o, h, (1, 1, 1), Val((0, 0, 0)))

# Each block of the cube, with the brick's block of the same first cell and spacing, and
# whether its stencils reach no glue: its stored cells, `G` ghosts each way, inside the
# cube `[−Lc, Lc]³`.
function cb_cube_blocks(pb, pl)
    ob, hb = Array(pb.origins), Array(pb.spacings)
    ol, hl, pa = Array(pl.origins), Array(pl.spacings), Array(pl.patches)
    G, N, Lc = pl.f.U.G[1], pl.f.U.forest.N, CB_BALL.Lc
    blocks = Tuple{Int,Int,Bool}[]
    for b in eachindex(ol)
        pa[b] == 1 || continue
        x, h = cb_first_cell(ol[b], hl[b]), hl[b]
        c = findfirst(j -> hb[j] === h && cb_first_cell(ob[j], hb[j]) == x, eachindex(ob))
        c === nothing && error("block $b of the cube has no block of the brick")
        inside = all(d -> x[d] - (G + 1 // 2) * h ≥ -Lc && x[d] + (N - 1 + G + 1 // 2) * h ≤ Lc,
                     1:3)
        push!(blocks, (b, c, inside))
    end
    return blocks
end

# Whether two state vectors agree to the bit on the claimed blocks, set by set; and the
# largest distance from the cube's faces of a point where they differ anywhere in the
# cube, in units of the cube's root spacing (`−Inf` if none), with the count of numbers
# that differ: how far into the cube the glue reached. With `tol`, one bound a set, two
# numbers agree when they differ by at most their set's bound, on a device, where the
# cube's kernels and the brick's are compiled apart and contract `a*b + c` into `fma`s
# differently ("Precision and devices" in `CODE.md`).
# `allow` is the share of the claimed blocks' numbers that may differ beyond `tol`: on the
# CPU since TreeAMR 0.4, a limiter whose input is within rounding of its switch takes the
# other branch at a point, as a recovery does in a cell (`solve_agrees`); `nbeyond` of the
# claimed blocks' `nclaimed` numbers did.
function cb_compare(pb, pl, vb, vl, blocks; tol=nothing, allow=0.0)
    vb, vl = Array(vb), Array(vl)
    reach, ndiff, nbeyond, nclaimed = -Inf, 0, 0, 0
    worst = zeros(length(pl.sets))
    hl, ol = Array(pl.spacings), Array(pl.origins)
    h₀, Lc = 2 * CB_BALL.Lc / (CB_BALL.roots[1] * CB_N), CB_BALL.Lc
    for i in eachindex(pl.sets)
        ab, al = statearray(vb, pb.sets, i), statearray(vl, pl.sets, i)
        C = staggers(pl.sets[i])
        agree(x, y) = tol === nothing ? reinterpret(UInt64, x) == reinterpret(UInt64, y) :
                      abs(x - y) ≤ tol[i]
        for (b, c, inside) in blocks
            sl, sb = selectdim(al, 5, b), selectdim(ab, 5, c)
            if inside
                worst[i] = max(worst[i], maximum(I -> isequal(sl[I], sb[I]) ? 0.0 :
                                                      abs(sl[I] - sb[I]), CartesianIndices(sl)))
            end
            if inside
                nclaimed += length(sl)
                nbeyond += count(I -> !agree(sl[I], sb[I]), CartesianIndices(sl))
            end
            all(I -> agree(sl[I], sb[I]), CartesianIndices(sl)) && continue
            for I in CartesianIndices(sl)
                agree(sl[I], sb[I]) && continue
                x = CB.point_x(ol[b], hl[b], (I[1], I[2], I[3]), Val(C))
                reach = max(reach, minimum(d -> (Lc - abs(x[d])) / h₀, 1:3))
                ndiff += 1
            end
        end
    end
    # `worst`: the largest difference in the claimed blocks, set by set, in units of `tol`
    # where one is given.
    tol === nothing || (worst ./= collect(tol))
    claimed = nbeyond ≤ allow * nclaimed
    return (; claimed, reach, ndiff, worst=Tuple(worst), nbeyond, nclaimed)
end

# On the CPU (TreeAMR 0.4) a kernel is PoCL's, which vectorizes it, and on x86 a vectorized
# `sin`, `exp` or `log` rounds by its lane; the cube's kernels and the brick's lay their
# points out apart. So the two agree to rounding, as on a device ("Precision and devices"
# in `CODE.md`): to `CB_CPU_ULPS` eps of the state's largest value (a set that is zero in
# the case has only rounding noise for a scale of its own), which `worst` in `cb_compare`'s
# result measures in the claimed blocks, set by set.
const CB_CPU_ULPS = 64
# The share of a right-hand side's claimed numbers a limiter's switch may move beyond it
# (`cb_compare`'s `allow`): measured 303 of 498752 in the refined ball's on a Trillium node
# at four threads; a stencil that reads a wrong point moves nearly all of them.
const CB_CPU_ALLOW = 1 / 256
cb_state_scale(p, v) =
    maximum(i -> maximum(abs, statearray(Array(v), p.sets, i); init=0.0), eachindex(p.sets))
cb_cpu_tol(p, v; k=CB_CPU_ULPS) =
    ntuple(_ -> k * eps(Float64) * cb_state_scale(p, v), length(p.sets))
# A right-hand side's rounding is its fluxes', at the state's scale over the spacing, not
# its own: a tendency is a difference of fluxes, small where they nearly cancel (a star at
# rest). So its tolerance is `k eps max|u| / h`, `h` the finest spacing.
cb_cpu_rhs_tol(p, u; k=CB_CPU_ULPS) =
    ntuple(_ -> k * eps(Float64) * cb_state_scale(p, u) / minimum(Array(p.spacings)),
           length(p.sets))

# The largest difference in each set between two state vectors of one problem: a device's
# result and the host's, the rounding the device's own compilation adds.
cb_set_diffs(p, va, vb) =
    ntuple(i -> maximum(abs.(statearray(Array(va), p.sets, i) .-
                             statearray(Array(vb), p.sets, i)); init=0.0),
           length(p.sets))

# One right-hand side at `t = 0` on each problem from the case's exact state: the states and
# the tendencies, with the primitives' NaN count in each block after it (`P` holds the
# right-hand side's primitives in every stored cell, ghosts included; one of its slots is
# not written in a ghost, on either mesh).
function cb_rhs(pb, pl, case, lc)
    ub, ul = exact_state(pb, case, 0.0), exact_state(pl, lc, 0.0)
    dub, dul = similar(ub), similar(ul)
    CB.mhd_rhs!(dub, ub, pb, 0.0)
    nanb = [count(isnan, selectdim(Array(pb.f.P.work), 5, b)) for b in 1:nblocks(pb.f.P)]
    CB.mhd_rhs!(dul, ul, pl, 0.0)
    nanl = [count(isnan, selectdim(Array(pl.f.P.work), 5, b)) for b in 1:nblocks(pl.f.P)]
    return (; ub, ul, dub, dul, nanb, nanl)
end

# One step of the integrator from `u`, `Δt = 1/256` on both meshes (the shells' light speed
# binds the ball at `Δt ≈ 0.0065` under the CFL 2/5, the brick at 0.0083).
function cb_step(p, u)
    integ = mhd_integrator(p, copy(u), 0.0, 1 / 256, 1)
    with_step_cache(() -> CB.IRK.solve!(integ), p)
    return integ.u
end
