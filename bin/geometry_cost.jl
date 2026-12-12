# Step 29: stored against recomputed geometry on a ball ("The mapped patch" in `CODE.md`, the
# question it left open for rung P5). The geometry provider computes a face's area, an edge's
# chord, a cell's volume and the Jacobians from the mapped vertices wherever a kernel asks,
# and stores nothing; the alternative keeps some twenty numbers a cell in field sets, rebuilt
# after every regrid. What storing could save is at most the time the kernels spend in the
# queries, less the reads that would replace them.
#
#     julia --project=. -t 1 bin/geometry_cost.jl [key=value...]
#
# Keys: `N` (cells per block, 8), `reps` (the best of, 5), `samples` (right-hand sides
# under the profiler, 40), `limiter` (`ppm`). One thread is the measurement; more only
# divides it.
#
# On `test/helpers/cube_brick.jl`'s ball, `SevenPatchBall(1, 4, (4, 1))` (64 blocks in the
# cube, 96 in the shells) and its brick `[−1, 1]³` of `4³` roots (the cube's 64 blocks,
# the same leaves), the same case on each, in Kerr-Schild:
#
# 1. **Per call**: `chart_map` and `chart_jacobian` of a shell, in ns, over 10⁶ points.
# 2. **Per right-hand side**, the best of `reps`: the brick's (the cube's own cost, every
#    block the brick's arithmetic) and the ball's; the shells' blocks cost the difference,
#    and per cell against a cube cell their ratio. Also per phase.
# 3. **Where a shell's time goes**: `samples` right-hand sides of the ball under the
#    sampling profiler, each sample attributed to the geometry when any frame of its stack,
#    inlined ones included, is a query of `src/geometry.jl` or a map of TreeMultiPatch's
#    `src/balls.jl` (`chart_map`, `chart_jacobian`); its share of the ball's right-hand
#    side, and of the shells' part of it, bounds what stored geometry could save.
# 4. **Per step**: the ball's step and its right-hand sides' share of it.

using TreeAMR
using TreeGRRMHD
using TreeMultiPatch
using SpacetimeMetrics: KerrSchild, translate
using StaticArrays
using Printf
using Profile

const MHD = TreeGRRMHD

const ARGS_KV = Dict(split(a, "=")[1] => split(a, "=")[2] for a in ARGS)
arg(k, d) = haskey(ARGS_KV, k) ? parse(typeof(d), ARGS_KV[k]) : d
const N = arg("N", 8)
const REPS = arg("reps", 5)
const SAMPLES = arg("samples", 40)
const LIMITER = Symbol(get(ARGS_KV, "limiter", "ppm"))

include(joinpath(@__DIR__, "..", "test", "helpers", "computed_once.jl"))
include(joinpath(@__DIR__, "..", "test", "helpers", "cube_brick.jl"))

function per_call()
    ball = CB_BALL
    pts = [(4rand(), 4rand(), rand()) for _ in 1:10^6]     # patch 2's box, (n, n, m)
    f(ξ) = TreeAMR.chart_map(ball, ξ, 2)[1]
    g(ξ) = TreeAMR.chart_jacobian(ball, ξ, 2)[1][1]
    sum(f, pts); sum(g, pts)
    t1 = minimum(@elapsed(sum(f, pts)) for _ in 1:3)
    t2 = minimum(@elapsed(sum(g, pts)) for _ in 1:3)
    @printf("per call  chart_map %.1f ns, chart_jacobian %.1f ns (a shell of the ball)\n",
            1e9 * t1 / length(pts), 1e9 * t2 / length(pts))
end

function problems()
    case = cb_case()
    fb = Forest{Float64}(case.roots; N, periodic=case.periodic, extents=case.extents)
    fl = layout_forest(Float64, CB_BALL; N)
    lc = MHDCase(case; layout=CB_BALL)
    pb = MHDProblem(mhd_fields(Float64, fb), case; limiter=LIMITER)
    pl = MHDProblem(mhd_fields(Float64, fl; layout=CB_BALL), lc; limiter=LIMITER)
    return (; pb, pl, ub=exact_state(pb, case, 0.0), ul=exact_state(pl, lc, 0.0))
end

best(f) = (f(); minimum(@elapsed(f()) for _ in 1:REPS))

# The right-hand side's phases, as `bin/benchmark.jl` times them.
function phases(p, u)
    du = similar(u)
    t = 0.0
    return (; rhs=best(() -> MHD.mhd_rhs!(du, u, p, t)),
            fill_potentials=best(() -> (MHD.scatter!(p.sets, u); MHD.fill_potentials!(p, t))),
            update_fields=best(() -> MHD.update_fields!(p, u, t)),
            face_fluxes=best(() -> MHD.face_fluxes!(p, t)),
            edge_emfs=best(() -> MHD.edge_emfs!(p, t)))
end

# Whether a stack frame is the geometry: a query of `src/geometry.jl` or a map of a ball.
isgeometry(fr) = (f = string(fr.file);
                  endswith(f, joinpath("src", "geometry.jl")) &&
                  occursin("TreeGRRMHD", f) || endswith(f, joinpath("src", "balls.jl")))

function profile_share(p, u)
    du = similar(u)
    MHD.mhd_rhs!(du, u, p, 0.0)
    Profile.clear()
    Profile.init(; n=10^7, delay=1e-4)
    @profile for _ in 1:SAMPLES
        MHD.mhd_rhs!(du, u, p, 0.0)
    end
    # Without the metadata each sample is its stack's instruction pointers ended by a zero.
    data = Profile.fetch(; include_meta=false)
    cache = Dict{UInt64,Bool}()
    hit(ip) = get!(() -> any(isgeometry, Profile.lookup(ip)), cache, ip)
    total = geom = 0
    ingeom = false
    started = false
    for ip in data
        if ip == 0
            started && (total += 1; ingeom && (geom += 1))
            ingeom, started = false, false
        else
            started = true
            ingeom = ingeom || hit(ip)
        end
    end
    return (; total, geom)
end

function main()
    @printf("geometry_cost: N = %d, limiter = %s, %d thread(s)\n", N, LIMITER,
            Threads.nthreads())
    per_call()
    P = problems()
    nb, nl = nblocks(P.pb.f.U), nblocks(P.pl.f.U)
    cells = N^3
    tb, tl = phases(P.pb, P.ub), phases(P.pl, P.ul)
    for k in keys(tb)
        shells = (tl[k] - tb[k]) / ((nl - nb) * cells)
        cube = tb[k] / (nb * cells)
        @printf("%-16s brick %8.2f ms, ball %8.2f ms; ns a cell: cube %7.1f, shell %7.1f (%.2f×)\n",
                k, 1e3 * tb[k], 1e3 * tl[k], 1e9 * cube, 1e9 * shells, shells / cube)
    end
    s = profile_share(P.pl, P.ul)
    share = s.geom / s.total
    shellpart = (tl.rhs - tb.rhs) / tl.rhs
    @printf("profile   %d samples of the ball's right-hand side, %d (%.1f%%) in the geometry; the shells' part of it %.1f%%, so the geometry is %.1f%% of a shell's right-hand side\n",
            s.total, s.geom, 100 * share, 100 * shellpart, 100 * share / shellpart)
    step() = (integ = mhd_integrator(P.pl, copy(P.ul), 0.0, 1 / 256, 1);
              with_step_cache(() -> MHD.IRK.solve!(integ), P.pl))
    ts = best(step)
    @printf("step      the ball's step %.2f ms, its right-hand sides (4) %.0f%% of it\n",
                1e3 * ts, 100 * 4 * tl.rhs / ts)
    return nothing
end

main()
