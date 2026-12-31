# The start of a binary: FUKA's solution sampled at a mesh's vertices, both packages' state
# from it, its report, and the state as a checkpoint ("The path to the first binary", 3, in
# `CODE.md`; step 39).
#
#     ENTROPYEOS_TABLE_DIR=… julia --project=bns -t 4 bns/start.jl info=….info [key=value…]
#
# Keys: `info` (FUKA's solution, its `.dat` beside it; no default), `mesh` (`laptop`, `smoke`,
# `wide`, the smoke test's stars in the target's ball, `target`; `MESHES` in `binary.jl`), `N` (cells a block, the mesh's own; several, `N=10,12`,
# report the rates between consecutive ones), `workers` (FUKA's processes, 4), `cache` (a
# directory for the samples, `bns/output`; they are the solver's data), `ρ_min` (1e-12),
# `r₀` (the blend's inner radius, the mesh's), `far` (`rotation`, the far field's
# shift of the angular momentum alone, which is stationary and what a run is to hold at its
# sphere; or `full`, the fitted one, closer to the data at `t = 0`), and `out` (a file for the start's checkpoint, of
# the last `N`; none).

include(joinpath(@__DIR__, "binary.jl"))
include(joinpath(@__DIR__, "fuka_sample.jl"))
include(joinpath(@__DIR__, "regions.jl"))

"What a run and its reports need to know of the solution: the stars' centres, radius, masses, `Ω`."
function solution_facts(info)
    b = FUKA.read_info(info).binary
    x = b.distance / 2
    isapprox(b.ns1.madm, b.ns2.madm; rtol=1e-6) || throw(ArgumentError(
        "the regions, the damping and the stars' places are an equal pair's; the solution's " *
        "stars have the masses $(b.ns1.madm) and $(b.ns2.madm)."))
    return (; centres=((-x, 0.0, 0.0), (x, 0.0, 0.0)), R★=b.ns1.rmid, M★=b.ns1.madm,
            mb=b.ns1.mb + b.ns2.mb, Ω=b.global_omega)
end

# One solution's far field, from its own evaluations (a second or two).
function solution_far_field(info, kind)
    fit = fit_far_field((x, y, z) -> FUKA.read_solution(FUKA.BNS, info, x, y, z))
    kind === :full && return fit.metric
    kind === :rotation && return rotation_only(fit.metric)
    throw(ArgumentError("far is full or rotation, got $kind"))
end

"""
    fuka_start(info, mesh, table; far, workers, cache, ρ_min, r₀) -> (; run, sample, cells, …)

The binary's problems on `mesh` with FUKA's solution as their state.
"""
function fuka_start(info, mesh, table; far, facts, workers=4, cache, ρ_min=1e-12,
                    r₀=mesh.blend[1])
    run = binary_problems(mesh, far, table; ρ_min, facts.M★)
    pts = MHD.sample_points(run.p.mhd; r₁=mesh.blend[2])
    s = with_fuka(info; workers) do evaluate
        sample_columns(evaluate, pts.x, pts.y, pts.z; source=fuka_source(info), cache)
    end
    start = binary_start!(run, table, pts, s.columns; r₀)
    return (; run, pts, sampled=s, start...)
end

function report_start(io, info, mesh, st, facts; ρ_min)
    (; run, pts, sampled, sample, cells) = st
    p, u = run.p, run.u
    h = GH.dt_spacing(p.gh)
    @printf(io, "\nN = %d, finest h = %.4g, %d blocks, %d cells\n", mesh.N, h,
            nleaves(run.forest), nleaves(run.forest) * mesh.N^3)
    @printf(io, "sample: %d vertices, %d distinct, %d evaluated in %.0f s\n", length(pts),
            sampled.points, sampled.evaluated, sampled.seconds)
    println(io, "cell averages: ", cells)
    um = view(u, p.s[2])
    tot = MHD.conserved_totals(p.mhd, um)
    V = atmosphere_mass(run, sample)
    @printf(io, "rest mass %.8f, atmosphere %.3e; stars/(2 mb) - 1 = %.3e (2 mb = %.8f)\n",
            tot[MHD.U_D], V, (tot[MHD.U_D] - V) / facts.mb - 1, facts.mb)
    metric = metric_at(p, u, 0.0)
    println(io, "first recovery: ", MHD.first_recovery(p.mhd, um, 0.0; metric))
    for above in (0, 1e-5, 1e-4)
        q = MHD.pressure_mismatch(p.mhd, sample; above)
        @printf(io, "p_table/p_FUKA - 1 above rho = %-6g: largest %.3e, mean %.3e, %d vertices\n",
                above, q.max, q.mean, q.n)
    end
    foreach(q -> println(io, "star: ", q), find_stars(run))
    r = constraint_report(run, star_regions(facts, mesh))
    print_report(io, r)
    for k in REGIONS
        haskey(r, k) && println(io, "  $k: largest at ", map(a -> round.(a; digits=2), r[k].at))
    end
    flush(io)
    return r
end

# The rest mass of the atmosphere: its density in every cell the start wrote as such.
function atmosphere_mass(run, sample)
    p = run.p.mhd
    case = run.case
    D = MHD.atmosphere_prim(case.eos, case.proj, case.pol, zero(eltype(run.u)))[1]
    uU = statearray(view(run.u, run.p.s[2]), p.sets, MHD.SEG_U)
    P = MHD.update_primitives!(p, view(run.u, run.p.s[2]), 0.0; metric=metric_at(run.p, run.u, 0.0))
    G, N = P.G, P.forest.N
    pos = MHD.VertexPositions(p)
    M = 0.0
    for b in axes(uU, 5), k in 1:N, j in 1:N, i in 1:N
        P.work[i + G[1], j + G[2], k + G[3], MHD.P_RHO, b] > 1.000001D && continue
        M += uU[i, j, k, MHD.U_D, b] * pos.spacings[b]^3 * cell_jacobian(pos, (i, j, k), b)
    end
    return M
end
cell_jacobian(q, n, b) = MHD.brick_block(q.geometry, q.patches, b) ? 1.0 :
    abs(MHD.jacobian_det(q.geometry, q.patches, q.origins[b], q.spacings[b], n, Val((0, 0, 0)), b))

"FUKA at the stars' centres: `ρ`, `p`, and the coordinate speed `αv − β` against `Ω r`."
function report_centres(io, info, facts)
    x = [c[1] for c in facts.centres]
    s = FUKA.read_solution(FUKA.BNS, info, x, zero(x), zero(x))
    for i in 1:2
        v = s.alpha[i] * s.vely[i] - s.betay[i]
        @printf(io, "centre x = %+.4f: rho %.6e, p %.6e, (alpha v - beta)^y %+.6f, x-part %.1e, Omega x %+.6f, alpha v^y %+.4f\n",
                x[i], s.rho[i], s.press[i], v, s.alpha[i] * s.velx[i] - s.betax[i],
                facts.Ω * x[i], s.alpha[i] * s.vely[i])
    end
end

function start_main(args; io=stdout)
    kw = Dict{String,String}(split(a, '='; limit=2) for a in args)
    unknown = setdiff(keys(kw), ("info", "mesh", "N", "workers", "cache", "ρ_min", "r₀", "far", "out"))
    isempty(unknown) || error("start.jl: unknown key $(first(unknown))")
    haskey(kw, "info") || error("start.jl: give info=<FUKA's .info file>")
    info = abspath(expanduser(kw["info"]))
    mesh = MESHES[get(kw, "mesh", "laptop")]
    Ns = haskey(kw, "N") ? parse.(Int, split(kw["N"], ',')) : [mesh.N]
    ρ_min = parse(Float64, get(kw, "ρ_min", "1e-12"))
    r₀ = parse(Float64, get(kw, "r₀", string(mesh.blend[1])))
    mesh = BinaryMesh(; mesh.ball, mesh.grading, mesh.N, mesh.boxes, blend=(r₀, mesh.blend[2]))
    table, facts = dd2(), solution_facts(info)
    far = solution_far_field(info, Symbol(get(kw, "far", "rotation")))
    println(io, "far field: M = ", far.M, ", J = ", angular_momentum(far)[3], ", P = ", far.P)
    report_centres(io, info, facts)
    last = nothing
    for N in Ns
        m = with_cells(mesh, N)
        st = fuka_start(info, m, table; far, facts, ρ_min, r₀,
                        workers=parse(Int, get(kw, "workers", "4")),
                        cache=get(kw, "cache", joinpath(@__DIR__, "output")))
        r = report_start(io, info, m, st, facts; ρ_min)
        if last !== nothing
            println(io, "rates from N = $(last.N) to $N:")
            print_rates(io, last.r, r, N / last.N)
        end
        last = (; N, r)
        if N == Ns[end] && haskey(kw, "out")
            save_start(kw["out"], st.run, binary_recipe(m, far, facts; source=fuka_source(info),
                                                        ρ_min))
            println(io, "checkpoint: ", kw["out"])
        end
        st = nothing
        GC.gc()
    end
    return last
end

if abspath(PROGRAM_FILE) == @__FILE__
    start_main(ARGS)
end
