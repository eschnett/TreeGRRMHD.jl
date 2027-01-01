# The binary's run ("The path to the first binary", 4, in `CODE.md`; step 40): it continues
# from a start (`start.jl`'s `out`) or from its own checkpoint, on any number of ranks, on a
# device or not, and never needs FUKA. The loop is `coupled/tov_coupled.jl`'s: one
# IMEXRungeKutta integrator over both packages' sets, `H ≡ 0`, a static mesh, a chunk at a
# time.
#
#     ENTROPYEOS_TABLE_DIR=… julia --project=bns -t T bns/bns.jl start=start.h5 t_end=300 [key=value…]
#
# Keys: `start` (the start's checkpoint; read unless `restart_from` holds one), `t_end` (no
# default), `chunk` (1: the time between two rows of the series), `every` (20: chunks between
# checkpoints), `checkpoint` (a directory for them; none are written without it),
# `restart_from` (an earlier job's such directory, only read), `walltime` (seconds from the
# start of the process after which it stops, with exit code 3; none), `out` (`series.txt`, in
# the working directory; rewritten from the checkpoint's rows by a restart), `cfl_gh` (0.5),
# `cfl_mhd` (the matter's factor: 0.8 under PPM, where the package's default is 0.4,
# "Working decisions" 9; a restart keeps its checkpoint's), `limiter` (`ppm`), `cut` (1e-5,
# the density above which matter belongs to a star), `backend` (`cpu`, `cuda`) and `mpi`
# (`bin/mpi.jl`). The float type is the start's, which is `Float64`, so there is no Metal.
#
# A restart at a chunk's end is the uninterrupted run bit for bit.

include(joinpath(@__DIR__, "binary.jl"))
include(joinpath(@__DIR__, "regions.jl"))
include(joinpath(@__DIR__, "..", "bin", "mpi.jl"))

# --- one chunk -----------------------------------------------------------------------------

"""
    coupled_steps!(run, t0, t1, n; reuse = nothing) -> integrator

`n` steps of the coupled state from `t0` to `t1`.
"""
function coupled_steps!(run, t0, t1, n; reuse=nothing)
    (; p, u) = run
    T = eltype(u)
    prob = IRK.IMEXProblem(f_exp!, solve_imp!, u, (T(t0), T(t1)), p)
    integ = IRK.init(prob, IRK.IMEXSSP3433(); dt=(T(t1) - T(t0)) / n,
                     stage_limiter=stage_limit!, step_limiter=step_limit!,
                     partition=u isa Array ? :even : nothing, alias_u0=true, reuse)
    MHD.with_step_cache(() -> IRK.solve!(integ), p.mhd)
    return integ
end

# --- the series -----------------------------------------------------------------------------

const ROW_REGIONS = (:stars, :surface, :between, :cube, :glue, :shells, :blend, :beyond)

"""
    binary_row(run, facts, t, phase; cut) -> NamedTuple

What the series records of the state at `t`: per star its greatest density `ρ`, the lapse
there, its rest mass above `cut` and its centre `(x, y, z)`; the separation `d` and the phase
`φ`, unwrapped about the expected `phase`, with `φ − Ωt`; the rest mass on the mesh; and per
region the L2 of `ℋ − 16πρ`, `|ℳ_i − 8πS_i|` and `|C_a|`. The regions follow the stars; one
that holds no point is `NaN`, as `between` is once the stars' skins overlap (`d` below about
`1.33 R★`).

Once the pair has merged, `d`, `φ` and the masses are those of the two halves of one body, cut
by a plane that turns at the orbit's last phase and the first `Ω`: `ρ`, `α` and the
constraints keep their meaning, the others do not. A half without matter above `cut` has the
place opposite to the other's for the regions, and `NaN` in the row.
"""
function binary_row(run, facts, t, phase; cut)
    a, b = find_stars(run; t, phase, cut)
    Δ = a.x .- b.x
    φ = phase + rem2pi(atan(Δ[2], Δ[1]) - phase, RoundNearest)
    M = MHD.conserved_totals(run.p.mhd, view(run.u, run.p.s[2]))[MHD.U_D]
    xa, xb = isfinite(a.x[1]) ? a.x : .-b.x, isfinite(b.x[1]) ? b.x : .-a.x
    c = constraint_report(run, follow(star_regions(facts, run.mesh), xa, xb); t)
    names, values = Symbol[], Float64[]
    put(n, v) = (push!(names, n); push!(values, Float64(v)))
    foreach(((n, v),) -> put(n, v),
            (:ρ1 => a.ρ, :ρ2 => b.ρ, :α1 => a.α, :α2 => b.α, :m1 => a.m, :m2 => b.m,
             :x1 => a.x[1], :y1 => a.x[2], :z1 => a.x[3], :x2 => b.x[1], :y2 => b.x[2],
             :z2 => b.x[3], :d => sqrt(sum(abs2, Δ)), :φ => φ, :φ_Ωt => φ - facts.Ω * t, :M => M))
    for (k, q) in enumerate(("H", "M", "C")), r in ROW_REGIONS
        put(Symbol(q, "_", r), haskey(c, r) ? c[r].l2[k] : NaN)
    end
    return NamedTuple{Tuple(names)}(Tuple(values))
end

# The rows as columns, the plain data a checkpoint keeps, and back.
as_columns(rows) = NamedTuple{keys(first(rows))}(Tuple([r[k] for r in rows] for k in keys(first(rows))))
as_rows(c) = Any[NamedTuple{keys(c)}(map(v -> v[i], values(c))) for i in eachindex(first(c))]

function write_row(io, r)
    println(io, join(values(r), "  "))
    flush(io)
end

# --- checkpoints ---------------------------------------------------------------------------

const CHUNK_FILE = r"^chunk-(\d{6})\.h5$"
chunk_file(dir, c) = joinpath(dir, "chunk-" * lpad(c, 6, '0') * ".h5")

"The newest complete checkpoint in `dir`, or `nothing`; rank 0's view of the directory."
function newest_checkpoint(dir, comm)
    c = -1
    if dir !== nothing && MHD.isroot(comm) && isdir(dir)
        found = filter(!isnothing, match.(CHUNK_FILE, readdir(dir)))
        isempty(found) || (c = maximum(m -> parse(Int, m[1]), found))
    end
    c = MHD.rank_reduce((a, b) -> a, comm, c)
    return c < 0 ? nothing : chunk_file(dir, c)
end

# Keep the two newest of this job's own checkpoints. A checkpoint's part files start with
# its name.
function prune_checkpoints(dir, comm)
    MHD.isroot(comm) || return nothing
    cs = sort([parse(Int, m[1]) for m in match.(CHUNK_FILE, readdir(dir)) if m !== nothing])
    for c in cs[1:(end - 2)], f in readdir(dir)
        startswith(f, "chunk-" * lpad(c, 6, '0')) && rm(joinpath(dir, f))
    end
    return nothing
end

# --- the run -------------------------------------------------------------------------------

"""
    matter_cfl(recipe, limiter) -> Float64

The matter's CFL factor of a run that is given none: the one its checkpoint's `recipe` holds;
for a run's checkpoint without it, written before the factor was recorded, the package's
default, at which it ran; and for a start 0.8 under PPM, at which the pair's merger was
compared with 0.4, and the package's default under another limiter.
"""
function matter_cfl(recipe, limiter)
    haskey(recipe, :cfl_mhd) && return recipe.cfl_mhd
    default = Float64(MHD.default_cfl(limiter))
    return haskey(recipe, :chunk) || limiter !== :ppm ? default : 0.8
end

"""
    evolve_binary(; table, start, t_end, chunk = 1, every = 20, …) -> (; run, rows, t, done)

The run from the newest checkpoint in `restart_from`, or else from `start`, to `t_end`, or
until `walltime` seconds after `clock` (a `time()`) leave too little for another chunk and
its checkpoint; `done` says which. `record(row)` sees every row, those a checkpoint held
first. Collective.
"""
function evolve_binary(; table, start=nothing, t_end, chunk=1, every::Integer=20,
                       checkpoint=nothing, restart_from=nothing, walltime=Inf, clock=time(),
                       cfl_gh=0.5, cfl_mhd=nothing, limiter=:ppm, cut=1e-5, backend=CPU(),
                       comm=nothing, record=(r, header) -> nothing)
    from = newest_checkpoint(restart_from, comm)
    fresh = from === nothing
    fresh && start === nothing && throw(ArgumentError(
        "nothing to run from: there is no checkpoint in restart_from, and no start is given."))
    run = resume_binary(fresh ? start : from, table; backend, comm, limiter)
    (; p, u) = run
    T = eltype(u)
    facts = run.recipe.facts
    # What decides the numbers beyond the start's recipe: a restart with another is refused.
    own = matter_cfl(run.recipe, limiter)
    cfl_mhd = Float64(something(cfl_mhd, own))
    recipe = merge(run.recipe, MHD.checkpoint_recipe(; chunk=Float64(chunk),
                                                     cfl_gh=Float64(cfl_gh), limiter,
                                                     cut=Float64(cut), cfl_mhd))
    fresh || MHD.check_recipe(merge(run.recipe, MHD.checkpoint_recipe(; cfl_mhd=own)), recipe)
    nchunks = round(Int, t_end / chunk)
    nchunks * chunk ≈ t_end || throw(ArgumentError(
        "t_end = $t_end is not a whole number of chunks of $chunk, and a run continued to " *
        "a later t_end would then not be the one that never stopped."))
    c, t, steps = run.chunk, T(run.t), run.steps
    tally0 = (; injected=0.0, injected_τ=0.0, resets=0, floors=0, floor_τ=0.0)
    function row!(rows, sums, wall)
        # From the last row that has a phase: one without must not lose the stars for good.
        k = findlast(r -> isfinite(r.φ), rows)
        φ = k === nothing ? 0.0 : rows[k].φ + facts.Ω * (t - rows[k].t)
        r = (; t=Float64(t), binary_row(run, facts, Float64(t), φ; cut)...)
        r = (; r..., ΔM=isempty(rows) ? 0.0 : r.M - rows[1].M, sums..., steps, wall)
        push!(rows, r)
        record(r, length(rows) == 1)
    end
    rows = Any[]
    if fresh
        row!(rows, tally0, 0.0)
    else
        append!(rows, as_rows(run.state.rows))
        foreach(i -> record(rows[i], i == 1), eachindex(rows))
    end
    sums = NamedTuple{keys(tally0)}(rows[end])
    # The clock is rank 0's, so that every rank stops at the same chunk.
    elapsed() = MHD.rank_reduce((a, b) -> a, comm, time() - clock)
    before, integ, longest, saved = elapsed(), nothing, 0.0, -1
    wall0 = rows[end].wall - before
    save(c) = begin
        MHD.isroot(comm) && mkpath(checkpoint)
        MHD.rank_reduce(&, comm, true)               # the directory is there
        save_start(chunk_file(checkpoint, c), run, recipe; t=Float64(t), chunk=c, steps,
                   state=(; rows=as_columns(rows)))
        prune_checkpoints(checkpoint, comm)
        saved = c
    end
    while c < nchunks
        before + 1.5longest > walltime && break
        c += 1
        t1 = T(c * chunk)
        MHD.clear_tally!(p.mhd)
        n = step_count(p, u, t, t1, run.forest, T(cfl_gh), T(cfl_mhd))
        integ = coupled_steps!(run, t, t1, n; reuse=integ)
        steps += n
        t = t1
        q = MHD.ohm_tally(p.mhd)
        sums = (; injected=sums.injected + q.injected_D, injected_τ=sums.injected_τ + q.injected_τ,
                resets=sums.resets + q.step_resets, floors=sums.floors + q.s_floors,
                floor_τ=sums.floor_τ + q.s_floor_τ)
        row!(rows, sums, wall0 + elapsed())
        forget_fill!(p)
        checkpoint !== nothing && (c % every == 0 || c == nchunks) && save(c)
        now = elapsed()
        longest, before = max(longest, now - before), now
    end
    checkpoint !== nothing && saved != c && save(c)
    return (; run, rows, t, done=c ≥ nchunks)
end

function bns_main(args; clock=time())
    kw = Dict{Symbol,Any}()
    backendname, mpi, out = "cpu", false, "series.txt"
    for a in args
        k, v = split(a, '='; limit=2)
        if k in ("t_end", "chunk", "walltime", "cfl_gh", "cfl_mhd", "cut")
            kw[Symbol(k)] = parse(Float64, v)
        elseif k == "every"
            kw[:every] = parse(Int, v)
        elseif k in ("start", "checkpoint", "restart_from")
            kw[Symbol(k)] = String(v)
        elseif k == "limiter"
            kw[:limiter] = Symbol(v)
        elseif k == "backend"
            backendname = v
        elseif k == "mpi"
            mpi = parse(Bool, v)
        elseif k == "out"
            out = v
        else
            error("bns.jl: unknown key `$k`")
        end
    end
    haskey(kw, :t_end) || error("bns.jl: give t_end")
    backendname == "metal" && error("bns.jl: the start is Float64, which Metal has not")
    return withrun(backendname, Float64, mpi) do backend, comm
        root = MHD.isroot(comm)
        io = root ? open(out, "w") : devnull
        record(r, first) = root && (first && println(io, "# ", join(keys(r), "  "));
                                    write_row(io, r))
        r = evolve_binary(; table=dd2(), kw..., clock, backend, comm, record)
        if root
            close(io)
            a = r.rows[end]
            println(r.done ? "complete" : "stopped at the walltime", ": t = $(r.t), $(a.steps) ",
                    "steps, wall $(round(a.wall; digits=1)) s; separation $(a.d), phase less Ωt ",
                    "$(a.φ_Ωt), densities $(a.ρ1) and $(a.ρ2), rest mass $(a.M), changed by ",
                    "$(a.ΔM), injected $(a.injected)")
        end
        r.done
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    bns_main(ARGS) || exit(3)                        # SimLaunch's `continue_code`
end
