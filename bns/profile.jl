# Where a coupled step's time goes, on the binary itself: from a start or a checkpoint
# (`start.jl`, `bns.jl`), some steps with every callback's parts timed, and then CUDA.jl's
# profile of a few more, kernel by kernel.
#
#     ENTROPYEOS_TABLE_DIR=… julia --project=bns -t T bns/profile.jl start=chunk-000300.h5 backend=cuda
#
# Keys: `start` (no default), `steps` (14, the timed steps), `kernels` (2, the steps under
# CUDA.jl's profiler; 0: none), `cfl_gh`, `cfl_mhd`, `limiter`, `cut` and `backend` as
# `bns.jl`'s.
#
# A part is timed between two waits for the device, which cost time themselves: the steps are
# therefore also run without them, and the table gives both totals. What the parts leave of
# a step is the integrator's own arithmetic on the state. The state is the start's again
# for each run. On CUDA it says how much of the device's memory the run holds.

include(joinpath(@__DIR__, "bns.jl"))
using KernelAbstractions: synchronize, get_backend
using Printf

# --- the timed callbacks: `coupled/tov_coupled.jl`'s, part by part -------------------------

const PARTS = Dict{String,Tuple{Int,Float64}}()
function part(f, name, p)
    b = get_backend(p.mhd.f.U.work)
    synchronize(b)
    t0 = time_ns()
    r = f()
    synchronize(b)
    n, s = get(PARTS, name, (0, 0.0))
    PARTS[name] = (n + 1, s + (time_ns() - t0) / 1e9)
    return r
end

function timed_metric(p, u, t)
    n = p.key.count[]
    b = get_backend(p.mhd.f.U.work)
    synchronize(b)
    t0 = time_ns()
    m = metric_at(p, u, t)
    synchronize(b)
    name = p.key.count[] > n ? "metric: filled" : "metric: repeated"
    c, s = get(PARTS, name, (0, 0.0))
    PARTS[name] = (c + 1, s + (time_ns() - t0) / 1e9)
    return m
end

function timed_f!(du, u, p, t)
    (; gh, mhd, s) = p
    metric = timed_metric(p, u, t)
    part(() -> MHD.prepare!(mhd, view(u, s[2]), t; metric), "matter: prepare", p)
    m = part(() -> matter(p), "matter to the vertices", p)
    part(() -> GH.rhs!(view(du, s[1]), gh, t; matter=m), "TreeGH: rhs", p)
    part(() -> MHD.rhs!(view(du, s[2]), mhd, t; metric), "matter: rhs", p)
    return nothing
end
function timed_imp!(U, u★, γΔt, p, t)
    (; mhd, s) = p
    part(() -> copyto!(view(U, s[1]), view(u★, s[1])), "TreeGH: copy of the stage", p)
    metric = timed_metric(p, u★, t)
    part(() -> MHD.stage_solve!(view(U, s[2]), view(u★, s[2]), γΔt, mhd, t; metric),
         "matter: stage solve", p)
    return nothing
end
function timed_stage_limit!(u, _, p, t)
    part(() -> GH.stage_limit!(view(u, p.s[1]), p.gh, t), "TreeGH: limiters", p)
    metric = timed_metric(p, u, t)
    part(() -> MHD.stage_limit!(view(u, p.s[2]), p.mhd, t; metric), "matter: stage limiter", p)
    return nothing
end
function timed_step_limit!(u, _, p, t)
    part(() -> GH.step_limit!(view(u, p.s[1]), p.gh, t), "TreeGH: limiters", p)
    metric = timed_metric(p, u, t)
    part(() -> MHD.step_limit!(view(u, p.s[2]), p.mhd, t; metric), "matter: step limiter", p)
    return nothing
end

# --- the runs --------------------------------------------------------------------------------

function profile_binary(; table, start, steps=14, kernels=2, cfl_gh=0.5, cfl_mhd=nothing,
                        limiter=:ppm, cut=1e-5, backend=CPU())
    run = resume_binary(start, table; backend, limiter)
    (; p, u) = run
    T = eltype(u)
    t = T(run.t)
    u0 = copy(u)
    cells = nleaves(run.forest) * run.mesh.N^3
    c = T(something(cfl_mhd, matter_cfl(run.recipe, limiter)))
    n = step_count(p, u, t, t + 1, run.forest, T(cfl_gh), c)
    dt = one(T) / n
    println("# $(nleaves(run.forest)) blocks of $(run.mesh.N)³, $cells cells, from t = $t, $n steps an M")
    integ = nothing
    function advance!(k; timed=false)
        integ = nothing                              # one integrator's scratch at a time
        copyto!(u, u0)
        forget_fill!(p)
        f, g, a, b = timed ? (timed_f!, timed_imp!, timed_stage_limit!, timed_step_limit!) :
                     (f_exp!, solve_imp!, stage_limit!, step_limit!)
        prob = IRK.IMEXProblem(f, g, u, (t, t + k * dt), p)
        integ = IRK.init(prob, IRK.IMEXSSP3433(); dt, stage_limiter=a, step_limiter=b,
                         partition=u isa Array ? :even : nothing, alias_u0=true)
        synchronize(backend)
        s = @elapsed begin
            MHD.with_step_cache(() -> IRK.solve!(integ), p.mhd)
            synchronize(backend)
        end
        return s
    end
    advance!(1); advance!(1; timed=true)             # compile
    empty!(PARTS)
    plain = advance!(steps) / steps
    timed = advance!(steps; timed=true) / steps
    ns(s) = 1e9 * s / cells
    @printf("# a step: %.4f s, %.1f ns a cell; with the waits %.4f s, %.1f ns\n", plain, ns(plain), timed, ns(timed))
    @printf("%-28s %10s %10s %10s %8s\n", "part", "calls/step", "ms/step", "ns/cell", "share")
    rest = timed
    for (name, (k, s)) in sort!(collect(PARTS); by=x -> -x[2][2])
        s /= steps
        rest -= s
        @printf("%-28s %10.2f %10.2f %10.1f %7.1f%%\n", name, k / steps, 1e3s, ns(s), 100s / timed)
    end
    @printf("%-28s %10s %10.2f %10.1f %7.1f%%\n", "the integrator's arithmetic", "", 1e3rest, ns(rest), 100rest / timed)

    cuda = !(backend isa CPU) && Base.identify_package("CUDA") !== nothing
    if cuda                                          # the problems, one integrator, and `u0`
        GC.gc(true)
        used = Base.invokelatest(Core.eval(Main, :(() -> CUDA.used_memory())))
        @printf("# memory on the device: %.1f GB, of it %.1f GB the start's copy kept here\n", used / 1e9,
                sizeof(u0) / 1e9)
    end

    # What a chunk adds to its steps.
    once(f) = (f(); synchronize(backend); s = @elapsed (f(); synchronize(backend)); s)
    copyto!(u, u0); forget_fill!(p)
    facts = run.recipe.facts
    φ = isempty(run.state) ? 0.0 : last(run.state.rows.φ)
    row = once(() -> (forget_fill!(p); binary_row(run, facts, Float64(t), φ; cut)))
    count = once(() -> (forget_fill!(p); step_count(p, u, t, t + 1, run.forest, T(cfl_gh), c)))
    @printf("# a chunk's row %.3f s and step count %.3f s: %.1f%% of a chunk of %d steps\n", row, count,
            100 * (row + count) / (row + count + n * plain), n)
    forget_fill!(p)

    if kernels > 0 && cuda
        println("# CUDA.jl's profile of $kernels steps")
        prof = Base.invokelatest(Core.eval(Main, :(g -> CUDA.@profile g())), () -> advance!(kernels))
        show(IOContext(stdout, :displaysize => (2000, 260)), prof)
        println()
    end
    return (; plain, timed, parts=copy(PARTS), rest, row, count)
end

function profile_main(args)
    kw, backendname = Dict{Symbol,Any}(), "cpu"
    for a in args
        k, v = split(a, '='; limit=2)
        if k in ("steps", "kernels")
            kw[Symbol(k)] = parse(Int, v)
        elseif k in ("cfl_gh", "cfl_mhd", "cut")
            kw[Symbol(k)] = parse(Float64, v)
        elseif k == "start"
            kw[:start] = String(v)
        elseif k == "limiter"
            kw[:limiter] = Symbol(v)
        elseif k == "backend"
            backendname = v
        else
            error("profile.jl: unknown key `$k`")
        end
    end
    haskey(kw, :start) || error("profile.jl: give start")
    return withrun(backendname, Float64, false) do backend, _
        profile_binary(; table=dd2(), kw..., backend)
        return nothing
    end
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && profile_main(ARGS)
