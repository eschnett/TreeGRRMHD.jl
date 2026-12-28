# The command line of `coupled/tov_coupled.jl`: `key=value` arguments and the record, kept
# out of the script so that its `main` reads as the run alone.

include(joinpath(@__DIR__, "..", "bin", "tables.jl"))
include(joinpath(@__DIR__, "..", "bin", "mpi.jl"))

function run_cli(main, args)
    kw = Dict{Symbol,Any}()
    out = nothing
    table, ρ_c = nothing, nothing
    backendname, mpi = "cpu", false
    for a in args
        k, v = split(a, '='; limit=2)
        if k in ("N", "levels", "roots", "order")
            kw[Symbol(k)] = parse(Int, v)
        elseif k in ("L", "t_end", "chunk", "cfl_gh", "γ0M", "γ2", "ρ_min", "σ_g", "t_0",
                     "A_DH", "half_width")
            kw[Symbol(k)] = parse(Float64, v)
        elseif k == "table"
            table = String(v)
        elseif k == "ρ_c"
            ρ_c = parse(Float64, v)
        elseif k in ("δv", "offset", "velocity")
            kw[Symbol(k)] = Tuple(parse.(Float64, split(v, ',')))
        elseif k in ("limiter", "gauge", "chart")
            kw[Symbol(k)] = Symbol(v)
        elseif k == "out"
            out = v
        elseif k == "backend"
            backendname = v
        elseif k == "mpi"
            mpi = parse(Bool, v)
        elseif k in ("ball", "grading")
            kw[Symbol(k)] = Tuple(parse.(Float64, split(v, ',')))
        else
            error("tov_coupled.jl: unknown key `$k` (N, levels, L, roots, t_end, chunk, " *
                  "cfl_gh, γ0M, γ2, δv, order, ρ_min, table, ρ_c, limiter, out, backend, " *
                  "mpi, ball, grading, gauge, σ_g, t_0, A_DH, chart, offset, velocity, " *
                  "half_width)")
        end
    end
    (table === nothing) == (ρ_c === nothing) ||
        error("tov_coupled.jl: `table` and `ρ_c` go together (the tabulated star)")
    if table !== nothing
        d = load_table(table)
        # The star's place, chart and motion are the case's, which `main` then takes whole.
        star = (; (k => pop!(kw, k) for k in (:chart, :offset, :velocity) if haskey(kw, k))...)
        kw[:case] = TreeGRRMHD.tabulated_tov_case(Float64; d.table, d.eos, ρ_c,
                                                  ρ_min=get(kw, :ρ_min, 1e-12),
                                                  L=get(kw, :L, 24), roots=get(kw, :roots, 4),
                                                  star...)
    end
    ball = pop!(kw, :ball, nothing)
    grading = pop!(kw, :grading, nothing)
    ball === nothing || (kw[:layout] = TreeMultiPatch.ThirteenPatchBall(
        ball[1], ball[2], ball[3], Int.((ball[4], ball[5], ball[6]));
        grading=grading === nothing ? nothing : Tuple(grading)))
    t0 = time()
    withrun(backendname, Float64, mpi) do backend, comm
        root = TreeGRRMHD.isroot(comm)              # rank 0 writes, every rank computes
        io = !root ? devnull : out === nothing ? stdout : open(out, "w")
        try
            main(; kw..., backend, comm,
                 record=(t, ρ_c, c) -> (println(io, t, "  ", ρ_c, "  ", c.ham_l2, "  ",
                                                sqrt(sum(abs2, c.mom_l2))); flush(io)))
        finally
            root && out !== nothing && close(io)
        end
        root && println("wall time ", round(time() - t0; digits=1), " s")
    end
    return nothing
end
