# The workload behind `runtests.jl`'s test that a run over two ranks is the serial one:
#
#     mpiexec -n 2 julia --project=bns bns/mpi_workload.jl OUTDIR
#
# The made-up binary from one start file, two chunks: over both ranks (`n2.txt`), stopped
# after the first by its walltime and continued by both; then on rank 0 with no communicator
# (`n0.txt`), continued from the two ranks' checkpoint. A line that starts with `~` holds
# sums and is compared to rounding, the others bit for bit (`test/mpi_lines.jl`).

using MPI
include(joinpath(@__DIR__, "start.jl"))
include(joinpath(@__DIR__, "bns.jl"))
include(joinpath(@__DIR__, "made_up.jl"))

digest(run) = string(foldl((h, x) -> hash(x, h), MHD.gather_cells(run.p.mhd, Array(view(run.u, run.p.s[1])));
                           init=UInt(0x5eed)); base=16), ",",
              join((string(foldl((h, x) -> hash(x, h),
                                 MHD.gather_cells(run.p.mhd, Array(stateview(view(run.u, run.p.s[2]),
                                                                             run.p.mhd.sets, i)));
                                 init=UInt(0x5eed)); base=16) for i in 1:5), ",")

function lines_of(r)
    lines = [join(("state", digest(r.run)...), " ")]
    exact = (:t, :ρ1, :ρ2, :α1, :α2, :steps, :resets, :floors)
    for row in r.rows
        push!(lines, "row " * join((string(k, "=", repr(row[k])) for k in exact), " "))
        push!(lines, "~row " * join((string(k, "=", repr(row[k])) for k in keys(row)
                                     if !(k in exact) && k !== :wall), " "))
    end
    return lines
end

function workload(out)
    MPI.Init()
    comm = MPI.COMM_WORLD
    root = MPI.Comm_rank(comm) == 0
    start = joinpath(out, "start.h5")
    b = made_up_start(; comm)
    made_up_save(start, b)
    kw = (; b.table, start, chunk=0.02, cut=1e-6)
    cks = [joinpath(out, "ck$n") for n in 1:3]
    evolve_binary(; kw..., t_end=0.02, checkpoint=cks[1], comm)
    stopped = evolve_binary(; kw..., t_end=0.04, checkpoint=cks[2], restart_from=cks[1], comm,
                            walltime=1e-3, clock=time() - (root ? 1 : 0))
    stopped.done && error("the run did not stop at its walltime")
    r = evolve_binary(; kw..., t_end=0.04, restart_from=cks[2], comm)
    l2 = lines_of(r)
    root || return nothing
    serial = evolve_binary(; kw..., t_end=0.04)
    again = evolve_binary(; kw..., t_end=0.04, restart_from=cks[2])
    again.run.u == serial.run.u || error("the serial run continued from two ranks' " *
                                         "checkpoint is not the serial run")
    for (n, l) in ((2, l2), (0, lines_of(serial)))
        open(io -> foreach(q -> println(io, q), l), joinpath(out, "n$n.txt"), "w")
    end
    return nothing
end
workload(only(ARGS))
