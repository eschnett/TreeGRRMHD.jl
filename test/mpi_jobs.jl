# The `mpiexec` job of the MPI test ("Running distributed" in `CODE.md`), as a helper of
# `mpi_tests.jl` alone. TreeGeneralizedHarmonic's `test/mpi_jobs.jl` is the pattern, and
# TreeHydro's and TreeAMR's before it.
#
# The job runs `mpi_workload.jl` under `mpiexec` and is compilation-bound: the ranks
# compiling the driver, in one dimension for the quick part and in one, two and three for
# the whole. It starts in `mpi_tests.jl`, which is a file that spawns (`test/test_groups.jl`):
# the suite runs it in a process of its own, beside the groups where the core budget has
# room for its ranks and after them where it has not (`suite_plan`, TreeAMR's TESTING.md),
# while the test process only waits. Until the suite took those tiers the job started at the
# top of a one-process suite and was collected at its end, three ranks of two threads, and
# where the machine had less than 16 GB it was skipped; the core budget decides now.

using MPI: MPI

const MPI_WORKLOAD = joinpath(@__DIR__, "mpi_workload.jl")

# The ranks of a workload: three for the whole of it, two for the quick tier's part.
mpi_ranks(mode) = mode === :quick ? 2 : 3

# The threads of each rank: two where the cores set aside for the spawning files
# (`SPAWNING_CORES`, within the budget) hold two per rank, else one.
# `TREEGRRMHD_TEST_MPI_THREADS` sets them by hand, as the gate's MPI run does (two).
function mpi_threads(mode)
    choice = get(ENV, "TREEGRRMHD_TEST_MPI_THREADS", "")
    isempty(choice) || return parse(Int, choice)
    return clamp(min(core_budget(), SPAWNING_CORES) ÷ mpi_ranks(mode), 1, 2)
end

# Whether the job may run: its ranks, two in the quick tier and three beyond, must fit the
# core budget. `TREEGRRMHD_TEST_MPI=1` or `0` decides it by hand — `0` for a runner whose
# memory cannot hold three ranks of a few GB (a 7 GB macOS runner, CI's scheduled run).
function mpi_runnable(mode)
    choice = get(ENV, "TREEGRRMHD_TEST_MPI", "")
    choice == "1" && return true
    choice == "0" && return false
    return core_budget() >= mpi_ranks(mode)
end

# The workload under `mpiexec`, started and not waited for. The command is built from
# `MPI.mpiexec()` with its environment set on it: interpolating `mpiexec()` into a larger
# command drops the library paths it carries (TreeAMR's finding). The *active* project, not
# `test/`: under `Pkg.test` the tests run in a sandbox.
function launch_mpi_workload(mode; timeout=3600)
    out = mktempdir()
    n, threads = mpi_ranks(mode), mpi_threads(mode)
    mpi = MPI.mpiexec()
    project = Base.active_project()
    cmd = `$mpi -n $n $(Base.julia_cmd()) --threads=$threads --project=$project
           $MPI_WORKLOAD $out $mode`
    err = IOBuffer()
    proc = run(pipeline(setenv(cmd, mpi.env); stdout=devnull, stderr=err); wait=false)
    atexit(() -> process_running(proc) && kill(proc))
    return (; proc, out, n, threads, err, start=time(), timeout)
end

# The job's files of lines, `n0.txt` to `n$n.txt`, with the deadline from its start: a rank
# waiting for a message never sent would otherwise hang the suite.
function finish_mpi_workload(job)
    (; proc, out, n, threads, err, start, timeout) = job
    left = max(1.0, timeout - (time() - start))
    if timedwait(() -> process_exited(proc), left) !== :ok
        kill(proc)
        error("the MPI workload did not finish in $timeout s; its stderr:\n" *
              String(take!(err)))
    end
    success(proc) || error("the MPI workload failed; its stderr:\n" * String(take!(err)))
    # Its own wall time (from `MPI.Init`).
    took = strip(read(joinpath(out, "elapsed.txt"), String))
    @info "the MPI workload at $n ranks of $threads thread(s) took $took s"
    return Dict(k => readlines(joinpath(out, "n$k.txt")) for k in 0:n)
end
