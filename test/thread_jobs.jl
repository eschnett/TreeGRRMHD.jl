# The subprocess of the thread test (`threading_tests.jl`), as a helper rather than a test,
# after `mpi_jobs.jl`: `thread_workload.jl` at another thread count, whose digests the test
# compares with its own. It is a second Julia that compiles the three runs, and the suite
# used to wait for it at the test (189 s of the file's 189 s at one thread on Symmetry's
# Zen 2 nodes; step 21). Where the machine has room for it beside the suite, `runtests.jl`
# starts it at the start of the suite and the test collects its output; elsewhere (GitHub's
# four-core runners) the test starts it and waits, as before.

# The other thread count: four, or as many as the machine has (at least two), against one;
# one against more.
const THREAD_OTHER = Threads.nthreads() == 1 ? max(2, min(4, Sys.CPU_THREADS)) : 1

const THREAD_JOB = Ref{Any}(nothing)

# The subprocess, started and not waited for. The *active* project, not `test/`: under
# `Pkg.test` the tests run in a sandbox, and `test/Project.toml` has no manifest of its own.
function launch_thread_job()
    script = joinpath(@__DIR__, "thread_workload.jl")
    project = Base.active_project()
    cmd = `$(Base.julia_cmd()) --threads=$THREAD_OTHER --project=$project $script`
    out, err = IOBuffer(), IOBuffer()
    proc = run(pipeline(cmd; stdout=out, stderr=err); wait=false)
    return (; proc, out, err)
end

# Started beside the suite only where its threads fit beside the suite's with room to spare;
# `TREEGRRMHD_TEST_THREAD_CONCURRENT=0` or `1` decides it by hand.
function thread_concurrent()
    choice = get(ENV, "TREEGRRMHD_TEST_THREAD_CONCURRENT", "")
    choice == "1" && return true
    choice == "0" && return false
    return Sys.CPU_THREADS >= Threads.nthreads() + THREAD_OTHER + 4
end

function start_thread_job!()
    thread_concurrent() || return nothing
    job = launch_thread_job()
    THREAD_JOB[] = job
    atexit(() -> process_running(job.proc) && kill(job.proc))
    return nothing
end

# The subprocess's digest lines: the one started beside the suite, or one started now.
function thread_job_lines()
    job = THREAD_JOB[]
    THREAD_JOB[] = nothing
    job === nothing && (job = launch_thread_job())
    wait(job.proc)
    success(job.proc) ||
        error("the thread workload at $THREAD_OTHER thread(s) failed; its stderr:\n" *
              String(take!(job.err)))
    return split(chomp(String(take!(job.out))), '\n')
end
