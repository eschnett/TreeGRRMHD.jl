# The subprocess of the thread test (`threading_tests.jl`), as a helper of that file alone:
# `thread_workload.jl` at another thread count, whose digests the test compares with its
# own. The test computes its own digests first and then waits for the subprocess, so that
# while the subprocess runs the test process only waits. `threading_tests.jl` is a file
# that spawns (`test/test_groups.jl`): the suite runs it in a process of its own, beside
# the groups where the core budget has room for its subprocess and after them where it has
# not (`suite_plan`, TreeAMR's TESTING.md). Until the suite took those tiers the subprocess
# started at the top of a one-process suite where the machine had room for it.

# The other thread count, sized by the core budget and not by the machine: four, or the
# budget if smaller (at least two), against one; one against more.
const THREAD_OTHER = Threads.nthreads() == 1 ? clamp(core_budget(), 2, 4) : 1

# The subprocess's digest lines, of the quick tier's part where `quick`. The *active*
# project, not `test/`: under `Pkg.test` the tests run in a sandbox.
function thread_job_lines(; quick::Bool=false)
    script = joinpath(@__DIR__, "thread_workload.jl")
    project = Base.active_project()
    cmd = `$(Base.julia_cmd()) --threads=$THREAD_OTHER --project=$project $script
           $(quick ? ["quick"] : String[])`
    out, err = IOBuffer(), IOBuffer()
    proc = run(pipeline(cmd; stdout=out, stderr=err); wait=false)
    atexit(() -> process_running(proc) && kill(proc))
    wait(proc)
    success(proc) ||
        error("the thread workload at $THREAD_OTHER thread(s) failed; its stderr:\n" *
              String(take!(err)))
    return split(chomp(String(take!(out))), '\n')
end
