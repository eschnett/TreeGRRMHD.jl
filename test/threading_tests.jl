# Thread-count independence (step 14), TreeHydro's test.
#
# There is no switch to test. TreeAMR's kernels and reductions thread themselves and place
# every block on the thread that owns it; IMEXRungeKutta's stage arithmetic is elementwise;
# and this package adds no threaded loop of its own. What has to be guarded is the
# invariant that makes that safe to rely on — the answer does not move when the thread
# count does, to the last bit — because nothing else in the suite would notice if it did
# (`CODE.md`, "Precision and devices"). Every assertion here is exact equality, never `≈`:
# roundoff-level agreement is what a reassociated sum gives, and a reassociated sum is
# exactly the bug.

include("thread_workload.jl")
include("thread_jobs.jl")

# The comparison, of the quick tier's part where `quick`: the tube alone
# (`thread_workload.jl`).
function thread_compare(quick)
    reference = thread_digests(; quick)
    # Two chunks and a summary for each run: three, or the tube alone.
    @test length(reference) == (quick ? 1 : 3) * 3
    # A run where the reset fired, a run that regridded, and a run in three dimensions
    # whose stage solve took more than one branch: without them the digests would be a
    # claim about a quiet uniform mesh.
    @test occursin(r"[ (]resets = [1-9]", reference[1])
    quick || @test occursin(r"nregrids=[1-9]", reference[6])
    quick || @test !occursin(r"bits = \(0, \d+, 0, 0, 0, 0, 0, 0, 0\)", reference[7])

    # The subprocess at another thread count, sized by the core budget (`thread_jobs.jl`).
    other = THREAD_OTHER
    lines = thread_job_lines(; quick)
    @test lines == reference
    # Said line by line where they differ, so that a failure names the run and the chunk.
    for (a, b) in zip(lines, reference)
        a == b || @info "digest differs at $other thread(s)" subprocess = a here = b
    end
    return nothing
end

# Guards a reduction partitioned by thread rather than by block, a kernel that writes a
# point another block's thread owns, or a stage combination whose association depends on the
# partition: each would pass every other test in this suite and fail here. The thread count
# is a command-line argument to Julia and cannot change inside a session, so the comparison
# is against a subprocess started at another count. The quick tier runs it on the tube, in
# one dimension; the gate's testset adds the adaptive rotor and the three-dimensional star
# and replaces the quick one, whose run it repeats.
tier_runs(:gate) ||
    @testset "A run is bit-identical across thread counts, in one dimension" begin
        thread_compare(true)
    end

@tier :gate @testset "A run is bit-identical across thread counts" begin
    thread_compare(false)
end
