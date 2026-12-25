# The test suite (TreeAMR's TESTING.md has the rules; "Tests" in CODE.md what is in which
# tier). With no arguments it runs the files of this run's tier, `TREEGRRMHD_TEST_TIER`
# (`quick` unless set; `gate`, `full`), split over as many processes as the core budget
# allows, `TREE_TEST_CORES` (3 unless set), holding the machine-wide test lock. With test
# file names as arguments it runs those, in this process:
#
#     julia --project=test test/runtests.jl wave_tests multid_tests
#
# which is also how each process of the suite is started. `--plain` and `--subprocesses`
# narrow the suite to the files that start no subprocess of their own, or to the two that
# do (the thread-independence test and the MPI comparison): the halves CI runs as separate
# jobs. `--shard=k/n` keeps the `k`th of `n` shares of the plain files, by weight, which is
# how CI splits the plain half over jobs. `TREE_TEST_VERBOSE=1` prints every testset's
# time.
#
# The suite is expected to pass, with identical numbers, at any thread count. `Pkg.test`
# does not inherit `-t`, so the thread count has to be passed explicitly (`CLAUDE.md`).
#
# The shared test code, `TreeTests`, comes from the TreeAMR this suite tests against, which
# ships its `test/` directory. Until the suite took its tiers it was one process including
# every file in order, `full` by default, with tiers of its own (`HISTORY.md`).

using Test
using TreeAMR

include(joinpath(pkgdir(TreeAMR), "test", "shared", "TreeTests.jl"))
using .TreeTests

const TIER = set_tier!("TreeGRRMHD")
include("test_groups.jl")

const VERBOSE = get(ENV, "TREE_TEST_VERBOSE", "") == "1"

const START = time()
const PASSED = Ref(false)

const OPTIONS = filter(startswith("--"), ARGS)
const NAMED = filter(!startswith("--"), ARGS)
const SHARD = let s = filter(startswith("--shard="), OPTIONS)
    isempty(s) ? nothing : Tuple(parse.(Int, split(chop(only(s); head=8, tail=0), '/')))
end
all(o -> o in ("--plain", "--subprocesses") || startswith(o, "--shard="), OPTIONS) &&
    (SHARD === nothing || 1 <= SHARD[1] <= SHARD[2]) ||
    throw(ArgumentError("the options are --plain (the files that start no subprocess), " *
                        "--subprocesses (the two that do) and --shard=k/n (the kth of " *
                        "n shares of the plain files); got " * join(OPTIONS, " ")))

# The quick tier's host code is compiled without optimization (`-O0`): most of the tier's time
# was LLVM optimizing host code that runs once. A kernel is optimized as ever, since
# GPUCompiler has an optimization level of its own, so what the tier tests of the scheme is
# the same device code; the gate and the full tier run the host code at Julia's default. The
# level cannot change inside a process, and the suite's processes take this one's, so the
# suite starts itself again and waits ("What the quick tier's time is" in `CODE.md`,
# "Tests"). A file named on the command line runs at the level it is given.
if isempty(NAMED) && !tier_runs(:gate) && Base.JLOptions().opt_level == 2
    threads = "$(Threads.nthreads()),$(Threads.nthreads(:interactive))"
    again = run(pipeline(`$(Base.julia_cmd()) -O0 --threads=$threads
                          --project=$(Base.active_project()) $(@__FILE__) $ARGS`;
                         stdout=stdout, stderr=stderr); wait=false)
    atexit(() -> process_running(again) && kill(again))
    wait(again)
    exit(success(again) ? 0 : 1)
end

# The `k`th of `n` shares of `files`, by weight: the heaviest first, each to the lightest
# share so far, as `suite_plan` packs its groups.
function shard_files(files, (k, n))
    loads = zeros(Int, n)
    owner = zeros(Int, length(files))
    for i in sortperm([f.seconds for f in files]; rev=true, alg=MergeSort)
        owner[i] = argmin(loads)
        loads[owner[i]] += files[i].seconds
    end
    return files[owner .== k]
end

# The top-level constants the test files and the helpers define, each with the files that
# define it. A process includes several test files into one module, so a top-level name
# defined in two of them is one name, and Julia 1.12 and later quietly redefine a `const`:
# a collision would pass every run in which the two files share no process, and change a
# result in one in which they do. (TreeHydro's `TRACKED_1D` reached its `main` that way.)
# Checked from the source text, which needs neither the package nor the helpers.
function duplicated_constants(dir)
    files = [filter(f -> endswith(f, ".jl") && f != "runtests.jl", readdir(dir));
             joinpath.("helpers", filter(endswith(".jl"), readdir(joinpath(dir, "helpers"))))]
    defined = Dict{String,Vector{String}}()
    for f in files, line in eachline(joinpath(dir, f))
        m = match(r"^const\s+([^\s=]+)", line)
        m === nothing || push!(get!(defined, m.captures[1], String[]), f)
    end
    return sort([name => fs for (name, fs) in defined if length(fs) > 1])
end

if isempty(NAMED)
    # The suite: this process starts the others and waits for them.
    const FILES = let files = filter(f -> f.spawns ? !("--plain" in OPTIONS) :
                                          !("--subprocesses" in OPTIONS),
                                     tier_files(TEST_FILES))
        SHARD === nothing ? files :
        [shard_files(filter(f -> !f.spawns, files), SHARD); filter(f -> f.spawns, files)]
    end
    const PLAN = suite_plan(FILES; spawning_cores=SPAWNING_CORES,
                            group_seconds=GROUP_SECONDS)
    const NPROCESSES = suite_processes(PLAN)
    @info "Running the $TIER tier of the tests in $(length(PLAN.groups)) process(es) " *
          "of $(PLAN.threads) thread(s), on a budget of $(PLAN.budget) cores"
    try
        with_test_lock() do
            @testset "TreeGRRMHD.jl" begin
                @testset "Every test file is in a tier" begin
                    # A file that `TEST_FILES` does not name runs in no tier, and nothing
                    # else would notice.
                    @test isempty(unlisted_test_files(TEST_FILES, @__DIR__))
                end
                @testset "No two test files define the same top-level constant" begin
                    duplicates = duplicated_constants(@__DIR__)
                    @test isempty(duplicates)
                    isempty(duplicates) || @info "duplicated top-level constants" duplicates
                end
                run_suite(PLAN, @__FILE__)
            end
        end
        PASSED[] = true
    finally
        report_left_out(; files=left_out_files(TEST_FILES))
        println("\nAt most $NPROCESSES test process(es) at a time.")
        report_outcome("TreeGRRMHD", PASSED[], time() - START)
    end
else
    foreach(f -> include(joinpath(@__DIR__, f)), TEST_HELPERS)

    const SELECTED = selected_test_files(TEST_FILES, NAMED)
    @info "Running $(length(SELECTED)) test file(s) in the $TIER tier on " *
          "$(Threads.nthreads()) thread(s)"

    try
        with_test_lock() do
            @testset verbose = VERBOSE "TreeGRRMHD.jl" begin
                for file in SELECTED
                    timed(file) do
                        include(joinpath(@__DIR__, "$file.jl"))
                    end
                end
            end
        end
        PASSED[] = true
    finally
        report_times()
        report_left_out()
        # The testsets that read a real table, left out where `ENTROPYEOS_TABLE_DIR`
        # holds none (`helpers/tables.jl`): a green tick claims no more than it ran.
        isempty(TABLE_SKIPPED) ||
            println("\nWithout DD2 under ENTROPYEOS_TABLE_DIR, $(length(TABLE_SKIPPED)) ",
                    "testset(s) were left out:\n  ", join(first.(TABLE_SKIPPED), "\n  "))
        report_outcome("TreeGRRMHD", PASSED[], time() - START)
    end
end
