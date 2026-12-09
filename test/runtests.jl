using Test
using TreeAMR
using TreeGRRMHD

# One suite at every thread count: `Pkg.test` does not inherit `-t`, so the
# thread count has to be passed explicitly — see "Commands" in `CLAUDE.md`.
# Every number the suite asserts is expected to be identical at one thread and
# at four. The tier (added 2026-11-08): `full` by default, `quick` and
# `threaded` on GitHub CI; see `tiers.jl`.
#
# With test file names as arguments it runs those alone, after the helpers:
#
#     julia --project=test test/runtests.jl wave_tests multid_tests
#
# Every test file runs on its own after the helper files, which hold what more
# than one file uses.
include("tiers.jl")
@info "Running the $TEST_TIER tier of the tests on $(Threads.nthreads()) thread(s)"

# The helper files, in this order: none of them computes anything when it is included.
const TEST_HELPERS = ["helpers/common.jl", "helpers/recovery_states.jl",
                      "helpers/wave_study.jl", "helpers/multid_runs.jl",
                      "helpers/refinement_meshes.jl", "helpers/affine_box.jl",
                      "helpers/linear_minkowski.jl", "helpers/wavy_box.jl",
                      "helpers/mapped_cases.jl", "helpers/cube_brick.jl",
                      "helpers/tov_star.jl", "helpers/tables.jl", "helpers/m0_ball.jl"]
foreach(f -> include(joinpath(@__DIR__, f)), TEST_HELPERS)

# Every test file, in the order the whole suite runs them.
const TEST_FILES = ["precision_tests", "prerequisite_tests", "tensor_components_tests",
                    "units_tests", "recovery_tests", "pointwise_tests",
                    "stage_solve_tests", "scheme_tests", "wave_tests", "shocktube_tests",
                    "resistive_tests", "atmosphere_tests", "step_cache_tests",
                    "two_phase_tests", "reconstruction_tests", "multid_tests",
                    "multid_cases_tests", "refinement_tests", "refinement_cases_tests",
                    "unified_tests", "geometry_tests", "mapped_cells_tests",
                    "mapped_fields_tests", "annulus_tests", "cube_brick_tests",
                    "curved_tests", "tov_tests", "vertex_metric_tests",
                    "adm_matter_tests", "magnetized_tov_tests", "ye_advection_tests",
                    "tabulated_tov_tests", "neutrino_rates_tests", "optical_depth_tests",
                    "m0_tests", "neutrino_coupling_tests", "neutrino_star_tests",
                    "threading_tests", "device_tests", "checkpoint_tests", "mpi_tests"]
const NAMED = [replace(basename(a), r"\.jl$" => "") for a in ARGS]
for n in NAMED
    n in TEST_FILES || throw(ArgumentError("$n is not a test file of this suite"))
end
const SELECTED = TEST_TIER === :mpi ? ["mpi_tests"] : isempty(NAMED) ? TEST_FILES : NAMED

# The MPI test's `mpiexec` job ("Running distributed" in `CODE.md`), started now where the
# machine has room for it beside the suite, so that its compilation overlaps the files
# below, and run to its end now where it has not; `mpi_tests.jl` collects it. See
# `mpi_jobs.jl`. Only for the whole suite: a file run alone starts its own.
include("mpi_jobs.jl")
isempty(NAMED) && TEST_TIER !== :mpi && start_mpi_job!()
# The thread test's subprocess likewise, where the machine has room for it (`thread_jobs.jl`).
include("thread_jobs.jl")
isempty(NAMED) && TEST_TIER !== :mpi && start_thread_job!()

# Each file's wall time, compilation included, printed at the end: where the suite's time
# goes, which the full suite on a cluster has to fit in its queue's hour.
const FILE_TIMES = Pair{String,Float64}[]
function timed_include(file)
    t0 = time()
    include(joinpath(@__DIR__, file))
    push!(FILE_TIMES, file => time() - t0)
    return nothing
end

@testset "TreeGRRMHD.jl" begin
    # Every test file below is `include`d into this one module, so a top-level
    # name defined in two of them is one name. Julia 1.12 and later — every
    # version this package supports — quietly redefine a `const`, so a
    # collision would pass every run, the later definition replacing the
    # earlier one. (TreeHydro's `TRACKED_1D` reached its `main` that way,
    # caught there only by CI's 1.11 cell, which refused the redefinition.)
    # Checked from the source text, once, before anything is included; the
    # helpers (`tiers.jl`, `helpers/`, …) are in the same module.
    @testset "No two test files define the same top-level constant" begin
        files = [filter(f -> endswith(f, ".jl") && f != "runtests.jl", readdir(@__DIR__));
                 joinpath.("helpers", filter(endswith(".jl"),
                                             readdir(joinpath(@__DIR__, "helpers"))))]
        defined = Dict{String,Vector{String}}()
        for f in files, line in eachline(joinpath(@__DIR__, f))
            m = match(r"^const\s+([^\s=]+)", line)
            m === nothing && continue
            push!(get!(defined, m.captures[1], String[]), f)
        end
        duplicates = sort([name => fs for (name, fs) in defined if length(fs) > 1])
        @test isempty(duplicates)
        isempty(duplicates) || @info "duplicated top-level constants" duplicates
    end
    foreach(f -> timed_include("$f.jl"), SELECTED)
end

isempty(TABLE_SKIPPED) ||
    @info "without DD2 under ENTROPYEOS_TABLE_DIR, $(length(TABLE_SKIPPED)) testsets were " *
          "left out:\n  " * join(first.(TABLE_SKIPPED), "\n  ")
isempty(TIER_SKIPPED) ||
    @info "the $TEST_TIER tier left out $(length(TIER_SKIPPED)) testsets " *
          "(TREEGRRMHD_TEST_TIER=full runs them):\n  " *
          join(("$name ($marker)" for (name, marker) in TIER_SKIPPED), "\n  ")
isempty(FILE_TIMES) ||
    @info "the files' wall times, longest first (of $(round(sum(last, FILE_TIMES); digits=1)) s):" *
          join(("\n  " * rpad(f, 30) * string(round(t; digits=1)) * " s"
                for (f, t) in sort(FILE_TIMES; by=last, rev=true)))
