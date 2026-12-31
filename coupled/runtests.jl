# The coupled suite of step 11: TreeGRRMHD's matter on TreeGeneralizedHarmonic's spacetime,
# through `tov_coupled.jl`, the script. It runs in this directory's environment, which
# loads TreeGH beside this checkout (`Project.toml`), never in the package's own suite:
#
#     julia --project=coupled -e 'using Pkg; Pkg.instantiate()'
#     julia --project=coupled coupled/runtests.jl
#
# with `-t 4` and `--check-bounds=yes` as for the package's suite (`CLAUDE.md`,
# "Commands"). It has no tiers: every testset runs, or those of the files named as arguments
# (`coupled/runtests.jl ball_tests gauge_tests`). It shares the package suite's
# `computed_once` and the tables' gate (`test/helpers/`).

using Test
using TreeAMR
using StaticArrays

include(joinpath(@__DIR__, "..", "test", "helpers", "computed_once.jl"))
@info "Running the coupled tests on $(Threads.nthreads()) thread(s)"

include(joinpath(@__DIR__, "tov_coupled.jl"))

include(joinpath(@__DIR__, "..", "test", "helpers", "tables.jl"))

const COUPLED_FILES = [
    "prerequisite_tests", "coupled_tests",
    "ball_tests",       # step 30, rung P6: the coupled star on TreeGH's thirteen-patch ball
    "gauge_tests",      # TreeGH's gauge by name, on the brick and on the ball
    "moving_tests",     # step 36, rungs 9b and 9c: the harmonic star at rest and moving
    "tabulated_tests",  # step 13: the DD2 star, where `ENTROPYEOS_TABLE_DIR` holds the table
    "device_tests",     # on a device (the CPU unless `TREEGRRMHD_TEST_BACKEND` names one)
    "mpi_tests",        # at two MPI ranks against one
]
const SELECTED = isempty(ARGS) ? COUPLED_FILES : ARGS
issubset(SELECTED, COUPLED_FILES) ||
    error("unknown test files $(setdiff(SELECTED, COUPLED_FILES)); there are $COUPLED_FILES")

# The files use each other's definitions, so every one is included, and one that is not
# selected without its testsets.
has_testset(x) = x isa Expr && (x.head === :macrocall && x.args[1] === Symbol("@testset") ||
                                any(has_testset, x.args))
without_testsets(x) = has_testset(x) ? nothing : x

@testset "TreeGRRMHD coupled to TreeGeneralizedHarmonic" begin
    for f in COUPLED_FILES
        if f in SELECTED
            t = @elapsed include(f * ".jl")
            println("$f: $(round(t; digits=1)) s")
            flush(stdout)
        else
            include(without_testsets, f * ".jl")
        end
    end
end

isempty(TABLE_SKIPPED) ||
    @info "without DD2 under ENTROPYEOS_TABLE_DIR, $(length(TABLE_SKIPPED)) testsets were " *
          "left out:\n  " * join(first.(TABLE_SKIPPED), "\n  ")
