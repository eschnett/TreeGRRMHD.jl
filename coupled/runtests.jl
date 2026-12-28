# The coupled suite of step 11: TreeGRRMHD's matter on TreeGeneralizedHarmonic's spacetime,
# through `tov_coupled.jl`, the script. It runs in this directory's environment, which
# loads TreeGH beside this checkout (`Project.toml`), never in the package's own suite:
#
#     julia --project=coupled -e 'using Pkg; Pkg.instantiate()'
#     julia --project=coupled coupled/runtests.jl
#
# with `-t 4` and `--check-bounds=yes` as for the package's suite (`CLAUDE.md`,
# "Commands"). It has no tiers: every testset runs. It shares the package suite's
# `computed_once` and the tables' gate (`test/helpers/`).

using Test
using TreeAMR
using StaticArrays

include(joinpath(@__DIR__, "..", "test", "helpers", "computed_once.jl"))
@info "Running the coupled tests on $(Threads.nthreads()) thread(s)"

include(joinpath(@__DIR__, "tov_coupled.jl"))

@testset "TreeGRRMHD coupled to TreeGeneralizedHarmonic" begin
    include("prerequisite_tests.jl")
    include("coupled_tests.jl")
    # Step 30, rung P6: the coupled star on TreeGH's thirteen-patch ball.
    include("ball_tests.jl")
    # TreeGH's gauge by name, on the brick and on the ball.
    include("gauge_tests.jl")
    # Step 36, rungs 9b and 9c: the harmonic star at rest and moving under `H ≡ 0`.
    include("moving_tests.jl")
    # Step 13: the tabulated star (DD2) in the evolved spacetime, where
    # `ENTROPYEOS_TABLE_DIR` holds the table (`test/helpers/tables.jl`).
    include(joinpath(@__DIR__, "..", "test", "helpers", "tables.jl"))
    include("tabulated_tests.jl")
    # Running distributed: the coupled star on a device (the CPU standing in unless
    # `TREEGRRMHD_TEST_BACKEND` names one), and at two MPI ranks against one.
    include("device_tests.jl")
    include("mpi_tests.jl")
end

isempty(TABLE_SKIPPED) ||
    @info "without DD2 under ENTROPYEOS_TABLE_DIR, $(length(TABLE_SKIPPED)) testsets were " *
          "left out:\n  " * join(first.(TABLE_SKIPPED), "\n  ")
