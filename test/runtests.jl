using Test
using TreeAMR
using TreeGRRMHD

# One suite at every thread count: `Pkg.test` does not inherit `-t`, so the
# thread count has to be passed explicitly — see "Commands" in `CLAUDE.md`.
# Every number the suite asserts is expected to be identical at one thread and
# at four. The tier (added 2026-11-08): `full` by default, `quick` and
# `threaded` on GitHub CI; see `tiers.jl`.
include("tiers.jl")
@info "Running the $TEST_TIER tier of the tests on $(Threads.nthreads()) thread(s)"

# The MPI test's `mpiexec` job ("Running distributed" in `CODE.md`), started now where the
# machine has room for it beside the suite, so that its compilation overlaps the files
# below, and run to its end now where it has not; `mpi_tests.jl` collects it. See
# `mpi_jobs.jl`.
include("mpi_jobs.jl")
TEST_TIER === :mpi || start_mpi_job!()
# The thread test's subprocess likewise, where the machine has room for it (`thread_jobs.jl`).
include("thread_jobs.jl")
TEST_TIER === :mpi || start_thread_job!()

# Each file's wall time, compilation included, printed at the end: where the suite's time
# goes, which the full suite on a cluster has to fit in its queue's hour.
const FILE_TIMES = Pair{String,Float64}[]
function timed_include(file)
    t0 = time()
    include(joinpath(@__DIR__, file))
    push!(FILE_TIMES, file => time() - t0)
    return nothing
end

if TEST_TIER === :mpi
    # CI's MPI job: the comparison alone, on a runner of its own.
    @testset "TreeGRRMHD.jl" begin
        include("mpi_tests.jl")
    end
else
@testset "TreeGRRMHD.jl" begin
    # Every test file below is `include`d into this one module, so a top-level
    # name defined in two of them is one name. Julia 1.12 and later — every
    # version this package supports — quietly redefine a `const`, so a
    # collision would pass every run, the later definition replacing the
    # earlier one. (TreeHydro's `TRACKED_1D` reached its `main` that way,
    # caught there only by CI's 1.11 cell, which refused the redefinition.)
    # Checked from the source text, once, before anything is included; the
    # helpers (`tiers.jl`, `recovery_states.jl`, …) are in the same module.
    @testset "No two test files define the same top-level constant" begin
        files = filter(f -> endswith(f, ".jl") && f != "runtests.jl", readdir(@__DIR__))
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

    timed_include("precision_tests.jl")
    # What the resolved releases provide, and which upstream items have
    # landed: before any physics, so that a release that lost a name is
    # found here rather than by a `MethodError` in the middle of a step.
    timed_include("prerequisite_tests.jl")
    # Step 27a: every Cartesian set declares its variables as tensor components (TreeAMR
    # 0.3.6), and TreeAMR derives the keywords a downstream would write by hand.
    timed_include("tensor_components_tests.jl")
    # Step 1: the units, the variables and the 3+1 primitive recovery.
    timed_include("units_tests.jl")
    # The helpers (moved out of the test files 2026-11-08) are included before
    # the first file that uses them; each names its users.
    timed_include("recovery_states.jl")
    timed_include("recovery_tests.jl")
    # Step 2: the pointwise physics. Uses `recovery_states.jl`'s generators.
    timed_include("pointwise_tests.jl")
    # Step 3: the implicit stage solve. Uses `recovery_states.jl`'s generators.
    timed_include("stage_solve_tests.jl")
    # Step 5: the staggered scheme on the mesh, and the 1D smooth waves.
    timed_include("scheme_tests.jl")
    timed_include("wave_study.jl")
    timed_include("wave_tests.jl")
    # Step 6: the shock tubes, the resistive tube and the current sheet, and
    # the atmosphere. Use `prerequisite_tests.jl`'s `IRK`.
    timed_include("shocktube_tests.jl")
    timed_include("resistive_tests.jl")
    timed_include("atmosphere_tests.jl")
    # Stage 3 of the recovery pipeline (2026-10-24): the step cache — warm
    # seeds and reuse inside a step, and what they must not change.
    timed_include("step_cache_tests.jl")
    # Stage 4 (2026-10-30): the two-phase recovery — the fused recovery bit
    # for bit.
    timed_include("two_phase_tests.jl")
    # Step 7: the higher-order reconstructions (uses `wave_study.jl`), and the
    # scheme in two and three dimensions.
    timed_include("reconstruction_tests.jl")
    timed_include("multid_runs.jl")
    timed_include("multid_tests.jl")
    timed_include("multid_cases_tests.jl")
    # Step 8: coarse-fine faces and regridding (both use `multid_runs.jl`'s
    # `md_run` and `refinement_meshes.jl`'s meshes).
    timed_include("refinement_meshes.jl")
    timed_include("refinement_tests.jl")
    timed_include("refinement_cases_tests.jl")
    # TreeAMR's rule of 2026-12-01: every state is unified, the prescribed walls' `du` is
    # the hook's rate, a regrid's state is the fill's. Uses `refinement_meshes.jl`'s `RF`.
    timed_include("unified_tests.jl")
    # Step 23, rung P0: the geometry provider changes nothing — a brick under a one-patch
    # affine atlas (`helpers/affine_box.jl`, a layout for the tests only) is the brick.
    # Uses `recovery_states.jl`'s `rec_allocations`. The uniform metric with a shift of these
    # files and the next two is flat spacetime in linear coordinates
    # (`helpers/linear_minkowski.jl`, a metric for the tests only).
    timed_include("helpers/affine_box.jl")
    timed_include("helpers/linear_minkowski.jl")
    timed_include("geometry_tests.jl")
    # Step 24, rung P1a: the cells on a mapped patch — a brick under a smooth periodic
    # displacement (`helpers/wavy_box.jl`, a layout for the tests only), with no field.
    # Uses `recovery_states.jl`'s `rec_allocations`.
    timed_include("helpers/wavy_box.jl")
    timed_include("mapped_cells_tests.jl")
    # Step 25, rung P1b: the fields on a mapped patch, on the same wavy box. Uses
    # `mapped_cells_tests.jl`'s helpers and `recovery_states.jl`'s `rec_allocations`.
    timed_include("mapped_fields_tests.jl")
    # Step 26, rung P2: the annulus, its glue copied and its circles outer faces under the
    # case's hooks. Uses `mapped_cells_tests.jl`'s and `mapped_fields_tests.jl`'s helpers,
    # `geometry_tests.jl`'s `bits_equal` and `helpers/affine_box.jl`'s `AffineBox`.
    timed_include("annulus_tests.jl")
    # Step 27, rung P3: the cube is the brick — the seven-patch ball under interpolated
    # glues, a block of the cube whose stencils reach no glue against the brick
    # (`cube_brick.jl`'s case and comparison, which `device_tests.jl` makes on a device).
    timed_include("cube_brick.jl")
    timed_include("cube_brick_tests.jl")
    # Step 9: analytic curved backgrounds — the Wald solution and the magnetized Bondi
    # flow on a Kerr-Schild hole, with its interior.
    timed_include("curved_tests.jl")
    # Step 10: the TOV star in the Cowling approximation, on `Analytic(TOVMetric)`; uses
    # `pointwise_tests.jl`'s `ForwardDiff`.
    timed_include("tov_tests.jl")
    # Step 10, round 2: the vertex metric of the coupling contract (redesigned 2026-11-08),
    # through a sampled metric in TreeGH's `ADMMetric` form; uses `tov_tests.jl`'s star.
    timed_include("vertex_metric_tests.jl")
    # Step 11: the matter adapter of the coupling contract (GH-3) and the `flags` verb,
    # without TreeGH; uses `tov_tests.jl`'s star. The coupled runs are `coupled/`'s.
    timed_include("adm_matter_tests.jl")
    # Step 12: the magnetized TOV star on the Cowling metric — the exterior dipole and its
    # continuation, ∇·B, `E·B`, the drift and the stage solve's outcome map.
    timed_include("magnetized_tov_tests.jl")
    # Step 13: the advection of `Yₑ`, and the TOV star on a tabulated EOS (DD2) in cold
    # β-equilibrium; the latter reads a real table, so its testsets run only where
    # `ENTROPYEOS_TABLE_DIR` holds one (`tables.jl`).
    timed_include("ye_advection_tests.jl")
    timed_include("tables.jl")
    timed_include("tabulated_tov_tests.jl")
    # Step 16: the neutrino rates and opacities, pointwise (rung 8a). Uses
    # `recovery_states.jl`'s `rec_allocations`.
    timed_include("neutrino_rates_tests.jl")
    # Step 17: the optical depth on the forest (rung 8b).
    timed_include("optical_depth_tests.jl")
    # Step 18: M0's free-streaming neutrinos, without feedback (rungs 8c, 8d).
    timed_include("m0_tests.jl")
    # Step 19: the neutrinos' feedback on the matter (rungs 8e, 8f). Uses
    # `m0_tests.jl`'s helpers.
    timed_include("neutrino_coupling_tests.jl")
    # Step 20: the star with neutrinos (rung 8g). Uses `optical_depth_tests.jl`'s and
    # `m0_tests.jl`'s helpers, and `tables.jl`'s DD2 gate.
    timed_include("neutrino_star_tests.jl")
    # Step 14: the run bit for bit at another thread count (a subprocess), and on a device,
    # or on the CPU standing in for one (`TREEGRRMHD_TEST_BACKEND`; the file also runs by
    # itself, which is how a device job runs it).
    timed_include("threading_tests.jl")
    timed_include("device_tests.jl")
    # Running distributed: checkpoints and their restarts serially, and the MPI comparison
    # of the job `mpi_jobs.jl` started at the top.
    timed_include("checkpoint_tests.jl")
    timed_include("mpi_tests.jl")
end
end

# The `mpi` tier includes no table file, so it has no list.
(!@isdefined(TABLE_SKIPPED) || isempty(TABLE_SKIPPED)) ||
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
