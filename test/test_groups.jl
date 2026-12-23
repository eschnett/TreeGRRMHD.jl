# The test files and the tier of each ("Tests" in CODE.md, TreeAMR's TESTING.md for the
# rules). Every test file runs on its own after the helper files, so any split of them over
# processes is a correct one: the weights below only balance it. The split itself is the
# shared module's (`suite_plan` in TreeAMR's `test/shared/TreeTests.jl`).

# The helper files every test process includes, in this order: `computed_once`, the
# packages every file uses, then what more than one test file builds on. None of them
# computes anything when it is included.
const TEST_HELPERS = ["helpers/computed_once.jl", "helpers/common.jl",
                      "helpers/recovery_states.jl", "helpers/wave_study.jl",
                      "helpers/multid_runs.jl", "helpers/refinement_meshes.jl",
                      "helpers/affine_box.jl", "helpers/linear_minkowski.jl",
                      "helpers/wavy_box.jl", "helpers/mapped_cases.jl",
                      "helpers/cube_brick.jl", "helpers/five_patch_disk.jl", "helpers/balls.jl",
                      "helpers/tov_star.jl", "helpers/tables.jl",
                      "helpers/m0_ball.jl"]

# Every test file in the order a single process runs them, each a `testfile`: its seconds
# alone in a process at one thread, the first tier that runs it, and whether it starts
# subprocesses of its own. A file in the quick tier may still leave testsets to a later
# tier (`@tier`, `@tier_each`). A file's seconds are those of the running tier, since the
# tiers weigh the files very differently: `seconds(quick, gate)`. The quick ones are the
# laptop's (an Apple M3 Pro, no forced bounds checks, each file's time in its group of the
# local run, 2026-12-08), the gate ones the gate's bounds-checked run on Trillium (one process a file,
# 2026-12-08; the MPI comparison's from the gate's own MPI run); both need refreshing only
# when the groups come out badly unbalanced.
seconds(quick, gate) = tier_runs(:gate) ? gate : quick

const TEST_FILES = [testfile("precision_tests", seconds(1, 1)),
                    testfile("prerequisite_tests", seconds(8, 11)),
                    testfile("tensor_components_tests", seconds(5, 9)),
                    testfile("units_tests", seconds(2, 3)),
                    testfile("recovery_tests", seconds(4, 9)),
                    testfile("pointwise_tests", seconds(10, 16)),
                    testfile("stage_solve_tests", seconds(12, 22)),
                    testfile("scheme_tests", seconds(31, 61)),
                    testfile("wave_tests", seconds(39, 91)),
                    testfile("shocktube_tests", seconds(37, 91)),
                    testfile("resistive_tests", seconds(17, 79)),
                    testfile("atmosphere_tests", seconds(1, 64)),
                    testfile("step_cache_tests", seconds(11, 92)),
                    testfile("two_phase_tests", seconds(17, 163)),
                    testfile("reconstruction_tests", seconds(1, 120)),
                    testfile("multid_tests", seconds(29, 207)),
                    testfile("multid_cases_tests", seconds(25, 175), :gate),
                    testfile("refinement_tests", seconds(43, 209)),
                    testfile("refinement_cases_tests", seconds(9, 123)),
                    testfile("unified_tests", seconds(18, 71)),
                    testfile("geometry_tests", seconds(3, 148)),
                    testfile("mapped_cells_tests", seconds(9, 115)),
                    testfile("mapped_fields_tests", seconds(8, 123)),
                    testfile("annulus_tests", seconds(9, 116)),
                    testfile("cube_brick_tests", seconds(54, 20)),
                    testfile("kinked_disk_tests", seconds(30, 80)),
                    testfile("ball_tests", seconds(19, 400)),
                    testfile("curved_tests", seconds(11, 114)),
                    testfile("tov_tests", seconds(28, 76)),
                    testfile("vertex_metric_tests", seconds(4, 197)),
                    testfile("adm_matter_tests", seconds(8, 24)),
                    testfile("magnetized_tov_tests", seconds(1, 344)),
                    testfile("ye_advection_tests", seconds(12, 57)),
                    testfile("tabulated_tov_tests", seconds(0, 120)),
                    testfile("neutrino_rates_tests", seconds(6, 13)),
                    testfile("optical_depth_tests", seconds(5, 16)),
                    testfile("m0_tests", seconds(7, 410)),
                    testfile("neutrino_coupling_tests", seconds(22, 109)),
                    testfile("neutrino_star_tests", seconds(1, 287)),
                    testfile("neutrino_ball_tests", seconds(60, 300)),
                    testfile("device_tests", seconds(12, 401)),
                    testfile("checkpoint_tests", seconds(38, 150)),
                    testfile("threading_tests", seconds(55, 229); spawns=true),
                    testfile("mpi_tests", seconds(42, 270); spawns=true)]

# The cores set aside for the process that runs the two spawning files, where it runs
# beside the groups: the thread-independence test's subprocess of up to four threads, or
# the MPI comparison's ranks (three of up to two threads in the gate tier, two of one in
# the quick), while the test process itself only waits.
const SPAWNING_CORES = 4

# A group lighter than this is not worth a process of its own, which pays the shared
# compilation again (loading the package and the helpers, and the kernels most files
# evaluate).
const GROUP_SECONDS = 60
