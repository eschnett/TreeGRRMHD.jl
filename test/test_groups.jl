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
# bounds-checked quick tier's, as GitHub runs it, whose budget is the tightest: each file's
# time in its group of three on a Symmetry node (AMD EPYC 7532) with PoCL's cache warm and
# the host code at `-O0`, 2026-12-24. The gate ones are the gate's bounds-checked run on the
# same kind of node, 2026-12-22, one process a file, the cache warm (the MPI comparison's the
# gate's own MPI run on Trillium, 2026-12-08). Both need refreshing only when the groups come
# out badly unbalanced.
seconds(quick, gate) = tier_runs(:gate) ? gate : quick

const TEST_FILES = [testfile("precision_tests", seconds(1, 2)),
                    testfile("prerequisite_tests", seconds(13, 26)),
                    testfile("tensor_components_tests", seconds(14, 27)),
                    testfile("units_tests", seconds(2, 5)),
                    testfile("recovery_tests", seconds(9, 51)),
                    testfile("pointwise_tests", seconds(19, 34)),
                    testfile("stage_solve_tests", seconds(21, 48)),
                    testfile("scheme_tests", seconds(50, 133)),
                    testfile("wave_tests", seconds(74, 190)),
                    testfile("shocktube_tests", seconds(50, 186)),
                    testfile("resistive_tests", seconds(19, 171)),
                    testfile("atmosphere_tests", seconds(4, 131)),
                    testfile("step_cache_tests", seconds(10, 202)),
                    testfile("two_phase_tests", seconds(56, 345)),
                    testfile("reconstruction_tests", seconds(13, 183)),
                    testfile("multid_tests", seconds(55, 443)),
                    testfile("multid_cases_tests", seconds(25, 381), :gate),
                    testfile("refinement_tests", seconds(100, 418)),
                    testfile("refinement_cases_tests", seconds(15, 261)),
                    testfile("unified_tests", seconds(22, 142)),
                    testfile("geometry_tests", seconds(7, 319)),
                    testfile("mapped_cells_tests", seconds(19, 263)),
                    testfile("mapped_fields_tests", seconds(16, 272)),
                    testfile("annulus_tests", seconds(26, 261)),
                    testfile("cube_brick_tests", seconds(72, 158)),
                    testfile("kinked_disk_tests", seconds(36, 350)),
                    testfile("ball_tests", seconds(22, 913)),
                    testfile("curved_tests", seconds(14, 241)),
                    testfile("tov_tests", seconds(56, 150)),
                    testfile("moving_star_tests", seconds(50, 350)),
                    testfile("vertex_metric_tests", seconds(11, 216)),
                    testfile("adm_matter_tests", seconds(59, 107)),
                    testfile("magnetized_tov_tests", seconds(3, 89)),
                    testfile("ye_advection_tests", seconds(7, 113)),
                    testfile("sampled_start_tests", seconds(60, 210)),
                    testfile("tabulated_tov_tests", seconds(0, 308)),
                    testfile("neutrino_rates_tests", seconds(10, 26)),
                    testfile("optical_depth_tests", seconds(11, 25)),
                    testfile("m0_tests", seconds(43, 280)),
                    testfile("neutrino_coupling_tests", seconds(9, 214)),
                    testfile("neutrino_star_tests", seconds(4, 615)),
                    testfile("neutrino_ball_tests", seconds(46, 400)),
                    testfile("device_tests", seconds(17, 516)),
                    testfile("checkpoint_tests", seconds(52, 307)),
                    testfile("threading_tests", seconds(108, 474); spawns=true),
                    testfile("mpi_tests", seconds(81, 270); spawns=true)]

# The cores set aside for the process that runs the two spawning files, where it runs
# beside the groups: the thread-independence test's subprocess of up to four threads, or
# the MPI comparison's ranks (three of up to two threads in the gate tier, two of one in
# the quick), while the test process itself only waits.
const SPAWNING_CORES = 4

# A group lighter than this is not worth a process of its own, which pays the shared
# compilation again (loading the package and the helpers, and the kernels most files
# evaluate).
const GROUP_SECONDS = 60
