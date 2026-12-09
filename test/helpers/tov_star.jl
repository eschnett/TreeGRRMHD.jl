# The TOV star of step 10 (rung 4; `tov_tests.jl`), which `vertex_metric_tests.jl` and
# `adm_matter_tests.jl` use too: the standard `K = 100`, `Γ = 2` polytrope, the suite's
# case on it, its static boxes, and a rounding for messages. Moved out of `tov_tests.jl`
# when every test file came to run on its own. A helper, not a test: every test process
# includes it first (`TEST_HELPERS` in `test_groups.jl`); the case is built on first use
# (`computed_once`), so that a process that runs none of the three files does not solve
# the star.

const TV = TreeGRRMHD
const TV_STAR = (; K=100.0, Γ=2.0, ρ_c=1.28e-3)

# The suite's star: `[−16, 16]³` on two roots, whose one box level refines every block, so
# `h = 1` throughout (the default box's coarse-fine faces are the studies'; step 8's tests
# hold the faces themselves).
tv_case() = computed_once(() -> tov_case(Float64; L=16, roots=2), :tv_case)

tv_boxes(f) = tov_boxes!(f, tv_case(); levels=1)

tv3(x) = round(x; sigdigits=3)
