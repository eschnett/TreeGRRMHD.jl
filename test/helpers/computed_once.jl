# A value computed on first use and kept for the testsets after it: the runs that
# several testsets of one file read. A top-level `const` would compute it while
# the file is included, whatever the tier left out. A helper, not a test: every
# test process includes it first (`TEST_HELPERS` in `test_groups.jl`), and so do
# `device_tests.jl` when it runs by itself and the coupled suite. Moved out of
# `tiers.jl` when the suite took TreeAMR's tiers.
#
# `f` is called behind an inference barrier, so that it is inferred alone, at run
# time, for the types it captured and not for their values: run alone, a test file
# whose `get!(f, COMPUTED_ONCE, key)` handed inference a closure around a study did
# not finish inferring in hours (Julia 1.13; `reconstruction_tests.jl`, whose study
# took 30 s called directly; the suite of one process had inferred it before).

const COMPUTED_ONCE = Dict{Any,Any}()

function computed_once(@nospecialize(f), key)
    haskey(COMPUTED_ONCE, key) && return COMPUTED_ONCE[key]
    return COMPUTED_ONCE[key] = Base.inferencebarrier(f)()
end
