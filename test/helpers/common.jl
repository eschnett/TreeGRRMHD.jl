# What every test file may take as given: the packages, and the two modules of the
# package's dependencies the tests name. The suite used to be one list of includes
# into one module, in which each file saw every `using` of the files before it; every
# file now runs on its own after the helper files (TreeAMR's TESTING.md, "Assigning a
# test to a tier"), so what they took from each other is here. A helper, not a test:
# every test process includes it first (`TEST_HELPERS` in `test_groups.jl`).

using Test
using TreeAMR
using TreeGRRMHD

using ForwardDiff
using KernelAbstractions: @kernel, @index, CPU, synchronize
using Random: Xoshiro
import SpacetimeMetrics
using StaticArrays: SVector, SMatrix, SArray
import TreeMultiPatch

# EntropyEOS and IMEXRungeKutta, as the package names them (moved out of
# `prerequisite_tests.jl`, whose names the other files used).
const EOS = TreeGRRMHD.EntropyEOS
const IRK = TreeGRRMHD.IRK

# A value a CPU kernel forms against the same expression on the host (TreeAMR 0.4: the
# CPU's kernels are PoCL's, whose `sin`, `exp`, `log` and `^` round differently from
# Julia's), to rounding: every entry of `a` within `k eps(T)` of `b`'s, relative to the
# largest magnitude among the values compared together (a tuple of results of one point),
# which is the scale a difference of rounded terms is rounded at. Arithmetic alone still
# agrees bit for bit, and a comparison of two kernels' values stays exact ("Precision and
# devices" in `CODE.md`).
function kernel_rounding(a, b; k=64)
    va, vb = collect(Iterators.flatten(a)), collect(Iterators.flatten(b))
    length(va) == length(vb) || return false
    T = eltype(vb)
    scale = maximum(abs, vb; init=zero(T))
    return all(((x, y),) -> isequal(x, y) || abs(x - y) ≤ k * eps(T) * scale, zip(va, vb))
end

# A solve a CPU kernel runs against the same solve on the host (TreeAMR 0.4): PoCL's math
# library rounds apart from Julia's, and an iteration that stops at its tolerance carries
# such a difference to the tolerance's scale, while a cell within rounding of a branch's
# threshold (the entropy's floor, the fixed point's switch to Newton) takes the other
# branch. So the cells whose `kflags` differ from `hflags` (flags and iteration counts) are
# at most one in 32, and every other cell's values agree to `k tol` of its largest
# magnitude (NaN where both are). `worst` is that largest difference, in units of `tol`.
function solve_agrees(kvals, hvals, kflags, hflags, tol; k=SOLVE_K)
    n = length(hvals)
    length(kvals) == n == length(kflags) == length(hflags) || return (; ok=false, differ=n, worst=Inf)
    differ = count(i -> kflags[i] != hflags[i], 1:n)
    worst = 0.0
    for i in 1:n
        kflags[i] == hflags[i] || continue
        va, vb = collect(Iterators.flatten(kvals[i])), collect(Iterators.flatten(hvals[i]))
        scale = maximum(v -> isnan(v) ? 0.0 : abs(Float64(v)), vb; init=0.0)
        for (x, y) in zip(va, vb)
            isequal(x, y) && continue
            d = abs(Float64(x) - Float64(y)) / (Float64(tol) * max(scale, floatmin(Float64)))
            worst = max(worst, isnan(d) ? Inf : d)
        end
    end
    return (; ok=differ ≤ max(1, n ÷ 32) && worst ≤ k, differ, worst)
end
# Measured on a Trillium node and on the laptop: see "Tests" in `CODE.md`.
const SOLVE_K = 1000
