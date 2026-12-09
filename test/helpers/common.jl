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
