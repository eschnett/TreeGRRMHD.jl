# Step 28, rung P4 of "Every patch: the ladder" in `CODE.md`: a kinked glue in 2D, on the
# five-patch disk (`helpers/five_patch_disk.jl`, MP-1's workaround), a square in four
# shells whose every glue between two patches is kinked and whose square has four patch
# corners. Every set builds under `glue = :interpolate`, the staggered sets as AMR-16's
# chart groups (TreeAMR 0.3.9); `W` carries the cells' `𝔅ⁱ` and `A_i` across a kinked glue,
# and the pass after its fill writes the faces and edges beyond it ("Across a glue"); the
# fluxes and the EMFs are unified across the glues as their groups ("Conservation across
# a glue"). The circle is an outer face under the case's hooks, every potential static
# (AMR-21). Uses `helpers/mapped_cases.jl`'s `MFUniform`, `MCPlaneWave`, `MCNoPotential`,
# `MC_GAS` and `mc_rates`.

using TreeMultiPatch: layout_forest
using StaticArrays: SVector

const KD = TreeGRRMHD
const KD_DISK = FivePatchDisk(1.0, 2.5, (2, 1))

# A uniform ideal state with the background field `𝔅̄ = (0.3, −0.2, 0.25)` and a flow along
# it, so that `E = 0` and the potential is zero: in through one half of the circle and out
# through the other.
function kd_uniform_case(layout)
    B = SVector(0.3, -0.2, 0.25)
    v = 0.4 * B / sqrt(sum(B .^ 2))
    m = KD.point_metric(Flat(), 0.0, SVector(0.0, 0.0, 0.0))
    s = KD.EntropyEOS.polytropic_entropy(MC_GAS, 1.0)
    return MHDCase(Float64, Val(2); fields=MFUniform(1.0, v, s, KD.ideal_E(m, v, B), B),
                   potential=MCNoPotential(), eos=MC_GAS,
                   KD.recovery_options(MC_GAS, 1e-9)..., model=IdealConductor(), 𝔅̄=B,
                   periodic=false, static_potential=true,
                   extents=((-2.5, 2.5), (-2.5, 2.5)), roots=(1, 1), layout)
end

kd_problem(case, layout; N=8, kwargs...) =
    MHDProblem(mhd_fields(Float64, layout_forest(Float64, layout; N); layout,
                          glue=:interpolate), case; limiter=:mc, kwargs...)

@testset "The five-patch disk builds every set, its glues kinked, its staggered sets grouped" begin
    # Guards the layout and the sets on it: a glue `kinked_faces` takes for a smooth one
    # (the pass would not run there) or a smooth one for kinked, `W` without the slots the
    # pass reads, a staggered set left out of its group (TreeAMR refuses it across a glue
    # that exchanges axes), and an initial state that is not unified across the glues.
    forest = layout_forest(Float64, KD_DISK; N=8)
    f = mhd_fields(Float64, forest; layout=KD_DISK, glue=:interpolate)
    @test KD.has_kinked_glue(KD_DISK) && !KD.has_kinked_glue(nothing)
    @test f.W.nvars == KD.NW_KINKED
    @test length(f.AG) == 2 && length(f.FG) == 2 && length(f.EG) == 2
    case = kd_uniform_case(KD_DISK)
    p = MHDProblem(f, case; limiter=:mc)
    @test nblocks(p.f.U) == 12
    kinked = Array(p.kinked)
    pa = Array(p.patches)
    # On `(2, 1)` roots every block lies at a glue: each of the square's four on two of
    # its sides, each shell block on its inner face and on one side; none on the circle,
    # an outer face.
    @test count(b -> pa[b] == 1, eachindex(pa)) == 4
    @test all(b -> count(d -> any(kinked[b][d]), 1:2) == 2, eachindex(pa))
    @test all(b -> pa[b] == 1 || !kinked[b][first(KD.TreeMultiPatch.radial_dimension(
                                                KD_DISK, pa[b]))][2], eachindex(pa))
    u = exact_state(p, case, 0.0)
    @test isunified(u, KD.state_sets(p), KD.state_schedules(p))
end

@testset "A uniform state with a uniform field is a fixed point through the kinked glues and corners" begin
    # Guards the pass beyond a kinked glue and the interpolation across it on the
    # simplest state every piece must keep: the interpolated ghosts of a uniform `W` are
    # uniform (the weights sum to one), the faces beyond a glue take `𝐒_d · 𝔅` of the
    # uniform field, the edges `ℓ_a · A` of `A = 0`, so that every owned cell's tendency is
    # zero but for rounding, as it is on a single mapped patch. A face beyond the glue
    # from the curl of unwritten edges, a cell's field from the wrong slots, a chord or an
    # area of the wrong patch, would show here far above rounding.
    case = kd_uniform_case(KD_DISK)
    p = kd_problem(case, KD_DISK)
    u = exact_state(p, case, 0.0)
    du = similar(u)
    KD.mhd_rhs!(du, u, p, 0.0)
    @test all(isfinite, du)
    worst = maximum(abs, du)
    @info "The uniform state on the five-patch disk: the largest tendency $worst"
    @test worst ≤ 1e-13
    @test isunified(du, KD.state_sets(p), KD.state_schedules(p))
end
