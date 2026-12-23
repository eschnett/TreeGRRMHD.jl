# Rung P6 (step 30, "Every patch: the ladder" in `CODE.md`) at the suite's size: the coupled
# star on TreeGH's thirteen-patch ball, through the script's own `problems` and `main` with
# `layout` ("The coupled script on a ball"). The ball's cube is `[−16, 16]³` of `2³` roots,
# the brick of `ct_problems` (`coupled_tests.jl`), inside one radial root of inner shells
# to `|x| = 36` and one of outer shells to the sphere at 48; `N = 10` (`h = 1.6` in the
# cube, `Mv`'s smallest `N`) and `20`. The star (`R̄ = 8.1`) lies inside the cube; the
# shells hold its atmosphere and TreeGH's exterior.

const CB6_BALL = TreeMultiPatch.ThirteenPatchBall(16.0, 36.0, 48.0, (2, 1, 1))
cb6_problems(N; kw...) = problems(Float64; N, levels=0, limiter=:mc, layout=CB6_BALL, kw...)

# The study, in a module of its own: it includes the script again.
module CB6Study
include(joinpath(@__DIR__, "tov_coupled_study.jl"))
end

@testset "On the ball TreeGH's metric of the star crosses at every patch's vertices as the analytic star's" begin
    # Guards the metric direction on every patch (GH-11's `ADMMetric` on the ball into this
    # package's `Mv`, "The metric and the matter on every patch" in `CODE.md`): a shell's
    # vertex answered in logical components, a `K` left without the chain rule, or `Mv`
    # bound to the wrong forest would leave an O(1) difference in the shells. At every owned
    # vertex of every block, against the analytic star's (`SampledADM` at the vertices'
    # physical positions, `K = 0` exactly: the star is static and its shift zero).
    (; p, u, star) = cb6_problems(10)
    at = GH.ADMMetric(p.gh, view(u, p.s[1]), 0.0)(p.vm.M)
    ref = MHD.SampledADM(star.provider.metric, p.vm, 0.0)(p.vm.M)
    pa = Array(p.vm.patches)
    d = Dict((k, s) => 0.0 for k in (:α, :β, :γ, :K) for s in (:cube, :shell))
    for (n, b) in ct_vertices(p.vm)
        a, r = at(n, b), ref(n, b)
        s = pa[b] == 1 ? :cube : :shell
        d[(:α, s)] = max(d[(:α, s)], abs(a.α - r.α))
        d[(:β, s)] = max(d[(:β, s)], maximum(abs, a.β - r.β))
        d[(:γ, s)] = max(d[(:γ, s)], maximum(abs, a.γ - r.γ))
        d[(:K, s)] = max(d[(:K, s)], maximum(abs, a.K - r.K))
    end
    @info "ADMMetric of the star on the ball against the analytic star, N = 10: " *
          join(("$(k[1])/$(k[2]) $(ct3(v))" for (k, v) in sort(collect(d))), ", ")
    @test all(s -> d[(:α, s)] < 1e-14 && d[(:β, s)] < 1e-14 && d[(:γ, s)] < 1e-14,
              (:cube, :shell))
    @test all(s -> d[(:K, s)] < 1e-12, (:cube, :shell))
end

# `ℋ − 16πρ` at the initial state as `ct_constraints` takes it, and in the outer band
# `28 ≤ r ≤ 48`, beyond the cube's corner (`16√3`), which only the shells hold.
function cb6_constraints(N)
    c = ct_constraints(N; matter=true, order=4, mk=cb6_problems)
    (; p, u, star) = cb6_problems(N)
    MHD.prepare!(p.mhd, view(u, p.s[2]), 0.0; metric=star.provider)
    s = GH.constraint_norms(p.gh, view(u, p.s[1]), 0.0; matter=Main.matter(p),
                            mask=GH.ShellMask(SVector(0.0, 0.0, 0.0), 28.0, 48.0))
    return (; c..., shells=s.ham_l2)
end

@testset "On the ball the star's Hamiltonian constraint at t = 0 is the brick's inside, and fourth order on every patch" begin
    # Guards the matter direction on the ball and the cube's arithmetic: inside the star
    # (`r < 6`, every point a cube block's whose stencils reach no glue) the ball's
    # `ℋ − 16πρ` must be the brick's `[−16, 16]³` with the same leaves to rounding (two
    # kernels; "The CPU is a device" in `CODE.md`), and it must fall at the fourth-order
    # transfer's rate there and at TreeGH's own order in the shells. A matter adapter read
    # at the wrong vertex of a shell, `Mv` copied across a glue, or the cube's spacings
    # taken as logical would show in one of them.
    brick = ct_constraints(10; matter=true, order=4)
    c1, c2 = cb6_constraints(10), cb6_constraints(20)
    rate(k) = log2(getfield(c1, k) / getfield(c2, k))
    rel = abs(c1.inside - brick.inside) / brick.inside
    @info "ℋ − 16πρ at t = 0 on the ball, N = 10, 20: inside $(ct3.((c1.inside, c2.inside))) " *
          "(rate $(round(rate(:inside); digits=2)); the brick's at N = 10 " *
          "$(ct3(brick.inside)), relative difference $(ct3(rel))), outside " *
          "$(ct3.((c1.outside, c2.outside))) (rate $(round(rate(:outside); digits=2))), " *
          "shells $(ct3.((c1.shells, c2.shells))) (rate $(round(rate(:shells); digits=2)))"
    @test rel < 1e-10
    @test rate(:inside) > 3.3
    @test rate(:shells) > 3.5
end

@testset "The coupled star runs on the ball, conserves rest mass and never falls back" begin
    # Guards `main` on a layout: the forest of patches, TreeGH's problem on it (GH-11), the
    # sets interpolated across the glues, the sphere's hooks, `Δt` from `GH.dt_spacing`. Two
    # chunks to `t = 1/2` at `N = 10`: the state finite and unified, the rest mass changing
    # by exactly what the reset injects, no cell, face or edge needing the fallback.
    (; p, u) = cb6_problems(10)
    M0 = MHD.conserved_totals(p.mhd, view(u, p.s[2]))[1]
    rec = []
    r = main(; N=10, levels=0, t_end=1 // 2, chunk=1 // 4, limiter=:mc, layout=CB6_BALL,
             record=(t, ρ_c, c) -> push!(rec, (; t, ρ_c, ham=c.ham_l2)))
    um = view(r.u, r.p.s[2])
    ΔM = MHD.conserved_totals(r.p.mhd, um)[1] - M0
    injected = MHD.ohm_tally(r.p.mhd).injected_D
    fb = MHD.metric_fallbacks(metric_at(r.p, r.u, r.t), r.p.mhd.f)
    unified = isunified(um, MHD.state_sets(r.p.mhd), MHD.state_schedules(r.p.mhd)) &&
              GH.state_unified(r.p.gh, view(r.u, r.p.s[1]))
    @info "Coupled star on the ball, N = 10, t = 1/2: record $(rec); rest mass $(M0), " *
          "change $(ΔM), injected $(injected); fallbacks $(fb); unified $(unified); " *
          "dt_spacing $(GH.dt_spacing(r.p.gh))"
    @test all(isfinite, r.u) && r.t == 1 // 2 && length(rec) == 2
    @test abs(ΔM - injected) < 1e-14 * M0
    @test all(==(0), values(fb))
    @test unified
end

# Gray rates with feedback and an optical depth for the polytrope, `mpi_workload.jl`'s.
const CB6_NU = MHD.M0Leakage(MHD.GrayRates{Float64}(; κa=(400.0, 100.0, 0.0),
                                                    κs=(100.0, 100.0, 200.0),
                                                    η=(0.05, 0.02, 0.03),
                                                    E=(1e-3, 1.2e-3, 1.5e-3));
                             center=(0.0, 0.0, 0.0), r_core=1.0)

@testset "The coupled study on the ball restarts from its checkpoint bit for bit" begin
    # Guards the study's checkpoint on a layout: TreeGH's set beside the matter's on the
    # forest of patches, the layout in the recipe. A run of two chunks is the run of one
    # chunk resumed from its checkpoint for the second, row for row, and a restart on
    # another ball is refused by the recipe. With neutrinos (step 31), so that `Nν` and the
    # optical depth on the glues are in the checkpoint too, and their lepton number is the
    # matter's loss net of the reset.
    kw = (; N=10, levels=0, chunk=1 // 4, limiter=:mc, ball=(16.0, 36.0, 48.0, 2, 1, 1),
          neutrinos=CB6_NU)
    whole = CB6Study.study(; kw..., t_end=1 // 2)
    dir = mktempdir()
    ck = joinpath(dir, "state.h5")
    CB6Study.study(; kw..., t_end=1 // 4, checkpoint=ck, every=1)
    resumed = CB6Study.study(; kw..., t_end=1 // 2, checkpoint=ck, every=1)
    @info "The study on the ball: rows uninterrupted $(length(whole.rows)), resumed " *
          "$(length(resumed.rows)); the same: $(isequal(whole.rows, resumed.rows))"
    @test isequal(whole.rows, resumed.rows)
    @test last(whole.rows).nuE > 0
    @test abs(last(whole.rows).nuY) < 1e-14 * whole.Y0
    @test_throws ArgumentError CB6Study.study(; kw..., ball=(16.0, 36.0, 40.0, 2, 1, 1),
                                              t_end=1 // 2, checkpoint=ck)
end
