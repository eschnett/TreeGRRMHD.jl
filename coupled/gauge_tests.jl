# TreeGH's gauge by name (`gauge` of `problems`, `main` and the study; `tov_coupled.jl`),
# on the brick of `coupled_tests.jl` and on the ball of `ball_tests.jl`, and the study's two
# columns that say what a gauge did to the coordinates. Every gauge but `:frozen` needs a
# TreeGH with `BackgroundGaugeSource` and `momentum = :gauge` for one background: without
# it the refusal is tested, and the runs are left out with a notice.

@testset "The study's central lapse and half-density radius are the star's, on the brick and on the ball" begin
    # Guards `central_lapse` and `half_radius` in `tov_coupled_study.jl`: a ghost or a
    # shell's logical coordinates taken for the centre, `Mv` read before its fill, or the row
    # beside the axis picked wrongly. At `t = 0` against the star's own lapse at the origin,
    # and against `ρ` on the row's line `(x, h/2, h/2)` interpolated between the same cells.
    α_and_r(; kw...) = begin
        (; p, u, star) = CB6Study.problems(Float64; N=10, levels=0, limiter=:mc, kw...)
        n = CB6Study.study_norms(p, u, 0.0)
        m = star.provider.metric
        h = 1.6
        ρ(x) = MHD.tov_density(m, x^2 + h^2 / 2)
        xs = h .* ((0:9) .+ 1 // 2)
        k = findfirst(x -> ρ(x) < ρ(h / 2) / 2, xs)
        r = xs[k - 1] + (ρ(xs[k - 1]) - ρ(h / 2) / 2) / (ρ(xs[k - 1]) - ρ(xs[k])) * h
        (; n.α_c, n.r_half, α=MHD.tov_potentials(m, 0.0)[2], r)
    end
    brick, ball = α_and_r(; L=CT_L, roots=CT_ROOTS), α_and_r(; layout=CB6_BALL)
    @info "The study's α_c and r_half at t = 0, N = 10: brick $(brick), ball $(ball)"
    for c in (brick, ball)
        @test abs(c.α_c - c.α) < 1e-14
        # The cells hold averages, second order from the points' values.
        @test isapprox(c.r_half, c.r; rtol=2e-2)
    end
    @test isapprox(ball.r_half, brick.r_half; rtol=1e-12)
end

@testset "A gauge is frozen, or named and supported, or refused with the reason" begin
    # Guards the option's two refusals and its default: `:frozen` must hand `GHCase` nothing,
    # on any TreeGH, and a TreeGH without the star's sources must be named as the reason
    # rather than fail on a missing name or run another gauge.
    tov = MHD.tov_case(Float64; K=100, Γ=2, ρ_c=1.28e-3, L=CT_L, roots=CT_ROOTS).provider.metric
    kw = (; σ_g=20, t_0=0, A_DH=1)
    @test gh_gauge(Float64, tov, :frozen; kw...) === (;)
    @test_throws "one of frozen" gh_gauge(Float64, tov, :nonsense; kw...)
    for g in GAUGES[2:end]
        if has_star_gauges()
            @test gh_gauge(Float64, tov, g; kw...).gauge_source isa GH.AlgebraicGaugeSource
        else
            @test_throws "BackgroundGaugeSource" gh_gauge(Float64, tov, g; kw...)
        end
    end
end

if has_star_gauges()
    # The state at `t = 1/8` under a gauge, on the brick or the ball.
    cg_run(gauge; kw...) = main(; N=10, levels=0, t_end=1 // 8, chunk=1 // 8, limiter=:mc,
                                gauge, record=(t, ρ_c, c) -> nothing, kw...).u
    const CG_MESHES = (("brick", (; L=CT_L, roots=CT_ROOTS), ct_problems),
                       ("ball", (; layout=CB6_BALL), cb6_problems))

    @testset "The star's own source evaluated in the kernel runs as the frozen sampled source on the $name" for (name, kw, _) in CG_MESHES
        # Guards `:background`, and with it the start of `:damped`: a source with a wrong
        # sign, or read at a shell's logical coordinates, is an O(1) force on the metric. Two
        # kernels, so equal to rounding (measured: 0 on the brick, 4.6e-13 on the ball).
        a, b = cg_run(:frozen; kw...), cg_run(:background; kw...)
        d = maximum(abs, a - b) / maximum(abs, a)
        @info "The star under its own source, sampled against in the kernel, on the $name: " *
              "relative max difference $(ct3(d))"
        @test d < 1e-11
        # A roll-on before its `t_0` is its `from`, bit for bit.
        @test isequal(cg_run(:damped; t_0=1, kw...), b)
    end

    # The largest `C_a` of TreeGH's segment `ug` at the start, over the whole mesh and from
    # `r = 10` out to the faces or the sphere.
    cg_start(mk, N, gauge) = ((; p, u) = mk(N; gauge); (; p, ug=copy(view(u, p.s[1]))))
    function cg_gauge(p, ug)
        c(lo, hi) = maximum(GH.constraint_norms(p.gh, ug, 0.0;
                                                mask=GH.ShellMask(SVector(0.0, 0.0, 0.0), lo,
                                                                  hi)).gauge_linf)
        return (; all=c(0.0, 1000.0), outside=c(10.0, 1000.0))
    end

    @testset "Under H ≡ 0 the star starts with C_a = 0 to truncation on the $name" for (name, _, mk) in CG_MESHES
        # Guards `momentum = :gauge` from the script: the isotropic star is not harmonic, so
        # with its own momentum `C_a` under `H ≡ 0` is `Γ_a` itself. With the gauge's momentum
        # it is the stencils' error and converges, outside the star too, where on the ball
        # the initial data and the sphere's hook go through the atlas.
        s1, s2 = cg_start(mk, 10, :harmonic), cg_start(mk, 20, :harmonic)
        C1, C2 = cg_gauge(s1.p, s1.ug), cg_gauge(s2.p, s2.ug)
        C0 = cg_gauge(s1.p, cg_start(mk, 10, :frozen).ug)
        rate(k) = log2(C1[k] / C2[k])
        @info "max |C_a| at t = 0 under H ≡ 0 on the $name: N = 10, 20 " *
              "$(ct3.((C1.all, C2.all))) (rate $(round(rate(:all); digits=2))), from r = 10 " *
              "$(ct3.((C1.outside, C2.outside))) (rate $(round(rate(:outside); digits=2))); " *
              "with the star's own momentum $(ct3(C0.all)), $(ct3(C0.outside))"
        @test rate(:all) > 2.5 && rate(:outside) > 2.5
        @test C0.all > 10 * C1.all && C0.outside > 10 * C1.outside
    end

    @testset "Under H ≡ 0 the study on the ball conserves rest mass and restarts bit for bit" begin
        # Guards the gauge through the study: the roll-on's and the source's parameters in the
        # recipe, the problem of a restart built under the same gauge, the hook's momentum at
        # every fill. Two chunks are one chunk resumed for the second, row for row; a restart
        # under another gauge is refused.
        kw = (; N=10, levels=0, chunk=1 // 8, limiter=:mc, ball=(16.0, 36.0, 48.0, 2, 1, 1),
              gauge=:harmonic)
        whole = CB6Study.study(; kw..., t_end=1 // 4)
        ck = joinpath(mktempdir(), "state.h5")
        CB6Study.study(; kw..., t_end=1 // 8, checkpoint=ck, every=1)
        resumed = CB6Study.study(; kw..., t_end=1 // 4, checkpoint=ck, every=1)
        a, z = first(whole.rows), last(whole.rows)
        @info "The star on the ball under H ≡ 0, N = 10, t = 1/4: ρ_c $(a.ρ_c) → $(z.ρ_c), " *
              "α_c $(a.α_c) → $(z.α_c), r_half $(a.r_half) → $(z.r_half), ‖ℋ‖₂ outside " *
              "$(ct3(a.ham_out)) → $(ct3(z.ham_out)); rest mass change $(ct3(whole.ΔM)), " *
              "injected $(ct3(whole.injected))"
        @test isequal(whole.rows, resumed.rows)
        @test all(isfinite, (z.ρ_c, z.α_c, z.r_half, z.ham_in, z.ham_out))
        @test abs(whole.ΔM - whole.injected) < 1e-14 * whole.M0
        @test_throws ArgumentError CB6Study.study(; kw..., gauge=:frozen, t_end=1 // 4,
                                                  checkpoint=ck)
    end
else
    @info "The runs under gauges other than :frozen are left out: this TreeGeneralizedHarmonic " *
          "($(pkgversion(GH)), $(pkgdir(GH))) has no `BackgroundGaugeSource`"
end
