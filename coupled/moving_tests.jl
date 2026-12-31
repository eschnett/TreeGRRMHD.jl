# The moving star of rung 9 in the evolved spacetime ("A moving star" in `CODE.md`; step 36),
# through `problems` and the study: the star in harmonic coordinates under `H ≡ 0`, an
# exact solution at rest (9b) and moving (9c), so every error here has a reference. The box is
# `[−12, 12]³`, one root of `N = 16` and `32` (`h = 3/2` and `3/4`): its faces, close to the
# star's surface at 8.2, take the exact moving solution. The star starts at a point that no
# symmetry of the mesh fixes, so that a number centred on the origin instead would show. At
# rest it is the same case with `velocity = 0`, whose kernels are the moving star's.

const CM_X, CM_V = (-0.5, 0.25, 0.0), (0.13, 0.0, 0.0)
cm_study(; kw...) = CB6Study.study(; levels=0, L=12, roots=1, limiter=:mc, t_end=1, chunk=1,
                                   chart=:harmonic, gauge=:harmonic, offset=CM_X, kw...)
cm_run(N, v) = computed_once(() -> cm_study(; N, velocity=v), (:cm_run, N, v))
cm_center(r) = SVector(r.x̄, r.ȳ, r.z̄)
# How far the centre of rest mass is off `x + v t` at the end, from where the mesh's sum
# puts it at the start.
cm_off(s, v) = cm_center(s.rows[end]) - cm_center(s.rows[1]) - s.rows[end].t * SVector(v)
cm_rate(a, b, k) = log2(getfield(a.rows[end], k) / getfield(b.rows[end], k))

@testset "A moving star is refused where the run could not follow it, saying why" begin
    # Guards the combinations that would run and be wrong: the sampled gauge source stays
    # where the star started, a neutrino optical depth about a fixed centre, `chart` or
    # `velocity` beside a `case` that would ignore them, and boxes made without knowing how
    # long the path is. Each is refused before a field is allocated.
    kw = (; N=16, levels=0, L=12, roots=1, chart=:harmonic, offset=CM_X, velocity=CM_V)
    @test_throws "stay behind" problems(Float64; kw..., t_end=1)
    @test_throws "stay behind" CB6Study.study(; kw..., t_end=1)
    @test_throws "optical depth" CB6Study.study(; kw..., t_end=1, neutrinos=CB6_NU)
    case = MHD.tov_case(Float64; L=12, roots=1, ρ_min=1e-12)
    @test_throws "holds its own star" problems(Float64; case, velocity=CM_V)
    metric = MHD.moving_metric(case.provider.metric, CM_X, CM_V)
    if has_star_gauges()
        @test_throws "needs the run's t_end" problems(Float64; kw..., gauge=:harmonic)
        # The star's mass is the case's, which the wrapped metric does not show.
        g = gh_gauge(Float64, metric, :background; M=1.4, velocity=CM_V, σ_g=20, t_0=0,
                     A_DH=1)
        @test g.gauge_source.background === metric
    end
end

@testset "The boxes of the design's ball hold the whole path in one cube, and a restart keeps them" begin
    # Guards `half_width` and `check_path_boxes` on rung 9c's mesh, `N = 10`, forests alone:
    # by default the boxes hold the star and no more, `[−24, 24] × [−12, 12]²`; 13 about the
    # path gives the design's cube `±24`, for the star at rest and on the diagonal too, so
    # that 9c and its control share a mesh. A run extended past its boxes' path would let the
    # star cross a coarse-fine face, or differ from the run that never stopped.
    layout = TreeMultiPatch.ThirteenPatchBall(36.0, 96.0, 144.0, (6, 3, 1))
    a, b = 6.5 / sqrt(2), 0.13 / sqrt(2)
    star(x, v) = MHD.MHDCase(MHD.tov_case(Float64; chart=:harmonic, offset=x, velocity=v);
                             layout)
    along, diagonal = star((-6.5, 0, 0), CM_V), star((-a, -a, 0), (b, b, 0))
    forest(s, half_width; t_end=100) =
        star_forest(Float64, s; N=10, levels=1, half_width, t_end)
    fine(f) = count(k -> level(k) == 1, f.leaves)
    tight, cube = forest(along, nothing), forest(along, 13)
    @test (nleaves(tight), fine(tight)) == (1192, 128)
    @test (nleaves(cube), fine(cube)) == (1528, 512)
    @test forest(diagonal, 13).leaves == cube.leaves
    @test forest(star((0, 0, 0), (0, 0, 0)), 13).leaves == cube.leaves
    check(f, s; kw...) = CB6Study.check_path_boxes(f, s; N=10, levels=1, kw...)
    @test check(cube, along; half_width=13, t_end=100) === nothing
    @test check(cube, along; half_width=13, t_end=110) === nothing
    # A run to `t = 1` has boxes about its start alone, `x < 12`.
    short = forest(along, nothing; t_end=1)
    @test nleaves(short) < nleaves(tight)
    @test_throws "path to t_end" check(short, along; half_width=nothing, t_end=100)
end

if has_star_gauges()
    @testset "The harmonic star's own momentum is the one H ≡ 0 asks for, at rest and moving" begin
        # Guards `gauge = :harmonic` keeping `momentum = :gauge` for a star that needs no
        # correction: `Π` from `C_a = 0` must be the star's own `Π` to the chart's `Γᵃ`
        # (`moving_star_tests.jl`; measured 1.4e−9), or the run starts as another solution, and the
        # moving star's hook would push at the faces. The isotropic star's differ by `Γ_a`.
        gap(chart, v) = begin
            m = MHD.tov_case(Float64; L=12, roots=1, chart, offset=CM_X,
                             velocity=v).provider.metric
            data = GH.GaugeMomentum(GH.ZeroGaugeSource(Float64), m)
            maximum(range(0, 20, 41)) do r
                x = SVector(CM_X) + r * SVector(0.36, 0.48, 0.8)
                maximum(abs, GH.background_state(data, 0.0, x)[2] -
                             GH.background_state(m, 0.0, x)[2])
            end
        end
        rest, moving = gap(:harmonic, (0.0, 0.0, 0.0)), gap(:harmonic, CM_V)
        isotropic = gap(:isotropic, CM_V)
        @info "Π from C_a = 0 under H ≡ 0 against the star's own: harmonic at rest " *
              "$(ct3(rest)), moving $(ct3(moving)); isotropic, moving $(ct3(isotropic))"
        @test rest < 1e-8 && moving < 1e-8
        @test isotropic > 1e-3
    end

    @testset "The harmonic star at rest is stationary under H ≡ 0, its errors converging" begin
        # Rung 9b. Guards the chart, the gauge and the matter's coupling together: a star that
        # is not a stationary solution of TreeGH's system — an isotropic metric under
        # `H ≡ 0`, a matter source of another star — drifts by an amount that does not
        # converge. `t = 1`. Measured rates from `h = 3/2` to `3/4`: 1.90 and 2.03 for the
        # spacetime's L2 and L∞, 1.43 for `D`, 2.40 for `ℋ` inside; the centre moves by
        # at most `1.0e−3` and `2.1e−5` along an axis.
        s1, s2 = cm_run(16, (0.0, 0.0, 0.0)), cm_run(32, (0.0, 0.0, 0.0))
        rates = NamedTuple{(:err_l2, :err_linf, :err_D, :ham_in)}(
            cm_rate(s1, s2, k) for k in (:err_l2, :err_linf, :err_D, :ham_in))
        z = s2.rows[end]
        off = cm_off.((s1, s2), Ref((0.0, 0.0, 0.0)))
        @info "The harmonic star at rest, t = 1, h = 3/2, 3/4: rates $(rates); at h = 3/4 " *
              "spacetime L2 $(ct3(z.err_l2)), L∞ $(ct3(z.err_linf)), D's L1 " *
              "$(ct3(z.err_D)); centre moved by $(ct3.(off[1])), $(ct3.(off[2]))"
        @test rates.err_l2 > 1.6 && rates.err_linf > 1.6 && rates.ham_in > 1.8
        # The surface, where `D` falls to the atmosphere within a cell, is first order.
        @test rates.err_D > 1.2
        @test z.err_l2 < 1.5e-4 && z.err_linf < 1e-3 && z.err_D < 8e-3
        @test maximum(abs, off[2]) < 1e-4
        @test abs(z.ρ_x / s2.rows[1].ρ_x - 1) < 8e-3
        @test abs(s2.ΔM - s2.injected) < 1e-13 * s2.M0
    end

    @testset "The harmonic star moving follows offset + v t, as good as the star at rest" begin
        # Rung 9c. Guards every use of a moving background at once: TreeGH's data and hook,
        # `Mv`'s and the matter's hooks, each at its stage's time, and the study's regions
        # about the star. A sign, a frozen time or a boundary left behind is a force on the
        # star or an error that does not converge. `t = 1`, the star moving by `0.13`.
        # Measured from `h = 3/2` to `3/4`: rates 1.89, 2.13, 1.46 and 2.46, the centre off its
        # path by at most `9.3e−4` and `6.9e−5`, and at `h = 3/4` the constraints inside 0.97 of the
        # star's at rest.
        s1, s2, r2 = cm_run(16, CM_V), cm_run(32, CM_V), cm_run(32, (0.0, 0.0, 0.0))
        rates = NamedTuple{(:err_l2, :err_linf, :err_D, :ham_in)}(
            cm_rate(s1, s2, k) for k in (:err_l2, :err_linf, :err_D, :ham_in))
        z, y = s2.rows[end], r2.rows[end]
        off = cm_off.((s1, s2), Ref(CM_V))
        @info "The harmonic star moving, t = 1, h = 3/2, 3/4: rates $(rates); centre off " *
              "its path by $(ct3.(off[1])), $(ct3.(off[2])); inside, moving and at rest: " *
              "‖ℋ‖₂ $(ct3.((z.ham_in, y.ham_in))), ‖ℳ‖₂ $(ct3.((z.mom_in, y.mom_in)))"
        @test abs(off[1][1]) < 2e-3 && maximum(abs, off[2]) < 1.5e-4
        @test rates.err_l2 > 1.6 && rates.err_linf > 1.6 && rates.ham_in > 1.8
        @test rates.err_D > 1.2
        @test z.err_l2 < 1.1 * y.err_l2 && z.err_linf < 1.1 * y.err_linf
        @test z.ham_in < 1.1 * y.ham_in && z.mom_in < 1.1 * y.mom_in
        # The numbers at the star's position: the density is a scalar, the radius along `x`
        # is shorter by `1/γ`, and the lapse is the boosted metric's.
        γ = 1 / sqrt(1 - sum(abs2, CM_V))
        for (a, b) in zip(s2.rows, r2.rows)
            @test isapprox(a.ρ_x, b.ρ_x; rtol=1e-3)
            @test isapprox(a.r_half, b.r_half / γ; rtol=1e-3)
        end
        star = MHD.tov_case(Float64; L=12, roots=1, chart=:harmonic, offset=CM_X,
                            velocity=CM_V)
        α = MHD.point_metric(star.provider, 0.0, SVector(CM_X)).α
        @test isapprox(s2.rows[1].α_c, α; rtol=1e-4)
    end

    @testset "A moving star's rest mass changes by the reset's and by the atmosphere's share through the faces" begin
        # Guards the mass balance: at rest it closes to round-off (above); moving, the metric
        # has a shift at the faces, so the atmosphere, at rest for the normal observer, crosses
        # them. That share is proportional to `ρ_min` and nothing else: a leak of the star's
        # matter would not be. Measured: `1.04e−12` of `M₀` at `ρ_min = 1e−12`, `1.04e−11` at
        # `1e−11`.
        net(s) = (s.ΔM - s.injected) / s.M0
        a, b = net(cm_run(16, CM_V)), net(cm_study(; N=16, velocity=CM_V, ρ_min=1e-11))
        @info "The moving star's rest mass net of the reset, over M₀, at ρ_min = 1e−12, " *
              "1e−11: $(ct3(a)), $(ct3(b))"
        @test abs(a) < 2e-12
        @test isapprox(b, 10 * a; rtol=1e-2)
    end

    @testset "The moving star restarts bit for bit, under its own recipe" begin
        # Guards the checkpoint of a moving star: a resumed problem whose hooks or regions
        # start again at `t = 0`, or a star's chart, place or motion missing from the recipe,
        # so that another star's run would resume.
        kw = (; N=16, velocity=CM_V, chunk=1 // 2)
        whole = cm_study(; kw...)
        ck = joinpath(mktempdir(), "state.h5")
        cm_study(; kw..., t_end=1 // 2, checkpoint=ck, every=1)
        recipe = MHD.load_run(ck).recipe
        @test (recipe.chart, recipe.offset, recipe.velocity) == (:harmonic, CM_X, CM_V)
        @test !haskey(recipe, :half_width)
        @test_throws ArgumentError cm_study(; kw..., velocity=(0.12, 0, 0), checkpoint=ck)
        @test_throws ArgumentError cm_study(; kw..., offset=(0, 0, 0), checkpoint=ck)
        resumed = cm_study(; kw..., checkpoint=ck, every=1)
        @test length(whole.rows) == 3 && isequal(whole.rows, resumed.rows)
    end

    @testset "On the ball the star moves as on the brick" begin
        # Rung 9c on patches. Guards the moving background through the atlas: TreeGH's hook on
        # the sphere, `Mv`'s and the matter's, and the interpolation at the star's position on
        # a forest of patches. The ball's cube is the brick `[−16, 16]³` with the same cells,
        # `N = 10`; `t = 1/8`. Measured: the centre off its path by
        # `8.6e−5` on both, `ℋ` inside and `D`'s error the same to three digits.
        kw = (; N=10, velocity=CM_V, t_end=1 // 8, chunk=1 // 8)
        ball = cm_study(; kw..., ball=(16.0, 36.0, 48.0, 2, 1, 1))
        brick = cm_study(; kw..., L=16, roots=2)
        a, b = ball.rows[end], brick.rows[end]
        off = cm_off(ball, CM_V)
        @info "The harmonic star moving on the ball, t = 1/8: centre off its path by " *
              "$(ct3.(off)), on the brick $(ct3.(cm_off(brick, CM_V))); ‖ℋ‖₂ inside " *
              "$(ct3.((a.ham_in, b.ham_in))), D's L1 $(ct3.((a.err_D, b.err_D))), " *
              "spacetime L∞ $(ct3.((a.err_linf, b.err_linf))); rest mass net of the reset " *
              "$(ct3((ball.ΔM - ball.injected) / ball.M0))"
        @test maximum(abs, off) < 1e-3
        @test maximum(abs, off - cm_off(brick, CM_V)) < 1e-4
        @test isapprox(a.ham_in, b.ham_in; rtol=0.05)
        @test isapprox(a.err_D, b.err_D; rtol=0.05)
        @test isapprox(a.err_linf, b.err_linf; rtol=0.05)
        @test all(k -> isapprox(getfield(a, k), getfield(b, k); rtol=1e-4),
                  (:ρ_x, :α_c, :r_half))
        @test abs(ball.ΔM - ball.injected) < 2e-12 * ball.M0
    end
else
    @info "The moving star's runs are left out: this TreeGeneralizedHarmonic " *
          "($(pkgversion(GH)), $(pkgdir(GH))) has no `BackgroundGaugeSource`, and a star " *
          "that moves needs a gauge that is not frozen"
end
