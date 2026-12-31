# A star in uniform motion ("A moving star" in `CODE.md`): the TOV star in harmonic
# coordinates (`src/tov_harmonic.jl`), and the boosted star (`src/cases/moving_star.jl`).
# First the chart, pointwise; then the moving case's data; then the scheme on it. The star
# is `helpers/tov_star.jl`'s.

const MS = TreeGRRMHD
const MS_SM = MS.SpacetimeMetrics

# `Γᵃ = g^{bc} Γᵃ_bc = −□xᵃ` of a metric at `(t, x)`: SpacetimeMetrics' `H^a = −Γ^a`.
ms_box(m, t, x) = maximum(abs, MS_SM.gauge_source(m, SVector(t, x...)))
# Along a direction that no symmetry of the lattice maps to itself.
const MS_DIR = SVector(0.36, 0.48, 0.8)
ms_worst(m, rs) = maximum(r -> ms_box(m, 0.0, r * MS_DIR), rs)

ms_solution() = computed_once(() -> tov_solve(; TV_STAR...), :ms_solution)
ms_metric() = computed_once(() -> TOVMetric(ms_solution(); chart=:harmonic), :ms_metric)

const MS_V = (0.13, 0.0, 0.0)
const MS_VD = (0.13 / sqrt(2), 0.13 / sqrt(2), 0.0)

@testset "The harmonic chart's coordinates satisfy □x = 0 through the star and outside" begin
    # Guards the chart (`harmonic_chart`, `HarmonicTOVMetric`): a wrong term in the harmonic
    # radius's equation, a wrong centre limit, a mismatch of `R` or `dR/dr` at the surface, or
    # wrong derivative data in the table leaves a `Γᵃ` that TreeGH, run with no gauge source,
    # sees as a constraint violation and as a force on the coordinates. `Γᵃ` reads the
    # metric's first derivatives (ForwardDiff through the table), which a cubic Hermite
    # interpolant has to third order in its knots; outside the closed form is exact.
    # Measured: inside 3.4e−8, 4.0e−9, 4.9e−10 at `NK = 33, 65, 129`; within 0.1% of the
    # surface 1.8e−9, 3.4e−10, 4.9e−11; outside 4.5e−17. The isotropic chart, the
    # counterexample, has 3.2e−3 inside.
    sol = ms_solution()
    ms = [TOVMetric(sol; NK, chart=:harmonic) for NK in (33, 65, 129)]
    R̄ = ms[1].R̄
    inside = [ms_worst(m, range(0, 0.999 * R̄, 401)) for m in ms]
    across = [ms_worst(m, range(0.999 * R̄, 1.001 * R̄, 201)) for m in ms]
    outside = ms_worst(ms[3], range(1.001 * R̄, 200, 401))
    rates = [log2(inside[i] / inside[i + 1]) for i in 1:2]
    isotropic = ms_worst(TOVMetric(sol), range(0, 8, 101))
    @info "Γᵃ of the star's harmonic chart, NK = 33, 65, 129: inside $(tv3.(inside)) (rates " *
          "$(round.(rates; digits=2))), across the surface $(tv3.(across)), outside " *
          "$(tv3(outside)); the isotropic chart's $(tv3(isotropic)); b = $(ms[3].b), the " *
          "surface at $(R̄) (isotropic $(sol.R̄))"
    @test all(r -> 2.8 < r < 3.3, rates)
    @test inside[3] < 6e-10 && across[3] < 6e-11
    @test outside < 1e-15
    @test isotropic > 1e-3
    # The exterior is `R = M (P₁ + b Q₁)` with `b ≠ 0`, not the horizon-regular `Harmonic(M,
    # 0)`, whose radius is `r − M`: the two differ by `M b Q₁`.
    @test isapprox(ms[3].b, -1.49102161437; rtol=1e-10)
    @test isapprox(R̄, 8.16473772736; rtol=1e-11)
    x = SVector(0.0, (10 * MS_DIR)...)
    H = MS_SM.Harmonic(sol.M, 0.0)
    @test maximum(abs, MS_SM.gauge_source(H, x)) < 1e-15
    @test maximum(abs, MS_SM.metric(H, x) - MS_SM.metric(ms[3], x)) > 1e-3
    # The chart's solve is RK4's fourth order in its steps.
    b(n) = harmonic_chart(tov_solve(; TV_STAR..., steps=n)).b
    errs = [abs(b(n) - b(8000)) for n in (250, 500, 1000)]
    @test all(i -> 3.6 < log2(errs[i] / errs[i + 1]) < 4.8, 1:2)
    @test_throws ArgumentError TOVMetric(sol; chart=:areal)
end

@testset "The harmonic metric is smooth at its surface and centre, and its exterior is Schwarzschild's" begin
    # Guards the two ends of the table and the inversion `R → r` outside: a table that does
    # not meet the closed form puts a kink into the metric at the surface, which the scheme
    # reads as a force there; `B x_i x_j` with a `B` singular at the centre makes the
    # derivative there `NaN`, on a vertex of every symmetric mesh; Newton's iteration one step
    # short is wrong where the star is compact.
    m, sol = ms_metric(), ms_solution()
    u = m.R̄^2
    @test isbits(m) && sizeof(m) == 8 * (2 + 5 + 6 * 129)
    f(u) = SVector(MS.harmonic_potentials(m, u))
    scale = f(u)
    @test maximum(abs, (f(prevfloat(u)) - f(u)) ./ scale) < 1e-13
    d(u) = ForwardDiff.derivative(f, u)
    @test maximum(abs, (d(prevfloat(u)) - d(u)) ./ d(u)) < 1e-10
    _, dg = MS_SM.dmetric(m, zero(SVector{4,Float64}))
    @test all(iszero, dg)
    # Outside: `g_θθ = r²` and `α² = 1 − 2M/r`, and the radial component by the chain rule.
    # Also for a star near the largest compactness an ideal gas reaches.
    dense = tov_solve(; K=100.0, Γ=2.75, ρ_c=8e-2)
    for (s, h) in ((sol, m), (dense, TOVMetric(dense; chart=:harmonic)))
        for r in s.R .* (1.0, 1.01, 1.5, 4.0, 1e3)
            R, dR = MS.harmonic_radius(h, r)
            A, B, α = MS.harmonic_exterior(h, R^2)
            f₀ = 1 - 2 * s.M / r
            @test isapprox(A * R^2, r^2; rtol=1e-13)
            @test isapprox((A + B * R^2) * dR^2 * f₀, 1; rtol=1e-12)
            @test isapprox(α^2, f₀; rtol=1e-12)
        end
    end
    @info "Compactness 2M/R = $(tv3(2 * dense.M / dense.R)): b = $(harmonic_chart(dense).b)"
end

@testset "The two charts are one star: circumference, gravitational mass and rest mass" begin
    # Guards the harmonic chart as a change of coordinates of the same solution: invariants
    # read from each metric alone. A wrong scale (`a ≠ 1`), a density read at the wrong
    # radius, or a wrong radial component (which `□x = 0` constrains only together with the
    # angular one) would make it another star. The rest mass is `∫ ρ √γ d³x` by Gauss's
    # rule on 400 cells in the radius.
    sol = ms_solution()
    charts = (TOVMetric(sol), ms_metric())
    g(m, r) = MS_SM.metric(m, SVector(0.0, r, 0.0, 0.0))
    areal(m, r) = r * sqrt(g(m, r)[3, 3])             # the circumference over 2π
    function restmass(m)
        n = 400
        h = m.R̄ / n
        sqrtγ(r) = (q = g(m, r); sqrt(q[2, 2] * q[3, 3] * q[4, 4]))
        w(r) = 4π * r^2 * tov_density(m, r^2) * sqrtγ(r)
        s = sqrt(0.6) / 2
        return h * sum(i -> (5w((i - 0.5 - s) * h) + 8w((i - 0.5) * h) +
                             5w((i - 0.5 + s) * h)) / 18, 1:n)
    end
    M0 = restmass.(charts)
    @info "The star in isotropic and harmonic coordinates: rest mass $M0, surface at " *
          "$((charts[1].R̄, charts[2].R̄))"
    @test isapprox(M0[1], M0[2]; rtol=1e-9)
    @test isapprox(M0[1], 1.506; rtol=1e-3)           # Font et al. (2002): 1.506
    for m in charts
        @test isapprox(areal(m, m.R̄), sol.R; rtol=1e-12)
        for r in (m.R̄, 12.0, 50.0)                    # the mass from the lapse at a sphere
            @test isapprox(areal(m, r) * (1 + g(m, r)[1, 1]) / 2, sol.M; rtol=1e-12)
        end
        @test isapprox(tov_density(m, 0.0), 1.28e-3; rtol=1e-12)
    end
    # The proper radius of the surface, `∫ √g_RR dR`, reads the radial component.
    proper(m) = (n = 2000; h = m.R̄ / n; h * sum(i -> sqrt(g(m, (i - 0.5) * h)[2, 2]), 1:n))
    @test isapprox(proper(charts[1]), proper(charts[2]); rtol=1e-6)
end

@testset "The boosted star is the star at offset + v t, rigid, in an atmosphere at rest" begin
    # Guards `moving_star` and `wave_fields(::MovingStar)`: SpacetimeMetrics' `boost(m, w)`
    # moves its star at `−w`, and a translation inside the boost is contracted, so a wrong
    # sign or order puts the metric and the matter at different places; a velocity that is
    # not the boosted four-velocity's makes the fluid leave the star.
    x₀ = (-6.5, 0.5, 1.0)
    for chart in (:harmonic, :isotropic), v in (MS_V, MS_VD, (0.3, -0.5, 0.2))
        c = tov_case(; L=(36, 24, 24), roots=(6, 4, 4), chart, offset=x₀, velocity=v)
        w, static = c.fields.w, c.fields.w.star
        V, γ = SVector(v), 1 / sqrt(1 - sum(abs2, v))
        for t in (0.0, 7.0)
            xc = star_position(w, t)
            @test xc ≈ SVector(x₀) + t * V
            # The metric's centre: the static star's central lapse at rest in its frame.
            m = point_metric(c.provider, t, xc)
            _, dg = MS_SM.dmetric(c.provider.metric, SVector(t, xc...))
            @test maximum(abs, dg) < 1e-15
            for d in (SVector(0.0, 0.0, 0.0), SVector(3.0, 1.0, -2.0), SVector(-1.0, 4.0, 5.0))
                x = xc + d
                # `X = d + (γ − 1)(d·v̂)v̂`: lengths along the motion are contracted.
                X = d + (γ - 1) * sum(d .* V) / sum(abs2, V) * V
                ρ, u, s, Yₑ, E, B = c.fields(x, t)
                @test isapprox(ρ, tov_density(static.metric, sum(abs2, X)); rtol=1e-12)
                @test (s, Yₑ) == (static.s, static.Yₑ) && iszero(E) && iszero(B)
                m = point_metric(c.provider, t, x)
                # Every fluid element's coordinate velocity `α vⁱ − βⁱ` is the star's.
                @test maximum(abs, m.α * u - m.β - V) < 1e-13
            end
            # The atmosphere: the reset's state, at rest for the normal observer.
            ρ, u, _... = c.fields(xc + SVector(0.0, 9.0, 0.0), t)
            @test ρ == static.ρ_atm && iszero(u)
        end
        @test isbits(c.fields) && isbits(c.provider)
    end
    # The defaults are the star of rung 4, not a boost by zero.
    @test tov_case(; L=16, roots=2).fields.w isa TOVStar
    @test tov_case(; L=16, roots=2, chart=:harmonic).fields.w isa TOVStar
    @test_throws ArgumentError tov_case(; L=16, roots=2, offset=(9, 0, 0))
    @test_throws ArgumentError tov_case(; L=16, roots=2, velocity=(0.8, 0.8, 0))
    @test_throws ArgumentError tov_case(; L=16, roots=2, chart=:harmonic, δv=(1e-3, 0, 0),
                                        δv_modes=:cowling)
end

@testset "The boxes hold the moving star's path and no more" begin
    # Guards `tov_boxes!` for a moving star: boxes around the start alone let the star cross
    # a coarse-fine face, and a bounding box of a diagonal path refines the corners that the
    # star never sees. The design's mesh, `[−36, 36] × [−24, 24]²` of roots 12 wide, from
    # `(−6.5, 0, 0)` at `0.13` for `100 M`: the refined roots are `[−24, 24] × [−12, 12]²`.
    function boxes(c, t_end)
        f = Forest{Float64}(c.roots; N=8, periodic=c.periodic, extents=c.extents)
        return tov_boxes!(f, c; t_end)
    end
    refined(f) = [block_extent(Float64, f, k) for k in f.leaves if level(k) == 1]
    c = tov_case(; L=(36, 24, 24), roots=(6, 4, 4), chart=:harmonic, offset=(-6.5, 0, 0),
                 velocity=MS_V)
    es = refined(boxes(c, 100))
    @test length(es) == 8 * 4 * 2 * 2
    @test ntuple(d -> extrema(Iterators.flatten(e[d] for e in es)), 3) ==
          ((-24.0, 24.0), (-12.0, 12.0), (-12.0, 12.0))
    # A diagonal path across `[−36, 36]²`: every point of the star's cube on the way is
    # refined, and the two corners off the diagonal are not.
    a = 0.4 / sqrt(2)
    c = tov_case(; L=(36, 36, 12), roots=(6, 6, 2), chart=:harmonic, offset=(-20, -20, 0),
                 velocity=(a, a, 0))
    t_end = 40 / a
    es = refined(boxes(c, t_end))
    inside(x) = any(e -> all(d -> e[d][1] ≤ x[d] ≤ e[d][2], 1:3), es)
    R̄ = c.fields.w.star.metric.R̄
    @test all(inside(star_position(c.fields.w, t) + 1.2 * R̄ * SVector(σ, τ, 0.0))
              for t in range(0, t_end, 41), σ in (-1, 0, 1), τ in (-1, 0, 1))
    @test !inside(SVector(30.0, -30.0, 0.0)) && !inside(SVector(-30.0, 30.0, 0.0))
    @test_throws ArgumentError boxes(c, nothing)     # the path needs its end
    @test_throws ArgumentError boxes(c, 2 * t_end)   # the star leaves the box
end

# --- the scheme on the moving star -----------------------------------------------------------

# A case on the cube `[−4, 4]³` of `n³` roots, inside the star: its Dirichlet faces take the
# exact moving solution. Neither the surface nor the atmosphere is within reach.
ms_inner(c, n) =
    MHDCase(Float64, Val(3); fields=c.fields, potential=c.potential, eos=c.eos, opts=c.opts,
            proj=c.proj, pol=c.pol, model=c.model, provider=c.provider, periodic=false,
            extents=ntuple(_ -> (-4.0, 4.0), 3), roots=n, static_potential=true)

# The L1 error, within `|x − x_c| < 3`, of the right-hand side on the exact state at `t = 1`
# against the exact state's time derivative, for `D`, `S_i` and `τ`, over the largest of the
# derivative's L1 norms of `D` (for `D`) and of `S_i`, `τ` (for the rest).
function ms_tendency(c, n; metric=c.provider)
    ci, t, δ = ms_inner(c, n), 1.0, 1 / 64
    f = Forest{Float64}(ci.roots; N=8, periodic=ci.periodic, extents=ci.extents)
    p = MHDProblem(mhd_fields(Float64, f), ci; limiter=:wenoz)
    u = exact_state(p, ci, t)
    du = similar(u)
    MS.prepare!(p, u, t; metric)
    MS.rhs!(du, p, t; metric)
    dt = (exact_state(p, ci, t + δ) .- exact_state(p, ci, t - δ)) ./ 2δ
    a, b = Array(statearray(du, p.sets, 1)), Array(statearray(dt, p.sets, 1))
    xc = star_position(c.fields.w, t)
    err, ref = zeros(5), zeros(5)
    bl_each_cell(p) do x, q, I
        sum(abs2, x - xc) < 9 || return
        for v in 1:5
            err[v] += abs(a[I, v, q] - b[I, v, q])
            ref[v] += abs(b[I, v, q])
        end
    end
    r = maximum(ref[2:5])
    return err ./ (ref[1], r, r, r, r)
end

@tier_each (name == "along x" ? :quick : :gate) @testset "The right-hand side on the moving star is the exact time derivative, to second order: $name" for (name, v) in (("along x", MS_V), ("diagonally", MS_VD))
    # Guards the moving case and the scheme's reading of a metric that depends on time
    # together: matter that is not the boosted metric's (another velocity, another place), an
    # extrinsic curvature without `∂ₜγ_ij`, a metric or a hook read at another time leave a
    # difference that does not converge. The momentum's time derivative is the small remainder
    # of pressure against gravity, whose errors are what is measured. WENO-Z, since MC and PPM
    # flatten the density's maximum, where their tendency is first order. `h = 1/2` and `1/4`;
    # measured rates 1.99–2.08 for both velocities. The metric of the star at rest, the
    # negative control, is off by more than a tenth.
    c = tov_case(; chart=:harmonic, offset=(-0.3, 0.1, 0.2), velocity=v)
    e = [ms_tendency(c, n) for n in (2, 4)]
    rates = log2.(e[1] ./ e[2])
    still = tov_case(; chart=:harmonic, offset=(-0.3, 0.1, 0.2)).provider
    wrong = ms_tendency(c, 2; metric=still)
    @info "The moving star's right-hand side against the exact time derivative, moving " *
          "$name: relative L1 of (D, S_x, S_y, S_z, τ) at h = 1/2, 1/4: $(tv3.(e[1])), " *
          "$(tv3.(e[2])), rates $(round.(rates; digits=2)); in a metric at rest $(tv3.(wrong))"
    @test all(≥(1.8), rates)
    @test maximum(e[2]) < 0.01
    @test maximum(wrong) > 0.1
end

# The moving star's run on `case` with MC to `t_end`: the centre of rest mass off its path and
# the rest mass's change beside the reset's injection.
function ms_run(case; N=8, t_end, chunk=t_end, refine=nothing, limiter=:mc)
    r = evolve!(case, Val(3); N, t_end, chunk, limiter, refine)
    M, x = rest_mass_center(r.p, r.u)
    M0 = r.totals0[1]
    ρ(u, t) = MS.central_density(r.p, u, t)
    exact = exact_state(r.p, case, r.t)
    return (; r, off=x - star_position(case.fields.w, r.t), dM=(M - M0) / M0,
            injected=sum(c -> c.tally.injected_D, r.chunks) / M0,
            dρ=ρ(r.u, r.t) / ρ(exact, r.t) - 1)
end
ms_line(s) = "centre of rest mass off its path by $(tv3.(s.off)), ρ_c off the exact " *
             "state's by $(tv3(s.dρ)), rest mass changed by $(tv3(s.dM)) (the reset " *
             "injected $(tv3(s.injected))), $(s.r.nsteps) steps"

ms_case(; L=12, roots=3, offset=(-0.5, 0, 0), velocity=MS_V, chart=:harmonic) =
    tov_case(; L, roots, chart, offset, velocity)

@testset "The star moves along offset + v t in its own moving metric" begin
    # Guards the evolution as a whole: the metric at every stage's time, the faces' hooks at
    # every fill's, the sources of a metric that moves. A star whose metric stays behind is
    # pulled back; one whose shift or `K_ij` has a wrong sign accelerates. `h = 3/2`, MC, to
    # `t = 4M`, in which the star moves `0.52`; measured: `−3.2e−3` off along `x`, 0.6% of the
    # way, and `2e−16` across it. The negative control, the same star in the metric that stays
    # where it started, is `−0.34` off.
    case = ms_case(; roots=2)
    s = ms_run(case; t_end=4)
    still = ms_case(; roots=2, velocity=(0, 0, 0)).provider
    b = ms_run(MHDCase(Float64, Val(3); fields=case.fields, potential=case.potential,
                       eos=case.eos, opts=case.opts, proj=case.proj, pol=case.pol,
                       model=case.model, provider=still, periodic=case.periodic,
                       extents=case.extents, roots=case.roots, static_potential=true); t_end=4)
    @info "The moving star, h = 3/2, t = 4M: " * ms_line(s) * "; in a metric that stays " *
          "behind: " * ms_line(b)
    @test abs(s.off[1]) < 4e-3
    @test maximum(abs, s.off[2:3]) < 1e-12
    @test abs(s.dM) < 1e-8
    @test abs(b.off[1]) > 0.1
end

@tier :gate @testset "The star moves the same way diagonally, in either chart, and through boxes along its path" begin
    # Guards the quick tier's claim in its other instances, at `h = 1`, MC, to `t = 4M`: a
    # diagonal velocity (a boost matrix with every spatial entry; a grid that prefers its
    # axes would bend the path), the isotropic chart, and the design's mesh, `[−36, 36] ×
    # [−24, 24]²` with the boxes of a path of `100 M`, to `t = 2M` on `h = 3/4` in the boxes.
    # Measured: `−4.4e−4` off along `x`; diagonally `−3.8e−4` along both, equal to rounding;
    # isotropic `−4.5e−4`; in the boxes `1.8e−4`.
    a = ms_run(ms_case(); t_end=4)
    d = ms_run(ms_case(; offset=(-0.5, -0.5, 0), velocity=MS_VD); t_end=4)
    i = ms_run(ms_case(; chart=:isotropic); t_end=4)
    c = tov_case(; L=(36, 24, 24), roots=(6, 4, 4), chart=:harmonic, offset=(-6.5, 0, 0),
                 velocity=MS_V)
    b = ms_run(c; t_end=2, refine=f -> tov_boxes!(f, c; t_end=100))
    for (name, s) in (("along x", a), ("diagonally", d), ("isotropic", i), ("in boxes", b))
        @info "The moving star $name: " * ms_line(s)
        @test maximum(abs, s.off) < 6e-4
        @test abs(s.dM) < 1e-8
        @test abs(s.off[3]) < 1e-12
    end
    @test abs(d.off[1] - d.off[2]) < 1e-12
    @test maximum(abs, (a.off[2], i.off[2], b.off[2])) < 1e-12
end

@tier :gate @testset "The star moves through the cube of a ball as on the brick" begin
    # Guards the moving star's hooks and metric on a forest of patches: the case's data and
    # the metric are functions of the physical position and of time, which the shells and the
    # sphere reach through the layout's maps. The cube's lattice is the brick's `[−16, 16]³`
    # at `h = 1`; the shells hold the atmosphere, out to `|x| = 40`. MC to `t = 2M`.
    # Measured: `−1.7e−4` off along `x`, the brick `−2.0e−4`, in 19 steps against 14.
    c = tov_case(; L=16, roots=4, chart=:harmonic, offset=(-2, 0, 0), velocity=MS_V)
    brick = ms_run(c; t_end=2)
    ball = ms_run(MHDCase(c; layout=BL_STAR_BALL); t_end=2)
    @info "The moving star on the brick: " * ms_line(brick) * "; on the seven-patch ball: " *
          ms_line(ball)
    @test maximum(abs, ball.off) < 4e-4
    @test maximum(abs, ball.off - brick.off) < 5e-5
    @test maximum(abs, ball.off[2:3]) < 1e-12
    @test isapprox(ball.dρ, brick.dρ; atol=1e-3)
end

ms_dd2(; kw...) = (d = dd2_table();
                   tabulated_tov_case(Float64; d.table, d.eos, ρ_c=9.4e-4, ρ_min=1e-10, L=12,
                                      roots=2, kw...))
const MS_MOVING = (; chart=:harmonic, offset=(-0.5, 0, 0), velocity=MS_V)

# `@tier` marks a `@testset` alone, so a tabulated star's testsets are kept to their tiers by
# hand, as `tabulated_tov_tests.jl` keeps its full one.
if tier_runs(:gate)
    @dd2_gated @testset "The tabulated star's harmonic chart holds the same matter, and □x = 0" begin
        # Guards `tabulated_tov_case`'s `chart`: the composition is a table in the radius of its
        # own (`TOVComposition`), so one left in the isotropic radius beside the harmonic metric
        # would start the star out of equilibrium, its matter 0.5% too small. DD2 at `ρ_c =
        # 9.4·10⁻⁴`; pointwise only. Measured: `Γᵃ` 3.1e−10, `b = −1.4607`.
        still, w = ms_dd2().fields.w, ms_dd2(; MS_MOVING...).fields.w.star
        m, mi = w.metric, still.metric
        # The same matter at the same lapse, in either chart.
        lapse(m::TOVMetric, r) = MS.tov_potentials(m, r^2)[2]
        lapse(m, r) = MS.harmonic_potentials(m, r^2)[3]
        for r in (0.0, 1.0, 3.0, 5.0, 7.0)
            lo, hi = 0.0, m.R̄
            for _ in 1:60
                mid = (lo + hi) / 2
                lapse(m, mid) < lapse(mi, r) ? (lo = mid) : (hi = mid)
            end
            a, b = composition_state(w.comp, lo^2), composition_state(still.comp, r^2)
            @test isapprox(a[1], b[1]; rtol=2e-4)
        end
        Γ = ms_worst(m, range(0, 1.2 * m.R̄, 401))
        Γi = ms_worst(mi, range(0, 7, 101))
        @info "DD2's star in harmonic coordinates: b = $(m.b), the surface at $(m.R̄) " *
              "(isotropic $(mi.R̄)), Γᵃ ≤ $(tv3(Γ)), the isotropic chart's $(tv3(Γi))"
        @test Γ < 1e-9
    end
else
    @tier :gate @testset "The tabulated star's harmonic chart holds the same matter, and □x = 0" begin end
end

if tier_runs(:full)
    @dd2_gated @testset "The tabulated star moves along offset + v t" begin
        # Guards the same case in motion: the composition read at the star-frame point. In the
        # full tier for its compilation, minutes for a table's kernels. `h = 3/2`, MC, to `t = 2M`;
        # measured `2.6e−4` off along `x`.
        s = ms_run(ms_dd2(; MS_MOVING...); t_end=2)
        @info "DD2's moving star, h = 3/2, t = 2M: " * ms_line(s)
        @test abs(s.off[1]) < 1e-3 && maximum(abs, s.off[2:3]) < 1e-10
        @test abs(s.dM) < 1e-8
    end
else
    @tier :full @testset "The tabulated star moves along offset + v t" begin end
end

@tier :full @testset "The star's path over 2.6 converges to offset + v t" begin
    # Guards the same over a longer way, as a rate: `t = 20M`, `2.6` along `x`, a third of the
    # star's radius, on `h = 3/2, 1, 3/4` with MC. A force that does not belong there — a
    # metric at a stage's wrong time — moves the star by an amount that does not converge.
    # Measured: `−1.21e−2`, `−4.6e−3`, `−1.3e−3`, a rate of 3.2 from the first to the last.
    s = [ms_run(ms_case(; roots, offset=(-1.3, 0, 0)); t_end=20, chunk=5)
         for roots in (2, 3, 4)]
    foreach((h, r) -> @info("The moving star, t = 20M, h = $h: " * ms_line(r)),
            ("3/2", "1", "3/4"), s)
    e = [abs(r.off[1]) for r in s]
    @test log(e[1] / e[2]) / log(3 / 2) > 1.8 && log2(e[1] / e[3]) > 1.8
    @test e[3] < 2e-3
    @test all(r -> maximum(abs, r.off[2:3]) < 1e-12, s)
end
