# The start of a run from data sampled at the vertices (`src/sampled_start.jl`; "The matter
# from the samples" and "Tests of the start" in `CODE.md`). A star with a known answer
# stands in for a solver's data: `sample_case` evaluates the case's own metric and matter at
# the points `sample_points` lists, and the start made from those numbers alone is compared
# with the case's, whose cell averages are Gauss's (`case_state!`). The polytrope of
# `helpers/tov_star.jl`, on the brick and on `helpers/balls.jl`'s balls, and DD2's star where
# the table is (`helpers/tables.jl`).

const SS = TreeGRRMHD

# The case's problem on its own mesh or, with `layout`, on that ball; `refine` as `evolve!`'s.
function ss_problem(@nospecialize(case), N; layout=case.layout, refine=nothing)
    c = MHDCase(case; layout)
    forest = layout === nothing ?
             Forest{Float64}(c.roots; N, periodic=c.periodic, extents=c.extents) :
             layout_forest(Float64, layout; N)
    refine === nothing || refine(forest)
    return c, MHDProblem(mhd_fields(Float64, forest; layout), c; limiter=:mc)
end

# The star's sample at `p`'s vertices. With `thermo` the sampled `s` and `Yₑ` are dropped.
function ss_sample(p, c; from=c, r₁=Inf, r₀=r₁, thermo=nothing, t=0.0, kw...)
    pts = sample_points(p; r₁)
    d = sample_case(from, pts, t)
    thermo === nothing || (d = merge(d, (; s=nothing, Yₑ=nothing)))
    return VertexSample(p, c, pts, t; d..., thermo, r₀,
                        Yₑ_atm=thermo === nothing ? 0.5 : nothing, kw...)
end

function ss_start(p, c, smp; order=4)
    u = statevector(SS.evolved_sets(p))
    return u, sampled_state!(u, p, c, smp, smp.t; order)
end

# The differences of `√γ D` and `√γ τ` between two states, by region of the star: L1 (the
# integral over the region) and the largest, `:inside` more than 3 below the surface,
# `:surface` from there to 2 above it, `:outside`.
function ss_errors(p, c, u, uref)
    R̄ = SS.star_metric(c.fields.w).R̄
    a = Array(statearray(u .- uref, p.sets, 1))
    h = Array(p.spacings)
    e = Dict((r, n) => zeros(2) for r in (:inside, :surface, :outside) for n in (:l1, :max))
    bl_each_cell(p) do x, b, I
        r = sqrt(sum(abs2, x))
        reg = r < R̄ - 3 ? :inside : r < R̄ + 2 ? :surface : :outside
        for (k, v) in enumerate((SS.U_D, SS.U_TAU))
            d = abs(a[Tuple(I)..., v, b])
            e[(reg, :l1)][k] += d * h[b]^3
            e[(reg, :max)][k] = max(e[(reg, :max)][k], d)
        end
    end
    return e
end
ss_rates(e1, e2) = Dict(k => log2.(e1[k] ./ e2[k]) for k in keys(e1))
ss_fmt(d; digits=2) =
    join(("$(k[1])/$(k[2]) $(round.(v; sigdigits=digits + 1))" for (k, v) in sort(collect(d))), ", ")

# The errors of the start at each `N`, one entry an order of the average.
function ss_convergence(@nospecialize(case), Ns; orders=(4,), layout=nothing, refine=nothing)
    res = Any[]
    for N in Ns
        c, p = ss_problem(case, N; layout, refine)
        smp = ss_sample(p, c)
        ue = exact_state(p, c, 0.0)
        push!(res, map(orders) do order
            u, cells = ss_start(p, c, smp; order)
            (; cells, e=ss_errors(p, c, u, ue))
        end)
    end
    return res
end

@testset "The metric both packages start from is the sample, and the sample of a metric is that metric at the owned vertices" begin
    # Guards the points and the adapter: a position that is not the kernels', an index or a
    # slot out of order, or a missing closing plane of the closed box would hand `Mv` and
    # TreeGH another vertex's metric. A moving metric with a shift (Kerr-Schild at `a =
    # M/2`, away from the hole, the first root refined) so that every one of the 16 numbers
    # is its own; against `SampledADM`, the same metric through the contract's analytic
    # adapter, whose kernel rounds apart from the host's sampling. Then the refusals of the
    # contract's binding.
    prov = Analytic(SS.SpacetimeMetrics.KerrSchild(1.0, 0.5))
    ext = ntuple(_ -> (2.0, 6.0), 3)
    gas = tv_case()
    c = sampled_case(Float64; eos=gas.eos, proj=gas.proj, pol=gas.pol, Yₑ_atm=0.5, provider=prov,
                     extents=ext, roots=2)
    c, p = ss_problem(c, 10; refine=f -> (refine!(f, [first(f.leaves)]); balance!(f)))
    forest = p.f.U.forest
    pts = sample_points(p)
    @test length(pts) == 11^3 * nleaves(forest)
    smp = ss_sample(p, c)
    vm = VertexMetricSet(Float64, forest; boundary=prov)
    SS.vertex_metric!(vm, SampledADM(prov.metric, vm, 0.0), 0.0)
    own = (5:15, 5:15, 5:15)
    ref = copy(vm.M.work[own..., :, :])
    SS.vertex_metric!(vm, smp, 0.0)
    got = vm.M.work[own..., :, :]
    @test got == smp.M.work                          # `Mv` copies the sample, bit for bit
    worst = maximum(abs, got .- ref)
    @info "Mv from the sample against the analytic adapter's: $worst; largest value " *
          "$(maximum(abs, ref))"
    @test worst ≤ 64 * eps(maximum(abs, ref))
    a = smp(vm.M)((3, 4, 11), 2)
    @test a.α == smp.M.work[3, 4, 11, 1, 2] && a.β[3] == smp.M.work[3, 4, 11, 4, 2] &&
          a.γ[2, 3] == a.γ[3, 2] == smp.M.work[3, 4, 11, 9, 2] &&
          a.K[1, 3] == a.K[3, 1] == smp.M.work[3, 4, 11, 13, 2]
    @test_throws "vertex set" smp(p.f.U)
    @test_throws "another forest" smp(ss_problem(c, 10)[2].f.Φ)
end

@testset "A cell's average from the vertices is fourth order inside the star and second over its surface, where the corners' mean is second everywhere" begin
    # Guards the average (`sampled_average_kernel!`): a wrong weight, a stencil off by one
    # vertex, a primitive or an undensitized density averaged in the place of `√γ D`, or a
    # ghost vertex not filled, costs the order inside; a difference across the surface
    # rings there. Against `case_state!`'s Gauss averages of the polytrope at `h = 1` and
    # `1/2` (8 blocks), `√γ D` and `√γ τ`. Measured: inside, L1 at rates 3.91 and 3.87 and
    # the largest at 3.70 and 3.60, against 1.98 and 1.96 for the corners' mean, whose error
    # at `h = 1/2` is 101 times larger. In the surface's layer L1 falls at 1.97 and 3.39, the
    # largest at 1.14 and 2.50: `D ∝ R̄ − r` has a kink there.
    r1, r2 = ss_convergence(tv_case(), (16, 32); orders=(4, 2))
    q4, q2 = ss_rates(r1[1].e, r2[1].e), ss_rates(r1[2].e, r2[2].e)
    gain = r2[2].e[(:inside, :l1)] ./ r2[1].e[(:inside, :l1)]
    @info "The sampled polytrope at N = 32: $(r2[1].cells); errors of (√γD, √γτ) " *
          "$(ss_fmt(r2[1].e)); rates $(ss_fmt(q4)); the corners' mean: errors " *
          "$(ss_fmt(r2[2].e)), rates $(ss_fmt(q2)), inside $gain times larger"
    @test all(q4[(:inside, :l1)] .> 3.7) && all(q4[(:inside, :max)] .> 3.4)
    @test all(q4[(:surface, :l1)] .> 1.9) && all(q4[(:surface, :max)] .> 0.8)
    @test all(1.8 .< q2[(:inside, :l1)] .< 2.2)
    @test all(gain .> 40)
    # The averaged cells cover the star's inside, and no cell is unaccounted for.
    @test sum(values(r2[1].cells)) == 8 * 32^3 && r2[2].cells.wide == 0
    @test r2[1].cells.atmosphere == r2[2].cells.atmosphere
end

# The sums over the cells that are not atmosphere of the state's first five densities, `h³`
# the weight, and of `√γ D`'s means of the cells' eight vertices, from the sample itself.
function ss_totals(p, smp, u)
    a = Array(statearray(u, p.sets, 1))
    ρ = Array(smp.Q.work)[:, :, :, SS.Q_RHO, :]
    M = Array(smp.M.work)
    sg(i, j, k, b) = SS.metric_of(SVector{16}(view(M, i, j, k, :, b))).sqrtγ
    N = size(a, 1)
    tot, vertices = zeros(5), 0.0
    for b in axes(a, 5), k in 1:N, j in 1:N, i in 1:N
        eight = CartesianIndices((i:(i + 1), j:(j + 1), k:(k + 1)))
        any(I -> ρ[I, b] > smp.atm[1], eight) || continue
        h³ = p.spacings[b]^3
        for (n, v) in enumerate((SS.U_D, SS.U_TAU, SS.U_DYE, SS.U_DS, SS.U_S))
            tot[n] += a[i, j, k, v, b] * h³
        end
        vertices += sum(I -> sg(Tuple(I)..., b) * ρ[I, b], eight) / 8 * h³
    end
    return tot, vertices
end

@testset "The cells' total is the trapezoid sum of the vertices to round-off, whatever is done at the surface, and keeps its order across a coarse-fine face" begin
    # Guards the conservation of the total: an average chosen cell by cell, or a term
    # that the two cells on its face make differently, leaves `h²/12 ∮ ∂ₙ(√γ D)` over the
    # surface between them (0.6% of a binary's rest mass at `h = 0.6`).
    # Where the star's middle is refined, coarse-fine faces cut it at `|x_i| = 5.3`, and the
    # total is no longer one trapezoid's: the corners' mean misses `(h_c² − h_f²)/12 ∮ ∂ₙ`
    # over them, second order, which both sides' terms make up. Measured, `h = 1.3` and `2/3`
    # outside: 1.1·10⁻³ and 4·10⁻⁵ of the mass, the corners' mean 1.2·10⁻² and 2.8·10⁻³.
    c, p = ss_problem(tv_case(), 16)
    smp = ss_sample(p, c)
    (t4, v), (t2, _) = (ss_totals(p, smp, ss_start(p, c, smp; order)[1]) for order in (4, 2))
    @test t4[1] ≈ v rtol = 1e-13
    @test all(isapprox.(t4[1:4], t2[1:4]; rtol=1e-13)) && t4[5] == 0
    c0 = tov_case(Float64; L=16, roots=3)
    miss = map((8, 16)) do N
        c, p = ss_problem(c0, N; refine=f -> tov_boxes!(f, c0; half_width=5))
        smp = ss_sample(p, c)
        D(u) = SS.conserved_totals(p, u)[SS.U_D]
        M = D(exact_state(p, c, 0.0))
        map(order -> D(ss_start(p, c, smp; order)[1]) / M - 1, (4, 2))
    end
    @info "The sampled star's rest mass, its middle refined, against Gauss's averages, orders " *
          "4 and 2: $(miss[1]) at N = 8, $(miss[2]) at N = 16"
    @test abs(miss[2][1]) < 2e-4 && abs(miss[2][1]) < abs(miss[2][2]) / 10
    @test 1.8 < log2(miss[1][2] / miss[2][2]) < 2.3
end

@tier :gate @testset "The average keeps its order across a coarse-fine face and on the shells of a ball, with matter beyond the glues" begin
    # Guards the ghosts of the vertices' conserved state, which only TreeAMR's fill makes:
    # across a coarse-fine face through the star (the first root refined) a prolongation
    # narrower than width 4, and on the small-cube ball, whose shells hold most of the star,
    # a glue copied rather than interpolated or an average that forgets `|𝒥|`. Measured
    # inside: refined, L1 at 3.90 and 3.87 (`N = 16`, 32); the ball, 3.98 and 3.96 (`N = 8`,
    # 16).
    one_fine(f) = (refine!(f, [first(f.leaves)]); balance!(f))
    r1, r2 = ss_convergence(tv_case(), (16, 32); refine=one_fine)
    q = ss_rates(r1[1].e, r2[1].e)
    b1, b2 = ss_convergence(tv_case(), (8, 16); layout=BL_SMALL_CUBE_BALL)
    qb = ss_rates(b1[1].e, b2[1].e)
    @info "The sampled polytrope, one root refined: $(r2[1].cells), rates $(ss_fmt(q)); on " *
          "the small-cube ball: $(b2[1].cells), rates $(ss_fmt(qb))"
    @test all(q[(:inside, :l1)] .> 3.7) && all(q[(:surface, :l1)] .> 1.9)
    @test all(qb[(:inside, :l1)] .> 3.7) && all(qb[(:surface, :l1)] .> 1.9)
end

@testset "On a ball the start is the sample inside r₀ and the background beyond r₁, the star the brick's and the shells at rest" begin
    # Guards the blend and the start on a forest of patches: a vertex beyond `r₁` that
    # still holds a sample (or `NaN`, since none is asked for there), a weight that is not
    # exactly 1 or 0 outside the blend, a component of a vector left in a patch's axes, or
    # an atmosphere that moves. The polytrope in the cube of the stars' ball, blended over
    # `16 < r < 30` into the metric of another star (`ρ_c = 1.2·10⁻³`) as the background, so
    # that the two differ everywhere. The copies of a glued vertex are unified, so beyond
    # `r₁` the comparison is to rounding.
    star = tov_case(Float64; L=16, roots=4)
    bg = tov_case(Float64; L=16, roots=4, ρ_c=1.2e-3).provider
    r₀, r₁ = 16.0, 30.0
    c = sampled_case(Float64; eos=star.eos, proj=star.proj, pol=star.pol, Yₑ_atm=0.5,
                     provider=bg, extents=star.extents, roots=4, layout=BL_STAR_BALL)
    c, p = ss_problem(c, 8)
    s₀ = star.fields.w.s
    smp = ss_sample(p, c; from=star, r₀, r₁, thermo=ρ -> (s₀, 0.5))
    pos = SS.VertexPositions(p)
    n = Dict(:sample => 0, :blend => 0, :background => 0)
    worst = Dict(k => 0.0 for k in keys(n))
    for b in axes(smp.M.work, 5), k in 1:9, j in 1:9, i in 1:9
        x = pos((i, j, k), b)
        r = sqrt(sum(abs2, x))
        g = SVector{16}(view(smp.M.work, i, j, k, :, b))
        gs = SVector{16}(SS.background_adm(star.provider, 0.0, x))
        gb = SVector{16}(SS.background_adm(bg, 0.0, x))
        w = SS.blend_weight(r, r₀, r₁)
        reg = r ≤ r₀ ? :sample : r ≥ r₁ ? :background : :blend
        n[reg] += 1
        worst[reg] = max(worst[reg], maximum(abs, g - (w * gs + (1 - w) * gb)))
        r ≥ r₁ && (worst[reg] = max(worst[reg], maximum(abs, g - gb)))
    end
    @test length(sample_points(p; r₁)) == n[:sample] + n[:blend] < length(sample_points(p))
    @test all(k -> n[k] > 1000 && worst[k] < 1e-14, keys(n))
    # The weight: 1 and 0 at its ends with two vanishing derivatives, and monotone.
    f(r) = SS.blend_weight(r, r₀, r₁)
    d(g) = r -> ForwardDiff.derivative(g, r)
    @test f(r₀) === 1.0 && f(r₁) === 0.0 && f(23.0) == 0.5
    @test all(r -> abs(d(f)(r)) < 1e-9 && abs(d(d(f))(r)) < 1e-5, (r₀ + 1e-6, r₁ - 1e-6))
    @test issorted(f.(range(r₀, r₁; length=101)); rev=true)
    # The state: the star's cells are the brick's, bit for bit, and beyond the cube
    # everything is the atmosphere at rest, `√γ D` the background's to fourth order.
    u, cells = ss_start(p, c, smp)
    cb, pb = ss_problem(star, 8)
    ub, cellsb = ss_start(pb, cb, ss_sample(pb, cb; thermo=ρ -> (s₀, 0.5)))
    @test (cells.wide, cells.corners) == (cellsb.wide, cellsb.corners)
    matter(q, v) = (a = Array(statearray(v, q.sets, 1));
                    sort([a[I, SS.U_D, b] for b in axes(a, 5) for I in CartesianIndices((8, 8, 8))
                          if a[I, SS.U_D, b] > 1e-8]))
    @test matter(p, u) == matter(pb, ub)
    @test bl_speeds(p, u) == (; shells=0.0, cube=0.0)
    a, ae = (Array(statearray(v, p.sets, 1)) for v in (u, exact_state(p, c, 0.0)))
    out = 0.0
    bl_each_cell(p) do x, b, I
        sum(abs2, x) > (r₁ + 6)^2 || return
        out = max(out, abs(a[Tuple(I)..., 1, b] / ae[Tuple(I)..., 1, b] - 1))
    end
    @info "The blended start on the ball: vertices $n, worst $worst; $cells; the " *
          "atmosphere's √γD beyond r₁ against Gauss's average $out"
    @test 0 < out < 1e-5
    @test all(iszero, view(u, (8^3 * 10 * nleaves(p.f.U.forest) + 1):length(u)))
    @test isunified(u, SS.state_sets(p), SS.state_schedules(p))
end

# One step of `Δt` from `u` in the metric provider `metric`, as a script that owns the loop
# takes it (`bin/tov_cowling.jl`).
function ss_step(p, u, Δt, metric)
    f!(du, u, p, t) = (SS.prepare!(p, u, t; metric); SS.rhs!(du, p, t; metric); nothing)
    g!(U, u★, γΔt, p, t) = SS.stage_solve!(U, u★, γΔt, p, t; metric)
    prob = IRK.IMEXProblem(f!, g!, copy(u), (0.0, Δt), p)
    integ = IRK.init(prob, IRK.IMEXSSP3433(); dt=Δt, partition=:even,
                     stage_limiter=(u, _, p, t) -> SS.stage_limit!(u, p, t; metric),
                     step_limiter=(u, _, p, t) -> SS.step_limit!(u, p, t; metric))
    IRK.solve!(integ)
    return integ.u
end

# The first step from the sample at `N` cells a block, the metric the vertex metric filled by
# the sample, against the analytic start's in the analytic metric.
function ss_first_step(@nospecialize(case), N)
    c, p = ss_problem(case, N)
    smp = ss_sample(p, c)
    vm = VertexMetricSet(Float64, p.f.U.forest; boundary=c.provider)
    metric = SS.vertex_metric!(vm, smp, 0.0)
    u, cells = ss_start(p, c, smp)
    ue = exact_state(p, c, 0.0)
    recovery = (first_recovery(p, u, 0.0; metric), first_recovery(p, ue, 0.0))
    Δt = 0.4 / (3 * SS.max_rate(p, ue, 0.0))
    v, ve = ss_step(p, u, Δt, metric), ss_step(p, ue, Δt, c.provider)
    ρ(w, m) = (SS.update_primitives!(p, w, 0.0; metric=m);
               mesh_mapreduce(identity, max, 0.0, p.f.P; vars=SS.P_RHO))
    drift = (ρ(v, metric) / ρ(u, metric) - 1, ρ(ve, c.provider) / ρ(ue, c.provider) - 1)
    return (; cells, recovery, Δt, drift, before=ss_errors(p, c, u, ue),
            after=ss_errors(p, c, v, ve))
end

@testset "The first step from the sample is the analytic start's to the sampling's error, and only the atmosphere is repaired" begin
    # Guards the start as a run sees it, the matter from the averages and the metric from
    # `Mv` filled by the same sample: a state the recovery does not read back would be
    # floored (counted), and a pressure or a metric out of step with the other would move
    # the star in the first step, on top of what the two starts differ by. At `h = 1.6`,
    # where only 64 cells have every term whole: measured, after the step the L1 differences
    # of `√γ D` and `√γ τ` are 0.99 and 0.96 of the start's inside and 0.82 and 0.90 at the
    # surface. The few repairs outside the atmosphere are the polytrope's own surface, whose
    # averages are hotter than its entropy window allows, as in the analytic start.
    r = ss_first_step(tv_case(), 10)
    @info "The first step at h = 1.6, Δt = $(r.Δt): $(r.cells); recovery $(r.recovery[1]), " *
          "the analytic start's $(r.recovery[2]); ρ_c moves by $(r.drift[1]) and " *
          "$(r.drift[2]); differences at the start $(ss_fmt(r.before)), after the step " *
          "$(ss_fmt(r.after))"
    @test r.recovery[1].floored == 0
    @test r.recovery[1].atmosphere == r.cells.atmosphere
    @test all(k -> all(r.after[(k, :l1)] .< 1.1 .* r.before[(k, :l1)]), (:inside, :surface))
end

@tier :gate @testset "The first step's difference from the analytic start's falls at fourth order inside the star" begin
    # Guards what one resolution cannot show: that the metric's interpolation and the
    # averages are out of step by the truncation error of a fourth-order start and no more.
    r1, r2 = ss_first_step(tv_case(), 16), ss_first_step(tv_case(), 32)
    q = ss_rates(r1.after, r2.after)
    @info "The first step at h = 1 and 1/2: ρ_c moves by $(r1.drift) and $(r2.drift); " *
          "differences after it $(ss_fmt(r2.after)), rates $(ss_fmt(q))"
    @test all(q[(:inside, :l1)] .> 3.5) && all(q[(:surface, :l1)] .> 1.8)
    @test r1.recovery[1].floored == r2.recovery[1].floored == 0
end

@testset "The start refuses a field, a state that is none, and thermodynamics given twice or not at all" begin
    # Guards the arguments: a start from sampled data has `A = Φ̃ = E = 0`, so a case whose
    # boundary holds a field, or a background field, would jump at the outer face; data
    # that are not a spacetime or not matter would stop the first recovery, or not stop it.
    c, p = ss_problem(tv_case(), 8)
    pts = sample_points(p)
    d = sample_case(c, pts, 0.0)
    make(; kw...) = VertexSample(p, c, pts, 0.0; Yₑ_atm=0.5, merge(d, values(kw))...)
    smp = make()
    @test_throws "Yₑ_atm" VertexSample(p, c, pts, 0.0; d...)
    @test_throws "exactly one" make(; thermo=ρ -> (5.0, 0.5))
    @test_throws "exactly one" make(; s=nothing, Yₑ=nothing)
    @test_throws "together" make(; s=nothing)
    @test_throws "values for" make(; α=d.α[2:end])
    @test_throws "3 components" make(; v=d.v[1:2])
    @test_throws "0 ≤ r₀ ≤ r₁" make(; r₀=-1)
    centre = argmax(d.ρ)
    spoil(a, x) = (b = copy(a); b[centre] = x; b)
    @test_throws "metric is not finite" make(; α=spoil(d.α, NaN))
    @test_throws "positive definite" make(; γ=(spoil(d.γ[1], -1.0), d.γ[2:6]...))
    @test_throws "below light" make(; v=(spoil(d.v[1], 1.0), d.v[2:3]...))
    # A vacuum's other primitives are not read.
    void = argmin(d.ρ)
    s = copy(d.s)
    s[void] = NaN
    @test make(; s) isa VertexSample
    u = statevector(SS.evolved_sets(p))
    @test_throws "order = 3" sampled_state!(u, p, c, smp, 0.0; order=3)
    @test_throws "made for t" sampled_state!(u, p, c, smp, 1.0)
    @test_throws "another forest" sampled_state!(u, ss_problem(tv_case(), 8)[2], c, smp, 0.0)
    cm = magnetized_tov_case(Float64; σ₀=1e6, μ_max=10, L=16, roots=2)
    @test_throws "no magnetic field" sampled_state!(u, p, cm, smp, 0.0)
    pB = SS.rebuild(p; 𝔅̄=SVector(0.0, 0.0, 1e-3))
    @test_throws "background field" sampled_state!(u, pB, c, smp, 0.0)
    # The data's own pressure, one per cent high: the mismatch says so, and its absence.
    pm = pressure_mismatch(p, make(; p_sample=1.01 .* d.p_sample))
    @test abs(pm.max + 1 / 101) < 1e-12 && abs(pm.mean - 1 / 101) < 1e-12
    @test_throws "own pressure" pressure_mismatch(p, make(; p_sample=nothing))
    # A forest refined in place is the same object and another mesh: the old points, with
    # as many data, would be read at the wrong vertices.
    refine!(p.f.U.forest, [first(p.f.U.forest.leaves)])
    balance!(p.f.U.forest)
    p2 = MHDProblem(mhd_fields(Float64, p.f.U.forest), c; limiter=:mc)
    @test_throws "refined since the points" VertexSample(p2, c, pts, 0.0; Yₑ_atm=0.5, d...)
    @test_throws "refined since the sample" sampled_state!(
        statevector(SS.evolved_sets(p2)), p2, c, smp, 0.0)
end

@dd2_gated @testset "DD2's star from its density alone is the case's star, and no cell of it lies below the table's cold edge" begin
    # Guards the cold start as a binary will take it: the density at the vertices and
    # nothing else, `s` and `Yₑ` from the table's cold β-equilibrium slice
    # (`cold_beta_state`). Every vertex then lies on the coldest row, and the wide stencil,
    # which has negative weights, could give a cell less energy than the coldest state of
    # its density has: the first recovery would floor it, raising `√γ τ`. Counted, on the
    # suite's star (`tabulated_tov_tests.jl`, `N = 8`) at `h = 1` and `1/2`, at rest and
    # with the star's matter in motion, whose energy average has the momentum's to balance.
    # The count is shown to count by a state whose `√γ τ` is a hundredth too low.
    # What moves between the cells at the surface is what decides it: with differences alone,
    # scaled to keep `√γ D` and `√γ τ` positive, 3224 cells of the star at `h = 1/2` were.
    # Measured: no cell floored, at rest or in motion. An average has more energy than the
    # coldest state of its average density, by the variance of the density in the cell: the
    # least excess, at the star's centre, is between 5·10⁻³ and 10⁻² of `√γ τ` at `h = 1` and
    # between 10⁻³ and 2·10⁻³ at `h = 1/2` (the case's Gauss averages have the same), so it
    # falls as `h²` where the stencil's error falls as `h⁴`.
    d = dd2_table()
    c0 = tabulated_tov_case(Float64; d.table, d.eos, ρ_c=9.4e-4, ρ_min=1e-10, L=16, roots=4)
    cold = cold_beta_state(SS.EntropyEOS.cold_beta_slice(d.table, d.eos))
    res = map((0, 1)) do levels
        c, p = ss_problem(c0, 8; refine=f -> tov_boxes!(f, c0; levels))
        smp = ss_sample(p, c; thermo=cold)
        u, cells = ss_start(p, c, smp)
        ue = exact_state(p, c, 0.0)
        pts = sample_points(p)
        s = sample_case(c, pts, 0.0)
        Ω = 0.02
        v = ([0.1 - Ω * y for y in pts.y], [Ω * x for x in pts.x], zero(pts.x))
        um, _ = ss_start(p, c, VertexSample(p, c, pts, 0.0; s..., v, s=nothing, Yₑ=nothing,
                                            thermo=cold))
        (; cells, e=ss_errors(p, c, u, ue), rest=first_recovery(p, u, 0.0),
         exact=first_recovery(p, ue, 0.0), moving=first_recovery(p, um, 0.0),
         mismatch=pressure_mismatch(p, smp), dense=pressure_mismatch(p, smp; above=1e-5),
         cooled=(levels == 0 ? (a = statearray(u, p.sets, 1); a[:, :, :, SS.U_TAU, :] .*= 0.99;
                                first_recovery(p, u, 0.0)) : nothing))
    end
    r1, r2 = res
    q = ss_rates(r1.e, r2.e)
    @info "DD2's star from its density: h = 1 $(r1.cells), h = 1/2 $(r2.cells); rates " *
          "$(ss_fmt(q)); recovery at rest $(r2.rest), the case's $(r2.exact); in motion " *
          "$(r1.moving) and $(r2.moving); cooled $(r1.cooled); p_table/p_sample − 1 " *
          "$(r2.mismatch), above 10⁻⁵ $(r2.dense)"
    @test all(q[(:inside, :l1)] .> 3.5) && all(q[(:surface, :l1)] .> 1.7)
    @test all(r -> r.rest.floored == r.rest.other == 0, res)
    @test all(r -> r.moving.floored == r.moving.other == 0, res)
    @test r1.cooled.floored > 500 && r1.cooled.floor_τ > 0
    @test all(r -> r.rest.atmosphere == r.cells.atmosphere, res)
end
