# Step 24, rung P1a of "Every patch: the ladder" in `CODE.md`: the cells' half of the
# scheme on a mapped patch ("The mapped patch", "The scheme on a mapped patch"). A brick
# under a smooth periodic displacement of the tests' own (`helpers/wavy_box.jl`), with no
# field (`B = 0`; the fields' half is step 25's): the geometry's numbers are the mesh's,
# a uniform flow is a fixed point of the fluxes' divergence (and is not with the analytic
# frame's areas and volumes, the negative control), sound and entropy waves converge at
# the brick's order, and every total is conserved to rounding. Uses `recovery_states.jl`'s
# `rec_allocations`.

using TreeMultiPatch: SevenPatchBall, layout_forest
using SpacetimeMetrics: KerrSchild, Minkowski, boost
using StaticArrays: SVector

const MC = TreeGRRMHD
const MC_EOS = TreeGRRMHD.EntropyEOS
const MC_GAS = MC.case_gas(Float64, 5 // 3)

# A plane wave on the ideal gas, with no field, on the box `[0, 1]ᴰ`: `k` the wave
# vector (`2π` times integers, one period across the box along each axis), `v₀` the
# background flow. The entropy wave carries `ρ = ρ₀(1 + A sin(k·(x − v₀ t)))` at the
# uniform pressure `p₀`, an exact solution at any amplitude; the sound wave is the linear
# acoustic wave about a fluid at rest, `ρ = ρ₀(1 + A sin φ)`, `v = c_s A sin φ k̂`,
# isentropic, `φ = k·x − c_s|k|t`, `c_s² = Γp₀/(ρ₀h₀)`, exact to `O(A²)`. `A = 0` is a
# uniform flow. In the gas's entropy window for `p₀ = ρ₀ = 1` and `A ≤ 1/10`. The entropy
# is the ideal gas's `s(K) = s(K₀) + ln(K/K₀)/(Γ − 1)` (checked against EntropyEOS's
# `polytropic_entropy`, which allocates, at construction), so that the callback allocates
# nothing in a kernel.
struct MCPlaneWave{T}
    k::SVector{3,T}
    v₀::SVector{3,T}
    ρ₀::T
    p₀::T
    Γ::T
    A::T
    c_s::T
    sound::Bool
    s₀::T
end

@inline mc_entropy(w::MCPlaneWave, K) = w.s₀ + log(K * w.ρ₀^w.Γ / w.p₀) / (w.Γ - 1)

@inline function (w::MCPlaneWave{T})(x::SVector{3,T}, t) where {T}
    kn = sqrt(sum(w.k .* w.k))
    if w.sound
        a = w.A * sin(sum(w.k .* x) - w.c_s * kn * t)
        ρ, K, v = w.ρ₀ * (1 + a), w.p₀ / w.ρ₀^w.Γ, w.v₀ + (w.c_s * a / kn) * w.k
    else
        ρ = w.ρ₀ * (1 + w.A * sin(sum(w.k .* (x - w.v₀ * t))))
        K, v = w.p₀ / ρ^w.Γ, w.v₀
    end
    z = zero(SVector{3,T})
    return ρ, v, mc_entropy(w, K), T(1 // 2), z, z
end

struct MCNoPotential end
@inline (::MCNoPotential)(x::SVector{3,T}, t) where {T} = zero(SVector{3,T}), zero(T)

function mc_wave_case(D; sound=false, A=0.0, k=ntuple(_ -> 1, D), v₀=(0.0, 0.0, 0.0),
                      roots, layout=nothing, provider=Flat(), 𝔅̄=nothing)
    ρ₀, p₀, Γ = 1.0, 1.0, 5 / 3
    c_s = sqrt(Γ * p₀ / (ρ₀ + Γ / (Γ - 1) * p₀))
    kv = SVector{3}(ntuple(i -> i ≤ D ? 2π * k[i] : 0.0, 3))
    s₀ = MC_EOS.polytropic_entropy(MC_GAS, p₀ / ρ₀^Γ)
    w = MCPlaneWave(kv, SVector{3}(Float64.(v₀)), ρ₀, p₀, Γ, Float64(A), c_s, sound, s₀)
    @assert mc_entropy(w, 0.8) ≈ MC_EOS.polytropic_entropy(MC_GAS, 0.8) rtol = 1e-14
    return MHDCase(Float64, Val(D); fields=w, potential=MCNoPotential(), eos=MC_GAS,
                   MC.recovery_options(MC_GAS, 1e-9)..., model=Vacuum(), provider, 𝔅̄,
                   periodic=true, extents=ntuple(_ -> (0.0, 1.0), D),
                   roots=ntuple(_ -> roots, D), layout)
end

mc_box(D, roots; ε=0.04, frame=:mesh) =
    WavyBox(ntuple(_ -> 0.0, D), ntuple(_ -> 1.0, D), ntuple(_ -> roots, D), ε; frame)

mc_problem(case, layout; N=8, limiter=:mc) =
    MHDProblem(mhd_fields(Float64, layout_forest(Float64, layout; N); layout), case;
               limiter)

# Every owned cell's index and block, of a problem's cell set.
mc_cells(p::MHDProblem{T,D}) where {T,D} =
    [(Tuple(I), b) for b in 1:nblocks(p.f.U)
     for I in CartesianIndices(ntuple(_ -> p.f.U.forest.N, D))]

@testset "The mapped geometry is the mesh's: the areas close every cell, the volumes tile the box: D=$D" for D in
                                                                                                        (2,
                                                                                                         3)
    # Guards `src/geometry.jl`'s queries on a non-affine patch: an area or a volume
    # not the mesh's through the mapped vertices (a cell's six areas not summing to zero,
    # the volumes not tiling the periodic box exactly), a chord or a Jacobian not the
    # map's, the handedness wrong, `K` not `J`'s inverse, and a query that allocates
    # or does not infer (it runs in every kernel). Measured: the areas close every cell
    # to 4e−16 of an area, the volumes sum to the box's to 2e−16.
    box = mc_box(D, 2)
    p = mc_problem(mc_wave_case(D; roots=2, layout=box), box)
    g, pa = p.geometry, Array(p.patches)
    o, hs = Array(p.origins), Array(p.spacings)
    @test g isa Mapped && !MC.brick_block(g, pa, 1)
    worst = 0.0
    for (n, b) in mc_cells(p)
        sum3 = sum(ntuple(Val(D)) do a
            n⁺ = ntuple(e -> e == a ? n[e] + 1 : n[e], Val(D))
            MC.face_area(g, pa, o[b], hs[b], n⁺, Val(a), b) -
            MC.face_area(g, pa, o[b], hs[b], n, Val(a), b)
        end)
        worst = max(worst, maximum(abs, sum3))
        @test MC.cell_volume(g, pa, o[b], hs[b], n, b) > 0
    end
    @test worst ≤ 4 * eps()
    @test MC.domain_volume(g, p, p.f.U.forest) ≈ 1 atol = 4 * eps()
    # One point, against the map itself.
    n, b, h = ntuple(e -> e + 1, D), 1, hs[1]
    vx(v) = TreeAMR.chart_map(box, Tuple(MC.point_x(o[b], h, v, Val(ntuple(_ -> 1, D))))[1:D],
                              1)
    x0, x1 = vx(n), vx(ntuple(e -> e == 1 ? n[e] + 1 : n[e], D))
    @test MC.edge_chord(g, pa, o[b], h, n, Val(1), b)[1:D] ≈ collect((x1 .- x0) ./ h)
    vc = Val(ntuple(_ -> 0, D))
    J = MC.jacobian(g, pa, o[b], h, n, vc, b)
    ζ = MC.point_x(o[b], h, n, vc)
    Jξ = TreeAMR.chart_jacobian(box, Tuple(ζ)[1:D], 1)
    @test all(J[i, a] == Jξ[i][a] for i in 1:D, a in 1:D)
    @test MC.inverse_jacobian(g, pa, o[b], h, n, vc, b) * J ≈ [1 0 0; 0 1 0; 0 0 1]
    @test MC.jacobian_det(g, pa, o[b], h, n, vc, b) ≈ MC.det3(J)
    @test MC.handedness(g, pa, h, b) === 1.0
    @test MC.point_position(g, pa, o[b], h, n, vc, b)[1:D] ≈
          collect(TreeAMR.chart_map(box, Tuple(ζ)[1:D], 1))
    # The volume of a cell near its curved one, `|𝒥|` at its centre, to `O(h²)`.
    @test MC.cell_volume(g, pa, o[b], h, n, b) ≈ MC.jacobian_det(g, pa, o[b], h, n, vc, b) rtol = 0.02
    if D == 2
        # A face in 2D is a prism's side: `𝐒_1 = ℓ_2 × e_z`.
        ℓ = MC.edge_chord(g, pa, o[b], h, n, Val(2), b)
        @test MC.face_area(g, pa, o[b], h, n, Val(1), b) ≈ [ℓ[2], -ℓ[1], 0]
    end
    @test (@inferred MC.face_area(g, pa, o[b], h, n, Val(1), b)) isa SVector{3,Float64}
    @test (@inferred MC.cell_volume(g, pa, o[b], h, n, b)) isa Float64
    @test rec_allocations(MC.face_area, g, pa, o[b], h, n, Val(1), b) == 0
    @test rec_allocations(MC.cell_volume, g, pa, o[b], h, n, b) == 0
    @test rec_allocations(MC.inverse_jacobian, g, pa, o[b], h, n, vc, b) == 0
    # The initial cell average over the mapped cell runs in a kernel too.
    w = mc_wave_case(D; A=0.1, roots=2).fields
    @test rec_allocations(MC.case_cell_average, g, pa, o[b], h, n, b, w, MC_GAS, Flat(),
                          0.0) == 0
end

@testset "A left-handed patch's normals point along its axes and its volumes are positive" begin
    # Guards the handedness `s_p` ("The mapped patch" in `CODE.md`): on the seven-patch
    # ball's shells over the cube's low faces, which are left-handed, a covector `n_a =
    # s_p 𝐒_a` against `+ζ^a`, or a negative volume, would turn every flux there.
    ball = SevenPatchBall(1.0, 4.0, (4, 2))
    g = MC.geometry(Float64, ball)
    o, h, n = ((0.0, 0.0, 0.0), (0, 0, 0)), 0.125, (3, 2, 5)
    signs = map(2:7) do p
        pa = Int32[p]
        s = MC.handedness(g, pa, h, 1)
        J = MC.jacobian(g, pa, o, h, n, Val((0, 0, 0)), 1)
        @test sign(MC.det3(J)) == s
        @test MC.cell_volume(g, pa, o, h, n, 1) > 0
        for a in 1:3
            nf = MC.face_normal(g, pa, o, h, n, Val(a), 1)
            @test sum(nf .* J[:, a]) > 0
        end
        s
    end
    @test count(==(-1.0), signs) == 3 && count(==(1.0), signs) == 3
end

# The brick under `ε = 0` against the brick, both from the brick's state (the testsets
# below, in 2D and 3D).
function mc_brick_through(D)
    provider = Analytic(boost(Minkowski(), SVector(0.3, 0.1, -0.2)))
    k, v₀ = ntuple(e -> e, D), (0.2, -0.1, 0.1)
    box = mc_box(D, 2; ε=0.0)
    case = mc_wave_case(D; A=0.1, k, v₀, roots=2, provider)
    fb = Forest{Float64}(case.roots; N=8, periodic=case.periodic, extents=case.extents)
    pb = MHDProblem(mhd_fields(Float64, fb), case; limiter=:ppm)
    pl = mc_problem(MHDCase(case; layout=box), box; limiter=:ppm)
    @test !MC.brick_block(pl.geometry, pl.patches, 1)
    ub = exact_state(pb, case, 0.0)
    ul = exact_state(pl, MHDCase(case; layout=box), 0.0)
    @test isapprox(ul, ub; rtol=8 * eps(), atol=8 * eps())
    dub, dul = similar(ub), similar(ub)
    MC.mhd_rhs!(dub, ub, pb, 0.0)
    MC.mhd_rhs!(dul, ub, pl, 0.0)
    scale = maximum(abs, dub)
    @test scale > 0.1
    @info "A brick through the mapped arithmetic, D = $D" maximum(abs, dul - dub) / scale
    @test maximum(abs, dul - dub) ≤ 64 * eps() * scale
    @test MC.max_rate(pl, ub, 0.0) ≈ MC.max_rate(pb, ub, 0.0) rtol = 4 * eps()
    @test all(isapprox.(conserved_totals(pl, ub), conserved_totals(pb, ub); rtol=4 * eps(),
                        atol=4 * eps()))
    return nothing
end

@testset "A brick taken through the mapped arithmetic is the brick to rounding: D=2" begin
    # Guards the cells' mapped arithmetic against the brick's (`flux_kernel!`'s covector,
    # `matter_rhs_kernel!`'s volume, `light_kernel!`'s logical light cone, the totals'
    # `V`): with `ε = 0` the wavy box is the brick under the scale `L/n`, taken through the
    # non-affine branch, so its `du`, `Δt` and totals from the same state are the brick's
    # up to rounding, in a boosted metric whose shift and `γ_ij` reach every term of the
    # covector flux. Measured: equal to the bit, since the scale `L/n = 1/2` and the
    # spacing are powers of two and every area and volume is exact; asserted to rounding.
    mc_brick_through(2)
end

@full_tier @testset "A brick taken through the mapped arithmetic is the brick to rounding: D=3" begin
    # Guards the same in 3D, where each face's area is a cross product of two diagonals
    # out of a plane; in the full tier, as it compiles the 3D kernels' mapped branch
    # (23 s on the laptop) for a claim the 2D testset makes of the same code.
    mc_brick_through(3)
end

# A uniform flow through the wavy box, `t_end = 1/4`: the largest change of any cell
# variable over the run, relative to the variable's largest value.
function mc_uniform_drift(D, frame; provider=Flat())
    box = mc_box(D, 2; frame)
    v₀ = D == 2 ? (0.3, -0.2, 0.0) : (0.3, -0.2, 0.1)
    case = mc_wave_case(D; v₀, roots=2, layout=box, provider)
    r = evolve!(case, Val(D); N=8, t_end=1 // 4, limiter=:ppm)
    u0 = exact_state(r.p, case, 0.0)
    a, a0 = statearray(r.u, r.p.sets, 1), statearray(u0, r.p.sets, 1)
    drift = maximum(v -> maximum(abs, a[ntuple(_ -> Colon(), D)..., v, :] .-
                                      a0[ntuple(_ -> Colon(), D)..., v, :]) /
                         max(maximum(abs, a0[ntuple(_ -> Colon(), D)..., v, :]), 1e-300),
                    1:MC.NU)
    totals = maximum(abs.(conserved_totals(r.p, r.u) .- r.totals0) ./
                     max.(conserved_scales(r.p, u0), 1e-300))
    return (; drift, totals, r.nsteps)
end

# The uniform flow on the mesh's geometry and on the analytic frame's (the testsets
# below, in 2D and 3D).
function mc_uniform_check(D)
    provider = Analytic(boost(Minkowski(), SVector(0.2, -0.1, 0.1)))
    mesh = mc_uniform_drift(D, :mesh; provider)
    frame = mc_uniform_drift(D, :centre; provider)
    @info "A uniform flow on a wavy mesh, D = $D" mesh frame
    @test mesh.nsteps ≥ 20
    @test mesh.drift ≤ 4 * eps()
    @test mesh.totals ≤ 8 * eps() * mesh.nsteps
    @test frame.drift > 1e-3
    return nothing
end

@testset "A uniform flow stays uniform to rounding on a wavy mesh, and not with the analytic frame: D=2" begin
    # Guards free-stream preservation ("The mapped patch" in `CODE.md`): the areas from
    # the mesh's vertices close every cell, so a uniform state is a fixed point of the
    # fluxes' divergence on any mesh. A flux not contracted with the face's own area, a
    # divergence not over the cell's volume, a light cone not the covector's, or initial
    # data not uniform to the bit, would stir it. The negative control takes
    # TreeMultiPatch's `patch_frame` at the faces' and the cells' centres instead (the
    # curved cells' areas and volumes, to `O(h²)`), and drifts. In a boosted Minkowski
    # metric, uniform with a shift (the metric type `mc_brick_through` compiles for). Measured, at `t = 1/4`: the mesh's drift 0
    # in 2D (38 steps) and in 3D (56); the analytic frame's 1.8e−2 and 3.3e−2.
    mc_uniform_check(2)
end

@full_tier @testset "A uniform flow stays uniform to rounding on a wavy mesh, and not with the analytic frame: D=3" begin
    # Guards the same in 3D, in a boosted Minkowski metric whose shift and `γ_ij` reach
    # every term of the covector flux; in the full tier, a 3D study run twice, once per
    # geometry, each compiled for the IMEX step (48 s on the laptop).
    mc_uniform_check(3)
end

# The L1 errors of a wave against its exact solution at `t_end`, on the brick or on the
# wavy box at `roots = R` of `N = 8` cells, with the totals' drift over the run in units
# of `eps · scale · nsteps`, `scale` the largest of the totals' scales: a total near
# zero (the sound wave's momentum) is rounding against the fluxes that carry the others.
function mc_wave_errors(D, R, wavy; sound, t_end, limiter=:none)
    box = wavy ? mc_box(D, R) : nothing
    k = ntuple(_ -> 1, D)
    v₀ = sound ? (0.0, 0.0, 0.0) : D == 2 ? (0.3, -0.2, 0.0) : (0.3, -0.2, 0.1)
    case = mc_wave_case(D; sound, A=sound ? 1e-5 : 0.1, k, v₀, roots=R, layout=box)
    r = evolve!(case, Val(D); N=8, t_end, chunk=t_end, limiter)
    e = l1_errors(r.p, r.u, exact_state(r.p, case, r.t)).U
    scale = maximum(conserved_scales(r.p, r.u)[1:7])
    drift = maximum(abs, (conserved_totals(r.p, r.u) .- r.totals0)[1:7]) /
            (eps() * scale * r.nsteps)
    return (; e=e[MC.U_D], eS=e[MC.U_S], eτ=e[MC.U_TAU], drift, r.nsteps)
end

mc_rates(errs) = log2.(errs[1:(end - 1)] ./ errs[2:end])

function mc_wave_study(D, roots; t_end)
    return map(((:entropy, false), (:sound, true))) do (name, sound)
        runs = [(; brick=mc_wave_errors(D, R, false; sound, t_end),
                 wavy=mc_wave_errors(D, R, true; sound, t_end)) for R in roots]
        brick = mc_rates([r.brick.e for r in runs])
        wavy = mc_rates([r.wavy.e for r in runs])
        wavyS = mc_rates([r.wavy.eS for r in runs])
        drift = maximum(max(r.brick.drift, r.wavy.drift) for r in runs)
        @info "The $name wave on a wavy mesh, D = $D: rates of √γ D on the brick " *
              "$(round.(brick; digits=2)), on the wavy mesh $(round.(wavy; digits=2)) " *
              "(√γ Sₓ $(round.(wavyS; digits=2))); L1 errors on the wavy mesh " *
              "$(round.([r.wavy.e for r in runs]; sigdigits=3)), brick " *
              "$(round.([r.brick.e for r in runs]; sigdigits=3)); totals " *
              "$(round(drift; sigdigits=2)) ulp a step"
        name => (; brick, wavy, wavyS, drift)
    end
end

@full_tier @testset "Sound and entropy waves on a wavy mesh converge at the brick's order: D=2" begin
    # Guards the order of the mapped scheme ("The scheme on a mapped patch" in `CODE.md`):
    # the reconstruction along the logical axes, the flux through each face's own area,
    # the divergence over the cell's volume, and the initial data and the reference
    # averaged over the mapped cell. A first-order term — an area or a volume at the
    # wrong point, a light cone not the face's — would bring the rate towards 1. The
    # waves run diagonally, `k = 2π(1, 1)`, to `t = 1/2` on 16², 32² and 64² cells with
    # the unlimited centred slope (`:none`, a clean `O(h²)` truncation error; PPM's
    # clipping at the extrema of the sound wave is pre-asymptotic on the wavy mesh until
    # 128², measured at 1.60, 1.68, 1.92), against the exact solution, as on the brick.
    # Measured, rates of `√γ D`: the entropy wave 2.88, 2.92 on the brick and 1.79,
    # 2.64 on the wavy mesh; the sound wave 2.33, 2.14 and 2.20, 2.23. In the full tier:
    # twelve runs, to 64² at the finest (63 s on the laptop); the quick tier keeps the
    # uniform flow's claim on the same kernels.
    study = Dict(mc_wave_study(2, (2, 4, 8); t_end=1 // 2))
    for (name, s) in study
        @test all(≥(1.75), s.brick) && all(≥(1.75), s.wavy) && all(≥(1.75), s.wavyS)
        @test s.drift ≤ 8
    end
end

@full_tier @testset "Sound and entropy waves on a wavy mesh converge at the brick's order: D=3" begin
    # Guards the same in 3D, where each face's area is a cross product of two diagonals
    # that are not in a plane, and a cell's volume the trilinear one; the waves along `k =
    # 2π(1, 1, 1)` to `t = 1/4` on 16³ and 32³ cells (8³ resolves the mesh's own
    # wave, `m = 2`, by four cells, and is pre-asymptotic: the sound wave's rate from it
    # 1.61, then 2.05). Measured: see the log.
    study = Dict(mc_wave_study(3, (2, 4); t_end=1 // 4))
    for (name, s) in study
        @test all(≥(1.75), s.brick) && all(≥(1.75), s.wavy) && all(≥(1.75), s.wavyS)
        @test s.drift ≤ 8
    end
end

@testset "The vertex metric's gradient on a wavy mesh is Cartesian, at its order" begin
    # Guards `VertexMetric`'s gradient on a non-affine patch (step 24): its derivatives
    # along the logical axes contracted with `K` at the cell, so that the sources read
    # `∂_j g_ab` in Cartesian components as from an analytic provider. Without `K` the
    # difference is `O(1)`. Kerr-Schild (`M = 1/10`) on the wavy box `[1, 2] × [0, 1]²`,
    # `Mv` sampled at the vertices, compared at the cells whose stencils read neither a
    # ghost nor a vertex on a block face (where the wrap's glue unifies the metric's two
    # copies, which Kerr-Schild does not make equal), at `N = 10` and `20`: the
    # fourth-order interpolant's derivative. Measured: the largest error in `∂_j g_ab`
    # 3.8e−3 and 4.2e−4, rate 3.17 (3.75 on to `N = 40`, 3.1e−5: towards 4 as the cells
    # resolve the mesh's own wave), against `∂g ≈ 0.1`.
    metric = KerrSchild(0.1)
    errs = map((10, 20)) do N
        box = WavyBox((1.0, 0.0, 0.0), (1.0, 1.0, 1.0), (2, 1, 1), 0.04)
        f = layout_forest(Float64, box; N)
        vm = VertexMetricSet(Float64, f; boundary=nothing, layout=box)
        prov = MC.vertex_metric!(vm, SampledADM(metric, vm, 0.0), 0.0)
        g, pa = vm.geometry, Array(vm.patches)
        o, hs = Array(vm.origins), Array(vm.spacings)
        worst = 0.0
        for b in 1:nblocks(vm.M), I in CartesianIndices((3:(N - 2), 3:(N - 2), 3:(N - 2)))
            n = Tuple(I)
            x = MC.point_position(g, pa, o[b], hs[b], n, Val((0, 0, 0)), b)
            dm = MC.metric_gradient(prov, 0.0, x, Val((0, 0, 0)), n, b)
            da = MC.metric_gradient(Analytic(metric), 0.0, x)
            worst = max(worst, maximum(abs, dm.dg .- da.dg))
        end
        # In a kernel: nothing allocated, here or on a brick's block (where `K` is not
        # read and must not cost anything either).
        x1 = MC.point_position(g, pa, o[1], hs[1], (3, 3, 3), Val((0, 0, 0)), 1)
        @test rec_allocations(MC.metric_gradient, prov, 0.0, x1, Val((0, 0, 0)), (3, 3, 3),
                              1) == 0
        worst
    end
    rate = log2(errs[1] / errs[2])
    @info "The vertex metric's gradient on a wavy mesh" errs rate
    @test errs[2] < 1e-3
    @test rate > 2.9
end

@testset "A field, a refined patch or an open face on a non-affine patch is refused, saying why" begin
    # Guards `check_geometry` and `check_mapped_fields` (step 24): a field on a non-affine
    # patch running through the brick's half of the field scheme (rung P1b, step 25), a
    # coarse-fine face inside a curved patch (only affine patches refine), and a hook on
    # a forest of patches handed a logical position without the patch (AMR-21).
    box = mc_box(2, 2)
    case = mc_wave_case(2; roots=2, layout=box)
    f = layout_forest(Float64, box; N=8)
    @test_throws ArgumentError MHDProblem(mhd_fields(Float64, f; layout=box),
                                          mc_wave_case(2; roots=2, layout=box,
                                                       𝔅̄=(0.0, 0.0, 0.1)); limiter=:mc)
    field = MHDCase(Float64, Val(2); fields=case.fields,
                    potential=(x, t) -> (SVector(0.0, 0.0, x[1]), 0.0), eos=MC_GAS,
                    MC.recovery_options(MC_GAS, 1e-9)..., model=Vacuum(), periodic=true,
                    extents=case.extents, roots=case.roots, layout=box)
    p = MHDProblem(mhd_fields(Float64, f; layout=box), field; limiter=:mc)
    @test_throws ArgumentError exact_state(p, field, 0.0)
    # Refining one root of 4 × 4 leaves the box at two levels.
    box4 = mc_box(2, 4)
    fr = layout_forest(Float64, box4; N=8)
    flags = [k.root == 1 ? Refine : Keep for k in fr.leaves]
    regrid!(fr, (); flags)
    @test length(unique(level.(fr.leaves))) == 2
    @test_throws ArgumentError MHDProblem(mhd_fields(Float64, fr; layout=box4),
                                          mc_wave_case(2; roots=4, layout=box4);
                                          limiter=:mc)
    # A hook of a case on a layout maps TreeAMR's logical position through the atlas: the
    # matter's at the mapped point, a relative potential's refused until AMR-21.
    hooks = MC.case_boundary(MHDCase(mc_wave_case(2; A=0.1, roots=2, layout=box)
                                     ; layout=box); static_potential=false)
    @test hooks === nothing                          # periodic: no hooks at all
    open = MHDCase(Float64, Val(2); fields=case.fields, potential=case.potential,
                   eos=MC_GAS, MC.recovery_options(MC_GAS, 1e-9)..., model=Vacuum(),
                   periodic=false, extents=case.extents, roots=case.roots, layout=box)
    hooks = MC.case_boundary(open)
    ξ = (0.3, 1.7)
    g = MC.boundary_at(hooks[1], 0.0).g.f.f
    x = TreeAMR.chart_map(box, ξ, 1)
    @test collect(g(ξ, 1, (-1, 0))) ≈
          collect(MC.case_cons(case.fields, MC_GAS, Flat(), SVector(x[1], x[2], 0.0), 0.0))
    @test_throws ArgumentError MC.boundary_at(hooks[2], 0.0)
end
