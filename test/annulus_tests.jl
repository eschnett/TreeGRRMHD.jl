# Step 26, rung P2 of "Every patch: the ladder" in `CODE.md`: the scheme on TreeMultiPatch's
# four-patch annulus, `PolarAnnulus(1, 2, …)`, whose glues are smooth with nodes on nodes, so
# that every set copies across them (`glue = :copy`), and whose circles `r = 1` and `r = 2`
# are outer faces under the case's hooks, positions mapped through the atlas ("Across a
# glue", "The outer boundary", "Boundaries" in `CODE.md`). Every set builds and stays
# unified there; the map holds beyond the walls and a glued face has one area from both
# sides; a brick under an open affine atlas with the case's hooks is the brick; a uniform
# state with a uniform field stays uniform; every glued face's flux cancels; a plane wave
# across the ring converges at the brick's order; the rotor runs off-centre across a glue.
#
# Every case here has a potential that does not depend on `t` (`static_potential`, the
# absolute hook): the potentials' relative hook takes no patch in TreeAMR 0.3.3, and is
# refused on a layout until AMR-21, so the field waves, whose potentials move, wait for it.
# Uses `helpers/mapped_cases.jl`'s `MCPlaneWave`, `MCNoPotential`, `MC_GAS`, `MFUniform`
# and `bits_equal`, and `helpers/affine_box.jl`'s `AffineBox`.

using TreeMultiPatch: PolarAnnulus, SevenPatchBall, layout_forest
using SpacetimeMetrics: KerrSchild
using StaticArrays: SVector

const AN = TreeGRRMHD
const AN_RING = PolarAnnulus(1.0, 2.0, (4, 2))

# A case's callbacks moved to the centre `c` and scaled by `λ`: `f((x − c)/λ, t/λ)`, the
# same solution in a box `λ` times as large, for a case whose potential is zero (the
# rotor's field is its background).
struct ANShifted{F,T}
    f::F
    c::SVector{3,T}
    λ::T
end
@inline (s::ANShifted{F,T})(x::SVector{3,T}, t) where {F,T} = s.f((x - s.c) / s.λ, t / s.λ)

# A static potential that is not zero, `A = (0, 0, x (y − 3/2))`, for the absolute hook.
struct ANPotential end
@inline (::ANPotential)(x::SVector{3,T}, t) where {T} =
    SVector(zero(T), zero(T), x[1] * (x[2] - T(3 // 2))), zero(T)

# The relativistic rotor of `magnetic_rotor_case` with its centre on the glue between the
# annulus's first two patches, `(0, 3/2)`, twice its size (radius `1/5`), its potential
# declared static (it is zero; the field is the background `𝔅̄ = (1, 0, 0)`). On the brick
# `[−1/2, 1/2] × [1, 2]` with `layout = nothing`.
function an_rotor(; layout=AN_RING, extents=((-2.0, 2.0), (-2.0, 2.0)), roots=(1, 1))
    c = magnetic_rotor_case(Float64; roots=4)
    ctr, λ = SVector(0.0, 1.5, 0.0), 2.0
    return MHDCase(Float64, Val(2); fields=ANShifted(c.fields, ctr, λ),
                   potential=ANShifted(c.potential, ctr, λ), eos=c.eos, opts=c.opts,
                   proj=c.proj, pol=c.pol, model=c.model, 𝔅̄=c.𝔅̄, periodic=false,
                   static_potential=true, extents, roots, layout)
end

# A uniform ideal state with the background field `𝔅̄ = (0.3, −0.2, 0.25)` and a flow along
# it, `v = 0.4 𝔅̄/|𝔅̄|`, so that `E = −v × B = 0` and the potential is static: in through
# one side of each circle and out through the other.
function an_uniform_case(layout)
    B = SVector(0.3, -0.2, 0.25)
    v = 0.4 * B / sqrt(sum(B .^ 2))
    m = AN.point_metric(Flat(), 0.0, SVector(1.5, 0.0, 0.0))
    s = AN.EntropyEOS.polytropic_entropy(MC_GAS, 1.0)
    return MHDCase(Float64, Val(2); fields=MFUniform(1.0, v, s, AN.ideal_E(m, v, B), B),
                   potential=MCNoPotential(), eos=MC_GAS,
                   AN.recovery_options(MC_GAS, 1e-9)..., model=IdealConductor(), 𝔅̄=B,
                   periodic=false, static_potential=true,
                   extents=((-2.0, 2.0), (-2.0, 2.0)), roots=(1, 1), layout)
end

# A plane wave of `mapped_cells_tests.jl` across the ring, `k = (π/2)(1, 1)` (one period
# over the box `[−2, 2]²`, a wavelength `2√2`): on the annulus under the case's hooks at
# both circles, or (`layout = nothing`) on the periodic brick `[−2, 2]²` of `roots²` roots.
function an_wave_case(; sound, layout, roots=1)
    ρ₀, p₀, Γ = 1.0, 1.0, 5 / 3
    c_s = sqrt(Γ * p₀ / (ρ₀ + Γ / (Γ - 1) * p₀))
    s₀ = AN.EntropyEOS.polytropic_entropy(MC_GAS, p₀ / ρ₀^Γ)
    v₀ = sound ? SVector(0.0, 0.0, 0.0) : SVector(0.3, -0.2, 0.0)
    w = MCPlaneWave(SVector(π / 2, π / 2, 0.0), v₀, ρ₀, p₀, Γ, sound ? 1e-5 : 0.1, c_s,
                    sound, s₀)
    return MHDCase(Float64, Val(2); fields=w, potential=MCNoPotential(), eos=MC_GAS,
                   AN.recovery_options(MC_GAS, 1e-9)..., model=Vacuum(),
                   periodic=layout === nothing, static_potential=true,
                   extents=((-2.0, 2.0), (-2.0, 2.0)), roots=(roots, roots), layout)
end

an_problem(case, layout; N=8, kwargs...) =
    MHDProblem(mhd_fields(Float64, layout_forest(Float64, layout; N); layout), case;
               limiter=:mc, kwargs...)

# Each block's index among this rank's blocks.
an_block(fs, key) = findfirst(b -> blockkey(fs, b) == key, 1:nblocks(fs))

@testset "The annulus builds every set; its map holds beyond the walls, and a glued face has one area" begin
    # Guards the forest of patches with outer faces (step 26): `outer_faces` not the
    # circles, `kinked_faces` taking the annulus's smooth glue for a kinked one (or missing
    # a ball's), a ghost beyond a wall below `r₀` or above `r₁` where the map is not the
    # patch's own continued (a volume not positive, areas not closing the cell), and the
    # two sides of a glued face computing two areas — a flux through it then would not
    # cancel. Measured: every stored cell's areas close it to 1.6e−16 of an area, a glued
    # face's two areas agree to 6.1e−17.
    f = layout_forest(Float64, AN_RING; N=8)
    fs = mhd_fields(Float64, f; layout=AN_RING)
    g = AN.geometry(Float64, AN_RING)
    outer = AN.outer_faces(fs.U, g)
    for b in 1:nblocks(fs.U)
        ext = block_extent(Float64, f, blockkey(fs.U, b))
        @test outer[b] == ((false, false), (ext[2][1] == 0, ext[2][2] == 2))
    end
    @test AN.has_outer_face(g, f)
    @test all(k -> all(d -> d == ((false, false)), k), AN.kinked_faces(fs.U, g))
    @test AN.kinked_faces(fs.U, Cartesian()) === nothing
    # On the seven-patch ball every glue between two patches is kinked (`chart_aligned`
    # declares none), and a face inside a patch is not.
    ball = SevenPatchBall(1.0, 4.0, (2, 1))
    fb = layout_forest(Float64, ball; N=8)
    Ub = FieldSet{Float64}(fb, 1; G=0, centering=cellcentered(3))
    kinked = AN.kinked_faces(Ub, AN.geometry(Float64, ball))
    want = map(1:nblocks(Ub)) do b
        k = blockkey(Ub, b)
        ntuple(d -> ntuple(s -> any(q -> patch(fb, q) != patch(fb, k),
                                    neighbor_keys(fb, k, ntuple(e -> e == d ? 2s - 3 : 0, 3))),
                           2), 3)
    end
    @test kinked == want && any(k -> any(d -> any(d), k), kinked)
    # Every stored cell, ghosts beyond the walls included, on the patch's continued map.
    geo = AN.block_geometry(g, f, Float64, AN.CPU())
    G, N = fs.U.G[1], f.N
    close, rmin, rmax, rerr, vmin = 0.0, Inf, 0.0, 0.0, Inf
    for b in 1:nblocks(fs.U), i in (1 - G):(N + G), j in (1 - G):(N + G)
        o, h, pa = geo.origins[b], geo.spacings[b], geo.patches
        V = AN.cell_volume(g, pa, o, h, (i, j), b)
        S = AN.cell_face_areas(g, pa, o, h, (i, j), b)
        c = sum(a -> S[a][2] - S[a][1], 1:3)
        close = max(close, maximum(abs, c) / maximum(abs, S[1][1]))
        vmin = min(vmin, V)
        x = AN.point_position(g, pa, o, h, (i, j), Val((0, 0)), b)
        r = sqrt(x[1]^2 + x[2]^2)
        ζ = AN.point_x(o, h, (i, j), Val((0, 0)))
        rerr = max(rerr, abs(r - (1 + ζ[2] / 2)))      # `r = r₀ + r′ ξ₂`, `r′ = 1/2`
        rmin, rmax = min(rmin, r), max(rmax, r)
    end
    @test rmin < 1 - 1 / 8 && rmax > 2 + 1 / 8         # the walls' ghosts were visited
    @test vmin > 0
    @test close ≤ 4 * eps()
    @test rerr ≤ 4 * eps(2.0)
    # A glued face (between two patches along the angle) from both sides.
    worst, nglued = 0.0, 0
    for b in 1:nblocks(fs.U)
        k = blockkey(fs.U, b)
        q = only(neighbor_keys(f, k, (1, 0)))
        patch(f, q) == patch(f, k) && continue
        b2 = an_block(fs.U, q)
        for j in 1:N
            S1 = AN.face_area(g, geo.patches, geo.origins[b], geo.spacings[b], (N + 1, j),
                              Val(1), b)
            S2 = AN.face_area(g, geo.patches, geo.origins[b2], geo.spacings[b2], (1, j),
                              Val(1), b2)
            worst = max(worst, maximum(abs, S1 - S2) / maximum(abs, S1))
            nglued += 1
        end
    end
    @info "The annulus's geometry: areas close every stored cell to $close, a glued face's " *
          "two areas agree to $worst ($nglued faces), ghosts reach r = $rmin … $rmax"
    @test nglued == 4 * 2 * N
    @test worst ≤ 2 * eps()
    # Every set's schedules: the problem builds over the annulus's forest with the case's
    # hooks, the flux and EMF sets with their unify schedules, and the state is unified.
    case = an_uniform_case(AN_RING)
    p = MHDProblem(fs, case; limiter=:mc)
    @test p.kinked !== nothing && all(k -> all(d -> d == ((false, false)), k), p.kinked)
    @test p.outer == outer
    @test all(j -> p.ischeds_EMF[j] !== nothing, 1:3)
    u = exact_state(p, case, 0.0)
    @test isunified(u, AN.state_sets(p), AN.state_schedules(p))
end

@tier :gate @testset "A brick under an open one-patch affine atlas, with the case's hooks, is the brick's run bit for bit" begin
    # Guards the outer faces of a forest of patches against the brick's (step 26): an
    # affine patch whose faces are glued to nothing is the brick under `x = o + s ξ`, so
    # `outer_faces` through `neighbor_keys` must find the brick's, the hooks handed
    # TreeAMR's logical position and the patch (`MappedBoundary`) must write the brick's
    # ghosts and prescribed walls, and the walls' rates the brick's: a step otherwise. The
    # rotor (`32²` cells, Dirichlet at every face), its potential declared static (it is
    # zero), to `t = 1/20`.
    c = magnetic_rotor_case(Float64; roots=2)
    case = MHDCase(Float64, Val(2); fields=c.fields, potential=c.potential, eos=c.eos,
                   opts=c.opts, proj=c.proj, pol=c.pol, model=c.model, 𝔅̄=c.𝔅̄,
                   periodic=false, extents=c.extents, roots=c.roots, static_potential=true)
    box = AffineBox((-0.5, -0.5), 0.5, (2, 2); wraps=false)
    rb = evolve!(case, Val(2); N=8, t_end=1 // 20, limiter=:mc)
    rl = evolve!(MHDCase(case; layout=box), Val(2); N=8, t_end=1 // 20, limiter=:mc)
    @test rl.nsteps == rb.nsteps ≥ 4
    @test rl.p.outer == rb.p.outer
    @test count(b -> any(d -> any(d), b), rl.p.outer) == 4
    @test bits_equal(rl.u, rb.u)
    dub, dul = similar(rb.u), similar(rb.u)
    AN.mhd_rhs!(dub, rb.u, rb.p, rb.t)
    AN.mhd_rhs!(dul, rb.u, rl.p, rb.t)
    @test bits_equal(dul, dub)
    @test conserved_totals(rl.p, rl.u) === conserved_totals(rb.p, rb.u)
end

@tier :gate @testset "A uniform state with a uniform field stays uniform on the annulus, through the hooks at both circles" begin
    # Guards the scheme on the annulus with its outer faces (step 26): the cells, the
    # fields and the gauge through four glues and on two curved walls, the hooks writing the
    # case's state at the ghosts beyond each circle at the mapped points and its potential
    # on the prescribed walls, the walls' rates. A flow along the field, so that `E = 0`
    # and the potential is static, entering through one side of each circle and leaving
    # through the other, to `t = 1/4`. Measured: the cells change by 7.2e−16 of the
    # state's largest value in 25 steps, the faces' `𝔅` by 2.0e−16, `∇·𝔅` 3.8e−16, the
    # totals 0 (the laptop) and 2.0e−16 (Trillium) of their scales; every state unified.
    case = an_uniform_case(AN_RING)
    divs, unified = Float64[], Bool[]
    monitor(p, u, t) = (push!(divs, max_div_B(p, u, t));
                        push!(unified, isunified(u, AN.state_sets(p), AN.state_schedules(p))))
    r = evolve!(case, Val(2); N=8, t_end=1 // 4, limiter=:mc, after_step=monitor)
    u0 = exact_state(r.p, case, 0.0)
    a, a0 = statearray(r.u, r.p.sets, 1), statearray(u0, r.p.sets, 1)
    drift = maximum(abs, a .- a0) / maximum(abs, a0)
    own(d) = (fd = r.p.f.B[d];
              view(fd.work, ntuple(e -> fd.G[e] .+ (1:(fd.forest.N + staggers(fd)[e])), 2)...,
                   :, :))
    AN.update_fields!(r.p, r.u, r.t)
    Bt = [copy(own(d)) for d in 1:3]
    AN.update_fields!(r.p, u0, 0.0)
    dB = maximum(d -> maximum(abs, Bt[d] .- copy(own(d))), 1:3) /
         maximum(d -> maximum(abs, own(d)), 1:3)
    totals = maximum(abs.(conserved_totals(r.p, r.u) .- r.totals0)[1:7] ./
                     max.(conserved_scales(r.p, u0)[1:7], 1e-300))
    @info "A uniform state with a uniform field on the annulus" r.nsteps drift dB maximum(divs) totals
    @test r.nsteps ≥ 20
    @test drift ≤ 16 * eps()
    @test dB ≤ 16 * eps()
    @test maximum(divs) ≤ 1e-14
    @test all(unified) && length(unified) == r.nsteps
    @test totals ≤ 8 * eps() * r.nsteps
end

@testset "A hook on a curved face is the case's at the point the patch's map names there" begin
    # Guards the hooks on a forest of patches (`MappedBoundary`, step 24; at outer faces
    # since step 26): a ghost below `r₀` or above `r₁` is TreeAMR's logical position on its
    # patch, which the hook maps through the atlas before it calls the case; a static
    # potential's absolute hook does the same at a wall; a relative potential's is refused
    # until AMR-21, a layout with an outer face and no hooks is refused, and so are the
    # optical depth on a curved patch (rung P7) and the vertex metric with no boundary
    # beyond an outer face; the vertex metric's boundary is the provider at the mapped
    # point.
    case = an_wave_case(; sound=false, layout=AN_RING)
    hooks = AN.case_boundary(case)
    gU = AN.boundary_at(hooks[1], 0.25).g.f.f
    for (ξ, p) in (((1.3, -0.25), 2), ((3.7, 2.375), 4))
        x = TreeAMR.chart_map(AN_RING, ξ, p)
        @test !(1 ≤ hypot(x...) ≤ 2)
        @test collect(gU(ξ, p, (0, 0))) ≈
              collect(AN.case_cons(case.fields, MC_GAS, Flat(), SVector(x[1], x[2], 0.0),
                                   0.25)) rtol = 1e-14
    end
    # A static potential's absolute hook at a wall point, with a potential that is not zero.
    rot = an_rotor()
    hr = AN.case_boundary(MHDCase(Float64, Val(2); fields=rot.fields,
                                  potential=ANPotential(),
                                  eos=rot.eos, opts=rot.opts, proj=rot.proj, pol=rot.pol,
                                  model=rot.model, 𝔅̄=rot.𝔅̄, periodic=false,
                                  static_potential=true, extents=rot.extents,
                                  roots=rot.roots, layout=AN_RING))
    gA = AN.boundary_at(hr[4], 0.0).g.f.f
    ξ, p = (2.5, 0.0), 3
    x = TreeAMR.chart_map(AN_RING, ξ, p)
    @test only(gA(ξ, p, (0, 0))) ≈ x[1] * (x[2] - 1.5) rtol = 1e-14
    # The refusals.
    moving = MHDCase(Float64, Val(2); fields=case.fields, potential=case.potential,
                     eos=MC_GAS, AN.recovery_options(MC_GAS, 1e-9)..., model=Vacuum(),
                     periodic=false, static_potential=false, extents=case.extents,
                     roots=case.roots, layout=AN_RING)
    @test_throws ArgumentError AN.boundary_at(AN.case_boundary(moving)[2], 0.0)
    pm = an_problem(moving, AN_RING)
    err = try
        AN.fill_set!(pm, AN.SEG_A, 0.0)
        nothing
    catch e
        e
    end
    @test err isa ArgumentError && occursin("AMR-21", err.msg)
    hookless = MHDCase(Float64, Val(2); fields=case.fields, potential=case.potential,
                       eos=MC_GAS, AN.recovery_options(MC_GAS, 1e-9)..., model=Vacuum(),
                       periodic=true, extents=case.extents, roots=case.roots,
                       layout=AN_RING)
    @test_throws ArgumentError an_problem(hookless, AN_RING)
    fa = layout_forest(Float64, AN_RING; N=8)
    @test_throws ArgumentError AN.OpticalDepth(Float64, fa; layout=AN_RING)
    ball = SevenPatchBall(1.0, 4.0, (2, 1))
    fb = layout_forest(Float64, ball; N=10)
    @test_throws ArgumentError VertexMetricSet(Float64, fb; boundary=nothing, layout=ball)
    ks = Analytic(KerrSchild(0.1))
    gM = AN.metric_boundary(AN.geometry(Float64, ball), AN.MetricBoundaryAt(ks, 0.0)).g.f.f
    ξ3, p3 = (0.5, 1.25, 1.125), 5
    x3 = TreeAMR.chart_map(ball, ξ3, p3)
    @test collect(gM(ξ3, p3, (0, 0, 1))) ==
          collect(AN.MetricBoundaryAt(ks, 0.0)(Float64.(x3), (0, 0, 1)))
end

# The linear potential `A = ½ B₀ ẑ × x` of a uniform `Bᶻ = B₀`, `Φ̃ = 0`.
struct ANLinearPotential{T}
    B₀::T
end
@inline (q::ANLinearPotential{T})(x::SVector{3,T}, t) where {T} =
    SVector(-q.B₀ * x[2] / 2, q.B₀ * x[1] / 2, zero(T)), zero(T)

@testset "A potential's hook on a curved face writes the edge's circulation, so a linear potential's field is uniform there" begin
    # Guards the potentials' hook at an outer face of a non-affine patch (`MappedBoundary`,
    # fixed in step 29): on a curved patch the evolved `A_j` is the circulation along the
    # edge's chord (`case_potential`), and the hook writes a ghost or wall edge the same
    # way. It wrote the Cartesian component there until the magnetized star on a ball
    # showed it (its dipole drifted 33% in the last cells under the sphere): the faces
    # beside a circle then held fluxes the field did not have. The annulus's earlier tests
    # all had a zero potential. A uniform state at rest in a uniform `Bᶻ` of the linear
    # potential `½ B₀ ẑ × x`, which `A_1`, `A_2`, chart components, carry: a fixed point to
    # rounding on any mesh ("The scheme on a mapped patch"), so one right-hand side
    # leaves every cell, the walls' cells included, and every owned face's `𝔅` is the
    # uniform field's. Measured: the cells' largest rate 4.8e−13 of the field's pressure,
    # rounding through two differences over `h` (the curl, then the divergence), and every
    # face's `𝔅` the field's to 1.9e−15 of `B₀`; with the Cartesian component at the walls
    # 2.1e4 and 14.
    B₀ = 0.5
    s = AN.EntropyEOS.polytropic_entropy(MC_GAS, 1.0)
    z = SVector(0.0, 0.0, 0.0)
    case = MHDCase(Float64, Val(2); fields=MFUniform(1.0, z, s, z, SVector(0.0, 0.0, B₀)),
                   potential=ANLinearPotential(B₀), eos=MC_GAS,
                   AN.recovery_options(MC_GAS, 1e-9)..., model=IdealConductor(),
                   periodic=false, static_potential=true,
                   extents=((-2.0, 2.0), (-2.0, 2.0)), roots=(1, 1), layout=AN_RING)
    p = an_problem(case, AN_RING)
    u = exact_state(p, case, 0.0)
    du = similar(u)
    AN.mhd_rhs!(du, u, p, 0.0)
    rate = maximum(abs, statearray(du, p.sets, 1)) / (B₀^2 / 2)
    # Every owned face's `𝔅^d` against `𝐒_d · B₀ ẑ`, `B₀` times its area's `z` component
    # (`𝔅` holds the densitized flux, `√γ = 1`).
    AN.update_fields!(p, u, 0.0)
    o, h, pa = Array(p.origins), Array(p.spacings), Array(p.patches)
    N = p.f.U.forest.N
    worst = 0.0
    for b in eachindex(o), d in 1:3
        fd = p.f.B[d]
        for I in CartesianIndices(ntuple(e -> N + (e == d), 2))
            n = Tuple(I)
            S = AN.face_area(p.geometry, pa, o[b], h[b], n, Val(d), b)
            𝔅 = fd.work[(n .+ fd.G)..., 1, b]
            worst = max(worst, abs(𝔅 - B₀ * S[3]) / B₀)
        end
    end
    @info "A linear potential's uniform field on the annulus, through both circles: the " *
          "cells' largest rate $rate of the field's pressure, the faces' 𝔅 within $worst " *
          "of B₀"
    @test rate ≤ 1e-11
    # The faces' `𝔅` come from a kernel and `S` from the host: to rounding of each, which
    # PoCL's math library makes its own (TreeAMR 0.4; 1.2e−14 on a Trillium node, 1.9e−15
    # before).
    @test worst ≤ 1e-13
end

# The cells' total rate against the flux through the circles, after one right-hand side
# of `p` at `u`: `Σ V hᴰ du` of the conserved variables `D, S_i, τ, DYₑ, Ds` (flat space,
# no source), and `−Σ ±F̂ hᴰ⁻¹` over the outer faces, relative to the largest `|F̂| hᴰ⁻¹`
# through any face, each of which the sum cancels against its neighbour's; and the copies
# of every shared face of `F_d` after it, relative to the set's largest value, and of every
# shared edge of `EMF_j`, relative to its largest value or the background's `|𝔅̄|`,
# whichever is larger (a flow along the field has `EMF = 0` but for rounding).
function an_budget(p::MHDProblem{T,D}, u, t) where {T,D}
    du = similar(u)
    AN.mhd_rhs!(du, u, p, t)
    rate = collect(conserved_totals(p, du))[1:7]
    forest, N = p.f.U.forest, p.f.U.forest.N
    out = zeros(7)
    scale = 0.0
    for b in 1:nblocks(p.f.U), d in 1:D
        h = AN.geometry_spacing(p.geometry, T, forest, blockkey(p.f.U, b))
        F = p.f.F[d].work
        scale = max(scale, maximum(abs, view(F, ntuple(_ -> Colon(), D)..., 1:7, b)) *
                           h^(D - 1))
        for side in 1:2
            p.outer[b][d][side] || continue
            idx = ntuple(e -> e == d ? (side == 1 ? (1:1) : ((N + 1):(N + 1))) : (1:N), D)
            for v in 1:7
                s = sum(F[idx..., v, b]) * h^(D - 1)
                out[v] -= side == 2 ? s : -s
            end
        end
    end
    dev(fs, sch, floor) = (v = statevector(fs); gather!(v, fs);
                           unified_deviation(v, fs, sch) / max(maximum(abs, v), floor))
    devF = maximum(d -> dev(p.f.F[d], p.ischeds_F[d], 1e-300), 1:D)
    devE = maximum(j -> dev(p.f.EMF[j], p.ischeds_EMF[j], maximum(abs, p.𝔅̄)), 1:3)
    return (; budget=maximum(abs, rate .- out) / scale, devF, devE)
end

@tier :gate @testset "Every glued face's flux and every glued edge's EMF are one number, so the cells' rate is the circles' flux" begin
    # Guards conservation across the glue ("Conservation across a glue" in `CODE.md`):
    # both patches compute a shared face's flux and a shared edge's electromotive force,
    # each from its own cells and its copied ghosts, through areas from its own map; they
    # agree to rounding, and `unify!` makes each one number, so that the cells' total rate
    # is the flux through the outer faces alone — every glued face cancels. Without the
    # unify (`fixup = false`, the negative control) the copies still agree to rounding,
    # which is what makes the unify a correction of rounding only. On the rotor across the
    # glue at `t = 0` and `t = 1/50`, and on the uniform state. Measured: the budget
    # 1.7e−16 to 2.2e−16 of the largest flux on the rotor, 5.0e−15 and 6.5e−15 on the
    # uniform state; the copies before the unify 4.1e−18 and 1.7e−16 apart (fluxes),
    # 1.7e−18 and 1.0e−16 (EMFs).
    for (name, case) in (("rotor", an_rotor()), ("uniform", an_uniform_case(AN_RING)))
        p = an_problem(case, AN_RING)
        u = exact_state(p, case, 0.0)
        r = evolve!(case, Val(2); N=8, t_end=1 // 50, chunk=1 // 50, limiter=:mc)
        for (when, pp, uu, tt) in (("t = 0", p, u, 0.0), ("t = 1/50", r.p, r.u, r.t))
            fixed = an_budget(pp, uu, tt)
            loose = an_budget(AN.rebuild(pp; fixup=false), uu, tt)
            @info "The $name on the annulus, $when: the cells' rate is the circles' flux to " *
                  "$(fixed.budget); the copies of a glued face's flux before the unify " *
                  "$(loose.devF), of an edge's EMF $(loose.devE)"
            @test fixed.budget ≤ 64 * eps()
            @test fixed.devF == 0 && fixed.devE == 0
            # The two patches' copies come from launches apart, which round apart on the CPU
            # since TreeAMR 0.4 (PoCL's lanes): measured 4.8e−15 (EMFs) on a Trillium node
            # at four threads.
            @test loose.devF ≤ 64 * eps() && loose.devE ≤ 64 * eps()
        end
    end
end

# The L1 error of `√γ D` of a wave against its exact solution at `t_end`, on the annulus
# of `(2R, R)` roots a patch or on the periodic brick `[−2, 2]²` of `(4R)²` roots, `N = 8`:
# 512 R² and 1024 R² cells, the annulus's spacings `1/(8R)` radially and `π r/(32R)` along
# the angle, the brick's `1/(4R)`.
function an_wave_error(R, brick; sound, t_end)
    layout = brick ? nothing : PolarAnnulus(1.0, 2.0, (2R, R))
    case = an_wave_case(; sound, layout, roots=4R)
    r = evolve!(case, Val(2); N=8, t_end, chunk=t_end, limiter=:none)
    @test isunified(r.u, AN.state_sets(r.p), AN.state_schedules(r.p))
    return l1_errors(r.p, r.u, exact_state(r.p, case, r.t)).U[AN.U_D]
end

@tier :full @testset "A plane wave across the ring converges at the brick's order" begin
    # Guards the order of the scheme through the annulus's four glues and its two curved
    # walls: the ghosts copied across a glue, the hooks at both circles at the mapped
    # points, every face's area and every cell's volume. A first-order error at a glue or a
    # wall — a ghost at the wrong point, a hook's position not mapped, an area not the
    # mesh's — would bring the rate towards 1. The entropy wave (`A = 1/10`, carried by `v₀
    # = (0.3, −0.2)`) and the sound wave (`A = 10⁻⁵`) along `k = (π/2)(1, 1)`, to `t = 1/2`,
    # with the unlimited centred slope (`:none`), against the exact solution, on 512, 2048
    # and 8192 cells of the annulus and on the periodic brick of 1024 to 16384. Measured,
    # rates of `√γ D`: the entropy wave 2.58, 2.38 on the annulus and 2.91, 2.78 on the
    # brick; the sound wave 2.01, 1.97 and 2.14, 2.04. Twelve runs (about 50 s on the
    # laptop, compilation included).
    for sound in (false, true)
        ring = [an_wave_error(R, false; sound, t_end=1 // 2) for R in (1, 2, 4)]
        brick = [an_wave_error(R, true; sound, t_end=1 // 2) for R in (1, 2, 4)]
        rr, rb = mc_rates(ring), mc_rates(brick)
        @info "The $(sound ? "sound" : "entropy") wave across the annulus: rates of √γ D " *
              "$(round.(rr; digits=2)) (errors $(round.(ring; sigdigits=3))), on the brick " *
              "$(round.(rb; digits=2)) (errors $(round.(brick; sigdigits=3)))"
        @test all(≥(1.75), rr) && all(≥(1.75), rb)
    end
end

@tier :full @testset "The rotor runs off-centre across a glue, between a wall inside and the hook outside" begin
    # Guards the scheme on the annulus through a strong, non-linear flow with a field: the
    # rotor (radius `1/5`, `v = 0.995` at its edge, `W ≈ 10`) centred on the glue between
    # two patches at `r = 3/2`, the walls `r = 1` and `r = 2` under the case's hooks, on 64
    # × 32 cells a patch (`N = 16`), to `t = 1/5`, before its fronts reach either circle.
    # It runs: every stage resolved without a reset, `∇·𝔅` to rounding and every state
    # unified after every step, the density in its range; and it is the rotor: its density
    # within the disc of radius `0.4` is the same rotor's on the brick `[−1/2, 1/2] × [1,
    # 2]` at a similar spacing (`1/32`, the annulus's `1/32` radially and `0.037` along the
    # angle at its centre), bilinearly interpolated, to 11% of its departure from the
    # ambient `D = 1` in L1 (4.7% at twice the resolution on both, measured once). The
    # budget of the last right-hand side: the cells' rate the circles' flux to rounding.
    divs, unified = Float64[], Bool[]
    monitor(p, u, t) = (push!(divs, max_div_B(p, u, t));
                        push!(unified, isunified(u, AN.state_sets(p), AN.state_schedules(p))))
    r = evolve!(an_rotor(), Val(2); N=16, t_end=1 // 5, limiter=:mc, after_step=monitor)
    rb = evolve!(an_rotor(; layout=nothing, extents=((-0.5, 0.5), (1.0, 2.0)), roots=(2, 2)),
                 Val(2); N=16, t_end=1 // 5, limiter=:mc)
    tally = r.chunks[end].tally
    a = statearray(r.u, r.p.sets, 1)
    Dmin, Dmax = extrema(a[:, :, AN.U_D, :])
    # The brick's `D` on its `64²` cells, bilinear between their centres.
    nb, hb = 32, 1 / 32
    grid = zeros(nb, nb)
    ab = statearray(rb.u, rb.p.sets, 1)
    for b in 1:nblocks(rb.p.f.U), i in 1:16, j in 1:16
        x = AN.point_x(rb.p.origins[b], rb.p.spacings[b], (i, j), Val((0, 0)))
        grid[round(Int, (x[1] + 0.5) / hb + 0.5), round(Int, (x[2] - 1) / hb + 0.5)] =
            ab[i, j, AN.U_D, b]
    end
    function brickD(x)
        s, t = (x[1] + 0.5) / hb + 0.5, (x[2] - 1) / hb + 0.5
        i, j = floor(Int, s), floor(Int, t)
        s, t = s - i, t - j
        return (1 - s) * (1 - t) * grid[i, j] + s * (1 - t) * grid[i + 1, j] +
               (1 - s) * t * grid[i, j + 1] + s * t * grid[i + 1, j + 1]
    end
    num, den = 0.0, 0.0
    p = r.p
    for b in 1:nblocks(p.f.U), i in 1:16, j in 1:16
        x = AN.point_position(p.geometry, p.patches, p.origins[b], p.spacings[b], (i, j),
                              Val((0, 0)), b)
        hypot(x[1], x[2] - 1.5) < 0.4 || continue
        num += abs(a[i, j, AN.U_D, b] - brickD(x))
        den += abs(brickD(x) - 1)
    end
    budget = an_budget(r.p, r.u, r.t)
    @info "The rotor off-centre on the annulus" r.nsteps Dmin Dmax maximum(divs) num / den budget
    @test r.nsteps ≥ 40 && all(unified) && length(unified) == r.nsteps
    @test maximum(divs) ≤ 1e-14
    @test tally.resets == 0 && tally.step_resets == 0 && tally.injected_D == 0
    @test 0.99 < Dmin && Dmax < 13.5
    @test num / den ≤ 0.15
    @test budget.budget ≤ 64 * eps()
end
