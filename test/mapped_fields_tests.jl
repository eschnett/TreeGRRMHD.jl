# Step 25, rung P1b of "Every patch: the ladder" in `CODE.md`: the fields' half of the
# scheme on a mapped patch ("The scheme on a mapped patch"). The brick under a smooth
# periodic displacement of the tests' own (`helpers/wavy_box.jl`), now with a field: the
# cell's field, the face-normal field, the electromotive force in the edge's frame, the
# gauge, the charge, the background's flux and the initial potential by the chord. A
# uniform state with a uniform field is a fixed point to rounding (and is not with the
# analytic frame's geometry, the negative control); `∇·𝔅` stays at rounding; the vacuum
# electromagnetic wave, the Alfvén wave and the resistive tube converge as the brick's
# runs do; the totals are conserved to rounding. Uses `recovery_states.jl`'s
# `rec_allocations` and `mapped_cells_tests.jl`'s `mc_box`, `mc_problem` and `mc_cells`.

using SpacetimeMetrics: boost
using StaticArrays: SVector, SMatrix
using TreeMultiPatch: layout_forest

const MF = TreeGRRMHD
const MF_SHIFTED = Analytic(SHIFTED_FLAT)

# --- the pointwise pieces ---------------------------------------------------------------

@testset "The fields' mapped forms are the brick's in the brick's frame, and exact in the edge's" begin
    # Guards `src/emf.jl`'s, `src/flux.jl`'s and `src/reconstruction.jl`'s mapped methods
    # (step 25): with the brick's frame — `ℓ = e_d`, `K = I`, `𝐒 = J_d = e_d` — each is
    # its `Val(d)` method, so that a sign or an index in the logical form shows here; and
    # the edge's frame (`edge_frame`) satisfies `(K^a·β)(𝐒_b·B) − (K^b·β)(𝐒_a·B) = ℓ·(β×B)`,
    # which makes a uniform field's electromotive force exact with a shift. In a boosted
    # Kerr-Schild metric, with every component nonzero.
    m4 = boost(MF.SpacetimeMetrics.KerrSchild(1.0, 0.6), SVector(0.3, -0.2, 0.1))
    m = MF.point_metric(Analytic(m4), 0.0, SVector(3.1, -2.2, 1.7))
    E = ntuple(k -> SVector(0.1k, -0.2, 0.05k), 4)
    Bᵃ, Bᵇ = (0.3, -0.1), (0.2, 0.25)
    I3 = SMatrix{3,3}(1.0, 0, 0, 0, 1, 0, 0, 0, 1)
    for d in 1:3
        a, b = mod1(d + 1, 3), mod1(d + 2, 3)
        e(k) = MF.unit3(Float64, Val(k))
        @test MF.uct_hll_emf(m, E, Bᵃ, Bᵇ, e(d), e(a), e(b)) ≈
              MF.uct_hll_emf(m, E, Bᵃ, Bᵇ, Val(d)) rtol = 4 * eps()
        A = SVector(0.3, -0.7, 0.2)
        @test MF.gauge_flux(m, A, 0.4, I3, Val(d)) ≈ MF.gauge_flux(m, A, 0.4, Val(d)) rtol = 4 * eps()
    end
    @test MF.gauge_potential(m, 0.4, SVector(0.3, -0.7, 0.2), I3) ≈
          MF.gauge_potential(m, 0.4, SVector(0.3, -0.7, 0.2)) rtol = 4 * eps()
    # The face state's normal field.
    gas = MF.case_gas(Float64, 5 // 3)
    r = ntuple(v -> v == MF.R_RHO ? 1.0 : v == MF.R_S ? 1.0 : v == MF.R_YE ? 0.5 :
                    0.1 * sin(v), MF.NREC)
    for d in 1:3
        sb = MF.face_state(gas, m, r, 0.37, NaN, Val(d))
        sm = MF.face_state(gas, m, r, 0.37, NaN, MF.unit3(Float64, Val(d)),
                           MF.unit3(Float64, Val(d)))
        @test all(isapprox.(sm[4], sb[4]; rtol=4 * eps(), atol=4 * eps()))
    end
    # Moved along `J_d`, the state's flux through `𝐒` is the face's and its other logical
    # components are as reconstructed.
    J = SMatrix{3,3}(1.1, 0.2, -0.1, 0.1, 0.9, 0.2, -0.2, 0.1, 1.2)
    K = MF.inv3(J)
    S = MF.det3(J) * SVector(K[1, 1], K[1, 2], K[1, 3])
    sm = MF.face_state(gas, m, r, 0.37, NaN, S, SVector(J[1, 1], J[2, 1], J[3, 1]))
    Br = SVector(r[MF.R_B], r[MF.R_B + 1], r[MF.R_B + 2])
    @test m.sqrtγ * sum(S .* sm[4]) ≈ 0.37 rtol = 8 * eps()
    @test K[2, :]' * sm[4] ≈ K[2, :]' * Br rtol = 8 * eps()
    @test K[3, :]' * sm[4] ≈ K[3, :]' * Br rtol = 8 * eps()
    # The edge's frame on the wavy mesh, at an edge of each direction.
    box = mc_box(3, 2)
    p = mc_problem(mc_wave_case(3; roots=2, layout=box), box)
    g, pa, o, h = p.geometry, Array(p.patches), Array(p.origins)[1], Array(p.spacings)[1]
    β, B = SVector(0.3, -0.2, 0.15), SVector(-0.4, 0.25, 0.6)
    for j in 1:3
        n = (3, 4, 2)
        ℓ, Ka, Kb, Sa, Sb = MF.edge_frame(g, pa, o, h, n, Val(j), 1)
        @test ℓ == MF.edge_chord(g, pa, o, h, n, Val(j), 1)
        @test sum(Ka .* β) * sum(Sb .* B) - sum(Kb .* β) * sum(Sa .* B) ≈
              sum(ℓ .* MF.cross3(β, B)) rtol = 16 * eps()
        @test rec_allocations(MF.edge_frame, g, pa, o, h, n, Val(j), 1) == 0
    end
end

# --- the uniform field -------------------------------------------------------------------

@testset "A cell's field and a face's flux of a uniform field are exact on a wavy mesh: D=$D" for D in (2, 3)
    # Guards the geometry the fields read (step 25): `cell_face_areas` is `face_area`,
    # face by face, bit for bit (the cell's field and the face's flux must use one area),
    # and so are the queries that map a stencil's vertices once, `cell_geometry` (the
    # charge's areas, `s_p` and `V`) and `face_row_areas` (the electromotive force's
    # stencil of faces);
    # the cell's field from the inverse of its mean face areas (`cell_field`) is a
    # uniform field's to rounding, and `J 𝔅̄/𝒥` to `O(h²)`; and the initial potential, the
    # case's `A` at the straight edge's midpoint contracted with its chord, gives every
    # face the flux `𝐒 · 𝔅₀` of the uniform field whose potential is `½ 𝔅₀ × x`, by
    # Stokes' theorem on the straight-edged face, while its curl closes every cell. A
    # linear potential is not periodic, so the faces on a block's boundary planes (which
    # read edges across the wrap) are left out. Measured: see the log; `J 𝔅̄/𝒥` is 1.9e−2
    # and 2.8e−2 off on these 16² and 16³ cells.
    𝔅₀ = SVector(0.3, -0.2, D == 3 ? 0.25 : 0.4)
    # `½ 𝔅₀ × x` in 3D; in 2D, where nothing varies along `z`, `𝔅ˣ`, `𝔅ʸ` come from `A_z`.
    pot = D == 3 ? (x, t) -> (MF.cross3(𝔅₀, x) / 2, 0.0) :
          (x, t) -> (SVector(-𝔅₀[3] * x[2] / 2, 𝔅₀[3] * x[1] / 2,
                             𝔅₀[1] * x[2] - 𝔅₀[2] * x[1]), 0.0)
    box = mc_box(D, 2)
    case = MHDCase(Float64, Val(D); fields=mc_wave_case(D; roots=2).fields, potential=pot,
                   eos=MC_GAS, MF.recovery_options(MC_GAS, 1e-9)..., model=Vacuum(),
                   periodic=true, extents=ntuple(_ -> (0.0, 1.0), D),
                   roots=ntuple(_ -> 2, D), layout=box)
    p = MHDProblem(mhd_fields(Float64, layout_forest(Float64, box; N=8); layout=box), case;
                   limiter=:mc)
    u = exact_state(p, case, 0.0)
    MF.update_fields!(p, u, 0.0)
    g, pa, os, hs = p.geometry, Array(p.patches), Array(p.origins), Array(p.spacings)
    N = p.f.U.forest.N
    flux, cellerr, jerr = 0.0, 0.0, 0.0
    for d in 1:3
        Bd = Array(p.f.B[d].work)
        G = p.f.B[d].G
        C = staggers(p.f.B[d])
        for b in axes(Bd, D + 2), I in CartesianIndices(ntuple(e -> N + C[e], D))
            n = Tuple(I)
            any(e -> n[e] == 1 || n[e] ≥ N, 1:D) && continue
            S = MF.face_area(g, pa, os[b], hs[b], n, Val(d), b)
            flux = max(flux, abs(Bd[(n .+ G)..., 1, b] - sum(S .* 𝔅₀)))
        end
    end
    for (n, b) in mc_cells(p)
        S = MF.cell_face_areas(g, pa, os[b], hs[b], n, b)
        Sq = MF.face_areas_by_query(g, pa, os[b], hs[b], n, b)
        @test S === Sq
        @test MF.cell_geometry(g, pa, os[b], hs[b], n, b) ===
              MF.cell_geometry_by_query(g, pa, os[b], hs[b], n, b)
        for j in 1:3, (e, f) in ((mod1(j + 2, 3), mod1(j + 1, 3)),
                                 (mod1(j + 1, 3), mod1(j + 2, 3))), r in (1, 2)
            e ≤ D || continue
            @test MF.face_row_areas(g, pa, os[b], hs[b], n, Val(e), Val(f), Val(r), b) ===
                  MF.face_row_areas_by_query(g, pa, os[b], hs[b], n, Val(e), Val(f), Val(r),
                                             b)
        end
        𝔅̄ = SVector(ntuple(a -> sum((S[a][1] + S[a][2]) .* 𝔅₀) / 2, 3))
        B = MF.cell_field(g, pa, os[b], hs[b], n, b, 𝔅̄)
        cellerr = max(cellerr, maximum(abs, B - 𝔅₀))
        J = MF.jacobian(g, pa, os[b], hs[b], n, Val(ntuple(_ -> 0, D)), b)
        jerr = max(jerr, maximum(abs, J * 𝔅̄ / MF.det3(J) - 𝔅₀))
    end
    @info "A uniform field on a wavy mesh, D = $D: the faces' flux to $flux, the cell " *
          "field to $cellerr, J𝔅̄/𝒥 $jerr off"
    @test flux ≤ 8 * eps()
    @test cellerr ≤ 8 * eps()
    @test 1e-3 < jerr < 0.1
    @test MF.max_div_B(p, u, 0.0) ≤ 1e-14
    n, b = ntuple(e -> e + 1, D), 1
    @test rec_allocations(MF.cell_field, g, pa, os[b], hs[b], n, b, 𝔅₀) == 0
    @test rec_allocations(MF.cell_face_areas, g, pa, os[b], hs[b], n, b) == 0
    @test rec_allocations(MF.cell_geometry, g, pa, os[b], hs[b], n, b) == 0
    @test rec_allocations(MF.face_row_areas, g, pa, os[b], hs[b], n, Val(min(D, 2)),
                          Val(1), Val(2), b) == 0
end

# A uniform ideal state with a uniform field: the background `𝔅̄`, the flow `v`, `E = −v ×
# B` in the case's metric.
struct MFUniform{T}
    ρ::T
    v::SVector{3,T}
    s::T
    E::SVector{3,T}
    B::SVector{3,T}
end
@inline (u::MFUniform{T})(x::SVector{3,T}, t) where {T} =
    (u.ρ, u.v, u.s, T(1 // 2), u.E, u.B)

function mf_uniform_case(D; provider, layout)
    B = SVector(0.3, -0.2, 0.25)
    v = SVector(0.3, -0.2, D == 3 ? 0.1 : 0.0)
    m = MF.point_metric(provider, 0.0, SVector(0.5, 0.5, 0.5))
    s = MF.EntropyEOS.polytropic_entropy(MC_GAS, 1.0)
    return MHDCase(Float64, Val(D); fields=MFUniform(1.0, v, s, MF.ideal_E(m, v, B / m.sqrtγ),
                                                     B / m.sqrtγ),
                   potential=MCNoPotential(), eos=MC_GAS,
                   MF.recovery_options(MC_GAS, 1e-9)..., model=IdealConductor(), provider,
                   𝔅̄=B, periodic=true, extents=ntuple(_ -> (0.0, 1.0), D),
                   roots=ntuple(_ -> 2, D), layout)
end

# The largest change of each cell variable relative to its largest value, of the faces'
# `𝔅` relative to the largest, `∇·𝔅` after every step, and the totals' drift.
function mf_uniform_drift(D, frame)
    box = mc_box(D, 2; frame)
    case = mf_uniform_case(D; provider=MF_SHIFTED, layout=box)
    divs = Float64[]
    monitor(p, u, t) = push!(divs, max_div_B(p, u, t))
    r = evolve!(case, Val(D); N=8, t_end=1 // 4, limiter=:ppm, after_step=monitor)
    u0 = exact_state(r.p, case, 0.0)
    a, a0 = statearray(r.u, r.p.sets, 1), statearray(u0, r.p.sets, 1)
    # Relative to the state's largest value: `S_z` and `𝔈` hold field products that are
    # zero but for rounding in some components.
    drift = maximum(abs, a .- a0) / maximum(abs, a0)
    # The faces' `𝔅` at the owned faces: in 3D the ghosts beyond three glued faces at once
    # are left unfilled across the wrap (AMR-20), and the curl there reads them.
    own(d) = (f = r.p.f.B[d];
              view(f.work, ntuple(e -> f.G[e] .+ (1:(f.forest.N + staggers(f)[e])), D)...,
                   :, :))
    MF.update_fields!(r.p, r.u, r.t)
    Bt = [copy(own(d)) for d in 1:3]
    MF.update_fields!(r.p, u0, 0.0)
    B0 = [copy(own(d)) for d in 1:3]
    dB = maximum(d -> maximum(abs, Bt[d] .- B0[d]), 1:3) / maximum(d -> maximum(abs, B0[d]), 1:3)
    totals = maximum(abs.(conserved_totals(r.p, r.u) .- r.totals0)[1:7] ./
                     max.(conserved_scales(r.p, u0)[1:7], 1e-300))
    return (; drift, dB, divb=maximum(divs), totals, r.nsteps)
end

function mf_uniform_check(D)
    mesh = mf_uniform_drift(D, :mesh)
    frame = mf_uniform_drift(D, :centre)
    @info "A uniform state with a uniform field on a wavy mesh, D = $D" mesh frame
    @test mesh.nsteps ≥ 20
    @test mesh.drift ≤ 16 * eps()
    @test mesh.dB ≤ 16 * eps()
    @test mesh.divb ≤ 1e-14
    @test mesh.totals ≤ 8 * eps() * mesh.nsteps
    @test frame.drift > 1e-3
    @test frame.divb > 1e-6
    return nothing
end

@testset "A uniform state with a uniform field stays uniform to rounding on a wavy mesh, and not with the analytic frame: D=2" begin
    # Guards free-stream preservation with a field ("The scheme on a mapped patch" in
    # `CODE.md`, step 25): the background's flux `𝐒 · 𝔅̄` through each face, the cell's
    # field from the inverse of its mean face areas, the face state's normal field moved
    # along `J_d` to the face's own flux, the electromotive force in the edge's frame
    # (exact for a uniform field with a shift, and with no jump to dissipate on cells of
    # unequal size), and the charge through the cell's own faces (zero for a uniform `𝔈`)
    # — each one of them taken from the analytic frame, or a field not uniform in the
    # cells, would stir the state. In flat spacetime in linear coordinates
    # (`helpers/linear_minkowski.jl`), uniform with `α = 0.8`, a shift `|β| = 0.27` and a
    # non-diagonal `γ_ij`, the flow `v = (0.3, −0.2, 0)` through `𝔅̄ = (0.3, −0.2, 0.25)`
    # under `IdealConductor`, to `t = 1/4`; the shift reaches the electromotive force's
    # `β^a 𝔅^b`, the gauge's `β^a A_a` and the light cones. The negative control is
    # `helpers/wavy_box.jl`'s analytic frame at the faces', cells' and edges' centres,
    # whose areas do not close a cell: the background's flux has a divergence there.
    # Measured: the mesh's cells drift 1.9e−16, its faces' `𝔅` 2.1e−16, `∇·𝔅` 3.2e−16, in
    # 38 steps; the analytic frame's cells 7.8e−3, `∇·𝔅` 3.2e−3.
    mf_uniform_check(2)
end

@full_tier @testset "A uniform state with a uniform field stays uniform to rounding on a wavy mesh, and not with the analytic frame: D=3" begin
    # Guards the same in 3D, where every edge has two transverse directions and a face's
    # area is the cross product of diagonals out of a plane; in the full tier, a 3D study
    # run twice (see the log for the numbers).
    mf_uniform_check(3)
end

# --- the brick through the mapped arithmetic, with a field --------------------------------

# The oblique Alfvén wave in a shifted flat metric, on the brick and on the wavy box under `ε =
# 0` (the brick under the scale `√2/2`, through the non-affine branch), from the same
# state: the cells' `du` equal to rounding, the potentials' in the logical components,
# `A_j = (√2/2) A_j` along a present direction.
function mf_brick_through(D)
    c1 = alfven_wave_case(Float64; roots=1)
    case = oblique_case(MHDCase(Float64, Val(1); fields=c1.fields, potential=c1.potential,
                                eos=c1.eos, opts=c1.opts, proj=c1.proj, pol=c1.pol,
                                model=c1.model, provider=MF_SHIFTED, 𝔅̄=c1.𝔅̄,
                                periodic=true, extents=c1.extents, roots=c1.roots);
                        N=8, roots=1, direction=D == 2 ? (1, 1) : (1, 1, 1))
    L = case.extents[1][2]
    box = WavyBox(ntuple(_ -> 0.0, D), ntuple(_ -> L, D), ntuple(_ -> 2, D), 0.0)
    cl = MHDCase(case; layout=box)
    fb = Forest{Float64}(ntuple(_ -> 2, D); N=8, periodic=case.periodic,
                         extents=case.extents)
    pb = MHDProblem(mhd_fields(Float64, fb), case; limiter=:ppm)
    pl = mc_problem(cl, box; limiter=:ppm)
    @test !MF.brick_block(pl.geometry, pl.patches, 1)
    ub = exact_state(pb, case, 0.0)
    ul = exact_state(pl, cl, 0.0)
    s = L / 2                                        # J = s I along the present axes
    scale(i) = i == 1 || i == 5 || i - 1 > D ? 1.0 : s
    for i in 1:5
        vb, vl = stateview(ub, pb.sets, i), stateview(ul, pl.sets, i)
        @test isapprox(vl, scale(i) * vb; rtol=8 * eps(), atol=8 * eps() * maximum(abs, vb))
    end
    dub, dul = similar(ub), similar(ul)
    MF.mhd_rhs!(dub, ub, pb, 0.0)
    MF.mhd_rhs!(dul, ul, pl, 0.0)
    # The cells against their own scale, the potentials against theirs together: `Φ̃`'s
    # tendency is zero but for rounding, the wave's `∇·A` vanishing.
    scU = maximum(abs, stateview(dub, pb.sets, 1))
    scA = maximum(i -> maximum(abs, stateview(dub, pb.sets, i)), 2:5)
    @test scU > 1e-3 && scA > 1e-3
    worst = maximum(1:5) do i
        vb, vl = stateview(dub, pb.sets, i), stateview(dul, pl.sets, i)
        maximum(abs, vl - scale(i) * vb) / (i == 1 ? scU : scA)
    end
    @info "A brick through the mapped arithmetic with a field, D = $D: du to $worst"
    @test worst ≤ 256 * eps()
    @test MF.max_rate(pl, ul, 0.0) ≈ MF.max_rate(pb, ub, 0.0) rtol = 8 * eps()
    # The totals against the largest total's scale: under the scale `√3/2` the vertices'
    # positions round at `eps |x|`, so each cell's volume at about `16 eps`, the same way in
    # every cell of a uniform `D` (measured in 3D: 6.4 eps of the largest scale, and in
    # Minkowski's metric `Σ V hᴰ D` 57 eps of its own total off, 13 eps of `τ`'s, the
    # largest; in 2D 0.18 eps).
    tl, tb = conserved_totals(pl, ul), conserved_totals(pb, ub)
    sc = maximum(conserved_scales(pb, ub))
    @info "A brick through the mapped arithmetic with a field, D = $D: totals to " *
          "$(maximum(abs.(tl .- tb)) / (eps() * sc)) eps of the largest scale"
    @test maximum(abs.(tl .- tb)) ≤ 16 * eps() * sc
    return nothing
end

@testset "A brick taken through the mapped arithmetic is the brick to rounding, with a field: D=2" begin
    # Guards the fields' mapped arithmetic against the brick's (step 25): with `ε = 0` the
    # wavy box is the brick under the scale `√2/2`, taken through the non-affine branch —
    # the curl's background flux, the cell field, the face-normal field, the electromotive
    # force's frame and its departure reconstruction, the gauge's `K` and `|𝒥|`, the
    # charge through the faces, the initial potential by the chord — so its `du` from the
    # brick's state is the brick's, the potentials' scaled by the chord, up to rounding.
    # The oblique Alfvén wave in flat spacetime in linear coordinates, with a lapse, a
    # shift and a non-diagonal `γ_ij`, reaches every term. Measured: `du` the brick's to
    # 3.0e−14 (2D) and 3.9e−14 (3D) of its scale.
    mf_brick_through(2)
end

@full_tier @testset "A brick taken through the mapped arithmetic is the brick to rounding, with a field: D=3" begin
    # Guards the same in 3D; in the full tier, as it compiles the 3D kernels' mapped
    # branch for a claim the 2D testset makes of the same code.
    mf_brick_through(3)
end

# --- the waves -----------------------------------------------------------------------------

# A periodic 1D wave turned along the diagonal (`oblique_case`), at `roots = R` of `N = 8`
# along each axis, on the brick or on the wavy box of the same extent: the L1 errors of
# the cell variables against the exact solution at `t_end`, the totals' drift in units of
# `eps · scale · nsteps` (`scale` the largest of the totals' scales), and `∇·𝔅` after
# every step.
function mf_wave_errors(c1, D, R, wavy; t_end, limiter=:mc)
    case = oblique_case(c1; N=8, roots=R, direction=D == 2 ? (1, 1) : (1, 1, 1))
    if wavy
        L = case.extents[1][2]
        box = WavyBox(ntuple(_ -> 0.0, D), ntuple(_ -> L, D), ntuple(_ -> R, D), 0.04)
        case = MHDCase(case; layout=box)
    end
    divs = Float64[]
    monitor(p, u, t) = push!(divs, max_div_B(p, u, t))
    r = evolve!(case, Val(D); N=8, t_end, chunk=t_end, limiter, after_step=monitor)
    e = l1_errors(r.p, r.u, exact_state(r.p, case, r.t)).U
    scale = maximum(conserved_scales(r.p, r.u)[1:7])
    drift = maximum(abs, (conserved_totals(r.p, r.u) .- r.totals0)[1:7]) /
            (eps() * scale * r.nsteps)
    return (; e, drift, divb=maximum(divs), r.nsteps)
end

# The rates of the named variables on the brick and on the wavy mesh.
function mf_wave_study(name, c1, D, roots, vars; t_end)
    runs = [(; brick=mf_wave_errors(c1, D, R, false; t_end),
             wavy=mf_wave_errors(c1, D, R, true; t_end)) for R in roots]
    out = map(vars) do (vn, v)
        eb, ew = [r.brick.e[v] for r in runs], [r.wavy.e[v] for r in runs]
        brick, wavy = mc_rates(eb), mc_rates(ew)
        @info "The $name on a wavy mesh, D = $D: $vn rates on the brick " *
              "$(round.(brick; digits=2)), on the wavy mesh $(round.(wavy; digits=2)); " *
              "L1 errors brick $(round.(eb; sigdigits=3)), wavy $(round.(ew; sigdigits=3))"
        vn => (; brick, wavy, eb, ew)
    end
    drift = maximum(max(r.brick.drift, r.wavy.drift) for r in runs)
    divb = maximum(r.wavy.divb for r in runs)
    @info "The $name on a wavy mesh, D = $D: totals $(round(drift; sigdigits=2)) ulp a " *
          "step, ∇·𝔅 $divb, steps $([r.wavy.nsteps for r in runs])"
    return (; rates=out, drift, divb)
end

const MF_EM_VARS = (("S_x", MF.U_S), ("τ", MF.U_TAU), ("𝔈ˣ", MF.U_E), ("𝔈ᶻ", MF.U_E + 2))
const MF_ALFVEN_VARS = (("S_x", MF.U_S), ("S_z", MF.U_S + 2), ("τ", MF.U_TAU))

function mf_waves(D, roots; em_t, alfven_frac)
    em = mf_wave_study("vacuum EM wave", em_wave_case(Float64; roots=1), D, roots,
                       MF_EM_VARS; t_end=em_t)
    c1 = alfven_wave_case(Float64; roots=1)
    al = mf_wave_study("Alfvén wave", c1, D, roots, MF_ALFVEN_VARS;
                       t_end=alfven_period(c1) * alfven_frac)
    for s in (em, al)
        for (vn, r) in s.rates
            # Second order on both meshes: every rate above 1.4 (the brick's own `τ` of the
            # Alfvén wave is 1.44 from 16² to 32²), the finest pair's above 1.6.
            @test all(≥(1.4), r.brick) && all(≥(1.4), r.wavy)
            @test last(r.brick) ≥ 1.6 && last(r.wavy) ≥ 1.6
            # The wavy mesh's errors stay within a few times the brick's (its cells are
            # up to 1.5 times the brick's size along an axis).
            @test all(r.ew .≤ 6 .* r.eb)
        end
        @test s.drift ≤ 8
        @test s.divb ≤ 1e-13
    end
end

@full_tier @testset "The vacuum EM and Alfvén waves on a wavy mesh converge at the brick's order: D=2" begin
    # Guards the fields' order on a mapped patch (step 25): the EMF in the edge's frame,
    # the face-normal field, the cell field and the initial potential by the chord, on two
    # exact solutions crossing the wavy mesh along the diagonal (`oblique_case`), on 16²,
    # 32² and 64² cells under MC, against the exact solution, beside the brick's runs on
    # the same cells. A first-order term — a frame or an area at the wrong point, a
    # face-normal field not the face's — would bring a rate towards 1. The EM wave to `t
    # = 1/4` (its cell variables, `S_x`, `τ`, `𝔈ˣ`, `𝔈ᶻ`), the Alfvén wave to an eighth of
    # its period (`S_x`, `S_z`, `τ`; its `𝔈` is first order on the brick too, "Validation
    # ladder" 1a). Measured, `S_x`: the EM wave's 1.83, 1.76 on the brick and 1.67, 1.99
    # on the wavy mesh; the Alfvén wave's 1.97, 2.45 and 1.98, 2.31; the lowest, the Alfvén
    # wave's `τ`, 1.44, 2.09 and 1.57, 2.08; the wavy mesh's errors 1.4–3.5 times the
    # brick's. In the full tier: twelve 2D runs (1m48s on the laptop).
    mf_waves(2, (2, 4, 8); em_t=1 // 4, alfven_frac=1 // 8)
end

@full_tier @testset "The vacuum EM and Alfvén waves on a wavy mesh converge at the brick's order: D=3" begin
    # Guards the same in 3D, along `(1, 1, 1)/√3` on the periodic `[0, √3]³`, where every
    # edge's EMF has two transverse reconstructions on the mapped faces; 16³ and 32³ cells,
    # a shorter run (the EM wave to `1/8`, the Alfvén wave to a sixteenth of its period).
    # Measured, `S_x`: the EM wave's 1.69 on the brick, 1.84 on the wavy mesh; the Alfvén
    # wave's 2.25 and 2.11 (its `τ` 2.42 and 1.88). 4m15s on the laptop.
    mf_waves(3, (2, 4); em_t=1 // 8, alfven_frac=1 // 16)
end

# --- the resistive tube ---------------------------------------------------------------------

# The resistive shock tube (`resistive_tube_case`'s states, `Γ = 2`, `Constant(σ)`) made
# periodic for the wavy box: the left state on `[1/4, 3/4]`, the right one outside,
# `A_z = −∫ B_y dx` (`∫ B_y = 0` over the period). Translation-invariant along `y` and `z`.
struct MFTube{T}
    l::NTuple{3,T}                                   # ρ, s, B_y
    r::NTuple{3,T}
end
@inline function (w::MFTube{T})(x::SVector{3,T}, t) where {T}
    u = x[1] - floor(x[1])
    q = 1 / 4 ≤ u < 3 / 4 ? w.l : w.r
    z = zero(SVector{3,T})
    return q[1], z, q[2], T(1 // 2), z, SVector(zero(T), q[3], zero(T))
end
struct MFTubePotential{T}
    B::T
end
@inline function (w::MFTubePotential{T})(x::SVector{3,T}, t) where {T}
    u = x[1] - floor(x[1])
    Az = u < 1 / 4 ? w.B * u : u < 3 / 4 ? w.B / 2 - w.B * u : w.B * u - w.B
    return SVector(zero(T), zero(T), Az), zero(T)
end

function mf_tube_case(D; roots, layout=nothing, σ=10.0)
    eos = MF.shock_gas(Float64, 2)
    s(ρ, p) = MF.EntropyEOS.polytropic_entropy(eos, p / ρ^2)
    w = MFTube((1.0, s(1.0, 1.0), 0.5), (0.125, s(0.125, 0.1), -0.5))
    return MHDCase(Float64, Val(D); fields=w, potential=MFTubePotential(0.5), eos,
                   MF.recovery_options(eos, 1e-10)..., model=Constant(σ), periodic=true,
                   extents=ntuple(_ -> (0.0, 1.0), D), roots=ntuple(_ -> roots, D), layout)
end

# Each owned cell's centre along `x`, its volume `V hᴰ` and its ten cell variables.
function mf_cell_samples(r, D)
    p = r.p
    U = Array(statearray(r.u, p.sets, 1))
    o, hs, pa = Array(p.origins), Array(p.spacings), MF.host_patches(p)
    N = p.f.U.forest.N
    xs, ws, vals = Float64[], Float64[], NTuple{10,Float64}[]
    for b in axes(U, D + 2), I in CartesianIndices(ntuple(_ -> N, D))
        n = Tuple(I)
        x = MF.point_position(p.geometry, pa, o[b], hs[b], n, Val(ntuple(_ -> 0, D)), b)
        push!(xs, x[1])
        push!(ws, MF.cell_volume(p.geometry, pa, o[b], hs[b], n, b) * hs[b]^D)
        push!(vals, ntuple(v -> U[n..., v, b], 10))
    end
    return xs, ws, vals
end

# The L1 distance of a run's cells from the reference, a fine 1D brick run interpolated
# linearly (periodically) to each cell's centre.
function mf_tube_distance(r, D, ref)
    xs, ws, vals = mf_cell_samples(r, D)
    rx, rv = ref
    M = length(rx)
    acc = zeros(10)
    for k in eachindex(xs)
        u = mod(xs[k] - 1 / (2M), 1.0) * M
        i = floor(Int, u)
        f = u - i
        q0, q1 = rv[mod(i, M) + 1], rv[mod(i + 1, M) + 1]
        acc .+= ws[k] .* abs.(vals[k] .- ((1 - f) .* q0 .+ f .* q1))
    end
    return acc ./ sum(ws)
end

const MF_TUBE_VARS = (("D", MF.U_D), ("S_x", MF.U_S), ("τ", MF.U_TAU), ("𝔈ᶻ", MF.U_E + 2))

function mf_tube_study(D, roots; t_end)
    rref = evolve!(mf_tube_case(1; roots=128), Val(1); N=8, t_end, limiter=:mc)
    xs, _, vals = mf_cell_samples(rref, 1)
    perm = sortperm(xs)
    ref = (xs[perm], vals[perm])
    runs = map(roots) do R
        rb = evolve!(mf_tube_case(1; roots=R), Val(1); N=8, t_end, limiter=:mc)
        box = WavyBox(ntuple(_ -> 0.0, D), ntuple(_ -> 1.0, D), ntuple(_ -> R, D), 0.04)
        divs = Float64[]
        monitor(p, u, t) = push!(divs, max_div_B(p, u, t))
        rw = evolve!(mf_tube_case(D; roots=R, layout=box), Val(D); N=8, t_end,
                     limiter=:mc, after_step=monitor)
        scale = maximum(conserved_scales(rw.p, rw.u)[1:7])
        drift = maximum(abs, (conserved_totals(rw.p, rw.u) .- rw.totals0)[1:7]) /
                (eps() * scale * rw.nsteps)
        (; eb=mf_tube_distance(rb, 1, ref), ew=mf_tube_distance(rw, D, ref), drift,
         divb=maximum(divs), stages=sum(c -> collect(c.tally.bits), rw.chunks))
    end
    for (vn, v) in MF_TUBE_VARS
        eb, ew = [r.eb[v] for r in runs], [r.ew[v] for r in runs]
        brick, wavy = mc_rates(eb), mc_rates(ew)
        @info "The resistive tube on a wavy mesh, D = $D: $vn rates against the brick's " *
              "solution on 1024 cells: brick $(round.(brick; digits=2)), wavy mesh " *
              "$(round.(wavy; digits=2)); L1 brick $(round.(eb; sigdigits=3)), wavy " *
              "$(round.(ew; sigdigits=3))"
        # The order over the whole range: a discontinuity's L1 rate between neighbouring
        # resolutions scatters (0.28–0.82 here, on both meshes alike).
        nb = log2(first(eb) / last(eb)) / (length(eb) - 1)
        nw = log2(first(ew) / last(ew)) / (length(ew) - 1)
        @test nb ≥ 0.25 && nw ≥ 0.25
        length(roots) ≥ 3 && @test abs(nw - nb) ≤ 0.15
        @test all(ew .≤ 1.5 .* eb)
    end
    drift = maximum(r -> r.drift, runs)
    divb = maximum(r -> r.divb, runs)
    @info "The resistive tube on a wavy mesh, D = $D: totals $(round(drift; sigdigits=2)) " *
          "ulp a step, ∇·𝔅 $divb"
    @test drift ≤ 8
    @test divb ≤ 1e-13
    # `σ = 10`: every stage takes the resistive branch, none falls back.
    @test all(r -> r.stages[5] == 0 && r.stages[1] == 0, runs)
    return nothing
end

@full_tier @testset "The resistive tube on a wavy mesh converges as the brick's does: D=2" begin
    # Guards the fields' scheme on discontinuous data through the implicit stage solve
    # (step 25): the resistive tube (`resistive_tube_case`'s states at `σ = 10`, made
    # periodic, two diaphragms) along `x` across the wavy mesh, to `t = 1/5`, on 16², 32²
    # and 64² cells under MC, against the brick's solution on 1024 cells (a 1D run,
    # interpolated to each cell's centre), beside the 1D brick's runs on 16, 32 and 64
    # cells: the same order over the range, below one for the discontinuities (`CODE.md`,
    # "Validation ladder" 1b), within 0.15 of the brick's, and errors within half again
    # the brick's at each resolution. Measured, from 16 to 64 cells: `D` 0.55 on the brick
    # and 0.57 on the wavy mesh, `S_x` 0.48 and 0.50, `τ` 0.63 and 0.74, `𝔈ᶻ` 0.58 and
    # 0.55; the errors 0.91–1.28 times the brick's. In the full tier: a 1D reference and
    # three 2D runs (58 s on the laptop).
    mf_tube_study(2, (2, 4, 8); t_end=1 // 5)
end

@full_tier @testset "The resistive tube on a wavy mesh converges as the brick's does: D=3" begin
    # Guards the same in 3D on 16³ and 32³ cells, to `t = 1/5`: the errors decreasing and
    # within half again the brick's. Measured, from 16³ to 32³: `D` 0.61 on the brick and
    # 0.39 on the wavy mesh, `S_x` 0.28 and 0.31, `τ` 0.51 and 0.66, `𝔈ᶻ` 0.77 and 0.46;
    # the errors 0.91–1.20 times the brick's. (To `t = 1/10` the wavy mesh's `D` fell at
    # 0.24, its errors 1.07 times the brick's at 32³: too short a run for 16³.) 3m55s on
    # the laptop.
    mf_tube_study(3, (2, 4); t_end=1 // 5)
end
