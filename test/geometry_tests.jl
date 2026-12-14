# Step 23, rung P0 of "Every patch: the ladder" in `CODE.md`: the geometry provider
# changes nothing. On a brick (`layout = nothing`, `Cartesian()`) every other test file
# holds the scheme to what it was; here a brick under a one-patch affine atlas of the
# test's own (`helpers/affine_box.jl`) is held to the brick bit for bit, the queries to
# their folded constants, and the constructors to their refusals. Uses
# `helpers/recovery_states.jl`'s `rec_allocations`.

using TreeMultiPatch: PolarAnnulus, SevenPatchBall, layout_forest
using SpacetimeMetrics: KerrSchild, Minkowski
using StaticArrays: SVector

const GEO = TreeGRRMHD

# The two-dimensional case: the field loop on `[−1, 1] × [−½, ½]`, whose origin is not
# zero and whose box straddles it, so that the brick anchors its positions at zero and
# the layout at its corner (TreeAMR's `nodeposition`), at the scale `s = 1/2`.
geo_case2() = field_loop_case(Float64; roots=(4, 2))
const GEO_BOX2 = AffineBox((-1.0, -0.5), 0.5, (4, 2))

# The three-dimensional case: the Alfvén wave extruded, on the box `[1, 2] × [0, ½]²`, in
# a metric of the caller's. Three: flat spacetime in linear coordinates
# (`helpers/linear_minkowski.jl`), uniform, with a lapse, a shift and a non-diagonal
# `γ_ij`; a Kerr-Schild hole (`M = 1/10`) outside the box, so that every kernel's metric
# depends on its position; and, for the vertex metric alone (below), Minkowski in
# Cartesian coordinates. Neither is the wave's metric; what is compared
# is the arithmetic, the same on the brick and under the atlas.
function geo_case3(provider)
    c = extruded_case(alfven_wave_case(Float64; L=1, roots=4), Val(3); N=8, roots=2)
    return MHDCase(Float64, Val(3); fields=c.fields, potential=c.potential, eos=c.eos,
                   opts=c.opts, proj=c.proj, pol=c.pol, model=c.model, provider,
                   𝔅̄=c.𝔅̄, periodic=c.periodic,
                   extents=((1.0, 2.0), (0.0, 0.5), (0.0, 0.5)), roots=c.roots)
end
const GEO_SHIFTED = Analytic(SHIFTED_FLAT)
const GEO_FLAT = Analytic(Minkowski())
const GEO_CURVED = Analytic(KerrSchild(0.1))
const GEO_BOX3 = AffineBox((1.0, 0.0, 0.0), 0.25, (4, 2, 2))

# The brick's problem and the layout's, over the case's roots at `N` cells a block.
function geo_problems(case, layout; N, limiter)
    fb = Forest{Float64}(case.roots; N, periodic=case.periodic, extents=case.extents)
    pb = MHDProblem(mhd_fields(Float64, fb), case; limiter)
    lc = MHDCase(case; layout)
    fl = layout_forest(Float64, layout; N)
    pl = MHDProblem(mhd_fields(Float64, fl; layout), lc; limiter)
    return pb, pl, lc
end

@testset "The geometry provider's queries are the folded constants on a brick and an affine patch" begin
    # Guards `src/geometry.jl`'s queries: a brick's or an affine patch's chord, area,
    # volume and Jacobian not the constants that fold away, a position not the brick's
    # `point_x`, the per-block branch taking the wrong patch, a query that allocates or
    # does not infer (it runs in every kernel), and a provider that is not `isbits`.
    o, h, n = (((0.25, -0.5), (3, 5)), 0.125, (2, 7))
    vc = Val((1, 0))
    for (g, patches) in ((Cartesian(), nothing), (GEO.geometry(Float64, GEO_BOX2),
                                                  Int32[1]))
        @test isbits(g)
        @test GEO.point_position(g, patches, o, h, n, vc, 1) == GEO.point_x(o, h, n, vc)
        @test GEO.edge_chord(g, patches, o, h, n, Val(2), 1) == [0.0, 1.0, 0.0]
        @test GEO.face_area(g, patches, o, h, n, Val(1), 1) == [1.0, 0.0, 0.0]
        @test GEO.cell_volume(g, patches, o, h, n, 1) === 1.0
        @test GEO.jacobian(g, patches, o, h, n, vc, 1) == [1 0 0; 0 1 0; 0 0 1]
        @test GEO.inverse_jacobian(g, patches, o, h, n, vc, 1) == [1 0 0; 0 1 0; 0 0 1]
        @test GEO.jacobian_det(g, patches, o, h, n, vc, 1) === 1.0
        @test GEO.handedness(g, patches, h, 1) === 1.0
        @test (@inferred GEO.point_position(g, patches, o, h, n, vc,
                                            1)) isa SVector{3,Float64}
        @test rec_allocations(GEO.point_position, g, patches, o, h, n, vc, 1) == 0
        @test rec_allocations(GEO.face_area, g, patches, o, h, n, Val(1), 1) == 0
    end
    # The scale of a layout: its affine patch's (the ball's cube, `2Lc/n`), 1 without one
    # (the annulus); the per-block branch takes the cube's constants and a shell's mapped
    # numbers (rung P1, step 24; `mapped_cells_tests.jl`), never the other's.
    ball = SevenPatchBall(1.0, 4.0, (4, 2))
    @test GEO.layout_scale(ball) === 0.5
    @test GEO.layout_scale(PolarAnnulus(1.0, 2.0, (4, 2))) === 1.0
    g = GEO.geometry(Float64, ball)
    @test isbits(g) && sizeof(g) ≤ 64
    o3, n3, vc3 = ((0.25, -0.5, 0.5), (3, 5, 1)), (2, 7, 3), Val((1, 0, 0))
    @test GEO.cell_volume(g, Int32[1, 2], o3, h, n3, 1) === 1.0
    @test GEO.point_position(g, Int32[1, 2], o3, h, n3, vc3, 1) ==
          GEO.point_x(o3, h, n3, vc3)
    @test GEO.brick_block(g, Int32[1, 2], 1) && !GEO.brick_block(g, Int32[1, 2], 2)
    ζ = GEO.point_x(o3, h, n3, vc3)
    @test GEO.point_position(g, Int32[1, 2], o3, h, n3, vc3, 2) ≈
          collect(TreeAMR.chart_map(ball, Tuple(ζ ./ 0.5), 2))
    @test GEO.cell_volume(g, Int32[1, 2], o3, h, n3, 2) > 0
end

@testset "A layout the scheme cannot run on yet is refused, saying why" begin
    # Guards the refusals of a layout: a forest with an outer face and no hooks (a
    # periodic case on the annulus, whose circles are outer faces, or on an open affine
    # box) running with its ghosts unfilled — since step 26 such a face takes the case's
    # hooks (`annulus_tests.jl`), and until then it was refused outright; a layout case
    # and neutrinos on a layout before rung P7. (Until step 24 a non-affine patch was
    # refused too, until rung P5 a static mesh and a checkpoint, and until AMR-23 an
    # adaptive run; `ball_tests.jl` and `checkpoint_tests.jl` run them.)
    case = geo_case2()
    annulus = PolarAnnulus(1.0, 2.0, (4, 2))
    fa = layout_forest(Float64, annulus; N=8)
    @test_throws ArgumentError MHDProblem(mhd_fields(Float64, fa; layout=annulus),
                                          MHDCase(case; layout=annulus); limiter=:mc)
    open2 = AffineBox((-1.0, -0.5), 0.5, (4, 2); wraps=false)
    fo = layout_forest(Float64, open2; N=8)
    @test_throws ArgumentError MHDProblem(mhd_fields(Float64, fo; layout=open2),
                                          MHDCase(case; layout=open2); limiter=:mc)
    # A forest that is not the layout's.
    fb = Forest{Float64}(case.roots; N=8, periodic=case.periodic, extents=case.extents)
    @test_throws ArgumentError mhd_fields(Float64, fb; layout=GEO_BOX2)
    @test_throws ArgumentError MHDCase(case; layout=GEO_BOX3)    # a 3D layout, a 2D case
end

# Rung P0's claim on one right-hand side, in `D` dimensions.
function geo_brick_du(D)
    case, layout = D == 2 ? (geo_case2(), GEO_BOX2) : (geo_case3(GEO_SHIFTED), GEO_BOX3)
    pb, pl, lc = geo_problems(case, layout; N=8, limiter=:ppm)
    @test pl.geometry isa Mapped && pb.geometry isa Cartesian
    # The corners differ in form, the brick's anchored at zero where zero is a node and
    # the layout's at the patch's mapped corner, and every position they give is the same.
    ob, ol, hb = Array(pb.origins), Array(pl.origins), Array(pb.spacings)
    first_point(o, h) = GEO.point_x(o, h, ntuple(_ -> 1, D), Val(ntuple(_ -> 1, D)))
    @test all(b -> first_point(ol[b], hb[b]) === first_point(ob[b], hb[b]), eachindex(ob))
    @test bits_equal(Array(pl.spacings), hb)
    ub, ul = exact_state(pb, case, 0.0), exact_state(pl, lc, 0.0)
    @test bits_equal(ul, ub)
    dub, dul = similar(ub), similar(ul)
    GEO.mhd_rhs!(dub, ub, pb, 0.0)
    GEO.mhd_rhs!(dul, ul, pl, 0.0)
    @test bits_equal(dul, dub)
    @test maximum(abs, dub) > 0
    @test GEO.max_rate(pl, ul, 0.0) === GEO.max_rate(pb, ub, 0.0)
    @test all(map(===, conserved_totals(pl, ul), conserved_totals(pb, ub)))
    return nothing
end

@tier :gate @testset "A brick under a one-patch affine atlas has the brick's du bit for bit: D=2" begin
    # Guards rung P0 ("Every patch: the ladder" in `CODE.md`): the layout's per-block
    # origins and spacings not the brick's (`o + s·lo` and `s·h`, exact for a dyadic `o`
    # and `s`), a kernel reading the logical position or spacing on an affine patch, the
    # glue of a wrapped patch filling otherwise than the brick's periodic wrap, and the
    # volume weights and rates not the physical ones. At one and four threads, as the
    # suite runs.
    geo_brick_du(2)
end

@tier :full @testset "A brick under a one-patch affine atlas has the brick's du bit for bit: D=3" begin
    # Guards the same in 3D, in a shifted metric; in the full tier since step 27a, for the
    # quick tier's time on GitHub (29 s on the laptop, most of it compiling the 3D kernels
    # under the atlas): the next testset makes the claim in 3D in every tier, before the
    # unify and in Kerr-Schild.
    geo_brick_du(3)
end

@tier :gate @testset "Every kernel's tendency on a curved metric under the atlas is the brick's, copy for copy" begin
    # Guards the kernels' positions where the metric depends on them (Kerr-Schild): a
    # kernel reading a position other than the brick's on an affine patch. Compared
    # before `rhs!`'s `unify!(du)`, every copy of every shared point: the metric is not
    # periodic, so the copies of a point across the wrap differ, and at the corner where
    # 2ᴰ copies meet across the wrap TreeAMR takes another copy as the primary across a
    # self-glued patch than across a periodic brick (measured in step 23: the copies equal
    # in both, the unified value one of them in each). Where the copies agree, as in a
    # periodic metric, the unified `du` is the brick's (above).
    case = geo_case3(GEO_CURVED)
    pb, pl, lc = geo_problems(case, GEO_BOX3; N=8, limiter=:ppm)
    ub, ul = exact_state(pb, case, 0.0), exact_state(pl, lc, 0.0)
    @test bits_equal(ul, ub)
    dub, dul = similar(ub), similar(ul)
    for (p, u, du) in ((pb, ub, dub), (pl, ul, dul))
        GEO.prepare!(p, u, 0.0)
        GEO.face_fluxes!(p, 0.0)
        GEO.edge_emfs!(p, 0.0)
        GEO.tendencies!(du, p, 0.0)
    end
    @test bits_equal(dul, dub)
    @test bits_equal(pl.f.P.work[4:11, 4:11, 4:11, :, :], pb.f.P.work[4:11, 4:11, 4:11, :,
                                                                      :])
    @test GEO.max_rate(pl, ul, 0.0) === GEO.max_rate(pb, ub, 0.0)
end

# Rung P0's claim through a few steps of `evolve!`, in `D` dimensions.
function geo_run(D)
    case, layout = D == 2 ? (geo_case2(), GEO_BOX2) : (geo_case3(GEO_SHIFTED), GEO_BOX3)
    t_end = D == 2 ? 0.02 : 0.01
    rb = evolve!(case, Val(D); N=8, t_end, limiter=:mc)
    rl = evolve!(MHDCase(case; layout), Val(D); N=8, t_end, limiter=:mc)
    @test rl.nsteps == rb.nsteps ≥ 2
    @test bits_equal(rl.u, rb.u)
    @info "A run under a one-patch affine atlas, D = $D" rb.nsteps
    return nothing
end

@tier :gate @testset "A run under a one-patch affine atlas is the brick's run bit for bit: D=2" begin
    # Guards the same through `evolve!` (the layout's forest from `layout_forest`, `Δt`
    # from the physical spacings, the stage solve and both limiters): a few steps on the
    # brick and under the atlas, every state and the step count equal.
    geo_run(2)
end

@tier :gate @testset "An adaptive run under a one-patch affine atlas is the brick's bit for bit" begin
    # Guards `evolve!`'s initial adaptation on a layout (step 29a; AMR-23, TreeAMR 0.3.12;
    # `adapt_case_layout!`): `A`'s chart group as one element with its members' hooks, the
    # initial data at the positions the atlas maps, the schedules with the atlas, the flags
    # of the affine patch — through all of it, on an affine patch, the brick's numbers.
    # The field loop with `maxlevel = 1`, two chunks. Measured: both adapt in 2 passes to
    # 20 blocks and take 8 steps, every state equal to the bit.
    case = geo_case2()
    kw = (; N=8, t_end=0.04, chunk=0.02, limiter=:mc, maxlevel=1, refine_tol=0.2,
          coarsen_tol=0.05, buffer=2)
    rb = evolve!(case, Val(2); kw...)
    rl = evolve!(MHDCase(case; layout=GEO_BOX2), Val(2); kw...)
    @test rb.passes ≥ 1 && rb.nblocks > nleaves(Forest{Float64}(case.roots; N=8))
    @test (rl.passes, rl.nblocks, rl.nsteps) == (rb.passes, rb.nblocks, rb.nsteps)
    @test bits_equal(rl.u, rb.u)
end

@tier :full @testset "A run under a one-patch affine atlas is the brick's run bit for bit: D=3" begin
    # Guards the same in 3D; in the full tier since step 27a, for the quick tier's time
    # on GitHub (30 s on the laptop), the 2D run making the claim of the same code.
    geo_run(3)
end

# Whether, along every dimension, the stored index `i` of block `b` lies beyond its
# patch's low face (`lo`, a range of indices) or its high face (`hi`): a region beyond
# three glued faces at once, a patch corner of the wrapped patch.
function geo_patch_corner(bases, N, roots, b, idx, lo, hi)
    return all(1:3) do d
        B = bases[b][d]
        (B == 0 && idx[d] in lo) || (B + N == roots[d] * N && idx[d] in hi)
    end
end

@tier :gate @testset "The vertex metric under a one-patch affine atlas is the brick's bit for bit" begin
    # Guards `VertexMetricSet`'s `layout` (the coupling contract's path): the per-block
    # geometry the sampled adapter and the gradient read, the fill across a wrapped
    # patch's glue, and the interpolation to every centering, against the brick's, in
    # Minkowski's metric in Cartesian coordinates, whose copies of a point across the wrap
    # agree. TreeAMR 0.3.3 leaves the ghosts beyond three glued faces at once, the wrapped
    # patch's eight corners, unfilled (AMR-20): until it fills them, they and the eight
    # owned cells whose metric gradient reads them are left out of the comparison, and
    # their count is the claim. Minkowski and not `GEO_SHIFTED`, because the count is
    # only sharp where the interpolants are exact: a point whose width-4 interpolant reads
    # an unfilled corner falls back to width 2, and for `η`'s zeros and ones both give the
    # same bits, where for a general constant the width-4 one rounds (1.2425 by 2 ulp).
    # Measured in `GEO_SHIFTED` (2026-12-03): 36 cells, and 25, 6 and 32 edges of `A`,
    # differ by rounding (the cells' `du` by 6e−14 of its scale), all beside the corners.
    case = geo_case3(GEO_FLAT)
    N = 10
    fb = Forest{Float64}(case.roots; N, periodic=case.periodic, extents=case.extents)
    fl = layout_forest(Float64, GEO_BOX3; N)
    vb = VertexMetricSet(Float64, fb; boundary=nothing)
    vl = VertexMetricSet(Float64, fl; boundary=nothing, layout=GEO_BOX3)
    @test bits_equal(Array(vl.spacings), Array(vb.spacings))
    mb = GEO.vertex_metric!(vb, SampledADM(case.provider.metric, vb, 0.0), 0.0)
    ml = GEO.vertex_metric!(vl, SampledADM(case.provider.metric, vl, 0.0), 0.0)
    # The gradient in a kernel allocates nothing, on the brick and under the atlas (step
    # 24 found a closure that boxed its derivatives on every path, 13 times the right-hand
    # side's launches).
    x3 = SVector(1.1, 0.1, 0.1)
    @test rec_allocations(GEO.metric_gradient, mb, 0.0, x3, Val((0, 0, 0)), (3, 3, 3), 1) == 0
    @test rec_allocations(GEO.metric_gradient, ml, 0.0, x3, Val((0, 0, 0)), (3, 3, 3), 1) == 0
    wb, wl = Array(vb.M.work), Array(vl.M.work)
    G = vl.M.G[1]
    bases = [last(c) for c in Array(vl.origins)]
    corner(I) = geo_patch_corner(bases, N, case.roots, I[5], (I[1], I[2], I[3]), 1:G,
                                 (N + G + 2):(N + 2G + 1))
    filled = !any(isnan, wl)
    if filled
        @test bits_equal(wl, wb)
    else
        @info "waiting: AMR-20 (the ghosts beyond three glued faces at once, left unfilled)"
        @test all(I -> isnan(wl[I]) == corner(I), CartesianIndices(wl))
        @test count(isnan, wl) == 8 * G^3 * size(wl, 4)
        @test all(I -> corner(I) || wl[I] === wb[I], CartesianIndices(wl))
    end
    pb, pl, lc = geo_problems(case, GEO_BOX3; N, limiter=:mc)
    ub, ul = exact_state(pb, case, 0.0), exact_state(pl, lc, 0.0)
    dub, dul = similar(ub), similar(ul)
    GEO.prepare!(pb, ub, 0.0; metric=mb)
    GEO.rhs!(dub, pb, 0.0; metric=mb)
    GEO.prepare!(pl, ul, 0.0; metric=ml)
    GEO.rhs!(dul, pl, 0.0; metric=ml)
    if filled
        @test bits_equal(dul, dub)
    else
        @test all(2:5) do i
            bits_equal(statearray(dul, pl.sets, i), statearray(dub, pb.sets, i))
        end
        ab, al = statearray(dub, pb.sets, 1), statearray(dul, pl.sets, 1)
        differ = Set((I[1], I[2], I[3],
                      I[5]) for I in CartesianIndices(al) if al[I] !== ab[I])
        @test length(differ) == 8
        @test all(c -> geo_patch_corner(bases, N, case.roots, c[4], c[1:3], 1:1, N:N),
                  differ)
    end
end
