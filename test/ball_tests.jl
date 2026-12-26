# Step 29, rung P5 of "Every patch: the ladder" in `CODE.md`: the balls. Every set on
# TreeMultiPatch's seven-patch ball runs a whole case: the spherical blast through the cube's
# faces and the shells' corners, the Cowling star in the cube with its atmosphere at rest in
# the shells, and the magnetized star whose dipole reaches into the shells and to the sphere,
# against the brick at the same `h`; and a refined ball, whose cube refines inside the
# margin the shells' reach leaves it ("Refinement on a ball"). Over ranks the ball is
# `mpi_workload.jl`'s, from a checkpoint `checkpoint_tests.jl`'s, and on a device
# `device_tests.jl`'s. The cases and what is read of a run are `helpers/balls.jl`'s; the
# cube against the brick is `helpers/cube_brick.jl`'s.

using TreeMultiPatch: SevenPatchBall, layout_forest

@testset "On a ball only the cube refines: the flags keep the shells, the boxes keep the margin" begin
    # Guards "Refinement on a ball" in `CODE.md`: a shell block flagged to refine (its
    # leaves would leave one level, which `check_geometry` refuses at the next build), and
    # a static box that reaches a block on the cube's faces (TreeAMR would drop its flag or
    # refuse the change, and the mesh would not be the one asked for).
    case = bl_blast_case(; layout=BL_BLAST_BALL)
    p = MHDProblem(mhd_fields(Float64, layout_forest(Float64, BL_BLAST_BALL; N=6);
                              layout=BL_BLAST_BALL), case; limiter=:mc)
    u = exact_state(p, case, 0.0)
    # Every block whose cells fire asks to refine; tolerances below every indicator.
    fl = BL.flags(p, u, 0.0; refine_tol=1e-12, coarsen_tol=1e-13, maxlevel=1, ε=0, ε_g=0)
    pa = Array(p.patches)
    @test all(b -> pa[b] == 1 ? first(fl[b]) == Refine : fl[b] == Keep, eachindex(pa))
    @test count(b -> pa[b] == 1, eachindex(pa)) == 8
    star = MHDCase(tov_case(Float64; L=16, roots=4); layout=BL_STAR_BALL)
    @test_throws "lies on its patch's low face" tov_boxes!(layout_forest(Float64, BL_STAR_BALL;
                                                                          N=8), star)
    # Inside the margin the box refines the cube's inner 2³ roots and nothing else.
    forest = tov_boxes!(layout_forest(Float64, SevenPatchBall(16.0, 40.0, (4, 2)); N=8),
                        star; half_width=8, layout=SevenPatchBall(16.0, 40.0, (4, 2)))
    @test nleaves(forest) == 256 - 8 + 64
    @test all(k -> level(k) == 0 || patch(forest, k) == 1, forest.leaves)
end

@tier :gate @testset "An adaptive run on the ball refines the cube's interior and no shell, its state unified" begin
    # Guards `evolve!`'s adaptive run on a layout (step 29a; AMR-23, TreeAMR 0.3.12): the
    # initial adaptation with `A`'s chart group as one element and its members' hooks, the
    # initial data at the mapped positions (`A_d` a circulation on a curved patch,
    # `adapt_case_layout!`), the flags `Keep` off the cube, and TreeAMR keeping every block
    # within reach of a glue at its level. `helpers/balls.jl`'s blast on
    # `SevenPatchBall(1, 3, (4, 3))` at `N = 6`, whose shells' radial cells (`1/9` over a
    # face's centre) keep their ghosts out of the cube's inner `2³` roots, `maxlevel = 1`,
    # two chunks. Measured: the adaptation converges in 2 passes, the inner `2³` roots
    # refine (352 blocks to 408, 64 at level 1, every one in the cube) and the second
    # chunk's regrid keeps them; `∇·𝔅` 3.1e−16; every set unified but `A`'s coarse copies
    # on the coarse-fine faces, 4 ulp from their fine edges' restriction, as on the brick
    # (`mpi_workload.jl`'s allowance is 8).
    ball = SevenPatchBall(1.0, 3.0, (4, 3))
    r = evolve!(bl_blast_case(; layout=ball), Val(3); N=6, t_end=1 // 5, chunk=1 // 10,
                limiter=:mc, maxlevel=1, refine_tol=0.3, coarsen_tol=0.1, buffer=1)
    forest = first(r.p.sets).forest
    fine = filter(k -> level(k) > 0, forest.leaves)
    @info "The adaptive blast on the seven-patch ball: $(r.passes) passes, blocks per " *
          "chunk $(map(c -> c.nblocks, r.chunks)), $(length(fine)) at level 1, " *
          "$(r.nregrids) regrids, $(r.nsteps) steps; ∇·𝔅 $(max_div_B(r.p, r.u, r.t))"
    @test r.passes ≥ 1 && length(fine) == 64 && all(k -> patch(forest, k) == 1, fine)
    @test all(c -> c.nblocks == 352 - 8 + 64, r.chunks)
    @test max_div_B(r.p, r.u, r.t) ≤ 16 * eps()
    @test all(isfinite, r.u)
    j = 1
    for (s, sc) in zip(BL.state_sets(r.p), BL.state_schedules(r.p))
        m = s isa TreeAMR.SetGroup ? length(s) : 1
        v = reduce(vcat, (Array(stateview(r.u, r.p.sets, k)) for k in j:(j + m - 1)))
        @test unified_deviation(v, s, sc) ≤ 8 * eps(maximum(abs, v))
        j += m
    end
end

@tier :gate @testset "A regrid refines the ball's cube inside its margin, and the refined cube is the refined brick" begin
    # Guards the regrid on a ball (AMR-22, TreeAMR 0.3.10; `regrid_pairs` hands `A`'s chart
    # group with one hook per member): the transfer, the group's fill with its members'
    # hooks across the kinked glues, the rebuilt schedules, and the gather and reset after
    # it, on `SevenPatchBall(1, 3, (4, 2))`, whose shells' radial cells (`1/8` over a face's
    # centre) keep their ghosts out of the cube's inner `2³` roots, so that those refine
    # (on `SevenPatchBall(1, 4, (4, 1))` TreeAMR drops their flags). Rung P3's claim then
    # holds on two levels: the refined blocks, whose stencils reach no glue, have the
    # refined brick's state and `du` bit for bit; every state is unified and `∇·𝔅` is
    # rounding. `cube_brick.jl`'s case and comparison.
    ball = SevenPatchBall(1.0, 3.0, (4, 2))
    case = cb_case()
    lc = MHDCase(case; layout=ball)
    fb = Forest{Float64}(case.roots; N=CB_N, periodic=case.periodic, extents=case.extents)
    pb = MHDProblem(mhd_fields(Float64, fb), case; limiter=:ppm)
    pl = MHDProblem(mhd_fields(Float64, layout_forest(Float64, ball; N=CB_N); layout=ball),
                    lc; limiter=:ppm)
    inner(p) = begin
        o, h = Array(p.origins), Array(p.spacings)
        pa = p.patches === nothing ? fill(1, length(o)) : Array(p.patches)
        [pa[b] == 1 && all(d -> abs(BL.point_x(o[b], h[b], (4, 4, 4), Val((0, 0, 0)))[d]) <
                               1 / 2, 1:3) ? Refine : Keep for b in eachindex(o)]
    end
    rb = BL.regrid_state!(pb, exact_state(pb, case, 0.0), 0.0; flags=inner(pb))
    rl = BL.regrid_state!(pl, exact_state(pl, lc, 0.0), 0.0; flags=inner(pl))
    @test rb.moved && rl.moved
    @test nblocks(rb.p.f.U) == 64 - 8 + 64 && nblocks(rl.p.f.U) == 256 - 8 + 64
    blocks = cb_cube_blocks(rb.p, rl.p)
    @test count(last, blocks) == 64
    @test all(((b, c, inside),) -> !inside || Array(rl.p.spacings)[b] == 1 / 32, blocks)
    s = cb_compare(rb.p, rl.p, rb.u, rl.u, blocks; tol=cb_cpu_tol(rb.p, rb.u))
    dub, dul = similar(rb.u), similar(rl.u)
    BL.mhd_rhs!(dub, rb.u, rb.p, 0.0)
    BL.mhd_rhs!(dul, rl.u, rl.p, 0.0)
    c = cb_compare(rb.p, rl.p, dub, dul, blocks; tol=cb_cpu_rhs_tol(rb.p, rb.u),
                   allow=CB_CPU_ALLOW)
    @info "The refined ball's cube against the refined brick, to rounding: the state after " *
          "the regrid equal in the 64 refined blocks: $(s.claimed) (within $(s.worst)); one " *
          "right-hand side: $(c.claimed) (within $(c.worst); $(c.nbeyond) of $(c.nclaimed) " *
          "numbers beyond), " *
          "$(c.ndiff) numbers differ, the deepest $(c.reach) cells from the cube's faces; " *
          "∇·𝔅 $(max_div_B(rl.p, rl.u, 0.0))"
    @test s.claimed && c.claimed
    @test isunified(rl.u, BL.state_sets(rl.p), BL.state_schedules(rl.p))
    @test isunified(dul, BL.state_sets(rl.p), BL.state_schedules(rl.p))
    @test max_div_B(rl.p, rl.u, 0.0) ≤ 16 * eps()
end

# A case on the blast's ball under Dirichlet hooks at its sphere, its potential zero.
bl_flow_case(fields; model, 𝔅̄=SVector(0.0, 0.0, 0.0)) =
    MHDCase(Float64, Val(3); fields, potential=MCNoPotential(), eos=MC_GAS,
            BL.recovery_options(MC_GAS, 1e-9)..., model, 𝔅̄, periodic=false,
            static_potential=true, extents=ntuple(_ -> (-3.0, 3.0), 3), roots=(1, 1, 1),
            layout=BL_BLAST_BALL)

@tier :gate @testset "A uniform state flowing through the ball's glues is a fixed point" begin
    # Guards every kind of glue of the ball in 3D under a flow that crosses it: the other
    # cases here are centred on the cube, so that nothing flows through a glue between two
    # shells, whose exchange of axes `W`'s field, the fluxes and the electromotive forces
    # carry (`kinked_disk_tests.jl` has the same in 2D). The flow along the background field
    # `(0.3, −0.2, 0.25)`, so that `E = 0`. Measured: the largest tendency 8.6e−15.
    B = SVector(0.3, -0.2, 0.25)
    v = 0.4 * B / sqrt(sum(B .^ 2))
    m = BL.point_metric(Flat(), 0.0, SVector(0.0, 0.0, 0.0))
    s = BL.EntropyEOS.polytropic_entropy(MC_GAS, 1.0)
    case = bl_flow_case(MFUniform(1.0, v, s, BL.ideal_E(m, v, B), B); model=IdealConductor(),
                        𝔅̄=B)
    p = MHDProblem(mhd_fields(Float64, layout_forest(Float64, BL_BLAST_BALL; N=8);
                              layout=BL_BLAST_BALL), case; limiter=:mc)
    u = exact_state(p, case, 0.0)
    du = similar(u)
    BL.mhd_rhs!(du, u, p, 0.0)
    worst = maximum(abs, du)
    @info "The uniform state on the seven-patch ball: the largest tendency $worst"
    @test worst ≤ 1e-13
    @test isunified(du, BL.state_sets(p), BL.state_schedules(p))
end

@tier :full @testset "An entropy wave oblique to every glue between the shells converges at second order" begin
    # Guards the order through the same glues, in L1 and in L∞, where a ghost taken through
    # the wrong permutation of the axes or a face's copies averaged with the wrong sign would
    # leave an error of order one: `k = (π/2, π/3, −π/4)`, carried by `v = (0.3, −0.2, 0.25)`
    # to `t = 1/4`, `:none`, at `N = 8` and 12. Measured: 2.51 in L1, 2.14 in L∞ (2.53 and
    # 2.11 from 12 to 16).
    s₀ = BL.EntropyEOS.polytropic_entropy(MC_GAS, 1.0)
    w = MCPlaneWave(SVector(π / 2, π / 3, -π / 4), SVector(0.3, -0.2, 0.25), 1.0, 1.0, 5 / 3,
                    0.1, 0.0, false, s₀)
    case = bl_flow_case(w; model=Vacuum())
    e = map((8, 12)) do N
        r = evolve!(case, Val(3); N, t_end=1 // 4, chunk=1 // 4, limiter=:none)
        ue = exact_state(r.p, case, r.t)
        D(u) = view(statearray(u, r.p.sets, 1), :, :, :, BL.U_D, :)
        (l1_errors(r.p, r.u, ue).U[BL.U_D], maximum(abs, D(r.u) .- D(ue)))
    end
    rates = log.(e[1] ./ e[2]) ./ log(12 / 8)
    @info "The entropy wave through the ball's glues: rates of √γ D in L1 and L∞ $rates"
    @test all(≥(1.9), rates)
end

# The blast on its ball and on the brick to `t = 1`, MC, with every step's `∇·𝔅`, whether
# the state is unified and the least `D`.
bl_blast_run(layout) = computed_once((:bl_blast, layout === nothing)) do
    divs, unified, Dmin = Float64[], Bool[], Float64[]
    function monitor(p, u, t)
        push!(divs, max_div_B(p, u, t))
        push!(unified, isunified(u, BL.state_sets(p), BL.state_schedules(p)))
        push!(Dmin, minimum(view(statearray(u, p.sets, 1), :, :, :, BL.U_D, :)))
    end
    r = evolve!(bl_blast_case(; layout), Val(3); N=8, t_end=1, chunk=1, limiter=:mc,
                after_step=monitor)
    (; r, divs, unified, Dmin)
end

@tier :gate @testset "The spherical blast crosses the cube's faces and the shells' corners as on the brick" begin
    # Guards the scheme through every kind of glue of the ball under a strong, non-linear
    # flow (rung P5): the cube's faces (one shell), its edges (two shells meet the cube)
    # and its corners (three), where an interpolated ghost is extrapolated and the pass
    # beyond a kinked glue floors `W` (AMR-18). The explosion at half its size about the
    # cube's centre to `t = 1` (`helpers/balls.jl`), its dense shell then at `r ≈ 0.8` along
    # the field and `1.07` along the cube's diagonals, its fast front through the shells;
    # against the brick `[−2, 2]³` at the cube's `h = 1/8`. Measured: 79 steps (the brick
    # 60); the dense shell at the brick's radius along every axis, edge and corner
    # direction, its height within 0.9% of the brick's (4.327e−4 against 4.302e−4 along
    # the field, 4.56e−4 against 4.576e−4 along the diagonals); the ball's mirrors kept to
    # 4.0e−15 of a peak, and `y ↔ z` to 1.0e−9 along the axes and 1.1e−8 along the edges;
    # `∇·𝔅` 3.0e−16; no `D` below
    # 8.1e−5 (the brick's 9.7e−5, the ambient 10⁻⁴). The entropy floors are not the
    # brick's: 14048 (80 on the brick), every one in the shells' first layer beside the
    # cube, whose radial cells are twice the cube's (`CODE.md`, "Known risks").
    rl, rb = bl_blast_run(BL_BLAST_BALL), bl_blast_run(nothing)
    @test all(rl.unified) && all(isfinite, rl.r.u)
    @test maximum(rl.divs) ≤ 16 * eps()
    @test minimum(rl.Dmin) ≥ 1 // 2 * minimum(rb.Dmin)
    for dirs in (BL_AXES, BL_EDGES, BL_CORNERS)
        pl = [bl_peak(rl.r.p, rl.r.u, d) for d in dirs]
        pb = [bl_peak(rb.r.p, rb.r.u, d) for d in dirs]
        @info "The blast's dense shell along $(length(dirs)) directions, (r, D) on the ball " *
              "$(map(x -> round.(x; sigdigits=4), pl)), on the brick " *
              "$(map(x -> round.(x; sigdigits=4), pb))"
        @test all(((a, b),) -> a[1] == b[1] && abs(a[2] - b[2]) ≤ 2e-2 * b[2], zip(pl, pb))
        # The ball's mirrors `x → −x`, `y → −y`, `z → −z` to rounding; the exchange `y ↔ z`,
        # a symmetry of the blast in its field along `x` but not of the ball's
        # discretization (a point on `|y| = |z|` goes to one shell, TreeMultiPatch's
        # `ties`), to the truncation's difference between the two shells' copies.
        same(a, b; rtol=1e-12) = a[1] == b[1] && isapprox(a[2], b[2]; rtol)
        if dirs === BL_AXES || dirs === BL_EDGES
            @test same(pl[1], pl[2]) && same(pl[3], pl[4]) && same(pl[5], pl[6])
            @test same(pl[dirs === BL_AXES ? 3 : 1], pl[5]; rtol=1e-6)
        else
            @test all(x -> same(x, pl[1]), pl)
        end
    end
    floors = sum(c -> c.tally.s_floors, rl.r.chunks)
    @info "The blast on the ball: $(rl.r.nsteps) steps (the brick's $(rb.r.nsteps)), " *
          "$(sum(c -> c.tally.resets, rl.r.chunks)) resets, $floors entropy floors (the " *
          "brick's $(sum(c -> c.tally.s_floors, rb.r.chunks))); least D " *
          "$(minimum(rl.Dmin)) (the brick's $(minimum(rb.Dmin))); max ∇·𝔅 $(maximum(rl.divs))"
end

@tier :gate @testset "The Cowling star in the cube is the brick's, its atmosphere at rest in the shells" begin
    # Guards a star on a ball (rung P5): the cube's lattice the brick's `[−16, 16]³` at
    # `h = 1` (`tov_tests.jl`'s), the shells out to `|x| = 40` holding the atmosphere, the
    # sphere's Dirichlet hooks, the reset in the shells. A flow stirred in the shells — a
    # uniform state not a fixed point on their cells, a hook at the sphere that is not the
    # static exterior, ghosts across the glue off the cube's — would move the atmosphere
    # there and, through it, the star. MC to `t = 4M`: measured 40 steps (the brick 28),
    # the central density's change −3.32930% against the brick's −3.32931% (`tov_tests.jl`'s
    # −3.329%), the rest mass changed by exactly the reset's injection (1.4e−15 of it), and
    # every shell cell exactly at rest.
    star = tov_case(Float64; L=16, roots=4)
    lc = MHDCase(star; layout=BL_STAR_BALL)
    r = evolve!(lc, Val(3); N=8, t_end=4, chunk=1, limiter=:mc)
    ρ0 = BL.central_density(r.p, exact_state(r.p, lc, 0.0), 0.0)
    ρ1 = BL.central_density(r.p, r.u, r.t)
    M0 = r.totals0[1]
    ΔM = conserved_totals(r.p, r.u)[1] - M0
    injected = sum(c -> c.tally.injected_D, r.chunks)
    v = bl_speeds(r.p, r.u)
    @info "The Cowling star on the seven-patch ball, h = 1, t = 4M: ρ_c " *
          "$(round((ρ1 - ρ0) / ρ0; sigdigits=6)) (the brick −0.0332931); rest mass " *
          "change $ΔM, injected $injected; the largest speed in the shells $(v.shells), " *
          "in the cube $(v.cube); $(r.nsteps) steps"
    # The brick `[−16, 16]³` of `4³` roots at `h = 1`, measured: −0.033293093.
    @test abs((ρ1 - ρ0) / ρ0 - (-0.033293093)) < 1e-6
    @test abs(ΔM - injected) < 1e-14 * M0
    @test v.shells == 0
    @test isunified(r.u, BL.state_sets(r.p), BL.state_schedules(r.p))
end

# The magnetized star on the stars' ball at `N`, MC, to `t = 2M`, and its field's drift
# from the initial profile inside the star, between it and the cube's faces, and in radial
# bins of the shells.
bl_star_run(N) = computed_once((:bl_magnetized, N)) do
    lc = MHDCase(bl_magnetized_star(); layout=BL_STAR_BALL)
    r = evolve!(lc, Val(3); N, t_end=2, chunk=2, limiter=:mc)
    u0 = exact_state(r.p, lc, 0.0)
    prof0, prof = cell_profile(r.p, u0, 0.0), cell_profile(r.p, r.u, r.t)
    R̄ = lc.fields.w.star.metric.R̄
    bins = (16.0, 22.0, 28.0, 34.0, 40.0)
    shells = [field_drift(prof, prof0; radius=bins[i], outer=bins[i + 1]).outside
              for i in 1:(length(bins) - 1)]
    (; r, R̄, prof, prof0, shells, fd=field_diagnostics(prof; radius=R̄),
     inside=field_drift(prof, prof0; radius=R̄).inside,
     between=field_drift(prof, prof0; radius=R̄, outer=16).outside,
     divB=max_div_B(r.p, r.u, r.t))
end

@tier :gate @testset "The magnetized star's dipole reaches into the shells and stays, the star as on the brick" begin
    # Guards the fields on a ball (rung P5): `A` through the kinked glues as AMR-16's
    # group, the face fluxes and EMFs unified across them, the shells' mapped curl, the
    # electrovacuum outside the star, and the potentials' hook at the curved sphere. That
    # hook wrote the Cartesian `A_j` at a ghost or wall edge where the evolved `A_j` is the
    # circulation along the edge's chord, until this testset found it: the dipole in the
    # last two radial cells drifted 33% by `t = 2M` at `N = 8` and 69% at 16 (step 29;
    # `MappedBoundary`). `h = 1` in the cube; the star and the field inside it as on the
    # brick `[−16, 16]³` at `h = 1`. Measured: `∇·𝔅` 9.7e−17; the drift inside 1.68378e−2
    # (the brick 1.68382e−2); between the surface and the cube's faces 1.08e−2 (1.07e−2);
    # in the shells 0.3% down to 0.07% at the sphere, converging (the full tier's testset);
    # `E·B` inside 6.8e−5 and `|E|/|B|` 8.2e−3, the brick's 9.3e−5 and 1.1e−2 times the
    # ratio of the steps, 19 to 14 (both are the tableau's `O(Δt)` offset of `𝔈`,
    # `magnetized_tov_tests.jl`); no recovery repaired inside.
    run = bl_star_run(8)
    fd = run.fd
    @info "The magnetized star on the seven-patch ball, h = 1, t = 2M: ∇·𝔅 $(run.divB); " *
          "drift inside $(run.inside), between the surface and the cube's faces " *
          "$(run.between), in the shells (16, 22, 28, 34, 40) $(round.(run.shells; sigdigits=3)); " *
          "E·B inside $(fd.EB_in), |E|/|B| $(fd.E_in); $(run.r.nsteps) steps"
    @test run.divB ≤ 1e-14
    @test isapprox(run.inside, 1.68382e-2; rtol=1e-4)
    @test isapprox(run.between, 1.0745e-2; rtol=2e-2)
    @test all(≤(4e-3), run.shells)
    # The tableau's offset scales with `Δt`: the brick's at `h = 1` times 14/19.
    @test isapprox(fd.EB_in, 9.2737e-5 * 14 / run.r.nsteps; rtol=2e-2)
    @test fd.trigger_in == 0 && fd.repaired_in == 0
    @test isunified(run.r.u, BL.state_sets(run.r.p), BL.state_schedules(run.r.p))
end

@tier :full @testset "The dipole's drift in the shells converges, to the sphere" begin
    # Guards the same at two resolutions: the shells' drift is the scheme's truncation
    # error, not a boundary's or a glue's, so it falls at about second order everywhere,
    # the outermost cells under the sphere included (where the hook's Cartesian `A_j` gave
    # 33% at `N = 8` and 69% at 16). Measured, `N = 8` to 16 (the cube's `h = 1` to 1/2):
    # the four bins of the shells 3.0e−3, 2.0e−3, 9.3e−4, 6.7e−4 to 9.0e−4, 4.5e−4,
    # 1.9e−4, 1.3e−4, rates 1.72, 2.14, 2.27, 2.34; inside 1.68e−2 to 4.17e−3.
    a, b = bl_star_run(8), bl_star_run(16)
    rates = log2.(a.shells ./ b.shells)
    @info "The dipole's drift in the shells (16, 22, 28, 34, 40), N = 8 → 16: " *
          "$(round.(a.shells; sigdigits=3)) → $(round.(b.shells; sigdigits=3)), rates " *
          "$(round.(rates; digits=2)); inside $(a.inside) → $(b.inside)"
    @test all(≥(1.5), rates)
    @test b.divB ≤ 1e-14
end

@tier :full @testset "A gauge pulse through a corner of the ball's cube stays bounded without dissipation" begin
    # Guards the gauge where the cube and three shells meet ("Known risks" in `CODE.md`, the
    # gauge at a patch corner; rung P4 measured the disk's corners of three patches): `A`
    # and `Φ̃` carry a wave at the speed of light with no dissipation of their own, and a
    # wave equation across kinked glues can grow at a corner (TreeAMR's prototype did,
    # until Kreiss–Oliger dissipation). `helpers/balls.jl`'s pulse (`w = 3/10`) at the
    # cube's corner `(1, 1, 1)`, `ξ = 0`, `A = 0` and no field, reflected at the sphere
    # `|x| = 3` by its static hooks, on `N = 8` to `t = 12`, about five crossings of the
    # ball's radius: the gauge's amplitudes stay bounded, and `A` stays a gradient but for
    # what the glues' mean of a point's copies leaves, `h ∇·𝔅` at rounding. Measured:
    # 948 steps, `max|Φ̃|` and `max|A|` between 0.05 and 0.30 after the first crossing
    # (from 1), `h ∇·𝔅` 3.9e−16 and `max|𝔅|` 1.9e−8 of `max|A|/h` (on the brick
    # `[−2, 2]³` to `t = 3` its walls leave 1.3e−5).
    case = bl_gauge_pulse_case()
    Φmax, Amax, Bmax, divs = Float64[], Float64[], Float64[], Float64[]
    function monitor(p, u, t)
        push!(Φmax, maximum(abs, statearray(u, p.sets, BL.SEG_Φ)))
        push!(Amax, maximum(j -> maximum(abs, statearray(u, p.sets, BL.SEG_A + j - 1)), 1:3))
        push!(divs, max_div_B(p, u, t))           # relative to `max|𝔅|`, which it computes
        push!(Bmax, bl_max_field(p))
    end
    r = evolve!(case, Val(3); N=8, t_end=12, chunk=1, limiter=:mc, ξ=0, after_step=monitor)
    late = (length(Φmax) ÷ 10):length(Φmax)
    leak = maximum(Bmax) / (maximum(Amax) * 8)
    @info "The gauge pulse through a corner of the seven-patch ball's cube, ξ = 0: " *
          "$(r.nsteps) steps; after the first crossing max|Φ̃| $(extrema(Φmax[late])), " *
          "max|A| $(extrema(Amax[late])); max h∇·𝔅 $(maximum(divs .* Bmax)), max|𝔅| " *
          "$leak of max|A|/h"
    @test maximum(Φmax[late]) ≤ 1 / 2 && maximum(Amax[late]) ≤ 1 / 2
    @test maximum(divs .* Bmax) ≤ 16 * eps()
    @test leak ≤ 1e-6
    @test all(isfinite, r.u)
end
