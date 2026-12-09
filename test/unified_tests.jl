# Every state is unified ("Every state is unified" in `CODE.md`): TreeAMR's rule (Erik,
# 2026-12-01), that every copy of a shared point of a stored state holds the value the fill
# would give it. `rhs!` writes the prescribed walls' `du` as the hook's rate and unifies
# `du`; every other writer unifies what it wrote. Each testset steps an integrator by hand
# and checks after every step, against the right-hand side as it was before the rule (the
# tendencies alone) as the negative control. Uses `helpers/refinement_meshes.jl`'s `RF` and
# `prerequisite_tests.jl`'s `IRK`.

# Per evolved set, `unified_deviation` of `u` relative to the set's largest magnitude.
function uf_deviations(p, u)
    return map(eachindex(p.sets)) do i
        v = stateview(u, p.sets, i)
        m = maximum(abs, v)
        d = unified_deviation(v, p.sets[i], p.schedules[i])
        m == 0 ? d : d / m
    end
end

# Per potential, the largest `|u − u′|` relative to the set's largest magnitude, `u′` the
# state as the fill with the hooks makes it (`gather_state!`): at a prescribed wall the
# distance from the hook's value, elsewhere `unify!`'s.
function uf_hook_gaps(p, u, t)
    scatter!(p.sets, u)
    v = RF.gather_state!(similar(u), p, t)
    return map(RF.SEG_A:RF.SEG_Φ) do i
        a, b = stateview(u, p.sets, i), stateview(v, p.sets, i)
        m = maximum(abs, a)
        m == 0 ? maximum(abs, b) : maximum(abs, a .- b) / m
    end
end

# The explicit right-hand side as it was before the rule: the tendencies, with neither the
# walls' rates nor `unify!(du)`.
uf_raw_rhs!(du, u, p, t) = (RF.prepare!(p, u, t); RF.face_fluxes!(p, t); RF.edge_emfs!(p, t);
                            RF.tendencies!(du, p, t); nothing)

# `case` on `N = 8` blocks, `refine` applied to its roots, from its exact state, `nsteps`
# steps at `cfl = 2/5` under SSP3(4,3,3) with `mhd_rhs!` (or `uf_raw_rhs!` for the control):
# per step the deviations and the gaps, and the problem and state at the end.
function uf_run(case, ::Val{D}; refine, nsteps, raw=false) where {D}
    forest = Forest{Float64}(case.roots; N=8, periodic=case.periodic, extents=case.extents)
    refine(forest)
    p = MHDProblem(mhd_fields(Float64, forest; G=3), case; limiter=:minmod)
    u = exact_state(p, case, 0.0)
    dev0 = uf_deviations(p, u)
    dt = 2 / (5 * D * RF.max_rate(p, u, 0.0))
    prob = IRK.IMEXProblem(raw ? uf_raw_rhs! : mhd_rhs!, ohm_solve!, u, (0.0, nsteps * dt), p)
    integ = IRK.init(prob, IRK.IMEXSSP3433(); dt=dt, stage_limiter=reset_atmosphere!,
                     step_limiter=reset_step!, partition=:even)
    devs, gaps = Vector{Float64}[], Vector{Float64}[]
    while integ.nstep < integ.nsteps
        with_step_cache(() -> IRK.step!(integ), p)
        push!(devs, uf_deviations(p, integ.u))
        push!(gaps, uf_hook_gaps(p, integ.u, integ.t))
    end
    worst(v) = reduce((a, b) -> max.(a, b), v)
    return (; p, u=integ.u, t=integ.t, dev0, devs, gaps, dev=worst(devs), gap=worst(gaps))
end

# The roots whose low corner's `x` is below `x₀` refined once.
uf_refine_left(x₀) = forest -> (refine!(forest, [k for k in forest.leaves
                                                  if block_origin(forest, k)[1] < x₀]);
                                balance!(forest); forest)

@testset "Every state is unified after every step: the gauge pulse across coarse-fine faces" begin
    # Guards `rhs!`'s `unify!(du)` and `case_state!`'s unify. The gauge pulse moves `Φ̃`
    # and the in-plane `A_x`, `A_y` across the coarse-fine faces of its periodic box with the
    # left half refined; the integrator moves each copy of a shared point with its own
    # block's `du`. Claim, over ten steps: the initial data and every step's state are
    # unified, exactly for every set but `A_y`, whose coarse copy on an `x`-normal
    # coarse-fine face is the mean of two fine edges and rounds apart (TreeAMR measured
    # 0.4–0.7 ulp over 40 RK4 steps), within 4 ulp of its scale. Without the rule the
    # copies of `Φ̃` part by a coarse grid's truncation error, more than a tenth of `Φ̃`'s
    # scale.
    case = gauge_pulse_case(Float64)
    r = uf_run(case, Val(2); refine=uf_refine_left(-0.1), nsteps=10)
    c = uf_run(case, Val(2); refine=uf_refine_left(-0.1), nsteps=10, raw=true)
    @info "Unified, the refined gauge pulse over 10 steps: the largest deviation per set " *
          "(U, A₁, A₂, A₃, Φ̃) $(r.dev) of its scale; without the rule $(c.dev)"
    @test maxlevel(r.p.f.U.forest) == 1
    @test all(==(0), r.dev0)
    @test r.dev[RF.SEG_U] == 0 && r.dev[RF.SEG_A] == 0 && r.dev[RF.SEG_A + 2] == 0 &&
          r.dev[RF.SEG_Φ] == 0
    @test r.dev[RF.SEG_A + 1] ≤ 4 * eps()
    @test c.dev[RF.SEG_Φ] ≥ 0.1
end

@tier :gate @testset "A potential's prescribed wall follows its hook" begin
    # Guards `wall_rates!`: TreeAMR leaves `du` at a prescribed wall to the application,
    # and the relative hook's rate is `du(x_r) + ∂ₜ[f(x_w) − f(x_r)]`. The current sheet on
    # `[−0.3, 0.3]`, extruded to 2D and its left half refined, has its walls inside the
    # diffusing profile, where the case's difference depends on `t`. Claim, over twenty
    # steps: every state is unified exactly, and its walls are the hook's to 10⁻¹¹ of
    # `A_z`'s scale (a centred difference in `t`, and the integrator's error in time).
    # Without the rates the walls follow the scheme's own `du` and leave the hook by the
    # truncation error, above 10⁻⁶.
    case = extruded_case(current_sheet_case(Float64; roots=4, L=3 // 10), Val(2); N=8, roots=2)
    r = uf_run(case, Val(2); refine=uf_refine_left(-0.2), nsteps=20)
    c = uf_run(case, Val(2); refine=uf_refine_left(-0.2), nsteps=20, raw=true)
    @info "Prescribed walls, the narrow current sheet over 20 steps: the largest distance " *
          "of the state from the fill (A₁, A₂, A₃, Φ̃) $(r.gap) of each scale; without the " *
          "walls' rates $(c.gap); the largest deviation from unified $(r.dev)"
    @test maxlevel(r.p.f.U.forest) == 1
    @test all(==(0), r.dev0) && all(==(0), r.dev)
    @test r.gap[3] ≤ 1e-11
    @test c.gap[3] ≥ 1e-6
end

@tier :gate @testset "A regrid's state is unified, with the hooks' walls" begin
    # Guards `regrid_state!`'s `gather_state!`: TreeAMR's transfer leaves a coarse copy and
    # a refined block's new wall points as its operators made them, and a `unify!` runs no
    # hook, so the state is gathered through a fill with the hooks. Claim, on the narrow
    # current sheet after twenty steps, a regrid that refines the right wall's roots: the
    # state is unified exactly and is the fill's, bit for bit.
    case = extruded_case(current_sheet_case(Float64; roots=4, L=3 // 10), Val(2); N=8, roots=2)
    r = uf_run(case, Val(2); refine=uf_refine_left(-0.2), nsteps=20)
    p = r.p
    flags = [block_origin(p.f.U.forest, blockkey(p.f.U, b))[1] > 0.1 ? Refine : Keep
             for b in 1:nblocks(p.f.U)]
    new = regrid_state!(p, r.u, r.t; flags=flags)
    @test new.moved && maxlevel(new.p.f.U.forest) == 1
    @test all(==(0), uf_deviations(new.p, new.u))
    @test all(==(0), uf_hook_gaps(new.p, new.u, r.t))
end
