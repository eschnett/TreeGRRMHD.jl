# Step 11: this package's side of the coupling contract's matter direction (GH-3) — the
# stress-energy averaged from the cells to the producer's owned vertices as `(ρ, S_i, S_ij)`
# (`src/adm_matter.jl`; "Matter to the vertices" in `CODE.md`) — and the `flags` verb the
# coupled script's regrid calls. Tested without TreeGH: the adapter is bound to a vertex set
# of this package's own making on the matter's forest, as TreeGH's right-hand side binds it
# to its own. Uses `helpers/tov_star.jl`'s `tv_case()`.

const AM = TreeGRRMHD

# The Cowling star on `[−16, 16]³`, two roots, no boxes, `N` cells a block, prepared at its
# initial state on its own metric.
function am_star(N)
    forest = Forest{Float64}(tv_case().roots; N=N, periodic=tv_case().periodic,
                             extents=tv_case().extents)
    p = MHDProblem(mhd_fields(Float64, forest), tv_case(); limiter=:ppm)
    u = statevector(evolved_sets(p))
    AM.initial_state!(u, p, tv_case(), 0.0)
    AM.prepare!(p, u, 0.0)
    return forest, p, u
end

# The star's exact `(ρ, S_i, S_ij)` at `x`: at rest with no field, `ρ = e = ρ₀ + p/(Γ − 1)`,
# `S_i = 0`, `S_ij = p γ_ij`, on the polytrope (the atmosphere on the same isentrope). The
# star `c` is passed in, so that the per-vertex work is compiled for its type
# (`tv_case()` is untyped).
function am_exact(c, x)
    w = c.fields.w
    eq = w.metric.eq
    ρ₀ = max(tov_density(w.metric, sum(abs2, x)), w.ρ_atm)
    p = eq.K * ρ₀^eq.Γ
    γ = point_metric(c.provider, 0.0, x).γ
    return ρ₀ + p / (eq.Γ - 1), p * γ
end

# The largest errors of the adapter at the owned vertices with `r ≤ r_in` (inside the
# star, away from its surface) and `r ≥ r_out` (the atmosphere), scaled by the central
# `e_c` and `p_c`; and the adapter bound once.
function am_errors(N; r_in=4.0, r_out=11.0)
    forest, p, _ = am_star(N)
    U = FieldSet{Float64}(forest, 1; G=0, centering=vertexcentered(3))
    at = ADMMatter(p)(U)
    origins, spacings = block_origins(forest, Float64), block_spacings(forest, Float64)
    c = tv_case()
    e_c, p_c = am_exact(c, SVector(0.0, 0.0, 0.0))
    p_c = p_c[1, 1]
    errs = Dict(:ρ_in => 0.0, :Sij_in => 0.0, :S => 0.0, :ρ_out => 0.0, :sym => 0.0,
                :neg => 0.0)
    for b in 1:nblocks(U), k in 1:forest.N, j in 1:forest.N, i in 1:forest.N
        n = (i, j, k)
        x = AM.point_x(origins[b], spacings[b], n, Val((1, 1, 1)))
        r = sqrt(sum(abs2, x))
        v = at(n, b)
        e, Sij = am_exact(c, x)
        errs[:S] = max(errs[:S], maximum(abs, v.S) / e_c)
        errs[:sym] = max(errs[:sym], maximum(abs, v.Sij - v.Sij'))
        errs[:neg] = min(errs[:neg], v.ρ)
        if r ≤ r_in
            errs[:ρ_in] = max(errs[:ρ_in], abs(v.ρ - e) / e_c)
            errs[:Sij_in] = max(errs[:Sij_in], maximum(abs, v.Sij - Sij) / p_c)
        elseif r ≥ r_out
            errs[:ρ_out] = max(errs[:ρ_out], abs(v.ρ - e) / e_c)
        end
    end
    return errs, at, U, p, forest
end

@testset "The matter adapter converges at second order to the star's (ρ, S_i, S_ij)" begin
    # Guards `ADMMatter` (`src/adm_matter.jl`): a cell stencil off by one (the vertex `n` is
    # the low corner of cell `n`), a missing lowering of `S^ij` or a lowering with the wrong
    # metric, a weight other than 1/8, or `𝓔` confused with `D` or `τ` would leave an O(1)
    # error or cost the order. On the Cowling star at rest (`ρ = e`, `S_i = 0`,
    # `S_ij = p γ_ij` exactly) at `h = 2` and `1`, inside the star (`r ≤ 4`, away from the
    # surface at `R̄ = 8.1`, where the density's kink makes any mean first order) and in the
    # atmosphere (`r ≥ 11`).
    e1, _, _, _, _ = am_errors(8)
    e2, at, U, p, forest = am_errors(16)
    rate(k) = log2(e1[k] / e2[k])
    @info "ADMMatter on the Cowling star: errors at h = 1 ρ $(tv3(e2[:ρ_in])), " *
          "S_ij $(tv3(e2[:Sij_in])) (rates $(round(rate(:ρ_in); digits=2)), " *
          "$(round(rate(:Sij_in); digits=2))); |S_i| $(tv3(e2[:S])), atmosphere " *
          "$(tv3(e2[:ρ_out])), asymmetry $(e2[:sym])"
    @test 1.7 < rate(:ρ_in) < 2.6
    @test 1.7 < rate(:Sij_in) < 2.6
    # Measured 2026-11-10: 4.74e−2 and 8.85e−2 of `e_c` and `p_c` at `h = 1` (rates 1.82,
    # 1.74): the mean of eight cell values, each a cell average, on a star four cells
    # across its radius at `h = 2`.
    @test e2[:ρ_in] < 6e-2 && e2[:Sij_in] < 1.1e-1
    # At rest with no field: `S_i` from the recovery's velocity alone.
    @test e2[:S] < 1e-12
    @test e2[:ρ_out] < 1e-9
    # A convex mean of nonnegative energies, and symmetric to the bit.
    @test e2[:neg] ≥ 0 && e2[:sym] == 0
end

# The stored adapter's errors as `am_errors` takes them, inside the star (`r ≤ 4`), its
# least `ρ`, and the radius of the innermost vertex where order 4 fell back to the mean.
function am_stored_errors(N; r_in=4.0)
    forest, p, _ = am_star(N)
    U = FieldSet{Float64}(forest, 1; G=0, centering=vertexcentered(3))
    a2 = ADMMatter(p)(U)
    s2 = ADMMatter(p, adm_matter_set(p); order=2)(U)
    s4 = ADMMatter(p, adm_matter_set(p); order=4)(U)
    origins, spacings = block_origins(forest, Float64), block_spacings(forest, Float64)
    c = tv_case()
    e_c, p_c = am_exact(c, SVector(0.0, 0.0, 0.0))
    p_c = p_c[1, 1]
    r = (; same2=true, ρ_in=0.0, Sij_in=0.0, neg=0.0, r_fallback=Inf, sym=0.0)
    for b in 1:nblocks(U), k in 1:N, j in 1:N, i in 1:N
        n = (i, j, k)
        x = AM.point_x(origins[b], spacings[b], n, Val((1, 1, 1)))
        rx = sqrt(sum(abs2, x))
        v2, w2, w4 = a2(n, b), s2(n, b), s4(n, b)
        e, Sij = am_exact(c, x)
        r = merge(r, (; same2=r.same2 && v2 == w2, neg=min(r.neg, w4.ρ),
                      sym=max(r.sym, maximum(abs, w4.Sij - w4.Sij'))))
        # Order 4 falls back to the mean exactly: equal to the bit, away from the
        # atmosphere's constant state, means the fallback.
        w4 == w2 && e > 1.01 * c.fields.w.ρ_atm &&
            (r = merge(r, (; r_fallback=min(r.r_fallback, rx))))
        if rx ≤ r_in
            r = merge(r, (; ρ_in=max(r.ρ_in, abs(w4.ρ - e) / e_c),
                          Sij_in=max(r.Sij_in, maximum(abs, w4.Sij - Sij) / p_c)))
        end
    end
    return r
end

@testset "The stored matter adapter is the mean at order 2 and converges at fourth order" begin
    # Guards the stored form (`src/adm_matter.jl`): at order 2 it must be the per-call
    # mean to the bit (the same cells, the same sums); at order 4 a weight from the
    # point-to-point stencil where the average-to-point one belongs, a missing
    # densitization by `√γ`, a stencil off by one, or a fallback that fires inside the
    # star would cost the order or leave an O(h²) error, and a fallback that never fires
    # would let `ρ` go negative beyond the surface. On the Cowling star at rest at
    # `h = 2` and `1`, inside the star (`r ≤ 4`).
    e1 = am_stored_errors(8)
    e2 = am_stored_errors(16)
    rate(k) = log2(e1[k] / e2[k])
    @info "ADMMatter stored, order 4, on the Cowling star: errors at h = 1 ρ " *
          "$(tv3(e2.ρ_in)), S_ij $(tv3(e2.Sij_in)) (rates $(round(rate(:ρ_in); digits=2)), " *
          "$(round(rate(:Sij_in); digits=2))); innermost fallback at r = " *
          "$(tv3(e2.r_fallback))"
    @test e1.same2 && e2.same2
    @test 3.2 < rate(:ρ_in) < 4.6
    @test 3.2 < rate(:Sij_in) < 4.6
    # Measured 2026-11-12: 4.72e−3 and 1.05e−2 of `e_c` and `p_c` at `h = 1` (rates 3.46,
    # 3.57), against the mean's 4.74e−2 and 8.85e−2; at `h = 0.5`, 3.27e−4 and 1.95e−4.
    @test e2.ρ_in < 6e-3 && e2.Sij_in < 1.3e-2
    # Nonnegative and symmetric; the fallback only near the surface at `R̄ = 8.1`.
    @test e1.neg ≥ 0 && e2.neg ≥ 0 && e2.sym == 0
    @test e2.r_fallback > 6
end

# On a ball (step 30): the stored adapter's largest errors in `ρ` at the owned vertices with
# `r ≤ r_in`, by patch kind and by whether its `4³` cells lie inside the vertex's own patch
# (`_in`: two coarse cells from every patch face at both resolutions, `coarse` the coarse
# run's `N`) or read the ghosts across a glue. With them, over every owned vertex, the
# surface's among them: the least `ρ` of either order, and at how many of the shells' order 4
# fell back to the mean outside the atmosphere's constant state.
function am_ball_errors(layout, N; coarse, r_in, r_far=0.0)
    case = MHDCase(tv_case(); layout)
    forest = layout_forest(Float64, layout; N)
    p = MHDProblem(mhd_fields(Float64, forest; layout), case; limiter=:ppm)
    u = statevector(evolved_sets(p))
    AM.initial_state!(u, p, case, 0.0)
    AM.prepare!(p, u, 0.0)
    U = FieldSet{Float64}(forest, 1; G=0, centering=vertexcentered(3))
    ats = (ADMMatter(p, adm_matter_set(p); order=2)(U),
           ADMMatter(p, adm_matter_set(p); order=4)(U))
    o, h, pa = Array(p.origins), Array(p.spacings), Array(p.patches)
    e_c, _ = am_exact(case, SVector(0.0, 0.0, 0.0))
    C = Val((1, 1, 1))
    lo, hi = Dict{Int,SVector{3,Float64}}(), Dict{Int,SVector{3,Float64}}()
    for b in 1:nblocks(U)
        a = SVector(AM.point_x(o[b], h[b], (1, 1, 1), C))
        z = SVector(AM.point_x(o[b], h[b], (N + 1, N + 1, N + 1), C))
        lo[pa[b]] = min.(get(lo, pa[b], a), a)
        hi[pa[b]] = max.(get(hi, pa[b], z), z)
    end
    err = Dict{Tuple{Symbol,Int},Float64}()
    least, fallbacks = Inf, 0
    for b in 1:nblocks(U), k in 1:(N + 1), j in 1:(N + 1), i in 1:(N + 1)
        n = (i, j, k)
        x = SVector{3}(AM.point_position(p.geometry, pa, o[b], h[b], n, C, b)...)
        r = sqrt(sum(abs2, x))
        if r ≤ r_far
            ρ2, ρ4 = ats[1](n, b).ρ, ats[2](n, b).ρ
            least = min(least, ρ2, ρ4)
            fallbacks += pa[b] != 1 && ρ2 == ρ4 && ρ2 > 1.01 * case.fields.w.ρ_atm
        end
        r ≤ r_in || continue
        ζ = SVector(AM.point_x(o[b], h[b], n, C))
        m = 2 * h[b] * (N ÷ coarse) - 1e-12
        inside = all(ζ - lo[pa[b]] .≥ m) && all(hi[pa[b]] - ζ .≥ m)
        kind = Symbol(pa[b] == 1 ? "cube" : "shell", inside ? "_in" : "")
        e, _ = am_exact(case, x)
        for (order, at) in zip((2, 4), ats)
            err[(kind, order)] = max(get(err, (kind, order), 0.0), abs(at(n, b).ρ - e) / e_c)
        end
    end
    return (; err, least, fallbacks)
end

@testset "On a ball the stored matter adapter is fourth order on every patch, away from its glues" begin
    # Guards the fourth order's weights on a curved patch (step 30): weighting the cells by
    # `√γ` alone, or by the trilinear cell's volume where the initial state averages a
    # curved cell by the Gauss mean of `|𝒥|`, or the point values by that volume rather
    # than by `|𝒥|` at the centres, each cost the order in the shells (measured: about 2
    # with either volume). On the Cowling star on the small-cube ball, the shells holding
    # it from `r = 2` out, at `N = 8` and `16`, inside `r ≤ 5.5`, away from its surface at
    # `R̄ = 8.1`. Beside a glue the matter's ghosts are width 2's ("Across a glue" in
    # `CODE.md`), which the adapter's `4³` cells read there, so it is second order.
    # The surface itself lies in the shells and crosses their glues: out to `r = 10` the mean
    # and the fourth order with its fallback leave no vertex a negative `ρ` (at `N = 8`).
    coarse = am_ball_errors(BL_SMALL_CUBE_BALL, 8; coarse=8, r_in=5.5, r_far=10.0)
    @test coarse.least ≥ 0 && coarse.fallbacks > 0
    e1 = coarse.err
    e2 = am_ball_errors(BL_SMALL_CUBE_BALL, 16; coarse=8, r_in=5.5).err
    rate(k) = log2(e1[k] / e2[k])
    @info "ADMMatter stored on the small-cube ball: errors in ρ at N = 16 " *
          join(("$(k[1])/$(k[2]) $(tv3(v)) (rate $(round(rate(k); digits=2)))"
                for (k, v) in sort(collect(e2))), ", ")
    # Measured 2026-12-19: order 4 at 3.99 in the cube and 3.95 in the shells away from the
    # glues (1.3e−6 and 3.3e−5 of `e_c` at `N = 16`); order 2 at 2.0; beside a glue 2.1
    # and 1.6.
    @test 3.6 < rate((:cube_in, 4)) < 4.4 && 3.6 < rate((:shell_in, 4)) < 4.4
    @test e2[(:cube_in, 4)] < 3e-6 && e2[(:shell_in, 4)] < 5e-5
    @test 1.8 < rate((:shell_in, 2)) < 2.3
    @test rate((:shell, 4)) > 1.4 && rate((:cube, 4)) > 1.8
end

# A stand-in for a device adaptor: an array becomes its pointer, an `isbits` value.
struct AMPointer end
AM.Adapt.adapt_storage(::AMPointer, a::Array) = pointer(a)

@testset "The bound matter adapter is isbits, allocation-free, and refuses another mesh" begin
    # Guards the contract's form (GH-3): TreeGH calls the bound adapter inside its kernel,
    # once per SIMD lane on the CPU, so it must be `isbits` and must not allocate; a binding
    # to another forest or to a set that is not vertex-centered would read the wrong points
    # and must throw, saying why.
    _, at, U, p, forest = am_errors(8)
    # `isbits` once adapted: every field but the cell array is, and Adapt reaches that.
    @test isbits(AM.Adapt.adapt(AMPointer(), at))
    f(at) = at((3, 4, 5), 2)
    f(at)
    @test (@allocated f(at)) == 0
    @test f(at).Sij isa SMatrix{3,3,Float64,9} && f(at).S isa SVector{3,Float64}
    @test f(at).ρ isa Float64
    other = Forest{Float64}(tv_case().roots; N=8, periodic=tv_case().periodic,
                            extents=tv_case().extents)
    @test_throws ArgumentError ADMMatter(p)(FieldSet{Float64}(other, 1; G=0,
                                                              centering=vertexcentered(3)))
    @test_throws ArgumentError ADMMatter(p)(FieldSet{Float64}(forest, 1; G=0,
                                                              centering=cellcentered(3)))
    # The stored form, at order 4: the same contract, and its own set checked.
    s4 = ADMMatter(p, adm_matter_set(p); order=4)(U)
    @test isbits(AM.Adapt.adapt(AMPointer(), s4))
    f(s4)
    @test (@allocated f(s4)) == 0
    @test f(s4).Sij isa SMatrix{3,3,Float64,9} && f(s4).ρ isa Float64
    @test_throws ArgumentError ADMMatter(p, adm_matter_set(p); order=3)
    @test_throws ArgumentError ADMMatter(p, FieldSet{Float64}(forest, 11; G=1,
                                                              centering=cellcentered(3));
                                         order=4)
    @test_throws ArgumentError ADMMatter(p, adm_matter_set(p); order=4)(
        FieldSet{Float64}(other, 1; G=0, centering=vertexcentered(3)))
end

@testset "The flags verb is evolve!'s indicator on a prepared state" begin
    # Guards `flags` (`src/refinement.jl`), which the coupled script's regrid calls with the
    # producer's metric: it must fill `P` at the state it is given before the indicator
    # reads it, as `evolve!` did inline, so that a script's flags are `evolve!`'s.
    forest, p, u = am_star(8)
    kw = (; refine_tol=0.05, coarsen_tol=0.01, maxlevel=1)
    fl = AM.flags(p, u, 0.0; kw...)
    AM.prepare!(p, u, 0.0; metric=tv_case().provider)
    @test isequal(fl, mhd_flags(p; kw...))
    @test any(f -> f isa Tuple && first(f) == Refine, fl)
end
