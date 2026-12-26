# Step 31, rung P7 of "Every patch: the ladder" in `CODE.md`: the neutrinos on a forest of
# patches with kinked glues — the five-patch disk in 2D (the quick tier's) and the
# seven-patch ball. The optical depth with its surface beside and across the glues; M0's
# fluxes through the faces' covectors over the cells' volumes, conserved with what leaves
# through the sphere (`neutrino_outflow`); its steady state and its luminosities in the cube,
# across the glues, in the shells and through the sphere; a front through a corner of the
# cube. `GrayRates` in flat space throughout. Uses `helpers/m0_ball.jl`, `balls.jl` and
# `five_patch_disk.jl`.

using TreeMultiPatch: PolarAnnulus, SevenPatchBall, layout_forest
using StaticArrays: SVector

const NB = TreeGRRMHD
const NB_DISK = FivePatchDisk(1.0, 2.5, (2, 1))
const NB_BALL = SevenPatchBall(1.0, 3.0, (2, 1))
# M0's ball: the cube `[−0.4, 0.4]³`, `h = 0.05` at `N = 8`, inside shells out to 1.
const NB_M0_BALL = SevenPatchBall(0.4, 1.0, (2, 1))

# The physical position of the local cell `n` of block `b` of anything that carries the
# geometry (a problem, an `OpticalDepth`).
nb_position(g, b, n) =
    NB.point_position(g.geometry, Array(g.patches), Array(g.origins)[b], Array(g.spacings)[b],
                      n, Val(map(zero, n)), b)

# The converged optical depth (κ = 1 where `inside(x)`, the number-weighted ν_e) on `layout`
# in flat space: the sweeps, the least number `Nτ` stores, ghosts included, and the extremes
# of `τ − depth(x)` in units of `h`, the longest diagonal of a cell over `√D`, where the
# exact `depth` is over `2h`.
function nb_depth(layout, inside, depth; N=8, D=3)
    f = layout_forest(Float64, layout; N)
    od = OpticalDepth(Float64, f; layout)
    P = FieldSet{Float64}(f, NB.NP; G=3, centering=NB.cellcentered(D))
    fill!(P.work, 0)
    cells = CartesianIndices(ntuple(_ -> N, D))
    nb = nleaves(f)
    for b in 1:nb
        for v in (NB.P_GAMMA, NB.P_GAMMA + 3, NB.P_GAMMA + 5, NB.P_SQRTG)
            selectdim(selectdim(P.work, D + 2, b), D + 1, v) .= 1
        end
        for I in cells
            P.work[(Tuple(I) .+ 3)..., NB.P_RHO, b] =
                inside(nb_position(od, b, Tuple(I))) ? 1.0 : 0.0
        end
    end
    opacities!(od, GrayRates{Float64}(; κa=(1.0, 0.5, 0.0), κs=(0.0, 0.0, 2.0),
                                      η=(0.0, 0.0, 0.0), E=(0.0, 0.0, 0.0)), P)
    sweeps = converge!(od, P; maxsweeps=300)
    nrm(x) = sqrt(sum(abs2, x))
    h = maximum(nrm(nb_position(od, b, Tuple(I)) - nb_position(od, b, Tuple(I) .- 1)) / sqrt(D)
                for b in 1:nb for I in cells if all(≥(2), Tuple(I)))
    lo, hi = Inf, -Inf
    for b in 1:nb, I in cells
        q = depth(nb_position(od, b, Tuple(I)))
        q > 2h || continue
        e = (od.Nτ.work[(Tuple(I) .+ 1)..., 1, b] - q) / h
        lo, hi = min(lo, e), max(hi, e)
    end
    return (; sweeps, least=minimum(od.Nτ.work), lo, hi)
end

# The sum of slot `v` of the face sets `Fs` over the outer faces, on the host: what
# `neutrino_outflow` reduces in a kernel, and the matter's likewise.
function nb_outflow(p::MHDProblem{T,D}, Fs, v) where {T,D}
    outer, h, N = Array(p.outer), Array(p.spacings), p.f.U.forest.N
    total = 0.0
    for d in 1:D, b in eachindex(h), I in CartesianIndices(ntuple(e -> e == d ? 1 : N, D))
        w = Fs[d].work
        lo, hi = Tuple(I), ntuple(e -> e == d ? N + 1 : I[e], D)
        outer[b][d][1] && (total -= w[lo..., v, b] * h[b]^(D - 1))
        outer[b][d][2] && (total += w[hi..., v, b] * h[b]^(D - 1))
    end
    return total
end

# `N = f(x, i)` of species `i` at every owned cell of `u`, and `𝓔` a tenth of it.
function nb_neutrinos!(f, p::MHDProblem{T,D}, u) where {T,D}
    uN = statearray(u, p.sets, NB.SEG_NU)
    for b in axes(uN, D + 2), I in CartesianIndices(size(uN)[1:D]), i in 1:3
        q = f(nb_position(p, b, Tuple(I)), i)
        uN[Tuple(I)..., NB.nu_N(i), b] = q
        uN[Tuple(I)..., NB.nu_E(i), b] = q / 10
    end
    return uN
end

nb_problem(case, neutrinos; N=8) =
    MHDProblem(mhd_fields(Float64, layout_forest(Float64, case.layout; N); case.layout),
               case; limiter=:mc, neutrinos)

@tier_each (D == 2 ? :quick : :gate) @testset "τ of a uniform sphere across kinked glues: D=$D" for D in (2, 3)
    # Guards the optical depth on curved patches: the distance between two mapped centres,
    # the ghosts beyond a kinked glue, `τ = 0` at the sphere. Surfaces in the shells, just
    # outside the cube, on the cube's faces, and the medium filling the domain. With ghosts
    # that extrapolate, a surface leaves a negative κ in them that lowers τ at every sweep,
    # without end (measured planning step 31: τ = −14 and −24 after 1500 sweeps; AMR-18).
    layout, Rout = D == 2 ? (NB_DISK, 2.5) : (NB_BALL, 3.0)
    for R in (Rout - 0.5, 1.2, 1.0, 10.0)
        r(x) = sqrt(sum(abs2, x))
        q = nb_depth(layout, x -> r(x) < R, x -> min(R, Rout) - r(x); D)
        @info "Uniform sphere on kinked glues, D = $D, error in κh" R q
        @test q.least ≥ 0
        @test -1 ≤ q.lo && q.hi ≤ 0.5
        @test q.sweeps ≤ 60
    end
end

# An `OpticalDepth` on `layout` at type `T`, and a function that gives it the opacity of a gray
# medium of density `ρ(r)` times `factor(rng)` at each cell, drawn from `seed`, flat space.
function nb_noisy_depth(::Type{T}, layout, D; N=8) where {T}
    f = layout_forest(T, layout; N)
    od = OpticalDepth(T, f; layout)
    P = FieldSet{T}(f, NB.NP; G=3, centering=NB.cellcentered(D))
    fill!(P.work, 0)
    cells = CartesianIndices(ntuple(_ -> N, D))
    r = [sqrt(sum(abs2, nb_position(od, b, Tuple(I)))) for I in cells, b in 1:nleaves(f)]
    for v in (NB.P_GAMMA, NB.P_GAMMA + 3, NB.P_GAMMA + 5, NB.P_SQRTG)
        selectdim(P.work, D + 1, v) .= 1
    end
    gray = GrayRates{T}(; κa=(1, 1 // 2, 0), κs=(0, 0, 2), η=(0, 0, 0), E=(0, 0, 0))
    function medium!(ρ, factor, seed)
        rng = Xoshiro(seed)
        for b in axes(r, D + 1), I in cells
            P.work[(Tuple(I) .+ 3)..., NB.P_RHO, b] = ρ(r[I, b]) * factor(rng)
        end
        NB.reset_depth!(od)
        return opacities!(od, gray, P)
    end
    return od, P, medium!, gray
end

@tier_each (D == 2 ? :quick : :gate) @testset "In an uneven medium across kinked glues τ settles exactly, and no disturbance grows: D=$D, $T" for D in (2, 3), T in (Float32, Float64)
    # Guards the sweep's monotonicity across a kinked glue, `Nτ`'s weights there not negative
    # (`depth_operators`, AMR-18). With the extrapolating ones, as step 31 first built it,
    # smooth and uniform media converged and these did not: 28 of 30 at 10% noise oscillated
    # at `Float64`, and DD2's hot star with neutrinos on a ball never settled at `Float32` on
    # an H200. From zero every medium reaches a fixed point to the last bit (`tol = 0`); and
    # since a run makes one sweep a step from the τ it has, the largest change of τ from
    # sweep to sweep, from a random start, never grows beyond rounding.
    layout = D == 2 ? NB_DISK : SevenPatchBall{T}(NB_BALL)
    od, P, medium!, gray = nb_noisy_depth(T, layout, D)
    # Densities within ±10% and ±90%, spread over four decades, and a star's with noise.
    uniform(r) = one(T)
    star(r) = max(T(1e-7), 1 - (2r)^2)
    noise(a) = rng -> 1 + T(a) * (2 * rand(rng, T) - 1)
    decades(rng) = exp10(-4 * rand(rng, T))
    sweeps = Int[]
    for (ρ, factor) in ((uniform, noise(1 // 10)), (uniform, noise(9 // 10)),
                        (uniform, decades), (star, noise(1 // 10))), seed in 1:3
        medium!(ρ, factor, seed)
        push!(sweeps, converge!(od, P; tol=0, maxsweeps=1000))
        @test minimum(od.Nτ.work) ≥ 0
    end
    # The default tolerance allows for the type's rounding: it asks no more sweeps than the
    # fixed point to the last bit does, and leaves `τ` within a few of them.
    exact = copy(od.Nτ.work)
    NB.reset_depth!(od)
    opacities!(od, gray, P)
    @test converge!(od, P) ≤ last(sweeps)
    @test maximum(abs, od.Nτ.work .- exact) ≤ 64 * eps(T) * maximum(exact)
    medium!(uniform, noise(9 // 10), 4)
    rng = Xoshiro(5)
    owned = view(od.Nτ.work, ntuple(_ -> 2:9, D)..., 1:6, :)
    owned .= 5 .* rand.(Ref(rng), T)
    changes = map(1:60) do _
        before = copy(owned)
        sweep!(od, P)
        maximum(abs, owned .- before)
    end
    growth = maximum(changes[k + 1] - changes[k] for k in 1:59)
    @info "τ in an uneven medium on kinked glues, D = $D, $T" extrema(sweeps) growth
    @test growth ≤ 32 * eps(T) * changes[1]
end

@testset "On the annulus τ is the distance to the nearer circle" begin
    # Guards the sweep's mapped distance where the glue is smooth and copied: κ = 1 on the
    # whole ring, whose two circles are outer faces, both of which the neutrinos escape
    # through. (Until step 31 a curved patch was refused.)
    q = nb_depth(PolarAnnulus(1.0, 2.0, (4, 2)), x -> true,
                 x -> min(hypot(x[1], x[2]) - 1, 2 - hypot(x[1], x[2])); D=2)
    @info "τ on the annulus, error in κh" q
    @test q.least ≥ 0
    @test -0.5 ≤ q.lo && q.hi ≤ 0.5
end

# Gray rates with feedback and an optical depth, as `neutrino_coupling_tests.jl`'s.
nb_feedback(center; η=(1.0, 0.5, 1.0)) =
    M0Leakage(GrayRates{Float64}(; κa=(4.0, 1.0, 0.0), κs=(0.0, 0.0, 0.0), η,
                                 E=(0.01, 0.02, 0.03));
              center, r_core=0.001, feedback=true, optical_depth=true)
const NB_FEEDBACK = nb_feedback((0.0, 0.0, 0.0))

# The largest number flux through a face on a glue between two shells, over the largest
# through any face.
function nb_shell_glue_flux(p::MHDProblem{T,D}) where {T,D}
    forest = p.f.U.forest
    N, pa = forest.N, Array(p.patches)
    glue = top = 0.0
    for d in 1:D, b in eachindex(pa)
        w = view(p.neutrinos.Fν[d].work, ntuple(_ -> :, D)..., 1:2:5, b)
        top = max(top, maximum(abs, w))
        pa[b] == 1 && continue
        for (side, i) in ((-1, 1), (1, N + 1))
            nbs = neighbor_keys(forest, blockkey(p.f.U, b), ntuple(e -> e == d ? side : 0, D))
            any(k -> patch(forest, k) ∉ (1, pa[b]), nbs) || continue
            glue = max(glue, maximum(abs, selectdim(w, d, i)))
        end
    end
    return glue / top
end

@tier_each (D == 2 ? :quick : :gate) @testset "Lepton number and energy are conserved across kinked glues: D=$D" for D in (2, 3)
    # Guards M0's fluxes per logical area and the cells' volumes, `Fν`'s chart group unified
    # across the glues, and `neutrino_outflow` through the sphere: in one right-hand side of
    # an emitting medium filled with neutrinos that vary along every axis, `Σ V hᴰ du` of the
    # lepton number and, in flat space, of the energy, the matter's share included, cancels
    # what the sphere takes; the kernel's outflow is the host's sum; the unify leaves each
    # glued face one number; and `du` is unified. The centre lies off the origin: the glues
    # between two shells hold every ray from the origin, so that from there the flux through
    # them is zero and `Fν`'s exchange of axes across them is not tested. Measured: 2e−16 of
    # the magnitudes; the flux on those glues 8% (2D) and 4% (3D) of the largest.
    layout, L = D == 2 ? (NB_DISK, 1.0) : (NB_M0_BALL, 0.4)
    case = m0_ball(; ρ_out=1.0, dim=D, layout)
    p = nb_problem(case, nb_feedback((0.3L, -0.2L, D == 3 ? 0.15L : 0.0)))
    u = exact_state(p, case, 0.0)
    nb_neutrinos!(p, u) do x, i
        (2 + cospi((x[1] + i / 3) / L) * sinpi((x[2] - x[3]) / L)) / i
    end
    initial_depth!(p, u, 0.0)
    du = similar(u)
    NB.rhs!(du, p, 0.0)
    s = p.neutrinos
    out = neutrino_outflow(p)
    @test all(>(0), out)
    @test all(v -> isapprox(out[v], nb_outflow(p, s.Fν, v); rtol=1e-13), 1:6)
    U, ν = conserved_totals(p, du), neutrino_totals(p, du)
    aU, aν = conserved_scales(p, du), neutrino_totals(p, abs.(du))
    lepton = U[NB.U_DYE] + nb_outflow(p, p.f.F, NB.U_DYE) + ν[1] - ν[3] + out[1] - out[3]
    energy = U[NB.U_TAU] + nb_outflow(p, p.f.F, NB.U_TAU) + ν[2] + ν[4] + ν[6] +
             out[2] + out[4] + out[6]
    lepton /= aU[NB.U_DYE] + aν[1] + aν[3]
    energy /= aU[NB.U_TAU] + aν[2] + aν[4] + aν[6]
    before = map(F -> copy(F.work), s.Fν)
    unify!(s.FνG, s.ischeds)
    faces = maximum(maximum(abs, s.Fν[d].work - before[d]) for d in 1:D) /
            maximum(maximum(abs, F) for F in before)
    glue = nb_shell_glue_flux(p)
    @info "Neutrinos on kinked glues, D = $D: lepton number, energy, glued faces, the flux " *
          "between shells" lepton energy faces glue
    @test glue > 1e-2
    @test abs(lepton) ≤ 1e-14 && abs(energy) ≤ 1e-14
    @test faces ≤ 1e-14
    @test isunified(du, NB.state_sets(p), NB.state_schedules(p))
end

@testset "Rough neutrinos beside a kinked glue stay non-negative, and only by the floor" begin
    # Guards the floor on `Nν` beyond a kinked glue (`kinked_positive!`): from data that vary
    # by decades from cell to cell the glue's interpolation extrapolates to negative ghosts,
    # which the upwind flux carries into the cells beside it. One explicit step of `N` on the
    # disk, with no emission, from noise over six decades: no cell is negative. The negative
    # control fills the same ghosts without the floor. Smooth data stay positive without it.
    case = m0_ball(; ρ_out=1.0, dim=2, layout=NB_DISK)
    p = nb_problem(case, nb_feedback((0.0, 0.0, 0.0); η=(0.0, 0.0, 0.0)))
    u = exact_state(p, case, 0.0)
    rng = Xoshiro(1)
    uN = nb_neutrinos!((x, i) -> exp10(-6 * rand(rng)), p, u)
    du = similar(u)
    dt = 1 / 8 / NB.max_rate(p, u, 0.0)   # MC's face values are up to twice their cell's
    NB.prepare!(p, u, 0.0)
    least = map((true, false)) do floored
        floored || NB.fill_set!(p, NB.SEG_NU, 0.0)
        NB.rhs!(du, p, 0.0)
        minimum(uN .+ dt .* statearray(du, p.sets, NB.SEG_NU)) / maximum(uN)
    end
    @info "Noisy neutrinos on the disk, the least N or 𝓔 after a step, of the largest: with " *
          "the floor and without" least
    @test least[1] ≥ -1e-15
    @test least[2] < -1e-4
end

@tier :gate @testset "A pulse through a corner of the cube stays non-negative, a noisy one too" begin
    # Guards a front across a glue and a corner, where the interpolated ghosts beside its
    # edge extrapolate (the floor on `Nν`): a compact pulse, no emission and no
    # absorption, streaming radially through a corner of the cube, where three shells meet
    # it. No cell goes negative beyond rounding, and the smooth pulse's totals hold until it
    # reaches the sphere. The smooth pulse would pass without the floor (−1e−20 of its peak);
    # with noise over six decades cells reached −4.7e−3 of the peak without it.
    layout, L = NB_M0_BALL, 0.4
    none = M0Leakage(GrayRates{Float64}(; κa=(0.0, 0.0, 0.0), κs=(0.0, 0.0, 0.0),
                                        η=(0.0, 0.0, 0.0), E=(1.0, 1.0, 1.0));
                     center=(0.0, 0.0, 0.0), r_core=0.001, feedback=false,
                     optical_depth=false)
    case = m0_ball(; ρ_out=1.0, layout)
    c = SVector(0.75L, 0.75L, 0.75L)
    rng = Xoshiro(1)
    for noisy in (false, true)
        p = nb_problem(case, none)
        u = exact_state(p, case, 0.0)
        uN = nb_neutrinos!(p, u) do x, i
            r = sqrt(sum(abs2, x - c)) / (0.5L)
            r < 1 ? (noisy ? exp10(-6 * rand(rng)) : cospi(r / 2)^2) : 0.0
        end
        before = neutrino_totals(p, u)
        top = maximum(uN)
        least = 0.0
        integ = mhd_integrator(p, u, 0.0, 0.5L, 30; alias_u0=true)
        for _ in 1:30
            with_step_cache(() -> NB.IRK.step!(integ), p)
            least = min(least, minimum(statearray(integ.u, p.sets, NB.SEG_NU)) / top)
        end
        after = neutrino_totals(p, integ.u)
        drift = maximum(abs(after[v] - before[v]) / before[v] for v in 1:6)
        @info "A neutrino pulse through a corner" noisy least drift outflow =
            maximum(neutrino_outflow(p)) / before[1]
        @test least ≥ -1e-15
        noisy || @test drift ≤ 1e-13
    end
end

@tier :gate @testset "An affine atlas gives the brick's neutrinos bit for bit" begin
    # Guards the brick's arithmetic in every neutrino kernel on a layout's affine patch
    # (`brick_block`): the optical depth, a right-hand side with feedback, the outflow and
    # the shell's luminosity, on `[−1, 1]³` of two roots, where the atlas's scale and origin
    # are the brick's to the bit.
    box = AffineBox((-1.0, -1.0, -1.0), 1.0, (2, 2, 2); wraps=false)
    out = map((nothing, box)) do layout
        case = m0_ball(; L=1.0, ρ_out=1.0, layout)
        p = if layout === nothing
            f = Forest{Float64}(case.roots; N=8, periodic=case.periodic, extents=case.extents)
            MHDProblem(mhd_fields(Float64, f), case; limiter=:mc, neutrinos=NB_FEEDBACK)
        else
            nb_problem(case, NB_FEEDBACK)
        end
        u = exact_state(p, case, 0.0)
        # The brick's cells are the box's, block for block.
        o, h = Array(p.origins), Array(p.spacings)
        uN = statearray(u, p.sets, NB.SEG_NU)
        for b in eachindex(o), I in CartesianIndices((8, 8, 8)), v in 1:6
            x = NB.point_x(o[b], h[b], Tuple(I), Val((0, 0, 0)))
            uN[Tuple(I)..., v, b] = (2 + cospi(x[1] + v / 6) * sinpi(x[2])) / v
        end
        sweeps = initial_depth!(p, u, 0.0)
        du = similar(u)
        NB.rhs!(du, p, 0.0)
        (; sweeps, τ=Array(p.neutrinos.od.Nτ.work), du, flux=neutrino_outflow(p),
         L=neutrino_luminosity(p, u; r_L=0.6, width=0.2))
    end
    @test all(k -> isequal(out[1][k], out[2][k]), keys(out[1]))
end

# The brick's errors at the same `h = 0.05` over the cube's band `r ≤ 0.38` (`nb_m0_error`
# of `m0_ball`'s `[−0.8, 0.8]³` on `4³` roots, `t = 0.75`).
const NB_BRICK = [2.623e-4, 4.015e-4, 4.693e-4]
# The ball whose shells' radial cells over a face's centre are the cube's, `h = 0.05` at
# `N = 8`, out to 1.2.
const NB_M0_EVEN_BALL = SevenPatchBall(0.4, 1.2, (2, 2))

# M0's ball in the uniform medium (`m0_ball_run`'s) at `N` to `t_end`, and the least `N`
# or `𝓔` any owned cell held after any step.
nb_m0_run(N, t_end; layout=NB_M0_BALL,
          neutrinos=M0_THIN) = computed_once((:nb_m0_run, N, t_end, layout,
                                              neutrinos.center)) do
    least = Ref(Inf)
    r = evolve!(Float64, m0_ball(; roots=4, ρ_out=1.0, layout), Val(3); N, t_end,
                limiter=:mc, neutrinos,
                after_step=(p, u, t) -> (least[] = min(least[],
                                                       minimum(statearray(u, p.sets,
                                                                          NB.SEG_NU)));
                                         nothing))
    (; r, least=least[])
end

# The mean `|N − exact|` of species `i` over `lo ≤ |x| ≤ hi`, on the ball or on a brick, the
# exact solution's centre the run's.
function nb_m0_error(r, i, lo, hi)
    c = r.p.neutrinos.config.center
    a = statearray(r.u, r.p.sets, NB.SEG_NU)
    e, n = 0.0, 0
    bl_each_cell(r.p) do x, b, I
        ρr = sqrt(sum(abs2, x))
        lo ≤ ρr ≤ hi || return
        e += abs(a[Tuple(I)..., NB.nu_N(i), b] -
                 m0_exact(M0_GRAY.η[i], M0_GRAY.κa[i], sqrt(sum(abs2, x - c))))
        n += 1
    end
    return e / n
end

@tier :gate @testset "M0's radial solution in the cube, across its glues, in the shells and through the sphere" begin
    # Guards M0's transport across kinked glues and on curved cells: the uniform medium
    # (`m0_tests.jl`'s) streaming from the cube through its faces, edges and corners into the
    # shells and out of the sphere at `r = 1`, to `t = 1.15`, when the steady state holds
    # everywhere. The front has crossed every glue on the way and no cell went negative.
    # Measured at `h = 0.05`: the L1 error 2.6–4.7e−4 in the cube, the brick's (`NB_BRICK`);
    # 0.8–1.9e−4 across the glues, up to 1.4 times the brick's, the shells' radial cells
    # being 1.5 times the cube's there (the full tier compares equal cells, below); 1.2–5.8e−4
    # in the shells; the luminosities within 0.3% in the cube, 0.05% across the glues, 0.75%
    # in the shells; through the sphere 0.55%.
    (; r, least) = nb_m0_run(8, 1.15)
    @test least ≥ 0
    err(lo, hi) = [nb_m0_error(r, i, lo, hi) for i in 1:3]
    cube, glue, shell = err(0.0, 0.38), err(0.38, 0.7), err(0.7, 0.9)
    exact(i, x) = 4π * x^2 * m0_exact(M0_GRAY.η[i], M0_GRAY.κa[i], x)
    lum = map(((0.25, 0.1, 5e-3), (0.55, 0.15, 5e-3), (0.8, 0.1, 1e-2))) do (r_L, width, tol)
        L = neutrino_luminosity(r.p, r.u; r_L, width)
        q = range(r_L - width, r_L + width; length=2001)
        e = [L[2i - 1] / (sum(NB.shell_window(x, r_L, width) * exact(i, x)
                              for x in q[2:(end - 1)]) * step(q)) - 1 for i in 1:3]
        @test all(x -> abs(x) ≤ tol, e)
        e
    end
    o = neutrino_outflow(r.p)
    sphere = [o[2i - 1] / exact(i, 1.0) - 1 for i in 1:3]
    @info "M0 on the seven-patch ball, h = 0.05, t = 1.15" cube glue shell lum sphere r.nsteps
    @test all(cube .≤ 1.1 .* NB_BRICK)
    @test maximum(glue) ≤ 2.2e-4 && maximum(shell) ≤ 7e-4
    @test all(x -> abs(x) ≤ 1e-2, sphere)
    @test all(i -> isapprox(o[2i] / o[2i - 1], M0_GRAY.E[i]; rtol=1e-12), 1:3)
end

@tier :full @testset "M0 through the ball's glues is the brick's, and converges at second order" begin
    # Guards the order across the glues, on a ball whose shells are as fine as its cube: the
    # same medium at `h = 0.05` and 1/30 to `t = 0.7`, against the brick's errors at the
    # same `h` (no more than 1.1 times them), and the rates in the cube and across the glues.
    runs = [nb_m0_run(N, 0.7; layout) for layout in (NB_M0_EVEN_BALL, nothing), N in (8, 12)]
    for (lo, hi) in ((0.0, 0.38), (0.38, 0.6)), i in 1:3
        e = [nb_m0_error(q.r, i, lo, hi) for q in runs]
        rate = log(e[1, 1] / e[1, 2]) / log(12 / 8)
        @info "M0 on the ball and the brick, h = 0.05, 1/30" i lo hi e rate
        @test all(e[1, :] .≤ 1.1 .* e[2, :])
        @test rate ≥ 1.8
    end
end

@tier :full @testset "M0 from a centre off the origin crosses the glues between shells as on the brick" begin
    # Guards the transport through the glues between two shells, which exchange a radial axis
    # with a tangential one: from the origin no ray crosses them ("Lepton number and energy",
    # above). The testset before this one with the centre at `(0.12, −0.08, 0.06)`, to `t =
    # 0.75`, when the steady state holds in `|x| ≤ 0.55`: the errors against the brick's at the
    # coarser `h` alone (the finer brick is a third of the time), and the ball's rates.
    # Measured across the glues: 5.4e−5, 8.1e−5 and 1.0e−4 at `h = 0.05` (the brick 5.2e−5,
    # 8.8e−5, 1.2e−4), rates 1.82, 1.71, 1.77 (1.82, 1.82, 1.97).
    off = M0Leakage(M0_GRAY; center=(0.12, -0.08, 0.06), r_core=0.001, feedback=false,
                    optical_depth=false)
    runs = map(((8, NB_M0_EVEN_BALL), (12, NB_M0_EVEN_BALL), (8, nothing))) do (N, layout)
        nb_m0_run(N, 0.75; layout, neutrinos=off)
    end
    for (lo, hi) in ((0.0, 0.38), (0.38, 0.55)), i in 1:3
        coarse, fine, brick = map(q -> nb_m0_error(q.r, i, lo, hi), runs)
        rate = log(coarse / fine) / log(12 / 8)
        @info "M0 off centre, h = 0.05 and 1/30, and the brick at 0.05" i lo hi coarse fine brick rate
        @test coarse ≤ 1.1 * brick
        @test rate ≥ 1.6
    end
    @test all(q -> q.least ≥ 0, runs)
end
