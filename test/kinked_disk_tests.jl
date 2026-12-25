# Step 28, rung P4 of "Every patch: the ladder" in `CODE.md`: a kinked glue in 2D, on the
# five-patch disk (`helpers/five_patch_disk.jl`, MP-1's workaround), a square in four
# shells whose every glue between two patches is kinked and whose square has four patch
# corners. Every set builds under `glue = :interpolate`, the staggered sets as AMR-16's
# chart groups (TreeAMR 0.3.9); `W` carries the cells' `𝔅ⁱ` and `A_i` across a kinked glue,
# and the pass after its fill writes the faces and edges beyond it ("Across a glue"); the
# fluxes and the EMFs are unified across the glues as their groups ("Conservation across
# a glue"). The circle is an outer face under the case's hooks, every potential static
# (AMR-21). Uses `helpers/mapped_cases.jl`'s `MFUniform`, `MCPlaneWave`, `MCNoPotential`,
# `MC_GAS` and `mc_rates`.

using TreeMultiPatch: layout_forest
using StaticArrays: SVector

const KD = TreeGRRMHD
const KD_DISK = FivePatchDisk(1.0, 2.5, (2, 1))

# A uniform ideal state with the background field `𝔅̄ = (0.3, −0.2, 0.25)` and a flow along
# it, so that `E = 0` and the potential is zero: in through one half of the circle and out
# through the other.
function kd_uniform_case(layout)
    B = SVector(0.3, -0.2, 0.25)
    v = 0.4 * B / sqrt(sum(B .^ 2))
    m = KD.point_metric(Flat(), 0.0, SVector(0.0, 0.0, 0.0))
    s = KD.EntropyEOS.polytropic_entropy(MC_GAS, 1.0)
    return MHDCase(Float64, Val(2); fields=MFUniform(1.0, v, s, KD.ideal_E(m, v, B), B),
                   potential=MCNoPotential(), eos=MC_GAS,
                   KD.recovery_options(MC_GAS, 1e-9)..., model=IdealConductor(), 𝔅̄=B,
                   periodic=false, static_potential=true,
                   extents=((-2.5, 2.5), (-2.5, 2.5)), roots=(1, 1), layout)
end

kd_problem(case, layout; N=8, limiter=:mc, kwargs...) =
    MHDProblem(mhd_fields(Float64, layout_forest(Float64, layout; N); layout), case;
               limiter, kwargs...)

# A smooth magnetized state with structure along both axes — density, pressure, velocity
# and electric field varying — and the field of the static potential below with the
# background `𝔅̄`, in flat space, `k = π/2` (a wavelength of 4 across the disk's diameter
# of 5). Not a solution of anything: the right-hand side's arithmetic through the glues.
struct KDFields{T}
    k::T
    a::T
    s₀::T
    Γ::T
    𝔅̄::SVector{3,T}
end

@inline function (f::KDFields{T})(x::SVector{3,T}, t) where {T}
    k = f.k
    ρ = 1 + T(1 // 5) * sin(k * (x[1] + 2 * x[2]) + T(1 // 3))
    p = 1 + T(1 // 10) * cos(k * (x[1] - x[2]))
    v = T(1 // 5) * SVector(sin(k * x[2]), cos(k * x[1]), sin(k * (x[1] + x[2])))
    s = f.s₀ + log(p / ρ^f.Γ) / (f.Γ - 1)
    Az′ = f.a * k * cos(k * (x[1] + x[2]) + T(11 // 10))
    curl = SVector(Az′, -Az′, f.a * k * (cos(k * x[1] + T(7 // 10)) -
                                       cos(k * x[2] + T(3 // 10))))
    E = T(1 // 10) * SVector(cos(k * x[1]), sin(k * x[2] + 1), cos(k * (x[1] - x[2])))
    return ρ, v, s, T(1 // 2), E, f.𝔅̄ + curl
end

# `A = a (sin(k y + 3/10), sin(k x + 7/10), sin(k (x + y) + 11/10))`, whose curl is the
# field above, and `Φ̃ = sin(k (x − y))/20`.
struct KDPotential{T}
    k::T
    a::T
end
@inline (q::KDPotential{T})(x::SVector{3,T}, t) where {T} =
    q.a * SVector(sin(q.k * x[2] + T(3 // 10)), sin(q.k * x[1] + T(7 // 10)),
                  sin(q.k * (x[1] + x[2]) + T(11 // 10))),
    T(1 // 20) * sin(q.k * (x[1] - x[2]))

function kd_smooth_case(layout)
    s₀ = KD.EntropyEOS.polytropic_entropy(MC_GAS, 1.0)
    𝔅̄ = SVector(0.3, -0.2, 0.25)
    return MHDCase(Float64, Val(2); fields=KDFields(Float64(π) / 2, 0.1, s₀, 5 / 3, 𝔅̄),
                   potential=KDPotential(Float64(π) / 2, 0.1), eos=MC_GAS,
                   KD.recovery_options(MC_GAS, 1e-9)..., model=Constant(10.0), 𝔅̄,
                   periodic=false, static_potential=true,
                   extents=((-2.5, 2.5), (-2.5, 2.5)), roots=(1, 1), layout)
end

# The budget of one right-hand side of `p` at `u`, as `annulus_tests.jl`'s: `Σ V hᴰ du` of
# `D, S_i, τ, DYₑ, Ds` against the flux through the circle, relative to the largest flux
# through any face; the copies of every shared face of the flux group and every shared
# edge of the EMF group after it, relative to their largest values; `∇·𝔅`; and the
# largest error of `q` against `∇·E` in the first layer of cells beside a kinked glue and
# elsewhere, `E`'s divergence `(k/10)(cos(k y + 1) − sin(k x))`.
function kd_budget(p::MHDProblem{T,D}, u, t) where {T,D}
    du = similar(u)
    KD.mhd_rhs!(du, u, p, t)
    rate = collect(conserved_totals(p, du))[1:7]
    forest, N = p.f.U.forest, p.f.U.forest.N
    out, scale = zeros(7), 0.0
    for b in 1:nblocks(p.f.U), d in 1:D
        h = KD.geometry_spacing(p.geometry, T, forest, blockkey(p.f.U, b))
        F = p.f.F[d].work
        scale = max(scale, maximum(abs, view(F, :, :, 1:7, b)) * h^(D - 1))
        for side in 1:2
            p.outer[b][d][side] || continue
            idx = ntuple(e -> e == d ? (side == 1 ? (1:1) : ((N + 1):(N + 1))) : (1:N), D)
            for v in 1:7
                s = sum(F[idx..., v, b]) * h^(D - 1)
                out[v] -= side == 2 ? s : -s
            end
        end
    end
    dev(g, sch, floor) = (v = statevector(g.sets); gather!(v, g.sets);
                          unified_deviation(v, g, sch) / max(maximum(abs, v), floor))
    P, G, kinked = p.f.P.work, p.f.P.G, Array(p.kinked)
    o, hs, pa = Array(p.origins), Array(p.spacings), Array(p.patches)
    near = far = 0.0
    for b in 1:nblocks(p.f.U), i in 1:N, j in 1:N
        x = KD.point_position(p.geometry, pa, o[b], hs[b], (i, j), Val((0, 0)), b)
        k = Float64(π) / 2
        q = abs(P[i + G[1], j + G[2], KD.P_Q, b] - (k / 10) * (cos(k * x[2] + 1) -
                                                             sin(k * x[1])))
        beside = (kinked[b][1][1] && i == 1) || (kinked[b][1][2] && i == N) ||
                 (kinked[b][2][1] && j == 1) || (kinked[b][2][2] && j == N)
        beside ? (near = max(near, q)) : (far = max(far, q))
    end
    return (; budget=maximum(abs, rate .- out) / scale, du,
            devF=dev(p.f.FG, p.ischeds_F, 1e-300),
            devE=dev(p.f.EG, p.ischeds_EMF[1:D], maximum(abs, p.𝔅̄)),
            divB=max_div_B(p, u, t), near, far)
end

@testset "The five-patch disk builds every set, its glues kinked, its staggered sets grouped" begin
    # Guards the layout and the sets on it: a glue `kinked_faces` takes for a smooth one
    # (the pass would not run there) or a smooth one for kinked, `W` without the slots the
    # pass reads, a staggered set left out of its group (TreeAMR refuses it across a glue
    # that exchanges axes), and an initial state that is not unified across the glues.
    forest = layout_forest(Float64, KD_DISK; N=8)
    f = mhd_fields(Float64, forest; layout=KD_DISK, glue=:interpolate)
    @test KD.has_kinked_glue(KD_DISK) && !KD.has_kinked_glue(nothing)
    @test f.W.nvars == KD.NW_KINKED
    @test length(f.AG) == 2 && length(f.FG) == 2 && length(f.EG) == 2
    case = kd_uniform_case(KD_DISK)
    p = MHDProblem(f, case; limiter=:mc)
    @test nblocks(p.f.U) == 12
    kinked = Array(p.kinked)
    pa = Array(p.patches)
    # On `(2, 1)` roots every block lies at a glue: each of the square's four on two of
    # its sides, each shell block on its inner face and on one side; none on the circle,
    # an outer face.
    @test count(b -> pa[b] == 1, eachindex(pa)) == 4
    @test all(b -> count(d -> any(kinked[b][d]), 1:2) == 2, eachindex(pa))
    @test all(b -> pa[b] == 1 || !kinked[b][first(KD.TreeMultiPatch.radial_dimension(
                                                KD_DISK, pa[b]))][2], eachindex(pa))
    u = exact_state(p, case, 0.0)
    @test isunified(u, KD.state_sets(p), KD.state_schedules(p))
end

@testset "A uniform state with a uniform field is a fixed point through the kinked glues and corners" begin
    # Guards the pass beyond a kinked glue and the interpolation across it on the
    # simplest state every piece must keep: the interpolated ghosts of a uniform `W` are
    # uniform (the weights sum to one), the faces beyond a glue take `𝐒_d · 𝔅` of the
    # uniform field, the edges `ℓ_a · A` of `A = 0`, so that every owned cell's tendency is
    # zero but for rounding, as it is on a single mapped patch. A face beyond the glue
    # from the curl of unwritten edges, a cell's field from the wrong slots, a chord or an
    # area of the wrong patch, would show here far above rounding.
    case = kd_uniform_case(KD_DISK)
    p = kd_problem(case, KD_DISK)
    u = exact_state(p, case, 0.0)
    du = similar(u)
    KD.mhd_rhs!(du, u, p, 0.0)
    @test all(isfinite, du)
    worst = maximum(abs, du)
    @info "The uniform state on the five-patch disk: the largest tendency $worst"
    @test worst ≤ 1e-13
    @test isunified(du, KD.state_sets(p), KD.state_schedules(p))
end

@testset "Every glued face's flux and edge's EMF is one number, so the cells' rate is the circle's flux" begin
    # Guards conservation across a kinked glue ("Conservation across a glue" in `CODE.md`):
    # both patches compute a shared face's flux and a shared edge's EMF, each from its own
    # cells and its interpolated ghosts, so their copies differ by the truncation error —
    # and `unify!` on the flux and EMF groups makes each one number through the glue's
    # map, so that the cells' total rate is the flux through the circle alone; `∇·𝔅` per
    # owned cell to rounding, the field beyond the glue never curled into an owned face.
    # Without the unify (`fixup = false`, the negative control) the copies differ far
    # above rounding: the glue is kinked. Measured on the smooth magnetized state, `:mc`,
    # `N = 8, 16, 32`: the budget 1.2e−15, 2.7e−15, 8.6e−15 of the largest flux; `∇·𝔅`
    # 1.1e−16 to 4.3e−17; the copies before the unify 5.9e−3, 3.7e−3, 3.8e−3 apart
    # (fluxes; 2.0e−2, 6.8e−3, 2.6e−3 under `:none`, the limiter's choices differing
    # between the copies at `:mc`), 5.8e−3, 3.2e−3, 1.8e−3 (EMFs). The charge's error
    # beside a kinked glue, a centred difference across the line between own cells and
    # ghosts, 4.4e−3, 1.7e−3, 8.3e−4, first order as "Conservation across a glue" says, and
    # elsewhere 9.2e−3, 2.7e−3, 8.4e−4: a layer at truncation level, below the rest here.
    case = kd_smooth_case(KD_DISK)
    p = kd_problem(case, KD_DISK)
    u = exact_state(p, case, 0.0)
    fixed = kd_budget(p, u, 0.0)
    loose = kd_budget(KD.rebuild(p; fixup=false), u, 0.0)
    @info "The smooth state on the five-patch disk, N = 8: the cells' rate is the circle's " *
          "flux to $(fixed.budget); ∇·𝔅 $(fixed.divB); the copies before the unify " *
          "$(loose.devF) (fluxes) and $(loose.devE) (EMFs) apart; the charge's error " *
          "beside a kinked glue $(fixed.near), elsewhere $(fixed.far)"
    @test fixed.budget ≤ 64 * eps()
    @test fixed.devF == 0 && fixed.devE == 0
    @test fixed.divB ≤ 16 * eps()
    @test loose.devF > 1e-4 && loose.devE > 1e-4
    @test isunified(fixed.du, KD.state_sets(p), KD.state_schedules(p))
    @test fixed.near ≤ 2 * fixed.far
end

# The L1 and L∞ errors of `√γ D` of a plane wave through the disk's glues and corners at
# `t_end`, on `FivePatchDisk(1, 5/2, (2, 1))` at `N` (768, 3072 and 12288 cells at 8, 16
# and 32), `:none`, against the exact solution under the case's hooks at the circle.
function kd_wave_error(N; sound, t_end=1 // 2)
    ρ₀, p₀, Γ = 1.0, 1.0, 5 / 3
    c_s = sqrt(Γ * p₀ / (ρ₀ + Γ / (Γ - 1) * p₀))
    s₀ = KD.EntropyEOS.polytropic_entropy(MC_GAS, p₀ / ρ₀^Γ)
    v₀ = sound ? SVector(0.0, 0.0, 0.0) : SVector(0.3, -0.2, 0.0)
    w = MCPlaneWave(SVector(π / 2, π / 2, 0.0), v₀, ρ₀, p₀, Γ, sound ? 1e-5 : 0.1, c_s,
                    sound, s₀)
    case = MHDCase(Float64, Val(2); fields=w, potential=MCNoPotential(), eos=MC_GAS,
                   KD.recovery_options(MC_GAS, 1e-9)..., model=Vacuum(), periodic=false,
                   static_potential=true, extents=((-2.5, 2.5), (-2.5, 2.5)),
                   roots=(1, 1), layout=KD_DISK)
    r = evolve!(case, Val(2); N, t_end, chunk=t_end, limiter=:none)
    @test isunified(r.u, KD.state_sets(r.p), KD.state_schedules(r.p))
    ue = exact_state(r.p, case, r.t)
    a, b = statearray(r.u, r.p.sets, 1), statearray(ue, r.p.sets, 1)
    return l1_errors(r.p, r.u, ue).U[KD.U_D],
           maximum(abs, view(a, :, :, KD.U_D, :) .- view(b, :, :, KD.U_D, :))
end

@tier :gate @testset "A plane wave through the kinked glues and the corners converges at second order in L1 and L∞" begin
    # Guards the order of the scheme through a kinked glue and a patch corner (rung P4):
    # `W`'s ghosts interpolated at order 2, the matter's flux the mean of its two copies at
    # a glued face, the hooks at the circle, the pass beyond the glue. A first-order error
    # at a glue — a ghost at the wrong point, a stencil clamped the wrong way, a face's two
    # copies averaged through the wrong map — would bring the L∞ rate towards 1. The
    # entropy wave (`A = 1/10`, carried by `v₀ = (0.3, −0.2)`) and the sound wave (`A =
    # 10⁻⁵`) along `k = (π/2)(1, 1)`, to `t = 1/2`. Measured, rates of `√γ D`: the entropy
    # wave 2.58, 2.51 in L1 and 2.42, 2.18 in L∞; the sound wave 2.25, 2.09 and 2.24, 2.15.
    for sound in (false, true)
        e = [kd_wave_error(N; sound) for N in (8, 16, 32)]
        r1, r∞ = mc_rates(first.(e)), mc_rates(last.(e))
        @info "The $(sound ? "sound" : "entropy") wave through the five-patch disk: rates " *
              "of √γ D $(round.(r1; digits=2)) in L1, $(round.(r∞; digits=2)) in L∞"
        @test all(≥(1.9), r1) && all(≥(1.9), r∞)
    end
end

# A stationary relativistic vortex about `c`: `ρ = 1`, its four-velocity `W v_φ = w₀ s e^{(1 −
# s²)/2}`, `s = r/r₀`, its pressure in the radial balance `dp/dr = ρ h W² v²/r`. With `b =
# Γ/(Γ − 1)`, `ρ h = 1 + b p`, so `1 + b p = (1 + b p_c) exp(b ∫₀ʳ W² v²/r′ dr′)`, and the
# integral is `(w₀² e/2)(1 − e^{−s²})`. `p_c` makes `p_c p_∞ = 1`: the entropy from the
# centre outwards is centred on 1, `polytropic_entropy(MC_GAS, 1)`.
struct KDVortex{T}
    c::SVector{3,T}
    w₀::T
    r₀::T
    p_c::T
    Γ::T
    s₀::T
end
function KDVortex(c::SVector{3,T}, w₀, r₀) where {T}
    Γ = T(5 // 3)
    b = Γ / (Γ - 1)
    E = exp(b * w₀^2 * exp(one(T)) / 2)
    # `b E p_c² + (E − 1) p_c − b = 0`, from `p_∞ = ((1 + b p_c) E − 1)/b = 1/p_c`.
    p_c = (sqrt((E - 1)^2 + 4 * b^2 * E) - (E - 1)) / (2 * b * E)
    return KDVortex(c, T(w₀), T(r₀), p_c, Γ,
                    T(KD.EntropyEOS.polytropic_entropy(MC_GAS, 1.0)))
end
@inline function (w::KDVortex{T})(x::SVector{3,T}, t) where {T}
    d = x - w.c
    r = sqrt(d[1]^2 + d[2]^2)
    s = r / w.r₀
    b = w.Γ / (w.Γ - 1)
    p = ((1 + b * w.p_c) * exp(b * w.w₀^2 * exp(one(T)) * (-expm1(-s^2)) / 2) - 1) / b
    u = w.w₀ * s * exp((1 - s^2) / 2)
    v = r > 0 ? u / sqrt(1 + u^2) * SVector(-d[2] / r, d[1] / r, zero(T)) :
        zero(SVector{3,T})
    z = zero(SVector{3,T})
    return one(T), v, w.s₀ + log(p) / (w.Γ - 1), T(1 // 2), z, z
end

@tier :gate @testset "A stationary vortex about a patch corner converges at second order in L1 and L∞" begin
    # Guards the order of the scheme where the flow crosses a kinked glue at every angle
    # and turns about a point of three patches (rung P4), which a plane wave does not
    # test: the interpolated ghosts and the averaged fluxes under a shear. The vortex
    # (`w₀ = 3/10`, its largest speed 0.287; `r₀ = 1/2`) about the square's corner `(1, 1)`
    # to `t = 1`, `:none`, without a reset; its entropy from 0.68 at the centre to 1.32
    # far out, inside the gas's box `[1/2, 3/2]` (`srange`), outside which the recovery
    # clamps it and the state is no longer steady. Measured, rates of `√γ D`: 2.16, 2.32
    # in L1 and 2.06, 2.43 in L∞; on the brick `[−1, 1]²` about its centre 2.40, 2.74 and
    # 2.11, 2.86, and one right-hand side of the exact state there falls as the
    # truncation error (L∞ of `τ`'s tendency at 2.74, 2.93).
    c = SVector(1.0, 1.0, 0.0)
    case = MHDCase(Float64, Val(2); fields=KDVortex(c, 0.3, 0.5),
                   potential=MCNoPotential(), eos=MC_GAS,
                   KD.recovery_options(MC_GAS, 1e-9)..., model=Vacuum(), periodic=false,
                   static_potential=true, extents=((-2.5, 2.5), (-2.5, 2.5)),
                   roots=(1, 1), layout=KD_DISK)
    e = map((8, 16, 32)) do N
        r = evolve!(case, Val(2); N, t_end=1, chunk=1, limiter=:none)
        @test isunified(r.u, KD.state_sets(r.p), KD.state_schedules(r.p))
        @test sum(ch -> ch.tally.resets, r.chunks) == 0
        ue = exact_state(r.p, case, r.t)
        a, b = statearray(r.u, r.p.sets, 1), statearray(ue, r.p.sets, 1)
        (l1_errors(r.p, r.u, ue).U[KD.U_D],
         maximum(abs, view(a, :, :, KD.U_D, :) .- view(b, :, :, KD.U_D, :)))
    end
    r1, r∞ = mc_rates(first.(e)), mc_rates(last.(e))
    @info "The vortex about a corner of the five-patch disk: rates of √γ D " *
          "$(round.(r1; digits=2)) in L1, $(round.(r∞; digits=2)) in L∞"
    @test all(≥(1.9), r1) && all(≥(1.9), r∞)
end

# A case's callbacks moved to `c` and scaled by `λ`, `f((x − c)/λ, t/λ)`: the same solution
# `λ` times as large about `c`, for a case whose potential is static.
struct KDShifted{F,T}
    f::F
    c::SVector{3,T}
    λ::T
end
@inline (s::KDShifted{F,T})(x::SVector{3,T}, t) where {F,T} = s.f((x - s.c) / s.λ, t / s.λ)

# `case` on the disk about the square's corner `(1, 1)`, where it and two shells meet.
kd_at_corner(c, λ; ctr=SVector(1.0, 1.0, 0.0)) =
    MHDCase(Float64, Val(2); fields=KDShifted(c.fields, ctr, λ),
            potential=KDShifted(c.potential, ctr, λ), eos=c.eos, opts=c.opts, proj=c.proj,
            pol=c.pol, model=c.model, 𝔅̄=c.𝔅̄, periodic=false, static_potential=true,
            extents=((-2.5, 2.5), (-2.5, 2.5)), roots=(1, 1), layout=KD_DISK)

@tier :full @testset "A gauge pulse through a patch corner stays bounded without dissipation" begin
    # Guards the gauge at a patch corner ("Known risks" in `CODE.md`): `A` and `Φ̃` carry a
    # wave at the speed of light with no dissipation of their own, and where three patches
    # meet a wave equation across kinked glues can grow (TreeAMR's prototype did, until
    # Kreiss–Oliger dissipation). `gauge_pulse_case`'s Gaussian `Φ̃` (`w = 3/10`) at the
    # square's corner, `ξ = 0`, `A = 0` and no field, reflected at the circle by its
    # static hooks, on `N = 8` to `t = 20`, eight times the disk's radius: the gauge's
    # amplitudes stay bounded and `∇·𝔅` zero, `A` a discrete gradient on every owned face.
    # Measured: `max|Φ̃|` and `max|A|` between 0.16 and 0.41 after the first crossing to
    # `t = 20` at `N = 16`, and between 0.14 and 0.34 to `t = 100` at `N = 8` (5300
    # steps); `∇·𝔅` exactly 0.
    case = kd_at_corner(gauge_pulse_case(Float64; w=3 // 10), 1.0)
    Φmax, Amax, divs = Float64[], Float64[], Float64[]
    function monitor(p, u, t)
        push!(Φmax, maximum(abs, statearray(u, p.sets, KD.SEG_Φ)))
        push!(Amax, maximum(j -> maximum(abs, statearray(u, p.sets, KD.SEG_A + j - 1)), 1:3))
        push!(divs, max_div_B(p, u, t))
    end
    r = evolve!(case, Val(2); N=8, t_end=20, chunk=1, limiter=:mc, ξ=0, after_step=monitor)
    late = (length(Φmax) ÷ 10):length(Φmax)
    @info "The gauge pulse through a corner of the five-patch disk, ξ = 0: $(r.nsteps) " *
          "steps; after the first crossing max|Φ̃| $(extrema(Φmax[late])), max|A| " *
          "$(extrema(Amax[late])); max ∇·𝔅 $(maximum(divs))"
    @test maximum(Φmax[late]) ≤ 1 / 2 && maximum(Amax[late]) ≤ 1 / 2
    @test maximum(divs) ≤ 16 * eps()
    @test all(isfinite, r.u)
end

@tier :full @testset "Noise in the potentials grows no faster than linearly on the disk" begin
    # Guards the gauge and the fields at the kinked glues and corners against a mode at the
    # grid's scale, which the smooth pulse above barely excites: random `A` and `Φ̃` of `10⁻³`
    # at every point, `ξ = 0`, in vacuum, to `t = 30` (1565 steps). An unstable mode grows
    # exponentially; the noise's static charge moves `A` linearly, on a brick too. Measured:
    # the largest value 1.21 of its start at `t = 15` and 1.43 at 30 (the brick 1.25, 1.58).
    s = KD.EntropyEOS.polytropic_entropy(MC_GAS, 1.0)
    z = SVector(0.0, 0.0, 0.0)
    case = MHDCase(Float64, Val(2); fields=MFUniform(1.0, z, s, z, z),
                   potential=MCNoPotential(), eos=MC_GAS,
                   KD.recovery_options(MC_GAS, 1e-9)..., model=Vacuum(), periodic=false,
                   static_potential=true, extents=((-2.5, 2.5), (-2.5, 2.5)),
                   roots=(1, 1), layout=KD_DISK)
    p = kd_problem(case, KD_DISK; ξ=0)
    u = exact_state(p, case, 0.0)
    rng = Xoshiro(7)
    potentials(u) = (statearray(u, p.sets, i) for i in KD.SEG_A:KD.SEG_Φ)
    foreach(v -> v .+= 1e-3 .* (2 .* rand(rng, size(v)...) .- 1), potentials(u))
    KD.unify_state!(u, p)
    top(u) = maximum(v -> maximum(abs, v), potentials(u))
    start = top(u)
    n = 2 * cld(15 * 2 * KD.max_rate(p, u, 0.0), 0.4)
    integ = mhd_integrator(p, u, 0.0, 30, Int(n); alias_u0=true)
    half, full = map(1:2) do _
        foreach(_ -> with_step_cache(() -> KD.IRK.step!(integ), p), 1:(n ÷ 2))
        top(integ.u) / start
    end
    @info "Noise in the potentials on the five-patch disk: $n steps, the largest value " *
          "$half of its start at t = 15, $full at 30"
    @test full ≤ 2
    @test full - half ≤ 1.5 * (half - 1)
    @test isunified(integ.u, KD.state_sets(p), KD.state_schedules(p))
end

@tier :full @testset "The rotor and the explosion run through a patch corner as on the brick" begin
    # Guards the scheme through a corner of three patches with strong, non-linear flows,
    # where an interpolated ghost within half a cell of a patch's glued face is
    # extrapolated and the pass floors it (`CODE.md`, "Across a glue"): the rotor (radius `1/5`, `W ≈ 10` at
    # its edge) to `t = 1/5`, and Komissarov's cylindrical explosion at half its size to
    # `t = 7/10`, before its front reaches the circle (whose Dirichlet data it would meet
    # at `t ≈ 0.82`, where the density falls to the atmosphere beside the circle), both
    # about the square's corner `(1, 1)`, `N = 16` (the square's spacing `1/16`). The
    # explosion against the same on the brick `[−5/2, 5/2]²` of `5²` roots at that spacing.
    # Measured: the rotor 22 steps, no reset, `∇·𝔅` 1.3e−16; the explosion 77 steps,
    # 2087 resets (the brick 1456 in 56 steps), its least `D` 7.5e−5 (the brick 9.4e−5,
    # the ambient 10⁻⁴), `∇·𝔅` 2.6e−16; every state unified.
    for (name, c, λ, t_end) in (("rotor", magnetic_rotor_case(Float64; roots=4), 2.0, 1 // 5),
                                ("explosion", cylindrical_explosion_case(Float64; roots=4),
                                 0.5, 7 // 10))
        divs, unified, Dmin = Float64[], Bool[], Float64[]
        function monitor(p, u, t)
            push!(divs, max_div_B(p, u, t))
            push!(unified, isunified(u, KD.state_sets(p), KD.state_schedules(p)))
            push!(Dmin, minimum(view(statearray(u, p.sets, 1), :, :, KD.U_D, :)))
        end
        r = evolve!(kd_at_corner(c, λ), Val(2); N=16, t_end, limiter=:mc,
                    after_step=monitor)
        resets = sum(ch -> ch.tally.resets, r.chunks)
        @info "The $name about a corner of the five-patch disk: $(r.nsteps) steps, " *
              "$resets resets, least D $(minimum(Dmin)), max ∇·𝔅 $(maximum(divs))"
        @test all(unified) && all(isfinite, r.u)
        @test maximum(divs) ≤ 16 * eps()
        if name == "rotor"
            @test resets == 0
        else
            @test minimum(Dmin) ≥ 1 // 2 * 10^-4
        end
    end
end
