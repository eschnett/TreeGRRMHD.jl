# Step 12 (rung 6): the magnetized TOV star ("Validation ladder" 6 in `CODE.md`;
# `src/cases/magnetized_tov.jl`, `src/field_diagnostics.jl`). First the field itself,
# pointwise: the exterior dipole on the star's metric and its continuation inside. Then the
# scheme on the star, on `[−12, 12]³` with three roots and no boxes, so `h = 1` at `N = 8`
# (the studies' box is `bin/magnetized_tov_study.jl`'s).

using KernelAbstractions: Backend, CPU
using StaticArrays: SVector

const MT = TreeGRRMHD
# `σ₀ = 10⁶`: σΔt ≈ 10⁵ at `h = 1`, the stiff interior; `μ_max = 10`, the measured safe value
# ("Ohm's law and the conductivity" in `CODE.md`).
const MT_CASE = magnetized_tov_case(Float64; σ₀=1e6, μ_max=10, L=12, roots=3)

mt3(x) = round(x; sigdigits=3)
mt_norm(v) = sqrt(sum(abs2, v))

# `ε_ijk ∂ⱼ(α B_k)`, `B_k = γ_kl Bˡ`, by central differences of step `δ`: the current
# `∇ × (αB)` the field needs to be static with `E = 0`.
function mt_curl_αB(case, 𝔅, x, δ)
    function H(y)
        m = point_metric(case.provider, 0.0, y)
        return m.α * (m.γ * (𝔅(y) / m.sqrtγ))
    end
    e(j) = SVector(ntuple(k -> k == j ? δ : 0.0, 3))
    d(j) = (H(x + e(j)) - H(x - e(j))) / (2δ)
    J = hcat(d(1), d(2), d(3))                     # J[k, j] = ∂ⱼ H_k
    return SVector(J[3, 2] - J[2, 3], J[1, 3] - J[3, 1], J[2, 1] - J[1, 2])
end

@testset "The exterior dipole is a current-free static field on the star's metric" begin
    # Guards `exterior_dipole` (Wasserman & Shapiro's static dipole on Schwarzschild, in
    # isotropic coordinates): a wrong `r(r̄)`, a wrong derivative of `S` or of `a`, or a
    # flat-space dipole would leave a current `∇ × (αB) ≠ 0` outside the star, which
    # Ampère's law turns into `E` and the exterior would not stay the initial field. The
    # flat dipole `μ ẑ × x/r̄³` on the same metric is the negative control: its current is
    # the metric's, independent of the difference step.
    w = MT_CASE.fields.w
    d = w.field
    flat(y) = (r² = sum(abs2, y);
               (d.μ / r²^(3 // 2)) * SVector(3 * y[3] * y[1], 3 * y[3] * y[2], 3 * y[3]^2 - r²) /
               r²)
    pts = (SVector(6.0, 4.0, 5.0), SVector(10.0, 0.0, 3.0), SVector(-7.0, 5.0, -4.0),
           SVector(9.0, 1.0, 0.5))
    ratios, worst, controls = Float64[], 0.0, Float64[]
    for x in pts
        @test sum(abs2, x) > d.u_s
        B = mt_norm(dipole_curl(d, x))
        c1 = mt_norm(mt_curl_αB(MT_CASE, y -> dipole_curl(d, y), x, 1e-3))
        c2 = mt_norm(mt_curl_αB(MT_CASE, y -> dipole_curl(d, y), x, 5e-4))
        push!(ratios, c1 / c2)
        worst = max(worst, c2 / B)
        push!(controls, mt_norm(mt_curl_αB(MT_CASE, flat, x, 5e-4)) / mt_norm(flat(x)))
    end
    @info "Exterior dipole: ∇ × (αB)/|𝔅| at δ = 5·10⁻⁴ at most $(mt3(worst)), halving δ " *
          "divides it by $(mt3.(ratios)); the flat dipole's $(mt3.(controls))"
    @test all(r -> 3.5 < r < 4.5, ratios)          # the difference's own error, O(δ²)
    @test worst < 1e-8                             # 3.6e−9: the difference's error
    @test all(>(1e-3), controls)
    # The closed form's curl is the potential's, by differences.
    x = SVector(3.0, -2.0, 5.0)
    e(j) = SVector(ntuple(k -> k == j ? 1e-5 : 0.0, 3))
    J = hcat(((dipole_potential(d, x + e(j)) - dipole_potential(d, x - e(j))) / 2e-5 for j in 1:3)...)
    @test isapprox(SVector(J[3, 2] - J[2, 3], J[1, 3] - J[3, 1], J[2, 1] - J[1, 2]),
                   dipole_curl(d, x); rtol=1e-8)
    # The series below `x = 1/4` and the closed form above meet there, each within its own
    # error of the exact `S`: the closed form's cancellation costs `3ε/x²` (1.1e−14) in `S`.
    for x in (prevfloat(0.25), 0.25, 0.1, 0.5)
        S, dS = MT.dipole_S(x)
        Sx, dSx = setprecision(BigFloat, 256) do
            y = big(x)
            L = log1p(-y) + y + y^2 / 2
            -L / y^3, inv(y * (1 - y)) + 3 * L / y^4
        end
        @test isapprox(S, Sx; rtol=1.2e-14) && isapprox(dS, dSx; rtol=1e-13)
    end
    # Far away it is the flat dipole `μ/r̄³`.
    a, _ = exterior_dipole(d.M, 1e12)
    @test isapprox(a, 1e-18; rtol=1e-5)
    @test isbits(w) && isbits(MT_CASE.model)
end

@testset "The interior continues the dipole to second order at the surface, at the stated B_c" begin
    # Guards `stellar_dipole`: a mismatch of `a` or `da/du` at the surface is a jump of `B`
    # (a surface current no conductor holds there), a mismatch of the second derivative a
    # jump of the current where σ falls to zero; a wrong normalization another field.
    d = MT_CASE.fields.w.field
    u = d.u_s
    for δ in (1e-4, 1e-5)
        a₋, da₋ = MT.dipole_a(d, u - δ * u)
        a₊, da₊ = MT.dipole_a(d, u + δ * u)
        # Across `2δu`, a `C²` join differs by `O(δ)` in `a` and `a′`, with no `O(1)` jump in
        # `a″`: the one-sided slopes of `a′` agree to `O(δ)`.
        @test abs(a₊ - a₋) < 3 * δ * u * abs(da₋)
        @test abs(da₊ - da₋) < 3 * δ * u * abs(2 * d.c₂)
    end
    h = 1e-3 * u
    d2(f, v) = (f(v + h) - 2 * f(v) + f(v - h)) / h^2
    a′(v) = MT.dipole_a(d, v)[2]
    slope₋ = (a′(u - h) - a′(u - 2h)) / h
    slope₊ = (a′(u + 2h) - a′(u + h)) / h
    @info "Interior field: c₀, c₁, c₂ = $(mt3.((d.c₀, d.c₁, d.c₂))); a″ at the surface " *
          "$(mt3(slope₋)) inside, $(mt3(slope₊)) outside; μ = $(mt3(d.μ))"
    @test isapprox(slope₋, slope₊; rtol=1e-2)
    @test isapprox(slope₋, 2 * d.c₂; rtol=1e-2)
    m = point_metric(MT_CASE.provider, 0.0, SVector(0.0, 0.0, 0.0))
    @test isapprox(dipole_curl(d, SVector(0.0, 0.0, 0.0)) / m.sqrtγ, SVector(0.0, 0.0, 1e-4);
                   rtol=1e-14)
    @test_throws ArgumentError magnetized_tov_case(; σ₀=0, μ_max=10)
    @test_throws UndefKeywordError magnetized_tov_case(; σ₀=1e6)
end

@testset "The confined field is Duez et al.'s, at GRaM-X's central field, and zero outside P_cut" begin
    # Guards `confined_field` (step 12, after review): the interior-only field of Duez et al.
    # (2006) that Dionysopoulou et al. (2013) and GRaM-X (Azizi et al. 2025, Eq. 60) evolve. A
    # wrong `dP/du` (the chain `ρ dh/du`) breaks its curl; a wrong normalization another star;
    # a field beyond `P_cut` is no longer confined. GRaM-X's `A_φ = ϖ² max[A_b(P − P_cut), 0]²`
    # at `A_b = 1.58`, `P_cut = 0.04 P_c` is `Bᶻ = 4.26e−8` at the centre here, its quoted
    # `B_c ≈ 4.3e−8`.
    c = magnetized_tov_case(Float64; σ₀=100, μ_max=10, field=:confined, ρ_cut=1e-10, power=2,
                            B_c=1.0, L=12, roots=3)
    f = c.fields.w.field
    m = c.fields.w.star.metric
    ψ_c, α_c = MT.tov_potentials(m, 0.0)
    P_c = MT.polytrope_state(m.eq, m.α_s / α_c).p
    @test isapprox(f.P_cut, 0.04 * P_c; rtol=1e-15)
    B_gramx = 2 * 1.58^2 * (P_c - f.P_cut)^2 / ψ_c^6
    @info "Confined field: P_c = $(mt3(P_c)), P_cut = $(mt3(f.P_cut)); GRaM-X's A_b = 1.58 " *
          "is B_c = $(mt3(B_gramx))"
    @test isapprox(B_gramx, 4.3e-8; rtol=0.02)
    mc = point_metric(c.provider, 0.0, SVector(0.0, 0.0, 0.0))
    @test isapprox(MT.field_curl(f, m, SVector(0.0, 0.0, 0.0)) / mc.sqrtγ,
                   SVector(0.0, 0.0, 1.0); rtol=1e-14)
    # Zero where `P ≤ P_cut` (`r̄ ≳ 6.6` here) and outside the star, nonzero inside.
    @test MT.field_a(f, m, 4.0) != (0.0, 0.0)
    @test all(r -> MT.field_a(f, m, r^2) == (0.0, 0.0), (6.8, 7.5, 8.0, 8.2, 12.0))
    # The closed-form curl is the potential's, by differences.
    x = SVector(2.0, -1.5, 3.0)
    e(j) = SVector(ntuple(k -> k == j ? 1e-5 : 0.0, 3))
    A(y) = MT.field_potential(f, m, y)
    J = hcat(((A(x + e(j)) - A(x - e(j))) / 2e-5 for j in 1:3)...)
    @test isapprox(SVector(J[3, 2] - J[2, 3], J[1, 3] - J[3, 1], J[2, 1] - J[1, 2]),
                   MT.field_curl(f, m, x); rtol=1e-8)
    @test isbits(c.fields.w)
    @test_throws ArgumentError magnetized_tov_case(; σ₀=1, μ_max=10, field=:quadrupole)
end

# A stand-in for a device: its arrays are a pointer and a length, `isbits` as a kernel's are.
struct MTDevice <: Backend end
struct MTTable{T} <: AbstractVector{T}
    ptr::Ptr{T}
    n::Int
end
Base.size(a::MTTable) = (a.n,)
Base.getindex(a::MTTable, i::Int) = (checkbounds(a, i); unsafe_load(a.ptr, i))
const MT_UPLOADED = Any[]                            # what the pointers point at
function MT.Adapt.adapt_storage(::MTDevice, a::Vector)
    push!(MT_UPLOADED, a)
    return MTTable(pointer(a), length(a))
end

@testset "A star's tables reach a device as arrays, outside every kernel argument" begin
    # Guards `case_on` and the stars' `Adapt` rules: with its 129-knot tables by value the
    # star's callbacks are over the 4096 bytes Metal allows an argument, and every run of a
    # star there is refused at its initial data. The quick tier's device run is the
    # wave's, which holds no table, so nothing before the full tier would show it. The
    # moving star's metric holds its tables inside SpacetimeMetrics' `translate` and `boost`,
    # which `adapt_metric` (`src/metric.jl`) walks.
    for case in (tov_case(Float32; L=12, roots=3),
                 tov_case(Float32; L=12, roots=3, chart=:harmonic, offset=(-1, 0, 0),
                          velocity=(0.13, 0, 0)),
                 magnetized_tov_case(Float32; σ₀=1e6, μ_max=10, L=12, roots=3),
                 magnetized_tov_case(Float32; σ₀=1e6, μ_max=10, L=12, roots=3,
                                     field=:confined))
        @test sizeof(case.fields) > 4096             # what the upload is for
        dev = MT.case_on(MTDevice(), case)
        hooks = MT.case_boundary(dev)
        W = MT.primitive_boundary(hooks[1]; kinked=true, potential=dev.potential)
        for arg in (dev.fields, dev.potential, dev.provider,
                    map(h -> MT.DirichletAt(h, 0.0f0), (hooks..., W))...)
            @test isbits(arg) && sizeof(arg) < 1024
            @test MT.Adapt.adapt(MTDevice(), arg) === arg    # the rules drop nothing
        end
        for x in (SVector(3.0f0, -2.0f0, 1.0f0), SVector(9.0f0, 4.0f0, -5.0f0))
            @test dev.fields(x, 0.0f0) === case.fields(x, 0.0f0)
            @test dev.potential(x, 0.0f0) === case.potential(x, 0.0f0)
        end
    end
    @test MT.case_on(CPU(), MT_CASE) === MT_CASE
end

@testset "The squared density profile is the literature's, and power 1 is unchanged" begin
    # Guards `DensityProfile`'s `power` (step 12, after review): `σ₀ max(1 − cutoff ρ_atm/ρ,
    # 0)²` is Dionysopoulou et al. (2013, Eq. 50) and GRaM-X (Eq. 61) in `ρ`; its slope feeds
    # the stage solve's Newton Jacobian, so a wrong one costs iterations; `power = 1` must stay
    # the form every earlier step measured, bit for bit.
    prim(ρ) = ntuple(i -> i == MT.P_RHO ? ρ : 0.0, MT.NP)
    sq = DensityProfile(1e6, 1e-10, 1, 2)
    lin = DensityProfile(1e6, 1e-10, 2)
    for ρ in (2e-10, 1e-9, 1e-6, 1e-3)
        @test conductivity(sq, prim(ρ)) == 1e6 * (1 - 1e-10 / ρ)^2
        @test conductivity(lin, prim(ρ)) == 1e6 * (1 - 2 * 1e-10 / ρ)
        fd = (conductivity(sq, prim(ρ * (1 + 1e-4))) - conductivity(sq, prim(ρ * (1 - 1e-4)))) /
             (2e-4 * ρ)
        @test isapprox(MT.conductivity_slope(sq, prim(ρ)), fd; rtol=1e-5)  # the difference: 1.9e−6
    end
    @test conductivity(sq, prim(1e-10)) == 0 && MT.conductivity_slope(sq, prim(5e-11)) == 0
    @test lin.power == 1 && DensityProfile(1e6, 1e-10) == DensityProfile(1e6, 1e-10, 2, 1)
    @test_throws ArgumentError DensityProfile(1e6, 1e-10, 1, 0)
end

@testset "σ's threshold is a density: the same σ at ρ_min = 1e−10 and 1e−12" begin
    # Guards `magnetized_tov_case`'s `ρ_cut` (step 12, after review): the threshold belongs to
    # the gas outside the star, not to the atmosphere's floor, so changing `ρ_min` must leave
    # σ unchanged wherever the star is, and zero below `ρ_cut` in both atmospheres. A case
    # that scaled the threshold with `ρ_min` again would cut σ at `10⁻⁸` here. And the
    # default must be bit for bit the `cutoff = 10⁴` at `ρ_min = 10⁻¹⁰` that the studies ran
    # (`CODE.md`, "Validation ladder" 6), so that their record stands without a rerun.
    c10 = magnetized_tov_case(Float64; σ₀=1e6, μ_max=10, L=12, roots=3, ρ_min=1e-10)
    c12 = magnetized_tov_case(Float64; σ₀=1e6, μ_max=10, L=12, roots=3, ρ_min=1e-12)
    studied = MagnetizationCutoff(DensityProfile(1e6, 1e-10, 10_000), 10.0)
    prim(ρ) = ntuple(i -> i == MT.P_RHO ? ρ : 0.0, MT.NP)
    function σ_ρ(c, model, x)
        ρ, _, _, _, _, B = MT.wave_fields(c.fields.w, x, 0.0)
        μ = MT.magnetization(point_metric(c.provider, 0.0, x), B, ρ)  # at rest, D = ρ
        return conductivity(model, prim(ρ), μ), ρ
    end
    pts = [SVector(x, y, z) for x in -12.0:1.0:12.0, y in -12.0:1.0:12.0, z in -12.0:1.0:12.0]
    same = studied_same = conducting = cut = differ = differ_cut = 0
    for x in pts
        (σ10, ρ10), (σ12, ρ12) = σ_ρ(c10, c10.model, x), σ_ρ(c12, c12.model, x)
        same += σ10 === σ12
        studied_same += σ10 === σ_ρ(c10, studied, x)[1]
        conducting += σ10 > 0
        cut += ρ10 ≤ 1e-6 && ρ12 ≤ 1e-6 && σ10 == 0 && σ12 == 0
        differ += ρ10 != ρ12                    # the two atmospheres
        differ_cut += ρ10 != ρ12 && σ10 == σ12 == 0
    end
    @info "σ's threshold: of $(length(pts)) points, σ the same at both ρ_min at $same, as " *
          "the studies' at $studied_same; $conducting conducting, $cut cut below ρ_cut, " *
          "of which $differ in the atmosphere"
    @test same == studied_same == length(pts)
    @test differ > 0 && differ_cut == differ
    @test conducting > 0 && cut > 0 && conducting + cut == length(pts)
    @test DensityProfile(1e6; ρ_cut=1e-6) == DensityProfile(1e6, 1e-6, 1, 1)
    @test DensityProfile(1e6; ρ_cut=1e-10, power=2) == DensityProfile(1e6, 1e-10, 1, 2)
    @test_throws ArgumentError magnetized_tov_case(; σ₀=1e6, μ_max=10, ρ_cut=0)
end

# The suite's run: `h = 1`, MC, to `t = 2M`, with the initial profile on the same mesh.
mt_run(N) = computed_once((:magnetized_tov, N)) do
    r = evolve!(MT_CASE, Val(3); N, t_end=2, chunk=2, limiter=:mc)
    u0 = exact_state(r.p, MT_CASE, 0.0)
    prof0 = cell_profile(r.p, u0, 0.0)
    prof = cell_profile(r.p, r.u, r.t)
    (; r, u0, prof0, prof, divB0=max_div_B(r.p, u0, 0.0), divB=max_div_B(r.p, r.u, r.t))
end

const MT_R̄ = MT_CASE.fields.w.star.metric.R̄

@tier :gate @testset "The magnetized star keeps ∇·B at round-off, E·B small inside and its rest mass" begin
    # Guards the case on the scheme: `B` from the curl of `A` is divergence-free on every
    # cell whatever `A` holds; inside the conductor the field is frozen into a star at rest,
    # so `E·B` is the scheme's error (zero in the continuum); the rest mass changes by
    # exactly what the reset injects. Measured at `h = 1`, `t = 2M`: `∇·B` 1.9e−16;
    # `Σ|E·B|/ΣB²` inside 9.3e−5, `|E|/|B|` 1.1e−2; the field outside `R̄` within 1.2% of
    # the initial one. Both inside numbers are the default tableau's: SSP3(4,3,3) ends
    # each step with `𝔈` `−0.2844 Δt f` off the stage equilibrium ("The partition" in
    # `CODE.md`), and under ARS(4,4,3) they are 2.9e−9 and 1.9e−3 (this file's last
    # testset; the review of 2026-11-24). They do not measure the star's spatial truncation.
    run = mt_run(8)
    r = run.r
    fd = field_diagnostics(run.prof; radius=MT_R̄)
    fd0 = field_diagnostics(run.prof0; radius=MT_R̄)
    dr = field_drift(run.prof, run.prof0; radius=MT_R̄)
    M0 = r.totals0[1]
    ΔM = conserved_totals(r.p, r.u)[1] - M0
    injected = sum(c -> c.tally.injected_D, r.chunks)
    @info "Magnetized star, h = 1, t = 2M: ∇·B $(mt3(run.divB0)) → $(mt3(run.divB)); field " *
          "energy inside $(mt3(fd0.energy_in)) → $(mt3(fd.energy_in)), outside " *
          "$(mt3(fd0.energy_out)) → $(mt3(fd.energy_out)); E·B inside $(mt3(fd.EB_in)), " *
          "|E|/|B| $(mt3(fd.E_in)); drift inside $(mt3(dr.inside)), outside " *
          "$(mt3(dr.outside)); charge $(mt3(fd.q_in)) / $(mt3(fd.q_out)); trigger " *
          "$(fd.trigger_in)/$(fd.trigger_out), repaired $(fd.repaired_in)/$(fd.repaired_out); " *
          "rest mass change $(ΔM), injected $(injected); $(r.nsteps) steps"
    @test run.divB0 < 1e-14 && run.divB < 1e-14
    @test fd0.EB_in == 0 && fd0.E_in == 0
    # Held to the measured values (1.684e−2 and 1.209e−2 for the drift, +0.46% for the
    # energy outside) rather than below loose bounds, so that a wrong force or field
    # update shows (the review of 2026-11-24).
    @test isapprox(fd.EB_in, 9.27e-5; rtol=0.1)
    @test isapprox(fd.E_in, 1.103e-2; rtol=0.1)
    @test isapprox(dr.inside, 1.684e-2; rtol=0.1) && isapprox(dr.outside, 1.209e-2; rtol=0.1)
    @test abs((fd.energy_out - fd0.energy_out) / fd0.energy_out - 4.58e-3) < 1e-3
    @test abs(ΔM - injected) < 1e-14 * M0
    # Inside the star no recovery is repaired and none is where the fields' energy
    # exceeds the fluid's.
    @test fd.trigger_in == 0 && fd.repaired_in == 0
end

@tier :gate @testset "The stage solve's outcome map: the star by fixed point, fallbacks just outside it" begin
    # Guards the stiff interior and records the map rung 6 asks for (`ohm_map`): inside the
    # surface every stage converges by the fixed point, with no fallback and no repair; the
    # lagged-velocity fallback (flagged, `OHM_FALLBACK`, its state repaired by the policy)
    # appears only outside it, in the cells the star's surface spreads into, cold matter
    # whose energy is a small part of the field's. Measured at `h = 1`, `t ≤ 2M`, with the
    # case's `ρ_cut = 10⁻⁶`: inside, 127232 stages, all fixed point; outside, 2032 fallbacks
    # of 646912 stages (0.31%), 95.6% at `σ = 0`. With `DensityProfile`'s own `cutoff = 2`
    # the fallbacks outside were 18920 (2.9%) (`CODE.md`, "Validation ladder" 6).
    run = mt_run(8)
    region(x) = sum(abs2, x) < MT_R̄^2 ? 1 : 2
    mp = ohm_map(run.r.p, region, 2)
    stages(e) = sum(e.bits[1:5])
    @info "Outcome map (inside R̄, outside): " *
          join(("$(e.cells) cells, $(stages(e)) stages, bits $(e.bits), policy $(e.policy)"
                for e in mp), "; ")
    inside, outside = mp
    @test inside.bits[3] == stages(inside) > 0 && inside.policy == 0 && inside.resets == 0
    @test all(iszero, inside.bits[[1, 2, 4, 5, 6, 7, 8, 9]])
    @test outside.bits[1] ≥ 0.9 * stages(outside)  # the exterior is electrovacuum
    @test 0 < outside.bits[5] ≤ 0.01 * stages(outside)
    @test outside.bits[9] == outside.bits[5]        # every fallback's state is repaired
end

@tier :full @testset "The exterior dipole stays the initial field, its drift converging at second order" begin
    # Guards the claim of rung 6 (the plan's step 12): the field outside the star is a static
    # vacuum solution, so it moves only by the scheme's truncation error, which converges.
    # `h = 1` and `1/2` to `t = 2M`; measured on the laptop: the drift outside `R̄` 1.21e−2,
    # 3.54e−3 (rate 1.77), in the shell `R̄ + 1 … 11` 1.43e−2, 4.35e−3 (1.72), inside
    # 1.68e−2, 4.17e−3 (2.01); `E·B` inside 9.3e−5, 1.7e−5 (2.45); `|E|/|B|` inside 1.1e−2,
    # 5.7e−3 (0.95). The last two are the tableau's offset of `𝔈`, which is `O(Δt)` with
    # `Δt ∝ h` (the next testset), not the star's velocity. The studies' box to 50 M is
    # `CODE.md`'s ("Validation ladder" 6).
    runs = (mt_run(8), mt_run(16))
    drift = [field_drift(x.prof, x.prof0; radius=MT_R̄) for x in runs]
    shell = [field_drift(x.prof, x.prof0; radius=MT_R̄ + 1, outer=11) for x in runs]
    fds = [field_diagnostics(x.prof; radius=MT_R̄) for x in runs]
    rate(a, b) = log2(a / b)
    rates = (; outside=rate(drift[1].outside, drift[2].outside),
             shell=rate(shell[1].outside, shell[2].outside),
             inside=rate(drift[1].inside, drift[2].inside),
             EB=rate(fds[1].EB_in, fds[2].EB_in), E=rate(fds[1].E_in, fds[2].E_in))
    @info "Magnetized star, h = 1 → 1/2 at t = 2M: drift outside " *
          "$(mt3.(getfield.(drift, :outside))), shell $(mt3.(getfield.(shell, :outside))), " *
          "inside $(mt3.(getfield.(drift, :inside))); E·B $(mt3.(getfield.(fds, :EB_in))), " *
          "|E|/|B| $(mt3.(getfield.(fds, :E_in))); rates $(map(x -> round(x; digits=2), rates))"
    @test rates.outside ≥ 1.7 && rates.shell ≥ 1.7 && rates.inside ≥ 1.8
    @test rates.EB ≥ 2.0
    @test runs[2].divB < 1e-14
end

@tier :full @testset "Under ARS(4,4,3) the star's E is ideal inside: the default's E·B and |E|/|B| are SSP3(4,3,3)'s offset" begin
    # Guards the attribution of the two inside numbers above: SSP3(4,3,3) is not stiffly
    # accurate, so each step leaves `𝔈` `−0.2844 Δt f` off the stage's equilibrium, where
    # `f` is mostly `∇ × (αB)` ("The partition" in `CODE.md`); ARS(4,4,3) is, and lands on
    # it. The same run (`h = 1`, `t = 2M`) under both: if the inside `E·B` were the star's
    # spatial truncation, the tableau would not change it. Measured: `Σ|E·B|/ΣB²` inside
    # 2.92e−9 under ARS(4,4,3) against 9.27e−5, `|E|/|B|` 1.92e−3 against 1.10e−2, while the
    # field's drift inside is the same to three digits (1.684e−2): that one is spatial
    # (found by the review of 2026-11-24).
    ssp = mt_run(8)
    r = evolve!(MT_CASE, Val(3); N=8, t_end=2, chunk=2, limiter=:mc, tableau=IRK.ARS443())
    fd = field_diagnostics(cell_profile(r.p, r.u, r.t); radius=MT_R̄)
    fds = field_diagnostics(ssp.prof; radius=MT_R̄)
    @info "Magnetized star, h = 1, t = 2M: E·B inside $(mt3(fds.EB_in)) (SSP3(4,3,3)), " *
          "$(mt3(fd.EB_in)) (ARS(4,4,3)); |E|/|B| inside $(mt3(fds.E_in)), $(mt3(fd.E_in))"
    @test r.nsteps == ssp.r.nsteps
    @test fd.EB_in < 3.5e-9 && fd.E_in < 2.2e-3
    @test fd.EB_in < 1e-3 * fds.EB_in && fd.E_in < fds.E_in / 4
end
