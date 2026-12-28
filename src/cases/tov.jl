# Rung 4: the TOV star in the Cowling approximation ("Validation ladder" 4 in
# `CODE.md`; step 10 of the plan in `HISTORY.md`). The polytrope `K = 100`, `Γ = 2`,
# `ρ_c = 1.28·10⁻³` (`M = 1.400`, the standard model of Font et al. 2002) at
# rest on its own frozen metric, `Analytic(TOVMetric)` (`src/tov.jl`), with no
# field: `A = 0`, `Φ̃ = 0`, `E = B = 0` under `IdealConductor`, so the matter
# is pure hydrodynamics and the potentials stay zero.
#
# **The gas** (proposed in step 10). `IdealGasEOS` with `K_ref = K` and the
# entropy window centred on `s_ref`, so that the star's `polytropic_entropy` is
# `s_ref` exactly and the atmosphere's `s_atm` — `recovery_options`' midpoint
# of the window — is the star's entropy: the atmosphere is the star's
# polytrope at `ρ_min`, and a cell that the reset puts there is on the star's
# isentrope. The window `s_ref ± 2` admits `K` within a factor `e²` of the
# star's, room for the surface's shock heating.
#
# **The exterior.** Outside the surface, and wherever the polytrope's density
# is below `ρ_min` near it, the initial data is the atmosphere at rest
# (`ρ_min`, `s_ref`), the state `atmosphere_prim` gives, so that the reset
# finds the exterior already where it would put it. The box `[−L, L]³` has
# Dirichlet faces from the same static data; with `A = 0` the potentials'
# hook is absolute (`static_potential = true`, option 1 of "Boundaries";
# decided by Erik 2026-11-03 for a static star).
#
# **The perturbation** (proposed in step 11, to excite the overtones; "Validation
# ladder" 5 in `CODE.md`). `δv = (a₁, a₂, a₃)` starts the star moving in its radial
# modes F, H1 and H2, mode `n` with the amplitude `aₙ` in `ρ_c/ρ_c`, at the phase of zero
# displacement: the velocity is the modes' eigenfunctions from linear perturbation
# theory (`src/tov_pulsation.jl`), coupled or Cowling as `δv_modes` says, inside the
# star, and nothing outside it, so the Dirichlet faces keep the static exterior. The
# density, the entropy and the metric stay the static star's, so the momentum
# constraint is violated by `8π S_i`. The default `(0, 0, 0)` branches to the star at
# rest.
#
# **The chart and the motion.** `chart = :harmonic` puts the same star into harmonic
# coordinates (`src/tov_harmonic.jl`), and `offset` and `velocity` place and move it
# (`src/cases/moving_star.jl`); the defaults are the star above, bit for bit.

"""
    TOVStar{T,M}

The data of the Cowling TOV case, `isbits` as built: the star's [`TOVMetric`](@ref) or
[`HarmonicTOVMetric`](@ref), the provider that serves it to the scheme, the star's entropy
`s`, the electron fraction `Yₑ`, the atmosphere's density `ρ_atm`, and `δv`, the Chebyshev
coefficients in `2r̄²/R̄² − 1` of the initial velocity's `vⁱ/xⁱ` inside the star
([`tov_mode_velocity`](@ref)). On a device the metric's tables are arrays there
([`case_on`](@ref)), one copy for the metric and the provider. See `src/cases/tov.jl`.
"""
struct TOVStar{T,M<:AbstractTOVMetric{T}}
    metric::M
    provider::Analytic{M}
    s::T
    Yₑ::T
    ρ_atm::T
    δv::SVector{TOV_NCHEB,T}
end

function Adapt.adapt_structure(to, w::TOVStar)
    m = Adapt.adapt(to, w.metric)
    return TOVStar(m, Analytic(m), w.s, w.Yₑ, w.ρ_atm, w.δv)
end

@inline function wave_fields(w::TOVStar, x::SVector{3,T}, t::T) where {T}
    r² = x[1]^2 + x[2]^2 + x[3]^2
    ρ = tov_density(w.metric, r²)
    z = zero(SVector{3,T})
    return max(ρ, w.ρ_atm), tov_velocity(w, x, r²), w.s, w.Yₑ, z, z
end

# The perturbation's velocity at `x`, `r² = |x|²`: zero for the star at rest and
# outside the surface (branches, so the star at rest is bit for bit).
@inline function tov_velocity(w::TOVStar, x::SVector{3,T}, r²::T) where {T}
    R̄² = w.metric.R̄^2
    (iszero(w.δv) || r² ≥ R̄²) && return zero(SVector{3,T})
    return chebyshev_sum(w.δv, 2 * r² / R̄² - 1) * x
end

@inline wave_potential(::TOVStar, x::SVector{3,T}, t::T) where {T} = zero(SVector{3,T}), zero(T)

"""
    tov_gas(T; K = 100, Γ = 2, s_ref = 5) -> IdealGasEOS{T}

The star's ideal gas in geometric units: `p = K ρ^Γ` at `s = s_ref`, the
entropy window `s_ref ± 2`, densities `(10⁻¹⁴, 1)`, `Yₑ ∈ (0.05, 0.6)`
(`src/cases/tov.jl`).
"""
tov_gas(::Type{T}; K=100, Γ=2, s_ref=5) where {T} =
    EntropyEOS.IdealGasEOS{T}(; Γ=T(Γ), K_ref=T(K), s_ref=T(s_ref),
                              s_window=(T(s_ref) - 2, T(s_ref) + 2),
                              ρ_bounds=(T(1e-14), one(T)), yₑ_bounds=(T(0.05), T(0.6)))

"""
    tov_case([T]; K = 100, Γ = 2, ρ_c = 1.28e-3, L = 24, roots = 4, ρ_min = 1e-10,
             NK = 129, steps = 4000, δv = (0, 0, 0), δv_modes = nothing,
             chart = :isotropic, offset = (0, 0, 0), velocity = (0, 0, 0))

The TOV star in the Cowling approximation ("Validation ladder" 4 in
`CODE.md`) as a three-dimensional [`MHDCase`](@ref): the polytrope `p = K ρ^Γ`
of central density `ρ_c` ([`tov_solve`](@ref) with `steps` RK4 steps), at rest
on its own metric, `Analytic(TOVMetric)` with `NK` knots, in the closed box
`[−L, L]³` of `roots³` root blocks with Dirichlet faces from the static
exterior, the atmosphere at `ρ_min` on the star's isentrope outside
([`tov_gas`](@ref)), and no field (`IdealConductor`, `A = 0`, `Φ̃ = 0`). The
static refinement around the star is [`tov_boxes!`](@ref): on the default
box, whose root blocks are `12` wide, its first level covers `[−12, 12]³`, a
coarse-fine face outside the surface at `R̄ = 8.1` (on `[−16, 16]³` with two
roots it would refine every block). The case's data
is `case.fields.w`, a [`TOVStar`](@ref); its solution is `TOVMetric`'s. `L` may be one
half-length per dimension, `[−L₁, L₁] × [−L₂, L₂] × [−L₃, L₃]`, with one root count each.

`chart = :harmonic` is the same star in harmonic coordinates
([`HarmonicTOVMetric`](@ref)), in which `□xᵃ = 0`. `velocity` moves the star, its centre at
`offset + velocity t`, on its own boosted metric, exactly at every `t`: the case's data is
then a [`MovingStar`](@ref) around the [`TOVStar`](@ref), the faces' hooks and the metric
follow it, and the atmosphere is at rest with respect to the grid's normal observer
(`src/cases/moving_star.jl`). The box must hold the star for as long as the run lasts, and
[`tov_boxes!`](@ref) needs the run's `t_end`.

`δv = (a₁, a₂, a₃)` starts the star moving in its radial modes F, H1 and H2, mode `n`
with the amplitude `aₙ` in `ρ_c/ρ_c` (`aₙ > 0` expands the centre first), at the phase of
zero displacement (proposed in step 11, to excite the overtones; `src/cases/tov.jl`).
The velocity is the modes' eigenfunctions, `δv_modes = :coupled` with the metric
perturbed or `:cowling` with it fixed ([`tov_radial_modes`](@ref)); it has no default,
and is needed only when `δv` is not zero. The solution is then the initial data only,
not a static star.
"""
function tov_case(::Type{T}=Float64; K=100, Γ=2, ρ_c=1.28e-3, L=24, roots=4,
                  ρ_min=1e-10, NK::Integer=129, steps::Integer=4000,
                  δv=(0, 0, 0), δv_modes=nothing, chart::Symbol=:isotropic,
                  offset=(0, 0, 0), velocity=(0, 0, 0)) where {T}
    sol = tov_solve(T; K, Γ, ρ_c, steps)
    0 < T(ρ_min) < T(ρ_c) || throw(ArgumentError(
        "the atmosphere's density must lie below the star's central density, got " *
        "ρ_min = $ρ_min, ρ_c = $ρ_c."))
    chart === :isotropic || all(iszero, δv) || throw(ArgumentError(
        "the modes' velocity δv is in isotropic coordinates; a perturbed star needs " *
        "chart = :isotropic, got :$chart."))
    eos = tov_gas(T; K, Γ)
    m = TOVMetric(sol; NK, chart)
    rec = recovery_options(eos, T(ρ_min))
    s = EntropyEOS.polytropic_entropy(eos, T(K))
    w0 = TOVStar(m, Analytic(m), s, T(1 // 2), T(ρ_min),
                 SVector{TOV_NCHEB,T}(tov_case_velocity(sol, δv, δv_modes; K, Γ, ρ_c, steps)))
    w, prov = moving_star(w0, offset, velocity)
    return MHDCase(T, Val(3); fields=WaveFields(w), potential=star_potential(w), eos=eos,
                   rec..., model=IdealConductor(), provider=prov, periodic=false,
                   extents=star_extents(T, L, w), roots=roots, static_potential=true)
end

# The Chebyshev coefficients of the perturbation's `vⁱ/xⁱ`, zero for the star at rest; the
# modes are solved in `Float64` whatever `T` is.
function tov_case_velocity(sol::TOVSolution{T}, δv, δv_modes; K, Γ, ρ_c, steps) where {T}
    length(δv) == 3 || throw(ArgumentError(
        "δv holds the amplitudes of the modes F, H1 and H2; got $(length(δv)) values."))
    all(iszero, δv) && return zero(SVector{TOV_NCHEB,Float64})
    δv_modes in (:coupled, :cowling) || throw(ArgumentError(
        "a perturbed star needs δv_modes = :coupled or :cowling, the eigenfunctions with " *
        "the metric perturbed or fixed, to match the run's spacetime; got $δv_modes."))
    sol64 = T === Float64 ? sol : tov_solve(Float64; K, Γ, ρ_c, steps)
    return tov_mode_velocity(sol64, Float64.(Tuple(δv)); cowling=δv_modes === :cowling)
end

"""
    tov_boxes!(forest, case; levels = 1, half_width = 5R̄/4, t_end = nothing) -> forest

The Cowling star's static refinement: `levels` times, every leaf that meets
the cube `[−half_width, half_width]³` around the star (`R̄` its isotropic
radius) and is coarser than the level being made is refined, and the forest
rebalanced, so that the whole star and its surface lie on the finest level. The case is
[`tov_case`](@ref)'s or [`magnetized_tov_case`](@ref)'s.
For `evolve!`'s `refine`: `refine = f -> tov_boxes!(f, case; levels = 2)`.

A moving star ([`MovingStar`](@ref)) gets static boxes that hold its whole path: a leaf
refines where it meets the cube around the star's centre `offset + velocity t` at any `t` in
`[0, t_end]`, the volume the cube sweeps, so a diagonal path refines along the diagonal and
not its bounding box. `t_end` has no default then, and a path whose star leaves a brick's box
is refused.

On a forest of patches (`layout`, the case's by default; step 29, "Refinement on a ball"
in `CODE.md`) the cube is in physical coordinates through the affine patch's map, and
only the blocks of an affine patch refine. A block that would refine and lies on its
patch's face is refused, saying why: every such face of a ball is glued, and TreeAMR keeps
every block within reach of a glue at one level, so the mesh would not be the one asked
for. The margin a box keeps from the cube's faces is TreeAMR's reach from the shells too,
`G` times their radial spacing at the cube, which TreeAMR checks when the schedules are
built.
"""
function tov_boxes!(forest::Forest{3,T}, case::MHDCase; levels::Integer=1,
                    half_width=5 * star_metric(case.fields.w).R̄ / 4,
                    layout=case.layout, t_end=nothing) where {T}
    a = T(half_width)
    path = star_path(T, case, layout, t_end)
    for ℓ in 1:levels
        ks = [k for k in forest.leaves
              if level(k) < ℓ && box_meets(T, forest, layout, k, a, path)]
        layout === nothing || foreach(k -> check_box_block(forest, k, a), ks)
        refine!(forest, ks)
        balance!(forest)
    end
    return forest
end

# The path `(x₀, v, t_end)` of the star's centre that the boxes hold; at rest, a point.
function star_path(::Type{T}, case, layout, t_end) where {T}
    w = case.fields.w
    x₀, v = SVector{3,T}(star_position(w, 0)), SVector{3,T}(star_velocity(w))
    iszero(v) && return x₀, v, zero(T)
    t_end === nothing && throw(ArgumentError(
        "the boxes of a moving star hold its path, so tov_boxes! needs the run's t_end " *
        "(velocity = $(Tuple(v)))."))
    t_end ≥ 0 || throw(ArgumentError("t_end must not be negative, got $t_end."))
    x₁, R̄ = x₀ + T(t_end) * v, T(star_metric(w).R̄)
    layout === nothing &&
        !all(d -> case.extents[d][1] < x₁[d] - R̄ && x₁[d] + R̄ < case.extents[d][2], 1:3) &&
        throw(ArgumentError(
            "the star, of radius $R̄, leaves the box $(case.extents) by t_end = $t_end, " *
            "where its centre is at $(Tuple(x₁))."))
    return x₀, v, T(t_end)
end

# Whether leaf `k` meets the cube `[−a, a]³` around a point of the star's path: on a brick by
# its extent; on a layout only on an affine patch, its logical extent mapped by `affine_map`.
box_meets(::Type{T}, forest, ::Nothing, k, a, path) where {T} =
    path_meets(block_extent(T, forest, k), a, path)
function box_meets(::Type{T}, forest, layout, k, a, path) where {T}
    q = patch(forest, k)
    TreeMultiPatch.affine_patch(layout, q) || return false
    o, s = TreeMultiPatch.affine_map(layout, q)
    ext = block_extent(T, forest, k)
    return path_meets(ntuple(d -> (T(o[d]) + T(s) * ext[d][1], T(o[d]) + T(s) * ext[d][2]),
                             Val(3)), a, path)
end

# Whether the open cube of half-width `a` around `x₀ + v t` meets the box `ext` at some `t` in
# `[0, t_end]`: along each dimension the two overlap for an open interval of `t`, and the
# intervals have a time in common.
function path_meets(ext, a::T, (x₀, v, t_end)) where {T}
    lo, hi = zero(T), t_end
    for d in 1:3
        e₋, e₊ = ext[d][1] - a, ext[d][2] + a        # where the centre may be
        if v[d] == 0
            e₋ < x₀[d] < e₊ || return false
        else
            t₋, t₊ = minmax((e₋ - x₀[d]) / v[d], (e₊ - x₀[d]) / v[d])
            # An interval's ends are outside it: a path that only touches is no meeting.
            t₋ < t_end && t₊ > 0 || return false
            lo, hi = max(lo, t₋), min(hi, t₊)
        end
    end
    return lo < hi || (lo == hi == 0 && t_end == 0)
end

# Refuse a box that would refine a leaf on its patch's face: a face with no leaf across it
# in the same patch, glued or outer.
function check_box_block(forest::Forest{D}, k, a) where {D}
    q = patch(forest, k)
    for d in 1:D, σ in (-1, 1)
        nbs = neighbor_keys(forest, k, ntuple(e -> e == d ? σ : 0, Val(D)))
        (isempty(nbs) || any(nb -> patch(forest, nb) != q, nbs)) || continue
        throw(ArgumentError(
            "the box [−$a, $a]³ reaches leaf $k of patch $q, which lies on its patch's " *
            "$(σ < 0 ? "low" : "high") face along dimension $d: TreeAMR keeps every block " *
            "within reach of a glue at one level, so it would drop the flag or refuse the " *
            "change, and the mesh would not be the one asked for; keep the box inside the " *
            "cube's margin (CODE.md, \"Refinement on a ball\")"))
    end
    return nothing
end
