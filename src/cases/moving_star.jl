# A star in uniform motion ("The boosted star" in `CODE.md`): a static star of
# `src/cases/tov.jl` or `src/cases/tabulated_tov.jl` seen in a frame in which it moves at a
# constant velocity `v`, its centre at `offset + v t`. Exact at every `t`: a Lorentz boost of
# the coordinates is a change of coordinates, so the boosted metric and matter solve what the
# static ones do. In the harmonic chart (`src/tov_harmonic.jl`) the boosted coordinates are
# harmonic too, so the moving star solves the generalized harmonic system with no source.
#
# **The metric.** The star's frame `(T, X)` at the grid's `(t, x)` is `X = Λ(−v) (x − offset)`,
# `Λ(v)` the pure boost, and SpacetimeMetrics' `boost(m, w)` has the value `Λ(w) g(Λ(w) x)
# Λ(w)`: its star moves at `−w`. And a translation inside the boost would be the star frame's,
# contracted in the grid's. So the metric is
#
#     translate(boost(m, −velocity), (0, offset...)),
#
# whose star is centred at exactly `offset + velocity t` ([`moving_metric`](@ref)).
#
# **The matter.** `ρ`, `s` and `Yₑ` are scalars, read at `X`. The star's four-velocity, `u_A`
# from its own state in its own metric, goes to the grid as a one-form, `u_a = Λ(−v)^A_a u_A`;
# the normal observer's velocity is then `vⁱ = γ^{ij} u_j/W`, `W² = 1 + γ^{ij} u_i u_j`, which
# reads the grid's `γ_ij` and neither its lapse nor its shift.
#
# **The atmosphere** is at rest with respect to the grid's normal observer, `v = 0`, not to the
# star: that is the state the reset writes (EntropyEOS's `apply_policy`, "at rest"), so the
# exterior starts where the reset would put it, whatever `v` is. An atmosphere at rest in the
# star's frame has `D = W ρ_min`, which is below the reset's trigger, `1.01 ρ_min`, for `v`
# below 0.14 and above it beyond: the reset would replace the first and leave the second. So
# `fields` is exact in the star and not outside it, where the atmosphere accretes between
# resets, as the static star's does.
#
# **The fields** are zero, `A = 0`, `Φ̃ = 0`, `E = B = 0`, in every frame, so the potential is
# static and its hooks absolute. A magnetized star's would have to be boosted too: not here.

"""
    MovingStar{T,S}

The data of a star in uniform motion: the static `star` (a [`TOVStar`](@ref) or a
[`TabulatedTOVStar`](@ref)), in its own frame, its centre's position `offset` at `t = 0`, its
`velocity`, and `Λ`, the boost from the grid's frame to the star's. `isbits` as built; on a
device the star's tables are arrays there ([`case_on`](@ref)). See
`src/cases/moving_star.jl`.
"""
struct MovingStar{T,S}
    star::S
    offset::SVector{3,T}
    velocity::SVector{3,T}
    Λ::SMatrix{4,4,T,16}
end

Adapt.adapt_structure(to, w::MovingStar) =
    MovingStar(Adapt.adapt(to, w.star), w.offset, w.velocity, w.Λ)

star_metric(w::MovingStar) = star_metric(w.star)

"""
    star_position(w, t) -> SVector{3}

Where the centre of a case's star `w = case.fields.w` is at `t`: the origin for a star at
rest, `offset + velocity t` for a [`MovingStar`](@ref).
"""
star_position(w, t) = zero(SVector{3,typeof(star_metric(w).M)})
star_position(w::MovingStar{T}, t) where {T} = w.offset + T(t) * w.velocity

star_velocity(w) = zero(SVector{3,typeof(star_metric(w).M)})
star_velocity(w::MovingStar) = w.velocity

"""
    moving_metric(m, offset, velocity) -> SpacetimeMetrics.AbstractMetric

The metric `m`, static and centred at the origin, moving at `velocity` with its centre at
`offset + velocity t` (the sign and the order of SpacetimeMetrics' wrappers:
`src/cases/moving_star.jl`).
"""
function moving_metric(m::AbstractTOVMetric{T}, offset, velocity) where {T}
    o, v = SVector{3,T}(offset), SVector{3,T}(velocity)
    return SpacetimeMetrics.translate(SpacetimeMetrics.boost(m, -v),
                                      SVector{4,T}(zero(T), o[1], o[2], o[3]))
end

# A star's case data and provider where it stands and moves: the star itself where it is at
# rest at the origin, so that a case without `offset` and `velocity` is what it was.
function moving_star(w, offset, velocity)
    T = typeof(star_metric(w).M)
    length(offset) == 3 && length(velocity) == 3 || throw(ArgumentError(
        "a star's offset and velocity have three components, got $offset and $velocity."))
    o, v = SVector{3,T}(T.(Tuple(offset))...), SVector{3,T}(T.(Tuple(velocity))...)
    sum(abs2, v) < 1 || throw(ArgumentError(
        "a star moves slower than light, |velocity| < 1; got velocity = $velocity."))
    iszero(o) && iszero(v) && return w, w.provider
    metric = moving_metric(star_metric(w), o, v)
    return MovingStar(w, o, v, metric.metric.Λ), Analytic(metric)
end

@inline function wave_fields(w::MovingStar{T}, x::SVector{3,T}, t::T) where {T}
    d = x - w.offset
    X = w.Λ * SVector(t, d[1], d[2], d[3])
    ρ, v, s, Yₑ, _, _ = wave_fields(w.star, SVector(X[2], X[3], X[4]), X[1])
    z = zero(SVector{3,T})
    ρ > w.star.ρ_atm || return ρ, z, s, Yₑ, z, z     # the atmosphere, at rest in the grid
    g = SpacetimeMetrics.metric(star_metric(w.star), X)
    α, γ = sqrt(-g[1, 1]), spatial_block(g)          # the star's frame: static, no shift
    v_l = mul3(γ, v)
    W = inv(sqrt(one(T) - sum(v .* v_l)))
    u = w.Λ * SVector(-α * W, W * v_l[1], W * v_l[2], W * v_l[3])
    m = Metric3(one(T), z, spatial_block(w.Λ * g * w.Λ))    # for `γ^{ij}` alone
    u_l = SVector(u[2], u[3], u[4])
    u_u = mul3(m.γu, u_l)
    return ρ, u_u / sqrt(one(T) + sum(u_u .* u_l)), s, Yₑ, z, z
end

@inline spatial_block(g::SMatrix{4,4,T}) where {T} =
    SMatrix{3,3,T,9}(g[2, 2], g[3, 2], g[4, 2], g[2, 3], g[3, 3], g[4, 3], g[2, 4], g[3, 4],
                     g[4, 4])

# The potential's callback of a star's case. A moving star's holds nothing, not the star, whose
# tables a potential that is zero never reads: `W`'s hook on a layout with a kinked glue carries
# the fields and the potential both, and a kernel argument's size is a device's limit.
star_potential(w) = WavePotential(w)
star_potential(::MovingStar) = WavePotential(NoField())

struct NoField end
@inline wave_potential(::NoField, x::SVector{3,T}, t::T) where {T} = zero(SVector{3,T}), zero(T)

# The box of a star's case from `L`: a number for the cube `[−L, L]³`, or one half-length per
# dimension. It must hold the star where it starts; a boost only shortens it.
function star_extents(::Type{T}, L, w) where {T}
    Ls = L isa Tuple ? T.(L) : ntuple(_ -> T(L), Val(3))
    length(Ls) == 3 || throw(ArgumentError(
        "L is a number or one half-length per dimension, got $L."))
    R̄ = star_metric(w).R̄
    x = star_position(w, zero(T))
    all(d -> abs(x[d]) + R̄ < Ls[d], 1:3) || throw(ArgumentError(
        "the box [−L, L]³ must hold the star, whose radius in its chart is $R̄, centred at " *
        "$(Tuple(x)); got L = $L."))
    return ntuple(d -> (-Ls[d], Ls[d]), Val(3))
end

"""
    rest_mass_center(p::MHDProblem, u) -> (M₀, x̄)

The rest mass `M₀ = ∫ √γ D d³x` of the state `u` and its centre `x̄ = ∫ √γ D x d³x / M₀`, over
the owned cells with their volumes ([`conserved_totals`](@ref)'s sum). A moving star's is
`offset + velocity t` but for the atmosphere's share. Collective over MPI ranks.
"""
function rest_mass_center(p::MHDProblem{T,3}, u) where {T}
    U = p.sets[SEG_U]
    w = copy(stateview(u, p.sets, SEG_U))
    map_blocks!(moment_kernel!, U, statearray(w, U), p.origins, p.spacings, p.geometry,
                p.patches; workgroupsize=p.workgroupsize)
    w = cell_weighted(p, U, w)
    total(v) = mesh_mapreduce(identity, +, zero(T), U, w; vars=v,
                              weight=key -> geometry_spacing(p.geometry, T, U.forest, key)^3)
    M₀ = total(U_D)
    return M₀, SVector(ntuple(d -> total(U_S + d - 1), Val(3))) / M₀
end

# The first moments `√γ D x_d` into the momentum's slots of a copy of the state.
@kernel function moment_kernel!(w, @Const(origins), @Const(spacings), geom, patches)
    I = @index(Global, NTuple)                       # local, owned
    n, b = (I[1], I[2], I[3]), I[4]
    x = point_position(geom, patches, @inbounds(origins[b]), @inbounds(spacings[b]), n,
                       Val(cell_staggers(Val(3))), b)
    @inbounds for d in 1:3
        w[n..., U_S + d - 1, b] = w[n..., U_D, b] * x[d]
    end
end
