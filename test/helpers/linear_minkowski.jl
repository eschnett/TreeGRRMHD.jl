# A metric for the tests only (2026-12-03): flat spacetime in linear coordinates, with a
# lapse, a shift and a spatial metric that are constant and none of them trivial, so that a
# uniform state is an exact solution while every shift and `γ_ij` term of the scheme is
# exercised. The Minkowski coordinates `(t̂, x̂)` are
#
#     t̂ = α t,    x̂ = Λ (x + β t),
#
# so that `ds² = −α² dt² + γ_ij (dxⁱ + βⁱ dt)(dxʲ + βʲ dt)` with `γ = ΛᵀΛ`: the lapse is
# `α`, the shift `βⁱ` and the spatial metric `ΛᵀΛ`, exactly the ADM form. `Λ` is not
# orthogonal, so `γ_ij` is not diagonal. The four-metric is the same constant matrix at
# every event, and every derivative of it (by automatic differentiation through `metric`)
# is zero, so `K_ij = 0` and the Christoffel symbols vanish.
#
# Why not `boost(Minkowski(), v)`: a Lorentz boost is an isometry of Minkowski, and the
# boosted metric is `η` again (`β` 6e−18, `γ − I` 6e−17), which steps 23–25 took for a
# shift (HISTORY.md, "Multi-patch domains", 2026-12-03).

using SpacetimeMetrics: SpacetimeMetrics
using StaticArrays: SMatrix, SVector

struct LinearMinkowski{T} <: SpacetimeMetrics.AbstractMetric
    g::SMatrix{4,4,T,16}
end

function LinearMinkowski(α::Real, Λ::SMatrix{3,3}, β::SVector{3})
    T = float(promote_type(typeof(α), eltype(Λ), eltype(β)))
    α > 0 || throw(ArgumentError("the lapse must be positive, got α = $α"))
    abs(TreeGRRMHD.det3(Λ)) > 0 ||
        throw(ArgumentError("Λ must be invertible: the coordinates would be degenerate"))
    γ = SMatrix{3,3,T}(Λ' * Λ)
    βl = γ * SVector{3,T}(β)
    gtt = -T(α)^2 + sum(SVector{3,T}(β) .* βl)
    g = SMatrix{4,4,T}(gtt, βl[1], βl[2], βl[3],
                       βl[1], γ[1, 1], γ[2, 1], γ[3, 1],
                       βl[2], γ[1, 2], γ[2, 2], γ[3, 2],
                       βl[3], γ[1, 3], γ[2, 3], γ[3, 3])
    return LinearMinkowski{T}(g)
end

Base.nameof(::LinearMinkowski) = "Minkowski metric in linear coordinates"

SpacetimeMetrics.metric(m::LinearMinkowski{T}, ::AbstractVector{S}) where {T,S} =
    SMatrix{4,4,promote_type(T, S)}(m.g)

# The tests' instance: `α = 0.8`, `β = (0.2, 0.15, −0.1)` (`|β| = 0.27`), and `γ_ij`
# with diagonal 1.2425, 0.89, 1.175 and off-diagonal 0.1, 0.2425, 0.035, its eigenvalues
# 0.86–1.47, `√γ = 1.1115`. `Λ` column by column.
const SHIFTED_FLAT = LinearMinkowski(0.8,
                                     SMatrix{3,3}(1.1, -0.1, 0.15,
                                                  0.2, 0.9, -0.2,
                                                  0.1, 0.25, 1.05),
                                     SVector(0.2, 0.15, -0.1))
