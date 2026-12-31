# The TOV star in harmonic coordinates ("The star in harmonic coordinates" in `CODE.md`):
# the solution of `src/tov.jl` in the chart whose four coordinates satisfy `□xᵃ = 0`, the
# contracted Christoffel symbols `Γᵃ = 0`. It solves the generalized harmonic system with no
# gauge source, and a boost, being linear, keeps its coordinates harmonic, so the boosted
# star is an exact moving solution (`src/cases/moving_star.jl`).
#
# **The chart.** The star is `ds² = −e^{2Φ} dt² + e^{2Λ} dr² + r² dΩ²` in the areal radius
# `r`; its `t` is harmonic already, and `Xⁱ = R(r) nⁱ` is where
#
#     d/dr (r² e^{Φ−Λ} dR/dr) = 2 e^{Φ+Λ} R,   R ∝ r at the centre.
#
# Outside, with `x = (r − M)/M`, this is Legendre's equation for `ℓ = 1`: `R = M (P₁(x) +
# b Q₁(x))`, `P₁ = x`, `Q₁ = (x/2) ln((x+1)/(x−1)) − 1 ~ 1/(3x²)`. The equation is linear, so
# the interior's regular solution, scaled until the coefficient of `P₁` is one, fixes `b` by
# the continuity of `R` and `dR/dr` at the surface. `b ≠ 0`: the exterior is Schwarzschild in
# harmonic coordinates other than `SpacetimeMetrics.Harmonic(M, 0)`'s, `b = 0`, which are the
# ones regular at a horizon rather than at a centre.
#
# **The solve.** Beside `q = r²` and `μ = m/r³` of `src/tov.jl`, in the same variable `η`,
#
#   * `X = R/r` and `Z = dX/dq`, so that `dR/dr = X + 2qZ`, both smooth at the centre;
#   * `2q dZ/dq = N X − (5 + 2qL) Z`, with `s² = 1 − 2μq`, `N = (μ + 2π(e − p))/s²` and
#     `L = d ln(e^{Φ−Λ})/dq = (μ + 2π(p − e))/s²`; at the centre `Z = N X/5` and
#     `7 dZ/dq = X dN/dq + (N − 2L) Z`,
#
# which is the equation above with every cancellation at the centre done by hand. RK4 on the
# solution's own nodes, whose `q` and `μ` it reproduces bit for bit.
#
# **The metric's storage.** Not conformally flat:
#
#     γ_ij = A δ_ij + B X_i X_j,   A = (r/R)²,   A + B R² = e^{2Λ} (dr/dR)²,   α = e^Φ,
#
# with `A`, `B` and `α` functions of `u = R²` smooth at the centre (`B` is the design's
# `B/R²`: `n_i n_j = X_i X_j/R²` has no limit there), tabulated with their `u`-derivatives at
# `NK` knots uniform over `[0, R_s²]`, `R_s` the surface's harmonic radius, cubic Hermite
# between, as `TOVMetric` tabulates `ψ` and `α`. The derivatives come from the equations, not
# from differences, and `B` from
#
#     B = (2μX² − 4s²Z(X + qZ)) / (X⁴ s² (X + 2qZ)²)   (at unit scale),
#
# in which the `1/R²` has cancelled.
#
# **Outside**, the closed form in `r`, and `r` from `u` by Newton's iteration for `x +
# b Q₁(x) = R/M`, a fixed count from `x = R/M − b Q₁(R/M)`, so that a dual number's
# derivatives converge with it. `Q₁` is `x`'s series in `1/x²` from `x = 4`: its closed form
# loses `Q₁`'s leading digits there, the logarithm against the one.
#
# **Smoothness at the surface.** For `Γ = 2`, `e ∝ R_s − R` near the surface, so `e` is
# continuous with a kink. In harmonic coordinates every component of the metric solves
# `g^{cd}∂_c∂_d g_ab = (quadratic in ∂g) − 16π(T_ab − ½ T g_ab)`, so each is `C²` across the
# surface with a jump in its third derivative, as the isotropic chart's are (`B R²`'s second
# derivative has two jumps, `Λ''`'s and `R'''`'s, which cancel). The table is `C¹` at every
# knot, the surface's included, where its values and first derivatives are the exterior's to
# rounding and its second derivative is `O(Δu²)` off.

"""
    HarmonicTOVMetric{T,V,E} <: AbstractTOVMetric{T}

The static metric of a TOV star in harmonic coordinates, `ds² = −α² dt² + (A δ_ij +
B x_i x_j) dxⁱ dxʲ` centred at the origin, asymptotically Minkowski, with `□xᵃ = 0`
everywhere: `A`, `B` and `α` tabulated in `u = |x|²` with their derivatives at `NK` uniform
knots over `[0, R̄²]` and interpolated by cubic Hermite inside the surface, and outside the
closed form with `R = M (x + b Q₁(x))`, `x = (r − M)/M` ([`harmonic_radius`](@ref); the top
of `src/tov_harmonic.jl`). `R̄` is the surface's radius in this chart. Generic over dual
numbers, and its tables' storage `V` is as [`TOVMetric`](@ref)'s. Built by
[`TOVMetric`](@ref TOVMetric(::TOVSolution))`(sol; chart = :harmonic)`.
"""
struct HarmonicTOVMetric{T,V<:AbstractVector{T},E} <: AbstractTOVMetric{T}
    eq::E
    M::T
    R̄::T
    α_s::T
    b::T
    Δu::T
    A::V
    dA::V
    B::V
    dB::V
    α::V
    dα::V
end

Adapt.adapt_structure(to, m::HarmonicTOVMetric) =
    HarmonicTOVMetric(m.eq, m.M, m.R̄, m.α_s, m.b, m.Δu, upload_table(to, m.A),
                      upload_table(to, m.dA), upload_table(to, m.B), upload_table(to, m.dB),
                      upload_table(to, m.α), upload_table(to, m.dα))

Base.nameof(m::HarmonicTOVMetric) = "TOV star (harmonic), M = $(m.M), R̄ = $(m.R̄)"

# --- the exterior ------------------------------------------------------------------------

# The coefficients `1/(2k + 1)`, `k = 1 …`, of `Q₁(x) = Σ x^{−2k}/(2k + 1)`, and `2k/(2k + 1)`
# of `−x Q₁′(x)`. At `x = 4` the first term left out is `4·10⁻¹⁹`.
@inline legendre_coeffs(::Type{T}) where {T} = ntuple(k -> inv(T(2 * k + 1)), Val(14))
@inline legendre_dcoeffs(::Type{T}) where {T} = ntuple(k -> T(2 * k) / T(2 * k + 1), Val(14))

"""
    legendre_Q1(T, x) -> (Q₁, dQ₁/dx)

The Legendre function of the second kind `Q₁(x) = (x/2) ln((x + 1)/(x − 1)) − 1` and its
derivative for `x > 1`, by the series in `1/x²` from `x = 4`, where the closed form cancels.
`T` is the coefficients' type, `x`'s or, where `x` is a dual number, its value's.
"""
@inline function legendre_Q1(::Type{T}, x) where {T}
    if x < 4
        l = log((x + 1) / (x - 1)) / 2
        return x * l - 1, l - x / ((x - 1) * (x + 1))
    end
    y = inv(x * x)
    return y * evalpoly(y, legendre_coeffs(T)), -y * evalpoly(y, legendre_dcoeffs(T)) / x
end

"""
    harmonic_radius(m::HarmonicTOVMetric, r) -> (R, dR/dr)

The harmonic radius `R = M (x + b Q₁(x))`, `x = (r − M)/M`, of the areal radius `r` outside
the star.
"""
@inline function harmonic_radius(m::HarmonicTOVMetric{T}, r) where {T}
    x = (r - m.M) / m.M
    Q, dQ = legendre_Q1(T, x)
    return m.M * (x + m.b * Q), 1 + m.b * dQ
end

# The exterior's `A`, `B` and `α` at `u = R²`: `x` from `x + b Q₁(x) = R/M`, where
# `b |Q₁′| ≪ 1` (0.02 at the standard star's surface): one fixed-point step, then Newton's,
# a fixed number, so that a dual number's first and second derivatives converge too.
@inline function harmonic_exterior(m::HarmonicTOVMetric{T}, u) where {T}
    X = sqrt(u) / m.M
    x = X - m.b * legendre_Q1(T, X)[1]
    for _ in 1:HARMONIC_NEWTON
        Q, dQ = legendre_Q1(T, x)
        x -= (x + m.b * Q - X) / (1 + m.b * dQ)
    end
    _, dQ = legendre_Q1(T, x)
    f = (x - 1) / (x + 1)                            # 1 − 2M/r, r = M (1 + x)
    a = (x + 1) / X
    A = a * a
    dR = 1 + m.b * dQ
    return A, (inv(f * dR * dR) - A) / u, sqrt(f)
end
const HARMONIC_NEWTON = 3

"""
    harmonic_potentials(m::HarmonicTOVMetric, u) -> (A, B, α)

The metric's functions at `u = R²`, `γ_ij = A δ_ij + B x_i x_j`, generic over dual numbers.
"""
@inline function harmonic_potentials(m::HarmonicTOVMetric, u)
    u < m.R̄^2 || return harmonic_exterior(m, u)
    k, t = table_knot(m, u)
    Δ = m.Δu
    return (table_value(m.A, m.dA, k, t, Δ), table_value(m.B, m.dB, k, t, Δ),
            table_value(m.α, m.dα, k, t, Δ))
end

# The knot `k` (from 0) below `u` and `u`'s position in its interval; a table's value there.
@inline function table_knot(m::HarmonicTOVMetric, u)
    ξ = u / m.Δu
    k = clamp(floor(Int, ξ), 0, length(m.α) - 2)
    return k, ξ - k
end
@inline table_value(f, df, k, t, Δ) =
    @inbounds hermite(t, f[k + 1], Δ * df[k + 1], f[k + 2], Δ * df[k + 2])

function SpacetimeMetrics.metric(m::HarmonicTOVMetric, x::AbstractVector)
    X, Y, Z = x[2], x[3], x[4]
    A, B, α = harmonic_potentials(m, X^2 + Y^2 + Z^2)
    z = zero(A)
    xy, xz, yz = B * X * Y, B * X * Z, B * Y * Z
    return SMatrix{4,4}(-α * α, z, z, z,
                        z, A + B * X * X, xy, xz,
                        z, xy, A + B * Y * Y, yz,
                        z, xz, yz, A + B * Z * Z)
end

@inline function tov_density(m::HarmonicTOVMetric{T,V,<:Polytrope}, u) where {T,V}
    u < m.R̄^2 || return zero(u)
    k, t = table_knot(m, u)
    return polytrope_state(m.eq, m.α_s / table_value(m.α, m.dα, k, t, m.Δu)).ρ
end

# --- the solve ---------------------------------------------------------------------------

"""
    HarmonicChart{T,S}

The harmonic radius of a [`TOVSolution`](@ref) on its nodes ([`harmonic_chart`](@ref)): the
scale `c` with `R = c r X`, the exterior's `b`, the surface's harmonic radius `R̄`, and at
every node `(q, μ, X, Z)` and its `η`-derivative (the top of `src/tov_harmonic.jl`).
"""
struct HarmonicChart{T,S<:TOVSolution{T}}
    sol::S
    c::T
    b::T
    R̄::T
    y::Vector{SVector{4,T}}
    dy::Vector{SVector{4,T}}
end

# The matter's part of the chart's equation at a state: `s² = 1 − 2μq`, `N`, `L` and the
# barotrope's `(p, e, de/dη)`.
@inline function harmonic_coeffs(eq, η::T, q::T, μ::T) where {T}
    st = barotrope_state(eq, η)
    p, e, de = T(st.p), T(st.e), T(st.de_dη)
    s² = 1 - 2 * μ * q
    N = (μ + 2 * T(π) * (e - p)) / s²
    L = (μ + 2 * T(π) * (p - e)) / s²
    return (; s², N, L, p, e, de)
end

# `(dq/dη, dμ/dη, dZ/dq)` at a state, `q` and `μ` as `tov_rhs` has them.
@inline function harmonic_rates(eq, η::T, q::T, μ::T, X::T, Z::T) where {T}
    dq, dμ, _ = tov_rhs(eq, η, q, μ, zero(T))
    k = harmonic_coeffs(eq, η, q, μ)
    if q == 0
        # `dp/dη = e + p`; `s² = 1` and `d(1/s²)/dq = 2μ`.
        dN = (dμ + 2 * T(π) * (k.de - (k.e + k.p))) / dq + 2 * μ * k.N
        return dq, dμ, (dN * X + (k.N - 2 * k.L) * Z) / 7, k
    end
    return dq, dμ, (k.N * X - (5 + 2 * q * k.L) * Z) / (2 * q), k
end

@inline function harmonic_rhs(eq, η::T, y::SVector{4,T}) where {T}
    dq, dμ, dZ, _ = harmonic_rates(eq, η, y[1], y[2], y[3], y[4])
    return SVector(dq, dμ, dq * y[4], dq * dZ)
end

"""
    harmonic_chart(sol::TOVSolution) -> HarmonicChart

The regular solution of the harmonic radius's equation through the star, by classical RK4 on
`sol`'s nodes, matched to `R = M (P₁ + b Q₁)` at the surface by the continuity of `R` and
`dR/dr` (the top of `src/tov_harmonic.jl`).
"""
function harmonic_chart(sol::TOVSolution{T}) where {T}
    n = length(sol.η)
    y = Vector{SVector{4,T}}(undef, n)
    dy = similar(y)
    f(η, y) = harmonic_rhs(sol.eq, η, y)
    Δ = -sol.η[1] / (n - 1)
    k₀ = harmonic_coeffs(sol.eq, sol.η[1], zero(T), sol.y[1][2])
    y[1] = SVector(zero(T), sol.y[1][2], one(T), k₀.N / 5)
    for i in 1:(n - 1)
        ηᵢ = sol.η[i]
        k₁ = f(ηᵢ, y[i])
        k₂ = f(ηᵢ + Δ / 2, y[i] + Δ / 2 * k₁)
        k₃ = f(ηᵢ + Δ / 2, y[i] + Δ / 2 * k₂)
        k₄ = f(ηᵢ + Δ, y[i] + Δ * k₃)
        dy[i] = k₁
        y[i + 1] = y[i] + Δ / 6 * (k₁ + 2 * k₂ + 2 * k₃ + k₄)
    end
    dy[n] = f(sol.η[n], y[n])
    q, _, X, Z = y[n]
    M, r = sol.M, sol.R
    # `c r X = M (x + b Q)` and `c (X + 2qZ) = 1 + b Q′`, for `b` and `c`.
    x = (r - M) / M
    Q, dQ = legendre_Q1(T, x)
    dR = X + 2 * q * Z
    b = (M * X - (r - M) * 2 * q * Z) / (M * Q * dR - dQ * r * X)
    c = (1 + b * dQ) / dR
    return HarmonicChart{T,typeof(sol)}(sol, c, b, c * r * X, y, dy)
end

# --- what a table in `u` reads of a chart: the isotropic one is the solution itself --------

chart_of(sol::TOVSolution, chart::Symbol) =
    chart === :isotropic ? sol : chart === :harmonic ? harmonic_chart(sol) :
    throw(ArgumentError("the star's chart is :isotropic or :harmonic, got :$chart."))

surface_radius(sol::TOVSolution) = sol.R̄
surface_radius(ch::HarmonicChart) = ch.R̄
solution(sol::TOVSolution) = sol
solution(ch::HarmonicChart) = ch.sol

# `u` and `du/dη` at the node `i`, and at `η` on the step `i`.
chart_node_u(sol::TOVSolution, i) = tov_u(sol, sol.η[i], sol.y[i])[1]
chart_u(sol::TOVSolution, i, η) = tov_u(sol, η, tov_state(sol, i, η))[1:2]

chart_u_surface(sol::TOVSolution) = tov_u(sol, zero(sol.M), sol.y[end])[1:2]
chart_u_surface(ch::HarmonicChart{T}) where {T} = harmonic_u(ch, zero(T), ch.y[end])

# `u = c² q X²`, `du/dq = c² X (X + 2qZ)`.
chart_node_u(ch::HarmonicChart, i) = ch.c^2 * ch.y[i][1] * ch.y[i][3]^2
chart_u(ch::HarmonicChart{T}, i, η::T) where {T} = harmonic_u(ch, η, harmonic_state(ch, i, η))
function harmonic_u(ch::HarmonicChart{T}, η::T, y::SVector{4,T}) where {T}
    q, μ, X, Z = y
    dq = tov_rhs(ch.sol.eq, η, q, μ, zero(T))[1]
    return ch.c^2 * q * X^2, ch.c^2 * X * (X + 2 * q * Z) * dq
end

function harmonic_state(ch::HarmonicChart{T}, i::Int, η::T) where {T}
    a, b = ch.sol.η[i], ch.sol.η[i + 1]
    w = b - a
    return hermite((η - a) / w, ch.y[i], w * ch.dy[i], ch.y[i + 1], w * ch.dy[i + 1])
end

# `(A, dA/du, B, dB/du, α, dα/du)` at a state (the top of the file), all from the equations.
function harmonic_functions(ch::HarmonicChart{T}, η::T, y::SVector{4,T}) where {T}
    q, μ, X, Z = y
    dqη, dμη, dZ, k = harmonic_rates(ch.sol.eq, η, q, μ, X, Z)
    c², s² = ch.c^2, k.s²
    dμ = dμη / dqη
    ds² = -(4 * T(π) * k.e - μ)                      # −2 d(μq)/dq
    F = X + 2 * q * Z                                # dR/dr at unit scale
    dF = k.N * X - (2 + 2 * q * k.L) * Z
    du = c² * X * F
    A = inv(c² * X^2)
    dA = -2 * A * Z / X
    n = 2 * μ * X^2 - 4 * s² * Z * (X + q * Z)
    dn = 2 * dμ * X^2 + 4 * μ * X * Z - 4 * ds² * Z * (X + q * Z) -
         4 * s² * (dZ * (X + 2 * q * Z) + 2 * Z^2)
    d = inv(c²^2 * X^4 * s² * F^2)
    B = n * d
    dB = dn * d - B * (4 * Z / X + ds² / s² + 2 * dF / F)
    α = ch.sol.α_s * exp(-η)
    return A, dA / du, B, dB / du, α, -α / (dqη * du)
end

function harmonic_tov_metric(sol::TOVSolution{T}, NK::Integer) where {T}
    ch = harmonic_chart(sol)
    us = ch.R̄^2
    Δu = us / (NK - 1)
    v = ntuple(_ -> Vector{T}(undef, NK), 6)
    for k in 1:NK
        η, i = k == NK ? (zero(T), length(sol.η) - 1) : tov_eta(ch, (k - 1) * Δu)
        y = k == NK ? ch.y[end] : harmonic_state(ch, i, η)
        vals = harmonic_functions(ch, η, y)
        for j in 1:6
            v[j][k] = vals[j]
        end
    end
    eq = metric_eq(sol.eq)
    return HarmonicTOVMetric(eq, sol.M, ch.R̄, sol.α_s, ch.b, Δu, map(SVector{NK}, v)...)
end
