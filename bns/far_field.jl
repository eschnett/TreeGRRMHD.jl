# The far field of a binary at rest at the origin ("The sphere and the far field" in
# `CODE.md`): one `isbits` SpacetimeMetrics metric that is the case's provider, TreeGH's
# background and the outer end of the start's blend. Isotropic Schwarzschild of the ADM
# mass `M`, and the shift's leading part.
#
# **The shift.** FUKA solves `Δβ^i + ⅓ ∂^i ∂_j β^j = 16π j^i + …` (K = 0, a conformally
# flat slice) in coordinates that do not rotate at infinity. The Green function of that
# operator gives, for a source without net momentum and with the first moments
# `P_jk = ∫ j_j x_k d³x`,
#
#     β^i = [−(7/2) P_ik n_k + (1/2) P_ki n_k + (1/2) P_kk n_i − (3/2) n_i n_j n_k P_jk] / r² ,
#
# and every solution that falls as `1/r²` is of this form, nine numbers. The antisymmetric
# part of `P` is the angular momentum, `J_z = P_yx − P_xy`, and its shift is Kerr's
# `−2 J × x/r³`. The symmetric part is half the rate of change of the mass quadrupole
# (`P_(jk) = ½ dI_jk/dt`): for a binary it turns with the orbit.
#
# **What it is a solution of.** `M` and `J` are a stationary vacuum solution to leading
# order. The symmetric part is not: alone it has `K = ∂_iβ^i ≠ 0`, `9 P_⟨jk⟩ n_j n_k/r³`,
# which FUKA's slice cancels by the turning quadrupole of `γ_ij`, so held still it leaves
# `ℳ_i ~ P/r⁴`. `rotation_only` drops it.

using LinearAlgebra
using StaticArrays
import SpacetimeMetrics

"""
    FarField(M, P; rc = 2M)

The metric above, `P[j, k] = ∫ j_j x_k`. Below the radius `rc`, where nothing reads it but
a fill that a sample then overwrites, `1/r` is continued by the potential of a uniform
ball, so that it is finite with `α > 0` at the origin; from `rc` outward it is exact.
"""
struct FarField{T} <: SpacetimeMetrics.AbstractMetric
    M::T
    P::SMatrix{3,3,T,9}
    rc::T
end
FarField(M::T, P; rc=2M) where {T<:AbstractFloat} = FarField{T}(M, SMatrix{3,3,T,9}(P), T(rc))
Base.nameof(::FarField) = "isotropic Schwarzschild with a leading shift"

angular_momentum(m::FarField) = SVector(m.P[3, 2] - m.P[2, 3], m.P[1, 3] - m.P[3, 1],
                                        m.P[2, 1] - m.P[1, 2])

"The far field with the angular momentum's shift alone: stationary to leading order."
rotation_only(m::FarField) = FarField(m.M, (m.P - m.P') / 2; m.rc)

# `r² β^i` in the direction `n`.
@inline function shift_form(P::SMatrix{3,3}, n::SVector{3})
    nP = P' * n                                      # n_j P_jk
    return (-7 * (P * n) + nP + tr(P) * n - 3 * dot(nP, n) * n) / 2
end

@inline function far_adm(m::FarField, x::SVector{3})
    r² = dot(x, x)
    rc = m.rc
    if r² > rc^2
        ir = inv(sqrt(r²))
        β = shift_form(m.P, x * ir) * ir^2
    else
        ir = (3 - r² / rc^2) / (2rc)                 # C¹ at rc
        β = shift_form(m.P, x / rc) / rc^2           # only finite, and 0 at the origin
    end
    u = m.M * ir / 2
    return (1 - u) / (1 + u), β, (1 + u)^4
end

@inline function SpacetimeMetrics.metric(m::FarField, x::AbstractVector)
    α, β, ψ⁴ = far_adm(m, SVector(x[2], x[3], x[4]))
    b = ψ⁴ * β
    z = zero(ψ⁴)
    return @SMatrix [dot(b, β)-α^2 b[1] b[2] b[3]
                     b[1] ψ⁴ z z
                     b[2] z ψ⁴ z
                     b[3] z z ψ⁴]
end

# --- the fit ---------------------------------------------------------------------------

# Directions and weights (summing to 1) that integrate a function of degree `2nθ − 1` over
# the unit sphere: Gauss's rule in `cos θ`, by the eigenvalues of its Jacobi matrix, times
# `2nθ` equal steps in `φ`.
function sphere_rule(nθ::Integer)
    b = [k / sqrt(4k^2 - 1) for k in 1.0:(nθ - 1)]
    e = eigen(SymTridiagonal(zeros(nθ), b))
    nφ = 2nθ
    n, w = SVector{3,Float64}[], Float64[]
    for i in 1:nθ, k in 1:nφ
        c, φ = e.values[i], 2π * (k - 1 / 2) / nφ
        s = sqrt(1 - c^2)
        push!(n, SVector(s * cos(φ), s * sin(φ), c))
        push!(w, e.vectors[1, i]^2 / nφ)
    end
    return n, w
end

# `P` by least squares from the shifts `β` at `r n`, and the rms of what the form leaves of
# `r² β` over the rms of `r² β`.
function fit_shift(r, n, w, β)
    A = zeros(3length(n), 9)
    y = zeros(3length(n))
    for (q, d) in enumerate(n), i in 1:3
        for c in 1:9
            E = SMatrix{3,3,Float64}(ntuple(k -> k == c ? 1.0 : 0.0, 9))
            A[3(q - 1) + i, c] = sqrt(w[q]) * shift_form(E, d)[i]
        end
        y[3(q - 1) + i] = sqrt(w[q]) * r^2 * β[q][i]
    end
    p = A \ y
    return SMatrix{3,3,Float64}(p), norm(A * p - y) / norm(y)
end

"""
    fit_far_field(evaluate; radii = (500, 1000), nθ = 8) -> (; metric, M, P, spheres)

The far field of a solution from spheres outside its matter. `evaluate(x, y, z)` returns
at least `alpha`, `betax … betaz` and `gxx … gzz` at the points, as FUKA's `read_solution`
does. On each sphere `M_r = 2r (⟨ψ⟩ − 1)`, `ψ = γ_xx^{1/4}`, and `P_r` by least squares;
what is left of `P_r` falls as `M/r`, so `P` is extrapolated to `1/r → 0` from the two
outermost radii, and `M` is the outermost one's. `spheres` holds `(; r, M, P, form)` for
each radius, with `form` the relative rms of `r²β` that the form does not describe.
"""
function fit_far_field(evaluate; radii=(500.0, 1000.0), nθ::Integer=8)
    length(radii) ≥ 2 && issorted(radii) || throw(ArgumentError(
        "the fit extrapolates in 1/r, so it needs two increasing radii at least; got $radii."))
    n, w = sphere_rule(nθ)
    X = [r * d for r in radii for d in n]
    s = evaluate(getindex.(X, 1), getindex.(X, 2), getindex.(X, 3))
    spheres = map(enumerate(radii)) do (k, r)
        I = (1:length(n)) .+ (k - 1) * length(n)
        M = 2r * sum(w .* (s.gxx[I] .^ (1 / 4) .- 1))
        P, form = fit_shift(r, n, w, [SVector(s.betax[i], s.betay[i], s.betaz[i]) for i in I])
        (; r, M, P, form)
    end
    a, b = spheres[end - 1], spheres[end]
    P = (b.r * b.P - a.r * a.P) / (b.r - a.r)
    return (; metric=FarField(b.M, P), b.M, P, spheres)
end

"""
    far_field_errors(m::FarField, evaluate, r; nθ = 8) -> (; g_tt, g_ti, g_ij, K)

The largest difference between the metric `m` and the solution on the sphere of radius `r`,
over the components of the four-metric, as the design's table has it, and of `K_ij`.
"""
function far_field_errors(m::FarField, evaluate, r; nθ::Integer=8)
    n, _ = sphere_rule(nθ)
    X = [r * d for d in n]
    s = evaluate(getindex.(X, 1), getindex.(X, 2), getindex.(X, 3))
    e = zeros(4)
    for (q, x) in enumerate(X)
        x4 = SVector(0.0, x...)
        g = SpacetimeMetrics.metric(m, x4)
        γ = @SMatrix [s.gxx[q] s.gxy[q] s.gxz[q]; s.gxy[q] s.gyy[q] s.gyz[q]; s.gxz[q] s.gyz[q] s.gzz[q]]
        K = @SMatrix [s.kxx[q] s.kxy[q] s.kxz[q]; s.kxy[q] s.kyy[q] s.kyz[q]; s.kxz[q] s.kyz[q] s.kzz[q]]
        β = SVector(s.betax[q], s.betay[q], s.betaz[q])
        b = γ * β
        I = SVector(2, 3, 4)
        e .= max.(e, (abs(dot(b, β) - s.alpha[q]^2 - g[1, 1]), maximum(abs, b - g[1, I]),
                      maximum(abs, γ - g[I, I]),
                      maximum(abs, K - SpacetimeMetrics.ExtrinsicCurvature(m, x4))))
    end
    return (; g_tt=e[1], g_ti=e[2], g_ij=e[3], K=e[4])
end
