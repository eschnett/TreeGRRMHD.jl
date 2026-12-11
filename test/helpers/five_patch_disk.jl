# The five-patch disk (MP-1's workaround, step 28, rung P4 of "Every patch: the ladder" in
# `CODE.md`): the seven-patch ball's plane `z = 0`, a square `[−Lc, Lc]²` of `n²` roots
# (patch 1, affine) and four shells over its sides, `m` roots along the radius, each
# blending its side into the circle `|x| = R1` by the ball's formula,
#
#     c_k = s,   c_j = 2ξ_j/n − 1 (j ≠ k),   f = Lc c,   ρ = ξ_k/m,
#     x = (1 − ρ) f + ρ R1 f/|f|,
#
# radial axes outward, the shells over the square's sides `(k, s)` in the order `(1, −1),
# (1, 1), (2, −1), (2, 1)` (patches 2–5). The square is glued to each shell's inner face,
# by the identity over its high sides and by a reversal of `k` over its low ones; the
# shells to each other by quarter turns that carry each one's radial axis onto the other's.
# Every glue but the identity of a shell's own grid is kinked: `chart_aligned` is `true`
# between a patch and itself only, as on the seven-patch ball. The circle is every shell's
# high radial face, an outer face. Ties between shells go to the `x` shell (the ball's
# `:mirror`). Written against TreeAMR's atlas interface and TreeMultiPatch's
# `PatchLayout`, as TreeAMR's own test disk (its `test/helpers/ball.jl`, M25) and the
# ball are, and `isbits`; **MP-1**: TreeMultiPatch's `FivePatchDisk` replaces it when it
# lands (`CODE.md`, MP-1).

import TreeMultiPatch
using TreeMultiPatch: PatchLayout

struct FivePatchDisk{T} <: PatchLayout{2,T}
    Lc::T
    R1::T
    n::Int
    m::Int
end
FivePatchDisk(Lc, R1, (n, m)) = FivePatchDisk{Float64}(Float64(Lc), Float64(R1), n, m)

# The square's sides `(k, s)` in patch order 2–5, by arithmetic.
@inline disk_side(i) = ((i - 1) ÷ 2 + 1, isodd(i) ? -1 : 1)
disk_shell_index(k, s) = 1 + 2(k - 1) + (s == 1 ? 2 : 1)
disk_face_side(s) = s == 1 ? 2 : 1

TreeMultiPatch.npatches(::FivePatchDisk) = 5
TreeMultiPatch.layout_name(::FivePatchDisk) = "the five-patch disk (MP-1's workaround)"
function TreeMultiPatch.patch_roots(d::FivePatchDisk, p)
    p == 1 && return (d.n, d.n)
    k, _ = disk_side(p - 1)
    return ntuple(j -> j == k ? d.m : d.n, Val(2))
end
TreeMultiPatch.affine_patch(::FivePatchDisk, p) = p == 1
TreeMultiPatch.affine_map(d::FivePatchDisk, p) =
    p == 1 ? ((-d.Lc, -d.Lc), 2d.Lc / d.n) :
    throw(ArgumentError("patch $p of the five-patch disk is a shell, not affine"))
TreeMultiPatch.radial_dimension(::FivePatchDisk, p) = p == 1 ? 0 : first(disk_side(p - 1))
TreeMultiPatch.outer_radius(d::FivePatchDisk) = d.R1
TreeMultiPatch.chart_aligned(::FivePatchDisk, p, q) = ntuple(_ -> p == q, Val(2))

# Both directions of every gluing: the square's side onto the shell's inner face, and the
# quarter turns between neighbouring shells, the radial `k` onto the radial `l`, the
# tangential `l` onto `k`, reversed where both faces are high or both low.
function TreeMultiPatch.layout_glue(::FivePatchDisk)
    glue = TreeMultiPatch.glue_list(Val(2))
    for i in 1:4
        k, s = disk_side(i)
        p = disk_shell_index(k, s)
        σ = ntuple(e -> e == k ? s * k : e, Val(2))
        push!(glue, (from=(1, k, disk_face_side(s)), to=(p, k, 1), map=σ))
        push!(glue, (from=(p, k, 1), to=(1, k, disk_face_side(s)), map=σ))
        for j in 1:4
            l, t = disk_side(j)
            l == k && continue
            σ = ntuple(e -> e == k ? l : e == l ? (s == t ? -k : k) : e, Val(2))
            push!(glue, (from=(p, l, disk_face_side(t)),
                         to=(disk_shell_index(l, t), k, disk_face_side(s)), map=σ))
        end
    end
    return glue
end

# Side `(k, s)`'s point `f = Lc c` over chart position `ξ`, continued past its ends.
@inline disk_face_point(d::FivePatchDisk, ξ, k, s) =
    ntuple(j -> j == k ? s * d.Lc : d.Lc * (2 * ξ[j] / d.n - 1), Val(2))

@inline function TreeAMR.chart_map(d::FivePatchDisk, ξ, p)
    p == 1 && return ntuple(j -> (2d.Lc / d.n) * ξ[j] - d.Lc, Val(2))
    k, s = disk_side(p - 1)
    f = disk_face_point(d, ξ, k, s)
    nf = sqrt(f[1]^2 + f[2]^2)
    ρ = ξ[k] / d.m
    return ntuple(i -> (1 - ρ) * f[i] + ρ * d.R1 * f[i] / nf, Val(2))
end

# `J[i][a] = ∂xⁱ/∂ξᵃ`: along `k` the blend `(R1/|f| − 1) f/m`; along the side `f` moves by
# `a = 2Lc/n` and its direction by `a (e_j − f f_j/|f|²)/|f|`.
@inline function TreeAMR.chart_jacobian(d::FivePatchDisk, ξ, p)
    a = 2d.Lc / d.n
    R = typeof(a * ξ[1])
    p == 1 && return ntuple(i -> ntuple(e -> i == e ? R(a) : zero(R), Val(2)), Val(2))
    k, s = disk_side(p - 1)
    f = disk_face_point(d, ξ, k, s)
    nf = sqrt(f[1]^2 + f[2]^2)
    ρ = ξ[k] / d.m
    unit(i, e) = ((i == e ? one(R) : zero(R)) - f[i] * f[e] / nf^2) / nf
    return ntuple(i -> ntuple(e -> e == k ? (d.R1 / nf - 1) * f[i] / d.m :
                                       a * ((1 - ρ) * (i == e) + ρ * d.R1 * unit(i, e)),
                              Val(2)), Val(2))
end

# The square if `x` is in it; else the shell over the side `x` is beyond, `k` the first axis
# of largest `|x_k|`, its tangential coordinate from `c = x/|x_k|` and its radial one from
# `|x_k| = Lc (1 + ρ (R1/(Lc |c|) − 1))`; nothing past the circle.
function TreeAMR.chart_locate(d::FivePatchDisk, x)
    n, Lc = d.n, d.Lc
    ax = abs.(x)
    k = ax[1] >= ax[2] ? 1 : 2
    ax[k] <= Lc && return ntuple(j -> clamp((x[j] + Lc) * n / (2Lc), 0.0, n * 1.0), Val(2)), 1
    s = x[k] < 0 ? -1 : 1
    c = ntuple(j -> x[j] / ax[k], Val(2))
    nc = sqrt(c[1]^2 + c[2]^2)
    x[1]^2 + x[2]^2 <= (d.R1 * (1 + 8eps()))^2 || return nothing
    ξ = ntuple(j -> clamp(n * (c[j] + 1) / 2, 0.0, n * 1.0), Val(2))
    ρ = clamp((ax[k] / Lc - 1) / (d.R1 / (Lc * nc) - 1), 0.0, 1.0)
    return ntuple(j -> j == k ? d.m * ρ : ξ[j], Val(2)), disk_shell_index(k, s)
end
