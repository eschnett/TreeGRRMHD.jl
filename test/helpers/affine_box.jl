# A layout for the tests only (step 23, rung P0): one affine patch, a brick under the
# map `x = o + s ξ`, each pair of opposite faces glued to each other (`wraps`), so that
# it is the periodic brick `[o, o + s n]` as a forest of one patch; with `wraps = false`
# nothing is glued, and every face is an outer face. Written against TreeAMR's
# atlas interface and TreeMultiPatch's `PatchLayout`, as every layout is; `isbits`.
# What rung P0's claim is about: a brick under an affine atlas is the brick, bit for
# bit, where `s` is a power of two and `o` dyadic, so that `o + s·lo` and `s·h` are the
# brick's corners and spacings exactly ("Every patch: the ladder" in `CODE.md`).

import TreeMultiPatch
using TreeMultiPatch: PatchLayout

struct AffineBox{D,T} <: PatchLayout{D,T}
    origin::NTuple{D,T}
    scale::T
    roots::NTuple{D,Int}
    wraps::Bool
end

AffineBox(origin::NTuple{D}, scale, roots::NTuple{D,Integer}; wraps::Bool=true) where {D} =
    AffineBox{D,Float64}(Float64.(origin), Float64(scale), Int.(roots), wraps)

TreeMultiPatch.npatches(::AffineBox) = 1
TreeMultiPatch.patch_roots(b::AffineBox, p) = b.roots
TreeMultiPatch.layout_name(::AffineBox) = "AffineBox"

# Each dimension wraps: the high face glued to the low one, and back, by the identity.
function TreeMultiPatch.layout_glue(b::AffineBox{D}) where {D}
    glue = TreeMultiPatch.glue_list(Val(D))
    b.wraps || return glue
    id = ntuple(identity, Val(D))
    for d in 1:D
        push!(glue, (from=(1, d, 2), to=(1, d, 1), map=id))
        push!(glue, (from=(1, d, 1), to=(1, d, 2), map=id))
    end
    return glue
end

TreeMultiPatch.affine_patch(::AffineBox, p) = true
TreeMultiPatch.affine_map(b::AffineBox, p) = (b.origin, b.scale)
TreeMultiPatch.chart_aligned(::AffineBox{D}, p, q) where {D} = ntuple(_ -> true, Val(D))

@inline TreeAMR.chart_map(b::AffineBox{D}, ξ, p) where {D} =
    ntuple(i -> b.origin[i] + b.scale * ξ[i], Val(D))
@inline TreeAMR.chart_jacobian(b::AffineBox{D,T}, ξ, p) where {D,T} =
    ntuple(i -> ntuple(a -> a == i ? b.scale : zero(T), Val(D)), Val(D))
@inline TreeAMR.chart_hessian(b::AffineBox{D,T}, ξ, p) where {D,T} =
    ntuple(i -> ntuple(a -> ntuple(_ -> zero(T), Val(D)), Val(D)), Val(D))
# The logical position, wrapped into the patch's box `[0, n]`.
@inline function TreeAMR.chart_locate(b::AffineBox{D}, x) where {D}
    ξ = ntuple(Val(D)) do i
        n = b.roots[i]
        mod((x[i] - b.origin[i]) / b.scale, n)
    end
    return ξ, 1
end
