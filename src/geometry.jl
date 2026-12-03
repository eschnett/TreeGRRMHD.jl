# The geometry provider (step 23, rung P0 of "Every patch: the ladder" in `CODE.md`):
# what a kernel asks of the mesh at a point of a block, beside the metric provider's
# metric ("The mapped patch" in `CODE.md`).
#
# - `Cartesian()` is a brick: positions from the block's corner and spacing, every
#   chord, vector area and volume the folded constants `e_a`, `e_a` and `1`, the
#   Jacobian the identity. It is `layout = nothing`, and the kernels' arithmetic on it
#   is the brick's of before step 23, operation for operation.
# - `Mapped(layout, s₀)` is a forest of patches under a TreeMultiPatch layout, which is
#   TreeAMR's atlas. The per-block origins and spacings are in `ζ = s₀ ξ`; on an affine
#   patch, whose map `x = o + s ξ` has `s = s₀` (`affine_map`), they are physical, `o +
#   s·lo` with the block's integer corner kept and `s·h`, so that there every query is
#   `Cartesian`'s. The branch is per block, on the block's patch (the problem's
#   `patches`, uploaded beside `outer`), inside one launch: `affine_patch` decides.
#
# On a non-affine patch the queries are rung P1's (`PLAN.md`, step 24): from the
# positions of the mesh's vertices through `chart_map`, and `J`, `K` from
# `chart_jacobian`. Until then they return `NaN`, and every constructor that takes a
# layout refuses a forest with a block on a non-affine patch (`check_geometry`), so
# that the branch is never taken.

"""
    GeometryProvider

What a kernel asks of the mesh at a point of a block ("The mapped patch" in
`CODE.md`): the point's position, an edge's chord `ℓ_a`, a face's vector area `𝐒_a`, a
cell's volume `V` (each per logical length, area and volume), the Jacobian `J^i_a =
∂x^i/∂ζ^a`, its inverse `K^a_i`, its determinant `𝒥` and the patch's handedness `s_p =
sign 𝒥`. [`Cartesian`](@ref) on a brick, [`Mapped`](@ref) on a forest of patches.
`isbits`, a kernel argument beside the metric provider.
"""
abstract type GeometryProvider end

"""
    Cartesian()

The brick's geometry (`layout = nothing`): positions from the block's corner and
spacing, `ℓ_a = 𝐒_a = e_a`, `V = 1`, `J = K = I`, `𝒥 = s_p = 1`, constants that fold
away, so that a kernel's arithmetic is the brick's of before step 23, operation for
operation.
"""
struct Cartesian <: GeometryProvider end

"""
    Mapped(layout, s₀)
    Mapped(layout)

The geometry of a forest of patches under the TreeMultiPatch `layout` (TreeAMR's
atlas), `isbits`. `s₀` is one length for the whole layout, the scale of its affine
patches (`affine_map`), and 1 where it has none: the per-block origins and spacings are
in `ζ = s₀ ξ`, physical on an affine patch ("The mapped patch" in `CODE.md`). Without
`s₀` it is the layout's own ([`layout_scale`](@ref)).

On an affine patch every query is [`Cartesian`](@ref)'s. On any other patch the
queries are rung P1's (`PLAN.md`, step 24); until then they are `NaN`, and the problem
refuses such a forest ([`check_geometry`](@ref)).
"""
struct Mapped{L,T} <: GeometryProvider
    layout::L
    s₀::T
end

"""
    layout_scale(layout) -> s₀

The scale of `layout`'s affine patches, `affine_map`'s, which must be one number for
all of them; 1 where the layout has none (the annulus).
"""
function layout_scale(layout::TreeMultiPatch.PatchLayout{D,T}) where {D,T}
    np = length(TreeMultiPatch.layout_patches(layout))
    scales = [last(TreeMultiPatch.affine_map(layout, p))
              for p in 1:np if TreeMultiPatch.affine_patch(layout, p)]
    isempty(scales) && return one(T)
    s₀ = first(scales)
    all(==(s₀), scales) && s₀ > 0 || throw(ArgumentError(
        "the affine patches of $(typeof(layout).name.name) have the scales $scales: the " *
        "geometry provider's ζ = s₀ ξ is physical on an affine patch only where its " *
        "scale is the one s₀ of the layout, a positive number (CODE.md, \"The mapped " *
        "patch\")"))
    return s₀
end

Mapped(layout::TreeMultiPatch.PatchLayout) = Mapped(layout, layout_scale(layout))

"""
    geometry(T, layout) -> GeometryProvider

The provider of `layout = nothing`, [`Cartesian`](@ref), or of a TreeMultiPatch
layout, [`Mapped`](@ref)`(layout, T(s₀))`.
"""
geometry(::Type{T}, ::Nothing) where {T} = Cartesian()
function geometry(::Type{T}, layout::TreeMultiPatch.PatchLayout) where {T}
    isbits(layout) || throw(ArgumentError(
        "the layout is a kernel argument and must be isbits, got $(typeof(layout)) " *
        "(CODE.md, \"Every patch: ranks, devices and checkpoints\")"))
    return Mapped(layout, T(layout_scale(layout)))
end
geometry(::Type{T}, layout) where {T} = throw(ArgumentError(
    "layout is `nothing` (a brick) or a TreeMultiPatch PatchLayout, got " *
    "$(typeof(layout)) (CODE.md, \"On a forest of patches\")"))

"""
    geometry_layout(g) -> layout or nothing

The layout a provider was built from: `nothing` for [`Cartesian`](@ref).
"""
geometry_layout(::Cartesian) = nothing
geometry_layout(g::Mapped) = g.layout

"""
    geometry_on(backend, g) -> g

The provider where the kernels run, as [`eos_on`](@ref) and [`provider_on`](@ref) do
for theirs. Both providers are `isbits` (the layout is), so nothing is uploaded: the
per-block patches are the problem's `patches` ([`block_geometry`](@ref)).
"""
geometry_on(backend, g::GeometryProvider) = g

"""
    check_geometry(g, forest)

Refuse a forest the provider cannot run on, saying why: on [`Mapped`](@ref), a forest
that is not the layout's (TreeMultiPatch's `check_layout`), a block on a non-affine
patch (rung P1, `PLAN.md` step 24), or a face that is not glued — an outer face, whose
hooks would be handed TreeAMR's logical positions, which they map through the atlas
from rung P1 on, and whose walls are rung P2's (step 26). Decided from the replicated
forest, so that every rank refuses alike. Nothing to check on [`Cartesian`](@ref).
"""
check_geometry(::Cartesian, forest) = nothing
function check_geometry(g::Mapped, forest::Forest{D}) where {D}
    layout = g.layout
    TreeMultiPatch.check_layout(layout, forest)
    for k in forest.leaves
        p = patch(forest, k)
        TreeMultiPatch.affine_patch(layout, p) || throw(ArgumentError(
            "patch $p of the layout is not affine, and the scheme on a mapped patch is " *
            "rung P1 (PLAN.md, step 24): until then a layout's forest has its blocks on " *
            "affine patches only (CODE.md, \"Every patch: the ladder\")"))
        for d in 1:D, σ in (-1, 1)
            δ = ntuple(e -> e == d ? σ : 0, Val(D))
            isempty(neighbor_keys(forest, k, δ)) && throw(ArgumentError(
                "the layout's forest has an outer face (patch $p, d = $d, side " *
                "$(σ < 0 ? 1 : 2)): its hooks would be handed TreeAMR's logical " *
                "positions, which they map through the atlas from rung P1 on (PLAN.md, " *
                "step 24), and the outer faces of a forest of patches are rung P2's " *
                "(step 26); until then a layout's forest glues every face"))
        end
    end
    return nothing
end

"""
    block_geometry(g, forest, T, backend) -> (; origins, spacings, patches)

The per-block geometry the kernels read, on `backend`, for the blocks this rank stores:

- on [`Cartesian`](@ref), the brick's — the corners `(lo, B)` ([`block_corners`](@ref))
  and TreeAMR's spacings — and no patches (`nothing`);
- on [`Mapped`](@ref), in `ζ = s₀ ξ`: the corner `(s₀·lo, B)` and the spacing `s₀·h`,
  and on an affine patch, whose map is `x = o + s₀ ξ`, the physical corner `(o + s₀·lo,
  B)`, TreeGH's expression, the block's integer corner kept, so that a point is
  `fma(B + I − 1, s₀ h, o + s₀ lo)`; and each block's patch (TreeAMR's `block_patches`),
  which the kernels' per-block branch reads.
"""
function block_geometry(::Cartesian, forest::Forest, ::Type{T}, backend) where {T}
    return (; origins=to_backend(backend, block_corners(forest, T)),
            spacings=to_backend(backend, block_spacings(forest, T)), patches=nothing)
end

function block_geometry(g::Mapped, forest::Forest{D}, ::Type{T}, backend) where {D,T}
    layout = g.layout
    s = T(g.s₀)
    patches = block_patches(forest)
    corners = block_corners(forest, T)
    origins = map(eachindex(corners)) do b
        lo, B = corners[b]
        p = Int(patches[b])
        if TreeMultiPatch.affine_patch(layout, p)
            o = first(TreeMultiPatch.affine_map(layout, p))
            (ntuple(d -> T(o[d]) + s * lo[d], Val(D)), B)
        else
            (ntuple(d -> s * lo[d], Val(D)), B)
        end
    end
    spacings = map(h -> s * h, block_spacings(forest, T))
    return (; origins=to_backend(backend, origins), spacings=to_backend(backend, spacings),
            patches=to_backend(backend, patches))
end

"""
    geometry_spacing(g, T, forest, key) -> h

The spacing of block `key` as the kernels read it: TreeAMR's on [`Cartesian`](@ref),
`s₀` times it on [`Mapped`](@ref) — physical on an affine patch. What a volume
weight `hᴰ` and a rate `λ/h` over the mesh read.
"""
geometry_spacing(::Cartesian, ::Type{T}, forest, key) where {T} = spacing(T, forest, key)
geometry_spacing(g::Mapped, ::Type{T}, forest, key) where {T} =
    T(g.s₀) * spacing(T, forest, key)

# --- the queries, in a kernel ------------------------------------------------------------
#
# Each takes the provider, the per-block patches (`nothing` on a brick), the block's
# corner `o` and spacing `h` as the kernel read them, the point's local index `n`, and
# the block `b`, as the metric provider's indexed form takes `(t, x, Val(C), n, b)`.

# Whether block `b` lies on an affine patch: the per-block branch.
@inline on_affine(g::Mapped, patches, b) = TreeMultiPatch.affine_patch(g.layout,
                                                                       Int(@inbounds patches[b]))

@inline nan3(::Type{T}) where {T} = SVector{3,T}(T(NaN), T(NaN), T(NaN))
# `unit3(T, Val(a))`, the unit vector along `a`, is `src/flux.jl`'s.
@inline identity3(::Type{T}) where {T} =
    SMatrix{3,3,T,9}(one(T), zero(T), zero(T), zero(T), one(T), zero(T), zero(T), zero(T),
                     one(T))
@inline nan33(::Type{T}) where {T} = SMatrix{3,3,T,9}(ntuple(_ -> T(NaN), Val(9)))

"""
    point_position(g, patches, o, h, n, Val(C), b) -> SVector{3}

The physical position of the local point `n` of a set whose staggers are `C` in block
`b` of corner `o` and spacing `h`, zero along the missing directions: [`point_x`](@ref)
on [`Cartesian`](@ref) and on an affine patch of [`Mapped`](@ref); on any other patch
rung P1's `chart_map` (`NaN` until step 24).
"""
@inline point_position(::Cartesian, patches, o, h, n, c::Val, b) = point_x(o, h, n, c)
@inline function point_position(g::Mapped, patches, o, h::T, n, c::Val, b) where {T}
    on_affine(g, patches, b) && return point_x(o, h, n, c)
    return nan3(T)
end

"""
    edge_chord(g, patches, o, h, n, Val(a), b) -> SVector{3}

The chord `ℓ_a = (x_{v+e_a} − x_v)/h` of the edge along `a` at local index `n`, per
logical length: `e_a` on a brick and on an affine patch.
"""
@inline edge_chord(::Cartesian, patches, o, h::T, n, va::Val, b) where {T} = unit3(T, va)
@inline edge_chord(g::Mapped, patches, o, h::T, n, va::Val, b) where {T} =
    on_affine(g, patches, b) ? unit3(T, va) : nan3(T)

"""
    face_area(g, patches, o, h, n, Val(a), b) -> SVector{3}

The vector area `𝐒_a` of the face normal to `a` at local index `n`, per logical area,
in the patch's orientation: `e_a` on a brick and on an affine patch.
"""
@inline face_area(::Cartesian, patches, o, h::T, n, va::Val, b) where {T} = unit3(T, va)
@inline face_area(g::Mapped, patches, o, h::T, n, va::Val, b) where {T} =
    on_affine(g, patches, b) ? unit3(T, va) : nan3(T)

"""
    cell_volume(g, patches, o, h, n, b) -> V

The volume of the cell at local index `n`, per logical volume: 1 on a brick and on an
affine patch.
"""
@inline cell_volume(::Cartesian, patches, o, h::T, n, b) where {T} = one(T)
@inline cell_volume(g::Mapped, patches, o, h::T, n, b) where {T} =
    on_affine(g, patches, b) ? one(T) : T(NaN)

"""
    jacobian(g, patches, o, h, n, Val(C), b) -> SMatrix{3,3}

`J^i_a = ∂x^i/∂ζ^a` at the point `n` of staggers `C`: the identity on a brick and on an
affine patch, whose scale is `s₀`.
"""
@inline jacobian(::Cartesian, patches, o, h::T, n, c::Val, b) where {T} = identity3(T)
@inline jacobian(g::Mapped, patches, o, h::T, n, c::Val, b) where {T} =
    on_affine(g, patches, b) ? identity3(T) : nan33(T)

"""
    inverse_jacobian(g, patches, o, h, n, Val(C), b) -> SMatrix{3,3}

`K^a_i`, the inverse of [`jacobian`](@ref): the identity on a brick and on an affine
patch.
"""
@inline inverse_jacobian(::Cartesian, patches, o, h::T, n, c::Val,
                         b) where {T} = identity3(T)
@inline inverse_jacobian(g::Mapped, patches, o, h::T, n, c::Val, b) where {T} =
    on_affine(g, patches, b) ? identity3(T) : nan33(T)

"""
    jacobian_det(g, patches, o, h, n, Val(C), b) -> 𝒥

`𝒥 = det J`, signed: 1 on a brick and on an affine patch.
"""
@inline jacobian_det(::Cartesian, patches, o, h::T, n, c::Val, b) where {T} = one(T)
@inline jacobian_det(g::Mapped, patches, o, h::T, n, c::Val, b) where {T} =
    on_affine(g, patches, b) ? one(T) : T(NaN)

"""
    handedness(g, patches, h, b) -> s_p

The patch's handedness `s_p = sign 𝒥`, `±1`: 1 on a brick and on an affine patch (whose
scale is positive).
"""
@inline handedness(::Cartesian, patches, h::T, b) where {T} = one(T)
@inline handedness(g::Mapped, patches, h::T, b) where {T} =
    on_affine(g, patches, b) ? one(T) : T(NaN)
