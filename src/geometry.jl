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
# On a non-affine patch the queries are rung P1's (step 24): from the positions of the
# mesh's vertices through `chart_map` — an edge's chord, a face's vector area as half
# the cross product of its diagonals, a cell's volume as the trilinear cell's — and `J`,
# `K` from `chart_jacobian`, computed where a kernel asks and stored nowhere. The cells'
# half of the scheme reads them from step 24; the fields' half is step 25's, and until
# then a field on a non-affine patch is refused (`check_mapped_fields`).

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

On an affine patch every query is [`Cartesian`](@ref)'s. On any other patch they come
from the positions of the mesh's vertices through `chart_map`, and `J`, `K` from
`chart_jacobian` (step 24, rung P1).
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
that is not the layout's (TreeMultiPatch's `check_layout`); a non-affine patch whose
leaves are not all at one level, since a coarse-fine face is the brick's only where a
cell's volume is one number per level (only affine patches refine, "Refinement on a
ball" in `CODE.md`); or a face that is not glued — an outer face, whose walls and hooks
on a forest of patches are rung P2's (step 26). Decided from the replicated forest, so
that every rank refuses alike. Nothing to check on [`Cartesian`](@ref).

A non-affine patch is run from step 24 (rung P1) for the cells' half of the scheme; a
field on one is refused until step 25 ([`check_mapped_fields`](@ref)).
"""
check_geometry(::Cartesian, forest) = nothing
function check_geometry(g::Mapped, forest::Forest{D}) where {D}
    layout = g.layout
    TreeMultiPatch.check_layout(layout, forest)
    levels = Dict{Int,Int}()
    for k in forest.leaves
        p = patch(forest, k)
        if !TreeMultiPatch.affine_patch(layout, p)
            ℓ = get!(levels, p, level(k))
            ℓ == level(k) || throw(ArgumentError(
                "patch $p of the layout is not affine and its leaves lie at the levels " *
                "$ℓ and $(level(k)): only affine patches refine, since the conservative " *
                "transfer and the flux correction at a coarse-fine face are the brick's " *
                "only where a cell's volume is one number per level (CODE.md, " *
                "\"Refinement on a ball\")"))
        end
        for d in 1:D, σ in (-1, 1)
            δ = ntuple(e -> e == d ? σ : 0, Val(D))
            isempty(neighbor_keys(forest, k, δ)) && throw(ArgumentError(
                "the layout's forest has an outer face (patch $p, d = $d, side " *
                "$(σ < 0 ? 1 : 2)): the walls and hooks of a forest of patches, their " *
                "positions mapped through the atlas, are rung P2's (PLAN.md, step 26); " *
                "until then a layout's forest glues every face"))
        end
    end
    return nothing
end

"""
    nonaffine_blocks(g, forest) -> Bool

Whether any leaf of `forest` lies on a non-affine patch of `g`'s layout, from the
replicated forest: `false` on a brick.
"""
nonaffine_blocks(::Cartesian, forest) = false
nonaffine_blocks(g::Mapped, forest) =
    any(k -> !TreeMultiPatch.affine_patch(g.layout, patch(forest, k)), forest.leaves)

"""
    check_mapped_fields(g, forest; 𝔅̄ = nothing, potential = nothing)

Refuse a field on a non-affine patch until step 25 (rung P1b), saying why: a background
`𝔅̄ ≠ 0`, or a potential (`A_j`, `Φ̃`) or an electric field that is not zero, each the
largest absolute value over the owned points, which the caller combined over the ranks.
On a non-affine patch the cells' half of the scheme is the mapped one from step 24, and
the fields' half — the cell's `B^i` from the faces' fluxes, the face-normal field, the
electromotive force and the gauge in logical components, the charge — is still the
brick's; with `B = E = 0` and no potential, that half computes zeros on any mesh, so the
cells' scheme is exact there **(proposed** in step 24). Nothing to check on a brick or
on a layout whose blocks all lie on affine patches.
"""
function check_mapped_fields(g::GeometryProvider, forest; 𝔅̄=nothing, potential=nothing)
    nonaffine_blocks(g, forest) || return nothing
    𝔅̄ === nothing || iszero(𝔅̄) || throw(ArgumentError(
        "the background field 𝔅̄ = $𝔅̄ on a non-affine patch is rung P1b (PLAN.md, step " *
        "25): until then a field on a mapped patch is refused (CODE.md, \"The scheme on " *
        "a mapped patch\")"))
    potential === nothing || iszero(potential) || throw(ArgumentError(
        "the initial potential or electric field reaches $potential on a forest with a " *
        "non-affine patch: the fields on a mapped patch are rung P1b (PLAN.md, step 25), " *
        "and until then a case there has none (CODE.md, \"The scheme on a mapped " *
        "patch\")"))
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
#
# On a non-affine patch (step 24, rung P1) every number comes from the positions of the
# mesh's vertices through `chart_map`, and `J`, `K` from `chart_jacobian` ("The mapped
# patch" in `CODE.md`): computed where a kernel asks, stored nowhere. A missing
# direction (`e > D`) is Cartesian with a unit Jacobian, `x_e = ζ_e`, so that a cell in
# 2D is a prism of thickness `h` and its numbers are per logical length, area and
# volume as in 3D.

# The patch of block `b`.
@inline block_patch(patches, b) = Int(@inbounds patches[b])

# Whether block `b` lies on an affine patch: the per-block branch.
@inline on_affine(g::Mapped, patches, b) =
    TreeMultiPatch.affine_patch(g.layout, block_patch(patches, b))

"""
    brick_block(g, patches, b) -> Bool

Whether the kernels take the brick's arithmetic on block `b`: on every block of a brick
([`Cartesian`](@ref)) and on a block of an affine patch of a layout, where every query is
the brick's folded constant; `false` on a non-affine patch (step 24), where a kernel
reads the mapped chords, areas, volumes and Jacobians. A compile-time `true` on a brick,
so that its kernels are the brick's of before step 23.
"""
@inline brick_block(::Cartesian, patches, b) = true
@inline brick_block(g::Mapped, patches, b) = on_affine(g, patches, b)

@inline nan3(::Type{T}) where {T} = SVector{3,T}(T(NaN), T(NaN), T(NaN))
# `unit3(T, Val(a))`, the unit vector along `a`, is `src/flux.jl`'s.
@inline identity3(::Type{T}) where {T} =
    SMatrix{3,3,T,9}(one(T), zero(T), zero(T), zero(T), one(T), zero(T), zero(T), zero(T),
                     one(T))

# The 3-vector of a `D`-tuple, `pad` along the missing directions.
@inline pad3(x::NTuple{D}, ::Type{T}, pad::SVector{3,T}) where {D,T} =
    SVector(ntuple(e -> e ≤ D ? T(x[e]) : pad[e], Val(3)))

# The physical position of the logical point `ζ` (a 3-vector, `ζ = s₀ ξ`) of patch `p`:
# `chart_map` at `ξ`, and `ζ_e` itself along a missing direction.
@inline function chart_position(g::Mapped, p::Int, ζ::SVector{3,T}, ::Val{D}) where {T,D}
    s₀ = T(g.s₀)
    ξ = ntuple(e -> ζ[e] / s₀, Val(D))
    return pad3(TreeAMR.chart_map(g.layout, ξ, p), T, ζ)
end

# `J^i_a = ∂x^i/∂ζ^a` at the logical point `ζ` of patch `p`: `chart_jacobian`'s `∂x/∂ξ`
# over `s₀`, the identity along a missing direction.
@inline function chart_J(g::Mapped, p::Int, ζ::SVector{3,T}, ::Val{D}) where {T,D}
    s₀ = T(g.s₀)
    ξ = ntuple(e -> ζ[e] / s₀, Val(D))
    Jξ = TreeAMR.chart_jacobian(g.layout, ξ, p)
    return SMatrix{3,3,T,9}(ntuple(Val(9)) do k
        i, a = mod1(k, 3), (k - 1) ÷ 3 + 1
        i ≤ D && a ≤ D ? T(Jξ[i][a]) / s₀ : i == a ? one(T) : zero(T)
    end)
end

@inline det3(J::SMatrix{3,3}) =
    @inbounds J[1, 1] * (J[2, 2] * J[3, 3] - J[2, 3] * J[3, 2]) -
              J[1, 2] * (J[2, 1] * J[3, 3] - J[2, 3] * J[3, 1]) +
              J[1, 3] * (J[2, 1] * J[3, 2] - J[2, 2] * J[3, 1])

# `J⁻¹` by the cofactors: `K^a_i`, rows `∇ζ^a`.
@inline function inv3(J::SMatrix{3,3,T}) where {T}
    c1 = SVector(J[1, 1], J[2, 1], J[3, 1])
    c2 = SVector(J[1, 2], J[2, 2], J[3, 2])
    c3 = SVector(J[1, 3], J[2, 3], J[3, 3])
    r1, r2, r3 = cross3(c2, c3), cross3(c3, c1), cross3(c1, c2)
    d = inv(sum(c1 .* r1))
    return SMatrix{3,3,T,9}(r1[1] * d, r2[1] * d, r3[1] * d, r1[2] * d, r2[2] * d,
                            r3[2] * d, r1[3] * d, r2[3] * d, r3[3] * d)
end

@inline cross3(u::SVector{3}, v::SVector{3}) =
    @inbounds SVector(u[2] * v[3] - u[3] * v[2], u[3] * v[1] - u[1] * v[3],
                      u[1] * v[2] - u[2] * v[1])

# The position of the local vertex `v` of block `b` on its (non-affine) patch `p`, moved
# by `h` along each missing direction `e` with `k[e] == 1`.
@inline function mapped_vertex(g::Mapped, p::Int, o, h::T, v::NTuple{D,Int},
                               k::NTuple{3,Int}=(0, 0, 0)) where {T,D}
    ζ = point_x(o, h, v, Val(ntuple(_ -> 1, Val(D))))
    ζk = SVector(ntuple(e -> e > D && k[e] == 1 ? ζ[e] + h : ζ[e], Val(3)))
    return chart_position(g, p, ζk, Val(D))
end

# The vertex `n + j e_b + k e_c` of block `b`, `b` and `c` possibly missing directions.
@inline function corner_vertex(g::Mapped, p::Int, o, h, n::NTuple{D,Int}, ::Val{bb},
                               ::Val{c}, j::Int, k::Int) where {D,bb,c}
    v = ntuple(e -> n[e] + (e == bb ? j : 0) + (e == c ? k : 0), Val(D))
    off = ntuple(e -> (e == bb && j == 1) || (e == c && k == 1) ? 1 : 0, Val(3))
    return mapped_vertex(g, p, o, h, v, off)
end

# Half the cross product of a quadrilateral's diagonals, `x₁₁ − x₀₀` and `x₀₁ − x₁₀`:
# its vector area, exact for the bilinear face through its four corners.
@inline diagonal_area(x00, x10, x01, x11) = cross3(x11 - x00, x01 - x10) / 2

"""
    point_position(g, patches, o, h, n, Val(C), b) -> SVector{3}

The physical position of the local point `n` of a set whose staggers are `C` in block
`b` of corner `o` and spacing `h`, zero along the missing directions: [`point_x`](@ref)
on [`Cartesian`](@ref) and on an affine patch of [`Mapped`](@ref); on any other patch
`chart_map` at `ξ = ζ/s₀`, `ζ` the logical point `point_x` gives there (step 24).
"""
@inline point_position(::Cartesian, patches, o, h, n, c::Val, b) = point_x(o, h, n, c)
@inline function point_position(g::Mapped, patches, o, h::T, n::NTuple{D,Int}, c::Val,
                                b) where {T,D}
    ζ = point_x(o, h, n, c)
    on_affine(g, patches, b) && return ζ
    return chart_position(g, block_patch(patches, b), ζ, Val(D))
end

"""
    edge_chord(g, patches, o, h, n, Val(a), b) -> SVector{3}

The chord `ℓ_a = (x_{v+e_a} − x_v)/h` of the edge along `a` at local index `n` (between
the vertices `n` and `n + e_a`), per logical length: `e_a` on a brick, on an affine
patch and along a missing direction.
"""
@inline edge_chord(::Cartesian, patches, o, h::T, n, va::Val, b) where {T} = unit3(T, va)
@inline function edge_chord(g::Mapped, patches, o, h::T, n::NTuple{D,Int},
                            va::Val{a}, b) where {T,D,a}
    (a > D || on_affine(g, patches, b)) && return unit3(T, va)
    p = block_patch(patches, b)
    x0 = mapped_vertex(g, p, o, h, n)
    x1 = mapped_vertex(g, p, o, h, ntuple(e -> e == a ? n[e] + 1 : n[e], Val(D)))
    return (x1 - x0) / h
end

"""
    face_area(g, patches, o, h, n, Val(a), b) -> SVector{3}

The vector area `𝐒_a` of the face normal to `a` at local index `n`, per logical area, in
the patch's orientation: `e_a` on a brick and on an affine patch; on any other patch half
the cross product of the face's diagonals over `h²`, `(a, b, c)` cyclic, the discrete
`∂_b x × ∂_c x = 𝒥 ∇ζ^a` (step 24). It depends on the face's four vertices alone, so
that a face shared by two cells has one area and the six of a cell sum to zero, to
rounding. The outward normal along `+ζ^a` is `n_a = s_p 𝐒_a` ([`face_normal`](@ref)).
"""
@inline face_area(::Cartesian, patches, o, h::T, n, va::Val, b) where {T} = unit3(T, va)
@inline function face_area(g::Mapped, patches, o, h::T, n::NTuple{D,Int}, va::Val{a},
                           b) where {T,D,a}
    on_affine(g, patches, b) && return unit3(T, va)
    p = block_patch(patches, b)
    vb, vc = Val(mod1(a + 1, 3)), Val(mod1(a + 2, 3))
    x00 = corner_vertex(g, p, o, h, n, vb, vc, 0, 0)
    x10 = corner_vertex(g, p, o, h, n, vb, vc, 1, 0)
    x01 = corner_vertex(g, p, o, h, n, vb, vc, 0, 1)
    x11 = corner_vertex(g, p, o, h, n, vb, vc, 1, 1)
    return diagonal_area(x00, x10, x01, x11) / (h * h)
end

"""
    face_normal(g, patches, o, h, n, Val(a), b) -> SVector{3}

The covector `n_a = s_p 𝐒_a` of the face normal to `a`, along `+ζ^a`, per logical
area: what the fluxes contract the Cartesian flux with, `F̂_a = n_a,i F^i` (step 24).
"""
@inline face_normal(g::GeometryProvider, patches, o, h, n, va::Val, b) =
    handedness(g, patches, h, b) * face_area(g, patches, o, h, n, va, b)

"""
    cell_volume(g, patches, o, h, n, b) -> V

The volume of the cell at local index `n`, per logical volume, positive: 1 on a brick
and on an affine patch; on any other patch that of the trilinear cell through its
eight vertices (`D = 3`; the bilinear quadrilateral in 2D, the segment in 1D) over
`hᴰ`, exactly `(1/3) Σ x̄_f · 𝐒_f` over its six faces, each face's mean vertex `x̄_f`
and outward vector area (step 24).
"""
@inline cell_volume(::Cartesian, patches, o, h::T, n, b) where {T} = one(T)
@inline function cell_volume(g::Mapped, patches, o, h::T, n::NTuple{D,Int},
                             b) where {T,D}
    on_affine(g, patches, b) && return one(T)
    p = block_patch(patches, b)
    return handedness(g, patches, h, b) * signed_volume(g, p, o, h, n, Val(D))
end

@inline function signed_volume(g, p, o, h::T, n, ::Val{1}) where {T}
    return (mapped_vertex(g, p, o, h, (n[1] + 1,))[1] - mapped_vertex(g, p, o, h, n)[1]) / h
end

@inline function signed_volume(g, p, o, h::T, n, ::Val{2}) where {T}
    X(i, j) = mapped_vertex(g, p, o, h, (n[1] + i, n[2] + j))
    return diagonal_area(X(0, 0), X(1, 0), X(0, 1), X(1, 1))[3] / (h * h)
end

@inline function signed_volume(g, p, o, h::T, n, ::Val{3}) where {T}
    X(i, j, k) = mapped_vertex(g, p, o, h, (n[1] + i, n[2] + j, n[3] + k))
    x000 = X(0, 0, 0)
    # Relative to one vertex, for the rounding: the six areas sum to zero, so the origin
    # does not change the exact volume.
    r100, r010, r001 = X(1, 0, 0) - x000, X(0, 1, 0) - x000, X(0, 0, 1) - x000
    r110, r101, r011 = X(1, 1, 0) - x000, X(1, 0, 1) - x000, X(0, 1, 1) - x000
    r111 = X(1, 1, 1) - x000
    r000 = zero(r100)
    # `x̄_f · 𝐒_f` of a face through `x00, x10, x01, x11` in its own cyclic orientation.
    flux(x00, x10, x01, x11) = sum((x00 + x10 + x01 + x11) .* diagonal_area(x00, x10, x01,
                                                                             x11)) / 4
    # (a, b, c) = (1, 2, 3): corners `(j, k)`; (2, 3, 1): `(k, i)`; (3, 1, 2): `(i, j)`.
    v1 = flux(r100, r110, r101, r111) - flux(r000, r010, r001, r011)
    v2 = flux(r010, r011, r110, r111) - flux(r000, r001, r100, r101)
    v3 = flux(r001, r101, r011, r111) - flux(r000, r100, r010, r110)
    return (v1 + v2 + v3) / (3 * h * h * h)
end

"""
    jacobian(g, patches, o, h, n, Val(C), b) -> SMatrix{3,3}

`J^i_a = ∂x^i/∂ζ^a` at the point `n` of staggers `C`: the identity on a brick and on an
affine patch, whose scale is `s₀`; `chart_jacobian`'s over `s₀` on any other patch, the
identity along a missing direction.
"""
@inline jacobian(::Cartesian, patches, o, h::T, n, c::Val, b) where {T} = identity3(T)
@inline function jacobian(g::Mapped, patches, o, h::T, n::NTuple{D,Int}, c::Val,
                          b) where {T,D}
    on_affine(g, patches, b) && return identity3(T)
    return chart_J(g, block_patch(patches, b), point_x(o, h, n, c), Val(D))
end

"""
    inverse_jacobian(g, patches, o, h, n, Val(C), b) -> SMatrix{3,3}

`K^a_i`, the inverse of [`jacobian`](@ref), whose row `a` is `∇ζ^a`: the identity on a
brick and on an affine patch.
"""
@inline inverse_jacobian(::Cartesian, patches, o, h::T, n, c::Val,
                         b) where {T} = identity3(T)
@inline function inverse_jacobian(g::Mapped, patches, o, h::T, n, c::Val, b) where {T}
    on_affine(g, patches, b) && return identity3(T)
    return inv3(jacobian(g, patches, o, h, n, c, b))
end

"""
    jacobian_det(g, patches, o, h, n, Val(C), b) -> 𝒥

`𝒥 = det J`, signed: 1 on a brick and on an affine patch.
"""
@inline jacobian_det(::Cartesian, patches, o, h::T, n, c::Val, b) where {T} = one(T)
@inline function jacobian_det(g::Mapped, patches, o, h::T, n, c::Val, b) where {T}
    on_affine(g, patches, b) && return one(T)
    return det3(jacobian(g, patches, o, h, n, c, b))
end

"""
    handedness(g, patches, h, b) -> s_p

The patch's handedness `s_p = sign 𝒥`, `±1`: 1 on a brick and on an affine patch (whose
scale is positive); on any other patch the sign of `det ∂x/∂ξ` at the centre of its
first root, which is the patch's sign wherever its map is regular.
"""
@inline handedness(::Cartesian, patches, h::T, b) where {T} = one(T)
@inline function handedness(g::Mapped{L}, patches, h::T, b) where {L,T}
    on_affine(g, patches, b) && return one(T)
    D = layout_dimension(g.layout)
    ζ = SVector(ntuple(e -> e ≤ D ? T(g.s₀) / 2 : zero(T), Val(3)))
    return det3(chart_J(g, block_patch(patches, b), ζ, Val(D))) < 0 ? -one(T) : one(T)
end

@inline layout_dimension(::TreeMultiPatch.PatchLayout{D}) where {D} = D

"""
    logical_light_cone(g, patches, o, h, m, n, Val(C), Val(a), b) -> (λ₋, λ₊)

The coordinate speeds of light along the logical axis `ζ^a` at the point `n`:
[`light_cone`](@ref)`(m, Val(a))` on a brick and on an affine patch, and on any other
patch the light cone of the covector `∇ζ^a = K^a_i`, `−β^i K^a_i ± α √(γ^{ij} K^a_i
K^a_j)` (step 24): what the time step reads, along each logical axis.
"""
@inline function logical_light_cone(g, patches, o, h, m, n, c::Val, va::Val{a},
                                    b) where {a}
    brick_block(g, patches, b) && return light_cone(m, va)
    K = inverse_jacobian(g, patches, o, h, n, c, b)
    return light_cone(m, SVector(K[a, 1], K[a, 2], K[a, 3]))
end
