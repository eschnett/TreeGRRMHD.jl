# A layout for the tests only (step 24, rung P1): one patch, the box `[o, o + L]` under a
# smooth periodic displacement, each pair of opposite faces glued to each other, so that
# it is a periodic brick whose mesh is wavy. With `u = ξ/n ∈ [0, 1]ᴰ` the patch's
# fractional coordinate and `φ(u) = Π_e sin(2π m_e u_e)`, `m = (1, 2, 1)`,
#
#     x_i = o_i + L_i (u_i + ε φ(u)),
#
# the same displacement along every axis, periodic in `u` with period 1, so that a point
# and its image across the wrap are one period `L` apart and the glue is smooth, nodes
# on nodes (`glue = :copy`). The wavenumbers differ along the axes: with equal ones the
# analytic frame's areas, sampled at the faces' centres, close every cell to `O(h⁴)` by
# the symmetry of `φ`'s mixed derivatives, and the negative control below would show
# little. The map is not affine (`affine_patch` is `false`), so the scheme runs its
# mapped arithmetic on it; `ε = 0` is the brick under the scale `L/n` taken through that
# arithmetic. `det ∂x/∂u = Π L (1 + ε Σ_e ∂_e φ)`, regular for `2π |m| ε < 1`. Written
# against TreeAMR's atlas interface and TreeMultiPatch's `PatchLayout`, as every layout
# is; `isbits`.
#
# The frame `F` says which geometry the scheme reads on it: `:mesh`, the provider's own
# (the vertices' chords, areas and volumes), or `:centre`, the negative control, whose
# face areas and cell volumes are TreeMultiPatch's `patch_frame` at the face's and the
# cell's centre — the curved cell's to `O(h²)`, not the mesh's, so that the six areas of
# a cell do not sum to zero ("The mapped patch" in `CODE.md`).

import TreeMultiPatch
using TreeMultiPatch: PatchLayout

struct WavyBox{D,T,F} <: PatchLayout{D,T}
    origin::NTuple{D,T}
    extent::NTuple{D,T}
    roots::NTuple{D,Int}
    ε::T
end

WavyBox(origin::NTuple{D}, extent::NTuple{D}, roots::NTuple{D,Integer}, ε;
        frame::Symbol=:mesh) where {D} =
    WavyBox{D,Float64,frame}(Float64.(origin), Float64.(extent), Int.(roots), Float64(ε))

TreeMultiPatch.npatches(::WavyBox) = 1
TreeMultiPatch.patch_roots(w::WavyBox, p) = w.roots
TreeMultiPatch.layout_name(::WavyBox) = "WavyBox"

# Each dimension wraps: the high face glued to the low one, and back, by the identity.
function TreeMultiPatch.layout_glue(w::WavyBox{D}) where {D}
    glue = TreeMultiPatch.glue_list(Val(D))
    id = ntuple(identity, Val(D))
    for d in 1:D
        push!(glue, (from=(1, d, 2), to=(1, d, 1), map=id))
        push!(glue, (from=(1, d, 1), to=(1, d, 2), map=id))
    end
    return glue
end

TreeMultiPatch.chart_aligned(::WavyBox{D}, p, q) where {D} = ntuple(_ -> true, Val(D))

# `φ` and its derivatives in `u`, in the promotion of the layout's type and `u`'s.
@inline wavy_m(e) = e == 2 ? 2 : 1
@inline wavy_k(u, e) = 2 * wavy_m(e) * oftype(float(u), π)
@inline wavy_s(u, e) = sinpi(2 * wavy_m(e) * u)
@inline wavy_c(u, e) = cospi(2 * wavy_m(e) * u)
@inline wavy_φ(u::NTuple{D}) where {D} = prod(ntuple(e -> wavy_s(u[e], e), Val(D)))
@inline wavy_dφ(u::NTuple{D}, a) where {D} =
    wavy_k(u[a], a) * prod(ntuple(e -> e == a ? wavy_c(u[e], e) : wavy_s(u[e], e), Val(D)))
@inline function wavy_ddφ(u::NTuple{D}, a, b) where {D}
    a == b && return -wavy_k(u[a], a)^2 * wavy_φ(u)
    return wavy_k(u[a], a) * wavy_k(u[b], b) *
           prod(ntuple(e -> e == a || e == b ? wavy_c(u[e], e) : wavy_s(u[e], e), Val(D)))
end

@inline wavy_u(w::WavyBox{D}, ξ) where {D} = ntuple(e -> ξ[e] / w.roots[e], Val(D))

@inline function TreeAMR.chart_map(w::WavyBox{D}, ξ, p) where {D}
    u = wavy_u(w, ξ)
    φ = w.ε * wavy_φ(u)
    return ntuple(i -> w.origin[i] + w.extent[i] * (u[i] + φ), Val(D))
end

# `∂φ/∂u_a` once per `a`, from each axis's sine and cosine once (`wavy_dφ`'s numbers, bit
# for bit): the scheme asks for `J` at every face, edge and vertex, and the `D²` entries
# each evaluating `wavy_dφ` took `3D²` sines and cosines where `2D` do.
@inline function TreeAMR.chart_jacobian(w::WavyBox{D}, ξ, p) where {D}
    u = wavy_u(w, ξ)
    s = ntuple(e -> wavy_s(u[e], e), Val(D))
    c = ntuple(e -> wavy_c(u[e], e), Val(D))
    dφ = ntuple(Val(D)) do a
        wavy_k(u[a], a) * prod(ntuple(e -> e == a ? c[e] : s[e], Val(D)))
    end
    return ntuple(Val(D)) do i
        ntuple(Val(D)) do a
            w.extent[i] * ((i == a) + w.ε * dφ[a]) / w.roots[a]
        end
    end
end

@inline function TreeAMR.chart_hessian(w::WavyBox{D}, ξ, p) where {D}
    u = wavy_u(w, ξ)
    return ntuple(Val(D)) do i
        ntuple(Val(D)) do a
            ntuple(Val(D)) do b
                w.extent[i] * w.ε * wavy_ddφ(u, a, b) / (w.roots[a] * w.roots[b])
            end
        end
    end
end

# The logical position of `x`, wrapped into the patch's box: with `y = (x − o)/L` the
# displacement `s = ε φ(y − s)` is one number, found by Newton's method from `s = 0`.
@inline function TreeAMR.chart_locate(w::WavyBox{D}, x) where {D}
    y = ntuple(i -> (x[i] - w.origin[i]) / w.extent[i], Val(D))
    s = zero(y[1])
    for _ in 1:50
        u = ntuple(e -> y[e] - s, Val(D))
        g = s - w.ε * wavy_φ(u)
        dg = 1 + w.ε * sum(ntuple(a -> wavy_dφ(u, a), Val(D)))
        δ = g / dg
        s -= δ
        abs(δ) ≤ 4 * eps(one(s)) && break
    end
    ξ = ntuple(e -> w.roots[e] * mod(y[e] - s, one(s)), Val(D))
    return ξ, 1
end

# The negative control's geometry (`frame = :centre`): the analytic frame at the face's,
# the cell's and the edge's centre, `S[a] = √g ∇ξ^a`, `√g` and `∂x/∂ζ^a` in `ζ = s₀ ξ`
# (here `s₀ = 1`), not the mesh's: the face areas (the cells' two faces of each axis
# too, which the cell's field reads), the volumes and the edges' tangents (step 25).
const CentreFrame = Mapped{<:WavyBox{D,T,:centre} where {D,T}}

function TreeGRRMHD.face_area(g::CentreFrame, patches, o, h::T, n::NTuple{D,Int},
                              va::Val{a}, b) where {T,D,a}
    ζ = TreeGRRMHD.point_x(o, h, n, Val(ntuple(e -> e == a ? 1 : 0, Val(D))))
    s₀ = T(g.s₀)
    S = TreeMultiPatch.area_vectors(g.layout, ntuple(e -> ζ[e] / s₀, Val(D)), 1)
    return a > D ? TreeGRRMHD.unit3(T, va) :
           SVector(ntuple(i -> i ≤ D ? T(S[a][i]) / s₀^(D - 1) : zero(T), Val(3)))
end

function TreeGRRMHD.cell_volume(g::CentreFrame, patches, o, h::T, n::NTuple{D,Int},
                                b) where {T,D}
    ζ = TreeGRRMHD.point_x(o, h, n, Val(ntuple(_ -> 0, Val(D))))
    s₀ = T(g.s₀)
    return T(TreeMultiPatch.volume_element(g.layout, ntuple(e -> ζ[e] / s₀, Val(D)),
                                           1)) / s₀^D
end

function TreeGRRMHD.cell_face_areas(g::CentreFrame, patches, o, h::T, n::NTuple{D,Int},
                                     b) where {T,D}
    return TreeGRRMHD.face_areas_by_query(g, patches, o, h, n, b)
end

# The queries that share a stencil's vertices take the control's areas and volumes face by
# face and cell by cell.
TreeGRRMHD.cell_geometry(g::CentreFrame, patches, o, h::T, n::NTuple{D,Int},
                         b) where {T,D} =
    TreeGRRMHD.cell_geometry_by_query(g, patches, o, h, n, b)
TreeGRRMHD.face_row_areas(g::CentreFrame, patches, o, h::T, n::NTuple{D,Int}, ve::Val{e},
                          vf::Val{f}, vr::Val{r}, b) where {T,D,e,f,r} =
    TreeGRRMHD.face_row_areas_by_query(g, patches, o, h, n, ve, vf, vr, b)

function TreeGRRMHD.edge_chord(g::CentreFrame, patches, o, h::T, n::NTuple{D,Int},
                               va::Val{a}, b) where {T,D,a}
    a > D && return TreeGRRMHD.unit3(T, va)
    J = TreeGRRMHD.jacobian(g, patches, o, h, n, Val(ntuple(e -> e == a ? 0 : 1, Val(D))),
                            b)
    return SVector(J[1, a], J[2, a], J[3, a])
end
