# The neutrino optical depth on the forest ("Neutrinos", "The optical depth"
# in `CODE.md`): Neilsen et al. (2014)'s local estimate, per species and
# weighting,
#
#     τ_c ← min over the 3^D − 1 neighbours n of ( τ_n + ½ (κ_c + κ_n) ℓ_cn ),
#
# with `κ = κ_a + κ_s` and `ℓ_cn` the proper distance between the two cell
# centres, from the two cells' `γ_ij` averaged. It is a Bellman–Ford
# relaxation: from τ = 0 it rises one cell per sweep to the shortest optical
# path to the outer faces, whose ghosts hold τ = κ = 0. Each sweep reads the
# previous τ and writes the new one apart (Jacobi), so that a sweep is the
# same at any thread count and on any backend.
#
# On a forest of patches (step 31, rung P7) `ℓ_cn` is between the two cells' mapped
# centres, a ghost's in its block's own continuation, and across a kinked glue `Nτ` is
# interpolated with weights that are not negative (`depth_operators`; TreeAMR's
# `glue_positive`, AMR-18). A ghost that extrapolates falls where its source rises, and the
# minimum then need not converge: it ran to negative τ from a surface near a glue, and
# oscillated in an uneven medium.
#
# The sets: `Nτ` holds τ⁰, τ¹ and κ⁰, κ¹ of ν_e, ν̄_e, ν_x (12 variables), with
# one ghost layer — the sweep reads one, and three would triple the fill (the
# design's three, changed in step 17, proposed); an owned-only work set
# holds the new τ and each cell's relative change, which a max-reduction
# turns into the sweep's convergence measure.

# The slots of `Nτ`: τ^α of species i (1 ν_e, 2 ν̄_e, 3 ν_x) at 2(i − 1) + α + 1,
# α = 0 (number-weighted) or 1 (energy-weighted); κ^α the same plus `TAU_K`.
const NTAU = 12
const TAU_K = 6
const NTAU_WORK = 7          # the new τ (6) and the cell's relative change
const TAU_CHANGE = 7

"""
    OpacityEscape()

The outer boundary of `Nτ`: τ = κ = 0 in every ghost beyond an outer face,
so that a neutrino at the face has escaped ("Neutrinos", "The optical
depth" in `CODE.md`). `isbits`, for TreeAMR's `CellBoundary(AllVariables(·))`.
"""
struct OpacityEscape end
(::OpacityEscape)(x, δ) = ntuple(_ -> zero(x[1]), Val(NTAU))

"""
    TabulatedRates(rates::RJS96Rates, composition::EntropyEOS.CompositionView)

The rates and the table's composition together, as the kernels receive them
from an [`M0Leakage`](@ref) with a composition ("Neutrinos", "Field sets and
interface" in `CODE.md`): the composition is evaluated at each cell's state.
`isbits` once adapted to a device, as EntropyEOS's views are.
"""
struct TabulatedRates{R,CV}
    rates::R
    composition::CV
end
Adapt.@adapt_structure TabulatedRates

# The rates at one cell from its row of `P` ("Neutrinos", "Leakage",
# "Where the rates are evaluated" in `CODE.md`). `GrayRates` read only `ρ★`;
# the tabulated rates read `ρ★`, `Yₑ` and `T = 10^u_solved`, and the
# composition there, at the EOS's density. A cell with `ρ★ ≤ 0` or a warm
# start that is not finite, as `P` is before the first fill, has none, by a
# branch.
@inline cell_rates(model::GrayRates{T}, Pc::NTuple) where {T} =
    neutrino_rates(model, Pc[P_RHO], T(NaN), T(NaN), nothing)
@inline function cell_rates(model::TabulatedRates, Pc::NTuple{M,T}) where {M,T}
    ρ★ = Pc[P_RHO]
    u = Pc[P_UEOS]
    (ρ★ > 0 && isfinite(u)) || return no_rates(T)
    t = exp10(u)
    yₑ = Pc[P_YE]
    m = model.rates
    c = EntropyEOS.composition(model.composition, ρ★ * m.ρ_unit, t, yₑ)
    return neutrino_rates(m, ρ★, t, yₑ, CompositionPoint(c))
end
@inline function no_rates(::Type{T}) where {T}
    z = zero(T)
    r = SpeciesRates{T}(z, z, z, z, z, z, z, z, z)
    return (r, r, r)
end

# The opacities `κ⁰ = κ⁰_a + κ⁰_s`, `κ¹ = κ¹_a + κ¹_s` of the three species at
# one cell, from its row of `P`.
@inline function cell_opacities(model, Pw, s::NTuple, b::Int)
    r = cell_rates(model, read_vars(Pw, s, b, Val(NP)))
    return (r[1].κa0 + r[1].κs0, r[1].κa1 + r[1].κs1,
            r[2].κa0 + r[2].κs0, r[2].κa1 + r[2].κs1,
            r[3].κa0 + r[3].κs0, r[3].κa1 + r[3].κs1)
end

@kernel function opacity_kernel!(Tw, @Const(Pw), model, ::Val{D}, ::Val{GT},
                                 ::Val{GP}) where {D,GT,GP}
    I = @index(Global, NTuple)
    b = I[D + 1]
    n = ntuple(e -> I[e], Val(D))
    t = ntuple(e -> n[e] + GT, Val(D))
    κ = cell_opacities(model, Pw, ntuple(e -> n[e] + GP, Val(D)), b)
    @inbounds begin
        Tw[t..., TAU_K + 1, b] = κ[1]
        Tw[t..., TAU_K + 2, b] = κ[2]
        Tw[t..., TAU_K + 3, b] = κ[3]
        Tw[t..., TAU_K + 4, b] = κ[4]
        Tw[t..., TAU_K + 5, b] = κ[5]
        Tw[t..., TAU_K + 6, b] = κ[6]
    end
end

# The proper length of the coordinate displacement `(Δ1, Δ2, Δ3)` between two cells'
# centres, with `γ_ij` the mean of the two cells' (P_GAMMA: xx, xy, xz, yy, yz, zz).
@inline function proper_step(Pw, pc::NTuple{D}, pn::NTuple{D}, b::Int, Δ1::T, Δ2::T,
                             Δ3::T) where {D,T}
    g(k) = @inbounds (Pw[pc..., P_GAMMA + k, b] + Pw[pn..., P_GAMMA + k, b]) / 2
    ℓ² = g(0) * Δ1 * Δ1 + g(3) * Δ2 * Δ2 + g(5) * Δ3 * Δ3 +
         2 * (g(1) * Δ1 * Δ2 + g(2) * Δ1 * Δ3 + g(4) * Δ2 * Δ3)
    return sqrt(ℓ²)
end

# The six τ through the neighbour at `tn`, at the proper distance `ℓ`, where
# lower. A function of its own, so that the closure captures arguments: with
# `best` reassigned in the kernel's loop and captured there, Julia boxed it and
# the sweep allocated at every neighbour (step 20: 7.7 µs a cell, ten times a
# right-hand side's flux phase).
@inline relax_through(best::NTuple{6,T}, Tw, tn, κc::NTuple{6,T}, ℓ::T, b::Int) where {T} =
    ntuple(Val(6)) do k
        @inbounds min(best[k], Tw[tn..., k, b] + (κc[k] + Tw[tn..., TAU_K + k, b]) * ℓ / 2)
    end

# One Jacobi sweep at an owned cell: the new τ into the work set, and the
# largest relative change among the six. A change from or to zero that is
# not zero counts as infinite, so that a sweep converges only once every τ
# is fixed.
@kernel function sweep_kernel!(Sw, @Const(Tw), @Const(Pw), @Const(origins),
                               @Const(spacings), geom, patches, ::Val{D},
                               ::Val{GT}, ::Val{GP}, ::Val{GS}) where {D,GT,GP,GS}
    I = @index(Global, NTuple)
    b = I[D + 1]
    n = ntuple(e -> I[e], Val(D))
    h = @inbounds spacings[b]
    T = typeof(h)
    tc = ntuple(e -> n[e] + GT, Val(D))
    pc = ntuple(e -> n[e] + GP, Val(D))
    sc = ntuple(e -> n[e] + GS, Val(D))
    κc = ntuple(k -> @inbounds(Tw[tc..., TAU_K + k, b]), Val(6))
    best = ntuple(_ -> T(Inf), Val(6))
    r2 = D ≥ 2 ? 1 : 0
    r3 = D ≥ 3 ? 1 : 0
    # On a non-affine patch (step 31) the displacement of the mapped centres.
    brick = brick_block(geom, patches, b)
    C = Val(cell_staggers(Val(D)))
    xc = brick ? zero(SVector{3,T}) :
         point_position(geom, patches, @inbounds(origins[b]), h, n, C, b)
    for o3 in (-r3):r3, o2 in (-r2):r2, o1 in -1:1
        (o1 == 0 && o2 == 0 && o3 == 0) && continue
        o = (o1, o2, o3)
        tn = ntuple(e -> tc[e] + o[e], Val(D))
        pn = ntuple(e -> pc[e] + o[e], Val(D))
        ℓ = if brick
            proper_step(Pw, pc, pn, b, o[1] * h, o[2] * h, o[3] * h)
        else
            nn = ntuple(e -> n[e] + o[e], Val(D))
            Δ = point_position(geom, patches, @inbounds(origins[b]), h, nn, C, b) - xc
            proper_step(Pw, pc, pn, b, Δ[1], Δ[2], Δ[3])
        end
        best = relax_through(best, Tw, tn, κc, ℓ, b)
    end
    change = zero(T)
    for k in 1:6
        old = @inbounds Tw[tc..., k, b]
        new = best[k]
        @inbounds Sw[sc..., k, b] = new
        Δ = abs(new - old)
        rel = iszero(Δ) ? zero(T) : (new > 0 ? Δ / new : T(Inf))
        change = max(change, rel)
    end
    @inbounds Sw[sc..., TAU_CHANGE, b] = change
end

@kernel function sweep_copy_kernel!(Tw, @Const(Sw), ::Val{D}, ::Val{GT},
                                    ::Val{GS}) where {D,GT,GS}
    I = @index(Global, NTuple)
    b = I[D + 1]
    n = ntuple(e -> I[e], Val(D))
    tc = ntuple(e -> n[e] + GT, Val(D))
    sc = ntuple(e -> n[e] + GS, Val(D))
    for k in 1:6
        @inbounds Tw[tc..., k, b] = Sw[sc..., k, b]
    end
end

"""
    OpticalDepth(T = Float64, forest; backend = CPU(), ops, workgroupsize = nothing,
                 layout = nothing)

The neutrino optical depth on `forest` ("Neutrinos", "The optical depth" in
`CODE.md`): the set `Nτ` (τ⁰, τ¹, κ⁰, κ¹ of ν_e, ν̄_e, ν_x, one ghost layer),
an owned-only work set, the ghost schedule and the outer boundary
[`OpacityEscape`](@ref). `ops` are the operators of `Nτ`'s ghost fills and
of its transfer at a regrid, the matter's bounded conservative ones by
default. τ starts at zero.

A forest periodic in every direction has no outer face for τ to be measured
to, and is refused. Faces the forest declares reflecting or outflow are
filled by the schedule, not by the hook: neutrinos escape only through the
other outer faces.

[`opacities!`](@ref) fills κ from `P`, [`sweep!`](@ref) relaxes τ once and
[`converge!`](@ref) until it is fixed. After a regrid that moved the mesh,
[`rebuild`](@ref)`(od)` makes the schedule anew; [`depth_regrid_pairs`](@ref)
are `Nτ`'s and the work set's entries for TreeAMR's `regrid!`.

`layout` *(step 23)*: the TreeMultiPatch layout of the forest, or `nothing` for a brick;
the sweep reads the positions of its geometry provider ([`GeometryProvider`](@ref)), and
on a layout with a kinked glue `Nτ` is interpolated across it without negative weights
([`depth_operators`](@ref); step 31; "Across a glue" in `CODE.md`).
"""
struct OpticalDepth{FT,FS,S,H,O,V,WG,GE,PA}
    Nτ::FT
    work::FS
    ops::Operators
    schedule::S
    hook::H
    origins::O
    spacings::V
    workgroupsize::WG
    geometry::GE                 # the geometry provider (step 23)
    patches::PA                  # per block its patch, `nothing` on a brick
end

"""
    depth_operators(ops::Operators) -> Operators

The operators `ops` of the matter's cells as `Nτ` takes them: the same between levels, and
across a kinked glue of order 2 with no negative weight (TreeAMR's `glue_positive`, AMR-18),
so that a sweep is monotone and no disturbance grows in it. The ghosts nearest a glue are
then first order, an error of at most about `κh/2` in τ a crossing ("Across a glue" in
`CODE.md`). Nothing changes on a brick, which has no glue.
"""
depth_operators(ops::Operators) =
    Operators(; ops.prolongation, ops.restriction, ops.family, ops.bounded,
              vertex_prolongation=ops.vertex_prolongation == 0 ? nothing :
                                  ops.vertex_prolongation, glue=2, glue_positive=true)

function OpticalDepth(::Type{T}, forest::Forest{D}; backend=CPU(),
                      ops=default_ops_U(), workgroupsize=nothing, layout=nothing) where {T,D}
    geom = geometry(T, layout)
    check_geometry(geom, forest)
    all(forest.periodic) && throw(ArgumentError(
        "OpticalDepth needs an outer face: on a forest periodic in every direction the " *
        "optical depth has no boundary to be measured to, and every sweep would raise it."))
    Nτ = FieldSet{T}(forest, NTAU; G=1, centering=cellcentered(D),
                     glue=has_kinked_glue(layout) ? :interpolate : :copy,
                     components=set_components(:Nτ), backend=backend)
    work = FieldSet{T}(forest, NTAU_WORK; G=0, centering=cellcentered(D), backend=backend)
    origins, spacings, patches = block_geometry(geom, forest, T, backend)
    ops = depth_operators(ops)
    return OpticalDepth(Nτ, work, ops, GhostSchedule(Nτ, ops; atlas=layout),
                        CellBoundary(AllVariables(OpacityEscape())), origins, spacings,
                        workgroupsize, geometry_on(backend, geom), patches)
end
OpticalDepth(forest::Forest; kwargs...) = OpticalDepth(Float64, forest; kwargs...)

"""
    rebuild(od::OpticalDepth)

`od` on its forest as the forest now is: a new ghost schedule and the
blocks' geometry, after a regrid that moved the mesh (TreeAMR refuses a
stale schedule). The sets are the same, resized by the regrid.
"""
function rebuild(od::OpticalDepth)
    T = eltype(od.Nτ.work)
    backend = get_backend(od.Nτ.work)
    forest = od.Nτ.forest
    layout = geometry_layout(od.geometry)
    origins, spacings, patches = block_geometry(od.geometry, forest, T, backend)
    return OpticalDepth(od.Nτ, od.work, od.ops, GhostSchedule(od.Nτ, od.ops; atlas=layout),
                        od.hook, origins, spacings, od.workgroupsize, od.geometry, patches)
end

"""
    depth_regrid_pairs(od) -> Tuple

`Nτ`'s and the work set's entries for TreeAMR's `regrid!`: `Nτ` is filled
with its own schedule and hook and transferred with its operators (τ goes
with the mesh, so that the sweeps after a regrid start near the answer; κ
goes too, and is recomputed before the next sweep); the work set is resized
only.
"""
depth_regrid_pairs(od::OpticalDepth) = (od.Nτ => (od.schedule, od.hook), od.work => nothing)

"""
    reset_depth!(od)

τ and κ to zero everywhere, as at construction.
"""
reset_depth!(od::OpticalDepth) = (fill!(od.Nτ.work, 0); od)

"""
    opacities!(od, model, P)

κ⁰ and κ¹ of the three species at every owned cell, from the primitive set
`P` (a `FieldSet` laid out as `MHDFields`' `P`, filled at the owned cells).
"""
function opacities!(od::OpticalDepth, model, P::FieldSet)
    D = length(od.Nτ.G)
    map_blocks!(opacity_kernel!, od.Nτ, od.Nτ.work, P.work, model, Val(D),
                Val(first(od.Nτ.G)), Val(first(P.G)); workgroupsize=od.workgroupsize)
    return od
end

"""
    sweep!(od, P) -> change

One sweep: `Nτ`'s ghosts filled (with [`OpacityEscape`](@ref) at the outer
faces), τ relaxed at every owned cell from its `3^D − 1` neighbours, and the
largest relative change of any τ returned (infinite where a τ left or reached
zero). `P` supplies the metric at the cells and their ghosts, as
`update_primitives!` leaves it.
"""
function sweep!(od::OpticalDepth, P::FieldSet)
    T = eltype(od.Nτ.work)
    D = length(od.Nτ.G)
    fill_ghosts!(od.Nτ, od.schedule; boundary=od.hook)
    GT, GP, GS = Val(first(od.Nτ.G)), Val(first(P.G)), Val(first(od.work.G))
    map_blocks!(sweep_kernel!, od.work, od.work.work, od.Nτ.work, P.work, od.origins,
                od.spacings, od.geometry, od.patches, Val(D), GT, GP, GS; workgroupsize=od.workgroupsize)
    map_blocks!(sweep_copy_kernel!, od.Nτ, od.Nτ.work, od.work.work, Val(D), GT, GS;
                workgroupsize=od.workgroupsize)
    return mesh_mapreduce(identity, max, zero(T), od.work; vars=TAU_CHANGE)
end

"""
    converge!(od, P; tol = max(1e-10, 8eps(T)), maxsweeps = 100_000) -> sweeps

Sweeps until no τ changes by more than `tol` of itself, and the number of
sweeps that took, the last being the one that changed nothing beyond `tol`. The default
allows for the rounding of the set's type `T`, which at `Float32` is coarser than `1e-10`;
`tol = 0` asks for the fixed point to the last bit, which every medium reaches from τ = 0
([`depth_operators`](@ref)).
From τ = 0 that is about as many sweeps as the longest optical path is
cells long; after a regrid, which transfers τ, as many again (a Bellman–Ford
fixed point needs the boundary's information to cross the whole path,
whatever the start), which is why the sweeps go on one per step instead
("The optical depth" in `CODE.md`). Throws if `maxsweeps` are not enough.
"""
function converge!(od::OpticalDepth, P::FieldSet;
                   tol=max(1e-10, 8 * eps(eltype(od.Nτ.work))), maxsweeps::Integer=100_000)
    for k in 1:maxsweeps
        sweep!(od, P) ≤ tol && return k
    end
    throw(ErrorException(
        "converge!: the optical depth still changed by more than $tol after $maxsweeps " *
        "sweeps; a sweep moves τ by one cell, so the mesh is larger than that many cells " *
        "across or τ grows without bound."))
end
