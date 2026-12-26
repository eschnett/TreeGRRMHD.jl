# The field sets of the scheme: where every quantity lives, in any dimension.
#
# A block's cells sit at half-integer positions between integer vertices,
# and TreeAMR's centerings put each quantity where its equation puts it
# ("Where the fields live" and "Field sets" in `CODE.md`):
#
#   * the ten conserved matter variables, with `𝔈`, at cells;
#   * `A_j` on the edges along `j` — cell-like along `j`, vertex-like across;
#   * `𝔅ᵈ = [dij] ∂ᵢ A_j` on the faces normal to `d` — vertex-like along `d`,
#     cell-like across;
#   * the gauge scalar `Φ̃ = √γ Φ` at vertices.
#
# The matter code is generic in `D ∈ {1, 2, 3}` with three-component fields,
# so a quantity that belongs to a direction the mesh does not have still
# exists: it takes the centering that remains once the missing directions are
# dropped. An edge along a missing direction is vertex-like in every present
# one (in 1D, `A_y` and `A_z` sit at the vertices), and a face normal to a
# missing direction is cell-like in every present one (in 1D, `𝔅ʸ` and `𝔅ᶻ`
# are cell-centered). That is exactly the restriction of the 3D centering to
# the present dimensions, which is what `edge_centering` and
# `face_centering` compute — TreeAMR's `edgecentered(D, d)` and
# `facecentered(D, d)` for `d ≤ D`, and the remainder for `d > D`.
#
# Ghost widths: every evolved set and every set a reconstruction reads has
# `G = 3`, the width the table in `CODE.md` reserves for the higher-order
# reconstructions of step 7 (PLM reads two). The fluxes and the EMFs are
# computed over the closed ranges and never exchanged, `G = 0`. One width for
# all the ghosted sets is what lets one stored index serve a cell of `U`, of
# `P` and the cell-like faces of `B` in 1D; the kernels still take one
# `Val(G)` per set they read ("Sharp edges" in `CODE.md`).

"""
    edge_centering(::Val{D}, j) -> NTuple{D,Symbol}

The centering of an edge along direction `j ∈ 1:3` on a `D`-dimensional
mesh: `:cell` along `j`, `:vertex` along every other present direction.
For `j ≤ D` it is TreeAMR's `edgecentered(D, j)`; for a direction the mesh
does not have, the edge is vertex-like in every present one ("Where the
fields live" in `CODE.md`: in 1D, `A_y` and `A_z` live at the vertices).
"""
edge_centering(::Val{D}, j::Integer) where {D} = ntuple(e -> e == j ? :cell : :vertex, D)

"""
    face_centering(::Val{D}, d) -> NTuple{D,Symbol}

The centering of a face normal to direction `d ∈ 1:3` on a `D`-dimensional
mesh: `:vertex` along `d`, `:cell` along every other present direction.
For `d ≤ D` it is TreeAMR's `facecentered(D, d)`; normal to a direction
the mesh does not have, it is cell-like everywhere (in 1D, `𝔅ʸ` and `𝔅ᶻ`
are cell-centered).
"""
face_centering(::Val{D}, d::Integer) where {D} = ntuple(e -> e == d ? :vertex : :cell, D)

"""Number of slots of the diagnostics set `X`: see [`MHDFields`](@ref)."""
const NX = 35
# The diagnostics set's slots. 1–9 count the implicit stages that set each of
# the nine `OhmStageResult` flag bits, in bit order; then the stages whose
# returned state the policy had repaired, the `|` of their policy flags (a
# number below 2¹⁸, exact in Float32 and wider; the policy's bits only, never
# the EOS evaluation's), the recoveries the stages made and
# the most any one stage made, the cells the reset wrote back as the stage
# limiter, and the cell's light speed, for the time step. *(Added in step 6:)*
# the cells the reset wrote back as the step limiter, and what those writes
# changed in `√γ D` and `√γ τ` — the rest mass and the energy the reset
# injects into the state, since only the step limiter's writes reach it
# ("Floors, the atmosphere and the magnetosphere" in `CODE.md`). Counts and
# sums accumulate per cell over a chunk and are reduced once at its end ("The
# implicit stage solve" in `CODE.md`: "reduced per chunk").
const X_OHM = 1
const X_POLICY = 10
const X_POLICY_OR = 11
const X_RECOVERIES = 12
const X_MAX_RECOVERIES = 13
const X_RESETS = 14
const X_LIGHT = 15
const X_STEP_RESETS = 16
const X_INJECTED_D = 17
const X_INJECTED_TAU = 18
# *(Added in step 7:)* the cell's `Σ_d (𝔅ᵈ[n + e_d] − 𝔅ᵈ[n])`, `h ∇·𝔅`, written by
# `max_div_B` when it is asked.
const X_DIVB = 19
# *(Added 2026-10-24, stage 3 of the recovery pipeline:)* how each site's
# recoveries were seeded inside a step, three counts per site: `cold` (from
# the state, `state_guesses`: the cell's first recovery in the step), `warm`
# (from the cell's latest recovery in the step, the step cache) and `reused`
# (its input was the cached one bit for bit, and EntropyEOS was not called).
# The sites are the right-hand side's recovery, the stage solve's first one
# (the predictor, or `IdealConductor`'s), the reset as the stage limiter and as
# the step limiter; the stage solve's later recoveries are `X_RECOVERIES`'s.
# Counted only while `evolve!` steps (the cache is active); a recovery outside
# a step is today's cold one and is not counted here ("The step cache" in
# `CODE.md`).
const X_SEEDS = 20
const SITE_RHS = 1
const SITE_STAGE = 2
const SITE_STAGE_LIMITER = 3
const SITE_STEP_LIMITER = 4
const N_SITES = 4
# *(Added in step 13:)* what the step limiter's writes changed in `√γ D Yₑ`, the
# lepton number the reset injects, beside `X_INJECTED_D` and `X_INJECTED_TAU`.
const X_INJECTED_DYE = X_SEEDS + 3 * N_SITES
# *(Added in step 13:)* the step limiter's writes that floored the entropy
# (`FLAG_POL_S_FLOORED`) on a state the policy did not send to the atmosphere,
# and what they changed in `√γ τ`: the cold edge's cost, where a star lies on
# the window's minimum ("Validation ladder" 7 in `CODE.md`).
const X_S_FLOORS = X_INJECTED_DYE + 1
const X_S_FLOOR_TAU = X_INJECTED_DYE + 2
# *(Added in step 19:)* the largest `|d ln(√γ D Yₑ)/dt|` the neutrinos' emission
# gave the cell in the chunk (`neutrino_tally`).
const X_NU_RATE = X_INJECTED_DYE + 3
const N_OHM_BITS = 9

"""Number of slots of the primitive set `W` the matter's ghost fill prolongates."""
const NW = 9
# The slots of `W` (added in step 8; decided by Erik 2026-10-15, "Refinement"
# in `CODE.md`): the rest-mass density `ρ★`, the entropy per baryon `s`, the
# electron fraction `Yₑ`, the contravariant `uⁱ = W vⁱ` and the contravariant,
# undensitized `Eⁱ`. Values at the cell centres, copied at same-level faces and
# kept within the parent's and its face neighbours' range at refinement
# boundaries by the bounded conservative prolongation (`default_ops_W`; decided
# by Erik 2026-10-23), so that each variable of a ghost lies within its
# neighbours' range: `ρ★ > 0` and `s`, `Yₑ` in their windows wherever theirs
# are, `uⁱ` (unbounded, unlike `vⁱ`) any value.
const W_RHO = 1
const W_S = 2
const W_YE = 3
const W_U = 4
const W_E = 7
# *(Added in step 28, rung P4:)* on a layout with a kinked glue, six slots more, which no
# kernel reads as primitives: the cell's Cartesian densitized field (the curl's, from its
# owned faces) as the pair `(𝔅_{yz}, 𝔅_{xz}, 𝔅_{xy}) = (𝔅ˣ, −𝔅ʸ, 𝔅ᶻ)` (`w_pair`), and its
# Cartesian `A_i` (the mean of its edges through `K`). `W` is
# interpolated across a kinked glue, and the pass after its fill writes the faces' `𝔅`
# and the edges' `A` beyond the glue from them ("Across a glue" in `CODE.md`):
# [`kinked_ghosts!`](@ref).
const W_B = 10
const W_A = 13
const NW_KINKED = 15

"""
    w_pair(𝔅) -> SVector{3}

The axial vector `𝔅ⁱ` as the antisymmetric pair `W`'s slots `W_B` hold, `(𝔅_{yz}, 𝔅_{xz},
𝔅_{xy}) = (𝔅ˣ, −𝔅ʸ, 𝔅ᶻ)`, the indices of each increasing as TreeAMR declares them; its own
inverse.
"""
@inline w_pair(𝔅) = SVector(𝔅[1], -𝔅[2], 𝔅[3])

# --- The sets' variables as tensor components ----------------------------------
#
# Every set whose variables are Cartesian tensor components and that a schedule is built
# for declares them as such (TreeAMR 0.3.6, its M24), and TreeAMR derives what a mirror,
# a quarter turn and a half turn do to each variable, which no set here writes by hand
# ("Every patch: symmetric balls" in `CODE.md`). The densities, the energies, the
# entropies, `Yₑ`, `Φ̃` and `α` are scalars; `S_i`, `𝔈ⁱ`, `uⁱ`, `Eⁱ` and `βⁱ` vectors
# (under a signed permutation of the axes an upper and a lower index transform alike);
# `γ_ij` and `K_ij` symmetric. A vector has its three components on every mesh: TreeAMR
# leaves an index past `D` alone.
#
# The staggered sets' numbers are integrals over mesh elements — `A_d` and `EMF_d` the
# circulations along an edge, the fluxes `F_d` and `Fν_d` through a face — and so
# components in a patch's **chart basis** (TreeAMR 0.3.9, its M25; AMR-16 here): `A_d`
# and `EMF_d` of a chart one-form, a flux of a scalar a chart vector, of `S_i` or `𝔈ⁱ` a
# tensor Cartesian in its first index and chart in its face index. Each holds one chart
# component a set, so a field's components with an index up to `D` lie in a **group**
# of sets that a glue's signed permutation carries onto each other ([`chart_groups`](@ref)).
# A component past `D` (`A_z` and `EMF_z` in 2D, `A_y`, `A_z` in 1D) is Cartesian: no map
# moves an axis past the mesh's `D`, and on a mapped patch that axis is the Cartesian one
# (`x₃ = ζ₃`), so it is a scalar at its points, interpolated across a kinked glue like
# `Φ̃` ("Points and mesh elements" in `CODE.md`). On a brick the chart basis is the
# Cartesian one, and a chart set fills, unifies and regrids as before. `𝔅ᵈ`, derived from
# `A`, declares nothing, and neither do the scratch sets no schedule is built for (`P`,
# `X`, the step cache, the work sets), which a forest with a mirror would need declared.

scalar_component(name::Symbol) = TensorField(name, 0)[]
vector_components(name::Symbol) = (v = TensorField(name, 1); [v[1], v[2], v[3]])
# The upper triangle row by row, `xx, xy, xz, yy, yz, zz`, as `Mv` stores it.
symmetric_components(name::Symbol) =
    (t = TensorField(name, 2; symmetric=(1, 2)); [t[i, j] for i in 1:3 for j in i:3])

"""
    set_components(set::Symbol) -> Vector

The variables of the Cartesian set `set` as components of TreeAMR's `TensorField`s, one
per slot in the slots' order, for `FieldSet`'s `components`: `:U` (`√γ D`, `√γ S_i`,
`√γ τ`, `√γ D Yₑ`, `√γ D s`, `𝔈ⁱ`), `:W` (`ρ★`, `s`, `Yₑ`, `uⁱ`, `Eⁱ`), `:Φ` (`Φ̃`),
`:Mv` (`α`, `βⁱ`, `γ_ij`, `K_ij`), `:Nν` (`N` and `𝓔` of each species) or `:Nτ` (`τ⁰`,
`τ¹` of each species, then `κ⁰`, `κ¹`). The staggered sets' are
[`chart_components`](@ref)' ("Every patch: symmetric balls" in `CODE.md`).
"""
function set_components(set::Symbol)
    set === :U && return [scalar_component(:D); vector_components(:S);
                          scalar_component(:τ); scalar_component(:DYₑ);
                          scalar_component(:Ds); vector_components(:𝔈)]
    set === :W && return [scalar_component(:ρ★); scalar_component(:s);
                          scalar_component(:Yₑ); vector_components(:u);
                          vector_components(:E)]
    set === :Φ && return [scalar_component(:Φ̃)]
    set === :Mv && return [scalar_component(:α); vector_components(:β);
                           symmetric_components(:γ); symmetric_components(:K)]
    set === :Nν && return [scalar_component(Symbol(q, i)) for i in 1:3 for q in (:N, :𝓔)]
    set === :Nτ && return [scalar_component(Symbol(q, α, :_, i))
                           for q in (:τ, :κ) for i in 1:3 for α in 0:1]
    throw(ArgumentError(
        "set_components knows the Cartesian sets :U, :W, :Φ, :Mv, :Nν and :Nτ, got " *
        ":$set; a staggered set's components are in a patch's chart basis and depend on " *
        "the dimension and the set's axis: `chart_components(:$set, D, d)` (AMR-16)"))
end

# The flux through chart face `a` of a scalar, a chart vector, and of a Cartesian vector,
# a tensor Cartesian in the vector's index and chart in the face's (`TensorField(…; basis
# = (:cartesian, :chart))`), each named by `F` before the field's own name.
scalar_flux(name::Symbol, a) = TensorField(Symbol(:F, name), 1; basis=:chart)[a]
vector_flux(name::Symbol, a) =
    (t = TensorField(Symbol(:F, name), 2; basis=(:cartesian, :chart)); [t[i, a] for i in 1:3])

"""
    chart_components(set::Symbol, D, d) -> Vector

The variables of the staggered set `set` along axis `d` on a `D`-dimensional forest as
components of TreeAMR's `TensorField`s, for `FieldSet`'s `components` (AMR-16, TreeAMR
0.3.9): `:A` and `:EMF`, the edge set along `d`, hold the chart one-form's component
`d`, and `:F` and `:Fν`, the face set normal to `d`, the flux through chart face `d` of
every variable of `U` and `Nν`, in their slots' order. A component with `d > D` is
Cartesian, a scalar under every map. "Points and mesh elements" in `CODE.md`.
"""
function chart_components(set::Symbol, D::Integer, d::Integer)
    if set === :A || set === :EMF
        return [d ≤ D ? TensorField(set, 1; basis=:chart)[d] : TensorField(set, 1)[d]]
    end
    # In the order of `set_components(:U)` and `(:Nν)`, slot for slot.
    set === :F && return [scalar_flux(:D, d); vector_flux(:S, d); scalar_flux(:τ, d);
                          scalar_flux(:DYₑ, d); scalar_flux(:Ds, d); vector_flux(:𝔈, d)]
    set === :Fν && return [scalar_flux(Symbol(q, i), d) for i in 1:3 for q in (:N, :𝓔)]
    throw(ArgumentError(
        "chart_components knows the staggered sets :A, :EMF, :F and :Fν, got :$set; " *
        "the Cartesian sets' are `set_components(:$set)`, and `𝔅ᵈ`, derived from `A`, " *
        "declares none"))
end

"""
    chart_group(sets, D) -> SetGroup

The members of the staggered sets `sets` (one per axis, in order) whose axis is up to
`D`, as one TreeAMR `SetGroup`: the sets a glue's signed permutation carries onto each
other (AMR-16). Its fill and its `unify!` read each member's ghosts and copies across a
glue that exchanges axes from the member that holds them; on a brick each member is
its own image and the group's fill is the members' bit for bit.
"""
chart_group(sets, D::Integer) = SetGroup(sets[1:D]...)

"""
    has_kinked_glue(layout) -> Bool

Whether `layout` glues two patches whose grids do not continue node on node into each
other, TreeAMR's `chart_aligned` not `true` along every dimension (a layout without the
method aligned only with itself, TreeAMR's rule): the balls and the five-patch disk, not
the annulus or a self-glued box ([`kinked_faces`](@ref)). `false` for a brick.
"""
has_kinked_glue(::Nothing) = false
function has_kinked_glue(layout)
    aligned(p, q) = p == q ||
                    (hasmethod(TreeAMR.chart_aligned, Tuple{typeof(layout),Int,Int}) &&
                     all(TreeAMR.chart_aligned(layout, p, q)))
    return any(g -> !aligned(g.from[1], g.to[1]), TreeMultiPatch.layout_glue(layout))
end

"""
    kinked_components(:W) -> Vector

`W`'s components on a layout with a kinked glue: [`set_components`](@ref)`(:W)`, then
the cell's field as the antisymmetric pair `𝔅_{jk}`, an axial vector (TreeAMR's rule), its
indices increasing: the slots hold `𝔅_{yz} = 𝔅ˣ`, `𝔅_{xz} = −𝔅ʸ` and `𝔅_{xy} = 𝔅ᶻ`
([`w_pair`](@ref)); and the Cartesian covector `A_i`.
"""
function kinked_components(set::Symbol)
    set === :W || throw(ArgumentError(
        "only `W` carries the slots of a kinked glue, got :$set"))
    𝔅 = TensorField(:𝔅, 2; antisymmetric=(1, 2))
    return [set_components(:W); 𝔅[2, 3]; 𝔅[1, 3]; 𝔅[1, 2]; vector_components(:A)]
end

"""
    MHDFields

Every field set the scheme uses on one forest ("Field sets" in `CODE.md`):

| field | centering | nvars | `G` | role |
|---|---|---|---|---|
| `U` | cell | 10 | 3 | evolved: `√γ D, √γ S_i, √γ τ, √γ D Yₑ, √γ D s, 𝔈ⁱ` |
| `A[j]`, `j = 1:3` | edge along `j` | 1 | 3 | evolved: the covariant `A_j` |
| `Φ` | vertex | 1 | 3 | evolved: the gauge scalar `Φ̃ = √γ Φ` |
| `P` | cell | 30 | 3 | scratch: the primitives, `E`, `B`, `q`, the cell metric |
| `W` | cell | `NW` | 3 | scratch: `ρ★, s, Yₑ, uⁱ, Eⁱ`, the matter's ghost fill (step 8) |
| `B[d]`, `d = 1:3` | face normal to `d` | 1 | 3 | scratch: `𝔅ᵈ = curl A + 𝔅̄`, every RHS |
| `F[d]`, `d = 1:D` | face normal to `d` | 10 | 0 | scratch: the matter fluxes |
| `EMF[j]`, `j = 1:3` | edge along `j` | 1 | 0 | scratch: the electromotive force |
| `X` | cell | `NX` | 0 | scratch: per-cell tallies, the reset's injection, the light speed, `h∇·𝔅`, the recoveries' seeds |

The state vector is over [`evolved_sets`](@ref)`(f) = (U, A[1], A[2], A[3],
Φ)`, in that order (AMR-1, TreeAMR 0.2.1). Build it with
[`mhd_fields`](@ref).

`AG`, `FG` and `EG` are the chart groups of `A`, `F` and `EMF` (AMR-16, TreeAMR 0.3.9):
TreeAMR `SetGroup`s of their members along the axes up to `D`, which a glue's signed
permutation carries onto each other ([`chart_group`](@ref)). They are filled, unified
and regridded as one ("Across a glue" in `CODE.md`).
"""
struct MHDFields{D,FU,FA,FΦ,FP,FB,FF,FE,FX,GA,GF,GE}
    U::FU
    A::FA          # NTuple{3,FieldSet}
    Φ::FΦ
    P::FP
    W::FP          # the primitives the matter's ghost fill prolongates (step 8)
    B::FB          # NTuple{3,FieldSet}
    F::FF          # NTuple{D,FieldSet}
    EMF::FE        # NTuple{3,FieldSet}
    X::FX
    AG::GA         # SetGroup of A[1:D]
    FG::GF         # SetGroup of F[1:D]
    EG::GE         # SetGroup of EMF[1:D]
    valD::Val{D}
end

"""
    mhd_fields(T, forest; G=3, backend=CPU(), layout=nothing, glue) -> MHDFields

The field sets of the scheme over `forest`, in the element type `T` and on
`backend`, with ghost width `G` for every ghosted set (see
[`MHDFields`](@ref)). Requires `N ≥ 2G + 2` (TreeAMR's invariant for a
vertex-like dimension), which a staggered set imposes in every dimension.

`layout` *(step 23)*: `nothing` for a brick, or the TreeMultiPatch layout whose forest
`forest` is, which is checked (`check_layout`); `glue` is how every set takes its
ghosts across the layout's glues, TreeAMR's `:copy` or `:interpolate` ("Across a glue" in
`CODE.md`): by default `:interpolate` on a layout with a kinked glue
([`has_kinked_glue`](@ref)), where TreeAMR refuses `:copy` at the patch corners, and
`:copy` on any other. Pass the same `layout` to [`MHDProblem`](@ref).

`U`, `W` and `Φ̃` declare their variables as Cartesian tensor components
([`set_components`](@ref)), and `A`, `F` and `EMF` as components in a patch's chart basis
([`chart_components`](@ref)), each kind's members along the axes up to `D` one group
(AMR-16; "Points and mesh elements" in `CODE.md`). `B` declares none.
"""
function mhd_fields(::Type{T}, forest::Forest{D}; G::Integer=3,
                    backend=CPU(), layout=nothing,
                    glue::Symbol=has_kinked_glue(layout) ? :interpolate : :copy) where {T,D}
    layout === nothing || TreeMultiPatch.check_layout(layout, forest)
    G ≥ 2 || throw(ArgumentError(
        "the ghosted sets need G ≥ 2: the piecewise-linear reconstruction reads " *
        "two cells beyond a face, and the curl reads one edge beyond a stored face; " *
        "got G = $G. CODE.md's table reserves G = 3 for PPM, WENO-Z and MP5 (step 7)."))
    fs(nvars, g, c; components=nothing) =
        FieldSet{T}(forest, nvars; G=g, centering=c, glue=glue, components=components,
                    backend=backend)
    vD = Val(D)
    U = fs(NU, G, cellcentered(D); components=set_components(:U))
    # The potentials. A block owns both face planes of a vertex-like
    # dimension (TreeAMR 0.3, closed blocks), so a closed box is
    # mirror-symmetric without AMR-8's symmetric walls.
    A = ntuple(j -> fs(1, G, edge_centering(vD, j); components=chart_components(:A, D, j)),
               3)
    Φ = fs(1, G, vertexcentered(D); components=set_components(:Φ))
    P = fs(NP, G, cellcentered(D))
    # On a layout with a kinked glue `W` carries `𝔅ⁱ` and `A_i` for the pass beyond it.
    kinked = has_kinked_glue(layout)
    W = fs(kinked ? NW_KINKED : NW, G, cellcentered(D);
           components=kinked ? kinked_components(:W) : set_components(:W))
    B = ntuple(d -> fs(1, G, face_centering(vD, d)), 3)
    F = ntuple(d -> fs(NU, 0, face_centering(vD, d); components=chart_components(:F, D, d)),
               D)
    EMF = ntuple(j -> fs(1, 0, edge_centering(vD, j);
                         components=chart_components(:EMF, D, j)), 3)
    X = fs(NX, 0, cellcentered(D))
    AG, FG, EG = chart_group(A, D), chart_group(F, D), chart_group(EMF, D)
    return MHDFields{D,typeof(U),typeof(A),typeof(Φ),typeof(P),typeof(B),typeof(F),
                     typeof(EMF),typeof(X),typeof(AG),typeof(FG),typeof(EG)}(
        U, A, Φ, P, W, B, F, EMF, X, AG, FG, EG, vD)
end

"""
    evolved_sets(f::MHDFields) -> (U, A₁, A₂, A₃, Φ̃)

The evolved field sets, in the order of the state vector's segments: the
tuple TreeAMR's multi-set `statevector`, `scatter!`, `gather!`,
`stateview` and `statearray` take (AMR-1). `B` is not among them: it is
recomputed from `A` in every right-hand side and is never state ("Sharp
edges" in `CODE.md`).
"""
evolved_sets(f::MHDFields) = (f.U, f.A[1], f.A[2], f.A[3], f.Φ)

"""
    grouped(sets, f::MHDFields) -> Tuple

`sets`, a tuple of the evolved sets in [`evolved_sets`](@ref)' order (with neutrinos, `Nν`
after them), with `A`'s chart group `f.AG` in place of its members: the form TreeAMR's
`unify!`, `isunified` and `unified_deviation` take, whose members stand in the state's
segments in order, so that `stateview(u, grouped(sets, f), i)` is
`stateview(u, sets, i)` (AMR-16, TreeAMR 0.3.9). `grouped(schedules, f)` of the
schedules the same way gives the group's tuple of member schedules.
"""
grouped(sets::Tuple{Vararg{FieldSet}}, f::MHDFields{D}) where {D} =
    (sets[1:(SEG_A - 1)]..., f.AG, sets[(SEG_A + D):end]...)
grouped(schedules::Tuple, f::MHDFields{D}) where {D} =
    (schedules[1:(SEG_A - 1)]..., schedules[SEG_A:(SEG_A + D - 1)],
     schedules[(SEG_A + D):end]...)

# The segment of each evolved set in `evolved_sets`.
const SEG_U = 1
const SEG_A = 2            # A_j is segment SEG_A + j - 1
const SEG_Φ = 5
