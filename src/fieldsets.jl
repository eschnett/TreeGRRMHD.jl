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
# The staggered sets declare nothing — `A_d`, the fluxes `F_d` and `Fν_d` and the
# `EMF_d`: their numbers are components along a patch's chart axes, which a Cartesian
# declaration would misstate on a patch whose axes are not the Cartesian ones. They wait
# for AMR-16's chart basis (`CODE.md`, "Requests still waiting"); `𝔅ᵈ`, derived from `A`,
# with them. Nor do the scratch sets no schedule is built for (`P`, `X`, the step cache,
# the work sets), which a forest with a mirror would need declared.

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
`τ¹` of each species, then `κ⁰`, `κ¹`). The staggered sets have none until AMR-16 ("Every
patch: symmetric balls" in `CODE.md`).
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
        ":$set; the staggered sets declare no components until AMR-16, whose chart " *
        "basis they need"))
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
"""
struct MHDFields{D,FU,FA,FΦ,FP,FB,FF,FE,FX}
    U::FU
    A::FA          # NTuple{3,FieldSet}
    Φ::FΦ
    P::FP
    W::FP          # the primitives the matter's ghost fill prolongates (step 8)
    B::FB          # NTuple{3,FieldSet}
    F::FF          # NTuple{D,FieldSet}
    EMF::FE        # NTuple{3,FieldSet}
    X::FX
    valD::Val{D}
end

"""
    mhd_fields(T, forest; G=3, backend=CPU(), layout=nothing, glue=:copy) -> MHDFields

The field sets of the scheme over `forest`, in the element type `T` and on
`backend`, with ghost width `G` for every ghosted set (see
[`MHDFields`](@ref)). Requires `N ≥ 2G + 2` (TreeAMR's invariant for a
vertex-like dimension), which a staggered set imposes in every dimension.

`layout` *(step 23)*: `nothing` for a brick, or the TreeMultiPatch layout whose forest
`forest` is, which is checked (`check_layout`); `glue` is how every set takes its
ghosts across the layout's glues, TreeAMR's `:copy` (the default) or `:interpolate`
("Across a glue" in `CODE.md`). Pass the same `layout` to [`MHDProblem`](@ref).

`U`, `W` and `Φ̃` declare their variables as Cartesian tensor components
([`set_components`](@ref)); the staggered sets declare none until AMR-16 ("Every patch:
symmetric balls" in `CODE.md`).
"""
function mhd_fields(::Type{T}, forest::Forest{D}; G::Integer=3,
                    backend=CPU(), layout=nothing, glue::Symbol=:copy) where {T,D}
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
    A = ntuple(j -> fs(1, G, edge_centering(vD, j)), 3)
    Φ = fs(1, G, vertexcentered(D); components=set_components(:Φ))
    P = fs(NP, G, cellcentered(D))
    W = fs(NW, G, cellcentered(D); components=set_components(:W))
    B = ntuple(d -> fs(1, G, face_centering(vD, d)), 3)
    F = ntuple(d -> fs(NU, 0, face_centering(vD, d)), D)
    EMF = ntuple(j -> fs(1, 0, edge_centering(vD, j)), 3)
    X = fs(NX, 0, cellcentered(D))
    return MHDFields{D,typeof(U),typeof(A),typeof(Φ),typeof(P),typeof(B),typeof(F),
                     typeof(EMF),typeof(X)}(U, A, Φ, P, W, B, F, EMF, X, vD)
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

# The segment of each evolved set in `evolved_sets`.
const SEG_U = 1
const SEG_A = 2            # A_j is segment SEG_A + j - 1
const SEG_Φ = 5
