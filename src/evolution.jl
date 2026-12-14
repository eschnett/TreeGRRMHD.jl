# The right-hand side, the implicit stage and the reset: the kernels that
# write the field sets, and the order they run in ("The right-hand side" in
# `CODE.md`).
#
#   1. `scatter!` the multi-set state; `fill_ghosts!` the potentials.
#   2. `𝔅 = curl A + 𝔅̄` on every stored face (`src/curl.jl`).
#   3. At the owned cells the metric, `B` averaged to the cell, and the
#      hydrodynamic recovery, into `P` and the primitive set `W`; `W`'s
#      ghost fill (copies at same-level faces, the bounded conservative
#      prolongation centred on the parent at refinement boundaries); at every
#      ghost cell `P` from `W` by forward EOS evaluation, with the ghost's own
#      `B` — no ghost is recovered, and the conserved ghosts are not written
#      (amended in step 8, and 2026-10-23).
#   4. `q = ∇·E` at the owned cells.
#   5. (`T_ab` for the spacetime is not part of it: `src/adm_matter.jl`.)
#   6. Reconstruction and the Riemann fluxes into `F_d` over the closed face
#      ranges; the EMF into `EMF_j` over the closed edge ranges;
#      `unify!` on both.
#   7. `du`: the flux divergence plus the explicit sources for the matter;
#      `−EMF_j − ∂_j(αΦ − βᵏA_k)` for `A_j`; the gauge equation for `Φ̃`.
#   8. The prescribed walls' `du`, the hook's rate; `unify!(du)` over every
#      evolved set ("Every state is unified").
#
# The implicit stage solve runs on the owned cells between explicit
# evaluations and writes only `𝔈` (step 3; "The implicit stage solve"), and
# the reset runs after it as the stage limiter and once more on each step's
# result as the step limiter ("Floors, the atmosphere and the magnetosphere").
#
# **Index conventions.** Every kernel works with *local* indices `n`: the owned
# points of a set are `1 … N` along each dimension, ghosts lie outside, and a
# set of ghost width `G` stores local `n` at `n + G`. A launch with
# `stored = true` hands the kernel stored indices, which it converts with
# `n = s − G`; the default and the `closed = true` launches hand it local
# indices directly ("Sharp edges" in `CODE.md`). A cell `n` lies between the
# vertices `n` and `n + 1`, so a face normal to `d` with local index `n` lies
# between the cells `n − e_d` and `n`. Every kernel receives one `Val(G)` per
# set it reads. A state-vector array (`statearray`) has no ghosts, so a local
# owned index is its index.
#
# **Warm starts come from the state, or from the step** (proposed in step 5,
# amending "Thermodynamics" in `CODE.md`, which carried them in `P`; amended
# 2026-10-24, decided by Erik 2026-10-23): outside a step every recovery the
# scheme makes is seeded with `s = (√γ D s)/(√γ D)`, the advected entropy the
# state carries for this purpose, and a cold rapidity and EOS warm start, so
# that the callbacks are functions of `(u, t)` bit for bit. Inside a step of
# `evolve!` the **step cache** (`MHDProblem`'s `cache`, one entry per owned
# cell) holds the cell's latest recovery in the step: every recovery is
# seeded from it where it holds one, and a recovery whose EntropyEOS input is
# the cached one bit for bit reuses its output. The cache is invalidated at
# the end of every step (the step limiter) and whenever `evolve!` starts or
# stops stepping, so a step is a pure function of `uⁿ`, `t` and `Δt`: one
# chunk or two, a restart from a saved state, one thread or four reproduce
# the run bit for bit ("The step cache" in `CODE.md`). A warm start carried
# across steps, or in `P`, would make a recovery depend, at the solver's
# tolerance, on what was evaluated before, and a restart from a checkpoint
# (which holds neither) would not reproduce the run.

# --- small pointwise helpers ------------------------------------------------------

# The position of the local point `n` of a set whose staggers are `C`
# (`1` vertex-like, `0` cell-like), in a block with origin `o` and spacing
# `h`, as a 3-vector with zero along the missing directions.
@inline function point_x(o::NTuple{D,T}, h::T, n::NTuple{D,Int}, ::Val{C}) where {D,T,C}
    return SVector(ntuple(Val(3)) do e
        e ≤ D ? o[e] + (n[e] - (C[e] == 1 ? one(T) : one(T) / 2)) * h : zero(T)
    end)
end

# The same from a block's corner `(lo, B)` (`block_corners`): its patch's
# low corner and its integer corner, through TreeAMR's `nodeposition`, the
# arithmetic of its `coordinates`. A point on a block face is an own point
# of every block holding it (TreeAMR 0.3, closed blocks), and this form
# puts its copies at one position bit for bit, which `o + (n − 1) h` does
# not. Every kernel of the scheme takes this form.
@inline function point_x(o::Tuple{NTuple{D,T},NTuple{D,Int}}, h::T, n::NTuple{D,Int},
                         ::Val{C}) where {D,T,C}
    lo, B = o
    return SVector(ntuple(Val(3)) do e
        e ≤ D ? TreeAMR.nodeposition(lo[e], h, B[e], n[e], C[e], nothing) : zero(T)
    end)
end

"""
    block_corners(forest, T) -> Vector{Tuple{NTuple{D,T},NTuple{D,Int}}}

Per block this rank stores, its patch's low corner (TreeAMR's `block_lows`)
and its integer corner (`block_bases`): what [`point_x`](@ref) forms a
position from, as TreeAMR's `nodeposition` does.
"""
block_corners(forest::Forest, ::Type{T}) where {T} =
    collect(zip(block_lows(forest, T), block_bases(forest)))

"""
    outer_faces(fs::FieldSet, g = Cartesian()) -> Vector{NTuple{D,NTuple{2,Bool}}}

Per block this rank stores, whether its low and its high face along each
dimension lies on an outer face of the domain, where a boundary hook writes.
What [`wall_rates!`](@ref) reads to find a potential's prescribed walls.

- On a brick ([`Cartesian`](@ref)): a dimension that is not periodic, at either end of
  the brick: the block's root at that end of the roots (`root_position`) and the block
  at that end of its root (its Morton coordinates at its level). Every brick of this
  package is without reflecting or outflow faces, so every non-periodic end is an outer
  face.
- On a forest of patches ([`Mapped`](@ref), step 26, rung P2): a face with no block
  across it (`neighbor_keys`), which the layout does not glue; the annulus's circles
  `r = r₀` and `r = r₁`, a ball's sphere. The forest's face kinds are TreeAMR's default
  there, every unglued face an outer face ("The outer boundary" in `CODE.md`).
"""
function outer_faces(fs::FieldSet{T,D}, ::Cartesian=Cartesian()) where {T,D}
    forest = fs.forest
    return map(1:nblocks(fs)) do b
        k = blockkey(fs, b)
        r = root_position(forest, k.root)
        last = (1 << level(k)) - 1
        ntuple(Val(D)) do d
            hooked = !forest.periodic[d]
            (hooked && r[d] == 0 && k.coords[d] == 0,
             hooked && r[d] == forest.roots[d] - 1 && k.coords[d] == last)
        end
    end
end

function outer_faces(fs::FieldSet{T,D}, ::Mapped) where {T,D}
    forest = fs.forest
    return map(1:nblocks(fs)) do b
        k = blockkey(fs, b)
        ntuple(Val(D)) do d
            (isempty(neighbor_keys(forest, k, ntuple(e -> e == d ? -1 : 0, Val(D)))),
             isempty(neighbor_keys(forest, k, ntuple(e -> e == d ? 1 : 0, Val(D)))))
        end
    end
end

"""
    kinked_faces(fs::FieldSet, g) -> Vector{NTuple{D,NTuple{2,Bool}}} or nothing

Per block this rank stores, whether its low and its high face along each dimension lie
on a **kinked glue**: a glued face across which the patch's grid does not continue
node on node into the block across, TreeAMR's `chart_aligned` not `true` along every
dimension between the two patches (a layout without the method aligned only with
itself, TreeAMR's rule). There the cells' ghosts are interpolated, and the pass after
`W`'s fill writes `B_d` and `A_d` beyond it from `W` (rung P4, step 28; "Across a glue"
in `CODE.md`). A block face inside its patch, across a self-glue, or across the
annulus's glue, whose angle is linear through it, is not kinked **(proposed**, step
26). `nothing` on a brick ([`Cartesian`](@ref)), which has none; uploaded beside
[`outer_faces`](@ref) on a layout, and read by nothing until step 28.
"""
kinked_faces(fs::FieldSet, ::Cartesian) = nothing
function kinked_faces(fs::FieldSet{T,D}, g::Mapped) where {T,D}
    forest = fs.forest
    layout = g.layout
    aligned(p, q) = p == q ||
                    (hasmethod(TreeAMR.chart_aligned, Tuple{typeof(layout),Int,Int}) &&
                     all(TreeAMR.chart_aligned(layout, p, q)))
    return map(1:nblocks(fs)) do b
        k = blockkey(fs, b)
        p = Int(patch(forest, k))
        ntuple(Val(D)) do d
            ntuple(Val(2)) do side
                nbrs = neighbor_keys(forest, k, ntuple(e -> e == d ? 2side - 3 : 0, Val(D)))
                any(q -> !aligned(p, Int(patch(forest, q))), nbrs)
            end
        end
    end
end

@inline cell_staggers(::Val{D}) where {D} = ntuple(_ -> 0, Val(D))
@inline vertex_staggers(::Val{D}) where {D} = ntuple(_ -> 1, Val(D))
@inline face_staggers(::Val{D}, ::Val{d}) where {D,d} = ntuple(e -> e == d ? 1 : 0, Val(D))
@inline edge_staggers(::Val{D}, ::Val{j}) where {D,j} = ntuple(e -> e == j ? 0 : 1, Val(D))

# The `M` variables of point `idx` (stored) of block `b`.
@inline read_vars(w, idx::NTuple, b::Int, ::Val{M}) where {M} =
    ntuple(v -> @inbounds(w[idx..., v, b]), Val(M))

# The electric field `Eⁱ` held in `P` at a stored index.
@inline read_E(Pw, idx::NTuple, b::Int) =
    @inbounds SVector(Pw[idx..., P_E, b], Pw[idx..., P_E + 1, b], Pw[idx..., P_E + 2, b])
# And the magnetic field `Bⁱ`, undensitized.
@inline read_B(Pw, idx::NTuple, b::Int) =
    @inbounds SVector(Pw[idx..., P_B, b], Pw[idx..., P_B + 1, b], Pw[idx..., P_B + 2, b])

"""
    state_guesses(cons) -> (s, NaN, NaN)

The warm start of a recovery from the conserved state itself: the advected
entropy `s = (√γ D s)/(√γ D)`, or `NaN` where it is not finite, and no
rapidity or EOS warm start (see the top of `src/evolution.jl`). A pure
function of the state, so that every recovery the scheme makes is.
"""
@inline function state_guesses(cons::NTuple{NU,T}) where {T}
    s = cons_Ds(cons) / cons_D(cons)
    return (isfinite(s) ? s : T(NaN), T(NaN), T(NaN))
end

# --- the step cache in a kernel -----------------------------------------------------

# The owned cell's step-cache entry where the cache is active, an invalid
# one otherwise: then nothing is reused and every recovery is seeded from the
# state, today's recovery bit for bit.
@inline read_entry(Cw, ci::NTuple, b::Int, active::Bool, ::Type{T}) where {T} =
    active ? read_vars(Cw, ci, b, Val(NC)) : invalid_entry(T)

@inline function write_entry!(Cw, ci::NTuple, b::Int, e::NTuple{NC})
    @inbounds for v in 1:NC
        Cw[ci..., v, b] = e[v]
    end
    return nothing
end

# The seed of a recovery: the entry's, where the cell has recovered in this
# step, the state's otherwise.
@inline seed_of(e::NTuple{NC,T}, cons::NTuple{NU,T}) where {T} =
    entry_valid(e) ? entry_seed(e) : state_guesses(cons)

# Count one recovery at `site` as cold, warm or reused (`X_SEEDS`).
@inline function tally_seed!(Xw, xi::NTuple, b::Int, site::Int, e::NTuple{NC}, hit::Bool)
    k = hit ? 2 : entry_valid(e) ? 1 : 0
    @inbounds Xw[xi..., X_SEEDS + 3 * (site - 1) + k, b] += one(eltype(Xw))
    return nothing
end

# --- the problem ------------------------------------------------------------------

"""The admissible Riemann solvers (`src/riemann.jl`)."""
const MHD_SOLVERS = (:llf, :hlle, :hlle_split)

"""
    MHDProblem(f::MHDFields; eos, opts, proj, pol, model, provider = Flat(), 𝔅̄ = 0,
               ξ = 0, stage = OhmStageOptions{T}(), limiter, riemann = :hlle,
               ops_U = default_ops_U(), ops_A = default_ops_A(), ops_Φ = default_ops_Φ(),
               ops_W = default_ops_W(), boundary = nothing, boundary_W = nothing,
               fixup = true, two_phase = nothing, interior = nothing, workgroupsize = nothing,
               neutrinos = nothing, layout = nothing)

Everything a right-hand side, an implicit stage and a reset need, built once
per mesh: the field sets `f` ([`mhd_fields`](@ref)), a ghost schedule per
evolved set, the interface schedules of the fluxes and the EMFs, the per-block
origins and spacings on the sets' backend, and the physics:

- `eos`, `opts`, `proj`, `pol`: EntropyEOS's `AbstractEOS`, `Con2PrimOptions`,
  `ProjectionOptions` (the valid range, `ρ_min`, `ρ_max`, `w_cap`) and
  `PolicyOptions` (the atmosphere), in geometric units ("Thermodynamics" and
  "Primitive recovery" in `CODE.md`);
- `model`: the conductivity ([`Vacuum`](@ref), [`Constant`](@ref),
  [`DensityProfile`](@ref), [`IdealConductor`](@ref),
  [`MagnetizationCutoff`](@ref));
- `provider`: the metric ([`Flat`](@ref), [`Analytic`](@ref));
- `𝔅̄`: the constant densitized background field, an `SVector{3}`
  (`src/curl.jl`);
- `ξ`: the gauge damping, `−ξαΦ̃` in the gauge equation (zero by default
  here; [`evolve!`](@ref) chooses it, "Refinement" in `CODE.md`);
- `stage`: the stage solve's [`OhmStageOptions`](@ref).

**`limiter` has no default**, as in TreeHydro: it changes what is measured.
It names the reconstruction ("Reconstruction" in `CODE.md`): PLM with the
slope limiter `:none`, `:minmod` or `:mc` (step 5), or `:ppm`, `:wenoz`,
`:mp5` (step 7), which need `G ≥ 3`. `riemann` is `:hlle` (the light-cone HLL, whose
dissipation on `𝔈` matches the UCT EMF's on `𝔅`) or `:llf`.

`ops_U`, `ops_A`, `ops_Φ` and `ops_W` are the operators of the matter set,
of the three `A_j`, of `Φ̃` and of the primitive set `W` the matter's ghost
fill prolongates ([`default_ops_U`](@ref) and its siblings): Conservative
width 3 for the matter, **bounded** (TreeAMR's MC-bounded prolongation,
AMR-4), which since step 8 acts in its regrid only; the same operator for
`W`, the parent-centred primitive fill (decided by Erik 2026-10-23); for
`A_j` the conservative family on a staggered set (AMR-9), width 3 along the
edge and point values of width 4 across it, so that the magnetic flux
through a coarse face is the sum through its fine faces; and PointValue
width 4 for `Φ̃` (proposed in step 5; decided in step 8 by the
interface-order table, and the matter's bound by the atmosphere across a
coarse-fine face — "Refinement" in `CODE.md`).
`boundary` is `nothing` for a periodic domain, or one hook per evolved set in
the order of [`evolved_sets`](@ref) (AMR-2 having landed, each set takes its
own): a hook TreeAMR's `fill_ghosts!` takes, or a time-dependent one that
[`boundary_at`](@ref) turns into such a hook at the time of each fill — the
case's Dirichlet data, [`DirichletBoundary`](@ref) (step 6). `boundary_W` is
the hook of `W`, by default derived from the matter's
([`primitive_boundary`](@ref)). `fixup = false`
skips the fluxes' and the EMFs' `unify!`, the negative control of step 8; the
`unify!(du)` that ends [`rhs!`](@ref) is not skipped ("Every state is unified" in
`CODE.md`).

The problem also owns the **step cache** *(added 2026-10-24; "The step
cache" in `CODE.md`)*: a cell set over the owned cells, `G = 0`, of
[`NC`](@ref) slots per cell — EntropyEOS's input to the cell's latest
recovery in the current step and its output — built afresh, invalid, with
the problem (so a [`rebuild`](@ref) after a regrid sizes it to the new mesh,
and nothing is transferred), and a host-side switch that only
[`with_step_cache`](@ref) turns on. While it is off, which is always outside
`evolve!`'s steps, no kernel reads or writes the cache.

`two_phase` *(added 2026-10-30, stage 4 of the recovery pipeline; "The
two-phase recovery" in `CODE.md`)*: the recoveries outside the stage solve's
iterations — the right-hand side's, both limiters', the stage predictor's —
run as three passes over the owned cells, `con2prim_safe_start`,
`con2prim_safe_finish` where the first was not done, and level 2 with the
site's own work, through a per-owned-cell hand-off ([`Handoff`](@ref)) the
problem owns, built and sized with it like the step cache. `two_phase =
false` runs each of them fused, in one kernel, with no hand-off: the same
results bit for bit (a test). `two_phase = nothing`, the default, is the
backend's choice: fused on the CPU, where the split costs 1–10% a step and
only 0–2.4% of the recoveries reach the second phase *(decided by Erik
2026-11-02)*, and split on a device, where it is 14–15% faster a step on an
H200 *(decided by Erik 2026-11-20)*. On a table the fused recovery is the
faster on a device too, by 6.5% a step of the DD2 star on an H200: a run on a
table may pass `two_phase = false` ("Devices" in `CODE.md`).

`interior` *(added in step 9; "The interior" in `CODE.md`)*: `nothing`, or an
[`InteriorTarget`](@ref) — a black hole's interior and the case's solution —
which the reset pastes into the state inside the hole, first, in the roles
the interior names (stage limiter, step limiter or both). Without one the
reset is exactly what it was.

`workgroupsize` *(added in step 14; AMR-5)*: the workgroup every kernel of the step is
launched with on a device (TreeAMR's `map_blocks!`), an `Int` or a tuple; `nothing`, the
default, leaves the choice to the backend. The CPU ignores it, since there the workgroup is
the block ("Precision and devices" in `CODE.md`).

`layout` *(added in step 23; "The mapped patch" in `CODE.md`)*: `nothing`, a brick, or the
TreeMultiPatch layout whose forest `f`'s is ([`mhd_fields`](@ref)`(…; layout)`). It
chooses the geometry provider every kernel reads ([`GeometryProvider`](@ref)):
[`Cartesian`](@ref) on a brick, the code path of before step 23 selected by type, or
[`Mapped`](@ref), whose per-block origins and spacings are physical on an affine patch
and whose schedules take the layout as their atlas. Rung P0 runs on affine patches whose
every face is glued, and refuses any other forest, saying why.
"""
struct MHDProblem{T,D,FS,ST,SC,OU,OA,OΦ,SW,OW,BW,ISF,ISE,OR,SP,EOS,OPT,PRJ,POL,MOD,MET,BC,
                  LIM,RS,FC,HO,IN,WG,NUS,OF,KF,GE,PA}
    f::FS
    sets::ST                     # evolved_sets(f): the state vector's segments
    schedules::SC                # one GhostSchedule per evolved set
    ops_U::OU                    # the matter's operators
    ops_A::OA                    # the operators of A_j
    ops_Φ::OΦ                    # the operators of Φ̃
    schedule_W::SW               # the ghost schedule of the primitive set `W` (step 8)
    ops_W::OW                    # its operators, Conservative width 3 bounded
    boundary_W::BW               # its boundary hook, `nothing` on a periodic domain
    ischeds_F::ISF               # NTuple{D,UnifySchedule}
    ischeds_EMF::ISE             # NTuple{3}: a UnifySchedule, or nothing
    origins::OR                  # per block its corner (`block_corners`), on the sets' backend
    spacings::SP
    eos::EOS
    opts::OPT
    proj::PRJ
    pol::POL
    model::MOD
    provider::MET
    𝔅̄::SVector{3,T}
    ξ::T
    stage::OhmStageOptions{T}
    boundary::BC
    fixup::Bool
    limiter::Val{LIM}
    solver::Val{RS}
    cache::FC                    # the step cache, NC slots per owned cell (2026-10-24)
    cache_on::Base.RefValue{Bool}  # whether it is active: only inside `with_step_cache`
    handoff::HO                  # the two-phase hand-off, or `nothing`: fused (2026-10-30)
    interior::IN                 # a black hole's interior, or `nothing` (step 9)
    workgroupsize::WG            # the kernels' workgroup on a device, or `nothing` (step 14)
    neutrinos::NUS               # M0's sets and the optical depth, or `nothing` (step 18)
    outer::OF                    # per block, (low, high) outer per dimension (`outer_faces`)
    kinked::KF                   # per block, (low, high) on a kinked glue, or `nothing` (step 26)
    geometry::GE                 # the geometry provider, `Cartesian()` on a brick (step 23)
    patches::PA                  # per block its patch, on the sets' backend; `nothing` on a brick
end

function MHDProblem(f::MHDFields{D}; eos::EntropyEOS.AbstractEOS, opts, proj, pol,
                    model::Conductivity, provider::MetricProvider=Flat(),
                    𝔅̄=nothing, ξ=0, stage=nothing, limiter::Union{Symbol,Nothing}=nothing,
                    riemann::Symbol=:hlle,
                    ops_U::Operators=default_ops_U(), ops_A::Operators=default_ops_A(),
                    ops_Φ::Operators=default_ops_Φ(), ops_W::Operators=default_ops_W(),
                    boundary=nothing, boundary_W=nothing, fixup::Bool=true,
                    two_phase::Union{Bool,Nothing}=nothing, interior=nothing,
                    workgroupsize=nothing, neutrinos=nothing, layout=nothing) where {D}
    T = eltype(f.U.work)
    # The geometry provider (step 23): `Cartesian()` on a brick, today's code path
    # selected by type; `Mapped` on a layout's forest, checked first.
    geom = geometry(T, layout)
    check_geometry(geom, f.U.forest)
    limiter === nothing && throw(ArgumentError(
        "MHDProblem has no default limiter: pass `limiter`, one of $(MHD_LIMITERS). " *
        "The choice is the case's — :none keeps a clean O(h²) truncation error for a " *
        "convergence study, :minmod and :mc keep a shock monotone and clip a smooth " *
        "extremum while doing it; :ppm, :wenoz and :mp5 are the higher-order methods."))
    limiter in MHD_LIMITERS || throw(ArgumentError(
        "limiter must be one of $(MHD_LIMITERS), got :$limiter: it travels into the " *
        "kernels as a Val, and `face_offset` has a method for each of those and no others."))
    G = f.U.G
    need = stencil_radius(Val(limiter)) + 1
    all(≥(need), G) || throw(ArgumentError(
        "limiter :$limiter reads $(need - 1) cell(s) either side of a cell, so a face " *
        "needs G ≥ $need ghost cells; the sets have G = $G (mhd_fields' `G`)."))
    riemann in MHD_SOLVERS || throw(ArgumentError(
        "riemann must be one of $(MHD_SOLVERS), got :$riemann: `riemann_flux` has a " *
        "method for each of those and no others (CODE.md, \"Riemann solver\")."))
    # The neutrinos (step 18): `Nν` is the state vector's last segment,
    # `SEG_NU`, and its zero hook follows the case's five, so that a run
    # without them is today's, segment for segment.
    nu = m0_state(neutrinos, f, ops_U, get_backend(f.U.work), eos, geom)
    sets = nu === nothing ? evolved_sets(f) : (evolved_sets(f)..., nu.Nν)
    if nu !== nothing && boundary !== nothing && length(boundary) == SEG_Φ
        boundary = (boundary..., nu.hook)
    end
    for s in (sets..., f.P, f.W, f.B...)
        s.G == G || throw(ArgumentError(
            "every ghosted set must have the matter set's ghost width G=$G, got " *
            "$(s.G) for a $(s.centering) set: the curl reads the edges of every " *
            "stored face, and the recovery reads the faces of every stored cell, at " *
            "the same local index (src/curl.jl)."))
    end
    for s in (f.F..., f.EMF...)
        all(==(0), s.G) || throw(ArgumentError(
            "the fluxes and the EMFs carry no ghosts: they are computed over the " *
            "closed ranges and never exchanged; got G=$(s.G)."))
    end
    boundary === nothing || length(boundary) == length(sets) || throw(ArgumentError(
        "boundary is `nothing` (a periodic domain) or one hook per evolved set, " *
        "$(length(sets)) of them in the order (U, A₁, A₂, A₃, Φ̃) and, with neutrinos, Nν " *
        "(appended when five are given); got $(length(boundary))."))
    # A potential's hook on a layout writes an edge's circulation, from the logical spacing
    # of each patch's leaves on this forest (`MappedBoundary`; step 29).
    if boundary !== nothing
        ps = patch_spacings(geom, f.U.forest, T)
        boundary = map(h -> with_spacings(h, ps), boundary)
    end
    if boundary === nothing && has_outer_face(geom, f.U.forest)
        throw(ArgumentError(geom isa Cartesian ?
            "the forest is not periodic in every dimension ($(f.U.forest.periodic)) but " *
            "no boundary hooks were given: the ghosts facing outside the domain would " *
            "hold whatever the allocation left." :
            "the layout's forest has an outer face, which the layout does not glue, but " *
            "no boundary hooks were given: the ghosts beyond it would hold whatever the " *
            "allocation left (a case on a layout with `periodic = true` has no hooks; " *
            "CODE.md, \"The outer boundary\")."))
    end
    # On a layout's forest the schedules take the atlas (TreeAMR locates a ghost across
    # a glue through it); on a brick `atlas = nothing`, today's.
    # `A`'s members along the axes up to `D` are one chart group (AMR-16), whose schedules
    # are built together, one per member; `A`'s other members and every other set have
    # their own.
    sched_AG = GhostSchedule(f.AG, ops_A; atlas=layout)
    schedules = ntuple(i -> SEG_A ≤ i < SEG_A + D ? sched_AG[i - SEG_A + 1] :
                            GhostSchedule(sets[i], (i == SEG_U || i == SEG_NU) ? ops_U :
                                                   i == SEG_Φ ? ops_Φ : ops_A; atlas=layout),
                       length(sets))
    schedule_W = GhostSchedule(f.W, ops_W; atlas=layout)
    # On a layout with a kinked glue `W`'s hook fills its slots too (step 28).
    bW = boundary === nothing ? nothing :
         boundary_W === nothing ?
         primitive_boundary(boundary[SEG_U]; kinked=f.W.nvars == NW_KINKED,
                            potential=hook_potential(boundary[SEG_A])) : boundary_W
    # The fluxes and the EMFs along the axes up to `D` are unified as their chart groups
    # (AMR-16), one schedule per member. An EMF set with no vertex-like dimension (in 1D,
    # the one along x) has no shared point to unify, and TreeAMR refuses to build a
    # schedule for it; in 1D the EMFs are unified set by set.
    ischeds_F = UnifySchedule(f.FG)
    ischeds_EMF = D == 1 ?
                  ntuple(j -> any(==(1), staggers(f.EMF[j])) ? UnifySchedule(f.EMF[j]) :
                              nothing, 3) :
                  (UnifySchedule(f.EG)..., ntuple(k -> UnifySchedule(f.EMF[D + k]), 3 - D)...)
    backend = get_backend(f.U.work)
    eos = eos_on(backend, eos)                       # a table's arrays where the kernels run
    provider = provider_on(backend, provider)        # and the metric's
    two_phase = something(two_phase, !(backend isa CPU))
    forest = f.U.forest
    origins, spacings, patches = block_geometry(geom, forest, T, backend)
    geom = geometry_on(backend, geom)
    B̄ = 𝔅̄ === nothing ? zero(SVector{3,T}) : SVector{3,T}(𝔅̄)
    st = stage === nothing ? OhmStageOptions{T}() : stage
    cache = FieldSet{T}(forest, NC; G=0, centering=cellcentered(D), backend=backend)
    cache.work .= T(NaN)                     # invalid: no recovery in a step yet
    w = cache.work
    handoff = two_phase ? Handoff(T, backend, (ntuple(d -> size(w, d), D)..., size(w, ndims(w)))) :
              nothing
    outer = to_backend(backend, outer_faces(f.U, geom))
    kf = kinked_faces(f.U, geom)
    kinked = kf === nothing ? nothing : to_backend(backend, kf)
    return MHDProblem{T,D,typeof(f),typeof(sets),typeof(schedules),typeof(ops_U),
                      typeof(ops_A),typeof(ops_Φ),typeof(schedule_W),typeof(ops_W),typeof(bW),
                      typeof(ischeds_F),
                      typeof(ischeds_EMF),typeof(origins),typeof(spacings),
                      typeof(eos),typeof(opts),typeof(proj),typeof(pol),typeof(model),
                      typeof(provider),
                      typeof(boundary),limiter,riemann,typeof(cache),typeof(handoff),
                      typeof(interior),typeof(workgroupsize),typeof(nu),typeof(outer),
                      typeof(kinked),typeof(geom),typeof(patches)}(
        f, sets, schedules, ops_U, ops_A, ops_Φ, schedule_W, ops_W, bW, ischeds_F, ischeds_EMF, origins, spacings,
        eos, opts, proj, pol, model, provider, B̄, T(ξ), st, boundary, fixup, Val(limiter),
        Val(riemann), cache, Ref(false), handoff, interior, workgroupsize, nu, outer, kinked,
        geom, patches)
end

"""
    rebuild(p::MHDProblem; kwargs...) -> MHDProblem

The same problem over the same field sets, its schedules, interface
schedules, per-block geometry and outer faces rebuilt from the forest as it
is now: what a [`regrid!`](@ref) leaves stale (it replaces every set's
storage in place, so `p.f` still names the sets). A keyword of
[`MHDProblem`](@ref) given here replaces `p`'s (`fixup = false`, the
negative control). Added in step 8. The new problem has its own step cache,
sized to the forest and invalid, with the switch off (2026-10-24), and its own
two-phase hand-off where `p` has one (2026-10-30).
"""
rebuild(p::MHDProblem; kwargs...) =
    MHDProblem(p.f; eos=p.eos, opts=p.opts, proj=p.proj, pol=p.pol, model=p.model,
               provider=p.provider,
               𝔅̄=p.𝔅̄, ξ=p.ξ, stage=p.stage, limiter=unval(p.limiter),
               riemann=unval(p.solver), ops_U=p.ops_U, ops_A=p.ops_A, ops_Φ=p.ops_Φ,
               ops_W=p.ops_W, boundary=p.boundary, boundary_W=p.boundary_W, fixup=p.fixup,
               two_phase=p.handoff !== nothing, interior=p.interior,
               workgroupsize=p.workgroupsize, neutrinos=p.neutrinos,
               layout=geometry_layout(p.geometry), kwargs...)

unval(::Val{X}) where {X} = X

"""
    evolved_sets(p::MHDProblem) -> (U, A₁, A₂, A₃, Φ̃)

The problem's evolved sets, over which its state vector is: what a script
makes the state vector from, `statevector(evolved_sets(p))` (added in step
10).
"""
evolved_sets(p::MHDProblem) = p.sets

"""
    unify_state!(u, p::MHDProblem) -> u

Make every copy of every shared point of the state `u` hold the value the fill
would give it: TreeAMR's `unify!` on the state vector, each evolved set with its
own schedule ("Every state is unified" in `CODE.md`). **Every state this package
stores is unified** (TreeAMR's rule, decided by Erik 2026-12-01): [`rhs!`](@ref)
unifies `du`, and every other writer calls this after it wrote — the initial data
([`case_state!`](@ref)), the interior's paste, a restart. A cell set has no shared
point, so only the potentials' copies move: a coarse edge of `A_j` on a coarse-fine
face takes the mean of its fine edges, a shared vertex of `Φ̃` its primary's value.
It runs no hook, so a prescribed wall keeps what it holds. TreeAMR's
`isunified(u, state_sets(p), state_schedules(p))` checks it. Collective over a distributed
forest. Public, not exported.
"""
function unify_state!(u, p::MHDProblem)
    unify!(u, state_sets(p), state_schedules(p))
    return u
end

"""
    state_sets(p::MHDProblem) -> Tuple
    state_schedules(p::MHDProblem) -> Tuple

The evolved sets and their schedules with `A`'s chart group in place of its members
([`grouped`](@ref)): what TreeAMR's `unify!`, `isunified` and `unified_deviation` take
of the state, `isunified(u, state_sets(p), state_schedules(p))`, since a member of a
group is unified with the group (AMR-16). Its segments are `p.sets`'s, member for
member. Public, not exported.
"""
state_sets(p::MHDProblem) = grouped(p.sets, p.f)
state_schedules(p::MHDProblem) = grouped(p.schedules, p.f)

"""
    gather_state!(u, p::MHDProblem, t) -> u

The evolved sets' working arrays gathered into the state vector `u` through a fill
of the potentials with their hooks at `t` (`fill_potentials!`): the state as
the fill makes it, unified and with the hooks' values on the prescribed walls. What
follows a `regrid!` ([`regrid_state!`](@ref), and a coupled script's own regrid):
TreeAMR's transfer leaves a coarse copy on a coarse-fine face its fine values'
restriction only to the operators' order, and a refined block's new wall points
interpolated, and a `unify!` would run no hook (TreeAMR's recipe after `regrid!`;
"Every state is unified" in `CODE.md`). The matter's cells have no shared point and
are gathered as the transfer left them. Collective. Public, not exported.
"""
function gather_state!(u, p::MHDProblem, t)
    fill_potentials!(p, t)
    gather!(u, p.sets)
    return u
end

"""
    boundary_at(hook, t)

The hook TreeAMR's `fill_ghosts!` is handed for a fill at time `t`: `hook`
itself, for a hook that does not depend on time, and the time-`t` Dirichlet
hook of a [`DirichletBoundary`](@ref). Every fill knows its time — a
right-hand side's, a stage's, a reset's — and passes it here, so that a
boundary that moves with the solution (the vector potential of a shock tube
whose far states carry an electric field grows linearly in time) is filled
with the value at that time.
"""
boundary_at(hook, t) = hook

# The ghost fill of evolved set `i` at time `t`, with its own boundary hook,
# which leaves the set in the state the *complete* outer boundary condition
# defines (decided by Erik 2026-10-15: "an outer boundary condition needs to
# be applied always"). The matter's hook is a function of position; a
# potential's is TreeAMR's relative hook (AMR-7), which takes the nearest
# evolved point across a block face from the block's own filled ghost and
# runs each region after the stage that fills what it reads, and the
# potentials' sets have symmetric walls (AMR-8), so the owned low wall at a
# low outer face is filled by the high wall's rule. One fill is the
# condition's fixed point (a test). *(Amended in step 8: until TreeAMR 0.2.2
# this was the low walls, the hook, `outer_points!`, and on a multilevel
# mesh a hookless fill and `outer_points!` again.)*
#
# A member of `A`'s chart group is filled with the group, every member with its own hook
# (AMR-16): its ghosts across a glue that exchanges axes are another member's data.
function fill_set!(p::MHDProblem{T,D}, i::Int, t) where {T,D}
    hook(i) = p.boundary === nothing ? nothing : boundary_at(p.boundary[i], t)
    if SEG_A ≤ i < SEG_A + D
        members = ntuple(m -> SEG_A + m - 1, Val(D))
        fill_ghosts!(p.f.AG, map(m -> p.schedules[m], members); boundary=map(hook, members))
    else
        fill_ghosts!(p.sets[i], p.schedules[i]; boundary=hook(i))
    end
    return nothing
end

# The sets a fill of the potentials fills, one call each: `A`'s chart group (by its first
# member), `A`'s other members, `Φ̃`.
fill_units(::MHDProblem{T,D}) where {T,D} = (SEG_A, (SEG_A + D):SEG_Φ...)

# --- the kernels ------------------------------------------------------------------

# The full `P` of a cell from the primitives the ghost fill carries (`W`'s
# slots, `wv`), the cell's `B` and metric, and the recovery's flags: `vⁱ =
# uⁱ/W` with `W = √(1 + γᵢⱼuⁱuʲ)`, the rapidity `asinh |u|`, and `p`, `h`,
# `cs²` and the EOS's warm start from one forward evaluation of the EOS — no
# inversion. Owned and ghost cells alike go through it (proposed in step 8),
# so that where a ghost is a copy of its owner (a uniform mesh, a same-level
# neighbour) the two blocks hold the same `P` bit for bit and compute the
# same flux at their common face. `q` is written by `charge_kernel!`.
# *(Amended 2026-10-23: `W` holds the specific `s` and `Yₑ` only; the density
# forms of the step-8 experiments are on `claude/step-8-ghost-entropy-density`
# and `claude/step-8-ghost-robustness`, "Refinement" in `CODE.md`.)*
@inline function P_from_W(eos, m::Metric3{T}, wv::NTuple{NW,T}, B::SVector{3,T},
                          flags::UInt32) where {T}
    ρ, s, Yₑ, u = wv[W_RHO], wv[W_S], wv[W_YE], vec3(wv, W_U)
    E = vec3(wv, W_E)
    u² = dot_up(m, u, u)
    u² = u² > zero(T) ? u² : zero(T)
    W = sqrt(one(T) + u²)
    v = u / W
    pt = EntropyEOS.evaluate(eos, ρ, s, Yₑ, T(NaN))
    prim = pack_prim(ρ, v, s, Yₑ, asinh(sqrt(u²)), pt.p, pt.h, pt.cs², pt.u_solved)
    return pack_P(prim, flags, E, B, zero(T), m)
end

# The slots `W` stores for the thermodynamic state `ρ, s, Yₑ`, the
# contravariant `uⁱ` and the undensitized `Eⁱ`.
@inline W_store(ρ, s, Yₑ, u, E) = (ρ, s, Yₑ, u[1], u[2], u[3], E[1], E[2], E[3])

# Step 3, at the owned cells: the metric at the cell, `B` averaged to it, the
# hydrodynamic recovery of `U`, and from it the primitives the ghost fill
# carries into `W` and all of `P` (through `P_from_W`, as a ghost's).
# *(Amended in step 8: until AMR-10 this ran over every stored cell after a
# conserved ghost fill.)* *(Amended 2026-10-24:)* through the step cache
# where it is `active` — seeded from the cell's latest recovery in the step,
# reused where its input is that one's (in practice the stage limiter's,
# wherever it wrote nothing) — and `B`, `E` as `· inv(√γ)`, the reset's and
# the stage solve's arithmetic, so that the inputs agree bit for bit (until
# then `/ √γ`; the same in flat space). *(Amended 2026-10-30:)* with a
# hand-off `sc`, the third pass of the two-phase recovery (`start_kernel!`,
# `finish_kernel!` before it): level 1 is the hand-off's; with `nothing`, the
# fused recovery.
@kernel function primitive_kernel!(Pw, Ww, @Const(Uw), @Const(B1), @Const(B2), @Const(B3),
                                   Cw, Xw, sc, @Const(origins), @Const(spacings), geom,
                                   patches, provider, t, eos, opts, proj, pol, active::Bool,
                                   ::Val{D}, ::Val{GP},
                                   ::Val{GU}, ::Val{GB}, ::Val{GC},
                                   ::Val{GX}) where {D,GP,GU,GB,GC,GX}
    I = @index(Global, NTuple)                       # local, owned
    b = I[D + 1]
    n = ntuple(e -> I[e], Val(D))
    h = @inbounds spacings[b]
    x = point_position(geom, patches, @inbounds(origins[b]), h, n,
                       Val(cell_staggers(Val(D))), b)
    m = point_metric(provider, oftype(h, t), x, Val(cell_staggers(Val(D))), n, b)
    cons = read_vars(Uw, stored(n, GU), b, Val(NU))
    isg = inv(m.sqrtγ)
    B = cell_field(geom, patches, @inbounds(origins[b]), h, n, b,
                   cell_𝔅((B1, B2, B3), n, b, GB, Val(D))) * isg
    E = cons_𝔈(cons) * isg
    ci = stored(n, GC)
    entry = read_entry(Cw, ci, b, active, typeof(h))
    prim, flags, _, entry2, hit = hydro_recovery(eos, opts, proj, pol, m, cons, E, B,
                                                 seed_of(entry, cons), entry, sc, (n..., b))
    if active
        write_entry!(Cw, ci, b, entry2)
        tally_seed!(Xw, stored(n, GX), b, SITE_RHS, entry, hit)
    end
    u = prim_W(prim) * prim_v(prim)
    wv = W_store(prim_ρ(prim), prim_s(prim), prim_Yₑ(prim), u, E)
    Pc = P_from_W(eos, m, wv, B, flags)
    sP = stored(n, GP)
    @inbounds for v in 1:NW
        Ww[sP..., v, b] = wv[v]
    end
    @inbounds for v in 1:NP
        Pw[sP..., v, b] = Pc[v]
    end
end

# Step 3, at every ghost cell, after the fill of `W` (AMR-10; step 8): `P`
# from the copied, prolongated, restricted or the hook's primitives and the
# ghost's own `B` — the curl of the filled `A` — by forward EOS evaluation,
# with no recovery flags. No ghost is recovered, and the conserved ghosts are
# not written: nothing the right-hand side, the stage solve, the reset or the
# indicator computes reads them, and `U`'s ghosts hold only what TreeAMR's own
# fills in `regrid!` and `adapt_to_initial_data!` left (amended 2026-10-23,
# decided by Erik: until then this kernel also built each conserved ghost by
# `prim2con`, which nothing read). Owned cells are skipped: `stored = true`
# hands every stored cell.
@kernel function ghost_kernel!(Pw, @Const(Ww), @Const(B1), @Const(B2), @Const(B3),
                               @Const(origins), @Const(spacings), geom, patches, kinked,
                               provider, t, eos, N, ::Val{D}, ::Val{GP}, ::Val{GW},
                               ::Val{GB}) where {D,GP,GW,GB}
    I = @index(Global, NTuple)                       # stored: `stored = true`
    b = I[D + 1]
    sP = ntuple(e -> I[e], Val(D))
    n = ntuple(e -> sP[e] - GP[e], Val(D))
    if !all(ntuple(e -> 1 ≤ n[e] ≤ N, Val(D)))
        h = @inbounds spacings[b]
        x = point_position(geom, patches, @inbounds(origins[b]), h, n,
                           Val(cell_staggers(Val(D))), b)
        m = point_metric(provider, oftype(h, t), x, Val(cell_staggers(Val(D))), n, b)
        wv = read_vars(Ww, stored(n, GW), b, Val(NW))
        # `· inv(√γ)`, the owned cells' arithmetic (amended 2026-10-24). Beyond a kinked
        # glue the cell's own interpolated `𝔅ⁱ` (step 28; `kinked` is `nothing` where
        # there is none, and the branch is not compiled).
        𝔅 = kinked !== nothing &&
            beyond_kinked(@inbounds(kinked[b]), n, cell_staggers(Val(D)), N) ?
            w_field(Ww, n, GW, b) :
            cell_field(geom, patches, @inbounds(origins[b]), h, n, b,
                       cell_𝔅((B1, B2, B3), n, b, GB, Val(D)))
        B = 𝔅 * inv(m.sqrtγ)
        Pc = P_from_W(eos, m, wv, B, zero(UInt32))
        @inbounds for v in 1:NP
            Pw[sP..., v, b] = Pc[v]
        end
    end
end

# Step 4: `q = ∇·E = (1/√γ) ∂ᵢ(√γ Eⁱ)` at the owned cells, by centered
# differences of `√γ E` from `P` ("Maxwell" in `CODE.md`: the charge is
# derived, not evolved). *(Amended in step 8: from `P`, which every stored
# cell now holds by the same function, rather than from the conserved
# ghosts; in flat space the same numbers.)* On a non-affine patch (step 25) the
# divergence over the cell's own faces of the face means of `𝔈 = √γ E`,
# `(1/(V h)) Σ_a [n_a · 𝔈̄](n + ½e_a) − [n_a · 𝔈̄](n − ½e_a)`, which is the brick's centred
# difference where `n_a = e_a` and `V = 1`, and zero to rounding for a uniform `𝔈` on any
# mesh, since the areas close the cell **(proposed)**.
@kernel function charge_kernel!(Pw, @Const(origins), @Const(spacings), geom, patches,
                                ::Val{D}, ::Val{GP}) where {D,GP}
    I = @index(Global, NTuple)
    b = I[D + 1]
    n = ntuple(e -> I[e], Val(D))
    h = @inbounds spacings[b]
    if brick_block(geom, patches, b)
        𝔈(c, d) = @inbounds Pw[stored(c, GP)..., P_SQRTG, b] * Pw[stored(c, GP)..., P_E + d - 1, b]
        div = sum(ntuple(Val(D)) do d
            𝔈(shift(n, d, 1), d) - 𝔈(shift(n, d, -1), d)
        end) / (2 * h)
        @inbounds Pw[stored(n, GP)..., P_Q, b] = div / Pw[stored(n, GP)..., P_SQRTG, b]
    else
        # The cell's six areas, `s_p` and `V` from its eight vertices, each mapped once.
        S, s, V = cell_geometry(geom, patches, @inbounds(origins[b]), h, n, b)
        divm = charge_flux_difference(Pw, n, b, Val(GP), S, s, Val(1))
        D ≥ 2 && (divm += charge_flux_difference(Pw, n, b, Val(GP), S, s, Val(min(D, 2))))
        D ≥ 3 && (divm += charge_flux_difference(Pw, n, b, Val(GP), S, s, Val(min(D, 3))))
        @inbounds Pw[stored(n, GP)..., P_Q, b] = divm / (V * h * Pw[stored(n, GP)..., P_SQRTG, b])
    end
end

# `𝔈 = √γ E` of the cell `c`, Cartesian, from `P`.
@inline function cell_𝔈(Pw, c, b, ::Val{GP}) where {GP}
    k = stored(c, GP)
    return @inbounds Pw[k..., P_SQRTG, b] * SVector(Pw[k..., P_E, b], Pw[k..., P_E + 1, b],
                                                    Pw[k..., P_E + 2, b])
end

# The net flux of the face mean of `𝔈` through the cell `n`'s two faces normal to `a`, on a
# non-affine patch: `n_a(n + e_a) · (𝔈(n + e_a) + 𝔈(n))/2 − n_a(n) · (𝔈(n) + 𝔈(n − e_a))/2`,
# `n_a = s_p 𝐒_a` from the cell's areas `S` ([`cell_geometry`](@ref)).
@inline function charge_flux_difference(Pw, n, b, vG::Val, S, s, va::Val{a}) where {a}
    𝔈₀ = cell_𝔈(Pw, n, b, vG)
    𝔈₊ = cell_𝔈(Pw, shift(n, a, 1), b, vG)
    𝔈₋ = cell_𝔈(Pw, shift(n, a, -1), b, vG)
    n₊ = s * @inbounds(S[a][2])
    n₋ = s * @inbounds(S[a][1])
    return sum(n₊ .* (𝔈₊ + 𝔈₀)) / 2 - sum(n₋ .* (𝔈₀ + 𝔈₋)) / 2
end

# Step 6, the fluxes: reconstruction and the Riemann solve at every face
# normal to `d` of the closed range — a block computes the flux on both of its
# own faces, and making the two sides of a coarse-fine face agree is
# `unify!`'s job.
@kernel function flux_kernel!(Fw, @Const(Pw), @Const(Bd), @Const(origins),
                              @Const(spacings), geom, patches, provider, t, eos, ::Val{D}, ::Val{d}, ::Val{GF}, ::Val{GP},
                              ::Val{GB}, lim::Val, solver::Val) where {D,d,GF,GP,GB}
    I = @index(Global, NTuple)                       # local: `closed = true`
    b = I[D + 1]
    n = ntuple(e -> I[e], Val(D))
    h = @inbounds spacings[b]
    x = point_position(geom, patches, @inbounds(origins[b]), h, n,
                       Val(face_staggers(Val(D), Val(d))), b)
    m = point_metric(provider, oftype(h, t), x, Val(face_staggers(Val(D), Val(d))), n, b)

    P₋₁ = read_vars(Pw, stored(shift(n, d, -1), GP), b, Val(NP))
    P₀ = read_vars(Pw, stored(n, GP), b, Val(NP))
    rL, rR = face_pair(eos, lim, Pw, n, b, Val(d), Val(GP))

    𝔅n = @inbounds Bd[stored(n, GB)..., 1, b]
    # On a non-affine patch (step 24) the flux through the face's covector `n_a = s_p 𝐒_a`,
    # per logical area, and (step 25) the face's own flux `𝔅n` through its vector area;
    # on a brick and an affine patch the brick's arithmetic.
    F = if brick_block(geom, patches, b)
        L = face_state(eos, m, rL, 𝔅n, prim_ueos(P₋₁), Val(d))
        R = face_state(eos, m, rR, 𝔅n, prim_ueos(P₀), Val(d))
        riemann_flux(solver, m, L, R, Val(d))
    else
        o = @inbounds origins[b]
        S = face_area(geom, patches, o, h, n, Val(d), b)
        J = jacobian(geom, patches, o, h, n, Val(face_staggers(Val(D), Val(d))), b)
        Jd = SVector(J[1, d], J[2, d], J[3, d])
        Lm = face_state(eos, m, rL, 𝔅n, prim_ueos(P₋₁), S, Jd)
        Rm = face_state(eos, m, rR, 𝔅n, prim_ueos(P₀), S, Jd)
        riemann_flux(solver, m, Lm, Rm, handedness(geom, patches, h, b) * S)
    end
    f = stored(n, GF)
    @inbounds for v in 1:NU
        Fw[f..., v, b] = F[v]
    end
end

# The reconstructed variables of the cell `k` cells from `n` along `d`.
@inline recon_at(Pw, n::NTuple, k::Int, b::Int, ::Val{d}, ::Val{GP}) where {d,GP} =
    recon_vars(read_vars(Pw, stored(shift(n, d, k), GP), b, Val(NP)))

# The two reconstructed states at the face `n` normal to `d`, after the
# positivity fallback: the left one from the cell `n − e_d` towards its upper
# face, the right one from the cell `n` towards its lower face. PLM reads the
# four cells `n − 2e_d … n + e_d`; the five-cell methods the six
# `n − 3e_d … n + 2e_d`, which `G = 3` holds for every face of the closed range.
@inline function face_pair(eos, lim::Val, Pw, n, b, vd::Val, vG::Val)
    r₋₂, r₋₁ = recon_at(Pw, n, -2, b, vd, vG), recon_at(Pw, n, -1, b, vd, vG)
    r₀, r₊₁ = recon_at(Pw, n, 0, b, vd, vG), recon_at(Pw, n, 1, b, vd, vG)
    if stencil_radius(lim) == 1
        rL = extrapolate(lim, r₋₂, r₋₁, r₀, 1)
        rR = extrapolate(lim, r₋₁, r₀, r₊₁, -1)
    else
        r₋₃, r₊₂ = recon_at(Pw, n, -3, b, vd, vG), recon_at(Pw, n, 2, b, vd, vG)
        rL = extrapolate(lim, r₋₃, r₋₂, r₋₁, r₀, r₊₁, 1)
        rR = extrapolate(lim, r₋₂, r₋₁, r₀, r₊₁, r₊₂, -1)
    end
    return limit_face(eos, rL, r₋₁), limit_face(eos, rR, r₀)
end

# The offset of the electric field of cell `c` towards its side `σ` along the
# present direction `e`, per component: `face_value − E_c` of the method, read
# from `E` at the cells `c + k e_e`, `|k| ≤ stencil_radius`.
@inline function E_offset(Pw, c::NTuple{D,Int}, b::Int, ::Val{GP}, lim::Val, ::Val{e},
                          σ::Int, E₀) where {D,GP,e}
    Em = read_E(Pw, stored(shift(c, e, -1), GP), b)
    Ep = read_E(Pw, stored(shift(c, e, 1), GP), b)
    if stencil_radius(lim) == 1
        return σ * map((l, r) -> slope(lim, l, r), E₀ - Em, Ep - E₀) / 2
    else
        Emm = read_E(Pw, stored(shift(c, e, -2), GP), b)
        Epp = read_E(Pw, stored(shift(c, e, 2), GP), b)
        return SVector(ntuple(Val(3)) do k
            @inbounds face_value(lim, Emm[k], Em[k], E₀[k], Ep[k], Epp[k], σ) - E₀[k]
        end)
    end
end

# The electric field of cell `c` extrapolated to its corner on the sides
# `σa`, `σb` (`+1` upper, `−1` lower) along the present directions `a`, `b`:
# the cell value plus the offset towards each side, `E + δₐ + δ_b`, each
# offset the one-dimensional reconstruction's along its direction (proposed in
# step 5 for PLM, extended in step 7 to every method). Additive, not a
# tensor product: second order at the corner whatever the method, which is
# the scheme's order in more than one dimension (a face's flux at its centre).
@inline function corner_E(Pw, c::NTuple{D,Int}, b::Int, vG::Val{GP}, lim::Val, va::Val{a},
                          σa::Int, vb::Val{bb}, σb::Int) where {D,GP,a,bb}
    E₀ = read_E(Pw, stored(c, GP), b)
    E = E₀
    a ≤ D && (E = E + E_offset(Pw, c, b, vG, lim, va, σa, E₀))
    bb ≤ D && (E = E + E_offset(Pw, c, b, vG, lim, vb, σb, E₀))
    return E
end

# A face-normal field reconstructed to the edge along `e` from either side:
# the faces at `n − e_e` (left) and `n` (right) of a set that is cell-like
# along `e`, or the one face value twice where `e` is a missing direction.
@inline function edge_pair(Bw, n::NTuple{D,Int}, b::Int, ::Val{G}, lim::Val,
                           ::Val{e}) where {D,G,e}
    if e ≤ D
        q(k) = @inbounds Bw[stored(shift(n, e, k), G)..., 1, b]
        q₋₂, q₋₁, q₀, q₊₁ = q(-2), q(-1), q(0), q(1)
        if stencil_radius(lim) == 1
            L = q₋₁ + slope(lim, q₋₁ - q₋₂, q₀ - q₋₁) / 2
            R = q₀ - slope(lim, q₀ - q₋₁, q₊₁ - q₀) / 2
        else
            q₋₃, q₊₂ = q(-3), q(2)
            L = face_value(lim, q₋₃, q₋₂, q₋₁, q₀, q₊₁, 1)
            R = face_value(lim, q₋₂, q₋₁, q₀, q₊₁, q₊₂, -1)
        end
        return L, R
    else
        q = @inbounds Bw[stored(n, G)..., 1, b]
        return q, q
    end
end

# The cell on side `σ` (`−1` lower, `+1` upper) of the vertex-like index `n`
# along `e`: `n − e_e` or `n`; `n` itself along a missing direction.
@inline side_cell(n::NTuple{D,Int}, ::Val{e}, σ::Int) where {D,e} =
    e ≤ D && σ < 0 ? shift(n, e, -1) : n

# Step 6, the EMF: the UCT–HLL average of the four states around each edge
# along `j` of the closed range ("The electromotive force for `A`" in
# `CODE.md`, `src/emf.jl`). With `(j, a, b)` cyclic, the four states are the
# cells on either side along `a` and along `b` (one cell along a missing
# direction), each with `E` extrapolated to the edge; `𝔅ᵃ` is reconstructed
# along `b` from the `a`-faces and `𝔅ᵇ` along `a` from the `b`-faces. The
# fields are reconstructed densitized and divided by the edge's `√γ`.
@kernel function emf_kernel!(Ew, @Const(Pw), @Const(Ba), @Const(Bb), @Const(origins),
                             @Const(spacings), geom, patches, provider, t, ::Val{D},
                             ::Val{j}, ::Val{GE}, ::Val{GP}, ::Val{GBa}, ::Val{GBb},
                             lim::Val) where {D,j,GE,GP,GBa,GBb}
    I = @index(Global, NTuple)                       # local: `closed = true`
    b = I[D + 1]
    n = ntuple(e -> I[e], Val(D))
    a_ = mod1(j + 1, 3)
    b_ = mod1(j + 2, 3)
    h = @inbounds spacings[b]
    x = point_position(geom, patches, @inbounds(origins[b]), h, n,
                       Val(edge_staggers(Val(D), Val(j))), b)
    m = point_metric(provider, oftype(h, t), x, Val(edge_staggers(Val(D), Val(j))), n, b)

    cell(σa, σb) = side_cell(side_cell(n, Val(a_), σa), Val(b_), σb)
    E_LL = corner_E(Pw, cell(-1, -1), b, Val(GP), lim, Val(a_), 1, Val(b_), 1)
    E_LR = corner_E(Pw, cell(-1, 1), b, Val(GP), lim, Val(a_), 1, Val(b_), -1)
    E_RL = corner_E(Pw, cell(1, -1), b, Val(GP), lim, Val(a_), -1, Val(b_), 1)
    E_RR = corner_E(Pw, cell(1, 1), b, Val(GP), lim, Val(a_), -1, Val(b_), -1)
    isg = inv(m.sqrtγ)
    emf = if brick_block(geom, patches, b)
        𝔅a_L, 𝔅a_R = edge_pair(Ba, n, b, Val(GBa), lim, Val(b_))
        𝔅b_L, 𝔅b_R = edge_pair(Bb, n, b, Val(GBb), lim, Val(a_))
        uct_hll_emf(m, (E_LL, E_LR, E_RL, E_RR), (𝔅a_L * isg, 𝔅a_R * isg),
                    (𝔅b_L * isg, 𝔅b_R * isg), Val(j))
    else
        # On a non-affine patch (step 25) in the edge's frame (`edge_frame`): `E_j = ℓ ·
        # γ E`, `β^a = K^a · β`, the light cones of `K^a` and `K^b`, and the face-normal
        # fields reconstructed as their departure from the flux of `B★`, the mean of the
        # four cells' fields, which the frame's areas add back: a uniform field has no
        # jump to dissipate on cells of unequal size, and its electromotive force is the
        # Cartesian one along the chord, to rounding **(proposed)**.
        o = @inbounds origins[b]
        ℓ, Ka, Kb, Sa, Sb = edge_frame(geom, patches, o, h, n, Val(j), b)
        B★ = ((read_B(Pw, stored(cell(-1, -1), GP), b) +
               read_B(Pw, stored(cell(-1, 1), GP), b)) +
              (read_B(Pw, stored(cell(1, -1), GP), b) +
               read_B(Pw, stored(cell(1, 1), GP), b))) / 4
        ra_L, ra_R = edge_pair_mapped(Ba, n, b, Val(GBa), lim, Val(b_), Val(a_), geom,
                                      patches, o, h, isg, B★)
        rb_L, rb_R = edge_pair_mapped(Bb, n, b, Val(GBb), lim, Val(a_), Val(b_), geom,
                                      patches, o, h, isg, B★)
        ca, cb = sum(Sa .* B★), sum(Sb .* B★)
        uct_hll_emf(m, (E_LL, E_LR, E_RL, E_RR), (ra_L + ca, ra_R + ca),
                    (rb_L + cb, rb_R + cb), ℓ, Ka, Kb)
    end
    @inbounds Ew[stored(n, GE)..., 1, b] = emf
end

# `edge_pair` on a non-affine patch (step 25): the faces normal to `f` along `e`, each as
# its undensitized flux's departure from that of the edge's reference field `B★`,
# `𝔅^f/√γ − 𝐒_f · B★`, reconstructed to the edge from either side.
@inline function edge_pair_mapped(Bw, n::NTuple{D,Int}, b::Int, ::Val{G}, lim::Val,
                                  ::Val{e}, vf::Val{f}, geom, patches, o, h, isg,
                                  B★) where {D,G,e,f}
    if e ≤ D
        # The stencil's faces' areas, `k = −(r + 1) … r`, their vertices mapped once; with
        # no field in the four cells, `B★ = 0`, no flux of it to take, and none mapped.
        r = stencil_radius(lim)
        S = departure_areas(geom, patches, o, h, n, Val(e), vf, Val(r), b, B★)
        q(k) = face_departure(Bw, shift(n, e, k), b, Val(G), @inbounds(S[k + r + 2]),
                              isg, B★)
        q₋₂, q₋₁, q₀, q₊₁ = q(-2), q(-1), q(0), q(1)
        if stencil_radius(lim) == 1
            L = q₋₁ + slope(lim, q₋₁ - q₋₂, q₀ - q₋₁) / 2
            R = q₀ - slope(lim, q₀ - q₋₁, q₊₁ - q₀) / 2
        else
            q₋₃, q₊₂ = q(-3), q(2)
            L = face_value(lim, q₋₃, q₋₂, q₋₁, q₀, q₊₁, 1)
            R = face_value(lim, q₋₂, q₋₁, q₀, q₊₁, q₊₂, -1)
        end
        return L, R
    else
        # (Not `S`: a variable the closure `q` above captures and is assigned twice is
        # boxed, on every path.)
        Sn = iszero(B★) ? B★ : face_area(geom, patches, o, h, n, vf, b)
        q = face_departure(Bw, n, b, Val(G), Sn, isg, B★)
        return q, q
    end
end

# The areas of `edge_pair_mapped`'s stencil, `face_row_areas`'s, or zeros where `B★ = 0`.
@inline function departure_areas(geom, patches, o, h, n, ve::Val, vf::Val, vr::Val{r}, b,
                                 B★) where {r}
    iszero(B★) && return ntuple(_ -> B★, Val(2r + 2))
    return face_row_areas(geom, patches, o, h, n, ve, vf, vr, b)
end

# The face `c`'s departure, its area `S`.
@inline face_departure(Bw, c, b, ::Val{G}, S, isg, B★) where {G} =
    @inbounds(Bw[stored(c, G)..., 1, b]) * isg - sum(S .* B★)

# `−Σ_d (F_d[n + e_d] − F_d[n])`, written out per dimension so that every
# tuple index is a constant (TreeHydro, measured in its step 14).
@inline face_difference(F, c, v, b, ::Val{d}) where {d} =
    @inbounds F[shift(c, d, 1)..., v, b] - F[c..., v, b]
@inline flux_difference_sum(z, F::NTuple{1,Any}, c, v, b) =
    z + face_difference(F[1], c, v, b, Val(1))
@inline flux_difference_sum(z, F::NTuple{2,Any}, c, v, b) =
    z + face_difference(F[1], c, v, b, Val(1)) + face_difference(F[2], c, v, b, Val(2))
@inline flux_difference_sum(z, F::NTuple{3,Any}, c, v, b) =
    z + face_difference(F[1], c, v, b, Val(1)) + face_difference(F[2], c, v, b, Val(2)) +
    face_difference(F[3], c, v, b, Val(3))

# Step 7, the matter: `du = −Σ_d ΔF_d/h + S`, the explicit sources from the
# cell's `P` and the provider's metric derivatives (`src/sources.jl`). On a non-affine
# patch (step 24) the fluxes are per logical area and the divergence is over the cell's
# volume, `du = −Σ_d ΔF̂_d/(V h) + S`.
@kernel function matter_rhs_kernel!(du, @Const(Pw), Fs, @Const(origins), @Const(spacings),
                                    geom, patches, provider, t, ::Val{D}, ::Val{GP},
                                    ::Val{GF}) where {D,GP,GF}
    I = @index(Global, NTuple)                       # local, owned
    b = I[D + 1]
    n = ntuple(e -> I[e], Val(D))
    h = @inbounds spacings[b]
    Pc = read_vars(Pw, stored(n, GP), b, Val(NP))
    m = aux_metric(Pc)
    x = point_position(geom, patches, @inbounds(origins[b]), h, n,
                       Val(cell_staggers(Val(D))), b)
    dm = metric_gradient(provider, oftype(h, t), x, Val(cell_staggers(Val(D))), n, b)
    S = explicit_source(m, dm, Pc, aux_E(Pc), aux_B(Pc), aux_q(Pc))
    c = stored(n, GF)
    if brick_block(geom, patches, b)
        for v in 1:NU
            acc = flux_difference_sum(zero(h), Fs, c, v, b)
            @inbounds du[n..., v, b] = -acc / h + S[v]
        end
    else
        Vh = cell_volume(geom, patches, @inbounds(origins[b]), h, n, b) * h
        for v in 1:NU
            acc = flux_difference_sum(zero(h), Fs, c, v, b)
            @inbounds du[n..., v, b] = -acc / Vh + S[v]
        end
    end
end

# The covariant potential averaged to the vertex `v`: `A_k` is cell-like along
# `k`, so along a present `k` it is the mean of the two edges that meet there.
@inline function vertex_A(A::NTuple{3,Any}, v::NTuple{D,Int}, b::Int,
                          GA::NTuple{3,Any}) where {D}
    return SVector(ntuple(Val(3)) do k
        @inbounds begin
            q = A[k][stored(v, GA[k])..., 1, b]
            k ≤ D ? (A[k][stored(shift(v, k, -1), GA[k])..., 1, b] + q) / 2 : q
        end
    end)
end

# The gauge potential `αΦ − βᵏA_k` at the vertex `v` (`src/emf.jl`).
@inline function vertex_ψ(A::NTuple{3,Any}, Φw, v::NTuple{D,Int}, b::Int, GA::NTuple{3,Any},
                          ::Val{GΦ}, geom, patches, o, h, provider, t) where {D,GΦ}
    x = point_position(geom, patches, o, h, v, Val(vertex_staggers(Val(D))), b)
    m = point_metric(provider, t, x, Val(vertex_staggers(Val(D))), v, b)
    Φ̃ = @inbounds Φw[stored(v, GΦ)..., 1, b]
    brick_block(geom, patches, b) && return gauge_potential(m, Φ̃, vertex_A(A, v, b, GA))
    # On a non-affine patch (step 25) the shift's logical components `β^a = K^a_i β^i`
    # at the vertex, contracted with the circulations.
    K = inverse_jacobian(geom, patches, o, h, v, Val(vertex_staggers(Val(D))), b)
    return gauge_potential(m, Φ̃, vertex_A(A, v, b, GA), K)
end

# Step 7, the potential: `∂ₜA_j = −EMF_j − ∂_j(αΦ − βᵏA_k)` at the owned
# edges along `j`. The edge `n` lies between the vertices `n` and `n + e_j`;
# along a missing direction there is no gradient. Over every own edge, both
# face planes of a block (TreeAMR 0.3), a wall's included: at an outer face
# the boundary hook prescribes the wall (`wall = :prescribed`), every fill
# overwrites it, and `wall_rates!` replaces what this writes there by the
# hook's rate.
@kernel function potential_rhs_kernel!(du, @Const(EMFj), @Const(A1), @Const(A2), @Const(A3),
                                       @Const(Φw), @Const(origins), @Const(spacings), geom,
                                       patches, provider, t, ::Val{D}, ::Val{j},
                                       ::Val{GE}, ::Val{GA}, ::Val{GΦ}) where {D,j,GE,GA,GΦ}
    I = @index(Global, NTuple)                       # local, own
    b = I[D + 1]
    n = ntuple(e -> I[e], Val(D))
    h = @inbounds spacings[b]
    e = @inbounds EMFj[stored(n, GE)..., 1, b]
    if j ≤ D
        o = @inbounds origins[b]
        tt = oftype(h, t)
        A = (A1, A2, A3)
        ψhi = vertex_ψ(A, Φw, shift(n, j, 1), b, GA, Val(GΦ), geom, patches, o, h,
                       provider, tt)
        ψlo = vertex_ψ(A, Φw, n, b, GA, Val(GΦ), geom, patches, o, h, provider, tt)
        @inbounds du[n..., 1, b] = -e - (ψhi - ψlo) / h
    else
        @inbounds du[n..., 1, b] = -e
    end
end

# The gauge flux `α√γ Aʲ − βʲΦ̃` at the edge `c` along `j`: `A_j` is native
# there; `A_k`, `k ≠ j`, is vertex-like along `j` (mean of `c` and `c + e_j`)
# and cell-like along `k` (mean of `c − e_k` and `c` where `k` is present);
# `Φ̃` is vertex-like along `j`.
@inline function gauge_edge_flux(A::NTuple{3,Any}, Φw, c::NTuple{D,Int}, b::Int,
                                 GA::NTuple{3,Any}, ::Val{GΦ}, geom, patches, o, h,
                                 provider, t, ::Val{j}) where {D,GΦ,j}
    x = point_position(geom, patches, o, h, c, Val(edge_staggers(Val(D), Val(j))), b)
    m = point_metric(provider, t, x, Val(edge_staggers(Val(D), Val(j))), c, b)
    cj = shift(c, j, 1)
    Ae = SVector(ntuple(Val(3)) do k
        @inbounds begin
            if k == j
                A[k][stored(c, GA[k])..., 1, b]
            elseif k ≤ D
                (A[k][stored(shift(c, k, -1), GA[k])..., 1, b] + A[k][stored(c, GA[k])..., 1, b] +
                 A[k][stored(shift(cj, k, -1), GA[k])..., 1, b] +
                 A[k][stored(cj, GA[k])..., 1, b]) / 4
            else
                (A[k][stored(c, GA[k])..., 1, b] + A[k][stored(cj, GA[k])..., 1, b]) / 2
            end
        end
    end)
    Φ̃e = @inbounds (Φw[stored(c, GΦ)..., 1, b] + Φw[stored(cj, GΦ)..., 1, b]) / 2
    brick_block(geom, patches, b) && return gauge_flux(m, Ae, Φ̃e, Val(j))
    # On a non-affine patch (step 25) the flux of `|𝒥| Φ̃` along the logical axis `j`,
    # `|𝒥| (α √γ γ^{jb} A_b − β^j Φ̃)` with `γ^{ab} = K^a_i K^b_k γ^{ik}` and `β^j = K^j_i
    # β^i`, `K` and `𝒥` at the edge's midpoint.
    J = jacobian(geom, patches, o, h, c, Val(edge_staggers(Val(D), Val(j))), b)
    return abs(det3(J)) * gauge_flux(m, Ae, Φ̃e, inv3(J), Val(j))
end

# The difference of the gauge fluxes across the vertex `v` along `j`.
@inline gauge_flux_difference(A, Φw, v, b, GA, gΦ, geom, patches, o, h, provider, t,
                              ::Val{j}) where {j} =
    gauge_edge_flux(A, Φw, v, b, GA, gΦ, geom, patches, o, h, provider, t, Val(j)) -
    gauge_edge_flux(A, Φw, shift(v, j, -1), b, GA, gΦ, geom, patches, o, h, provider, t,
                    Val(j))

# Their sum over the present directions, in order, as `sum` over a tuple adds. Unrolled by
# hand rather than `sum(ntuple(j -> … Val(j) …, Val(D)))`, which crashes Metal's compiler
# (a bus error in LLVM's inliner, Metal.jl 1.11.1 on Julia 1.13.4; step 14) while
# every term alone compiles.
@inline function gauge_divergence(A, Φw, v::NTuple{D,Int}, b, GA, gΦ, geom, patches, o, h,
                                  provider, t) where {D}
    s = gauge_flux_difference(A, Φw, v, b, GA, gΦ, geom, patches, o, h, provider, t, Val(1))
    D ≥ 2 && (s += gauge_flux_difference(A, Φw, v, b, GA, gΦ, geom, patches, o, h,
                                         provider, t, Val(min(D, 2))))
    D ≥ 3 && (s += gauge_flux_difference(A, Φw, v, b, GA, gΦ, geom, patches, o, h,
                                         provider, t, Val(min(D, 3))))
    return s
end

# Step 7, the gauge: `∂ₜΦ̃ = −∂_j(α√γ Aʲ − βʲΦ̃) − ξαΦ̃` at the owned
# vertices, the flux on the `j`-edges `v − e_j` and `v` on either side; over
# every own vertex, as for `A_j`.
@kernel function gauge_rhs_kernel!(du, @Const(A1), @Const(A2), @Const(A3), @Const(Φw),
                                   @Const(origins), @Const(spacings), geom, patches,
                                   provider, t, ξ, ::Val{D}, ::Val{GA},
                                   ::Val{GΦ}) where {D,GA,GΦ}
    I = @index(Global, NTuple)                       # local, own
    b = I[D + 1]
    v = ntuple(e -> I[e], Val(D))
    h = @inbounds spacings[b]
    o = @inbounds origins[b]
    tt = oftype(h, t)
    A = (A1, A2, A3)
    div = gauge_divergence(A, Φw, v, b, GA, Val(GΦ), geom, patches, o, h, provider, tt)
    x = point_position(geom, patches, o, h, v, Val(vertex_staggers(Val(D))), b)
    m = point_metric(provider, tt, x, Val(vertex_staggers(Val(D))), v, b)
    Φ̃ = @inbounds Φw[stored(v, GΦ)..., 1, b]
    # On a non-affine patch (step 25) the divergence over `|𝒥|` at the vertex.
    hJ = brick_block(geom, patches, b) ? h :
         abs(jacobian_det(geom, patches, o, h, v, Val(vertex_staggers(Val(D))), b)) * h
    @inbounds du[v..., 1, b] = -div / hJ + gauge_damping(oftype(h, ξ), m, Φ̃)
end

# A potential's prescribed walls (`wall = :prescribed`): `du` there is the hook's rate,
# which TreeAMR leaves to the application ("Every state is unified" in `CODE.md`). Over
# every own point; a point on an outer face along a vertex-like dimension of the set
# (`C[d] == 1`) is a wall point, and `x_r` is the point one plane in along each such
# dimension, local `2` or `N`, as TreeAMR's relative hook reads it. The relative hook
# `f(x_w) + (u(x_r) − f(x_r))` has the rate `du(x_r) + ∂ₜ[f(x_w) − f(x_r)]`, the
# absolute one `f(x_w)` the rate `∂ₜ f(x_w)`; `∂ₜ` is the centred difference of `flo`
# and `fhi`, the case's potential at `t ∓ δ`, so exactly zero for a static one. `x_r`
# lies on no wall, so no thread reads what another writes.
@kernel function wall_rate_kernel!(du, @Const(outer), @Const(origins), @Const(spacings),
                                   geom, patches, flo, fhi, inv2δ, absolute::Bool, N::Int,
                                   ::Val{D},
                                   ::Val{C}) where {D,C}
    I = @index(Global, NTuple)                       # local, own
    b = I[D + 1]
    n = ntuple(e -> I[e], Val(D))
    ob = @inbounds outer[b]
    s = ntuple(Val(D)) do e
        C[e] == 1 && n[e] == 1 && ob[e][1] ? 1 : C[e] == 1 && n[e] == N + 1 && ob[e][2] ? -1 : 0
    end
    if any(!=(0), s)
        r = ntuple(e -> n[e] + s[e], Val(D))
        h = @inbounds spacings[b]
        o = @inbounds origins[b]
        xw3 = point_position(geom, patches, o, h, n, Val(C), b)
        xw = ntuple(e -> xw3[e], Val(D))
        if absolute
            @inbounds du[n..., 1, b] = (fhi(xw) - flo(xw)) * inv2δ
        else
            xr3 = point_position(geom, patches, o, h, r, Val(C), b)
            xr = ntuple(e -> xr3[e], Val(D))
            rate = ((fhi(xw) - fhi(xr)) - (flo(xw) - flo(xr))) * inv2δ
            @inbounds du[n..., 1, b] = du[r..., 1, b] + rate
        end
    end
end

# The implicit stage of Ohm's law at the owned cells (step 3's
# `solve_ohm_stage`), writing only `𝔈` into `U`, and tallying the outcome
# into `X`. `U` enters holding `u★`. Through the step cache where it is
# `active` (2026-10-24): the predictor seeded from the cell's latest recovery
# in the step, and the cell left holding the recovery of the state the solve
# returns. *(Amended 2026-10-30:)* with a hand-off `sc`, the third pass of
# the two-phase recovery: the solve's first recovery takes its level 1 from
# it.
@kernel function ohm_kernel!(Uw, @Const(ustar), @Const(B1), @Const(B2), @Const(B3), Xw, Cw, sc,
                             @Const(origins), @Const(spacings), geom, patches, provider, t,
                             γΔt, eos, opts, proj, pol, model, stage, active::Bool,
                             ::Val{D}, ::Val{GB},
                             ::Val{GX}, ::Val{GC}) where {D,GB,GX,GC}
    I = @index(Global, NTuple)                       # local, owned
    b = I[D + 1]
    n = ntuple(e -> I[e], Val(D))
    h = @inbounds spacings[b]
    x = point_position(geom, patches, @inbounds(origins[b]), h, n,
                       Val(cell_staggers(Val(D))), b)
    m = point_metric(provider, oftype(h, t), x, Val(cell_staggers(Val(D))), n, b)
    cons★ = read_vars(ustar, n, b, Val(NU))
    isg = inv(m.sqrtγ)
    B = cell_field(geom, patches, @inbounds(origins[b]), h, n, b,
                   cell_𝔅((B1, B2, B3), n, b, GB, Val(D))) * isg
    E★ = cons_𝔈(cons★) * isg
    ci = stored(n, GC)
    entry = read_entry(Cw, ci, b, active, typeof(h))
    E, _, r, nrec, entry2, hit = ohm_stage(eos, opts, proj, pol, model, m, cons★, E★, B,
                                           oftype(h, γΔt), seed_of(entry, cons★), entry, sc,
                                           (n..., b); stage=stage)
    if active
        write_entry!(Cw, ci, b, entry2)
        tally_seed!(Xw, stored(n, GX), b, SITE_STAGE, entry, hit)
    end
    𝔈 = m.sqrtγ * E
    @inbounds for k in 1:3
        Uw[n..., U_E + k - 1, b] = 𝔈[k]
    end
    xi = stored(n, GX)
    @inbounds begin
        for k in 1:N_OHM_BITS
            Xw[xi..., X_OHM + k - 1, b] += (r.flags >> (k - 1)) & one(UInt32)
        end
        if r.policy_flags != 0
            Xw[xi..., X_POLICY, b] += one(h)
            Xw[xi..., X_POLICY_OR, b] = unsafe_trunc(UInt32, Xw[xi..., X_POLICY_OR, b]) |
                                        r.policy_flags
        end
        Xw[xi..., X_RECOVERIES, b] += nrec
        Xw[xi..., X_MAX_RECOVERIES, b] = max(Xw[xi..., X_MAX_RECOVERIES, b], nrec)
    end
end

# The reset at the owned cells: recover, and where the policy repaired the
# state, write the repaired state's matter variables back — all but `𝔈`,
# which the reset does not touch. Counted into `X`: as the stage limiter
# (`STEP = false`), the cells written; as the step limiter, the cells
# written and the change they made to `√γ D` and `√γ τ`, which is what the
# reset injects into the state (step 6). Through the step cache where it is
# `active` (2026-10-24): seeded from the cell's latest recovery in the step,
# reused where its input is that one's; the stage limiter leaves its recovery
# in the cache, and the step limiter, which ends the step, invalidates it.
# *(Amended 2026-10-30:)* with a hand-off `sc`, the third pass of the
# two-phase recovery.
@kernel function reset_kernel!(uw, @Const(B1), @Const(B2), @Const(B3), Xw, Cw, sc,
                               @Const(origins), @Const(spacings), geom, patches, provider,
                               t, eos, opts, proj, pol, active::Bool, ::Val{D}, ::Val{GB},
                               ::Val{GX}, ::Val{GC},
                               ::Val{STEP}) where {D,GB,GX,GC,STEP}
    I = @index(Global, NTuple)                       # local, owned
    b = I[D + 1]
    n = ntuple(e -> I[e], Val(D))
    h = @inbounds spacings[b]
    x = point_position(geom, patches, @inbounds(origins[b]), h, n,
                       Val(cell_staggers(Val(D))), b)
    m = point_metric(provider, oftype(h, t), x, Val(cell_staggers(Val(D))), n, b)
    cons = read_vars(uw, n, b, Val(NU))
    isg = inv(m.sqrtγ)
    B = cell_field(geom, patches, @inbounds(origins[b]), h, n, b,
                   cell_𝔅((B1, B2, B3), n, b, GB, Val(D))) * isg
    E = cons_𝔈(cons) * isg
    ci = stored(n, GC)
    entry = read_entry(Cw, ci, b, active, typeof(h))
    prim, flags, _, entry2, hit = hydro_recovery(eos, opts, proj, pol, m, cons, E, B,
                                                 seed_of(entry, cons), entry, sc, (n..., b))
    if active
        tally_seed!(Xw, stored(n, GX), b, STEP ? SITE_STEP_LIMITER : SITE_STAGE_LIMITER, entry,
                    hit)
        if STEP
            @inbounds Cw[ci..., C_S, b] = oftype(h, NaN)   # the step ends: invalid
        else
            write_entry!(Cw, ci, b, entry2)
        end
    end
    if flags & EntropyEOS.FLAG_POL_ANY != 0
        c = prim2con(eos, m, prim, E, B)
        @inbounds for v in 1:(U_E - 1)
            uw[n..., v, b] = c[v]
        end
        xi = stored(n, GX)
        @inbounds if STEP
            # The injected totals per logical volume, `V Δ(√γ …)` (step 24): `V = 1` on a
            # brick and an affine patch, where the product is exact.
            V = cell_volume(geom, patches, @inbounds(origins[b]), h, n, b)
            Xw[xi..., X_STEP_RESETS, b] += one(h)
            Xw[xi..., X_INJECTED_D, b] += V * (c[U_D] - cons[U_D])
            Xw[xi..., X_INJECTED_TAU, b] += V * (c[U_TAU] - cons[U_TAU])
            Xw[xi..., X_INJECTED_DYE, b] += V * (c[U_DYE] - cons[U_DYE])
            if flags & EntropyEOS.FLAG_POL_S_FLOORED != 0 &&
               flags & EntropyEOS.FLAG_POL_ATMOSPHERE == 0
                Xw[xi..., X_S_FLOORS, b] += one(h)
                Xw[xi..., X_S_FLOOR_TAU, b] += V * (c[U_TAU] - cons[U_TAU])
            end
        else
            Xw[xi..., X_RESETS, b] += one(h)
        end
    end
end

# The first pass of the two-phase recovery at the owned cells (stage 4 of the
# recovery pipeline, 2026-10-30; "The two-phase recovery" in `CODE.md`): the
# metric, `B` averaged to the cell, `E` from the state `Uw` (ghost width
# `GU`; zero for a state vector), EntropyEOS's input as the site's own kernel
# computes it — the hydrodynamic recovery (`model = nothing`: the right-hand
# side, the limiters), or the stage solve's first recovery
# (`predictor_input(model, …)`) —, the step cache's entry and seed where it is
# `active`, exactly as the third pass reads them; and `con2prim_safe_start`
# into the hand-off `sc`, or nothing where the entry is reused.
@kernel function start_kernel!(sc, @Const(Uw), @Const(B1), @Const(B2), @Const(B3), @Const(Cw),
                               @Const(origins), @Const(spacings), geom, patches, provider,
                               t, eos, opts, proj,
                               pol, model, active::Bool, ::Val{D}, ::Val{GU}, ::Val{GB},
                               ::Val{GC}) where {D,GU,GB,GC}
    I = @index(Global, NTuple)                       # local, owned
    b = I[D + 1]
    n = ntuple(e -> I[e], Val(D))
    h = @inbounds spacings[b]
    x = point_position(geom, patches, @inbounds(origins[b]), h, n,
                       Val(cell_staggers(Val(D))), b)
    m = point_metric(provider, oftype(h, t), x, Val(cell_staggers(Val(D))), n, b)
    cons = read_vars(Uw, stored(n, GU), b, Val(NU))
    isg = inv(m.sqrtγ)
    B = cell_field(geom, patches, @inbounds(origins[b]), h, n, b,
                   cell_𝔅((B1, B2, B3), n, b, GB, Val(D))) * isg
    E = cons_𝔈(cons) * isg
    entry = read_entry(Cw, stored(n, GC), b, active, typeof(h))
    level1_start!(sc, (n..., b), eos, opts, proj, pol, start_input(model, m, cons, E, B),
                  seed_of(entry, cons), entry)
end

# The input of the first pass: the hydrodynamic recovery's, or the stage
# solve's first recovery's.
@inline start_input(::Nothing, m, cons, E, B) = first(hydro_input(m, cons, E, B))
@inline start_input(model::Conductivity, m, cons, E, B) = predictor_input(model, m, cons, E, B)

# The second pass: `con2prim_safe_finish` at every owned cell whose first
# stage was not done, behind the hand-off's per-cell guard — no compaction:
# on the CPU it would buy nothing, and every cell's work stays independent of
# the others', so one thread and four give the same result.
@kernel function finish_kernel!(sc, eos, opts, proj, ::Val{D}) where {D}
    I = @index(Global, NTuple)                       # local, owned: `(n..., b)`
    level1_finish!(sc, Tuple(I), eos, opts, proj)
end

# The fastest coordinate speed of light at the owned cells, over the present
# directions, into `X`: `max_d max |−βᵈ ± α√γ^{dd}|`. On a non-affine patch (step 24)
# along each logical axis, the light cone of `∇ζ^a` (`logical_light_cone`).
@kernel function light_kernel!(Xw, @Const(origins), @Const(spacings), geom, patches,
                               provider, t, ::Val{D},
                               ::Val{GX}) where {D,GX}
    I = @index(Global, NTuple)
    b = I[D + 1]
    n = ntuple(e -> I[e], Val(D))
    h = @inbounds spacings[b]
    x = point_position(geom, patches, @inbounds(origins[b]), h, n,
                       Val(cell_staggers(Val(D))), b)
    m = point_metric(provider, oftype(h, t), x, Val(cell_staggers(Val(D))), n, b)
    o = @inbounds origins[b]
    # The directions written out ("Sharp edges" in `CODE.md`): an `ntuple` closure over
    # `Val(d)` is not folded on Metal on a mapped patch (step 29); `max` in the order
    # `maximum` takes them, so that every number is what it was.
    λ1 = light_abs(geom, patches, o, h, m, n, Val(1), b, Val(D))
    λ = D == 1 ? λ1 :
        D == 2 ? max(λ1, light_abs(geom, patches, o, h, m, n, Val(2), b, Val(D))) :
        max(max(λ1, light_abs(geom, patches, o, h, m, n, Val(2), b, Val(D))),
            light_abs(geom, patches, o, h, m, n, Val(3), b, Val(D)))
    @inbounds Xw[stored(n, GX)..., X_LIGHT, b] = λ
end

# The larger speed of a cell's light cone along the logical axis `d`.
@inline function light_abs(geom, patches, o, h, m, n, vd::Val, b, ::Val{D}) where {D}
    λm, λp = logical_light_cone(geom, patches, o, h, m, n, Val(cell_staggers(Val(D))), vd, b)
    return max(abs(λm), abs(λp))
end

# --- the passes -------------------------------------------------------------------

GB_of(f::MHDFields) = (f.B[1].G, f.B[2].G, f.B[3].G)

# The per-block patches on the host, for a host diagnostic's positions: `nothing` on a
# brick.
host_patches(p) = p.patches === nothing ? nothing : Array(p.patches)
GA_of(f::MHDFields) = (f.A[1].G, f.A[2].G, f.A[3].G)

"""
    update_fields!(p::MHDProblem, u, t)

`𝔅 = curl A + 𝔅̄` on every stored face, from the potential held in the
state vector `u`: `scatter!` and `fill_ghosts!` of the three `A` sets, then
[`curl_A!`](@ref). What the implicit stage and the reset need of the field —
`B` is explicit in a stage, and the stage's `A` is its predictor's.
"""
function update_fields!(p::MHDProblem, u, t)
    for j in 1:3
        i = SEG_A + j - 1
        scatter!(p.sets[i], stateview(u, p.sets, i))
    end
    for i in fill_units(p)
        i == SEG_Φ || fill_set!(p, i, t)
    end
    curl_A!(p.f, p.𝔅̄, p.spacings, p.geometry, p.patches; p.origins, p.workgroupsize)
    return p
end

"""
    update_primitives!(p::MHDProblem, u, t) -> P

Steps 1 to 4 of [`mhd_rhs!`](@ref) and no further: scatter `u` into every
evolved set, fill the potentials' ghosts, compute `𝔅` on every stored face,
recover `P` at the owned cells, fill the primitives' ghosts and build `P`
in every ghost cell from them (no ghost is recovered, and the matter set's
ghosts are not written), and `q` at the owned cells. Returns the primitive
set `P`, filled in every stored cell.
"""
function update_primitives!(p::MHDProblem{T,D}, u, t; metric=p.provider) where {T,D}
    scatter!(p.sets, u)
    fill_potentials!(p, t)
    return primitives_from_sets!(p, t; metric)
end

# The phases of a right-hand side, each a function so that `bin/benchmark.jl` times what the
# step runs (step 14; "Precision and devices" in `CODE.md`): `fill_potentials!`, `curl_A!`,
# `recover_cells!`, `fill_primitives!` (in `update_primitives!`), then `face_fluxes!`,
# `edge_emfs!` and `tendencies!` (in `rhs!`).

# The ghost fill of the potentials `A_j` and `Φ̃`, each with its own hook.
function fill_potentials!(p::MHDProblem, t)
    for i in fill_units(p)
        fill_set!(p, i, t)
    end
    return p
end

# Steps 2 to 4 of the right-hand side on sets whose potentials are filled and
# whose matter holds the state on its owned cells (ghosts not needed):
# `𝔅` on every stored face; the recovery at the owned cells into `P` and the
# primitive set `W`; `W`'s ghost fill — copies at same-level faces, the
# bounded conservative prolongation centred on the parent at refinement
# boundaries (`default_ops_W`), with its own hook, which applies the complete
# outer boundary condition; `P` at every ghost cell from `W` and the ghost's
# own `B`; `q` at the owned cells. *(Amended in step 8, decided by Erik
# 2026-10-15: until then the matter's ghost fill was in conserved variables,
# and the recovery ran in every stored cell after it. Amended 2026-10-23,
# decided by Erik: the parent-centred primitive fill is the only one, and the
# conserved ghosts are no longer written.)*
function primitives_from_sets!(p::MHDProblem{T,D}, t; metric=p.provider) where {T,D}
    curl_A!(p.f, p.𝔅̄, p.spacings, p.geometry, p.patches; p.origins, p.workgroupsize)
    recover_cells!(p, t; metric)
    fill_primitives!(p, t; metric)
    return p.f.P
end

# The recovery at the owned cells, into `P` and `W`: the two-phase recovery's first passes
# where the problem has a hand-off, then the site's own kernel.
function recover_cells!(p::MHDProblem{T,D}, t; metric=p.provider) where {T,D}
    f = p.f
    recovery_start!(p, f.U.work, Val(f.U.G), nothing, t; metric)
    map_blocks!(primitive_kernel!, f.P, f.P.work, f.W.work, f.U.work, f.B[1].work,
                f.B[2].work, f.B[3].work, p.cache.work, f.X.work, p.handoff, p.origins,
                p.spacings, p.geometry, p.patches,
                metric, t, p.eos, p.opts, p.proj, p.pol, p.cache_on[], Val(D), Val(f.P.G),
                Val(f.U.G), Val(GB_of(f)), Val(p.cache.G), Val(f.X.G);
                workgroupsize=p.workgroupsize)
    return p
end

# `W`'s ghost fill with its own hook, `P` at every ghost cell from it, and `q` at the
# owned cells.
#
# On a layout with a kinked glue `W` carries the cells' `𝔅ⁱ` and `A_i` across it, and the
# pass after its fill writes the faces and edges beyond it from them ([`kinked_slots!`](@ref),
# [`kinked_ghosts!`](@ref); step 28).
function fill_primitives!(p::MHDProblem{T,D}, t; metric=p.provider) where {T,D}
    f = p.f
    kinked_slots!(p)
    fill_ghosts!(f.W, p.schedule_W;
                 boundary=p.boundary_W === nothing ? nothing : boundary_at(p.boundary_W, t))
    kinked_ghosts!(p)
    map_blocks!(ghost_kernel!, f.P, f.P.work, f.W.work, f.B[1].work, f.B[2].work,
                f.B[3].work, p.origins, p.spacings, p.geometry, p.patches, kinked_arg(p),
                metric, t,
                p.eos, f.P.forest.N,
                Val(D), Val(f.P.G), Val(f.W.G), Val(GB_of(f)); stored=true,
                workgroupsize=p.workgroupsize)
    # The brick reads no corner: `nothing`, its launch as before step 25.
    map_blocks!(charge_kernel!, f.P, f.P.work, p.geometry isa Cartesian ? nothing : p.origins,
                p.spacings, p.geometry, p.patches, Val(D), Val(f.P.G);
                workgroupsize=p.workgroupsize)
    return p
end

"""
    mhd_rhs!(du, u, p::MHDProblem, t)

The explicit right-hand side of every evolved variable, in the order "The
right-hand side" in `CODE.md` sets out (see the top of `src/evolution.jl`):
the matter's flux divergence and explicit sources, `A`'s EMF and gauge
gradient, and `Φ̃`'s gauge equation. The conduction current, the one
implicit term, is not here: it is [`ohm_solve!`](@ref)'s.

**Pure in `(u, t)` outside a step, and it never mutates `u`**: every
working array is scratch, rewritten in full, and every recovery is seeded
from `u` itself ([`state_guesses`](@ref)). Inside a step of
[`evolve!`](@ref) ([`with_step_cache`](@ref)) its recoveries go through the
step cache — seeded from the cell's latest recovery in the step, reused
where the input is that one's — and a step is pure in `uⁿ` (amended
2026-10-24, decided by Erik 2026-10-23; "The step cache" in `CODE.md`).
IMEXRungeKutta's `f_exp!`.
"""
function mhd_rhs!(du, u, p::MHDProblem, t)
    prepare!(p, u, t)
    rhs!(du, p, t)
    return nothing
end

"""
    prepare!(p::MHDProblem, u, t; metric = p.provider) -> p

Make the state `u` at `t` readable: scatter it into every evolved set, fill
the potentials' ghosts, and recover the primitives at the owned cells and
build them in every ghost ([`update_primitives!`](@ref)), in the metric
`metric`. The first half of [`mhd_rhs!`](@ref), whose second is
[`rhs!`](@ref); a script that owns the time loop calls the two in turn
("The coupling contract", "Two scripts" in `CODE.md`; added in step 10).
Returns `p`, whose prepared state the producer's adapters read (step 11's
[`ADMMatter`](@ref)). `metric` reaches the kernels only: the boundary hooks, the
interior and the initial data keep the case's own provider (proposed in
step 10). Public, not exported.
"""
function prepare!(p::MHDProblem, u, t; metric=p.provider)
    update_primitives!(p, u, t; metric)
    m0_prepare!(p.neutrinos, p, t)
    return p
end

"""
    rhs!(du, p::MHDProblem, t; metric = p.provider)

The explicit right-hand side of the state [`prepare!`](@ref) left in `p`
(with the same `metric`), into `du`: the kernel half of
[`mhd_rhs!`](@ref) (added in step 10). Public, not exported.
"""
function rhs!(du, p::MHDProblem, t; metric=p.provider)
    face_fluxes!(p, t; metric)
    edge_emfs!(p, t; metric)
    tendencies!(du, p, t; metric)
    m0_rhs!(p.neutrinos, du, p, t; metric)
    # **Every state is unified** (TreeAMR's rule, Erik 2026-12-01; "Every state is
    # unified" in `CODE.md`): the prescribed walls' `du` is the hook's rate, and then the
    # copies of every shared point get one `du`, so that a step, a pointwise linear
    # combination of states and right-hand sides, keeps a unified state unified.
    wall_rates!(du, p, t)
    unify!(du, state_sets(p), state_schedules(p))
    return nothing
end

"""
    wall_rates!(du, p::MHDProblem, t) -> du

`du` at the potentials' prescribed walls (`wall = :prescribed`, [`boundary_at`](@ref)):
the hook's rate, which TreeAMR leaves to the application, written before the
`unify!(du, …)` that ends [`rhs!`](@ref). For the relative hook, `f(x_w) + (u(x_r) −
f(x_r))` with `f` the case's potential, it is `du(x_r) + ∂ₜ[f(x_w) − f(x_r)]`, with `x_r`
the point one plane in along each outer face the wall point lies on, as the hook reads
it; for the absolute hook of a static potential `∂ₜ f(x_w)`. `∂ₜ` is a centred difference
of the case's potential at `t ± δ`, `δ = ∛ε · max(1, |t|)`: exactly zero where the
potential does not depend on `t`, and rounding's `ε/δ` where only the difference does not
(the shock tubes, `A = A₀ − tE` with the same `E` at both points). Without it the wall's
state followed the scheme's own `du` and drifted from the hook, which every fill
overwrites in the working array and nothing overwrites in `u` ("Every state is unified"
in `CODE.md`). Nothing on a periodic domain. Public, not exported.
"""
function wall_rates!(du, p::MHDProblem{T}, t) where {T}
    p.boundary === nothing && return du
    tt = T(t)
    δ = cbrt(eps(T)) * max(one(T), abs(tt))
    for i in SEG_A:SEG_Φ
        wall_rate!(statearray(du, p.sets, i), p, p.sets[i], p.boundary[i], tt, δ)
    end
    return du
end

# A potential's hook of another kind: its rate is not known here, so it is refused rather
# than its walls left to drift.
wall_rate!(dui, p, s, hook, t, δ) = throw(ArgumentError(
    "a potential's boundary hook must be a DirichletBoundary, got $(typeof(hook)): " *
    "TreeAMR leaves `du` at a prescribed wall to the application, the hook's time " *
    "derivative, and only a DirichletBoundary's is known here (CODE.md, \"Every state is " *
    "unified\")."))

function launch_wall_rate!(dui, p::MHDProblem{T,D}, s, flo, fhi, δ, absolute) where {T,D}
    map_blocks!(wall_rate_kernel!, s, dui, p.outer, p.origins, p.spacings, p.geometry,
                p.patches, flo, fhi,
                inv(2δ), absolute, s.forest.N, Val(D), Val(staggers(s));
                workgroupsize=p.workgroupsize)
    return nothing
end

# The numerical fluxes at the faces, restricted at the coarse-fine faces.
function face_fluxes!(p::MHDProblem{T,D}, t; metric=p.provider) where {T,D}
    f = p.f
    GB = GB_of(f)
    ntuple(Val(D)) do d
        Fd = f.F[d]
        map_blocks!(flux_kernel!, Fd, Fd.work, f.P.work, f.B[d].work, p.origins,
                    p.spacings, p.geometry, p.patches,
                    metric, t, p.eos, Val(D), Val(d), Val(Fd.G), Val(f.P.G), Val(GB[d]),
                    p.limiter, p.solver; workgroupsize=p.workgroupsize)
        nothing
    end
    # The copies of a shared face, across a coarse-fine face and a glue, one number: the
    # fluxes as their chart group (AMR-16; "Conservation across a glue" in `CODE.md`).
    p.fixup && unify!(f.FG, p.ischeds_F)
    return p
end

# The EMFs at the edges, restricted at the coarse-fine faces.
function edge_emfs!(p::MHDProblem{T,D}, t; metric=p.provider) where {T,D}
    f = p.f
    GB = GB_of(f)
    ntuple(Val(3)) do j
        a, b = mod1(j + 1, 3), mod1(j + 2, 3)
        Ej = f.EMF[j]
        map_blocks!(emf_kernel!, Ej, Ej.work, f.P.work, f.B[a].work, f.B[b].work, p.origins,
                    p.spacings, p.geometry, p.patches, metric, t, Val(D), Val(j),
                    Val(Ej.G), Val(f.P.G),
                    Val(GB[a]), Val(GB[b]), p.limiter; workgroupsize=p.workgroupsize)
        nothing
    end
    p.fixup && unify_emfs!(p)
    return p
end

# The EMFs' copies of a shared edge one number: along the axes up to `D` as their chart
# group (AMR-16), the others set by set; in 1D set by set, where the one along x has no
# shared point.
function unify_emfs!(p::MHDProblem{T,D}) where {T,D}
    f = p.f
    if D == 1
        for j in 1:3
            p.ischeds_EMF[j] === nothing || unify!(f.EMF[j], p.ischeds_EMF[j])
        end
    else
        unify!(f.EG, p.ischeds_EMF[1:D])
        for j in (D + 1):3
            unify!(f.EMF[j], p.ischeds_EMF[j])
        end
    end
    return p
end

# The tendencies into `du`: the matter's flux divergence and sources, `A_j`'s and `Φ̃`'s.
function tendencies!(du, p::MHDProblem{T,D}, t; metric=p.provider) where {T,D}
    f = p.f
    map_blocks!(matter_rhs_kernel!, f.U, statearray(du, p.sets, SEG_U), f.P.work,
                map(F -> F.work, f.F), p.origins, p.spacings, p.geometry, p.patches,
                metric, t, Val(D),
                Val(f.P.G), Val(first(f.F).G); workgroupsize=p.workgroupsize)
    GA = GA_of(f)
    ntuple(Val(3)) do j
        i = SEG_A + j - 1
        map_blocks!(potential_rhs_kernel!, p.sets[i], statearray(du, p.sets, i),
                    f.EMF[j].work, f.A[1].work, f.A[2].work, f.A[3].work, f.Φ.work,
                    p.origins, p.spacings, p.geometry, p.patches, metric, t, Val(D), Val(j),
                    Val(f.EMF[j].G),
                    Val(GA), Val(f.Φ.G); workgroupsize=p.workgroupsize)
        nothing
    end
    map_blocks!(gauge_rhs_kernel!, f.Φ, statearray(du, p.sets, SEG_Φ), f.A[1].work,
                f.A[2].work, f.A[3].work, f.Φ.work, p.origins, p.spacings, p.geometry,
                p.patches, metric, t, p.ξ, Val(D), Val(GA),
                Val(f.Φ.G); workgroupsize=p.workgroupsize)
    return nothing
end

"""
    ohm_solve!(U, u★, γΔt, p::MHDProblem, t)

IMEXRungeKutta's `solve_imp!`: `U = u★ + γΔt g(U)` with `g` the conduction
current in Ampère's law, solved per owned cell by
[`solve_ohm_stage`](@ref) with the stage's own `B` (from `u★`'s `A`, which
the implicit part does not change). `U` holds a copy of `u★` on entry, and
only its `𝔈` is written ("The implicit stage solve" in `CODE.md`); the
recovery's repair of an inadmissible `u★` stays inside the solve. Each
cell's outcome is tallied into the diagnostics set ([`ohm_tally`](@ref)).
"""
ohm_solve!(U, ustar, γΔt, p::MHDProblem, t) = stage_solve!(U, ustar, γΔt, p, t)

"""
    stage_solve!(U, u★, γΔt, p::MHDProblem, t; metric = p.provider)

[`ohm_solve!`](@ref) in the metric `metric` (added in step 10): the verb a
script's `solve_imp!` calls. Public, not exported.
"""
function stage_solve!(U, ustar, γΔt, p::MHDProblem{T,D}, t; metric=p.provider) where {T,D}
    f = p.f
    update_fields!(p, ustar, t)
    # The neutrinos' absorption first, closed-form (steps 18, 19): with
    # feedback its matter share is written into `U`, and Ohm's solve recovers
    # from u★ shifted by it, a copy; without neutrinos `us` is u★'s.
    us = m0_stage!(p.neutrinos, U, ustar, γΔt, p, t)
    recovery_start!(p, us, Val(ntuple(_ -> 0, D)), p.model, t; metric)
    map_blocks!(ohm_kernel!, f.U, statearray(U, p.sets, SEG_U), us, f.B[1].work, f.B[2].work,
                f.B[3].work, f.X.work, p.cache.work, p.handoff, p.origins, p.spacings,
                p.geometry, p.patches,
                metric, t, γΔt, p.eos, p.opts, p.proj, p.pol, p.model, p.stage,
                p.cache_on[], Val(D), Val(GB_of(f)), Val(f.X.G), Val(p.cache.G);
                workgroupsize=p.workgroupsize)
    return nothing
end

"""
    reset_atmosphere!(u, integ, p::MHDProblem, t)

The reset, with the limiter signature `(u, integrator, p, t)`: recover every
owned cell of `u` and, where EntropyEOS's two levels repaired the state (a
face of the valid range — the density, `Yₑ` and entropy bounds, the rapidity
cap — or the atmosphere: `FLAG_POL_ANY`), write the repaired state's matter
variables back into `u`; `𝔈` is
not touched. Passed to the integrator as both the stage limiter and the step
limiter ("Floors, the atmosphere and the magnetosphere" in `CODE.md`). The
cells it writes are counted into the diagnostics set.

*(Proposed in step 5:)* any policy repair is written back, not the
atmosphere alone: every repaired state is exactly invertible, and is what
the next right-hand side would recover anyway.

Until TreeAMR 0.3 it also copied the potentials' prescribed low walls into
`u` after its own fill of `Φ̃` (`walls_to_state!`, step 8); under closed
blocks every fill overwrites the wall from the hook, and the right-hand side
moves `u`'s wall at the hook's rate ([`wall_rates!`](@ref)), so nothing is
copied ("Boundaries", "Every state is unified" in `CODE.md`). It writes
matter cells only, which have no shared point, so it leaves a unified state
unified; the interior's paste, which writes the potentials, unifies after it.

This method counts its writes as the stage limiter's; [`reset_step!`](@ref)
is the same reset in the step limiter's role.
"""
reset_atmosphere!(u, integ, p::MHDProblem, t) = stage_limit!(u, p, t)

"""
    stage_limit!(u, p::MHDProblem, t; metric = p.provider)
    step_limit!(u, p::MHDProblem, t; metric = p.provider)

The reset as the stage limiter ([`reset_atmosphere!`](@ref)) and as the
step limiter ([`reset_step!`](@ref)), in the metric `metric`, without the
integrator argument: the verbs a script's limiters call (added in step 10).
Public, not exported.
"""
stage_limit!(u, p::MHDProblem, t; metric=p.provider) = reset!(u, p, t, Val(false); metric)
function step_limit!(u, p::MHDProblem, t; metric=p.provider)
    reset!(u, p, t, Val(true); metric)
    m0_step!(p.neutrinos, p, t)            # one sweep of the optical depth (step 18)
    return u
end

"""
    reset_step!(u, integ, p::MHDProblem, t)

[`reset_atmosphere!`](@ref) as the step limiter: the same writes, counted
apart, with what they change in `√γ D` and `√γ τ` summed per cell — the rest
mass and the energy the reset injects into the state, since only the step
limiter's writes reach `uⁿ⁺¹` ([`ohm_tally`](@ref); added in step 6).
As the end of a step it also invalidates every cell's step-cache entry,
where the cache is active (2026-10-24).
"""
reset_step!(u, integ, p::MHDProblem, t) = step_limit!(u, p, t)

function reset!(u, p::MHDProblem{T,D}, t, step::Val; metric=p.provider) where {T,D}
    f = p.f
    # A black hole's interior first (step 9): the fill and the recovery below
    # see the pasted state.
    paste_in_role!(u, p, p.interior, t, step)
    update_fields!(p, u, t)
    uU = statearray(u, p.sets, SEG_U)
    recovery_start!(p, uU, Val(ntuple(_ -> 0, D)), nothing, t; metric)
    map_blocks!(reset_kernel!, f.U, uU, f.B[1].work, f.B[2].work,
                f.B[3].work, f.X.work, p.cache.work, p.handoff, p.origins, p.spacings,
                p.geometry, p.patches,
                metric, t, p.eos, p.opts, p.proj, p.pol, p.cache_on[], Val(D),
                Val(GB_of(f)), Val(f.X.G), Val(p.cache.G), step;
                workgroupsize=p.workgroupsize)
    return nothing
end

# The first two passes of the two-phase recovery at every owned cell
# (`start_kernel!`, `finish_kernel!`), for the state `Uw` of ghost width `GU`
# and the site whose first recovery `model` names (`nothing`: the
# hydrodynamic recovery), right before the site's own kernel, the third pass;
# nothing where the problem recovers fused (`two_phase = false`).
function recovery_start!(p::MHDProblem{T,D}, Uw, GU::Val, model, t;
                         metric=p.provider) where {T,D}
    sc = p.handoff
    sc === nothing && return nothing
    f = p.f
    map_blocks!(start_kernel!, p.cache, sc, Uw, f.B[1].work, f.B[2].work, f.B[3].work,
                p.cache.work, p.origins, p.spacings, p.geometry, p.patches, metric, t,
                p.eos, p.opts, p.proj, p.pol,
                model, p.cache_on[], Val(D), GU, Val(GB_of(f)), Val(p.cache.G);
                workgroupsize=p.workgroupsize)
    map_blocks!(finish_kernel!, p.cache, sc, p.eos, p.opts, p.proj, Val(D);
                workgroupsize=p.workgroupsize)
    return nothing
end

# --- the step cache ---------------------------------------------------------------

"""
    invalidate_step_cache!(p::MHDProblem)

Mark every cell's step-cache entry invalid (its `s` slot NaN), so that the
next recovery of every cell is seeded from the state. Added 2026-10-24.
"""
function invalidate_step_cache!(p::MHDProblem)
    w = p.cache.work
    selectdim(w, ndims(w) - 1, C_S) .= eltype(w)(NaN)
    return p
end

"""
    with_step_cache(f, p::MHDProblem; active = true)

Call `f()` — IMEXRungeKutta's `step!` or `solve!` on an integrator over `p`
— with `p`'s step cache active, and return what it returns. The cache is
invalidated before, and switched off and invalidated again after, in a
`finally`, so that whatever `f` does, or throws, the first step `f` takes
starts with an invalid cache and nothing outside sees one. Within, the
step limiter ([`reset_step!`](@ref)) invalidates it at the end of every
step. So each step is a pure function of `uⁿ`, `t` and `Δt` (IMEXRungeKutta
1.4 neither retries nor rejects a step, and an exception leaves `integ.u =
uⁿ`), whatever came before it: one chunk or two, a restart, one thread or
four give the same run bit for bit. [`evolve!`](@ref) wraps its stepping in
this; every other caller — a callback called directly, an `after_step`
monitor, an integrator a test builds — runs with the cache off, exactly as
before it existed. `active = false` calls `f()` alone (the negative
control). "The step cache" in `CODE.md`; added 2026-10-24, decided by Erik
2026-10-23.
"""
function with_step_cache(f, p::MHDProblem; active::Bool=true)
    active || return f()
    p.cache_on[] && throw(ArgumentError(
        "with_step_cache: the step cache of this problem is already active; nesting would " *
        "end the outer steps' cache early (CODE.md, \"The step cache\")."))
    invalidate_step_cache!(p)
    p.cache_on[] = true
    try
        return f()
    finally
        p.cache_on[] = false
        invalidate_step_cache!(p)
    end
end

# --- diagnostics ------------------------------------------------------------------

"""
    clear_tally!(p::MHDProblem)

Zero the per-cell tallies of the diagnostics set, at the start of a chunk.
"""
clear_tally!(p::MHDProblem) = (p.f.X.work .= 0; p)

"""
    ohm_tally(p::MHDProblem) -> NamedTuple

The implicit stages and resets since the last [`clear_tally!`](@ref), summed
over the owned cells ("The implicit stage solve" in `CODE.md`: each outcome
flagged, counted, and reduced per chunk):

- `bits`: for each of the nine `OhmStageResult` flag bits, in bit order
  (`OHM_SIGMA_ZERO` … `OHM_REPAIRED`), the number of cell-stages that set it;
- `flags`: the `|` of every flag bit seen;
- `policy`, `policy_flags`: the cell-stages whose returned state the policy
  repaired, and the `|` of their policy flags;
- `recoveries`, `max_recoveries`: the recoveries the stages made, and the
  most one stage made;
- `resets`: the cells the reset wrote back as the stage limiter;
- `step_resets`: the cells it wrote back as the step limiter (added in step
  6);
- `injected_D`, `injected_τ`: the volume integrals `Σ V hᴰ Δ(√γ D)` and
  `Σ V hᴰ Δ(√γ τ)` of those step-limiter writes — the rest mass and the
  energy the reset put into the state (negative where it took some out);
- `injected_DYₑ` *(added in step 13)*: likewise `Σ hᴰ Δ(√γ D Yₑ)`, the
  lepton number;
- `s_floors`, `s_floor_τ` *(added in step 13)*: the step limiter's writes
  that floored the entropy on a state not sent to the atmosphere, and their
  `Σ hᴰ Δ(√γ τ)`: what a star on the window's minimum costs;
- `seeds` *(added 2026-10-24)*: per site — `rhs`, `stage` (the stage
  solve's first recovery), `stage_limiter`, `step_limiter` — the recoveries
  made inside a step as `(; cold, warm, reused)`: seeded from the state,
  seeded from the step cache, or reused from it without calling EntropyEOS
  ("The step cache" in `CODE.md`). Zero for recoveries outside a step.

The counts are integers carried in the set's float type, exact below `2^24`
in `Float32`.
"""
function ohm_tally(p::MHDProblem{T,D}) where {T,D}
    X = p.f.X
    count(v) = roundint(mesh_mapreduce(identity, +, zero(T), X; vars=v))
    bits = ntuple(k -> count(X_OHM + k - 1), N_OHM_BITS)
    flags = UInt32(0)
    for k in 1:N_OHM_BITS
        bits[k] > 0 && (flags |= UInt32(1) << (k - 1))
    end
    policy_flags = mesh_mapreduce(x -> unsafe_trunc(UInt32, x), |, UInt32(0), X;
                                  vars=X_POLICY_OR)
    forest = X.forest
    volume(v) = mesh_mapreduce(identity, +, zero(T), X; vars=v,
                               weight=key -> geometry_spacing(p.geometry, T, forest, key)^D)
    return (; bits, flags, policy=count(X_POLICY), policy_flags,
            recoveries=count(X_RECOVERIES),
            max_recoveries=roundint(mesh_mapreduce(identity, max, zero(T), X;
                                                   vars=X_MAX_RECOVERIES)),
            resets=count(X_RESETS), step_resets=count(X_STEP_RESETS),
            injected_D=volume(X_INJECTED_D), injected_τ=volume(X_INJECTED_TAU),
            injected_DYₑ=volume(X_INJECTED_DYE), s_floors=count(X_S_FLOORS),
            s_floor_τ=volume(X_S_FLOOR_TAU), seeds=seed_tally(count))
end

function seed_tally(count)
    site(s) = (; cold=count(X_SEEDS + 3 * (s - 1)), warm=count(X_SEEDS + 3 * (s - 1) + 1),
               reused=count(X_SEEDS + 3 * (s - 1) + 2))
    return (; rhs=site(SITE_RHS), stage=site(SITE_STAGE), stage_limiter=site(SITE_STAGE_LIMITER),
            step_limiter=site(SITE_STEP_LIMITER))
end

"""
    max_light_rate(p::MHDProblem, t) -> max λ/h

The fastest coordinate speed of light anywhere on the mesh, over the present
directions, divided by the local spacing: the time step is
`cfl / (D · max λ/h)` ("Time integration" in `CODE.md`: `Δt` from the
light-speed CFL on the finest level). Overwrites the light-speed slot of the
diagnostics set.
"""
max_light_rate(p::MHDProblem, t) = max_rate(p, nothing, t)

"""
    max_rate(p::MHDProblem, u, t; metric = p.provider) -> max λ/h

[`max_light_rate`](@ref) in the metric `metric` (added in step 10): what a
script's `Δt` reads. The light cone depends on the metric alone, so `u` is
not read today; it is in the signature for a rate that reads the state
(split speeds, the matter's coupled run). Public, not exported.
"""
function max_rate(p::MHDProblem{T,D}, u, t; metric=p.provider) where {T,D}
    X = p.f.X
    map_blocks!(light_kernel!, X, X.work, p.origins, p.spacings, p.geometry, p.patches,
                metric, T(t), Val(D),
                Val(X.G); workgroupsize=p.workgroupsize)
    forest = X.forest
    return mesh_mapreduce(identity, max, zero(T), X; vars=X_LIGHT,
                          weight=key -> inv(geometry_spacing(p.geometry, T, forest, key)))
end

# `h ∇·𝔅 = Σ_d (𝔅ᵈ[n + e_d] − 𝔅ᵈ[n])` at the owned cells, into `X`.
@kernel function divB_kernel!(Xw, @Const(B1), @Const(B2), @Const(B3), ::Val{D}, ::Val{GB},
                              ::Val{GX}) where {D,GB,GX}
    I = @index(Global, NTuple)
    b = I[D + 1]
    n = ntuple(e -> I[e], Val(D))
    B = (B1, B2, B3)
    div = sum(ntuple(Val(D)) do d
        @inbounds B[d][stored(shift(n, d, 1), GB[d])..., 1, b] - B[d][stored(n, GB[d])..., 1, b]
    end)
    @inbounds Xw[stored(n, GX)..., X_DIVB, b] = div
end

"""
    max_div_B(p::MHDProblem, u, t) -> max |∇·𝔅| h / max |𝔅|

The divergence of the magnetic field of the state `u`, as the plan states its
claim (step 7): `𝔅 = curl A + 𝔅̄` on every face from `u`'s potential
([`update_fields!`](@ref)), the largest `|Σ_d (𝔅ᵈ[n + e_d] − 𝔅ᵈ[n])|` over the
owned cells — `h ∇·𝔅` — over the largest `|𝔅ᵈ|` on any owned face (zero when
there is no field at all). Structurally zero ("Where the fields live" in
`CODE.md`), so this measures rounding. Overwrites the scratch sets `A`, `B`
and the `X_DIVB` slot of `X`.
"""
function max_div_B(p::MHDProblem{T,D}, u, t) where {T,D}
    f = p.f
    update_fields!(p, u, t)
    map_blocks!(divB_kernel!, f.X, f.X.work, f.B[1].work, f.B[2].work, f.B[3].work, Val(D),
                Val(GB_of(f)), Val(f.X.G); workgroupsize=p.workgroupsize)
    div = mesh_mapreduce(abs, max, zero(T), f.X; vars=X_DIVB)
    scale = maximum(d -> mesh_mapreduce(abs, max, zero(T), f.B[d]; vars=1, primaries=false),
                    1:3)
    return scale > 0 ? div / scale : div
end

# Each owned cell's values times its volume `V`, in place (step 24).
@kernel function volume_weight_kernel!(w, @Const(origins), @Const(spacings), geom, patches,
                                       ::Val{D}, ::Val{NV}) where {D,NV}
    I = @index(Global, NTuple)                       # local, owned
    b = I[D + 1]
    n = ntuple(e -> I[e], Val(D))
    V = cell_volume(geom, patches, @inbounds(origins[b]), @inbounds(spacings[b]), n, b)
    @inbounds for v in 1:NV
        w[n..., v, b] *= V
    end
end

# Each owned point of a potential's set times its volume `|𝒥|` per logical volume, in
# place (step 25; `point_weight`).
@kernel function point_weight_kernel!(w, @Const(origins), @Const(spacings), geom, patches,
                                      ::Val{D}, ::Val{C}, ::Val{NV}) where {D,C,NV}
    I = @index(Global, NTuple)                       # local, own
    b = I[D + 1]
    n = ntuple(e -> I[e], Val(D))
    J = point_weight(geom, patches, @inbounds(origins[b]), @inbounds(spacings[b]), n,
                     Val(C), b)
    @inbounds for v in 1:NV
        w[n..., v, b] *= J
    end
end

"""
    point_weighted(p::MHDProblem, fs, seg) -> seg′

The state-vector segment `seg` of the set `fs` with each owned point's values times the
volume it stands for per logical volume, so that a reduction weighted by the block's `hᴰ`
is a volume integral (step 25): a cell's `V` ([`cell_weighted`](@ref)), and a point of a
potential's set `|𝒥|` there ([`point_weight`](@ref)). `seg` itself on a brick and where
every block lies on an affine patch.
"""
point_weighted(p::MHDProblem, fs, seg) =
    all(==(0), staggers(fs)) ? cell_weighted(p, fs, seg) :
    point_weighted(p.geometry, p, fs, seg)
point_weighted(::Cartesian, p, fs, seg) = seg
function point_weighted(g::Mapped, p, fs::FieldSet{T,D}, seg) where {T,D}
    nonaffine_blocks(g, fs.forest) || return seg
    w = copy(seg)
    map_blocks!(point_weight_kernel!, fs, statearray(w, fs), p.origins, p.spacings, g,
                p.patches, Val(D), Val(staggers(fs)), Val(fs.nvars);
                workgroupsize=p.workgroupsize)
    return w
end

"""
    cell_weighted(p::MHDProblem, fs, seg) -> seg′

The state-vector segment `seg` of the cell set `fs` with each owned cell's values
times the cell's volume `V` per logical volume ("The mapped patch" in `CODE.md`; step
24), so that a reduction weighted by the block's `hᴰ` is the integral `Σ V hᴰ`. On a
brick, and on a layout whose blocks all lie on affine patches, `V = 1`, and `seg`
itself comes back, so that every total there is what it was.
"""
cell_weighted(p::MHDProblem, fs, seg) = cell_weighted(p.geometry, p, fs, seg)
cell_weighted(::Cartesian, p, fs, seg) = seg
function cell_weighted(g::Mapped, p, fs::FieldSet{T,D}, seg) where {T,D}
    nonaffine_blocks(g, fs.forest) || return seg
    w = copy(seg)
    map_blocks!(volume_weight_kernel!, fs, statearray(w, fs), p.origins, p.spacings, g,
                p.patches, Val(D), Val(fs.nvars); workgroupsize=p.workgroupsize)
    return w
end

"""
    conserved_totals(p::MHDProblem, u) -> NTuple{10}

The domain integral `Σ V hᴰ U_v` of each of the ten cell variables of the
state vector `u`: rest mass `√γ D`, the total momentum `√γ S_i`, the total
energy `√γ τ`, `√γ D Yₑ`, `√γ D s`, and `𝔈`. Through TreeAMR's
volume-weighted `mesh_mapreduce`, combined in block order; `V`, the cell's volume
per logical volume, is 1 on a brick and an affine patch ([`cell_weighted`](@ref)).
"""
function conserved_totals(p::MHDProblem{T,D}, u) where {T,D}
    U = p.sets[SEG_U]
    forest = U.forest
    uU = cell_weighted(p, U, stateview(u, p.sets, SEG_U))
    return ntuple(v -> mesh_mapreduce(identity, +, zero(T), U, uU; vars=v,
                                      weight=key -> geometry_spacing(p.geometry, T, forest,
                                                                     key)^D), Val(NU))
end

"""
    conserved_scales(p::MHDProblem, u) -> NTuple{10}

`Σ V hᴰ |U_v|` for each cell variable: the scale a drift in
[`conserved_totals`](@ref) is rounding against.
"""
function conserved_scales(p::MHDProblem{T,D}, u) where {T,D}
    U = p.sets[SEG_U]
    forest = U.forest
    uU = cell_weighted(p, U, stateview(u, p.sets, SEG_U))
    return ntuple(v -> mesh_mapreduce(abs, +, zero(T), U, uU; vars=v,
                                      weight=key -> geometry_spacing(p.geometry, T, forest,
                                                                     key)^D), Val(NU))
end
