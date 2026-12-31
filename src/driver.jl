# The driver: a case as data, its initial data on the mesh, and one chunked
# evolution on a uniform mesh.
#
# TreeHydro's discipline, reduced to what step 5 needs: **a case is data** —
# the pointwise solution, the EOS and its recovery options, the
# conductivity, the metric, the background field and the box — and nothing in
# this file knows what an Alfvén wave is. The run is cut into chunks, each a
# fresh integrator (reusing the previous one's scratch) with its own `Δt` from
# the light-speed CFL measured at the chunk's start and its own tally of the
# implicit stages; between chunks is where a regrid will go (step 8).
#
# Initial data and references are **exact**: the matter set holds cell
# averages, so it is filled by a tensor-product three-point Gauss quadrature of
# the conserved state over each cell (exact to `O(h⁶)`), and the potentials
# hold point values, so they are sampled. With `A` exact at the edges, `𝔅` from
# the curl is the exact face average of the field — in 1D the exact cell
# average — so the scheme starts from the solution and nothing else.

"""
    MHDCase(T, Val(D); fields, potential, eos, opts = Con2PrimOptions{T}(), proj, pol,
            model, provider = Flat(), 𝔅̄ = 0, periodic, extents, roots, interior = nothing,
            static_potential = false, gauge_damping = nothing, layout = nothing)
    MHDCase(case::MHDCase; layout)

A problem, as data:

- `fields(x, t) -> (ρ, v, s, Yₑ, E, B)` — the solution at the point
  `x::SVector{3,T}` (zero along the missing directions) and time `t`: the
  rest-mass density, the contravariant velocity, the entropy, the electron
  fraction, and the contravariant fields `Eⁱ`, `Bⁱ` the normal observer sees;
- `potential(x, t) -> (A, Φ̃)` — the covariant vector potential and the gauge
  scalar there, with `[ijk] ∂ⱼA_k + 𝔅̄ⁱ = √γ Bⁱ`;
- `eos`, `opts`, `proj`, `pol`: EntropyEOS's EOS, `Con2PrimOptions`,
  `ProjectionOptions` (level 1, the valid range) and `PolicyOptions` (level
  2, the atmosphere), as [`recovery_options`](@ref) builds them; `model`: the
  conductivity; `provider`: the metric;
- `𝔅̄`: the constant densitized background field (`src/curl.jl`);
- `periodic`, `extents`, `roots`: the box, per dimension;
- `interior`: `nothing`, or a black hole's [`HoleInterior`](@ref), inside
  which the limiters replace the state by `fields` and `potential` (step 9);
- `static_potential`: whether `potential` does not depend on `t`, which makes
  the potentials' Dirichlet hooks absolute ([`DirichletBoundary`](@ref);
  decided by Erik 2026-11-03). `false` keeps the relative hook (AMR-7), which
  a potential growing in time needs under IMEX;
- `gauge_damping`: the case's own `ξ`, or `nothing` for [`default_ξ`](@ref)'s
  `16/L` — a static potential with `Φ̃ ≠ 0` is a stationary solution of the
  damped gauge only at `ξ = 0` (step 9, round 4);
- `layout` *(step 23)*: `nothing`, a brick of `roots` over `extents`, or a TreeMultiPatch
  layout, whose forest [`evolve!`](@ref) builds (`layout_forest`) and whose geometry
  every kernel reads ([`GeometryProvider`](@ref)). On a layout the case's `roots` and
  `extents` do not make the mesh (the extents still set [`default_ξ`](@ref)), and
  `periodic` says only whether the case has Dirichlet hooks (`true`: none, the layout
  glues every face; "On a forest of patches" in `CODE.md`).
  `MHDCase(case; layout)` is `case` on `layout`.

Both callbacks become kernel arguments, so they must capture `isbits` values
only. Where `fields` is an exact solution at every `t`, it is also the
reference ([`exact_state`](@ref)). A case that is not periodic in every
dimension is given Dirichlet boundaries from the same two callbacks
([`case_boundary`](@ref), [`DirichletBoundary`](@ref); step 6), so there
they must also be the solution outside the box for as long as the run lasts.
"""
struct MHDCase{T,D,FL,PT,EOS,OPT,PRJ,POL,MOD,MET,IN,LA}
    fields::FL
    potential::PT
    eos::EOS
    opts::OPT
    proj::PRJ
    pol::POL
    model::MOD
    provider::MET
    𝔅̄::SVector{3,T}
    periodic::NTuple{D,Bool}
    extents::NTuple{D,Tuple{T,T}}
    roots::NTuple{D,Int}
    interior::IN
    static_potential::Bool
    gauge_damping::Union{Nothing,T}
    layout::LA                   # `nothing` (a brick) or a TreeMultiPatch layout (step 23)
end

function MHDCase(::Type{T}, ::Val{D}; fields, potential, eos, opts=nothing, proj, pol,
                 model::Conductivity, provider::MetricProvider=Flat(), 𝔅̄=nothing,
                 periodic, extents, roots, interior=nothing,
                 static_potential::Bool=false, gauge_damping=nothing,
                 layout=nothing) where {T,D}
    layout === nothing || layout isa TreeMultiPatch.PatchLayout{D} || throw(ArgumentError(
        "layout is `nothing` (a brick) or a $(D)-dimensional TreeMultiPatch layout, got " *
        "$(typeof(layout))"))
    per = periodic isa Tuple ? ntuple(d -> Bool(periodic[d]), D) : ntuple(_ -> Bool(periodic), D)
    length(extents) == D || throw(ArgumentError(
        "a case needs one extent per dimension, got $(length(extents)) for D = $D."))
    ext = ntuple(d -> (T(extents[d][1]), T(extents[d][2])), D)
    all(d -> ext[d][2] > ext[d][1], 1:D) || throw(ArgumentError(
        "each extent must be nonempty and increasing, got $ext."))
    rs = roots isa Tuple ? ntuple(d -> Int(roots[d]), D) : ntuple(_ -> Int(roots), D)
    all(>(0), rs) || throw(ArgumentError("root counts must be positive, got $rs."))
    o = opts === nothing ? EntropyEOS.Con2PrimOptions{T}() : opts
    B̄ = 𝔅̄ === nothing ? zero(SVector{3,T}) : SVector{3,T}(𝔅̄)
    return MHDCase{T,D,typeof(fields),typeof(potential),typeof(eos),typeof(o),typeof(proj),
                   typeof(pol),typeof(model),typeof(provider),typeof(interior),typeof(layout)}(
        fields, potential, eos, o, proj, pol, model, provider, B̄, per, ext, rs, interior,
        static_potential, gauge_damping === nothing ? nothing : T(gauge_damping), layout)
end

MHDCase(c::MHDCase{T,D}; layout) where {T,D} =
    MHDCase(T, Val(D); fields=c.fields, potential=c.potential, eos=c.eos, opts=c.opts,
            proj=c.proj, pol=c.pol, model=c.model, provider=c.provider, 𝔅̄=c.𝔅̄,
            periodic=c.periodic, extents=c.extents, roots=c.roots, interior=c.interior,
            static_potential=c.static_potential, gauge_damping=c.gauge_damping, layout)

"""
    case_on(backend, case::MHDCase) -> MHDCase

`case` where `backend`'s kernels read it: on the CPU the same case; on a device the case
with its EOS ([`eos_on`](@ref)), its metric ([`provider_on`](@ref)) and the tables in its
`fields` and `potential` uploaded, through the `Adapt` rules of the structs that hold them.
The callbacks are kernel arguments, taken by value: a star's tables of 129 knots inside
them are over the 4096 bytes Metal allows one argument, and every GPU thread would copy
them. Called where a case enters the kernels — [`MHDProblem`](@ref), so its hooks and
interior, the initial data ([`case_state!`](@ref)) and the initial adaptation — with the
host's case, which stays the one the host reads. See "Devices" in `CODE.md`.
"""
case_on(::CPU, case::MHDCase) = case
case_on(backend::Backend, c::MHDCase{T,D}) where {T,D} =
    MHDCase(T, Val(D); fields=Adapt.adapt(backend, c.fields),
            potential=Adapt.adapt(backend, c.potential), eos=eos_on(backend, c.eos),
            opts=c.opts, proj=c.proj, pol=c.pol, model=c.model,
            provider=provider_on(backend, c.provider), 𝔅̄=c.𝔅̄, periodic=c.periodic,
            extents=c.extents, roots=c.roots, interior=c.interior,
            static_potential=c.static_potential, gauge_damping=c.gauge_damping,
            layout=c.layout)

"""
    recovery_options(eos, ρ_min) -> (; proj, pol)

The two levels of EntropyEOS's recovery as every case of this package sets
them (amended 2026-10-24, EntropyEOS 2.0): the projection
`default_projection(eos, ρ_min)` — the valid range from `ρ_min` to the top
of the table's density box, the rapidity capped at `W = 100` — and the
atmosphere of `apply_policy` at rest at `ρ_min`, at the trigger
`D < 1.01 ρ_min`, with the electron fraction of the state it replaces, and
at the entropy `s_atm` stated here: the middle of the window at `ρ_min` and
the middle of the `Yₑ` range, which is 1.x's atmosphere for an analytic EOS
(whose window does not depend on `ρ` or `Yₑ`). EntropyEOS 2.0's own default
is the window's minimum ("Floors, the atmosphere and the magnetosphere" in
`CODE.md`). Splat it into [`MHDCase`](@ref).
"""
function recovery_options(eos::EntropyEOS.AbstractEOS, ρ_min::T) where {T}
    proj = EntropyEOS.default_projection(eos, ρ_min)
    lo, hi = EntropyEOS.yₑ_bounds(eos)
    sr = EntropyEOS.srange(eos, ρ_min, (T(lo) + T(hi)) / 2)
    pol = EntropyEOS.PolicyOptions{T}(; s_atm=(sr.s_min + sr.s_max) / 2)
    return (; proj, pol)
end

# --- initial data and references ----------------------------------------------------

# The three-point Gauss–Legendre rule on a cell of width `h` centered at 0:
# nodes `−h√(3/5)/2`, `0`, `h√(3/5)/2`, weights `5/18`, `8/18`, `5/18`.
@inline gauss3_node(h, q::Int) = q == 2 ? zero(h) : (q == 1 ? -one(h) : one(h)) * sqrt(oftype(h, 3) / 5) * h / 2

# The rule's average of three samples, written as the middle sample plus a
# correction in the differences (amended in step 7):
#
#     (5f₋ + 8f₀ + 5f₊)/18 = f₀ + 5((f₋ − f₀) + (f₊ − f₀))/18,
#
# so that three equal samples average to themselves bit for bit. A
# tensor-product rule with the weights multiplied out (`Σ w_q f_q`) rounds a
# constant to a neighbouring float, and a run that is translation-invariant
# along `y` did not start from the 1D run's data (2.7e−15 apart after seven
# steps, measured in step 5). Applied one dimension at a time, the average
# along a direction the solution does not vary in is the identity, and is
# symmetric under reflection (`f₋ ↔ f₊`).
@inline gauss3_average(f₋, f₀, f₊) =
    ntuple(v -> @inbounds(f₀[v] + 5 * ((f₋[v] - f₀[v]) + (f₊[v] - f₀[v])) / 18), Val(length(f₀)))

# The conserved state of the case at the point `x` and time `t`.
@inline function case_cons(fields, eos, provider, x::SVector{3,T}, t::T) where {T}
    m = point_metric(provider, t, x)
    ρ, v, s, Yₑ, E, B = fields(x, t)
    prim = primitive_state(eos, m, ρ, v, s, Yₑ)
    return prim2con(eos, m, prim, E, B)
end

# The Gauss average over the directions `e ≤ E` of the cell centred at `x`,
# one direction at a time, innermost `e = 1`: three averages over the
# directions below `E` at the nodes along `E`, then their average.
@inline cell_average(fields, eos, provider, x::SVector{3}, t, h, ::Val{0}) =
    case_cons(fields, eos, provider, x, t)
@inline function cell_average(fields, eos, provider, x::SVector{3,T}, t, h,
                              ::Val{E}) where {T,E}
    node(q) = x + SVector(ntuple(e -> e == E ? gauss3_node(h, q) : zero(T), Val(3)))
    f₋ = cell_average(fields, eos, provider, node(1), t, h, Val(E - 1))
    f₀ = cell_average(fields, eos, provider, x, t, h, Val(E - 1))
    f₊ = cell_average(fields, eos, provider, node(3), t, h, Val(E - 1))
    return gauss3_average(f₋, f₀, f₊)
end

@inline gauss3_weight(::Type{T}, q::Int) where {T} = q == 2 ? T(8 // 18) : T(5 // 18)

"""
    case_cell_average(geom, patches, o, h, n, b, fields, eos, provider, t) -> NTuple{10}

The case's conserved state averaged over the cell `n` of block `b`: the three-point
Gauss rule along each dimension around the cell's centre ([`cell_average`](@ref)) on a
brick and an affine patch; on a non-affine patch (step 24) the `3ᴰ`-point tensor rule
over the mapped cell, each node at its mapped position and weighted by `|𝒥|` there,
`Σ w 𝒥 U / Σ w 𝒥`, written as the centre's value plus the weighted differences so that
a uniform state is its own average bit for bit ("The scheme on a mapped patch" in
`CODE.md`, positions).
"""
@inline function case_cell_average(geom, patches, o, h::T, n::NTuple{D,Int}, b, fields,
                                   eos, provider, t) where {T,D}
    xc = point_position(geom, patches, o, h, n, Val(cell_staggers(Val(D))), b)
    brick_block(geom, patches, b) &&
        return cell_average(fields, eos, provider, xc, t, h, Val(D))
    p = block_patch(patches, b)
    ζc = point_x(o, h, n, Val(cell_staggers(Val(D))))
    f₀ = case_cons(fields, eos, provider, xc, t)
    acc = ntuple(_ -> zero(T), Val(NU))
    W = zero(T)
    for k in 0:(3^D - 1)
        qs = ntuple(e -> (k ÷ 3^(e - 1)) % 3 + 1, Val(D))
        w = prod(ntuple(e -> gauss3_weight(T, qs[e]), Val(D)))
        ζ = ζc + SVector(ntuple(e -> e ≤ D ? gauss3_node(h, qs[e]) : zero(T), Val(3)))
        wJ = w * abs(det3(chart_J(geom, p, ζ, Val(D))))
        f = case_cons(fields, eos, provider, chart_position(geom, p, ζ, Val(D)), t)
        W += wJ
        acc = weighted_difference(acc, wJ, f, f₀)
    end
    return weighted_mean(f₀, acc, W)
end

# Functions rather than closures: `acc` and `W` are assigned in the loop, and a closure
# over them would box them (an allocation in a kernel, and no kernel on a device).
@inline weighted_difference(acc::NTuple{N}, w, f, f₀) where {N} =
    ntuple(v -> @inbounds(acc[v] + w * (f[v] - f₀[v])), Val(N))
@inline weighted_mean(f₀::NTuple{N}, acc, W) where {N} =
    ntuple(v -> @inbounds(f₀[v] + acc[v] / W), Val(N))

@kernel function cell_average_kernel!(uU, fields, eos, provider, t, @Const(origins),
                                      @Const(spacings), geom, patches, ::Val{D}) where {D}
    I = @index(Global, NTuple)                       # local, owned
    b = I[D + 1]
    n = ntuple(e -> I[e], Val(D))
    h = @inbounds spacings[b]
    acc = case_cell_average(geom, patches, @inbounds(origins[b]), h, n, b, fields, eos,
                            provider, oftype(h, t))
    @inbounds for v in 1:NU
        uU[n..., v, b] = acc[v]
    end
end

@kernel function potential_kernel!(uA, potential, t, @Const(origins), @Const(spacings),
                                   geom, patches, ::Val{D}, ::Val{C},
                                   ::Val{j}) where {D,C,j}
    I = @index(Global, NTuple)                       # local, owned
    b = I[D + 1]
    n = ntuple(e -> I[e], Val(D))
    h = @inbounds spacings[b]
    @inbounds uA[n..., 1, b] = case_potential(potential, oftype(h, t), geom, patches,
                                              @inbounds(origins[b]), h, n, b, Val(C), Val(j))
end

# The case's `A_j` (`j ≤ 3`) or `Φ̃` (`j = 4`) at the point `n` of staggers `C`: the
# Cartesian component at the point on a brick and an affine patch. On a non-affine patch
# (step 25) `A_j` is the circulation per logical length along the edge, the potential at
# the midpoint of the straight edge between the mapped vertices contracted with its chord,
# `ℓ_j · A((x_v + x_{v+e_j})/2)`, which a linear `A` (a uniform field's) gives exactly, by
# Stokes' theorem on the faces ("The scheme on a mapped patch" in `CODE.md`, positions);
# along a missing direction the chord is `e_j` and the midpoint the vertex.
@inline function case_potential(potential, t, geom, patches, o, h, n::NTuple{D,Int}, b,
                                vC::Val, ::Val{j}) where {D,j}
    if j > D || brick_block(geom, patches, b)
        x = point_position(geom, patches, o, h, n, vC, b)
        A, Φ̃ = potential(x, t)
        return j ≤ 3 ? A[j] : Φ̃
    end
    p = block_patch(patches, b)
    x0 = mapped_vertex(geom, p, o, h, n)
    x1 = mapped_vertex(geom, p, o, h, shift(n, j, 1))
    A, _ = potential((x0 + x1) / 2, t)
    return sum(((x1 - x0) / h) .* A)
end

"""
    case_state!(u, p::MHDProblem, case::MHDCase, t) -> u

The case's solution at time `t` written into the state vector `u` over
`p.sets`: the exact cell averages of the conserved matter variables (Gauss,
three points per dimension), and the exact point values of `A_j` at the edges
and of `Φ̃` at the vertices, unified ([`unify_state!`](@ref)): a coarse edge on a
coarse-fine face takes the mean of its fine edges' values, as every stored state
holds it.
"""
function case_state!(u, p::MHDProblem{T,D}, case::MHDCase, t) where {T,D}
    sets = p.sets
    case = case_on(get_backend(sets[SEG_U].work), case)
    map_blocks!(cell_average_kernel!, sets[SEG_U], statearray(u, sets, SEG_U), case.fields,
                case.eos, case.provider, T(t), p.origins, p.spacings, p.geometry, p.patches,
                Val(D))
    case_potentials!(u, p, case, t)
    p.neutrinos === nothing || fill!(statearray(u, sets, SEG_NU), 0)   # no neutrinos yet
    # Every state is unified ("Every state is unified" in `CODE.md`): a coarse edge on a
    # coarse-fine face is the mean of its fine edges, not the potential at its own
    # point, and across a periodic wrap a point's copies sit at different positions.
    unify_state!(u, p)
    return u
end

# The case's `A_j` and `Φ̃` at `t` in the potentials' segments of `u`, not unified; `case`
# where the kernels read it ([`case_on`](@ref)).
function case_potentials!(u, p::MHDProblem{T,D}, case::MHDCase, t) where {T,D}
    sets = p.sets
    for j in 1:3
        i = SEG_A + j - 1
        map_blocks!(potential_kernel!, sets[i], statearray(u, sets, i), case.potential, T(t),
                    p.origins, p.spacings, p.geometry, p.patches, Val(D),
                    Val(staggers(sets[i])), Val(j))
    end
    map_blocks!(potential_kernel!, sets[SEG_Φ], statearray(u, sets, SEG_Φ), case.potential,
                T(t), p.origins, p.spacings, p.geometry, p.patches, Val(D),
                Val(staggers(sets[SEG_Φ])), Val(4))
    return u
end

"""
    exact_state(p::MHDProblem, case::MHDCase, t) -> u

A fresh state vector holding the case's solution at time `t`
([`case_state!`](@ref)): the initial data at `t = 0`, and the reference of an
exact solution at any `t`.
"""
exact_state(p::MHDProblem, case::MHDCase, t) = initial_state!(statevector(p.sets), p, case, t)

"""
    initial_state!(u, p::MHDProblem, case::MHDCase, t) -> u

The case's solution at `t` written into `u` ([`case_state!`](@ref)): the
verb a script that owns the time loop calls for its initial data ("Two
scripts" in `CODE.md`; added in step 10). Public, not exported.
"""
initial_state!(u, p::MHDProblem, case::MHDCase, t) = case_state!(u, p, case, t)

# --- Dirichlet boundaries ----------------------------------------------------------------

"""
    DirichletBoundary{R}(fields, potential, eos, provider; absolute = false)

The case's own solution as the boundary of one evolved set (step 6;
"Boundaries" in `CODE.md`), at the time of each fill. `R` names the set:
`:U`, or `1`, `2`, `3` (`A_R`) or `4` (`Φ̃`). [`boundary_at`](@ref) turns it
into the hook TreeAMR's `fill_ghosts!` takes.

- **The matter**, `R = :U`: every ghost cell facing outside the domain holds
  the conserved state of `fields` at its center, through
  `CellBoundary(AllVariables(…))`, which runs as a kernel on every backend.
  Ghosts of `U` hold cell averages; the point value is the average where the
  solution is uniform (a shock tube's far states) and differs by `O(h²)` of
  the second derivative where it is smooth (the current sheet's tails).
  Only TreeAMR's own fills of `U` use it — `regrid!`'s before its transfer
  and the initial adaptation's; the scheme's ghost fill is the primitives',
  whose hook [`primitive_boundary`](@ref) derives from this one (amended
  2026-10-23).
- **The potentials**, `R = 1 … 4`: Dirichlet in the *field*, not in the
  potential (proposed in step 6). Each ghost point holds the nearest evolved
  point's value plus the case's difference between the two points,
  `A(x_g) = A(x_r) + [A_case(x_g, t) − A_case(x_r, t)]`, so that the curl —
  `𝔅` on the boundary faces and in the ghosts — is the case's, while the
  potential's level, which no physical quantity reads, is the evolved one's.
  A Dirichlet `A` itself is wrong at the first implicit stage of a tableau
  whose two abscissae differ: a uniform state's `A` grows as `−tE`, and the
  stage's own `A` is the explicit combination, at `tⁿ + c̃Δt`, while
  `solve_imp!` is told `tⁿ + cΔt` (SSP3(4,3,3)'s first stage has `c̃ = 0`,
  `c = 0.24`). Measured in step 6: a uniform flow at `vˣ = 0.999` through
  the box lost a fifth of its density in the last cell within 0.05 of a
  crossing that way. The difference is the field's, so it does not depend on
  `t` where the field does not. *(Amended in step 8:)* this is TreeAMR's
  relative hook, `CellBoundary(Relative(f))` with `f` the case's potential
  (AMR-7, landed in TreeAMR 0.2.2): a kernel on every backend, which takes
  `x_r` across a block face from the block's own (filled) ghost and runs each
  region after the stage that fills what it reads, so one fill applies the
  complete condition. A potential's wall planes at an outer face are own
  points (TreeAMR 0.3, closed blocks), which the hook prescribes too
  (`wall = :prescribed`), from the point one plane in. Until step
  8 this was TreeAMR's region form, CPU-only, with this package's own
  `low_walls!` and `outer_points!` kernels around it.
- **The potentials of a case whose potential does not depend on `t`**,
  `absolute = true` (decided by Erik 2026-11-03, "option 1"; the case's
  `static_potential`): the case's `A_j` and `Φ̃` themselves at every ghost
  and on every prescribed wall, `CellBoundary(AllVariables(…); wall =
  :prescribed)`, which writes the wall planes too. The relative rule copies
  the evolved potential's offset from `x_r` to `x_g` unchanged along the
  normal; a gauge drift `∇χ` of the evolved `A` (truncation order, and a
  static `χ` the damped Lorenz gauge does not damp) is then no longer a
  gradient across the face, its curl puts spurious `𝔅` into the ghost and
  wall faces, and the loop boundary → `𝔅` → `E` → `A` → `χ` grows (measured
  in step 9 on the Kerr-Schild cases: `e^{0.11 t/M}` at `h = M/4`; "Boundaries"
  in `CODE.md`). The absolute hook pins the gauge at the boundary. It is
  valid **only** where `A_case` does not depend on `t`: under IMEX the
  stage's `A` is at `tⁿ + c̃Δt` while `solve_imp!` is told `tⁿ + cΔt`, and a
  potential that moves with `t` would be filled at the wrong time (above).
  Ignored for `R = :U` and `:W`.

As in TreeHydro, a Dirichlet boundary is exact only until a wave arrives; a
case's `t_end` is chosen before that.
"""
struct DirichletBoundary{R,FL,PT,EOS,MET}
    fields::FL
    potential::PT
    eos::EOS
    provider::MET
    absolute::Bool
end
DirichletBoundary{R}(fields, potential, eos, provider; absolute::Bool=false) where {R} =
    DirichletBoundary{R,typeof(fields),typeof(potential),typeof(eos),typeof(provider)}(
        fields, potential, eos, provider, absolute)

# The time-`t` callback of a `DirichletBoundary`, `isbits` whenever the hook
# is.
struct DirichletAt{H,T}
    hook::H
    t::T
end

@inline point3(x::NTuple{D,T}) where {D,T} = SVector(ntuple(e -> e ≤ D ? x[e] : zero(T), Val(3)))

# The matter: `g(x, δ) -> vals`, `x` the ghost cell's center.
@inline function (d::DirichletAt{<:DirichletBoundary{:U}})(x::NTuple{D,T}, δ) where {D,T}
    h = d.hook
    return case_cons(h.fields, h.eos, h.provider, point3(x), T(d.t))
end

# The case's potential `R` at the point `x`.
@inline function case_potential(h::DirichletBoundary{R}, x::NTuple{D,T}, t) where {R,D,T}
    A, Φ̃ = h.potential(point3(x), T(t))
    return R ≤ 3 ? A[R] : Φ̃
end

# The primitives of the matter's ghost fill (step 8): `g(x, δ) -> vals`, the
# case's `ρ★, s, Yₑ, uⁱ = W vⁱ, Eⁱ` at the ghost cell's center (`W`'s slots).
@inline function (d::DirichletAt{<:DirichletBoundary{:W}})(x::NTuple{D,T}, δ) where {D,T}
    h = d.hook
    return case_prims(h.fields, h.provider, point3(x), T(d.t))
end

# On a layout with a kinked glue (step 28) `W` has six slots more, the case's `𝔅ⁱ = √γ Bⁱ`
# and `A_i` at the ghost: what the pass beyond a kinked glue reads ([`kinked_ghosts!`](@ref)).
@inline function (d::DirichletAt{<:DirichletBoundary{:WK}})(x::NTuple{D,T}, δ) where {D,T}
    h = d.hook
    xs, t = point3(x), T(d.t)
    m = point_metric(h.provider, t, xs)
    B = SVector{3,T}(last(h.fields(xs, t)))
    A = SVector{3,T}(first(h.potential(xs, t)))
    𝔅 = w_pair(m.sqrtγ * B)
    return (case_prims(h.fields, h.provider, xs, t)..., 𝔅[1], 𝔅[2], 𝔅[3], A[1], A[2],
            A[3])
end

@inline function case_prims(fields, provider, x::SVector{3,T}, t::T) where {T}
    m = point_metric(provider, t, x)
    ρ, v, s, Yₑ, E, B = fields(x, t)
    v3, E3 = SVector{3,T}(v), SVector{3,T}(E)
    W = inv(sqrt(one(T) - dot_up(m, v3, v3)))
    u = W * v3
    return W_store(T(ρ), T(s), T(Yₑ), u, E3)
end

"""
    primitive_boundary(hook) -> DirichletBoundary{:W}

The boundary hook of the primitive set `W` that goes with the matter's hook
`hook` ([`MHDProblem`](@ref)'s `boundary[1]`): for the case's Dirichlet data
([`DirichletBoundary`](@ref)`{:U}`) the same case's primitives at each ghost
cell's center (added in step 8). Any other matter hook has no primitive
counterpart this package can derive; pass `boundary_W` to `MHDProblem`.
"""
function primitive_boundary(hook::DirichletBoundary{:U}; kinked::Bool=false,
                            potential=nothing)
    kinked || return DirichletBoundary{:W}(hook.fields, hook.potential, hook.eos,
                                           hook.provider; absolute=hook.absolute)
    potential === nothing && throw(ArgumentError(
        "on a layout with a kinked glue `W`'s hook fills its slots of `A_i` from the case's " *
        "potential, and the potentials' hooks carry none (CODE.md, \"Across a glue\")"))
    return DirichletBoundary{:WK}(hook.fields, potential, hook.eos, hook.provider;
                                  absolute=hook.absolute)
end
primitive_boundary(hook; kinked::Bool=false, potential=nothing) = throw(ArgumentError(
    "the matter's boundary hook $(typeof(hook)) has no primitive counterpart: since step 8 " *
    "the matter's ghost fill prolongates the primitives (CODE.md, \"Refinement\"), so a " *
    "non-periodic problem needs a hook for the primitive set `W` too — pass `boundary_W`."))

# A potential: `f(x) -> value`, the case's potential `R` at the point `x`, which
# TreeAMR's relative hook turns into `f(x_g) + (u(x_r) − f(x_r))` (AMR-7).
@inline (d::DirichletAt{<:DirichletBoundary})(x::NTuple{D,T}) where {D,T} =
    case_potential(d.hook, x, d.t)

# A static potential, absolute: `g(x, δ) -> (value,)`, the case's potential at
# the ghost or wall point itself (decided by Erik 2026-11-03).
struct AbsolutePotentialAt{H}
    at::H
end
@inline (a::AbsolutePotentialAt)(x::NTuple{D,T}, δ) where {D,T} = (a.at(x),)

# A kernel's adaptor makes a device-resident table `isbits` only through a rule for every
# struct around it: the hooks carry the EOS and the stars' tables ([`case_on`](@ref) uploads
# them; these unwrap them at the launch). Without them a tabulated case's boundary kernel is
# refused on a device.
Adapt.adapt_structure(to, h::DirichletBoundary{R}) where {R} =
    DirichletBoundary{R}(Adapt.adapt(to, h.fields), Adapt.adapt(to, h.potential),
                         Adapt.adapt(to, h.eos), Adapt.adapt(to, h.provider);
                         absolute=h.absolute)
Adapt.@adapt_structure DirichletAt
Adapt.@adapt_structure AbsolutePotentialAt

boundary_at(hook::DirichletBoundary{:U}, t) = CellBoundary(AllVariables(DirichletAt(hook, t)))
boundary_at(hook::DirichletBoundary{:W}, t) = CellBoundary(AllVariables(DirichletAt(hook, t)))
boundary_at(hook::DirichletBoundary{:WK}, t) = CellBoundary(AllVariables(DirichletAt(hook, t)))
# A potential's wall plane at an outer face is an own point of its blocks
# (TreeAMR 0.3, closed blocks); `wall = :prescribed` has every fill write it
# from the hook too, a Dirichlet condition, as AMR-8's symmetric walls did.
boundary_at(hook::DirichletBoundary, t) =
    hook.absolute ?
    CellBoundary(AllVariables(AbsolutePotentialAt(DirichletAt(hook, t))); wall=:prescribed) :
    CellBoundary(Relative(DirichletAt(hook, t)); wall=:prescribed)

# The prescribed walls' `du`, the hook's rate ([`wall_rates!`](@ref)): the case's
# potential at `t ∓ δ`, relative or absolute as the hook is.
wall_rate!(dui, p, s, hook::DirichletBoundary, t, δ) =
    launch_wall_rate!(dui, p, s, DirichletAt(hook, t - δ), DirichletAt(hook, t + δ), δ,
                      hook.absolute)

"""
    MappedBoundary(hook, layout)

A boundary hook on a forest of patches (step 24, "The scheme on a mapped patch" in
`CODE.md`, positions): the [`DirichletBoundary`](@ref) `hook` handed the physical
position `chart_map(layout, ξ, p)` of TreeAMR's logical position `ξ` on the ghost's
patch `p`, through TreeAMR's `WithPatch`. [`case_boundary`](@ref) wraps every hook of a
case on a layout so. The matter's, the primitives' and an absolute potential's take the
patch; TreeAMR's relative hook does not, and a relative potential's hook on a
layout is refused, waiting for AMR-21. Since rung P2 (step 26) they run at a layout's
outer faces, the annulus's circles: a ghost beyond a curved face, below `r₀` or above
`r₁`, is the case's at the point the patch's own map names there, and the potentials'
walls are prescribed there as on a brick, their rates ([`wall_rates!`](@ref)) at the
walls' physical positions through the geometry provider.

A potential's `A_j` on a non-affine patch is the circulation along the edge's chord
(`case_potential`), and its hook writes the same at a ghost or wall edge: the edge's
vertices are its logical midpoint `± h/2` along `j`, and `h`, the logical spacing of the
patch's leaves (one level a patch, [`check_geometry`](@ref)), is handed to the hook by
the problem built on the forest, `spacings` ([`patch_spacings`](@ref); step 29, where
the magnetized star's dipole at the ball's sphere showed the Cartesian component the
hook had written there until then). On an affine patch the chord is the axis and the
circulation the Cartesian component, the brick's.
"""
struct MappedBoundary{H,L,S}
    hook::H
    layout::L
    spacings::S                  # `nothing`, or `(s₀, h)`: `h` per patch (patch_spacings)
end
MappedBoundary(hook, layout) = MappedBoundary(hook, layout, nothing)

"""
    patch_spacings(g, forest, T) -> (s₀, h) or nothing

What a potential's hook on a layout needs to write an edge's circulation
([`MappedBoundary`](@ref)): the layout's scale `s₀` and, per patch, the logical spacing of
its leaves where the patch is not affine (zero where it is, or holds none), from the
replicated forest. `nothing` on a brick.
"""
patch_spacings(::Cartesian, forest, ::Type{T}) where {T} = nothing
function patch_spacings(g::Mapped, forest::Forest{D}, ::Type{T}) where {D,T}
    np = length(TreeMultiPatch.layout_patches(g.layout))
    h = zeros(T, np)
    for k in forest.leaves
        q = patch(forest, k)
        TreeMultiPatch.affine_patch(g.layout, q) || (h[q] = spacing(T, forest, k))
    end
    return (T(g.s₀), ntuple(q -> h[q], np))
end

# A hook with the spacings of the forest it fills (`MHDProblem` sets them); any other hook
# is itself.
with_spacings(m::MappedBoundary, s) = MappedBoundary(m.hook, m.layout, s)
with_spacings(hook, s) = hook

# A position callback of logical `ξ` on patch `p`: `f` at the mapped point.
struct MappedAt{F,L}
    f::F
    layout::L
end
@inline function (m::MappedAt)(ξ::NTuple{D,T}, p, δ) where {D,T}
    x = TreeAMR.chart_map(m.layout, ξ, p)
    return m.f(ntuple(e -> T(x[e]), Val(D)), δ)
end

# A potential's hook on a layout: `A_j` (`j ≤ D`) on a non-affine patch the circulation per
# logical length along the edge through the logical point `ξ` of patch `p`, as
# `case_potential` writes it in the interior — the case's potential at the midpoint of the
# straight edge between the mapped vertices `ξ ∓ (h/2) e_j`, contracted with the chord over
# `s₀ h`; anywhere else (`Φ̃`, `A_z` in 2D, an affine patch) the case's value at the mapped
# point, the Cartesian component (`AbsolutePotentialAt`'s).
struct MappedPotentialAt{F,L,S}
    f::F                         # DirichletAt of a potential's DirichletBoundary
    layout::L
    spacings::S                  # (s₀, h per patch)
end
@inline function (m::MappedPotentialAt{<:DirichletAt{<:DirichletBoundary{R}}})(
        ξ::NTuple{D,T}, p, δ) where {R,D,T}
    hook, t = m.f.hook, T(m.f.t)
    if R > D || TreeMultiPatch.affine_patch(m.layout, p)
        x = TreeAMR.chart_map(m.layout, ξ, p)
        return (case_potential(hook, ntuple(e -> T(x[e]), Val(D)), t),)
    end
    s₀, hs = m.spacings
    h = T(hs[p])
    x0 = TreeAMR.chart_map(m.layout, ntuple(e -> e == R ? ξ[e] - h / 2 : ξ[e], Val(D)), p)
    x1 = TreeAMR.chart_map(m.layout, ntuple(e -> e == R ? ξ[e] + h / 2 : ξ[e], Val(D)), p)
    A, _ = hook.potential(point3(ntuple(e -> (T(x0[e]) + T(x1[e])) / 2, Val(D))), t)
    hζ = T(s₀) * h
    return (sum(ntuple(e -> (T(x1[e]) - T(x0[e])) / hζ * A[e], Val(D))),)
end

Adapt.adapt_structure(to, m::MappedBoundary) =
    MappedBoundary(Adapt.adapt(to, m.hook), m.layout, m.spacings)
Adapt.@adapt_structure MappedAt
Adapt.@adapt_structure MappedPotentialAt

boundary_at(m::MappedBoundary{<:DirichletBoundary{:U}}, t) =
    CellBoundary(WithPatch(AllVariables(MappedAt(DirichletAt(m.hook, t), m.layout))))
boundary_at(m::MappedBoundary{<:DirichletBoundary{:W}}, t) =
    CellBoundary(WithPatch(AllVariables(MappedAt(DirichletAt(m.hook, t), m.layout))))
boundary_at(m::MappedBoundary{<:DirichletBoundary{:WK}}, t) =
    CellBoundary(WithPatch(AllVariables(MappedAt(DirichletAt(m.hook, t), m.layout))))
function boundary_at(m::MappedBoundary{<:DirichletBoundary}, t)
    m.hook.absolute || throw(ArgumentError(
        "a potential's relative hook on a forest of patches needs the ghost's patch to " *
        "map its position, and TreeAMR's relative form takes a position alone (waiting: " *
        "AMR-21); a static potential's absolute hook takes it (CODE.md, \"Requests " *
        "still waiting\")"))
    m.spacings === nothing && chart_member(m) && throw(ArgumentError(
        "a potential's hook on a forest of patches writes an edge's circulation, which " *
        "needs the logical spacing of each patch's leaves: build the problem on the forest " *
        "(`MHDProblem`), which hands it to the hook (`patch_spacings`)"))
    return CellBoundary(WithPatch(AllVariables(MappedPotentialAt(DirichletAt(m.hook, t),
                                                                m.layout, m.spacings)));
                        wall=:prescribed)
end

# Whether a potential's hook is a chart member's, `A_j` with `j ≤ D`, whose edges are
# circulations on a non-affine patch; `Φ̃` and `A_z` in 2D are Cartesian.
chart_member(::MappedBoundary{<:DirichletBoundary{R},
                             <:TreeMultiPatch.PatchLayout{D}}) where {R,D} =
    R isa Integer && R ≤ D

primitive_boundary(m::MappedBoundary; kinked::Bool=false, potential=nothing) =
    MappedBoundary(primitive_boundary(m.hook; kinked, potential), m.layout, m.spacings)

# The case's potential a potential's hook carries, which `W`'s hook on a layout with a
# kinked glue reads (step 28).
hook_potential(h::DirichletBoundary) = h.potential
hook_potential(m::MappedBoundary) = hook_potential(m.hook)
hook_potential(_) = nothing

# The walls' positions are the kernel's own, physical through the geometry provider.
wall_rate!(dui, p, s, m::MappedBoundary, t, δ) = wall_rate!(dui, p, s, m.hook, t, δ)

"""
    case_boundary(case::MHDCase) -> NTuple{5,DirichletBoundary} or nothing

`nothing` for a case periodic in every dimension, and otherwise one
[`DirichletBoundary`](@ref) per evolved set, in the order `(U, A₁, A₂, A₃,
Φ̃)` that [`MHDProblem`](@ref)'s `boundary` takes: the case's solution as the
boundary of every set, through each set's own hook (AMR-2). For hooks that run on a device
`case` is the one there ([`case_on`](@ref)). Each hook holds only what it reads — the
matter's the fields, the EOS and the provider, a potential's the potential — since a hook
is a kernel argument, whose size a device limits. The potentials'
hooks are absolute where the case declares its potential static
(`static_potential`, decided by Erik 2026-11-03), and relative otherwise.
"""
function case_boundary(case::MHDCase; static_potential::Bool=case.static_potential)
    all(case.periodic) && return nothing
    # Each hook carries only what it reads: the matter's the fields, the EOS and the
    # provider (and so the primitives' hook made from it), a potential's the potential. A
    # hook is a kernel argument, whose size a device limits (`case_on`).
    matter = DirichletBoundary{:U}(case.fields, nothing, case.eos, case.provider;
                                   absolute=static_potential)
    mk(R) = DirichletBoundary{R}(nothing, case.potential, nothing, nothing;
                                 absolute=static_potential)
    hooks = (matter, mk(1), mk(2), mk(3), mk(4))
    # On a layout each hook maps TreeAMR's logical position through the atlas (step 24).
    case.layout === nothing && return hooks
    return map(h -> MappedBoundary(h, case.layout), hooks)
end

"""
    l1_errors(p::MHDProblem, u, uref) -> (U = NTuple{10}, A = NTuple{3}, Φ = scalar)

The volume-weighted L1 norm of `u − uref`, per variable of every evolved
set, each normalized by the domain volume: the mean absolute error of each
of the ten cell variables, of each `A_j` and of `Φ̃`. Each point counts
once, at its primary copy. Both states are read as they are: every state is
unified ("Every state is unified" in `CODE.md`), so no copy is stale. *(Until
2026-12-01 it unified a copy of `u` first.)*
"""
function l1_errors(p::MHDProblem{T,D}, u, uref) where {T,D}
    diff = u .- uref
    forest = p.sets[SEG_U].forest
    vol = domain_volume(p.geometry, p, forest)
    # Each point's difference weighted by its volume: a cell's `V` (step 24), a point of a
    # potential `|𝒥|` there (step 25); 1 on a brick and an affine patch.
    seg(i) = point_weighted(p, p.sets[i], stateview(diff, p.sets, i))
    l1(i, v) = mesh_mapreduce(abs, +, zero(T), p.sets[i], seg(i);
                              vars=v,
                              weight=key -> geometry_spacing(p.geometry, T, forest, key)^D,
                              primaries=true) / T(vol)
    return (; U=ntuple(v -> l1(SEG_U, v), Val(NU)), A=ntuple(j -> l1(SEG_A + j - 1, 1), 3),
            Φ=l1(SEG_Φ, 1))
end

# The domain's volume: the brick's extents, or on a layout's forest the sum of its
# owned cells' `V hᴰ` (step 23; `V` from step 24, 1 on an affine patch).
domain_volume(::Cartesian, p::MHDProblem{T,D}, forest) where {T,D} =
    prod(e -> forest.extents[e][2] - forest.extents[e][1], 1:D)
function domain_volume(g::Mapped, p::MHDProblem{T,D}, forest) where {T,D}
    U = p.sets[SEG_U]
    nonaffine_blocks(g, forest) ||
        return mesh_mapreduce(_ -> one(T), +, zero(T), U; vars=1,
                              weight=key -> geometry_spacing(g, T, forest, key)^D)
    w = statevector(U)
    fill!(w, one(T))
    return mesh_mapreduce(identity, +, zero(T), U, cell_weighted(g, p, U, w); vars=1,
                          weight=key -> geometry_spacing(g, T, forest, key)^D)
end

"""
    central_density(p::MHDProblem, u, t; metric = p.provider) -> ρ

The largest rest-mass density over the owned cells, from one recovery of `u`
at `t` in `metric` ([`update_primitives!`](@ref)): the central density of a
star, whose drift and oscillations rung 4 measures (step 10). A diagnostic,
called outside a step.
"""
function central_density(p::MHDProblem{T}, u, t; metric=p.provider) where {T}
    P = update_primitives!(p, u, T(t); metric)
    return mesh_mapreduce(identity, max, zero(T), P; vars=P_RHO)
end

"""
    profile_1d(p::MHDProblem{T,1}, u, t) -> NamedTuple

The state `u` of a one-dimensional run as host arrays ordered by `x`: the
cell centers `x`; the evolved cell variables `U` (`ncells × 10`); and,
from one recovery of `u` at `t` ([`update_primitives!`](@ref)), the
rest-mass density `ρ`, the gas pressure `p`, the velocity `v`, the fields
`E` and `B` (each `ncells × 3`, contravariant, `B` the cell average of the
curl of `A` plus `𝔅̄`), the comoving `b² = B²/W² + (B·v)²` and the policy
flags. What the shock-tube claims read (step 6).
"""
function profile_1d(p::MHDProblem{T,1}, u, t) where {T}
    P = hostcopy(update_primitives!(p, u, T(t)))
    U = p.sets[SEG_U]
    uU = Array(statearray(u, p.sets, SEG_U))
    N = U.forest.N
    G = P.G[1]
    nb = nblocks(U)
    # This rank's cells in block order, then every rank's in rank order
    # (`gather_cells`): the serial run's cells, whatever the rank count.
    rows = [(n, b) for b in 1:nb for n in 1:N]
    Pv(n, b, v) = P.work[n + G, v, b]
    col(f) = gather_cells(p, T[f(n, b) for (n, b) in rows])
    x = col((n, b) -> coordinates(T, U, b, (n + U.G[1],))[1])
    vec3(slot) = reduce(hcat, [col((n, b) -> Pv(n, b, slot + k - 1)) for k in 1:3])
    ρ = col((n, b) -> Pv(n, b, P_RHO))
    pr = col((n, b) -> Pv(n, b, P_PRESS))
    v, E, B = vec3(P_V), vec3(P_E), vec3(P_B)
    b2 = col() do n, b
        # Flat or not, the comoving field from the cell's own metric.
        m = aux_metric(ntuple(k -> Pv(n, b, k), Val(NP)))
        vv = SVector{3,T}(Pv(n, b, P_V), Pv(n, b, P_V + 1), Pv(n, b, P_V + 2))
        BB = SVector{3,T}(Pv(n, b, P_B), Pv(n, b, P_B + 1), Pv(n, b, P_B + 2))
        W² = inv(one(T) - dot_up(m, vv, vv))
        dot_up(m, BB, BB) / W² + dot_up(m, BB, vv)^2
    end
    flags = gather_cells(p, UInt32[unsafe_trunc(UInt32, Pv(n, b, P_FLAGS)) for (n, b) in rows])
    Um = reduce(hcat, [col((n, b) -> uU[n, k, b]) for k in 1:NU])
    order = sortperm(x)
    return (; x=x[order], U=Um[order, :], ρ=ρ[order], p=pr[order], v=v[order, :],
            E=E[order, :], B=B[order, :], b2=b2[order], flags=flags[order])
end

# --- the integrator and the run --------------------------------------------------------

"""
    mhd_integrator(p::MHDProblem, u, t0, t1, nsteps; tableau = IMEXSSP3433(),
                   alias_u0 = false, reuse = nothing,
                   partition = u isa Array ? :even : nothing)

An IMEXRungeKutta integrator for `nsteps` fixed steps from `t0` to `t1`:
[`mhd_rhs!`](@ref) as the explicit part, [`ohm_solve!`](@ref) as the stage
solve, and the reset as both the stage limiter ([`reset_atmosphere!`](@ref)) and
the step limiter ([`reset_step!`](@ref), which also accounts what it injects)
("The IMEX package" in `CODE.md`). The stage arithmetic is threaded evenly
over a CPU state (`partition = :even`) and broadcast on a device
(`partition = nothing`), which a CPU state may also ask for, to measure it
(step 14). The step count is asserted, as in TreeHydro.
"""
function mhd_integrator(p::MHDProblem{T}, u, t0, t1, nsteps::Integer;
                        tableau=IRK.IMEXSSP3433(), alias_u0::Bool=false,
                        reuse=nothing, partition=u isa Array ? :even : nothing) where {T}
    nsteps ≥ 1 || throw(ArgumentError("nsteps must be at least 1, got $nsteps."))
    t0, t1 = T(t0), T(t1)
    prob = IRK.IMEXProblem(mhd_rhs!, ohm_solve!, u, (t0, t1), p)
    integ = IRK.init(prob, tableau; dt=(t1 - t0) / nsteps,
                     stage_limiter=reset_atmosphere!, step_limiter=reset_step!,
                     partition=partition, alias_u0=alias_u0,
                     reuse=reuse)
    integ.nsteps == nsteps || throw(ErrorException(
        "IMEXRungeKutta derived $(integ.nsteps) steps from dt = (t1 − t0)/$nsteps; the " *
        "driver sized its step for $nsteps."))
    return integ
end

"""
    chunk_count(t_end, chunk)

`⌈t_end / chunk⌉`, except that a quotient within a few ulp of an integer `m`
gives `m`, so that a run meant to be a whole number of chunks (or of steps)
is not given one more by rounding. TreeHydro's, which is IMEXRungeKutta's
`step_count` rule.
"""
function chunk_count(t_end::T, chunk::T) where {T}
    r = t_end / chunk
    m = round(r)
    tol = 4 * (eps(r) + eps(t_end) / chunk)
    return m ≥ 1 && abs(r - m) ≤ tol ? roundint(m) : ceilint(r)
end

"""
    default_cfl(limiter) -> 2/5, or 1/5 for :mp5

The light-speed CFL factor [`evolve!`](@ref) uses unless told otherwise:
TreeHydro's 2/5 under SSP3(4,3,3)'s explicit SSPRK(3,3) part (proposed in step
5), and 1/5 for MP5, whose monotonicity-preserving bound holds for a forward
Euler step of CFL `≤ 1/(1 + α) = 1/5` at its `α = 4` (Suresh & Huynh 1997,
§2.4; proposed in step 7): at 2/5 it fires the reset on Balsara 3 and 4 and
grows Balsara 3's dense shell to `ρ ≈ 600` (measured in step 7).
"""
default_cfl(limiter) = limiter === :mp5 ? 1 // 5 : 2 // 5

"""
    evolve!([T], case::MHDCase, Val(D); N, t_end, chunk = t_end, cfl = default_cfl(limiter), limiter,
            riemann = :hlle, ξ = default_ξ(case), stage = nothing, tableau = IMEXSSP3433(), G = 3,
            backend = CPU(), after_step = nothing, roots = case.roots, ops_U, ops_A, ops_Φ, ops_W,
            fixup = true, refine = nothing, maxlevel = 0, refine_tol, coarsen_tol,
            buffer = 0, ε = 1//100, ε_g = 1//1000, maxpasses = 10,
            after_regrid = nothing, step_cache = true, two_phase = nothing,
            interior = case.interior, workgroupsize = nothing, comm = nothing,
            checkpoint = nothing, checkpoint_every = 1, restart = nothing,
            checkpoint_io = :node) -> NamedTuple

Run `case` from `t = 0` to `t_end` on a mesh of `roots` root blocks (the
case's own by default) of `N` cells per dimension, in chunks of length
`chunk`. Each chunk's `Δt` is `cfl / (D · max λ/h)` from the light cone at
the chunk's start on the finest level ([`max_light_rate`](@ref)), rounded down
to a whole number of steps, and each chunk tallies its implicit stages and
resets ([`ohm_tally`](@ref)).

Returns `(; p, u, t, nsteps, chunks, nregrids, passes, nblocks, totals0)`:
the problem, the final state vector over `p.sets`, the final time, the total
step count, per chunk `(t, nsteps, dt, tally, nblocks)`, the number of
regrids that moved the mesh, the initial adaptation's passes (0 without
one), the final block count (the forest's leaves, `nleaves`, whatever the
rank count), and the [`conserved_totals`](@ref) of the
initial state on the initial mesh (which a regridded run's own initial
data on its final mesh does not reproduce to rounding).

**Running distributed** ("Running distributed" in `CODE.md`): `comm` is the
communicator the forest is built over — an `MPI.Comm` after the caller's
`using MPI; MPI.Init()`, or `nothing` for a serial run — and the call is
then collective, with the same arguments on every rank; the result is the
serial run's, bit for bit but for its sums, which agree to rounding.
`checkpoint` is a path the run writes ([`save_run`](@ref)) after every
`checkpoint_every`-th chunk and after the last, at the chunk boundary
before the next chunk's regrid, with `checkpoint_io` TreeAMR's I/O
groups; `restart` is a path it continues from ([`load_run`](@ref)), at any
rank count, refusing a checkpoint whose recipe differs (every parameter
that decides the numbers; `t_end` may change). The restarted run is the
uninterrupted one bit for bit, its `totals0` to rounding where the
checkpoint was written at another rank count.

`after_step(p, u, t)`, if given, is called after every step with the
problem, the state and its time — a monitor, such as the `∇·𝔅` check of
rung 2a ([`max_div_B`](@ref); added in step 7); it must not change `u`.
It runs outside the step, with the step cache off, so a monitor that calls
[`update_primitives!`](@ref) or [`mhd_rhs!`](@ref) does not change the run —
except with `neutrinos`, whose next implicit stage reads `P` as the last stage
left it: there a monitor reads `P` and does not refresh it
([`neutrino_luminosity`](@ref) does so).

The steps run with the **step cache** ([`with_step_cache`](@ref); added
2026-10-24, decided by Erik 2026-10-23): inside a step every recovery is
seeded from the cell's latest one in the step, and one whose input is that
one's bit for bit is reused; the cache is invalidated at the end of every
step and whenever stepping starts or stops, so a step is a pure function of
`uⁿ`, `t` and `Δt`. `step_cache = false` runs every recovery from the state,
as before (the negative control; "The step cache" in `CODE.md`).
`two_phase = true` recovers in the three passes of the two-phase recovery
rather than fused ([`MHDProblem`](@ref); added 2026-10-30): the same run bit
for bit. The default, `nothing`, is fused on the CPU (decided by Erik
2026-11-02) and split on a device (decided by Erik 2026-11-20).
`after_regrid(p, u, t)` likewise after every regrid that moved the mesh and
once after the initial adaptation (added in step 8). `interior` is the
case's black-hole interior ([`HoleInterior`](@ref)) unless given — another
radius or role, or `nothing` to evolve the inside too, for a measurement
(added in step 9). `workgroupsize` is the kernels' workgroup on a device
([`MHDProblem`](@ref); added in step 14).

`limiter` has no default (see [`MHDProblem`](@ref)); `cfl = 2/5` is
TreeHydro's, under the explicit part of SSP3(4,3,3) — the SSPRK(3,3)
tableau, whose SSP coefficient is 1 (proposed in step 5) — and 1/5 under
MP5 ([`default_cfl`](@ref), step 7).

**The mesh** *(added in step 8; "Refinement" in `CODE.md`)*:

- `refine(forest)`, if given, refines the root mesh before anything is
  built — a static mesh, fixed for the run (`maxlevel = 0`), such as the two
  levels of the coarse-fine tests. It must leave the forest balanced.
- `maxlevel > 0` adapts the mesh: [`adapt_to_initial_data!`](@ref) over every
  field set on the case's own data (AMR-3), then a regrid at the start of
  every chunk after the first ([`regrid_state!`](@ref)), both with
  [`mhd_flags`](@ref) — Löhner on `ρ`, `|B|`, `|E|` — whose `refine_tol` and
  `coarsen_tol` have no default; `buffer` is the margin in cells `regrid!`
  dilates the firing cells by, the case's (feature speed × `chunk`), and
  `ε`, `ε_g` the indicator's floors.
- On a layout (`case.layout`; step 29, rung P5) `refine` refines the layout's forest, its
  affine patches only ([`tov_boxes!`](@ref) takes the layout), a checkpoint holds the
  forest of patches and the layout in its recipe, and a restart builds its sets on the
  case's layout; `maxlevel > 0` adapts the affine patches only, the initial adaptation
  taking `A`'s chart group (AMR-23, TreeAMR 0.3.12; [`adapt_case_layout!`](@ref);
  "Refinement on a ball" in `CODE.md`).
- `ops_U`, `ops_A`, `ops_Φ` are the operators of the matter, of `A_j` and of
  `Φ̃`, and `ops_W` those of the primitives' ghost fill ([`MHDProblem`](@ref)),
  `fixup = false` skips the fluxes' and the EMFs' `unify!` (the
  negative control); `du`'s is not skipped ("Every state is unified" in `CODE.md`).
"""
function evolve!(::Type{T}, case::MHDCase{T,D}, ::Val{D}; N::Integer, t_end, chunk=t_end,
                 cfl=nothing, limiter=nothing, riemann::Symbol=:hlle, ξ=nothing,
                 stage=nothing, tableau=IRK.IMEXSSP3433(), G::Integer=3,
                 backend=CPU(), after_step=nothing, roots=case.roots,
                 ops_U::Operators=default_ops_U(), ops_A::Operators=default_ops_A(),
                 ops_Φ::Operators=default_ops_Φ(), ops_W::Operators=default_ops_W(),
                 fixup::Bool=true, refine=nothing,
                 maxlevel::Integer=0, refine_tol=nothing,
                 coarsen_tol=nothing, buffer::Integer=0, ε=T(1 // 100), ε_g=T(1 // 1000),
                 maxpasses::Integer=10, after_regrid=nothing,
                 step_cache::Bool=true, two_phase::Union{Bool,Nothing}=nothing,
                 interior=case.interior, workgroupsize=nothing, comm=nothing,
                 checkpoint=nothing, checkpoint_every::Integer=1, restart=nothing,
                 checkpoint_io=:node, neutrinos=nothing) where {T,D}
    t_end, chunk = T(t_end), T(chunk)
    cfl = T(cfl === nothing ? default_cfl(limiter) : cfl)
    t_end > 0 || throw(ArgumentError("t_end must be positive, got $t_end."))
    chunk > 0 || throw(ArgumentError("chunk must be positive, got $chunk."))
    cfl > 0 || throw(ArgumentError("cfl must be positive, got $cfl."))
    maxlevel ≥ 0 || throw(ArgumentError("maxlevel must be non-negative, got $maxlevel."))
    if maxlevel > 0
        (refine_tol === nothing || coarsen_tol === nothing) && throw(ArgumentError(
            "an adaptive run (maxlevel = $maxlevel) needs refine_tol and coarsen_tol: " *
            "they have no default, since what is under-resolved is the case's to say " *
            "(CODE.md, \"Refinement\")."))
        refine === nothing || throw(ArgumentError(
            "pass either a static mesh (`refine`) or an adaptive one (`maxlevel > 0`), not " *
            "both: the first regrid would undo the static refinement."))
    end
    checkpoint_every ≥ 1 || throw(ArgumentError(
        "checkpoint_every must be at least 1, got $checkpoint_every."))
    layout = case.layout
    ξ = resolve_ξ(T, ξ, case)
    rs = roots isa Tuple ? ntuple(d -> Int(roots[d]), D) : ntuple(_ -> Int(roots), D)
    # What decides the numbers, which a restart must not change ("Checkpoints" in
    # `CODE.md`); `t_end` may, which is how a run is continued.
    recipe = checkpoint_recipe(; T, D, N, roots=rs, chunk, cfl, limiter, riemann, ξ, stage,
                               tableau=tableau.name, G, ops_U, ops_A, ops_Φ, ops_W, fixup,
                               maxlevel, refine_tol, coarsen_tol, buffer, ε, ε_g, interior,
                               case=nameof(typeof(case.fields)), extents=case.extents,
                               periodic=case.periodic)
    # The neutrinos: their recipe, a key only where they are, so that a checkpoint
    # without them keeps its recipe.
    neutrinos === nothing ||
        (recipe = merge(recipe, checkpoint_recipe(; neutrinos=neutrino_recipe(neutrinos))))
    # The layout likewise, by value (`repr`: its type and every parameter), so that a
    # restart on another layout is refused by name before `check_layout` would refuse the
    # forest; a brick's recipe is unchanged (step 29).
    layout === nothing || (recipe = merge(recipe, checkpoint_recipe(; layout)))
    build(f) = MHDProblem(f, case; ξ=ξ, stage=stage, limiter=limiter, riemann=riemann,
                          ops_U=ops_U, ops_A=ops_A, ops_Φ=ops_Φ, ops_W=ops_W, fixup=fixup,
                          two_phase=two_phase, interior=interior,
                          workgroupsize=workgroupsize, neutrinos=neutrinos)
    flagkw = (; refine_tol, coarsen_tol, maxlevel, ε, ε_g)
    if restart === nothing
        forest = layout === nothing ?
                 Forest{T}(rs; N=N, periodic=case.periodic, extents=case.extents,
                           comm=comm) :
                 TreeMultiPatch.layout_forest(T, layout; N=N, comm=comm)
        refine === nothing || refine(forest)
        f = mhd_fields(T, forest; G=G, backend=backend, layout=layout)
        passes = 0
        if maxlevel > 0
            passes = adapt_case!(f, case, () -> build(f); ops_U=ops_U, ops_A=ops_A,
                                 ops_Φ=ops_Φ, buffer=buffer, maxpasses=maxpasses, flagkw...)
        end
        p = build(f)
        # The exact potentials satisfy the walls' condition already: the relative
        # hook gives `f(x_w) + (f(x_r) − f(x_r)) = f(x_w)` bit for bit. Unified by
        # `case_state!` ("Every state is unified" in `CODE.md`).
        u = exact_state(p, case, zero(T))
        initial_depth!(p, u, zero(T))      # the neutrinos' `P` and optical depth
        totals0 = conserved_totals(p, u)
        maxlevel > 0 && after_regrid !== nothing && after_regrid(p, u, zero(T))
        c0, t, total, nregrids, chunks = 0, zero(T), 0, 0, Any[]
    else
        # A restart: the checkpoint's forest, distributed over `comm` whatever the rank
        # count it was written at, and its state; `B`, `P`, `W` and the scratch sets are
        # rebuilt by the first fill. The step cache is not stored: it holds nothing across
        # a step, so the restarted run is the uninterrupted one bit for bit.
        ck = load_run(restart; backend, comm, types=(T,))
        check_recipe(ck.recipe, recipe)
        # On a layout the forest is a forest of patches (the checkpoint keeps its patches and
        # glues), and the sets are built on the case's layout, which `mhd_fields` checks
        # it against (`check_layout`).
        p = build(mhd_fields(T, ck.forest; G=G, backend=backend, layout=layout))
        u = restore_run!(statevector(p.sets), p, ck)
        run = ck.run
        c0, t, total, nregrids, passes = run.chunk, T(run.t), run.nsteps, run.nregrids,
                                         run.passes
        totals0 = ntuple(v -> T(run.totals0[v]), Val(NU))
        chunks = Any[run.chunks...]
    end
    nchunks = chunk_count(t_end, chunk)
    c0 < nchunks || throw(ArgumentError(
        "the restart is at chunk $c0 (t = $t), and t_end = $t_end is $nchunks chunks: " *
        "nothing is left to run."))
    integ = nothing
    for c in (c0 + 1):nchunks
        t1 = c == nchunks ? t_end : c * chunk
        clear_tally!(p)
        if maxlevel > 0 && c > 1
            r = regrid_state!(p, u, t; flags=flags(p, u, t; flagkw...), buffer=buffer)
            if r.moved
                p, u = r.p, r.u
                integ = nothing                       # the scratch has the old length
                nregrids += 1
                after_regrid === nothing || after_regrid(p, u, t)
            end
        end
        # The neutrinos' first implicit stage reads `P`: from the state at every chunk
        # boundary, so that a restart, which has no `P` of its own, is the run that
        # never stopped (step 20).
        resume_neutrinos!(p, u, t)
        rate = max_rate(p, u, t)
        nsteps = chunk_count((t1 - t) * D * rate, cfl)
        integ = mhd_integrator(p, u, t, t1, nsteps; tableau=tableau, alias_u0=true,
                               reuse=integ)
        if after_step === nothing
            with_step_cache(() -> IRK.solve!(integ), p; active=step_cache)
        else
            while integ.nstep < integ.nsteps
                with_step_cache(() -> IRK.step!(integ), p; active=step_cache)
                after_step(p, integ.u, integ.t)
            end
        end
        push!(chunks, (; t=t1, nsteps, dt=(t1 - t) / nsteps, tally=ohm_tally(p),
                       nblocks=nleaves(p.f.U.forest)))
        total += nsteps
        t = t1
        # At the chunk boundary, before the next chunk's regrid, as TreeHydro and TreeGH
        # write: a restart regrids first, through the loop's own code.
        if checkpoint !== nothing && (c % checkpoint_every == 0 || c == nchunks)
            save_run(checkpoint, p, u; recipe, io=checkpoint_io,
                     run=(; chunk=c, t, nsteps=total, nregrids, passes, totals0,
                          chunks=Tuple(chunks)))
        end
    end
    return (; p, u, t, nsteps=total, chunks, nregrids, passes, nblocks=nleaves(p.f.U.forest),
            totals0)
end

"""
    default_ξ(case)

The gauge damping [`evolve!`](@ref) uses unless told otherwise: `16/L`, `L`
the longest side of the case's box — the damping of a gauge wave over a
sixteenth of a light crossing of the box — on every mesh, uniform or refined
(decided in step 8; amended in step 8, decided by Erik 2026-10-15: "choose
the same ξ on all meshes", where it was zero on a uniform mesh). The longest
side, so that a case and its extrusions and turns (`extruded_case`,
`turned_case`), whose boxes differ only in the directions added or
exchanged, damp alike and stay the same run bit for bit. Across a
coarse-fine face the gauge reaches `𝔅`, since the prolongation of a coarse
gradient is not a fine one: a pure gauge pulse on a two-level unit box left
`max |𝔅|` at 5.3e−2 of the pulse after two light crossings with `ξ = 0`,
6.6e−3 at `ξ = 4`, 1.4e−3 at 16 and 3.3e−4 at 64, while the oblique Alfvén
wave's errors moved in the fifth digit at most (measured in step 8,
`bin/gauge_damping.jl`). On a uniform mesh `−∇(αΦ − β·A)` is a discrete
gradient whose curl vanishes to rounding, so there `ξ` moves `A`'s gauge
part and `Φ̃`, and `𝔅` and the matter only at rounding ("Refinement" in
`CODE.md`). A case's own `gauge_damping` replaces it (step 9, round 4: the
spinning Wald case, whose static potential has `Φ̃ ≠ 0`, takes 0).
"""
default_ξ(case::MHDCase{T,D}) where {T,D} =
    case.gauge_damping === nothing ?
    16 / maximum(e -> case.extents[e][2] - case.extents[e][1], 1:D) : case.gauge_damping

# `evolve!`'s `ξ`: the default, or the caller's in the case's type.
resolve_ξ(::Type{T}, ξ, case) where {T} = ξ === nothing ? T(default_ξ(case)) : T(ξ)

"""
    MHDProblem(f::MHDFields, case::MHDCase; limiter, ξ = default_ξ(case),
               interior = case.interior, kw...)

The problem of `case` over the field sets `f`, as [`evolve!`](@ref) builds
it: the case's EOS, options, conductivity, provider, background field and
Dirichlet hooks ([`case_boundary`](@ref)), its interior, the gauge damping
`ξ`, and every other keyword of [`MHDProblem`](@ref) (`stage`, `riemann`,
the operators, `fixup`, `two_phase`) passed on. What a script that owns the
time loop builds, and rebuilds after a regrid ("Two scripts" in `CODE.md`;
added in step 10).
"""
function MHDProblem(f::MHDFields, case::MHDCase; limiter, ξ=nothing, interior=case.interior,
                    kw...)
    T = eltype(f.U.work)
    backend = get_backend(f.U.work)
    case = case_on(backend, case)                    # uploaded once, for all three
    return MHDProblem(f; eos=case.eos, opts=case.opts, proj=case.proj, pol=case.pol,
                      model=case.model, provider=case.provider, 𝔅̄=case.𝔅̄,
                      ξ=resolve_ξ(T, ξ, case), limiter=limiter,
                      boundary=case_boundary(case),
                      interior=interior_target(interior, case), layout=case.layout,
                      kw...)
end

"""
    default_ops_U(), default_ops_A(), default_ops_Φ(), default_ops_W()

The operators [`MHDProblem`](@ref) and [`evolve!`](@ref) give the matter set,
the three `A_j` and `Φ̃` unless told otherwise ("Field sets" and
"Refinement" in `CODE.md`):

- the matter: Conservative width 3, **bounded** (decided in step 8), in the
  regrid (since AMR-10 its ghost fill is `W`'s);
- `A_j`: the conservative family on a staggered set (AMR-9, TreeAMR 0.2.2)
  — along the edge's own (cell-like) direction the conservative width-3
  operators, whose restriction is the two-edge mean and whose prolongation's
  two children average to the parent, so a coarse edge's line integral is
  the sum of its fine edges' after every fill and regrid, and with it the
  magnetic flux through a coarse face the sum through its fine faces; across
  it (vertex-like) point values of width 4 (decided in step 8 by the
  interface-order table, re-measured under this family);
- `Φ̃`: PointValue width 4. A vertex set has no cell-like dimension, so the
  conservative family would be this very operator (injection and width-4
  Lagrange); it stays PointValue (decided in step 8).
- `W`, the primitives the matter's ghost fill exchanges: the matter's own
  operator, Conservative width 3, `bounded = true` — the parent-centred
  primitive fill (decided by Erik 2026-10-23; "Refinement" in `CODE.md`). At
  a same-level face a ghost is a copy of its owner, exact; at a refinement
  boundary a fine ghost is its coarse parent plus an MC-limited linear slope
  centred on the parent, scaled so that every child stays within the parent
  and its face neighbours (TreeAMR's bounded prolongation, AMR-4) — Athena++'s
  prolongation of the primitives (Stone et al. 2020, ApJS 249, 4, §2.1.5),
  with MC slopes for its minmod — and a coarse ghost is the `2^D` mean of the
  fine cells it covers. At the foot of a jump a child takes its parent's
  value, so a dense neighbour does not leak into an atmosphere cell's
  children, where the PointValue width-2 fill of step 8 did. Every variable
  has its own slope, so a ghost is not a convex mixture of whole states; the
  48 perturbed magnetized runs saw no blow-up and no repaired ghost with it.

Each also carries its order across a glue (`glue`, TreeAMR's M20), which a set
interpolated across the glues of a forest of patches (`mhd_fields(…; glue =
:interpolate)`, the balls) needs and a set that copies ignores, so that a brick's
and the annulus's runs are unchanged: `W` 2, multilinear, and `Φ̃` 4, as "Across a
glue" in `CODE.md` sets them; `U` 2, whose ghosts are never filled across a glue
(`W`'s are), and `A_j` 2, which `A_z` in 2D takes; the chart members' ghosts beyond a
kinked glue are written from `W` ([`kinked_ghosts!`](@ref)).
"""
default_ops_U() = Operators(; prolongation=3, restriction=2, family=Conservative, bounded=true,
                            glue=2)
default_ops_A() = Operators(; prolongation=3, restriction=2, family=Conservative,
                            vertex_prolongation=4, glue=2)
default_ops_Φ() = Operators(; prolongation=4, restriction=4, glue=4)
default_ops_W() = Operators(; prolongation=3, restriction=2, family=Conservative, bounded=true,
                            glue=2)

"""
    adapt_case!(f::MHDFields, case, build; ops_U, ops_A, ops_Φ, refine_tol, coarsen_tol,
                maxlevel, ε, ε_g, buffer, maxpasses) -> passes

The initial adaptation of every field set of `f` to `case`'s data at
`t = 0` (AMR-3, TreeAMR's several-set `adapt_to_initial_data!`): each pass
fills the evolved sets from the case — the conserved state *at* each cell's
centre, a point value standing in for the cell average while the mesh is
being chosen, and the potentials at their points — fills their ghosts with
their own hooks, recovers `P` and flags by [`mhd_flags`](@ref), and regrids
with `transfer = false`; the scratch sets are resized. On the converged mesh
the driver then writes the exact initial data ([`exact_state`](@ref)).
`build()` makes the problem over `f` as the forest stands. Throws if the
cycle has not converged within `maxpasses`.
"""
function adapt_case!(f::MHDFields{D}, case::MHDCase{T,D}, build; ops_U, ops_A, ops_Φ,
                     refine_tol, coarsen_tol, maxlevel, ε, ε_g, buffer,
                     maxpasses) where {T,D}
    case.layout === nothing ||
        return adapt_case_layout!(f, case, build; ops_U, ops_A, ops_Φ, refine_tol,
                                  coarsen_tol, maxlevel, ε, ε_g, buffer, maxpasses)
    on = case_on(get_backend(f.U.work), case)    # the case where the kernels run
    hooks = case_boundary(on)
    hook(i) = hooks === nothing ? nothing : boundary_at(hooks[i], zero(T))
    fl, pt, eos, prov = on.fields, on.potential, on.eos, on.provider
    initU = AllVariables(x -> case_cons(fl, eos, prov, point3(x), zero(T)))
    initA(R) = AllVariables(x -> (let (A, Φ̃) = pt(point3(x), zero(T))
                                      R ≤ 3 ? A[R] : Φ̃
                                  end,))
    ev = evolved_sets(f)
    ops = (ops_U, ops_A, ops_A, ops_A, ops_Φ)
    evolved = ntuple(i -> ev[i] => (ops[i], hook(i)), 5)
    scratch = (f.P => nothing, f.W => nothing, map(s -> s => nothing, f.B)...,
               map(s -> s => nothing, f.F)...,
               map(s -> s => nothing, f.EMF)..., f.X => nothing)
    nscratch = length(scratch)
    initial = (initU, initA(1), initA(2), initA(3), initA(4), ntuple(_ -> nothing, nscratch)...)
    criterion(sets) = begin
        p = build()
        # The cycle filled every set with its hook, which applies the complete
        # boundary condition (AMR-7; Erik, 2026-10-15).
        primitives_from_sets!(p, zero(T))
        mhd_flags(p; refine_tol, coarsen_tol, maxlevel, ε, ε_g)
    end
    _, passes, converged = adapt_to_initial_data!((evolved..., scratch...); initial=initial,
                                                  flags=criterion, buffer=buffer,
                                                  maxpasses=maxpasses)
    converged || throw(ErrorException(
        "the initial adaptation had not converged after $passes passes: the criterion " *
        "kept asking for a different mesh. Each pass re-evaluates the case on the new " *
        "mesh, so it stops when nothing new is asked — a refine_tol below what the data " *
        "can reach, or too high a maxlevel for a discontinuity, keeps it going."))
    return passes
end

# A hook's callback `g(ξ, p, δ)` as initial data `g(ξ, p)` (`fill_by_coordinates!`'s
# `WithPatch` form): the case at the point a hook would write there.
struct PointFill{G}
    g::G
end
@inline (q::PointFill)(ξ, p) = q.g(ξ, p, nothing)
Adapt.@adapt_structure PointFill

"""
    adapt_case_layout!(f, case, build; …) -> passes

[`adapt_case!`](@ref) on a forest of patches (step 29a, AMR-23, TreeAMR 0.3.12): the same
cycle, with `A`'s chart members up to `D` as their group, `f.AG => (ops_A, hooks)`, one
hook per member, filled and regridded as one across a kinked glue; the schedules built
with the layout as their atlas; and the initial data at the mapped positions, each set's
from the callback its hook writes a ghost with (`WithPatch`): the case's conserved state
at the point, `Φ̃` and a Cartesian `A_z` there, and on a non-affine patch `A_d` the
circulation along the edge's chord, as [`case_state!`](@ref) and the hooks write it
([`MappedBoundary`](@ref)), from the patches' spacings on the starting forest, which no
regrid changes (only affine patches refine). The criterion is the problem's
[`mhd_flags`](@ref), `Keep` off the affine patches.
"""
function adapt_case_layout!(f::MHDFields{D}, case::MHDCase{T,D}, build; ops_U, ops_A,
                            ops_Φ, refine_tol, coarsen_tol, maxlevel, ε, ε_g, buffer,
                            maxpasses) where {T,D}
    layout = case.layout
    on = case_on(get_backend(f.U.work), case)    # the case where the kernels run
    sp = patch_spacings(geometry(T, layout), f.U.forest, T)
    hooks = case_boundary(on)
    hook(i) = hooks === nothing ? nothing :
              boundary_at(with_spacings(hooks[i], sp), zero(T))
    # The initial data whether or not the case has hooks (a layout that glues every face).
    matter = DirichletBoundary{:U}(on.fields, nothing, on.eos, on.provider; absolute=true)
    initU = WithPatch(AllVariables(PointFill(MappedAt(DirichletAt(matter, zero(T)),
                                                      layout))))
    initA(R) = WithPatch(AllVariables(PointFill(MappedPotentialAt(
        DirichletAt(DirichletBoundary{R}(nothing, on.potential, nothing, nothing;
                                         absolute=true), zero(T)), layout, sp))))
    ev = evolved_sets(f)                         # (U, A₁, A₂, A₃, Φ̃)
    evolved = (ev[1] => (ops_U, hook(1)),
               f.AG => (ops_A, ntuple(j -> hook(1 + j), D)),
               ntuple(k -> ev[1 + D + k] => (ops_A, hook(1 + D + k)), 3 - D)...,
               ev[5] => (ops_Φ, hook(5)))
    scratch = (f.P => nothing, f.W => nothing, map(s -> s => nothing, f.B)...,
               map(s -> s => nothing, f.F)...,
               map(s -> s => nothing, f.EMF)..., f.X => nothing)
    initial = (initU, ntuple(j -> initA(j), D), ntuple(k -> initA(D + k), 3 - D)...,
               initA(4), ntuple(_ -> nothing, length(scratch))...)
    criterion(sets) = begin
        p = build()
        primitives_from_sets!(p, zero(T))
        mhd_flags(p; refine_tol, coarsen_tol, maxlevel, ε, ε_g)
    end
    _, passes, converged = adapt_to_initial_data!((evolved..., scratch...); initial,
                                                  flags=criterion, buffer, maxpasses,
                                                  atlas=layout)
    converged || throw(ErrorException(
        "the initial adaptation had not converged after $passes passes: the criterion " *
        "kept asking for a different mesh (see `adapt_case!`)."))
    return passes
end

evolve!(case::MHDCase{T}, valD::Val; kwargs...) where {T} = evolve!(T, case, valD; kwargs...)

"""
    convergence_rate(hs, errs)

Least-squares slope of `log(err)` against `log(h)`: the measured order of a
convergence study, from more than two resolutions at once so that one noisy
point does not become the answer. TreeHydro's (after TreeWave's and
TreeAMR's), copied rather than depended on.
"""
function convergence_rate(hs, errs)
    x = log.(hs)
    y = log.(errs)
    n = length(x)
    x̄, ȳ = sum(x) / n, sum(y) / n
    return sum((x .- x̄) .* (y .- ȳ)) / sum((x .- x̄) .^ 2)
end
