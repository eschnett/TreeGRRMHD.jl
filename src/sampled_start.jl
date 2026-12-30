# The start of a run from data sampled at the forest's vertices ("Binary neutron stars
# from FUKA", "The matter from the samples" in `CODE.md`): initial data that are no
# formula but numbers — a solver's 3+1 metric and primitives — evaluated by the caller
# wherever and however it likes, at the points this file names. Nothing here knows where
# the numbers come from.
#
# - `sample_points(p)` lists the positions at which data are needed: every owned vertex of
#   every block of this rank, those beyond the blend's outer radius left out.
# - `VertexSample(p, case, pts, t; …)` takes the data back, 16 metric numbers and the
#   matter's primitives a point, blends them into the case's background, and holds the
#   result at the vertices. It is itself an adapter in the coupling contract's form, which
#   `vertex_metric!` (this package's `Mv`) and TreeGH's `initial_state!(u, p, adm, t)` both
#   accept, so that both start from the same 16 numbers a vertex.
# - `initial_state!(u, p, case, smp, t)` makes the matter's state vector from it.
#
# **What is averaged.** The state holds the cell averages of the densitized `√γ D`,
# `√γ S_i`, `√γ τ`, `√γ D Yₑ`, `√γ D s`: volume integrals over the coordinate cell, which
# the fluxes change by differences and the totals sum. So the densitized state is formed at
# each vertex, by `prim2con` in the sampled metric there, and *that* is averaged. Averaging
# `D` and multiplying by the cell's `√γ`, or averaging primitives, would differ from it by
# `h²/12 ∇√γ·∇D` and the like, second order. On a curved patch the average of a density `q`
# over the mapped cell is `∫ |𝒥| q / ∫ |𝒥|`, as `case_cell_average` has it, and both
# integrals take the same weights.
#
# **The average from the vertices.** Along one direction a cell's average is
# `(−1, 13, 13, −1)/24` of the vertices `n − 1 … n + 2` (cell `n` lies between vertices `n`
# and `n + 1`), exact for cubics, and it is the mean of the two ends and a difference of
# terms that belong to them:
#
#     (−1, 13, 13, −1)/24 · q = (q_n + q_{n+1})/2 + Φ_n − Φ_{n+1},  Φ_n = (q_{n+1} − q_{n−1})/24 .
#
# In three dimensions the average is the mean of the cell's eight corners and, for each
# direction, the term `Φ` along it of the four corners on the low face, averaged, less that
# of the four on the high one. The tensor product's cross terms, `Φ` along two or three
# directions at once, are `O(h⁴)` and are left out, so every correction is one face's, and
# the average is fourth order.
#
# **The total.** Two cells that share a face read one number there, which one gains and the
# other loses, so on a uniform mesh the cells' sum is the trapezoid rule over the vertices
# whatever `Φ` is, as long as it is a function of the vertex and the direction and not of
# the cell. For matter that ends inside the mesh that rule has a small error, a surface's
# alone. Choosing by the cell instead, the wide average here and the corners' mean there,
# leaves the terms between the two kinds uncancelled, `h²/12 ∮ ∂ₙ(√γ D)`: on a binary at
# `h = 0.6` that was 0.6% of the rest mass.
#
# **At the surface** (`vertex_slope`) the difference must not reach into the atmosphere,
# where it would ring. A vertex with atmosphere on one side takes the one-sided difference
# `(q_n − q_{n−1})/12`, one with atmosphere on both sides or in the atmosphere itself none.
# Then a cell must stay matter, and no colder than cold:
#
# - Where `√γ D` changes by less than its own value to either side, the term is the
#   difference, scaled down, every component alike, where `√γ τ` would change by more than
#   an eighth of its magnitude.
# - Where it changes by more, a difference would move the energy of the dense side with
#   little mass, and leave the thin cell below the coldest state of its density (3224 cells
#   of DD2's star at `h = 1/2`). What moves there is matter as it is at the vertex: `q_n`
#   times the difference's share of `√γ D`, at most an eighth of what is above the
#   atmosphere's.
#
# A corner lies on three faces of its cell, so a cell gives away at most `6/8` of what it
# holds above the atmosphere, and none of the star's becomes atmosphere by it.
#
# At a coarse-fine face the two sides' terms differ, as their trapezoid rules do, and both
# are kept: each side's averages are then fourth order, and so is their sum, where without
# them it would miss `(h_c² − h_f²)/12 ∮ ∂ₙq`.
#
# A cell whose eight corners are all atmosphere is written as the atmosphere at rest, with
# the average of `√γ` alone. On a curved patch the same terms average `|𝒥| q` and `|𝒥|`,
# scaled alike, so that a constant stays one; the total is then the
# trapezoid's to the average's order only.
#
# The terms reach one vertex beyond a block, so the conserved state at the vertices is a
# field set of its own, filled by TreeAMR across faces, coarse-fine boundaries (point
# values of width 4) and glues. It is scratch of the one call.

# The slots of the vertex set of the conserved state: the five matter densities as in `U`
# (`U_D … U_DS`), whether the vertex holds matter (1) or atmosphere (0), and `√γ`.
const NCV = U_E + 1
const CV_MATTER = U_E
const CV_SQRTG = U_E + 1
# The slots of the primitives' vertex set.
const NQV = 7
const Q_RHO = 1
const Q_V = 2
const Q_S = 5
const Q_YE = 6
const Q_P = 7                                        # the caller's pressure, or `NaN`

# How a cell's average was made: the atmosphere; with a one-sided, scaled or missing term
# (or of second order); with every term whole.
const CELL_ATMOSPHERE = 0
const CELL_CORNERS = 1
const CELL_WIDE = 2

# --- the points --------------------------------------------------------------------

"""
    SamplePoints

The points at which [`VertexSample`](@ref) needs data ([`sample_points`](@ref)): `x`, `y`
and `z`, vectors in the problem's float type, in the order the data are handed back in.
`length(pts)` is their number and `pts[i]` the `i`th as an `SVector`. Plain arrays of
positions, so a caller may evaluate them in any batches, on any process.
"""
struct SamplePoints{T,F}
    x::Vector{T}
    y::Vector{T}
    z::Vector{T}
    index::Vector{NTuple{4,Int32}}                   # the owned vertex and its local block
    r₁::T
    forest::F
    mesh::UInt                                       # its leaves when they were made
end

# Which mesh a forest holds now: `refine!` and `balance!` change a forest in place, so that
# it is the same object says nothing. The leaves are every rank's, so the answer is one.
mesh_id(forest) = hash(forest.leaves)

Base.length(pts::SamplePoints) = length(pts.x)
Base.getindex(pts::SamplePoints, i::Integer) = SVector(pts.x[i], pts.y[i], pts.z[i])

# The positions of every owned vertex of block `b`, on the host: the kernels' own
# `point_position`.
struct VertexPositions{GE,O,H,PA}
    geometry::GE
    origins::O
    spacings::H
    patches::PA
end

function VertexPositions(p::MHDProblem{T}) where {T}
    return VertexPositions(geometry(T, geometry_layout(p.geometry)), Array(p.origins),
                           Array(p.spacings), host_patches(p))
end

(q::VertexPositions)(n::NTuple{3,Int}, b::Int) =
    point_position(q.geometry, q.patches, q.origins[b], q.spacings[b], n, Val((1, 1, 1)), b)

"""
    sample_points(p::MHDProblem; r₁ = Inf) -> SamplePoints

The physical positions of the owned vertices (`1 ≤ n[d] ≤ N + 1`, a block's closed box) of
every block this rank holds, on a brick or a forest of patches, where `|x| < r₁`: what a
start from sampled data evaluates its data at. `r₁` is the blend's outer radius, beyond
which the background is the data and nothing is sampled. A vertex that several blocks
share is listed once for each. Host arrays; after a regrid, or on another rank count, the
points are others.
"""
function sample_points(p::MHDProblem{T,D}; r₁=Inf) where {T,D}
    D == 3 || throw(ArgumentError(
        "a start from sampled 3+1 data is three-dimensional, got D = $D."))
    r₁ > 0 || throw(ArgumentError("the blend's outer radius must be positive, got $r₁."))
    pos = VertexPositions(p)
    M = p.f.U.forest.N + 1
    x, y, z, index = T[], T[], T[], NTuple{4,Int32}[]
    for b in eachindex(pos.origins), k in 1:M, j in 1:M, i in 1:M
        xv = pos((i, j, k), b)
        sqrt(sum(abs2, xv)) < r₁ || continue
        push!(x, xv[1])
        push!(y, xv[2])
        push!(z, xv[3])
        push!(index, (i, j, k, b))
    end
    return SamplePoints(x, y, z, index, T(r₁), p.f.U.forest, mesh_id(p.f.U.forest))
end

# --- the sample --------------------------------------------------------------------

"""
    VertexSample(p::MHDProblem, case::MHDCase, pts::SamplePoints, t;
                 α, β, γ, K, ρ, v, s = nothing, Yₑ = nothing, p_sample = nothing,
                 thermo = nothing, Yₑ_atm = nothing, r₀ = pts.r₁,
                 background = case.provider)

3+1 data and primitives sampled at `pts` ([`sample_points`](@ref)`(p; r₁)`), held at the
owned vertices of `p`'s forest at time `t`. Each quantity is a vector over the points, or a
tuple of vectors, one per component:

- `α`, `β = (βˣ, βʸ, βᶻ)`, and `γ` and `K` as `(xx, xy, xz, yy, yz, zz)`: the lapse, the
  contravariant shift, the spatial metric and the extrinsic curvature with the sign of
  numerical relativity (`∂ₜγ = −2αK + …`), Cartesian components on every patch;
- `ρ`, the rest-mass density in the case's units (`ρ★` of its EOS), and `v = (vˣ, vʸ, vᶻ)`,
  the contravariant velocity the normal observer sees;
- the thermodynamics, one of: `s` and `Yₑ`, sampled; or `thermo(ρ) -> (s, Yₑ)`, a
  barotrope, evaluated here on the host ([`cold_beta_state`](@ref) for a table's cold
  β-equilibrium);
- `p_sample`: the data's own pressure, used for nothing but [`pressure_mismatch`](@ref).

**The atmosphere**: wherever `ρ` is not above the case's `ρ_min` the vertex is the case's
atmosphere at rest ([`atmosphere_prim`](@ref)), whatever its other primitives (vacuum data
may hold `NaN` there). Its electron fraction is the policy's, or `thermo(ρ_min)`'s, or
`Yₑ_atm`, which sampled `s` and `Yₑ` therefore need.

**The blend**: for `|x| ≤ r₀` the vertex holds the sample, for `|x| ≥ r₁ = pts.r₁` the
metric provider `background` evaluated at coordinates and the atmosphere, and between them
`w · sample + (1 − w) · background` in each of the 16 metric numbers, with `w` the C²
quintic falling from 1 to 0; `ρ` and `v` are multiplied by `w`. A convex combination, so
`α > 0` and `γ_ij` stays positive definite. `background` is by default the case's
provider, which is also what the outer boundary holds.

Data that are not finite, a `γ_ij` that is not positive definite, an `α ≤ 0` or a `v` that
is not below light are refused, on every rank. There is no magnetic or electric field:
[`initial_state!`](@ref) starts `A = Φ̃ = E = 0`.

**An adapter.** The object is in the coupling contract's form: bound to a vertex set on the
same forest, `at = smp(Mv)`, it answers `(; α, β, γ, K) = at(n, b)` at an owned vertex. So
`vertex_metric!(vm, smp, t)` and TreeGH's `initial_state!(u, gh, smp, t)` both take it. It
holds two field sets, 23 numbers a vertex: let go of it once the run has started.
"""
struct VertexSample{T,FM,FQ,AT,CA,BG}
    M::FM                                            # `Mv`'s 16 slots, `G = 0`
    Q::FQ                                            # `ρ, v, s, Yₑ, p`, `G = 0`
    atm::AT                                          # the atmosphere's `(ρ, s, Yₑ)`
    atm_cons::CA                                     # its conserved state per `√γ`
    background::BG
    t::T
    r₀::T
    r₁::T
    mesh::UInt                                       # the leaves it was made on
end

function VertexSample(p::MHDProblem{T}, case::MHDCase, pts::SamplePoints, t; α, β, γ, K, ρ,
                      v, s=nothing, Yₑ=nothing, p_sample=nothing, thermo=nothing,
                      Yₑ_atm=nothing, r₀=pts.r₁,
                      background::MetricProvider=case.provider) where {T}
    forest = p.f.U.forest
    pts.forest === forest || throw(ArgumentError(
        "the points were made on another forest: a sample belongs to the vertices of one " *
        "mesh (`sample_points(p)`, again after a regrid)."))
    pts.mesh == mesh_id(forest) || throw(ArgumentError(
        "the forest has been refined since the points were made: a sample belongs to the " *
        "vertices of one mesh, so make the points, and the data, again."))
    0 ≤ r₀ ≤ pts.r₁ || throw(ArgumentError(
        "the blend runs from r₀ to the points' r₁ = $(pts.r₁), so 0 ≤ r₀ ≤ r₁; got $r₀."))
    (s === nothing) == (Yₑ === nothing) || throw(ArgumentError(
        "sampled thermodynamics are `s` and `Yₑ` together; one of them alone was given."))
    (s === nothing) == (thermo === nothing) && throw(ArgumentError(
        "the start needs the matter's entropy and electron fraction from exactly one " *
        "place: `s` and `Yₑ` at the points, or `thermo`, a function `ρ -> (s, Yₑ)`."))
    # The number of points is each rank's own, so a wrong length is refused by all together.
    agree_refusal(forest) do
        for (name, a, n) in (("β", β, 3), ("γ", γ, 6), ("K", K, 6), ("v", v, 3))
            length(a) == n || throw(ArgumentError(
                "$name needs $n components, got $(length(a))."))
            foreach(c -> check_column(name, c, pts), a)
        end
        for (name, a) in (("α", α), ("ρ", ρ), ("s", s), ("Yₑ", Yₑ), ("p_sample", p_sample))
            a === nothing || check_column(name, a, pts)
        end
    end
    metric = (α, β..., γ..., K...)
    state = (; ρ, v=Tuple(v), s, Yₑ, p=p_sample)
    # The atmosphere, on the host with the case's EOS (`p`'s may live on a device).
    y = isfinite(case.pol.ye_atm) ? T(case.pol.ye_atm) :
        thermo !== nothing ? T(thermo(case.proj.ρ_min)[2]) :
        Yₑ_atm !== nothing ? T(Yₑ_atm) : throw(ArgumentError(
            "the case's policy keeps the electron fraction of the state it replaces " *
            "(`ye_atm = NaN`), and with sampled `s` and `Yₑ` nothing says what it is " *
            "where there is no matter: pass `Yₑ_atm`."))
    atm = atmosphere_prim(case.eos, case.proj, case.pol, y)
    z3 = zero(SVector{3,T})
    flat = flat_metric(T)
    prim = primitive_state(case.eos, flat, atm[1], z3, atm[2], atm[3])
    atm_cons = prim2con(case.eos, flat, prim, z3, z3)
    agree_refusal(() -> check_sample(metric, state, atm[1], pts), forest)
    # Everything is evaluated on the host, where the caller's data and functions are.
    backend = get_backend(p.f.U.work)
    glue = has_kinked_glue(geometry_layout(p.geometry)) ? :interpolate : :copy
    set(n, comps) = FieldSet{T}(forest, n; G=0, centering=vertexcentered(3), glue=glue,
                                components=comps, backend=backend)
    M = set(NM, set_components(:Mv))
    Q = set(NQV, [scalar_component(:ρ); vector_components(:v); scalar_component(:s);
                  scalar_component(:Yₑ); scalar_component(:p)])
    Mh, Qh = Array{T}(undef, size(M.work)), Array{T}(undef, size(Q.work))
    fill_background!(Mh, Qh, VertexPositions(p), background, T(t), atm)
    fill_sample!(Mh, Qh, pts, metric, state, thermo, background, T(t), T(r₀), atm)
    copyto!(M.work, Mh)
    copyto!(Q.work, Qh)
    # Every copy of a shared vertex holds one value, as every stored state's does: across a
    # glue the copies' positions, and so the caller's numbers, differ in the last bits.
    unify!(M, UnifySchedule(M))
    unify!(Q, UnifySchedule(Q))
    return VertexSample(M, Q, atm, atm_cons, background, T(t), T(r₀), pts.r₁, pts.mesh)
end

check_column(name, a, pts) = length(a) == length(pts) || throw(ArgumentError(
    "$name holds $(length(a)) values for $(length(pts)) points."))

# The refusals that look at the numbers.
function check_sample(metric, state, ρ_min, pts)
    bad(i) = begin
        all(c -> isfinite(c[i]), metric) || return "the metric is not finite"
        g = SVector{NM}(ntuple(k -> Float64(metric[k][i]), NM))
        admissible_adm(g) || return "α ≤ 0 or γ_ij is not positive definite"
        isfinite(state.ρ[i]) || return "ρ is not finite"
        state.ρ[i] > ρ_min || return nothing         # vacuum: the rest is not read
        v = SVector{3,Float64}(ntuple(d -> state.v[d][i], 3))
        v' * sym3(g, M_GAMMA) * v < 1 || return "v is not finite or not below light"
        state.s === nothing || isfinite(state.s[i]) && isfinite(state.Yₑ[i]) ||
            return "s or Yₑ is not finite"
        return nothing
    end
    for i in 1:length(pts)
        why = bad(i)
        why === nothing || throw(ArgumentError(
            "the sample at point $i, x = $(Tuple(pts[i])), cannot start a run: $why."))
    end
    return nothing
end

@inline background_adm(background, t::T, x::SVector{3,T}) where {T} =
    MetricBoundaryAt(background, t)(Tuple(x), nothing)

function fill_background!(Mh, Qh, pos, background, t::T, atm) where {T}
    q = (atm[1], zero(T), zero(T), zero(T), atm[2], atm[3], T(NaN))
    Threads.@threads for b in axes(Mh, 5)
        for k in axes(Mh, 3), j in axes(Mh, 2), i in axes(Mh, 1)
            g = background_adm(background, t, pos((i, j, k), b))
            for c in 1:NM
                Mh[i, j, k, c, b] = g[c]
            end
            for c in 1:NQV
                Qh[i, j, k, c, b] = q[c]
            end
        end
    end
    return nothing
end

"""
    blend_weight(r, r₀, r₁)

The sample's weight at radius `r`: 1 for `r ≤ r₀`, 0 for `r ≥ r₁`, and between them
`1 − ξ³(10 − 15ξ + 6ξ²)`, `ξ = (r − r₀)/(r₁ − r₀)`, whose first and second derivatives
vanish at both ends, so that the blended data are C² where the sample and the background
are.
"""
@inline function blend_weight(r, r₀, r₁)
    r ≤ r₀ && return one(r)
    r ≥ r₁ && return zero(r)
    ξ = (r - r₀) / (r₁ - r₀)
    return 1 - ξ^3 * (10 - 15ξ + 6ξ^2)
end

function fill_sample!(Mh, Qh, pts, metric, state, thermo, background, t::T, r₀::T,
                      atm) where {T}
    Threads.@threads for q in 1:length(pts)
        i, j, k, b = pts.index[q]
        x = pts[q]
        w = blend_weight(sqrt(sum(abs2, x)), r₀, pts.r₁)
        g = ntuple(c -> T(metric[c][q]), Val(NM))
        if w < 1
            g₀ = background_adm(background, t, x)
            g = ntuple(c -> w * g[c] + (1 - w) * g₀[c], Val(NM))
        end
        for c in 1:NM
            Mh[i, j, k, c, b] = g[c]
        end
        state.p === nothing || (Qh[i, j, k, Q_P, b] = T(state.p[q]))
        ρ = w < 1 ? w * T(state.ρ[q]) : T(state.ρ[q])
        ρ > atm[1] || continue                       # the atmosphere stays
        s, Yₑ = thermo === nothing ? (state.s[q], state.Yₑ[q]) : thermo(ρ)
        Qh[i, j, k, Q_RHO, b] = ρ
        for d in 1:3
            Qh[i, j, k, Q_V + d - 1, b] = w < 1 ? w * T(state.v[d][q]) : T(state.v[d][q])
        end
        Qh[i, j, k, Q_S, b] = T(s)
        Qh[i, j, k, Q_YE, b] = T(Yₑ)
    end
    return nothing
end

struct VertexSampleAt{W}
    Mw::W                                            # `VertexSample.M`'s array, `G = 0`
end
Adapt.@adapt_structure VertexSampleAt

function (smp::VertexSample)(fs::FieldSet)
    fs.forest === smp.M.forest || throw(ArgumentError(
        "the sample binds to a vertex set on its own forest (the coupling contract crosses " *
        "at the owned vertices of one mesh); the vertex set is on another forest."))
    smp.mesh == mesh_id(fs.forest) || throw(ArgumentError(
        "the forest has been refined since the sample was made: make it again."))
    staggers(fs) == (1, 1, 1) || throw(ArgumentError(
        "the sample binds to a vertex set (the coupling contract's metric crosses at the " *
        "vertices), got staggers $(staggers(fs))."))
    return VertexSampleAt(smp.M.work)
end

@inline function (a::VertexSampleAt)(n::NTuple{3,Int}, b)
    g = read_m(a.Mw, n[1], n[2], n[3], b, eltype(a.Mw))
    return (; α=@inbounds(g[M_ALPHA]), β=vec3(g, M_BETA), γ=sym3(g, M_GAMMA), K=sym3(g, M_K))
end

"""
    cold_beta_state(slice::EntropyEOS.ColdBetaSlice; density = MSUN_DENSITY_CGS)

The function `ρ -> (s, Yₑ)` of a table's cold β-equilibrium slice (`cold_beta_slice`), for
[`VertexSample`](@ref)'s `thermo`: at the geometric density `ρ` the state of the slice, the
table's coldest row, by EntropyEOS's `beta_equilibrium`, the states
[`tabulated_tov_case`](@ref)'s star is made of. `density` is the table's density per
geometric unit, as for [`GeometricEOS`](@ref).
"""
function cold_beta_state(slice::EntropyEOS.ColdBetaSlice; density=MSUN_DENSITY_CGS)
    f = Float64(density)
    return function (ρ)
        st = EntropyEOS.beta_equilibrium(slice; ρ★=Float64(ρ) * f)
        return st.s, st.yₑ
    end
end

"""
    sample_case(case::MHDCase, pts::SamplePoints, t) -> NamedTuple

`case`'s own metric and matter at the points at time `t`, as [`VertexSample`](@ref) takes
them (`α`, `β`, `γ`, `K`, `ρ`, `v`, `s`, `Yₑ`, `p_sample`): an analytic solution in the
place of a solver's data, for tests and for a run whose exact answer is known. Any case
whose `fields` and provider can be evaluated at `(x, t)`.
"""
function sample_case(case::MHDCase, pts::SamplePoints{T}, t) where {T}
    np = length(pts)
    g = [Vector{T}(undef, np) for _ in 1:NM]
    ρ, s, Yₑ, p = (Vector{T}(undef, np) for _ in 1:4)
    v = ntuple(_ -> Vector{T}(undef, np), 3)
    Threads.@threads for i in 1:np
        x = pts[i]
        a = background_adm(case.provider, T(t), x)
        for c in 1:NM
            g[c][i] = a[c]
        end
        ρᵢ, vᵢ, sᵢ, yᵢ = case.fields(x, T(t))
        ρ[i], s[i], Yₑ[i] = ρᵢ, sᵢ, yᵢ
        for d in 1:3
            v[d][i] = vᵢ[d]
        end
        p[i] = EntropyEOS.evaluate(case.eos, ρ[i], s[i], Yₑ[i], T(NaN)).p
    end
    return (; α=g[M_ALPHA], β=Tuple(g[M_BETA:(M_BETA + 2)]), γ=Tuple(g[M_GAMMA:(M_GAMMA + 5)]),
            K=Tuple(g[M_K:(M_K + 5)]), ρ, v, s, Yₑ, p_sample=p)
end

# --- the matter's state -------------------------------------------------------------

# The conserved state at every owned vertex, in the vertex's own metric.
@kernel function vertex_cons_kernel!(Cw, @Const(Mw), @Const(Qw), eos, ρ_min, atm_cons,
                                     ::Val{G}) where {G}
    I = @index(Global, NTuple)                       # local, owned
    b = I[4]
    T = eltype(Cw)
    m = metric_of(read_m(Mw, I[1], I[2], I[3], b, T))
    q = ntuple(c -> @inbounds(Qw[I[1], I[2], I[3], c, b]), Val(NQV))
    matter = q[Q_RHO] > ρ_min
    z = zero(SVector{3,T})
    c = if matter
        prim2con(eos, m, primitive_state(eos, m, q[Q_RHO], vec3(q, Q_V), q[Q_S], q[Q_YE]), z, z)
    else
        ntuple(k -> m.sqrtγ * atm_cons[k], Val(NU))
    end
    s = (I[1] + G[1], I[2] + G[2], I[3] + G[3])
    @inbounds for k in 1:(U_E - 1)
        Cw[s..., k, b] = c[k]
    end
    @inbounds Cw[s..., CV_MATTER, b] = matter ? one(T) : zero(T)
    @inbounds Cw[s..., CV_SQRTG, b] = m.sqrtγ
end

# The same beyond an outer face: the atmosphere in the background.
struct SampleExteriorAt{P,C,T}
    provider::P
    atm_cons::C
    t::T
end
Adapt.@adapt_structure SampleExteriorAt

@inline function (e::SampleExteriorAt)(x::NTuple{3,T}, δ) where {T}
    sg = point_metric(e.provider, T(e.t), SVector(x[1], x[2], x[3])).sqrtγ
    return (ntuple(k -> sg * e.atm_cons[k], Val(U_E - 1))..., zero(T), sg)
end

@inline read_cv(Cw, s, b, ::Type{T}) where {T} =
    SVector{NCV,T}(ntuple(v -> @inbounds(Cw[s[1], s[2], s[3], v, b]), Val(NCV)))

# `|𝒥|` at vertex `n` of block `b`, its own patch's map continued into the ghosts: the
# weight of a point in an average over logical cells. 1 on a brick and an affine patch.
@inline function vertex_weight(geom, patches, o, h::T, n, b) where {T}
    brick_block(geom, patches, b) && return one(T)
    return abs(jacobian_det(geom, patches, o, h, n, Val((1, 1, 1)), b))
end

# Vertex `n`'s term `Φ` along `d`, of `q` times the weight `|𝒥|` (`J`) and of the weight
# itself: as the surface wants it (`Φ`, `ΦJ`; above), and plain (`Φ₀`, `ΦJ₀`), and whether
# the two are one. A function of the vertex and the direction alone, so that the
# cells on its two sides, in one block or in two, find the same. A ghost's matter flag is
# interpolated at a coarse-fine face or a kinked glue, and is 1 to rounding only where every
# vertex it comes from holds matter.
@inline function vertex_slope(Cw, geom, patches, o, h::T, n::NTuple{3,Int}, b, d, q, J,
                              D_atm::T, G) where {T}
    at(m) = begin
        k = ntuple(a -> a == d ? n[a] + m : n[a], Val(3))
        w = vertex_weight(geom, patches, o, h, k, b)
        w * read_cv(Cw, (k[1] + G[1], k[2] + G[2], k[3] + G[3]), b, T), w
    end
    (lo, Jlo), (hi, Jhi) = at(-1), at(1)
    matter(p, w) = abs(p[CV_MATTER] - w) < w / 10^4
    Φ₀, ΦJ₀ = (hi - lo) / 24, (Jhi - Jlo) / 24
    mid, below, above = matter(q, J), matter(lo, Jlo), matter(hi, Jhi)
    Φ, ΦJ = !mid || !(below || above) ? (zero(q), zero(J)) :
            below && above ? (Φ₀, ΦJ₀) :
            below ? ((q - lo) / 12, (J - Jlo) / 12) : ((hi - q) / 12, (Jhi - J) / 12)
    D, τ = q[U_D], abs(q[U_TAU])
    most = max(D - q[CV_SQRTG] * D_atm, zero(T)) / 8
    steep = below && abs(D - lo[U_D]) > D || above && abs(hi[U_D] - D) > D ||
            abs(Φ[U_D]) > most
    whole = mid && below && above && !steep
    if mid && steep
        Φ = clamp(Φ[U_D], -most, most) / D * q
    elseif 8 * abs(Φ[U_TAU]) > τ
        λ = τ / (8 * abs(Φ[U_TAU]))
        Φ, ΦJ, whole = λ * Φ, λ * ΦJ, false
    end
    return Φ, ΦJ, Φ₀, ΦJ₀, whole
end

@kernel function sampled_average_kernel!(uU, kind, @Const(Cw), atm_cons, @Const(origins),
                                         @Const(spacings), geom, patches, ::Val{G},
                                         ::Val{ORDER}) where {G,ORDER}
    I = @index(Global, NTuple)                       # local, owned: a cell
    b = I[4]
    T = eltype(Cw)
    o, h = @inbounds(origins[b]), @inbounds(spacings[b])
    # The eight corners, owned vertices, whose matter flag is exactly 0 or 1, each with its
    # terms along the three directions, which the low face's corners add and the high
    # face's take away; `wide` with every term plain, for the atmosphere's `√γ`.
    c, wide = zero(SVector{NCV,T}), zero(SVector{NCV,T})
    Wc, Ww = zero(T), zero(T)
    nmatter, whole = 0, ORDER == 4
    for k in 0:1, j in 0:1, i in 0:1
        n = (I[1] + i, I[2] + j, I[3] + k)
        J = vertex_weight(geom, patches, o, h, n, b)
        q = J * read_cv(Cw, (n[1] + G[1], n[2] + G[2], n[3] + G[3]), b, T)
        c += q / 8
        Wc += J / 8
        wide += q / 8
        Ww += J / 8
        nmatter += q[CV_MATTER] > J / 2 ? 1 : 0
        ORDER == 4 || continue
        for d in 1:3
            Φ, ΦJ, Φ₀, ΦJ₀, plain = vertex_slope(Cw, geom, patches, o, h, n, b, d, q, J,
                                             T(atm_cons[U_D]), G)
            σ = (d == 1 ? i : d == 2 ? j : k) == 0 ? T(1 // 4) : -T(1 // 4)
            c += σ * Φ
            Wc += σ * ΦJ
            wide += σ * Φ₀
            Ww += σ * ΦJ₀
            whole &= plain
        end
    end
    c /= Wc
    wide /= Ww
    code = nmatter == 0 ? CELL_ATMOSPHERE : whole ? CELL_WIDE : CELL_CORNERS
    # The atmosphere's `√γ` is smooth whatever the matter beside the cell does.
    sg = wide[CV_SQRTG]
    @inbounds for v in 1:(U_E - 1)
        uU[I[1], I[2], I[3], v, b] = code == CELL_ATMOSPHERE ? sg * atm_cons[v] : c[v]
    end
    @inbounds for v in U_E:NU
        uU[I[1], I[2], I[3], v, b] = zero(T)         # no electric field
    end
    @inbounds kind[I[1], I[2], I[3], b] = Int32(code)
end

"""
    sampled_state!(u, p::MHDProblem, case::MHDCase, smp::VertexSample, t; order = 4)
        -> (; wide, corners, atmosphere)

The state vector `u` over `p`'s evolved sets from the sample, unified: the matter's
cell averages from the conserved state at the vertices (`src/sampled_start.jl`), and
`A = 0`, `Φ̃ = 0`, `E = 0`, no neutrinos. Returns how many cells, over every rank, took the
fourth-order average (`wide`), one with a term kept from the atmosphere or scaled
(`corners`, beside the surface), and the atmosphere. Their total is the trapezoid rule's
over the vertices, on a uniform mesh to round-off. `order = 2` takes the mean of a cell's
eight corners everywhere, for comparison.

Refused: a background field `𝔅̄`, a case whose potential is not zero at every point of the
potentials' sets (its boundary would hold a field the start does not have), and an
interior. Collective.
"""
function sampled_state!(u, p::MHDProblem{T,D}, case::MHDCase, smp::VertexSample, t;
                        order::Integer=4) where {T,D}
    order in (2, 4) || throw(ArgumentError(
        "a cell's average from the vertices is second order (its corners' mean) or " *
        "fourth (with its vertices' slopes); got order = $order."))
    forest = p.f.U.forest
    smp.M.forest === forest || throw(ArgumentError(
        "the sample is on another forest than the problem: make it again on this one."))
    smp.mesh == mesh_id(forest) || throw(ArgumentError(
        "the forest has been refined since the sample was made: make it again."))
    T(t) == smp.t || throw(ArgumentError(
        "the sample was made for t = $(smp.t), its background's time, and the start is at " *
        "t = $t."))
    p.interior === nothing || throw(ArgumentError(
        "a start from sampled data has no interior: a hole's interior is the case's own " *
        "solution, which the sample does not know."))
    iszero(p.𝔅̄) || throw(ArgumentError(
        "a start from sampled data has no magnetic field, and the problem has the " *
        "background field 𝔅̄ = $(Tuple(p.𝔅̄))."))
    backend = get_backend(p.f.U.work)
    case_potentials!(u, p, case_on(backend, case), t)
    amax = maximum(i -> mesh_mapreduce(abs, max, zero(T), p.sets[i], stateview(u, p.sets, i);
                                       primaries=false), SEG_A:SEG_Φ)
    amax == 0 || throw(ArgumentError(
        "a start from sampled data has no magnetic field, A = 0 and Φ̃ = 0, and the case's " *
        "potential is not zero (up to $amax), so its boundary would hold another one."))
    layout = geometry_layout(p.geometry)
    comps = [scalar_component(:D); vector_components(:S); scalar_component(:τ);
             scalar_component(:DYₑ); scalar_component(:Ds); scalar_component(:matter);
             scalar_component(:sqrtγ)]
    # The average reads one ghost. Across a kinked glue the fill's own stencils of width 4
    # reach one further where a ghost lies on a vertex plane to rounding (`Float32`).
    kinked = has_kinked_glue(layout)
    C = FieldSet{T}(forest, NCV; G=kinked ? 2 : 1, centering=vertexcentered(3),
                    components=comps, glue=kinked ? :interpolate : :copy, backend=backend)
    map_blocks!(vertex_cons_kernel!, C, C.work, smp.M.work, smp.Q.work, p.eos, smp.atm[1],
                smp.atm_cons, Val(C.G); workgroupsize=p.workgroupsize)
    hook = has_outer_face(geometry(T, layout), forest) ?
           metric_boundary(p.geometry, SampleExteriorAt(provider_on(backend, smp.background),
                                                        smp.atm_cons, smp.t)) : nothing
    # Point values of width 4, `Φ̃`'s: a ghost is needed to the average's own order.
    fill_ghosts!(C, GhostSchedule(C, default_ops_Φ(); atlas=layout); boundary=hook)
    uU = statearray(u, p.sets, SEG_U)
    N = forest.N
    kind = allocate(backend, Int32, (N, N, N, size(C.work, 5)))
    map_blocks!(sampled_average_kernel!, p.sets[SEG_U], uU, kind, C.work, smp.atm_cons,
                p.origins, p.spacings, p.geometry, p.patches, Val(C.G), Val(Int(order));
                workgroupsize=p.workgroupsize)
    p.neutrinos === nothing || fill!(statearray(u, p.sets, SEG_NU), 0)
    unify_state!(u, p)
    count(code) = Int(sum(kind .== Int32(code)))
    wide, corners, atmosphere = rank_sum(forest, (count(CELL_WIDE), count(CELL_CORNERS),
                                                  count(CELL_ATMOSPHERE)))
    return (; wide, corners, atmosphere)
end

"""
    initial_state!(u, p::MHDProblem, case::MHDCase, smp::VertexSample, t) -> u

The state at `t` from sampled data ([`sampled_state!`](@ref) at fourth order): what a script
that owns the time loop calls in the place of `initial_state!(u, p, case, t)`.
"""
function initial_state!(u, p::MHDProblem, case::MHDCase, smp::VertexSample, t)
    sampled_state!(u, p, case, smp, t)
    return u
end

# --- the reports --------------------------------------------------------------------

"""
    first_recovery(p::MHDProblem, u, t; metric = p.provider) -> NamedTuple

What the first recovery makes of the state `u` in the metric provider `metric` (a
[`VertexMetric`](@ref) in a coupled run), as the first step's limiter would write it,
without changing `u`: the cells sent to the `atmosphere`; of the others, those `floored` to
the table's cold edge (their energy lies below the coldest state of their density) and
those repaired in any `other` way; and the integrals of `√γ D` (`injected_D`) and `√γ τ`
(`injected_τ`) that writing the repaired states would add, with the floored cells' share of
the second, `floor_τ`. Clears `p`'s tallies. Collective.
"""
function first_recovery(p::MHDProblem{T}, u, t; metric=p.provider) where {T}
    P = update_primitives!(p, u, t; metric)
    A, S = EntropyEOS.FLAG_POL_ATMOSPHERE, EntropyEOS.FLAG_POL_S_FLOORED
    n(test) = mesh_mapreduce(x -> test(unsafe_trunc(UInt32, x)) ? 1 : 0, +, 0, P; vars=P_FLAGS)
    atmosphere = n(f -> f & A != 0)
    floored = n(f -> f & A == 0 && f & S != 0)
    other = n(f -> f & (A | S) == 0 && f & EntropyEOS.FLAG_POL_ANY != 0)
    clear_tally!(p)
    step_limit!(copy(u), p, t; metric)
    tally = ohm_tally(p)
    clear_tally!(p)
    return (; atmosphere, floored, other, tally.injected_D, tally.injected_τ,
            floor_τ=tally.s_floor_τ)
end

@kernel function mismatch_kernel!(δ, @Const(Qw), eos, ρ_min)
    I = @index(Global, NTuple)                       # local, owned
    b = I[4]
    q = ntuple(c -> @inbounds(Qw[I[1], I[2], I[3], c, b]), Val(NQV))
    T = eltype(δ)
    d = q[Q_RHO] > ρ_min ?
        EntropyEOS.evaluate(eos, q[Q_RHO], q[Q_S], q[Q_YE], T(NaN)).p / q[Q_P] - 1 : zero(T)
    @inbounds δ[I[1], I[2], I[3], 1, b] = d
    @inbounds δ[I[1], I[2], I[3], 2, b] = q[Q_RHO] > ρ_min ? q[Q_RHO] : zero(T)
end

"""
    pressure_mismatch(p::MHDProblem, smp::VertexSample; above = 0) -> (; max, mean, n)

How far the EOS's pressure at the start's `(ρ, s, Yₑ)` is from the sampled one,
`p_eos/p_sample − 1`, over the `n` vertices (each shared one once) with matter denser than
`above`: the value of largest magnitude, and the density-weighted mean of the magnitude. A
star whose EOS here is not the one its solver used starts this far out of equilibrium.
Needs `p_sample`. Collective.
"""
function pressure_mismatch(p::MHDProblem{T}, smp::VertexSample; above=0) where {T}
    d = FieldSet{T}(smp.Q.forest, 2; G=0, centering=vertexcentered(3),
                    components=[scalar_component(:δ); scalar_component(:ρ)],
                    glue=smp.Q.glue, backend=get_backend(smp.Q.work))
    map_blocks!(mismatch_kernel!, d, d.work, smp.Q.work, p.eos, max(smp.atm[1], T(above)))
    big(a, b) = abs(b) > abs(a) ? b : a
    δ = mesh_mapreduce(identity, big, zero(T), d; vars=1, primaries=true)
    missing_p = mesh_mapreduce(!isfinite, |, false, d; vars=1, primaries=true)
    missing_p && throw(ArgumentError(
        "pressure_mismatch needs the data's own pressure at every vertex with matter " *
        "(`p_sample`, finite and positive)."))
    n = mesh_mapreduce(x -> x > 0 ? 1 : 0, +, 0, d; vars=2, primaries=true)
    ρ = mesh_mapreduce(identity, +, zero(T), d; vars=2, primaries=true)
    d.work .= abs.(d.work)
    w = view(d.work, :, :, :, 1:1, :)
    w .*= view(d.work, :, :, :, 2:2, :)
    Σ = mesh_mapreduce(identity, +, zero(T), d; vars=1, primaries=true)
    return (; max=δ, mean=n == 0 ? zero(T) : Σ / ρ, n)
end

# --- the case ------------------------------------------------------------------------

"""
    SampledExterior{T}

The matter of a [`sampled_case`](@ref): the atmosphere `(ρ, s, Yₑ)` at rest, everywhere.
"""
struct SampledExterior{T}
    ρ::T
    s::T
    Yₑ::T
end

@inline function wave_fields(w::SampledExterior, x::SVector{3,T}, t::T) where {T}
    z = zero(SVector{3,T})
    return w.ρ, z, w.s, w.Yₑ, z, z
end

@inline wave_potential(::SampledExterior, x::SVector{3,T}, t::T) where {T} =
    zero(SVector{3,T}), zero(T)

"""
    sampled_case([T]; eos, proj, pol, Yₑ_atm, provider, extents, roots = 1, layout = nothing)

The [`MHDCase`](@ref) of a run that starts from sampled data and so has no solution of its
own: what its outer boundary holds is the atmosphere at rest, of electron fraction `Yₑ_atm`,
in the metric `provider`, the background the sample is blended into. No field
(`IdealConductor`, a static zero potential). `eos`, `proj` and `pol` are the case's
([`recovery_options`](@ref) for an ideal gas; `default_projection` and a `PolicyOptions`
for a table, as [`tabulated_tov_case`](@ref) has them). Its own `initial_state!` is the
atmosphere; the data come from a [`VertexSample`](@ref).
"""
function sampled_case(::Type{T}=Float64; eos, proj, pol, Yₑ_atm, provider::MetricProvider,
                      extents, roots=1, layout=nothing) where {T}
    w = SampledExterior{T}(atmosphere_prim(eos, proj, pol, T(Yₑ_atm))...)
    return MHDCase(T, Val(3); fields=WaveFields(w), potential=WavePotential(w), eos, proj, pol,
                   model=IdealConductor(), provider, periodic=false, extents, roots,
                   static_potential=true, layout)
end
