# The binary neutron star at t = 0: its meshes, the two packages' problems on one, and the
# start of both from one sample of FUKA's solution ("Binary neutron stars from FUKA" in
# `CODE.md`). The coupled loop's callbacks (`metric_at`, `matter`, `f_exp!`, …) are
# `coupled/tov_coupled.jl`'s, included here: nothing in them knows which star they run.

include(joinpath(@__DIR__, "..", "coupled", "tov_coupled.jl"))
include(joinpath(@__DIR__, "far_field.jl"))
using TreeMultiPatch: ThirteenPatchBall
const E = MHD.EntropyEOS

# --- the meshes ------------------------------------------------------------------------

"""
    BinaryMesh(; ball, grading = nothing, N, boxes, blend)

A thirteen-patch ball `(Lc, Rm, R1, (n, m, m′))` with its outer shells' `grading`, `N` cells
a block, `boxes[ℓ] = (ax, ay, az)` the half-widths of the box whose leaves are refined to
level `ℓ` (a leaf that meets it is refined whole, so what is refined is the box rounded
outward to its parents' blocks), and `blend = (r₀, r₁)`.
"""
Base.@kwdef struct BinaryMesh
    ball::Tuple{Float64,Float64,Float64,NTuple{3,Int}}
    grading::Union{Nothing,NTuple{2,Float64}} = nothing
    N::Int
    boxes::Vector{NTuple{3,Float64}}
    blend::NTuple{2,Float64}
end

cube(a) = (float(a), float(a), float(a))

# `target` and `smoke` are the design's. `laptop` keeps the cube ±60 and refines boxes about
# the pair instead of whole cubes: `h = 12/N` in ±36 and `6/N` in ±24 × ±12 × ±12, which
# holds both stars (`|x| = 7.9 … 22.6`, `|y| < 7.4`). `N = 10`, the least that `Mv`'s four
# ghosts allow, and `12` are its two resolutions.
const MESHES = Dict(
    "target" => BinaryMesh(; ball=(60, 128, 4500, (6, 1, 6)), grading=(200, 0.7), N=20,
                           boxes=[cube(39), cube(25)], blend=(400, 800)),
    "smoke" => BinaryMesh(; ball=(60, 128, 400, (6, 2, 3)), grading=(200, 0.7), N=10,
                          boxes=[cube(39), cube(25)], blend=(200, 350)),
    "wide" => BinaryMesh(; ball=(60, 128, 4500, (6, 2, 6)), grading=(200, 0.7), N=10,
                         boxes=[cube(39), cube(25)], blend=(400, 800)),
    "laptop" => BinaryMesh(; ball=(60, 128, 200, (5, 2, 1)), N=10,
                           boxes=[cube(30), (23, 8, 8)], blend=(130, 190)))

with_cells(m::BinaryMesh, N) = BinaryMesh(; m.ball, m.grading, N, m.boxes, m.blend)

# The ball, its parameters in the run's float type as TreeGH's kernels need them.
layout(m::BinaryMesh) = ThirteenPatchBall(m.ball...; m.grading)
layout(::Type{T}, m::BinaryMesh) where {T} = ThirteenPatchBall{T}(layout(m))

"""
    binary_forest([T], mesh; comm = nothing)

The mesh's forest: the layout's, with the boxes refined in its cube, level by level.
"""
function binary_forest(::Type{T}, mesh::BinaryMesh; comm=nothing) where {T}
    l = layout(T, mesh)
    forest = TreeMultiPatch.layout_forest(T, l; mesh.N, comm)
    for (ℓ, a) in enumerate(mesh.boxes)
        ks = [k for k in forest.leaves if level(k) < ℓ && meets_box(T, forest, l, k, a)]
        foreach(k -> MHD.check_box_block(forest, k, maximum(a)), ks)
        refine!(forest, ks)
        balance!(forest)
    end
    return forest
end
binary_forest(mesh::BinaryMesh; kw...) = binary_forest(Float64, mesh; kw...)

# Whether leaf `k` is in the cube and meets the box of half-widths `a` about the origin.
function meets_box(::Type{T}, forest, l, k, a) where {T}
    TreeAMR.patch(forest, k) == 1 || return false
    o, s = TreeMultiPatch.affine_map(l, 1)
    e = block_extent(T, forest, k)
    return all(d -> o[d] + s * e[d][1] < a[d] && o[d] + s * e[d][2] > -a[d], 1:3)
end

# --- the equation of state and the case ---------------------------------------------------

const DD2 = "Hempel_DD2EOS_rho234_temp180_ye60_version_1.1_20120817.h5"

"""
    cold_table(file) -> (; eos, thermo)

A stellarcollapse table in geometric units, and `ρ -> (s, Yₑ)` on its cold β-equilibrium
slice (`cold_beta_state`), the only thermodynamics the start has.
"""
function cold_table(file::AbstractString)
    isfile(file) || throw(ArgumentError(
        "there is no table at $file; ENTROPYEOS_TABLE_DIR names the directory of the tables."))
    t = E.read_stellarcollapse(file)
    e = E.build_eos(t, E.BuildOptions(; m_B_table_g=E.M_AMU_G))
    eos = MHD.GeometricEOS(E.EOSTableView(e); density=MHD.MSUN_DENSITY_CGS)
    return (; eos, thermo=MHD.cold_beta_state(E.cold_beta_slice(t, e)))
end
dd2() = cold_table(joinpath(get(ENV, "ENTROPYEOS_TABLE_DIR", ""), DD2))

"""
    binary_case([T], mesh, far::FarField, table; ρ_min)

The binary's `MHDCase`: beyond the start its only analytic content is what the sphere holds,
the atmosphere at `ρ_min` on the slice, at rest in the metric `far`.
"""
function binary_case(::Type{T}, mesh::BinaryMesh, far::FarField, table; ρ_min) where {T}
    R = mesh.ball[3]
    eos = T === Float64 ? table.eos : E.narrow(table.eos, T)
    return MHD.sampled_case(T; eos, proj=E.default_projection(eos, T(ρ_min)),
                            pol=E.PolicyOptions{T}(), Yₑ_atm=table.thermo(ρ_min)[2],
                            provider=MHD.Analytic(far), extents=ntuple(_ -> (-R, R), Val(3)),
                            layout=layout(T, mesh))
end

# --- the problems -------------------------------------------------------------------------

"""
    binary_problems([T], mesh, far, table; ρ_min = 1e-12, M★, …) -> (; p, u, case, forest, sets)

Both packages' problems on the mesh, and an unset state vector: `problems` of
`coupled/tov_coupled.jl` for the binary, whose `p` its callbacks take. TreeGH runs with
`H ≡ 0` and its momentum from `C_a = 0` (`momentum = :gauge`), about the background `far`,
damped at `γ0 = γ0M/M★` with `M★` one star's mass. `forest` is a checkpoint's.
"""
function binary_problems(::Type{T}, mesh::BinaryMesh, far::FarField, table; ρ_min=1e-12, M★,
                         limiter=:ppm, q=4, γ0M=1 // 10, γ2=0, backend=CPU(), comm=nothing,
                         forest=nothing) where {T}
    far = FarField(T(far.M), T.(far.P); far.rc)
    case = binary_case(T, mesh, far, table; ρ_min)
    l = case.layout
    forest === nothing && (forest = binary_forest(T, mesh; comm))
    ghcase = GH.ball_case(T, far; layout=l, ε_KO=T(1 // 2), γ0=T(γ0M) / T(M★), γ2=T(γ2),
                          gauge_source=GH.ZeroGaugeSource(T), momentum=:gauge)
    gh = GH.GHProblem(forest, ghcase; q, layout=l, backend)
    mhd = MHD.MHDProblem(MHD.mhd_fields(T, forest; backend, layout=l), case; limiter)
    vm = MHD.VertexMetricSet(T, forest; boundary=case.provider, backend, layout=l)
    sets = (GH.evolved_sets(gh)..., MHD.evolved_sets(mhd)...)
    u = statevector(sets)
    s = segments(sets)
    # Every hook of a fill reads the far field, which stands still, and `H ≡ 0`.
    p = (; gh, mhd, vm, am=MHD.adm_matter_set(mhd), s, key=FillKey(u, s[1]; static=true))
    return (; p, u, case, forest, sets)
end
binary_problems(mesh::BinaryMesh, a...; kw...) = binary_problems(Float64, mesh, a...; kw...)

"FUKA's columns as `VertexSample` takes them; the pressure only to be compared with."
vertex_data(c) = (; α=c.alpha, β=(c.betax, c.betay, c.betaz),
                  γ=(c.gxx, c.gxy, c.gxz, c.gyy, c.gyz, c.gzz),
                  K=(c.kxx, c.kxy, c.kxz, c.kyy, c.kyz, c.kzz), ρ=c.rho,
                  v=(c.velx, c.vely, c.velz), p_sample=c.press)

"""
    binary_start!(run, table, pts, columns; r₀, order = 4) -> (; sample, cells)

The state of `run` ([`binary_problems`](@ref)) at `t = 0` from the solver's `columns` at
`pts = sample_points(run.p.mhd; r₁)`, blended into the far field over `[r₀, r₁]`: TreeGH's
data and the matter's from the one sample. FUKA's shift is kept; `s` and `Yₑ` are the cold
slice's at FUKA's `ρ`; `order` is `sampled_state!`'s, the cell averages'.
"""
function binary_start!(run, table, pts, columns; r₀, order=4)
    (; p, u, case) = run
    t = zero(eltype(u))
    sample = MHD.VertexSample(p.mhd, case, pts, t; vertex_data(columns)..., table.thermo, r₀)
    forget_fill!(p)
    GH.initial_state!(view(u, p.s[1]), p.gh, sample, t)
    cells = MHD.sampled_state!(view(u, p.s[2]), p.mhd, case, sample, t; order)
    return (; sample, cells)
end

# --- the start as a checkpoint ------------------------------------------------------------

"""
    binary_recipe(mesh, far, facts; source, ρ_min) -> NamedTuple

What a start is made of, which its checkpoint holds: a run builds its problems from it.
`facts` are the solution's `(; centres, R★, M★, mb, Ω)` (`solution_facts`).
"""
function binary_recipe(mesh::BinaryMesh, far::FarField, facts; source, ρ_min)
    return MHD.checkpoint_recipe(; mesh=(; mesh.ball, grading=something(mesh.grading, ()),
                                         mesh.N, boxes=Tuple(mesh.boxes), mesh.blend),
                                 far=(; far.M, P=Tuple(far.P), far.rc), source=String(source),
                                 ρ_min, facts)
end

"""
    save_start(path, run, recipe; t = 0, chunk = 0, steps = 0, state = (;))

The coupled state as a checkpoint: TreeGRRMHD's `save_run` with TreeGH's set beside the
matter's, as `coupled/tov_coupled_study.jl` writes its own. A start is chunk 0; `state` is what a run
keeps besides (`bns.jl`'s series), plain data.
"""
save_start(path, run, recipe; t=0.0, chunk=0, steps=0, state=(;)) =
    MHD.save_run(path, run.p.mhd, view(run.u, run.p.s[2]); recipe,
                 extra=("TreeGH.U" => (run.p.gh.U, view(run.u, run.p.s[1])),),
                 run=(; t, chunk, steps, state))

"""
    resume_binary(path, table; backend = CPU(), comm = nothing, …) -> (; p, u, case, forest, sets, t, chunk, steps, state, mesh, recipe)

The run a checkpoint of [`save_start`](@ref) holds, at any rank count: no FUKA, no sample.
Its mesh and far field are the recipe's.
"""
function resume_binary(path, table; backend=CPU(), comm=nothing, kw...)
    ck = MHD.load_run(path; backend, comm)
    r = ck.recipe
    m = r.mesh
    mesh = BinaryMesh(; m.ball, grading=isempty(m.grading) ? nothing : m.grading, m.N,
                      boxes=collect(m.boxes), m.blend)
    far = FarField(r.far.M, SMatrix{3,3}(r.far.P); r.far.rc)
    run = binary_problems(eltype(ck.states["U"]), mesh, far, table; r.ρ_min, r.facts.M★, backend,
                          comm, ck.forest, kw...)
    MHD.restore_run!(view(run.u, run.p.s[2]), run.p.mhd, ck)
    copyto!(view(run.u, run.p.s[1]), ck.states["TreeGH.U"])
    return (; run..., mesh, recipe=r, ck.run.t, ck.run.chunk, ck.run.steps, ck.run.state)
end
