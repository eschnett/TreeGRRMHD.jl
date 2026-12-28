# Step 11 (rung 5): the coupled TOV star's studies, for `CODE.md`'s tables ("Validation
# ladder" 5): one run per invocation through `tov_coupled.jl`'s problem and callbacks, every
# `chunk` the central density, TreeGH's matter-corrected constraints inside the star
# (`r < 6`, away from the surface at `R̄ = 8.1`) and outside it (`r ≥ 10`), and what the
# reset injected; at the end the rest mass against the injection. The mode frequencies come
# from the series by `bin/tov_modes.jl ref=coupled`. Checkpointed, for pre-emptible queues.
#
#     julia --project=coupled -t T coupled/tov_coupled_study.jl [key=value...]
#
# Keys: `N` (16), `levels` (1), `L` (24), `roots` (4), `t_end` (200), `chunk` (the sampling
# interval, 1), `limiter` (`ppm`), `cfl_gh` (TreeGH's CFL factor, 1/2), `γ0M` and `γ2`
# (TreeGH's damping, `γ0 = γ0M/M`; 1/10 and 0), `δv` (the star's initial velocity along its
# coupled radial modes, the amplitudes of F, H1 and H2 in `ρ_c/ρ_c`, `δv=a₁,a₂,a₃`;
# `tov_case`; none), `order` (the matter's transfer to the vertices, 2 or 4; 4), `ρ_min`
# (the atmosphere's density; 1e−12), `out` (the series,
# `t ρ_c ‖ℋ‖₂in ‖ℳ‖₂in ‖ℋ‖₂out ‖ℳ‖₂out injected_D steps ΔM resets injected_τ` per chunk:
# the injections, the reset's writes and `steps` since `t = 0`, `ΔM` the rest mass's change),
# `checkpoint` (a file, or a directory holding it as `state.h5`, as SimLaunch's restarts
# give one, saved every `every` chunks, default 20, and resumed from if it exists; TreeAMR's
# checkpoint through `MHD.save_run` with TreeGH's set beside the matter's, readable at any
# rank count), `mpi` (`false`; `true` over `MPI.COMM_WORLD` under `mpiexec`, rank 0
# writing; `bin/mpi.jl`, "Running distributed" in `CODE.md`), and *(added in step 13)* `table` (`dd2`, `sfho`: the star on that table in cold
# β-equilibrium, read from `ENTROPYEOS_TABLE_DIR`) with `ρ_c` (its central density,
# geometric). The series then gains four columns: `ΔDYₑ injected_DYₑ s_floors s_floor_τ`,
# the change of the total `D Yₑ`, the reset's injection into it, and its entropy floors
# outside the atmosphere with their `τ`, since `t = 0`. *(Added in step 20)* `s` (the hot
# star's entropy per baryon, `tabulated_tov_case`; none, the cold star) and `neutrinos`
# (`false`; `true`: `RJS96Rates` on the table's composition, `M0Leakage` about the centre
# with `r_core = 1`, whose stress-energy does not reach TreeGH); the series then gains two
# columns, the neutrinos' total energy `Σ𝓔` and lepton number's change net of the reset,
# `ΔDYₑ + N_e − N_ē − injected_DYₑ`. *(Added in step 21)* `study(; neutrinos)` also takes an
# `M0Leakage`, used as given on any star, the polytrope included (the coupled MPI test's
# gray rates); the command line's `neutrinos` is the Boolean. *(Added in step 30, rung P6)*
# `ball=Lc,Rm,R1,n,m,m′` (none, the brick): the run on TreeGH's thirteen-patch ball, its
# cube `[−Lc, Lc]³` of `n³` roots with the star's boxes, `L` and `roots` not read, the
# layout in the checkpoint's recipe; `grading=Rg,β` its outer shells' grading. Every series
# gains two columns, `‖ℋ‖₂band ‖ℳ‖₂band` over `10 ≤ r ≤ 96`, the band the ball and the
# `L = 96` brick share, and then the same pair over `10 ≤ r ≤ R` for each `R` of `BANDS`, 90,
# 80, 70, 60 and 50, short of the ball's sphere at 96; on a ball the summary's `h` is
# TreeGH's `dt_spacing`. `gauge` (`frozen`, the default; `background`, `harmonic`, `damped`,
# `harmonic_damped`) with `σ_g`, `t_0` and `A_DH` is TreeGH's gauge, as `problems` in
# `tov_coupled.jl` takes them. Every series then has two columns that say how far the gauge
# has moved the slicing and the coordinates: `α_c`, the central lapse, and `r_half`, the
# coordinate `x` along `+x` where `ρ` falls to `ρ_c/2`. *(Added in step 36, the moving star)*
# `chart` (`isotropic`, `harmonic`), `offset=x,y,z` and `velocity=vx,vy,vz` are the star's,
# as `problems` takes them, `half_width` its boxes' about its path to `t_end`. Every series
# ends in seven more columns: `x̄ ȳ z̄`, the centre of rest mass; `ρ_x`, the density at the
# star's nominal position `offset + velocity t`; `‖e‖₂ ‖e‖∞`, TreeGH's error norms over the
# whole domain; and `e_D`, the matter's relative L1 error of `D` inside the star; the
# errors against the exact star at `t`, `NaN` where the run has none (`has_reference`).
#
# **Centred on the star.** For a star with an `offset` or a `velocity`, "inside" (`r < 6`),
# "outside" (`r ≥ 10`) and the bands are measured from its nominal position, and `α_c` and
# `r_half` are interpolated there and along the ray in `+x` from there. `ρ_c` is every
# star's the largest density of a cell, which follows the star, but falls and rises as the
# centre passes between cells, by 0.35% at `h = 0.6` along an axis; `ρ_x` does not, and is
# the number to compare a moving star's with a star's at rest at the same `h`. Both are
# below the star's own `ρ_c` by `O(h²)`, since `ρ` is recovered from cell averages.

include(joinpath(@__DIR__, "tov_coupled.jl"))
include(joinpath(@__DIR__, "..", "bin", "tables.jl"))
include(joinpath(@__DIR__, "..", "bin", "mpi.jl"))
using StaticArrays: SVector
using KernelAbstractions: allocate, get_backend

# The band outside the star that the ball of rung P6 and the `L = 96` brick share,
# `10 ≤ r ≤ 96` (step 30): "outside" runs to each domain's own edge, a sphere or a cube. The
# band ends on the ball's sphere, where its Dirichlet data sit and the brick has none, so the
# series also has the bands that stop short of it, `10 ≤ r ≤ R` for each `R` of `BANDS`.
const BAND_R = 96
const BANDS = (90, 80, 70, 60, 50)

# The lapse at the vertex nearest the centre, from `Mv` as `metric_at` last filled it. A
# host loop over the owned vertices' physical positions, on a ball the shells' through the
# atlas; over MPI ranks the nearest of every rank's, the first in curve order where several
# are as near.
function central_lapse(vm)
    M = MHD.hostcopy(vm.M)
    T = eltype(M.work)
    o, hs, pa = Array(vm.origins), Array(vm.spacings), MHD.host_patches(vm)
    near = (T(Inf), T(NaN))                          # (r², α)
    for b in 1:nblocks(M), I in CartesianIndices(ntuple(_ -> M.forest.N, Val(3)))
        n = Tuple(I)
        r² = sum(abs2, MHD.point_position(vm.geometry, pa, o[b], hs[b], n, Val((1, 1, 1)), b))
        r² < near[1] && (near = (r², M.work[(n .+ M.G)..., MHD.M_ALPHA, b]))
    end
    return MHD.rank_reduce((a, b) -> b[1] < a[1] ? b : a, vm.M, near)[2]
end

# The coordinate `x` where `ρ`, going out along `+x` from the centre, first falls to `ρ_c/2`,
# linear between the cells of the row next to the axis (`y` and `z` half a cell off it);
# `NaN` where it does not. From the recovered `P`, on the blocks with Cartesian cells: a
# brick's all, on a ball the cube's, which holds the star. Every rank's cells of the row are
# gathered before the crossing is looked for: it can lie between two ranks' cells.
function half_radius(mhd, ρ_c)
    P = MHD.hostcopy(mhd.f.P)
    T = eltype(P.work)
    o, hs, pa = Array(mhd.origins), Array(mhd.spacings), MHD.host_patches(mhd)
    row = Tuple{T,T}[]
    for b in 1:nblocks(P)
        MHD.brick_block(mhd.geometry, pa, b) || continue
        h = hs[b]
        for I in CartesianIndices(ntuple(_ -> P.forest.N, Val(3)))
            n = Tuple(I)
            x = MHD.point_position(mhd.geometry, pa, o[b], h, n,
                                   Val(MHD.cell_staggers(Val(3))), b)
            x[1] > -h / 4 && all(e -> -h / 4 < x[e] < 3h / 4, 2:3) &&
                push!(row, (x[1], P.work[(n .+ P.G)..., MHD.P_RHO, b]))
        end
    end
    row = sort!(MHD.gather_cells(mhd, row))
    for ((x0, ρ0), (x1, ρ1)) in zip(row, Iterators.drop(row, 1))
        ρ0 ≥ ρ_c / 2 > ρ1 && return x0 + (ρ0 - ρ_c / 2) / (ρ0 - ρ1) * (x1 - x0)
    end
    return T(NaN)
end

# Variable `v` of the set `fs`, whose ghosts are filled, at the physical points `xs`, by
# TreeAMR's four-point Lagrange interpolation, on a ball through its atlas. Collective over
# MPI ranks: every rank asks for the same points.
function at_points(fs, v, xs, layout)
    T = eltype(fs.work)
    pts = copyto!(allocate(get_backend(fs.work), SVector{3,T}, length(xs)), xs)
    return vec(Array(interpolate(fs, pts, Lagrange(4); vars=v:v, atlas=layout).values))
end

# `half_radius` about the star's position `x`, where the row beside the axis is no longer
# half a cell off it: along the ray in `+x`, on points `R̄/64` apart out to the surface, where
# `ρ` first falls to half of `ρ_x`, its value at `x`.
function half_radius(mhd, star, x, ρ_x)
    T = eltype(x)
    R̄ = T(MHD.star_metric(star.fields.w).R̄)
    rs = [R̄ * k / 64 for k in 0:64]
    ρ = at_points(mhd.f.P, MHD.P_RHO, [x + SVector(r, zero(T), zero(T)) for r in rs],
                  star.layout)
    k = findfirst(k -> ρ[k] ≥ ρ_x / 2 > ρ[k + 1], 1:64)
    k === nothing && return T(NaN)
    return rs[k] + (ρ[k] - ρ_x / 2) / (ρ[k] - ρ[k + 1]) * (rs[k + 1] - rs[k])
end

# Whether the case's star is an exact solution of the run at every `t`, a reference for its
# errors: unperturbed, without neutrinos, and in a gauge its coordinates satisfy.
has_reference(star, gauge, δv, nu) =
    nu === nothing && all(iszero, δv) &&
    (gauge in (:frozen, :background) ||
     gauge === :harmonic && MHD.star_metric(star.fields.w) isa MHD.HarmonicTOVMetric)

# The state's errors against the exact star at `t`: TreeGH's norms of `h` and `Π` together,
# and `Σ |D − D★| V / Σ D★ V` over the cells inside the star, those whose exact `D★` is more
# than `10⁻⁶` of its largest. It evaluates the exact state into the packages' diagnostics, so
# it comes last of a row's numbers.
function exact_errors(p, u, t, star)
    T = eltype(u)
    e = GH.error_norms(GH.gh_error!(p.gh, view(u, p.s[1]), t))
    mhd = p.mhd
    U = mhd.sets[MHD.SEG_U]
    D(seg, v) = selectdim(statearray(seg, U), 4, v)
    um = view(u, p.s[2])
    ref = copy(stateview(MHD.exact_state(mhd, star, t), mhd.sets, MHD.SEG_U))
    cut = T(1e-6) * mesh_mapreduce(identity, max, zero(T), U, ref; vars=MHD.U_D)
    # The error into the next variable's slot of the copy, both zero outside the star.
    D(ref, MHD.U_S) .= ifelse.(D(ref, MHD.U_D) .> cut,
                               abs.(D(stateview(um, mhd.sets, MHD.SEG_U), MHD.U_D) .-
                                    D(ref, MHD.U_D)), zero(T))
    D(ref, MHD.U_D) .= ifelse.(D(ref, MHD.U_D) .> cut, D(ref, MHD.U_D), zero(T))
    w = MHD.cell_weighted(mhd, U, ref)
    total(v) = mesh_mapreduce(identity, +, zero(T), U, w; vars=v,
                              weight=k -> MHD.geometry_spacing(mhd.geometry, T, U.forest,
                                                               k)^3)
    return (; err_l2=e.err_l2, err_linf=e.err_linf, err_D=total(MHD.U_S) / total(MHD.U_D))
end

# A row's numbers. `star` is the case, about whose star's position at `t` the regions are
# centred; `nothing` is a star at the origin, without the numbers that need the case.
# `reference`: whether the case is the run's exact solution.
function study_norms(p, u, t, star=nothing; reference=false)
    T = eltype(u)
    w = star === nothing ? nothing : star.fields.w
    x = w === nothing ? zero(SVector{3,T}) : SVector{3,T}(MHD.star_position(w, t))
    metric = metric_at(p, u, t)
    # A star at rest at the origin keeps the numbers of a mesh symmetric about it.
    placed = w isa MHD.MovingStar
    α_c = placed ? only(at_points(p.vm.M, MHD.M_ALPHA, [x], star.layout)) :
          central_lapse(p.vm)
    ρ_c = MHD.central_density(p.mhd, view(u, p.s[2]), t; metric)   # prepares the matter
    ρ_x = star === nothing ? T(NaN) :
          only(at_points(p.mhd.f.P, MHD.P_RHO, [x], star.layout))
    r_half = placed ? half_radius(p.mhd, star, x, ρ_x) : half_radius(p.mhd, ρ_c)
    m = matter(p)
    c(lo, hi) = GH.constraint_norms(p.gh, view(u, p.s[1]), t; matter=m,
                                    mask=GH.ShellMask(x, T(lo), T(hi)))
    ci, co, cb = c(0, 6), c(10, 1000), c(10, BAND_R)
    cs = map(R -> c(10, R), BANDS)
    _, x̄ = MHD.rest_mass_center(p.mhd, view(u, p.s[2]))
    e = reference ? exact_errors(p, u, t, star) :
        (; err_l2=T(NaN), err_linf=T(NaN), err_D=T(NaN))
    forget_fill!(p)                                  # TreeGH was prepared by another verb
    mom(x) = sqrt(sum(abs2, x.mom_l2))
    # One scalar field a number (`ham_b90`, `mom_b90`, …), as the checkpoint keeps the rows.
    names = Tuple(Symbol(k, "_b", R) for R in BANDS for k in ("ham", "mom"))
    bands = NamedTuple{names}(Tuple(x for c in cs for x in (c.ham_l2, mom(c))))
    return (; ρ_c, ham_in=ci.ham_l2, mom_in=mom(ci), ham_out=co.ham_l2, mom_out=mom(co),
            ham_band=cb.ham_l2, mom_band=mom(cb), bands..., α_c, r_half, x̄=x̄[1], ȳ=x̄[2],
            z̄=x̄[3], ρ_x, e...)
end

# A checkpoint's boxes hold the path to the `t_end` they were made for. A run extended beyond
# it is the run that never stopped only on the mesh that run would have, so a moving star's
# restart on another mesh is refused; boxes wide enough for both paths are one mesh.
function check_path_boxes(forest::Forest{3,T}, star; N, levels, half_width, t_end) where {T}
    all(iszero, MHD.star_velocity(star.fields.w)) && return nothing
    forest.leaves == star_forest(T, star; N, levels, half_width, t_end).leaves ||
        throw(ArgumentError(
            "the checkpoint's boxes are not those of the star's path to t_end = $t_end; " *
            "start again with that t_end, or with a `half_width` whose boxes hold both " *
            "paths."))
    return nothing
end

function study(T=Float64; N=16, levels=1, L=24, roots=4, t_end=200, chunk=1, limiter=:ppm,
               cfl_gh=T(1 // 2), γ0M=1 // 10, γ2=0, δv=(0, 0, 0), order=4, ρ_min=1e-12,
               out=nothing, checkpoint=nothing, every=20, table=nothing, ρ_c=nothing,
               s=nothing, neutrinos=false, comm=nothing, ball=nothing, grading=nothing,
               gauge=:frozen, σ_g=20, t_0=0, A_DH=1, chart=:isotropic, offset=(0, 0, 0),
               velocity=(0, 0, 0), half_width=nothing)
    # Rung P6 (step 30): `ball = (Lc, Rm, R1, n, m, m′)` is TreeGH's thirteen-patch ball,
    # `grading = (Rg, β)` its outer shells' (TreeMultiPatch's).
    layout = ball === nothing ? nothing :
             TreeMultiPatch.ThirteenPatchBall(T(ball[1]), T(ball[2]), T(ball[3]),
                                              Int.((ball[4], ball[5], ball[6]));
                                              grading=grading === nothing ? nothing :
                                                      (T(grading[1]), T(grading[2])))
    nu = neutrinos isa MHD.M0Leakage ? neutrinos : nothing
    nu === nothing && neutrinos !== true || all(iszero, velocity) || throw(ArgumentError(
        "the neutrinos' optical depth is measured from a fixed centre, and this star moves " *
        "(velocity = $(Tuple(velocity)))."))
    place = (; chart, offset=Tuple(offset), velocity=Tuple(velocity))
    case = if table === nothing
        (s === nothing && neutrinos !== true) ||
            error("tov_coupled_study.jl: `s` and `neutrinos=true` need a table")
        nothing
    else
        d = load_table(table)
        if neutrinos === true
            E = MHD.EntropyEOS
            cv = E.CompositionView(E.CompositionTable(d.table, d.eos))
            units = MHD.EOSUnits(E.EOSTableView(d.eos); density=MHD.MSUN_DENSITY_CGS)
            nu = MHD.M0Leakage(MHD.RJS96Rates(T, units, d.eos, cv); composition=cv,
                               center=Float64.(place.offset), r_core=1.0)
        end
        MHD.tabulated_tov_case(T; d.table, d.eos, ρ_c, ρ_min, s, L, roots, place...)
    end
    # A directory (SimLaunch's `ck/`, `mutable_restarts`) holds the checkpoint as a file;
    # whether to resume is rank 0's view of it, the rank that reads its index.
    checkpoint !== nothing && isdir(checkpoint) && (checkpoint = joinpath(checkpoint, "state.h5"))
    resume = checkpoint !== nothing && MHD.rank_reduce((a, b) -> a, comm, isfile(checkpoint))
    recipe = MHD.checkpoint_recipe(; T, N, levels, L, roots, chunk=T(chunk), limiter,
                                   cfl_gh=T(cfl_gh), γ0M, γ2, δv, order, ρ_min, table, ρ_c)
    # The neutrinos' keys only where they are, so that an older checkpoint keeps its recipe.
    s === nothing || (recipe = merge(recipe, MHD.checkpoint_recipe(; s)))
    nu === nothing ||
        (recipe = merge(recipe, MHD.checkpoint_recipe(; neutrinos=MHD.neutrino_recipe(nu))))
    # The layout by value, as `evolve!`'s recipe holds it: a restart on another is refused.
    layout === nothing || (recipe = merge(recipe, MHD.checkpoint_recipe(; layout)))
    # The gauge's keys only where it is not the default, for the older checkpoints likewise.
    gauge === :frozen || (recipe = merge(recipe, MHD.checkpoint_recipe(;
        gauge, σ_g=T(σ_g), t_0=T(t_0), A_DH=T(A_DH))))
    # The star's chart, place and motion likewise, and its boxes' width.
    chart === :isotropic || (recipe = merge(recipe, MHD.checkpoint_recipe(; chart)))
    all(iszero, offset) ||
        (recipe = merge(recipe, MHD.checkpoint_recipe(; offset=T.(place.offset))))
    all(iszero, velocity) ||
        (recipe = merge(recipe, MHD.checkpoint_recipe(; velocity=T.(place.velocity))))
    half_width === nothing ||
        (recipe = merge(recipe, MHD.checkpoint_recipe(; half_width=T(half_width))))
    ck = resume ? MHD.load_run(checkpoint; comm) : nothing
    ck === nothing || MHD.check_recipe(ck.recipe, recipe)
    (; p, u, star, forest) = problems(T; N, levels, L, roots, limiter, γ0M, γ2, δv, order, ρ_min,
                                case, comm, forest=ck === nothing ? nothing : ck.forest,
                                neutrinos=nu, layout, gauge, σ_g, t_0, A_DH, half_width,
                                t_end, (case === nothing ? place : (;))...)
    ck === nothing || check_path_boxes(forest, star; N, levels, half_width, t_end)
    reference = has_reference(star, gauge, δv, nu)
    norms(p, u, t) = study_norms(p, u, t, star; reference)
    root = MHD.isroot(comm)
    tot0 = MHD.conserved_totals(p.mhd, view(u, p.s[2]))
    M0, Y0 = tot0[MHD.U_D], tot0[MHD.U_DYE]
    cfl_mhd = T(MHD.default_cfl(limiter))
    t_end, chunk = T(t_end), T(chunk)
    nchunks = MHD.chunk_count(t_end, chunk)
    t, integ, steps, injected, c0 = zero(T), nothing, 0, zero(T), 0
    resets, injected_τ = 0, zero(T)
    injY, floors, floorτ = zero(T), 0, zero(T)
    rows = Any[]
    if ck !== nothing
        # The matter's five sets and TreeGH's, on the checkpoint's forest.
        MHD.restore_run!(view(u, p.s[2]), p.mhd, ck)
        copyto!(view(u, p.s[1]), ck.states["TreeGH.U"])
        s = ck.run
        c0, t, steps, injected = s.c, T(s.t), s.steps, T(s.injected)
        resets, injected_τ = s.resets, T(s.injected_τ)
        injY, floors, floorτ = T(s.injY), s.floors, T(s.floorτ)
        rows = Any[NamedTuple{keys(s.rows)}(map(v -> v[i], values(s.rows)))
                   for i in eachindex(s.rows.t)]
        root && @info "resumed from $checkpoint at chunk $c0, t = $t"
    else
        push!(rows, (; t, norms(p, u, t)..., injected=zero(T), steps=0,
                     ΔM=zero(T), resets=0, injected_τ=zero(T), ΔY=zero(T), injY=zero(T),
                     floors=0, floorτ=zero(T), nuE=nu === nothing ? T(NaN) : zero(T),
                     nuY=nu === nothing ? T(NaN) : zero(T)))
    end
    # The series is rewritten from the rows the checkpoint holds, so that a resumed run's
    # file has no row twice (a pre-emption after a row and before its checkpoint).
    io = out === nothing ? nothing : root ? open(out, "w") : devnull
    put(r) = io === nothing ? nothing :
             (println(io, join((r.t, r.ρ_c, r.ham_in, r.mom_in, r.ham_out, r.mom_out,
                                r.injected, r.steps, get(r, :ΔM, NaN), get(r, :resets, -1),
                                get(r, :injected_τ, NaN), get(r, :ΔY, NaN), get(r, :injY, NaN),
                                get(r, :floors, -1), get(r, :floorτ, NaN), get(r, :nuE, NaN),
                                get(r, :nuY, NaN), get(r, :ham_band, NaN),
                                get(r, :mom_band, NaN),
                                (get(r, Symbol(k, "_b", R), NaN)
                                 for R in BANDS for k in ("ham", "mom"))...,
                                (get(r, k, NaN) for k in (:α_c, :r_half, :x̄, :ȳ, :z̄, :ρ_x,
                                                          :err_l2, :err_linf, :err_D))...),
                           "  ")); flush(io))
    foreach(put, rows)
    wall0 = time()
    for c in (c0 + 1):nchunks
        t1 = c == nchunks ? t_end : c * chunk
        MHD.clear_tally!(p.mhd)
        # The neutrinos' first implicit stage reads `P`: from the state at every chunk
        # boundary, so that a resumed run is the one that never stopped (step 20).
        MHD.resume_neutrinos!(p.mhd, view(u, p.s[2]), t; metric=metric_at(p, u, t))
        nsteps = step_count(p, u, t, t1, forest, cfl_gh, cfl_mhd)
        prob = IRK.IMEXProblem(f_exp!, solve_imp!, u, (t, t1), p)
        integ = IRK.init(prob, IRK.IMEXSSP3433(); dt=(t1 - t) / nsteps,
                         stage_limiter=stage_limit!, step_limiter=step_limit!,
                         partition=u isa Array ? :even : nothing, alias_u0=true,
                         reuse=integ)
        MHD.with_step_cache(() -> IRK.solve!(integ), p.mhd)
        steps += nsteps
        t = t1
        tally = MHD.ohm_tally(p.mhd)
        injected += tally.injected_D
        resets += tally.step_resets
        injected_τ += tally.injected_τ
        injY += tally.injected_DYₑ
        floors += tally.s_floors
        floorτ += tally.s_floor_τ
        tot = MHD.conserved_totals(p.mhd, view(u, p.s[2]))
        ΔM, ΔY = tot[MHD.U_D] - M0, tot[MHD.U_DYE] - Y0
        nuE, nuY = if nu === nothing
            T(NaN), T(NaN)
        else
            nt = MHD.neutrino_totals(p.mhd, view(u, p.s[2]))
            nt[2] + nt[4] + nt[6], ΔY + nt[1] - nt[3] - injY
        end
        r = (; t, norms(p, u, t)..., injected, steps, ΔM, resets, injected_τ, ΔY, injY,
             floors, floorτ, nuE, nuY)
        push!(rows, r)
        put(r)
        if checkpoint !== nothing && (c % every == 0 || c == nchunks)
            # The rows as columns (plain data); a row from before a resume has them all.
            cols = NamedTuple{keys(first(rows))}(Tuple([getfield(r, k) for r in rows]
                                                       for k in keys(first(rows))))
            MHD.save_run(checkpoint, p.mhd, view(u, p.s[2]); recipe,
                         extra=("TreeGH.U" => (p.gh.U, view(u, p.s[1])),),
                         run=(; c, t, steps, injected, resets, injected_τ, injY, floors,
                              floorτ, rows=cols))
        end
    end
    io === nothing || io === devnull || close(io)
    tot = MHD.conserved_totals(p.mhd, view(u, p.s[2]))
    ΔM, ΔY = tot[MHD.U_D] - M0, tot[MHD.U_DYE] - Y0
    return (; rows, M0, ΔM, Y0, ΔY, injY, floors, floorτ, injected, resets, injected_τ, steps,
            h=layout === nothing ? minimum_spacing(forest) : GH.dt_spacing(p.gh),
            nblocks=nleaves(forest), wall=time() - wall0)
end

function study_main(args)
    kw = Dict{Symbol,Any}()
    mpi = false
    for a in args
        k, v = split(a, '='; limit=2)
        if k in ("N", "levels", "roots", "every", "order")
            kw[Symbol(k)] = parse(Int, v)
        elseif k in ("L", "t_end", "chunk", "cfl_gh", "γ0M", "γ2", "ρ_min", "ρ_c", "s", "σ_g",
                     "t_0", "A_DH", "half_width")
            kw[Symbol(k)] = parse(Float64, v)
        elseif k == "neutrinos"
            kw[:neutrinos] = parse(Bool, v)
        elseif k in ("ball", "grading")
            kw[Symbol(k)] = Tuple(parse.(Float64, split(v, ',')))
        elseif k == "table"
            kw[:table] = String(v)
        elseif k in ("δv", "offset", "velocity")
            kw[Symbol(k)] = Tuple(parse.(Float64, split(v, ',')))
        elseif k in ("limiter", "gauge", "chart")
            kw[Symbol(k)] = Symbol(v)
        elseif k in ("out", "checkpoint")
            kw[Symbol(k)] = String(v)
        elseif k == "mpi"
            mpi = parse(Bool, v)
        else
            error("tov_coupled_study.jl: unknown key `$k`")
        end
    end
    r, root = withcomm(mpi) do comm
        (study(; kw..., comm), MHD.isroot(comm))
    end
    root || return nothing
    first_row, last_row = r.rows[1], r.rows[end]
    println("h = $(r.h), $(r.nblocks) blocks, $(r.steps) steps, wall $(round(r.wall; digits=1)) s")
    println("ρ_c: $(first_row.ρ_c) → $(last_row.ρ_c) (drift $((last_row.ρ_c - first_row.ρ_c) / first_row.ρ_c))")
    println("‖ℋ‖₂ inside: $(first_row.ham_in) → $(last_row.ham_in); outside: $(first_row.ham_out) → $(last_row.ham_out)")
    println("central lapse: $(first_row.α_c) → $(last_row.α_c); half-density radius: " *
            "$(first_row.r_half) → $(last_row.r_half)")
    # A checkpoint from before step 36 holds rows without these columns.
    num(r, k) = get(r, k, NaN)
    center(r) = num.(Ref(r), (:x̄, :ȳ, :z̄))
    v, x₀ = get(kw, :velocity, (0, 0, 0)), get(kw, :offset, (0, 0, 0))
    println("centre of rest mass: $(center(first_row)) → $(center(last_row)), off " *
            "offset + velocity t by $(center(last_row) .- x₀ .- v .* last_row.t)")
    println("against the exact star: spacetime L2 $(num(last_row, :err_l2)), L∞ " *
            "$(num(last_row, :err_linf)); D's relative L1 inside $(num(last_row, :err_D))")
    println("rest mass $(r.M0), change $(r.ΔM), injected $(r.injected) (the whole run), " *
            "difference $(r.ΔM - r.injected); the reset wrote $(r.resets) cells and " *
            "injected $(r.injected_τ) of τ")
    println("D Yₑ $(r.Y0), change $(r.ΔY), injected $(r.injY), difference $(r.ΔY - r.injY); " *
            "entropy floors outside the atmosphere $(r.floors), their τ $(r.floorτ)")
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    study_main(ARGS)
end
