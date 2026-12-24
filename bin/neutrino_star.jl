# Step 20 (rung 8g): DD2's star with neutrinos on its Cowling metric ("Validation ladder"
# 8g in `CODE.md`): the cold star in β-equilibrium, or the hot star at constant entropy,
# with `RJS96Rates` on the table's composition, sampled at intervals: the luminosities
# through a shell outside the star (`neutrino_luminosity`), the neutrino totals, and the
# temperature at the centre. One run per invocation.
#
#     julia --project=. -t T bin/neutrino_star.jl [key=value...]
#
# Keys: `table` (`dd2`), `ρ_c` (9.4e−4, the 1.4 M☉ star), `ρ_min` (1e−10), `s` (the hot
# star's entropy per baryon; none, the cold star), `N` (cells per block, 8), `levels` (box
# levels, 1), `L` (24), `roots` (4), `t_end` (100), `chunk` (the chunks of `evolve!`, at
# whose boundaries a checkpoint is written, 10), `sample` (the sampling interval, 1),
# `r_L` (the shell's radius, 16, about twice the star's), `width` (its half-width, 2),
# `r_core` (1), `limiter` (`mc`), `out` (the time series, one row per sample: `t`, the
# number and energy luminosities of ν_e, ν̄_e, ν_x, the totals `N`, `𝓔` of the three, and
# the central temperature in MeV; default stdout), `checkpoint` (a file, or a directory
# holding it as `state.h5`, as SimLaunch's restarts give one: the run saves to it every
# `every` chunks, default 1, and resumes from it if it exists, appending to `out`). The
# summary at the end: lepton number's change net of the reset, steps, wall time per step.
#
# For the cold star's heating ("Open questions" in `CODE.md`): `neutrinos` (`true`; `false`
# evolves the matter alone, its luminosity and totals columns `NaN`), and `profile` (a file
# of radial profiles, none by default) every `profile_every` (10) from the start: one row
# per shell of width `dr` (0.5) about the centre holding a cell, `t`, the shell's middle
# radius, the mean `ρ★`, the `ρ★`-weighted mean temperature in MeV, the hottest cell's, the
# mean `Yₑ` and `s` (`ρ★`-weighted, per baryon), and the number of cells, from `P` as it is.
# `nanprobe` (`false`): after every step, report each cell whose step-limiter tally of the
# chunk has turned non-finite, once, with its place and `P` there and at its neighbours.
#
# `mpi` (`false`; `true` over `MPI.COMM_WORLD` under `mpiexec`, in an environment that has
# MPI, `bin/mpi.jl`; step 21): every rank runs the star, and rank 0 writes `out`, `profile`
# and the summary; whether to resume is rank 0's view of `checkpoint`. The central
# temperature and the profiles are combined over the ranks; `nanprobe`'s cells are each
# rank's own, printed by it.
#
# *(Step 31, rung P7)* `ball=Lc,Rm,R1,n,m,m′` puts the run on TreeGH's thirteen-patch ball,
# its cube `[−Lc, Lc]³` of `n³` roots with the star's box levels, `L` and `roots` not read;
# `r_L` and `width` may be lists (`r_L=16,80 width=4,8`), a shell each; and every row ends
# with six columns like the first shell's for each further shell and then six for what leaves
# through the outer faces, the ball's sphere or the brick's faces (`neutrino_outflow`).
# `backend` (`cpu`; `cuda`, `metal`) and `type` (`f64`; `f32`) as in `bin/backend.jl`. The
# summary has the wall time a step after the first chunk, which compiles, and with `mpi=true`
# the recovery's time on the slowest rank over the ranks' mean, the split by leaf count's
# (AMR-14).
#
# The luminosity reads `P` as the last stage left it and does not refresh it, since with
# neutrinos the next implicit stage reads it ("Sharp edges").

using TreeAMR
using TreeGRRMHD
using Printf
const MHD = TreeGRRMHD
const E = MHD.EntropyEOS
include(joinpath(@__DIR__, "tables.jl"))
include(joinpath(@__DIR__, "mpi.jl"))
include(joinpath(@__DIR__, "backend.jl"))
import TreeMultiPatch

function parse_args(args)
    kw = Dict{Symbol,Any}(:table => "dd2", :ρ_c => 9.4e-4, :ρ_min => 1e-10, :s => nothing,
                          :N => 8, :levels => 1, :L => 24.0, :roots => 4, :t_end => 100.0,
                          :chunk => 10.0, :sample => 1.0, :r_L => (16.0,), :width => (2.0,),
                          :ball => nothing, :backend => "cpu", :type => Float64,
                          :r_core => 1.0, :limiter => :mc, :out => nothing,
                          :checkpoint => nothing, :every => 1,
                          :neutrinos => true, :profile => nothing, :profile_every => 10.0,
                          :dr => 0.5, :nanprobe => false, :mpi => false)
    for a in args
        k, v = split(a, '='; limit=2)
        key = Symbol(k)
        haskey(kw, key) || error("neutrino_star.jl: unknown key `$k` ($(join(keys(kw), ", ")))")
        kw[key] = key in (:N, :levels, :roots, :every) ? parse(Int, v) :
                  key in (:table, :out, :checkpoint, :profile, :backend) ? String(v) :
                  key in (:r_L, :width, :ball) ? Tuple(parse.(Float64, split(v, ','))) :
                  key == :type ? (f64=Float64, f32=Float32)[Symbol(v)] :
                  key in (:neutrinos, :nanprobe, :mpi) ? parse(Bool, v) :
                  key == :limiter ? Symbol(v) : parse(Float64, v)
    end
    return (; kw...)
end

# The temperature at the cell nearest the centre, from `P` as it is: each rank's nearest
# owned cell, then the nearest of those, the first in curve order on a tie, as the serial
# loop keeps the first (collective).
function central_temperature(p)
    P = MHD.hostcopy(p.f.P)
    G = P.G[1]
    x = cell_positions(p)
    best, Tc = Inf, NaN
    for b in 1:nblocks(P), idx in CartesianIndices(ntuple(_ -> P.forest.N, 3))
        s = Tuple(idx) .+ G
        r2 = Float64(sum(abs2, x(b, s)))
        r2 < best && ((best, Tc) = (r2, exp10(P.work[s..., MHD.P_UEOS, b])))
    end
    return MHD.rank_reduce((a, c) -> c[1] < a[1] ? c : a, p, (best, Tc))[2]
end

# The radial profiles of `P` as it is, in shells of width `dr` (the header's `profile`):
# each rank's shells from its own cells, summed over the ranks (collective; the hottest
# cell's temperature by a maximum), and written by rank 0.
function write_profile(io, p, t, dr, R)
    P = MHD.hostcopy(p.f.P)
    G = P.G[1]
    # Every shell the domain reaches, the same count on every rank.
    K = floor(Int, R / dr) + 1
    x = cell_positions(p)
    o, h, pa = Array(p.origins), Array(p.spacings), MHD.host_patches(p)
    acc = zeros(6K)                           # Σρv, Σv, ΣρvT, ΣρvYₑ, Σρvs, cells per shell
    Tmax = fill(-Inf, K)
    for b in 1:nblocks(P)
        for idx in CartesianIndices(ntuple(_ -> P.forest.N, 3))
            s = Tuple(idx) .+ G
            vol = Float64(h[b])^3 *
                  MHD.cell_volume(p.geometry, pa, o[b], h[b], Tuple(idx), b)
            k = min(floor(Int, sqrt(sum(abs2, x(b, s))) / dr) + 1, K)
            q = P.work[s..., MHD.P_RHO, b] * vol
            Tc = exp10(P.work[s..., MHD.P_UEOS, b])
            j = 6(k - 1)
            acc[j + 1] += q
            acc[j + 2] += vol
            acc[j + 3] += q * Tc
            acc[j + 4] += q * P.work[s..., MHD.P_YE, b]
            acc[j + 5] += q * P.work[s..., MHD.P_S, b]
            acc[j + 6] += 1
            Tmax[k] = max(Tmax[k], Tc)
        end
    end
    MHD.rank_sum!(acc, p)
    Tmax = vec(maximum(reshape(MHD.gather_cells(p, Tmax), K, :); dims=2))
    for k in 1:K
        m, v, mT, mY, ms, n = ntuple(i -> acc[6(k - 1) + i], 6)
        n > 0 || continue
        @printf(io, "%.6f %.4f %.6e %.6e %.6e %.6e %.6e %d\n", t, (k - 0.5) * dr, m / v,
                mT / m, Tmax[k], mY / m, ms / m, Int(n))
    end
    println(io)
    flush(io)
    return nothing
end

# The cells whose step-limiter tally (`X_INJECTED_D`, `_TAU`, `_DYE`) is not finite and
# was not reported in this chunk: their place, the tally, and `P` at them and their
# neighbours (the header's `nanprobe`). `seen` is emptied once the tally is finite again.
function probe_tally(p, t, seen)
    slots = (MHD.X_INJECTED_D, MHD.X_INJECTED_TAU, MHD.X_INJECTED_DYE)
    nonfinite(v) = mesh_mapreduce(x -> isfinite(x) ? 0 : 1, +, 0, p.f.X; vars=v)
    bad = nonfinite(MHD.X_INJECTED_D:MHD.X_INJECTED_TAU) + nonfinite(MHD.X_INJECTED_DYE)
    bad == 0 && (empty!(seen); return nothing)
    X = MHD.hostcopy(p.f.X)
    P = MHD.hostcopy(p.f.P)
    GX, GP = X.G[1], P.G[1]
    rank = TreeAMR.commrank(communicator(p.f.P))
    state(s, b) = @sprintf("ρ★ %.3e T %.3e Yₑ %.4f s %.3e flags %d", P.work[s..., MHD.P_RHO, b],
                           exp10(P.work[s..., MHD.P_UEOS, b]), P.work[s..., MHD.P_YE, b],
                           P.work[s..., MHD.P_S, b], Int(P.work[s..., MHD.P_FLAGS, b]))
    for b in 1:nblocks(X), idx in CartesianIndices(ntuple(_ -> X.forest.N, 3))
        sx = Tuple(idx) .+ GX
        all(v -> isfinite(X.work[sx..., v, b]), slots) && continue
        (b, Tuple(idx)) in seen && continue
        push!(seen, (b, Tuple(idx)))
        sp = Tuple(idx) .+ GP
        x = cell_positions(p)(b, sp)
        h = Array(p.spacings)[b]
        println("nanprobe: rank $rank, t = $t, block $b cell $(Tuple(idx)), h = $h, " *
                "x = $x, " *
                "r = $(sqrt(sum(abs2, x))); injected D, τ, DYₑ = " *
                "$(map(v -> X.work[sx..., v, b], slots)), step resets " *
                "$(X.work[sx..., MHD.X_STEP_RESETS, b]), ν rate $(X.work[sx..., MHD.X_NU_RATE, b])")
        println("  here: ", state(sp, b))
        for d in 1:3, e in (-1, 1)
            q = ntuple(k -> sp[k] + (k == d ? e : 0), 3)
            println("  $(e < 0 ? "-" : "+")$("xyz"[d]): ", state(q, b))
        end
    end
    flush(stdout)
    return nothing
end

function main(args)
    o = parse_args(args)
    length(o.r_L) == length(o.width) ||
        error("neutrino_star.jl: `r_L` and `width` name as many shells, got $(o.r_L), $(o.width)")
    return withrun((backend, comm) -> run_star(o, comm, backend), o.backend, o.type, o.mpi)
end

# The slowest rank's time for the recovery of its own cells over the ranks' mean, the best
# of three passes (collective). At the end of a run only: it writes `P`.
function recovery_load(p, t)
    best = minimum(1:3) do _
        MHD.rank_reduce(&, p, true)              # start together
        @elapsed MHD.recover_cells!(p, t)
    end
    ranks = MHD.rank_reduce(+, p, 1)
    return MHD.rank_reduce(max, p, best) / (MHD.rank_reduce(+, p, best) / ranks)
end

# The positions of `P`'s stored cells on the host, physical on any patch.
function cell_positions(p)
    o, h, pa = Array(p.origins), Array(p.spacings), MHD.host_patches(p)
    G = first(p.f.P.G)
    return (b, s) -> MHD.point_position(p.geometry, pa, o[b], h[b], s .- G, Val((0, 0, 0)), b)
end

function run_star(o, comm, backend)
    T = o.type
    d = load_table(o.table)
    cv = E.CompositionView(E.CompositionTable(d.table, d.eos))
    units = EOSUnits(E.EOSTableView(d.eos); density=MSUN_DENSITY_CGS)
    rates = RJS96Rates(T, units, d.eos, cv)
    case = MHD.tabulated_tov_case(T; d.table, d.eos, o.ρ_c, o.ρ_min, o.s, o.L, o.roots)
    if o.ball !== nothing
        Lc, Rm, R1, n, m, m′ = o.ball
        case = MHD.MHDCase(case; layout=TreeMultiPatch.ThirteenPatchBall(T(Lc), T(Rm), T(R1),
                                                                         Int.((n, m, m′))))
    end
    # The radius the profiles' shells reach: the sphere's, or the box's corners'.
    R = o.ball === nothing ? sqrt(3) * o.L : o.ball[3]
    nu = o.neutrinos ? M0Leakage(rates; composition=cv, center=(0.0, 0.0, 0.0),
                                 r_core=o.r_core) : nothing
    ck = o.checkpoint
    ck !== nothing && isdir(ck) && (ck = joinpath(ck, "state.h5"))
    # Whether to resume is rank 0's view of the file, the rank that reads its index.
    root = MHD.isroot(comm)
    restart = ck !== nothing && MHD.rank_reduce((a, b) -> a, comm, isfile(ck)) ? ck : nothing
    io = !root ? devnull : o.out === nothing ? stdout :
         open(o.out, restart === nothing ? "w" : "a")
    restart === nothing &&
        println(io, "# t  L_N L_E (nu_e, nu_e-bar, nu_x)  N E (the three)  T_c[MeV]" *
                    "  L_N L_E of each further shell  L_N L_E through the outer faces")
    # The first sample after the checkpoint's time, on the same grid of times.
    t_ck = restart === nothing ? 0.0 : Float64(MHD.load_run(restart; comm).run.t)
    next = Ref(restart === nothing ? 0.0 : (floor(t_ck / o.sample + 1e-9) + 1) * o.sample)
    pio = o.profile === nothing ? nothing : !root ? devnull :
          open(o.profile, restart === nothing ? "w" : "a")
    pio === nothing || restart !== nothing ||
        println(pio, "# t  r  ρ★  T[MeV] (ρ★-weighted)  T_max  Yₑ  s  cells")
    pnext = Ref(restart === nothing ? 0.0 :
                (floor(t_ck / o.profile_every + 1e-9) + 1) * o.profile_every)
    seen = Set{Tuple{Int,NTuple{3,Int}}}()
    first_chunk = Ref((0, 0.0))                  # its steps and the time it ended
    steps = Ref(0)
    function sample(p, u, t)
        steps[] += 1
        first_chunk[][1] == 0 && t + 1e-9 ≥ t_ck + o.chunk && (first_chunk[] = (steps[], time()))
        o.nanprobe && probe_tally(p, t, seen)
        if pio !== nothing && t + 1e-9 ≥ pnext[]
            write_profile(pio, p, t, o.dr, R)
            pnext[] += o.profile_every
        end
        t + 1e-9 ≥ next[] || return nothing
        shells = [o.neutrinos ? neutrino_luminosity(p, u; r_L, width) : ntuple(_ -> NaN, 6)
                  for (r_L, width) in zip(o.r_L, o.width)]
        # Before the first step no right-hand side has left a flux.
        out = o.neutrinos && t > 0 ? neutrino_outflow(p) : ntuple(_ -> t > 0 ? NaN : 0.0, 6)
        list(xs) = join((@sprintf("%.6e", x) for x in xs), " ")
        nt = o.neutrinos ? neutrino_totals(p, u) : ntuple(_ -> NaN, 6)
        @printf(io, "%.6f %s %s %.6e %s\n", t, list(first(shells)), list(nt),
                central_temperature(p),
                list(Iterators.flatten((shells[2:end]..., out))))
        flush(io)
        next[] += o.sample
        return nothing
    end
    t0 = time()
    r = evolve!(T, case, Val(3); backend, N=o.N, t_end=o.t_end, chunk=o.chunk, limiter=o.limiter,
                refine=f -> MHD.tov_boxes!(f, case; levels=o.levels), neutrinos=nu,
                after_step=sample, checkpoint=ck, checkpoint_every=o.every, restart, comm)
    wall = time() - t0
    tot = conserved_totals(r.p, r.u)
    nt = o.neutrinos ? neutrino_totals(r.p, r.u) : ntuple(_ -> 0.0, 6)
    if pio !== nothing          # the end, unless the last sample was already there
        r.t > pnext[] - o.profile_every + 1e-9 && write_profile(pio, r.p, r.t, o.dr, R)
        pio === devnull || close(pio)
    end
    load = recovery_load(r.p, r.t)
    injY = sum(c -> c.tally.injected_DYₑ, r.chunks)
    net = tot[MHD.U_DYE] - r.totals0[MHD.U_DYE] + nt[1] - nt[3] - injY
    root || return nothing
    println("neutrino_star: $(o.s === nothing ? "cold" : "hot, s = $(o.s)") star, N = $(o.N), " *
            "$(o.neutrinos ? "" : "no neutrinos, ")" *
            "t = $(r.t), $(r.nsteps) steps, $(nleaves(first(r.p.sets).forest)) blocks")
    println("lepton number net of the reset (√γ D Yₑ + N_e − N_ē − injected): $net " *
            "(of $(r.totals0[MHD.U_DYE])); √γ D Yₑ changed by $(tot[MHD.U_DYE] - r.totals0[MHD.U_DYE])")
    println("wall time $(round(wall; digits=1)) s, $(round(wall / max(r.nsteps, 1); digits=3)) s " *
            "per step over the whole run's steps (a resumed run: its own wall time)")
    n1, w1 = first_chunk[]
    steps[] > n1 > 0 &&
        println("after the first chunk $(round((t0 + wall - w1) / (steps[] - n1); digits=4)) s " *
                "per step over $(steps[] - n1) steps")
    comm === nothing || println("the recovery on the slowest rank over the ranks' mean: " *
                                "$(round(load; digits=2))")
    io === stdout || io === devnull || close(io)
    return nothing
end

main(ARGS)
