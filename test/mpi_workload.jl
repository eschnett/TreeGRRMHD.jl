# The workload behind the test that a distributed run is the serial run ("Running
# distributed" in `CODE.md`; `mpi_tests.jl`).
#
# Run under MPI —
#
#     mpiexec -n 3 julia --threads=2 --project=<env> test/mpi_workload.jl OUTDIR [gate]
#     mpiexec -n 2 julia --threads=1 --project=<env> test/mpi_workload.jl OUTDIR quick
#
# — it runs every case below three times in one launch, so that one compilation serves
# three rank counts (TreeGeneralizedHarmonic's `test/mpi_workload.jl` is the pattern): over
# all three ranks; then over a communicator of ranks 0 and 1, while rank 2 runs the same
# cases over a communicator of itself alone and then once more with no communicator at all.
# Each group's first rank writes the group's lines to `OUTDIR/n<k>.txt` (`n0.txt` being the
# serial run), and `mpi_tests.jl` compares the four files. Every rank runs on the threads
# it was started with, so the groups are ranks of threads. The quick part (the quick tier's,
# added when the suite took TreeAMR's tiers) runs the Alfvén wave's two cases and the
# refusal at two ranks: over both, then rank 0 alone while rank 1 runs them serially.
#
# Two kinds of line. A line that does not start with `~` is a claim of **bit-identity**:
# the state gathered in curve order, the leaves, every step, chunk and regrid count, every
# `Δt`, every count of the stage solve and the reset, every maximum and every per-cell
# profile gathered to every rank — none of which is a floating-point sum. A line that starts
# with `~` holds sums (the conserved totals, the reset's injections, the diagnostics' norms
# and ratios of sums), which a partition reassociates, and is compared to rounding. A line
# that starts with `#` depends on the rank count and is not compared.
#
# It may use nothing outside `Base`, TreeAMR, MPI and the package. Its digests are a fold of
# `hash` over **every** element, not `hash` of the vector, which samples a long one.

using MPI
using TreeAMR
using TreeGRRMHD

const MHD = TreeGRRMHD

mpi_hash(v) = string(foldl((h, x) -> hash(x, h), v; init=UInt(0x5eed)); base=16, pad=16)

# Every set's segment of the state, gathered in curve order: over a distributed forest each
# rank holds a contiguous run of the curve, so the ranks' segments concatenated in rank order
# are the serial segment. With neutrinos `Nν` is the sixth.
mpi_digest(p, u) =
    join((mpi_hash(gather_cells(p, Array(stateview(u, p.sets, i)))) for i in eachindex(p.sets)),
         ",")

mpi_leaves(forest) = mpi_hash(forest.leaves)

# Everything `evolve!` returns that is a claim about the run, split by kind.
function mpi_result!(lines, tag, r)
    p = r.p
    push!(lines, string(tag, " nsteps=", r.nsteps, " nregrids=", r.nregrids, " passes=",
                        r.passes, " blocks=", r.nblocks, " t=", repr(r.t)))
    push!(lines, string(tag, " u=", mpi_digest(p, r.u), " leaves=",
                        mpi_leaves(first(p.sets).forest)))
    for (c, k) in enumerate(r.chunks)
        ta = k.tally
        push!(lines, string(tag, " chunk ", c, " t=", repr(k.t), " nsteps=", k.nsteps,
                            " dt=", repr(k.dt), " blocks=", k.nblocks, " bits=", ta.bits,
                            " flags=", ta.flags, " policy=", ta.policy, " policy_flags=",
                            ta.policy_flags, " recoveries=", ta.recoveries,
                            " max_recoveries=", ta.max_recoveries, " resets=", ta.resets,
                            " step_resets=", ta.step_resets, " s_floors=", ta.s_floors,
                            " seeds=", ta.seeds))
        push!(lines, string("~", tag, " chunk ", c, " injected_D=", repr(ta.injected_D),
                            " injected_τ=", repr(ta.injected_τ), " injected_DYₑ=",
                            repr(ta.injected_DYₑ), " s_floor_τ=", repr(ta.s_floor_τ)))
    end
    push!(lines, string("~", tag, " totals0=", repr(r.totals0), " totals=",
                        repr(conserved_totals(p, r.u))))
    push!(lines, string(tag, " divB=", repr(max_div_B(p, r.u, r.t)), " ρ_max=",
                        repr(MHD.central_density(p, r.u, r.t))))
    # Every state is unified ("Every state is unified" in `CODE.md`), over the ranks too:
    # per set `unified_deviation` (collective, a maximum) within 8 ulp of the set's largest
    # magnitude, exactly zero but for `A_j`'s coarse copies on a coarse-fine face, which are
    # the restriction of fine values and round apart. `mpi_tests.jl` asserts it holds. A
    # chart group is checked as one, its members' segments together (`state_sets`): across
    # a kinked glue TreeAMR refuses a member alone (step 29, the ball).
    ok, j = true, 1
    for (s, sc) in zip(MHD.state_sets(p), MHD.state_schedules(p))
        m = s isa TreeAMR.SetGroup ? length(s) : 1
        v = m == 1 ? stateview(r.u, p.sets, j) :
            reduce(vcat, (Array(stateview(r.u, p.sets, k)) for k in j:(j + m - 1)))
        scale = MHD.rank_reduce(max, p, isempty(v) ? 0.0 : Float64(maximum(abs, v)))
        ok &= unified_deviation(v, s, sc) ≤ 8 * eps(scale)
        j += m
    end
    push!(lines, string(tag, " unified=", ok))
    return r
end

# What only a run with neutrinos has: the optical depth `Nτ` (τ and κ) gathered in curve
# order, the emission's largest rate in the last chunk (a maximum), the neutrino totals and
# the shell's luminosity (sums), and — last, since it reconverges `τ` from zero on the
# final state — the number of sweeps the convergence takes, a decision every rank must
# take alike.
function mpi_neutrinos!(lines, tag, r; r_L=0.5, width=0.15)
    p, u = r.p, r.u
    Nτ = p.neutrinos.od.Nτ
    push!(lines, string(tag, " τ=", mpi_hash(gather_cells(p, gather!(statevector(Nτ), Nτ))),
                        " dYe_rate=", repr(neutrino_tally(p).dYe_rate)))
    push!(lines, string("~", tag, " neutrinos totals=", repr(neutrino_totals(p, u)), " L=",
                        repr(neutrino_luminosity(p, u; r_L, width)), " outflow=",
                        repr(neutrino_outflow(p))))
    push!(lines, string(tag, " sweeps=", initial_depth!(p, u, r.t)))
    return r
end

# A hot ball in `D = 2`, `m0_tests.jl`'s with an overpressured core: dense gas at `p = 1`
# inside `r = 0.1`, a ramp to `r = 0.35`, cold gas outside, so that it expands and the
# adaptive run's mesh follows it (on 4² roots, one regrid that moves the mesh by
# `t = 0.15`, 28 blocks to 52); gray rates with feedback and an optical depth.
function mpi_ball()
    T = Float64
    eos = MHD.explosion_gas(T, 4 // 3)
    s₁ = MHD.EntropyEOS.polytropic_entropy(eos, one(T))
    w = MHD.MultiDCase{:explosion,T}(0.1, 0.35, 1.0, 0.25, 1.0, 1e-4, 0.0, 4 / 3, s₁, s₁,
                                     0.5, true)
    return MHDCase(T, Val(2); fields=MHD.WaveFields(w), potential=MHD.WavePotential(w),
                   eos=eos, MHD.recovery_options(eos, 1e-10)..., model=IdealConductor(),
                   𝔅̄=MHD.SVector(0.0, 0.0, 0.0), periodic=false,
                   extents=((-0.8, 0.8), (-0.8, 0.8)), roots=4)
end
const MPI_NU = M0Leakage(GrayRates{Float64}(; κa=(4.0, 1.0, 0.0), κs=(1.0, 1.0, 2.0),
                                            η=(0.05, 0.02, 0.03),
                                            E=(1e-3, 1.2e-3, 1.5e-3));
                         center=(0.0, 0.0, 0.0), r_core=0.05)
const MPI_BALL = (; N=8, chunk=0.05, limiter=:mc, neutrinos=MPI_NU)
const MPI_BALL_AMR = (; MPI_BALL..., maxlevel=1, refine_tol=0.05, coarsen_tol=0.01,
                      buffer=1)

# The spherical blast on the seven-patch ball (step 29, rung P5): `helpers/balls.jl`'s, which
# this file may not include, written again with the package's own names — the explosion of
# `cylindrical_explosion_case` at half its size about the cube's centre, its zero potential
# declared static, on `SevenPatchBall(1, 3, (2, 1))`.
struct MPIScaled{F,T}
    f::F
    λ::T
end
(s::MPIScaled{F,T})(x::MHD.SVector{3,T}, t) where {F,T} = s.f(x / s.λ, t / s.λ)
function mpi_ball7()
    c = cylindrical_explosion_case(Float64, Val(3); spherical=true)
    return MHDCase(Float64, Val(3); fields=MPIScaled(c.fields, 0.5),
                   potential=MPIScaled(c.potential, 0.5), eos=c.eos, opts=c.opts,
                   proj=c.proj, pol=c.pol, model=c.model, 𝔅̄=c.𝔅̄, periodic=false,
                   static_potential=true, extents=ntuple(_ -> (-2.0, 2.0), 3), roots=4,
                   layout=MHD.TreeMultiPatch.SevenPatchBall(1.0, 3.0, (2, 1)))
end
# With neutrinos since step 31 (rung P7): gray rates with feedback and an optical depth at
# the blast's densities, `Nν` and `Nτ` across the glues.
const MPI_NU7 = M0Leakage(GrayRates{Float64}(; κa=(400.0, 100.0, 0.0), κs=(100.0, 100.0, 200.0),
                                             η=(0.05, 0.02, 0.03), E=(1e-3, 1.2e-3, 1.5e-3));
                          center=(0.0, 0.0, 0.0), r_core=0.05)
const MPI_BALL7 = (; N=6, chunk=1 // 20, limiter=:mc, neutrinos=MPI_NU7)

mpi_wave() = alfven_wave_case(Float64; roots=4)
mpi_tube() = atmosphere_tube_case(Float64; By=1e-3,
                                  model=MagnetizationCutoff(Constant(1e3), 10), roots=20)
mpi_rotor() = magnetic_rotor_case(Float64; roots=4)
const MPI_ROTOR = (; N=8, chunk=1 // 80, limiter=:mc, maxlevel=1, refine_tol=0.08,
                   coarsen_tol=0.02, buffer=4)

"""
The cases, over `comm` (`nothing` for the serial run), as lines; `dir` is where this group
writes its checkpoints and `from` the directory of the three-rank group's, which every group
restarts from.

- **The Alfvén wave in `D = 1`**, two chunks, and its `profile_1d` gathered to every rank.
- **The wave on two blocks**: at three ranks one rank holds none for the whole run — the
  reductions, the integrator, the stage solve and the reset on an empty rank.
- **The magnetized atmosphere tube**: the reset fires and injects, a sum per rank.
- **The adaptive rotor in `D = 2`**: the initial adaptation's cycle and a regrid every
  chunk that moves the partition; uninterrupted, and restarted from the three-rank group's
  checkpoint after its first chunk — a checkpoint written at one rank count continued at
  another is the run that never stopped.
- **The magnetized TOV star in `D = 3`** on its static boxes, and the host diagnostics:
  `cell_profile` gathered, `field_diagnostics`, `field_drift`, `ohm_map`, `charge_norms`,
  `outside_l1`, `field_l1`.
- **A start from sampled data in `D = 3`** (`src/sampled_start.jl`): the Cowling star's own
  metric and matter at each rank's vertices, on a mesh with one root refined, the counts of
  the averages and of the first recovery, and the pressure's mismatch.
- **The ball with neutrinos in `D = 2`** (step 21): gray rates with feedback and an
  optical depth, the depth converged at the start and swept once a step; on a static mesh,
  and on an adaptive one, regridded every chunk, uninterrupted and restarted from the
  three-rank group's checkpoint after its first chunk, `Nν` and `Nτ` with it.
- **The spherical blast on the seven-patch ball** (step 29, rung P5): every set on a forest
  of patches, the glues' interpolation and `A`'s chart group over the ranks; two chunks,
  uninterrupted and restarted from the three-rank group's checkpoint after its first.
- **A refusal**: a restart from a file that does not exist is refused on every rank.

The quick part (`mode = :quick`) runs the wave, the wave on one block (so that at two ranks
one rank holds none) and the refusal.
"""
function mpi_cases(comm, dir, from; mode=:gate)
    lines = String[]
    # Each case's wall time, compilation included, as a line that is not compared.
    clock = Ref(time())
    tick(name) = (push!(lines, string("# time ", name, " ", round(time() - clock[]; digits=1),
                                      " s")); clock[] = time())
    wave = mpi_wave()
    r = mpi_result!(lines, "wave", evolve!(wave, Val(1); N=10, t_end=1 // 8, chunk=1 // 16,
                                          limiter=:mc, comm))
    pr = profile_1d(r.p, r.u, r.t)
    push!(lines, string("wave profile x=", mpi_hash(pr.x), " U=", mpi_hash(pr.U), " B=",
                        mpi_hash(pr.B), " b2=", mpi_hash(pr.b2), " flags=",
                        mpi_hash(pr.flags)))
    tick("wave")
    mpi_result!(lines, "few", evolve!(alfven_wave_case(Float64; roots=mode === :quick ? 1 : 2),
                                      Val(1); N=10, t_end=1 // 16, limiter=:mc, comm))
    tick("few")
    mode === :quick && (mpi_refusal!(lines, comm, dir); tick("refusal"); return lines)
    mpi_result!(lines, "tube", evolve!(mpi_tube(), Val(1); N=10, t_end=1 // 5,
                                       chunk=1 // 10, limiter=:mc, comm))

    tick("tube")
    rotor = mpi_rotor()
    mpi_result!(lines, "rotor", evolve!(rotor, Val(2); MPI_ROTOR..., t_end=3 // 80, comm))
    path = joinpath(dir, "rotor.h5")
    first_ = evolve!(rotor, Val(2); MPI_ROTOR..., t_end=1 // 80, comm, checkpoint=path)
    push!(lines, string("rotor first u=", mpi_digest(first_.p, first_.u)))
    mpi_result!(lines, "rotor restarted",
                evolve!(rotor, Val(2); MPI_ROTOR..., t_end=3 // 80, comm,
                        restart=joinpath(from, "rotor.h5")))

    tick("rotor")
    star = magnetized_tov_case(Float64; σ₀=1e6, μ_max=10, L=12, roots=3)
    r = mpi_result!(lines, "star",
                    evolve!(star, Val(3); N=8, t_end=1, chunk=1 // 2, limiter=:mc, comm,
                            refine=forest -> tov_boxes!(forest, star; levels=1)))
    p, u, t = r.p, r.u, r.t
    R̄ = star.fields.w.star.metric.R̄
    region(x) = sum(abs2, x) < R̄^2 ? 1 : 2
    mp = ohm_map(p, region, 2)
    push!(lines, string("star ohm_map=", mp))
    u0 = exact_state(p, star, 0.0)
    prof0 = cell_profile(p, u0, 0.0)
    prof = cell_profile(p, u, t)
    fd = field_diagnostics(prof; radius=R̄)
    push!(lines, string("star counts trigger=", (fd.trigger_in, fd.trigger_out),
                        " repaired=", (fd.repaired_in, fd.repaired_out), " cells=",
                        (fd.cells_in, fd.cells_out), " q_max=", repr(fd.q_max), " B_max=",
                        repr(fd.B_max), " EB_max_in=", repr(fd.EB_max_in)))
    push!(lines, string("~star field energy=", repr((fd.energy_in, fd.energy_out)),
                        " EB=", repr((fd.EB_in, fd.EB_out)), " E_in=", repr(fd.E_in),
                        " q=", repr((fd.q_in, fd.q_out)), " B_center=", repr(fd.B_center)))
    dr = field_drift(prof, prof0; radius=R̄, outer=2R̄)
    push!(lines, string("~star drift=", repr((dr.inside, dr.outside))))
    g = gather_profile(prof)
    push!(lines, string("star profile x=", mpi_hash(g.x), " ρ=", mpi_hash(g.ρ), " B=",
                        mpi_hash(g.B), " E=", mpi_hash(g.E), " m=", mpi_hash(g.m),
                        " flags=", mpi_hash(g.flags)))
    # The gathered profile is the serial one: its diagnostics are the distributed ones.
    gd = field_diagnostics(g; radius=R̄)
    push!(lines, string("~star gathered energy=", repr((gd.energy_in, gd.energy_out))))
    cn = charge_norms(p, u, t, R̄)
    push!(lines, string("star charge max=", repr(cn.max)))
    push!(lines, string("~star charge l1=", repr(cn.l1), " total=", repr(cn.total)))
    ol = outside_l1(p, u .- u0, R̄)
    push!(lines, string("~star outside_l1=", repr(ol)))
    push!(lines, string("~star field_l1=", repr(field_l1(p, u, u0, t, R̄))))

    tick("star")
    mpi_sampled!(lines, comm)
    tick("sampled")
    ball = mpi_ball()
    r = mpi_result!(lines, "ball", evolve!(ball, Val(2); MPI_BALL..., t_end=0.15, comm))
    mpi_neutrinos!(lines, "ball", r)
    r = mpi_result!(lines, "ballamr",
                    evolve!(ball, Val(2); MPI_BALL_AMR..., t_end=0.15, comm))
    mpi_neutrinos!(lines, "ballamr", r)
    path = joinpath(dir, "ball.h5")
    first_ = evolve!(ball, Val(2); MPI_BALL_AMR..., t_end=0.05, comm, checkpoint=path)
    push!(lines, string("ballamr first u=", mpi_digest(first_.p, first_.u)))
    r = mpi_result!(lines, "ballamr restarted",
                    evolve!(ball, Val(2); MPI_BALL_AMR..., t_end=0.15, comm,
                            restart=joinpath(from, "ball.h5")))
    mpi_neutrinos!(lines, "ballamr restarted", r)

    tick("ball")
    seven = mpi_ball7()
    # The shell crosses the cube's faces, edges and corners.
    shell = (; r_L=1.4, width=0.5)
    r = mpi_result!(lines, "seven", evolve!(seven, Val(3); MPI_BALL7..., t_end=1 // 10, comm))
    mpi_neutrinos!(lines, "seven", r; shell...)
    path = joinpath(dir, "seven.h5")
    first_ = evolve!(seven, Val(3); MPI_BALL7..., t_end=1 // 20, comm, checkpoint=path)
    push!(lines, string("seven first u=", mpi_digest(first_.p, first_.u)))
    r = mpi_result!(lines, "seven restarted",
                    evolve!(seven, Val(3); MPI_BALL7..., t_end=1 // 10, comm,
                            restart=joinpath(from, "seven.h5")))
    mpi_neutrinos!(lines, "seven restarted", r; shell...)

    tick("seven")
    mpi_refusal!(lines, comm, dir)
    tick("refusal")
    return lines
end

# The start from data sampled at the vertices each rank holds: its state and vertex sets, and
# every count, are the serial run's; the injections and the pressure's mean are sums.
function mpi_sampled!(lines, comm)
    star = tov_case(Float64; L=16, roots=2)
    forest = Forest{Float64}(star.roots; N=8, periodic=star.periodic, extents=star.extents,
                             comm=comm)
    refine!(forest, [first(forest.leaves)])
    balance!(forest)
    p = MHDProblem(mhd_fields(Float64, forest), star; limiter=:mc)
    pts = sample_points(p)
    d = sample_case(star, pts, 0.0)
    smp = VertexSample(p, star, pts, 0.0; d..., Yₑ_atm=0.5, p_sample=1.01 .* d.p_sample)
    u = statevector(MHD.evolved_sets(p))
    cells = sampled_state!(u, p, star, smp, 0.0)
    fr = first_recovery(p, u, 0.0)
    pm = pressure_mismatch(p, smp)
    own(fs) = mpi_hash(gather_cells(p, vec(Array(fs.work))))
    push!(lines, string("sampled u=", mpi_digest(p, u), " M=", own(smp.M), " Q=", own(smp.Q),
                        " cells=", cells, " recovery=", (fr.atmosphere, fr.floored, fr.other),
                        " p=", repr(pm.max), " n=", pm.n))
    push!(lines, string("~sampled injected=", repr((fr.injected_D, fr.injected_τ)), " p=",
                        repr(pm.mean)))
    return lines
end

# A restart from a file that does not exist, refused on every rank alike.
function mpi_refusal!(lines, comm, dir)
    refused = try
        evolve!(mpi_wave(), Val(1); N=10, t_end=1 // 8, limiter=:mc, comm,
                restart=joinpath(dir, "no-such-checkpoint.h5"))
        false
    catch e
        e isa ArgumentError
    end
    push!(lines, string("refusal agreed=", rank_reduce(&, comm, refused)))
    return lines
end

# The lines of a group, written by its first rank.
function write_lines(path, lines)
    open(path, "w") do io
        foreach(l -> println(io, l), lines)
    end
    return nothing
end

function mpi_main(out, mode)
    t0 = time()
    MPI.Init()
    world = MPI.COMM_WORLD
    rank = MPI.Comm_rank(world)
    size = MPI.Comm_size(world)
    mode in (:quick, :gate) || error("the workload's parts are quick and gate")
    size == (mode === :quick ? 2 : 3) ||
        error("the workload runs at three ranks, and its quick part at two")
    ckpt(n) = mkpath(joinpath(out, "ckpt$n"))
    rank == 0 && foreach(ckpt, 0:size)
    MPI.Barrier(world)

    lines = mpi_cases(world, ckpt(size), ckpt(size); mode)
    rank == 0 && write_lines(joinpath(out, "n$size.txt"), lines)

    if size == 3
        # Ranks 0 and 1 together, and rank 2 alone; the three-rank group's checkpoints are
        # complete, its collective calls having returned.
        sub = MPI.Comm_split(world, rank < 2 ? 0 : 1, rank)
        n = MPI.Comm_size(sub)
        lines = mpi_cases(sub, ckpt(n), ckpt(3); mode)
        MPI.Comm_rank(sub) == 0 && write_lines(joinpath(out, "n$n.txt"), lines)
        if rank == 2
            write_lines(joinpath(out, "n0.txt"), mpi_cases(nothing, ckpt(0), ckpt(3); mode))
        end
    else
        # Rank 0 alone, while rank 1 runs the cases serially.
        sub = MPI.Comm_split(world, rank, rank)
        if rank == 0
            write_lines(joinpath(out, "n1.txt"), mpi_cases(sub, ckpt(1), ckpt(2); mode))
        else
            write_lines(joinpath(out, "n0.txt"), mpi_cases(nothing, ckpt(0), ckpt(2); mode))
        end
    end
    MPI.Barrier(world)
    # The workload's own wall time, which `mpi_jobs.jl` reports: the suite collects it only
    # at its end, so the time from the launch to the collection is the suite's.
    rank == 0 && write(joinpath(out, "elapsed.txt"), string(round(time() - t0; digits=1)))
    return nothing
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    try
        mpi_main(ARGS[1], length(ARGS) > 1 ? Symbol(ARGS[2]) : :gate)
    catch err
        # One rank's exception would leave the others waiting in their next collective:
        # take the job down instead.
        showerror(stderr, err, catch_backtrace())
        println(stderr)
        MPI.Abort(MPI.COMM_WORLD, 1)
    end
end
