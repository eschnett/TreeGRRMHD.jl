# Rank-count independence ("Running distributed" in `CODE.md`).
#
# The claim extends the thread one: **a run distributed over MPI ranks is the serial run** —
# its state, its mesh, its steps, chunks, regrids and `Δt`, every count of the stage solve
# and the reset, every maximum, every per-cell profile, bit for bit at any rank count and on
# any number of threads per rank — **and its sums agree to rounding**, exactly at one rank.
# TreeAMR makes the exchange, the regrid and its own reductions so; what can break it here is
# this package's, and each failure mode is one a serial suite cannot see:
#
#   * a number combined on the host from per-block or per-cell values — a diagnostic's sum,
#     a fallback count, a profile — that is a rank's own over a distributed forest;
#   * a block count, or anything sized by it, that is the rank's where the claim is the
#     mesh's;
#   * a rank with no blocks, on which a reduction, a launch or a check reads a block that is
#     not there;
#   * a checkpoint that does not restart at another rank count, or restarts into another
#     run;
#   * a refusal on some ranks that leaves the others waiting in a collective.
#
# Every line of the workload that is not a sum is compared with `==`; a line of sums is
# compared number by number to rounding, and its text exactly.
#
# The quick tier runs the claim at its cheapest (added when the suite took TreeAMR's
# tiers): the Alfvén wave's two cases and the refusal at one and two ranks, which reach an
# empty rank, the reductions, a gathered profile and the exchange, and compile no other
# case. The gate tier runs every case at one, two and three ranks,
# and replaces the quick tier's testset rather than repeating it, since its cases include
# the quick ones. In the gate the test runs once, in its own run under the site's MPI
# (`jobs/gate.toml`).

include("mpi_jobs.jl")
include("mpi_lines.jl")

function mpi_compare(files, mode)
    serial = files[0]
    n_ranks = mpi_ranks(mode)
    # Where the workload's time went, case by case and group by group (compilation in the
    # first group's cases).
    for n in n_ranks:-1:0
        @info "the MPI workload at $(n == 0 ? "no communicator" : "$n rank(s)")" *
              join((replace(l, "# time " => "\n  ") for l in files[n]
                    if startswith(l, "# time ")))
    end
    # Every case ran, the serial run included, and is what it claims to be: (below) the
    # refusal was every rank's.
    if mode === :quick
        @test length(serial) ≥ 15
    else
        # The tube's reset fired.
        @test any(l -> startswith(l, "tube chunk") && !occursin("step_resets=0", l), serial)
        # The rotor adapted and regridded.
        @test length(serial) ≥ 40
        rotor = only(filter(startswith("rotor nsteps="), serial))
        @test !occursin("passes=0", rotor) && !occursin("nregrids=0", rotor)
        # The ball with neutrinos ran on both meshes, the adaptive one regridded, and the
        # optical depth converged on every one.
        amr = only(filter(startswith("ballamr nsteps="), serial))
        @test !occursin("passes=0", amr) && !occursin("nregrids=0", amr)
        @test count(l -> occursin(r"^ball(amr)?( restarted)? sweeps=[1-9]", l), serial) == 3
        # The blast on the seven-patch ball ran, its state unified (step 29), its optical
        # depth converged (step 31).
        @test any(startswith("seven nsteps="), serial)
        @test count(l -> occursin(r"^seven( restarted)? sweeps=[1-9]", l), serial) == 2
    end
    # Every run's final state is unified (`mpi_workload.jl`'s `unified=`; "Every state is
    # unified" in `CODE.md`); the other groups' lines are the serial ones.
    unified = filter(l -> occursin(" unified=", l), serial)
    @test !isempty(unified) && all(l -> endswith(l, " unified=true"), unified)
    # The restarted rotor and ball are the uninterrupted ones, in every group: their state,
    # mesh, steps and counts bit for bit (the ball's `Nν` and `Nτ` too), and their sums to
    # rounding — `totals0` comes from the three-rank group's checkpoint, summed at three
    # ranks.
    for n in 0:n_ranks, tag in (mode === :quick ? () : ("rotor", "ballamr", "seven"))
        lines = files[n]
        rest = [replace(l, "$tag restarted" => tag; count=1) for l in lines
                if startswith(l, "$tag restarted") || startswith(l, "~$tag restarted")]
        whole = [l for l in lines if (startswith(l, "$tag ") || startswith(l, "~$tag ")) &&
                                     !occursin("restarted", l) && !occursin("first", l)]
        @test !isempty(rest) && length(rest) == length(whole) &&
              all(map(mpi_same, whole, rest))
    end
    for n in 1:n_ranks
        lines = files[n]
        @test length(lines) == length(serial)
        @test only(filter(startswith("refusal "), lines)) == "refusal agreed=true"
        for (a, b) in zip(serial, lines)
            startswith(a, "#") && (@test startswith(b, "#"); continue)
            # At one rank nothing is reassociated, and the sums are the serial bits too.
            ok = n == 1 ? a == b : mpi_same(a, b)
            @test ok
            ok || @info "a line differs at $n rank(s)" serial = a distributed = b
        end
    end
    return nothing
end

# The workload in `mode`, or a skipped test where its ranks do not fit the core budget.
function mpi_testset_body(mode)
    if mpi_runnable(mode)
        mpi_compare(finish_mpi_workload(launch_mpi_workload(mode)), mode)
    else
        @info "the MPI workload is skipped: it asks for $(mpi_ranks(mode)) cores, and the " *
              "core budget is $(core_budget()) (TREEGRRMHD_TEST_MPI=1 runs it anyway)"
        @test_skip "a distributed run is the serial run"
    end
    return nothing
end

tier_runs(:gate) ||
    @testset "A distributed run in one dimension is the serial run, at one and two ranks" begin
        # Guards the same failure modes as the gate's testset below, at its cheapest: a sum
        # combined per rank, an empty rank, a profile gathered from one rank's cells, and a
        # refusal on some ranks only.
        mpi_testset_body(:quick)
    end

@tier :gate @testset "A distributed run is the serial run, at every rank count" begin
    mpi_testset_body(:gate)
end
