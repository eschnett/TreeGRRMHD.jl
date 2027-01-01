# The tests of `bns/` that need neither FUKA's data nor a table: the parts with an exact
# answer. FUKA's solution itself is checked by `start.jl`'s report and `fuka_truncation.jl`.
#
#     julia --project=bns bns/runtests.jl

using Test
using MPI: MPI
include(joinpath(@__DIR__, "start.jl"))
include(joinpath(@__DIR__, "bns.jl"))
include(joinpath(@__DIR__, "made_up.jl"))
include(joinpath(@__DIR__, "..", "test", "mpi_lines.jl"))

# A far field with every entry of `P` its own number, and a point in no symmetry plane.
const PG = SMatrix{3,3}(-0.02, 6.0, 0.3, -0.9, 0.01, -0.2, 0.5, 0.7, 0.04)
const FARG = FarField(2.5, PG)

# `(R_ab)` and the 3+1 constraints of a metric, from SpacetimeMetrics' own derivatives.
ricci(m, x) = SpacetimeMetrics.RicciTensor(m, SVector(0.0, x...))

@testset "the far field's shift is the vector Laplacian's 1/r² solution, for all nine moments" begin
    # Guards the angular form: a wrong coefficient still fits two axis values. The operator
    # `Δβ^i + ⅓ ∂^i ∂_jβ^j` by fourth-order differences vanishes for each of the nine
    # moments, against `Δβ` alone, which does not; the antisymmetric part is `−2 J × x/r³`.
    x₀ = SVector(3.0, -4.0, 5.0)
    e(d) = SVector(ntuple(i -> i == d ? 1.0 : 0.0, 3))
    for c in 1:9
        P = SMatrix{3,3}(ntuple(k -> k == c ? 1.0 : 0.0, 9))
        β(x) = shift_form(P, x / norm(x)) / dot(x, x)
        D(f, d, h=2e-2) = x -> (8(f(x + h * e(d)) - f(x - h * e(d))) - (f(x + 2h * e(d)) - f(x - 2h * e(d)))) / 12h
        lap = sum(D(D(β, d), d)(x₀) for d in 1:3)
        div(x) = sum(D(β, d)(x)[d] for d in 1:3)
        grad = SVector(ntuple(d -> D(div, d)(x₀), 3))
        @test norm(lap + grad / 3) < 1e-8 && norm(lap) > 1e-3
    end
    J = SVector(0.3, -0.4, 6.8)
    A = SMatrix{3,3}(0, J[3], -J[2], -J[3], 0, J[1], J[2], -J[1], 0) / 2
    m = FarField(2.0, A)
    @test angular_momentum(m) ≈ J
    @test far_adm(m, x₀)[2] ≈ -2cross(J, x₀) / norm(x₀)^3
end

@testset "the far field's metric is its 3+1 form, isbits, and finite at the origin" begin
    # Guards the four-metric's assembly and the derivatives that TreeGH and `Mv` take by
    # automatic differentiation, against differences; and the origin, which the fill reads
    # before the sample overwrites it.
    @test isbits(FARG) && isbits(FarField(2.5f0, Float32.(PG)))
    x = SVector(20.0, -13.0, 8.0)
    x4 = SVector(0.0, x...)
    α, β, γ = SpacetimeMetrics.adm_decompose(FARG, x4)
    a, b, ψ⁴ = far_adm(FARG, x)
    @test α ≈ a && β ≈ b && γ ≈ ψ⁴ * one(SMatrix{3,3})
    g, dg = SpacetimeMetrics.dmetric(FARG, x4)
    h = 1e-3
    for c in 2:4
        e = SVector(ntuple(i -> i == c ? h : 0.0, 4))
        G(k) = SpacetimeMetrics.metric(FARG, x4 + k * e)
        @test maximum(abs, (8(G(1) - G(-1)) - (G(2) - G(-2))) / 12h - dg[:, :, c]) < 1e-11
    end
    for r in (0.0, 1e-9, FARG.rc * (1 - 1e-12), FARG.rc)
        α, β, ψ⁴ = far_adm(FARG, SVector(r, 0.0, 0.0))
        @test 0 < α < 1 && all(isfinite, β) && isfinite(ψ⁴)
    end
    below, above = (far_adm(FARG, SVector(FARG.rc * (1 + s), 0, 0)) for s in (-1e-9, 1e-9))
    @test below[1] ≈ above[1] && below[3] ≈ above[3]
end

@testset "the mass and the angular momentum are a vacuum to leading order, the symmetric moments are not" begin
    # Guards what the sphere holds: the Ricci tensor of `M` and `J` falls two powers beyond
    # its terms (`M/r³`, `J/r⁴`), as `M J/r⁵`; a still symmetric moment leaves `P/r⁴`, the
    # measured reason for `rotation_only`.
    n = SVector(2.0, -1.0, 2.0) / 3
    R(m, r) = maximum(abs, ricci(m, r * n))
    rate(m) = log2(R(m, 1000.0) / R(m, 2000.0))
    J = rotation_only(FARG)
    @test rate(J) > 4.8
    @test 3.9 < rate(FARG) < 4.1
    @test R(FARG, 1000.0) > 100R(J, 1000.0)
    # Isotropic Schwarzschild alone is an exact vacuum.
    @test R(FarField(2.5, zero(PG)), 20.0) < 1e-15
end

@testset "the fit returns the far field a solution was made of" begin
    # Guards the fit's rule and its extrapolation: exact on the form itself, and with a term
    # one power down, `P (1 + c/r)`, removed by the extrapolation.
    made(c) = function (x, y, z)
        a = [far_adm(FarField(FARG.M, PG * (1 + c / norm(q))), SVector(q...)) for q in zip(x, y, z)]
        β = getindex.(a, 2)
        (; gxx=getindex.(a, 3), betax=getindex.(β, 1), betay=getindex.(β, 2), betaz=getindex.(β, 3))
    end
    for c in (0.0, -9.0)
        f = fit_far_field(made(c))
        @test f.M ≈ FARG.M rtol = 1e-10
        @test maximum(abs, f.P - PG) < 1e-9
        @test all(s -> s.form < 1e-10, f.spheres)
    end
    n, w = sphere_rule(8)
    @test sum(w) ≈ 1 && sum(w .* getindex.(n, 1) .^ 4 .* getindex.(n, 3) .^ 2) ≈ 1 / 35
end

@testset "a vertex that blocks share is evaluated once, and a second run evaluates nothing" begin
    # Guards the cost of the sample and its bookkeeping: every point gets its own position's
    # value, the evaluations are the distinct positions, the file answers a second call, and
    # another source or another mesh is another file.
    N = 10
    x = [i / 3 + 1e-14 * b for i in 0:N, j in 0:N, b in 1:3][:]
    y = [j / 7 for i in 0:N, j in 0:N, b in 1:3][:]
    z = zero(x)
    calls = Ref(0)
    f(x, y, z) = (calls[] += length(x); (; a=x .+ 10y, b=sin.(x)))
    mktempdir() do dir
        s = sample_columns(f, x, y, z; source="one", cache=dir)
        @test s.points == s.evaluated == calls[] == (N + 1)^2
        @test maximum(abs, s.columns.a - (x .+ 10y)) < 1e-12
        s2 = sample_columns(f, x, y, z; source="one", cache=dir)
        @test s2.evaluated == 0 && calls[] == (N + 1)^2 && s2.columns == s.columns
        sample_columns(f, x, y, z; source="two", cache=dir)
        sample_columns(f, 2x, y, z; source="one", cache=dir)
        @test calls[] == 3(N + 1)^2 && length(readdir(dir)) == 3
        @test sample_columns(f, x, y, z; source="one").evaluated == (N + 1)^2
    end
end

@testset "the meshes are the design's, and the regions fill the ball once" begin
    # Guards the block counts the costs are estimated from, and the partition the norms are
    # taken over: every vertex in one region, the volumes the ball's.
    count(m) = (f = binary_forest(m); c = [level(k) for k in f.leaves if TreeAMR.patch(f, k) == 1];
                ([sum(==(ℓ), c) for ℓ in 0:2], nleaves(f) - length(c)))
    @test count(MESHES["target"]) == ([152, 296, 1728], 1512)
    @test count(MESHES["smoke"]) == ([152, 296, 1728], 1080)
    @test count(MESHES["wide"]) == ([152, 296, 1728], 1728)
    @test count(MESHES["laptop"]) == ([98, 200, 128], 450)
    g = Regions(; centres=((-15.0, 0.0, 0.0), (15.0, 0.0, 0.0)), core=5, skin=9, waist=7, Lc=60,
                r₀=130, r₁=190, guard=6)
    for (x, k) in (((16.0, 1.0, 0.0), :stars), ((-15.0, 7.0, 0.0), :surface),
                   ((0.0, 0.0, 6.0), :between), ((0.0, 0.0, 8.0), :cube), ((0.0, 58.0, 0.0), :glue),
                   ((0.0, 65.0, 0.0), :glue), ((0.0, 80.0, 0.0), :shells),
                   ((0.0, 150.0, 0.0), :blend), ((0.0, 0.0, 195.0), :beyond))
        @test region(g, x) === k
    end
    # They follow the stars: the same places turned by a quarter.
    q = follow(g, (0.0, -15.0, 0.0), (0.0, 15.0, 0.0))
    @test region(q, (0.0, 16.0, 1.0)) === :stars && region(q, (0.0, 0.0, 6.0)) === :between &&
          region(q, (8.0, 0.0, 0.0)) === :cube
end

@testset "over two ranks the run is the serial one, and restarts at the other rank count" begin
    # Guards what only this directory's code can break over ranks: the folds that find the
    # stars and take the regions' norms, the checkpoints' directory, and the stop, each on
    # agreed values. `mpi_workload.jl` under `mpiexec -n 2`; here, before this process holds
    # problems of its own.
    lines = mktempdir() do out
        mpi = MPI.mpiexec()
        cmd = `$mpi -n 2 $(Base.julia_cmd()) -t1 --project=$(Base.active_project())
               $(joinpath(@__DIR__, "mpi_workload.jl")) $out`
        run(setenv(cmd, mpi.env))
        [readlines(joinpath(out, "n$n.txt")) for n in (0, 2)]
    end
    @test length(lines[1]) == length(lines[2]) ≥ 6
    for (a, b) in zip(lines...)
        ok = mpi_same(a, b)
        @test ok
        ok || @info "a line differs at two ranks" serial = a distributed = b
    end
end

@testset "a binary's start is its solution at every vertex, on both packages, and its stars are where they were put" begin
    # Guards the path from a solution to the coupled state without FUKA, on the made-up
    # binary of `made_up.jl`: a column in the wrong slot, a vertex with another's data, a
    # blend that reaches the stars, and the two folds the series reads.
    b = made_up_start()
    (; run, sample, pts, columns) = b
    p, u = run.p, run.u
    # Inside the blend a vertex holds the solution's numbers, bit for bit.
    inner = [q for q in 1:length(pts) if norm(pts[q]) < 14]
    @test all(q -> (i = pts.index[q]; sample.M.work[i[1:3]..., MHD.M_ALPHA, i[4]] === columns.alpha[q] &&
                    sample.M.work[i[1:3]..., MHD.M_GAMMA, i[4]] === columns.gxx[q]), inner)
    # The metric through TreeGH's state.
    MHD.vertex_metric!(p.vm, sample, 0.0)
    owned = (5:15, 5:15, 5:15)
    m0 = copy(p.vm.M.work[owned..., :, :])
    forget_fill!(p)
    metric_at(p, u, 0.0)
    @test maximum(abs, p.vm.M.work[owned..., 1:10, :] - m0[:, :, :, 1:10, :]) < 1e-12
    @test maximum(abs, p.vm.M.work[owned..., 11:16, :] - m0[:, :, :, 11:16, :]) < 1e-6
    # The regions' volumes are the ball's, and TreeGH's data satisfy its gauge.
    g = Regions(; centres=MADE_UP.centres, core=1, skin=2.4, waist=1, Lc=6, r₀=14, r₁=18, guard=1)
    r = constraint_report(run, g)
    @test sum(q.volume for q in values(r)) ≈ 4π / 3 * 20^3 rtol = 0.1
    @test r[:cube].l2[3] < 1e-6
    # The stars: mirror images, their mass the mesh's, their centres where they were put,
    # and the same two when the first is looked for on the other side.
    s1, s2 = find_stars(run; cut=1e-6)
    @test s1.ρ ≈ s2.ρ rtol = 1e-3
    @test maximum(abs, s1.x .+ s2.x) < 1e-3 && maximum(abs, s1.x .- (2.5, 0, 0)) < 0.05
    M = MHD.conserved_totals(p.mhd, view(u, p.s[2]))[MHD.U_D]
    @test s1.m + s2.m ≈ M rtol = 1e-3
    @test 0.9 < s1.α < 1
    @test map(q -> q.x, find_stars(run; phase=π, cut=1e-6)) == (s2.x, s1.x)
end

@testset "a run stopped and restarted is the run that never stopped, bit for bit, and its series with it" begin
    # Guards `bns.jl`: a state the checkpoint leaves out (the rows, the tallies, the phase the
    # stars are told apart by), a chunk whose steps depend on where the job began, the
    # stop at the walltime, which must leave a checkpoint, and the refusal of other
    # parameters. The first job stops at a walltime already past after its first chunk.
    mktempdir() do dir
        b = made_up_start()
        start = joinpath(dir, "start.h5")
        made_up_save(start, b)
        kw = (; table=b.table, start, t_end=0.06, chunk=0.02, every=2, cut=1e-6)
        whole = evolve_binary(; kw...)
        @test whole.done && length(whole.rows) == 4 && all(isfinite, whole.run.u)
        ck(n) = joinpath(dir, "job$n", "ck")
        first_job = evolve_binary(; kw..., checkpoint=ck(1), walltime=1e-3, clock=time() - 1)
        @test !first_job.done && length(first_job.rows) == 1 && readdir(ck(1)) == ["chunk-000000.h5"]
        second = evolve_binary(; kw..., t_end=0.02, checkpoint=ck(2), restart_from=ck(1))
        @test second.done && readdir(ck(2)) == ["chunk-000001.h5"]
        seen = Any[]
        last_job = evolve_binary(; kw..., checkpoint=ck(3), restart_from=ck(2),
                                 record=(r, first) -> push!(seen, r))
        @test last_job.done && last_job.run.u == whole.run.u
        same(a, b) = all(k -> k === :wall || isequal(a[k], b[k]), keys(a))
        @test length(seen) == 4 && all(map(same, whole.rows, seen))
        @test readdir(ck(3)) == ["chunk-000002.h5", "chunk-000003.h5"]
        @test_throws "chunk" evolve_binary(; kw..., chunk=0.01, restart_from=ck(3))
        @test_throws "cfl_mhd" evolve_binary(; kw..., cfl_mhd=0.4, restart_from=ck(3))
        @test_throws "whole number" evolve_binary(; kw..., t_end=0.05)
        @test_throws "nothing to run from" evolve_binary(; b.table, t_end=1)
        # The matter's factor: a start runs at 0.8, in fewer steps, and records it; a checkpoint
        # from before the factor was recorded goes on at the 0.4 it ran at, and refuses another.
        blank = MHD.load_run(start).recipe
        recipe = MHD.load_run(joinpath(ck(3), "chunk-000003.h5")).recipe
        @test recipe.cfl_mhd == 0.8 == matter_cfl(blank, :ppm) == matter_cfl(recipe, :ppm)
        @test matter_cfl(blank, :mp5) == 0.2
        kw2 = (; kw..., chunk=0.05)
        slow = evolve_binary(; kw2..., t_end=0.1, cfl_mhd=0.4)
        half = evolve_binary(; kw2..., t_end=0.05, cfl_mhd=0.4, checkpoint=ck(4))
        @test evolve_binary(; kw2..., t_end=0.05).rows[end].steps < half.rows[end].steps
        file = joinpath(ck(4), "chunk-000001.h5")
        save_start(file, half.run, Base.structdiff(MHD.load_run(file).recipe, (; cfl_mhd=0));
                   t=half.t, chunk=1, steps=half.rows[end].steps, state=(; rows=as_columns(half.rows)))
        @test !haskey(MHD.load_run(file).recipe, :cfl_mhd)
        on = evolve_binary(; kw2..., t_end=0.1, restart_from=ck(4))
        @test on.run.u == slow.run.u && on.rows[end].steps == slow.rows[end].steps
        @test_throws "cfl_mhd" evolve_binary(; kw2..., t_end=0.1, cfl_mhd=0.8, restart_from=ck(4))
        # What the series says of a run this short: the masses kept net of the reset, and
        # the phase the stars' own.
        r = whole.rows[end]
        @test abs(r.ΔM - r.injected) < 1e-12 * r.M
        @test r.φ_Ωt ≈ r.φ - MADE_UP.Ω * r.t && abs(r.φ) < 0.1
    end
end
