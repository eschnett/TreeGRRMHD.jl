# Rung P0's claim against an earlier tree (step 23, "Every patch: the ladder" in
# `CODE.md`): with `layout = nothing` the geometry provider changes nothing, bit for bit.
# The script runs the same cases on whichever TreeGRRMHD the environment loads and writes
# what it computed; a second call compares two such files.
#
#     julia --project=<tree A> bin/bitwise_compare.jl run out=a.jls
#     julia --project=<tree B> bin/bitwise_compare.jl run out=b.jls
#     julia bin/bitwise_compare.jl compare a=a.jls b=b.jls
#
# `run` uses only verbs and cases both trees have (it runs on `main` from before step 23,
# commit 6c692ba, as on the branch). One case of each kind:
#
# - `shocktube`: Balsara 1 in 1D (PPM, 200 cells), the Dirichlet hooks and the walls'
#   rates;
# - `rotor`: the magnetic rotor in 2D (64², MC), its Dirichlet hooks on every face;
# - `cowling_vertex`: the 3D Cowling star on two levels (`tov_boxes!`) with the vertex
#   metric (`VertexMetricSet`, filled from `SampledADM`), the coupling contract's path;
# - `star_neutrinos`: the same star on `Analytic(TOVMetric)` with M0's neutrinos, gray
#   rates, the optical depth and their feedback.
#
# For each, `du` after one right-hand side of the initial data at `t = 0`, and the state
# after a few steps (`evolve!`, or for the vertex metric the script's own loop over
# IMEXRungeKutta, as `bin/tov_study.jl` runs it). `compare` holds each array of one file
# to the other's by `===` of every element's bits (`reinterpret(UInt64, …)`), and prints a
# line per array: equal, or how many elements differ and by how much at most; and what one
# right-hand side allocates on each tree (KernelAbstractions' CPU launches).

using TreeAMR
using TreeGRRMHD
using Serialization

const MHD = TreeGRRMHD
const IRK = MHD.IRK

args = Dict(split(a, "="; limit=2) for a in ARGS[2:end])

# One right-hand side of the case's initial data.
function first_rhs(p, case)
    u = exact_state(p, case, 0.0)
    p.neutrinos === nothing || MHD.initial_depth!(p, u, 0.0)
    du = similar(u)
    MHD.mhd_rhs!(du, u, p, 0.0)
    # What a right-hand side allocates once compiled: KernelAbstractions' CPU launches,
    # which capture each kernel's arguments; the kernels themselves allocate nothing.
    bytes = @allocated MHD.mhd_rhs!(du, u, p, 0.0)
    return du, bytes
end

function shocktube()
    case = balsara_case(Float64, 1; roots=4)
    p = MHDProblem(mhd_fields(Float64, Forest{Float64}(case.roots; N=50,
                                                       periodic=case.periodic,
                                                       extents=case.extents)),
                   case; limiter=:ppm)
    du, bytes = first_rhs(p, case)
    r = evolve!(case, Val(1); N=50, t_end=0.01, limiter=:ppm)
    return (; du, u=r.u, nsteps=r.nsteps, bytes)
end

function rotor()
    case = magnetic_rotor_case(Float64; roots=4)
    p = MHDProblem(mhd_fields(Float64, Forest{Float64}(case.roots; N=16,
                                                       periodic=case.periodic,
                                                       extents=case.extents)),
                   case; limiter=:mc)
    du, bytes = first_rhs(p, case)
    r = evolve!(case, Val(2); N=16, t_end=0.01, limiter=:mc)
    return (; du, u=r.u, nsteps=r.nsteps, bytes)
end

const STAR = tov_case(Float64; L=16, roots=2)

function star_forest()
    forest = Forest{Float64}(STAR.roots; N=10, periodic=STAR.periodic, extents=STAR.extents)
    tov_boxes!(forest, STAR; levels=1)
    return forest
end

f_exp!(du, u, p, t) = (MHD.prepare!(p.mhd, u, t; p.metric); MHD.rhs!(du, p.mhd,
                                                                     t; p.metric))
solve_imp!(U, u★, γΔt, p, t) = MHD.stage_solve!(U, u★, γΔt, p.mhd, t; p.metric)
stage_limit!(u, _, p, t) = MHD.stage_limit!(u, p.mhd, t; p.metric)
step_limit!(u, _, p, t) = MHD.step_limit!(u, p.mhd, t; p.metric)

function cowling_vertex()
    forest = star_forest()
    mhd = MHDProblem(mhd_fields(Float64, forest), STAR; limiter=:mc)
    vm = VertexMetricSet(Float64, forest; boundary=STAR.provider)
    metric = MHD.vertex_metric!(vm, SampledADM(STAR.provider.metric, vm, 0.0), 0.0)
    p = (; mhd, metric)
    u = exact_state(mhd, STAR, 0.0)
    du = similar(u)
    f_exp!(du, u, p, 0.0)
    bytes = @allocated f_exp!(du, u, p, 0.0)
    nsteps = 3
    dt = 0.4 / (3 * MHD.max_rate(mhd, u, 0.0; metric))
    prob = IRK.IMEXProblem(f_exp!, solve_imp!, u, (0.0, nsteps * dt), p)
    integ = IRK.init(prob, IRK.IMEXSSP3433(); dt, stage_limiter=stage_limit!,
                     step_limiter=step_limit!, partition=:even, alias_u0=true)
    MHD.with_step_cache(() -> IRK.solve!(integ), mhd)
    return (; du, u=copy(integ.u), nsteps=integ.nsteps, bytes)
end

const NU = M0Leakage(GrayRates{Float64}(; κa=(4.0, 1.0, 0.0), κs=(1.0, 1.0, 2.0),
                                        η=(0.05, 0.02, 0.03), E=(1e-3, 1.2e-3, 1.5e-3));
                     center=(0.0, 0.0, 0.0), r_core=1.0, feedback=true, optical_depth=true)

function star_neutrinos()
    p = MHDProblem(mhd_fields(Float64, star_forest()), STAR; limiter=:mc, neutrinos=NU)
    du, bytes = first_rhs(p, STAR)
    r = evolve!(STAR, Val(3); N=10, t_end=0.5, limiter=:mc, neutrinos=NU,
                refine=forest -> tov_boxes!(forest, STAR; levels=1))
    return (; du, u=r.u, nsteps=r.nsteps, bytes)
end

const CASES = (; shocktube, rotor, cowling_vertex, star_neutrinos)

function main(args)
    if ARGS[1] == "run"
        out = args["out"]
        results = Dict{Symbol,Any}()
        for (name, f) in pairs(CASES)
            t = @elapsed results[name] = f()
            r = results[name]
        println("$name: $(r.nsteps) steps, $(length(r.u)) numbers, a right-hand side ",
                "allocates $(r.bytes) bytes, ", round(t; digits=1), " s")
        end
        results[:version] = string(pkgversion(MHD), " ", pathof(MHD))
        serialize(out, results)
    elseif ARGS[1] == "compare"
        a, b = deserialize(args["a"]), deserialize(args["b"])
        println("a: ", a[:version], "\nb: ", b[:version])
        same = true
        for name in keys(CASES)
            println("$name: a right-hand side allocates $(a[name].bytes) bytes in a, ",
                    "$(b[name].bytes) in b")
        end
        for name in keys(CASES), key in (:du, :u)
            x, y = getproperty(a[name], key), getproperty(b[name], key)
            bx, by = reinterpret(UInt64, Array(x)), reinterpret(UInt64, Array(y))
            if length(bx) == length(by) && all(i -> bx[i] === by[i], eachindex(bx))
                println("$name.$key: equal to the bit, $(length(bx)) numbers",
                        key === :u ? ", after $(a[name].nsteps) steps" : "")
            else
                same = false
                n = length(bx) == length(by) ? count(i -> bx[i] !== by[i],
                                                     eachindex(bx)) : -1
                d = n ≥ 0 ? maximum(abs, Array(x) .- Array(y)) : NaN
                println("$name.$key: DIFFERENT, $n of $(length(bx)) numbers, max |Δ| = $d")
            end
        end
        println(same ? "every array equal to the bit" : "the trees differ")
        exit(same ? 0 : 1)
    else
        error("bitwise_compare.jl: the first argument is `run` or `compare`, got $(ARGS[1])")
    end
    return nothing
end

main(args)
