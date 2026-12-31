# A made-up binary for the tests, which have no FUKA: two balls of a polytropic gas moving
# past each other in the far field's own metric, on a small ball. It solves nothing, and
# nothing here needs a solution: every number of it is known at every point.

const MADE_UP = (; centres=((-2.5, 0.0, 0.0), (2.5, 0.0, 0.0)), R★=2.0, M★=1.0, mb=0.0, Ω=0.02)
const MADE_UP_MESH = BinaryMesh(; ball=(6, 12.8, 20, (2, 1, 1)), N=10, boxes=[], blend=(14, 18))
const MADE_UP_ρ_MIN = 1e-10

made_up_far() = FarField(0.01, SMatrix{3,3}(-2e-5, 6e-3, 3e-4, -9e-4, 1e-5, -2e-4, 5e-4, 7e-4, 4e-5);
                         rc=1.0)

function made_up_table()
    gas = MHD.tov_gas(Float64; K=100, Γ=2)
    s = E.polytropic_entropy(gas, 100.0)
    return (; eos=gas, thermo=ρ -> (s, 0.5))
end

# The solution as FUKA's columns.
function made_up_solution(x, y, z)
    far = made_up_far()
    X = [SVector(q...) for q in zip(x, y, z)]
    a = [far_adm(far, q) for q in X]
    K = [SpacetimeMetrics.ExtrinsicCurvature(far, SVector(0.0, q...)) for q in X]
    k(i, j) = getindex.(K, i, j)
    ρ = [max(0.0, 1e-3 * (1 - ((abs(q[1]) - 2.5)^2 + q[2]^2 + q[3]^2) / 4)) for q in X]
    o, g = zero(x), getindex.(a, 3)
    return (; alpha=getindex.(a, 1), betax=[q[2][1] for q in a], betay=[q[2][2] for q in a],
            betaz=[q[2][3] for q in a], gxx=g, gxy=o, gxz=o, gyy=g, gyz=o, gzz=g, kxx=k(1, 1),
            kxy=k(1, 2), kxz=k(1, 3), kyy=k(2, 2), kyz=k(2, 3), kzz=k(3, 3), rho=ρ, eps=o, press=ρ,
            velx=o, vely=0.05 .* sign.(x), velz=o)
end

function made_up_start(T=Float64; comm=nothing, backend=CPU())
    table = made_up_table()
    run = binary_problems(T, MADE_UP_MESH, made_up_far(), table; ρ_min=MADE_UP_ρ_MIN, MADE_UP.M★,
                          comm, backend)
    pts = MHD.sample_points(run.p.mhd; r₁=MADE_UP_MESH.blend[2])
    columns = sample_columns(made_up_solution, Float64.(pts.x), Float64.(pts.y), Float64.(pts.z);
                             source="made up").columns
    s = binary_start!(run, table, pts, columns; r₀=T(MADE_UP_MESH.blend[1]))
    return (; run, table, pts, columns, s.sample)
end

made_up_save(path, b) =
    save_start(path, b.run, binary_recipe(MADE_UP_MESH, made_up_far(), MADE_UP; source="made up",
                                          ρ_min=MADE_UP_ρ_MIN))
