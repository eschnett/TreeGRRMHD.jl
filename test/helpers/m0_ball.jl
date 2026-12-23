# The neutrinos' shared cases (steps 17–20, rungs 8b–8g): M0's ball of cold gas and its
# gray rates, the steady radial solution, the run in the uniform medium and its cells and
# error (`m0_tests.jl`), and the optical depth's forest (`optical_depth_tests.jl`), which
# `neutrino_coupling_tests.jl` and `neutrino_star_tests.jl` use too, and
# `bin/m0_ball.jl` at production size. Moved out of the two test files when every test
# file came to run on its own. A helper, not a test: every test process includes it first
# (`TEST_HELPERS` in `test_groups.jl`). Uses `computed_once`.

const M0 = TreeGRRMHD

# A ball of cold gas at rest in flat space, `ρ` exponential in `r` from 1
# inside `r_in` to 1/4 outside `r_out`, under a uniform pressure: the
# explosion case's profile with equal pressures and no field. The contrast
# is mild because the scheme reconstructs entropy and density apart, and a
# steep ramp at uniform pressure moves the gas (step 18: v ≈ 0.09 at a
# 1000:1 ramp over three cells); here |v| stays below 3e−5. On a `layout` (step 31) the
# case's zero potential is declared static, which the hook at its sphere needs (AMR-21).
function m0_ball(; L=0.8, roots=2, r_in=0.2, r_out=0.7, ρ_in=1.0, ρ_out=0.25, p=1e-4,
                 dim=3, layout=nothing)
    T = Float64
    eos = M0.explosion_gas(T, 4 // 3)
    s₁ = M0.EntropyEOS.polytropic_entropy(eos, one(T))
    w = M0.MultiDCase{:explosion,T}(r_in, r_out, ρ_in, ρ_out, p, p, 0.0, 4 / 3, s₁, s₁,
                                    0.5, true)
    return MHDCase(T, Val(dim); fields=M0.WaveFields(w), potential=M0.WavePotential(w),
                   eos=eos, M0.recovery_options(eos, 1e-10)..., model=IdealConductor(),
                   𝔅̄=SVector(0.0, 0.0, 0.0), periodic=false,
                   extents=ntuple(_ -> (-L, L), Val(dim)), roots=roots, layout,
                   static_potential=layout !== nothing)
end

const M0_GRAY = GrayRates{Float64}(; κa=(4.0, 1.0, 0.0), κs=(0.0, 0.0, 0.0),
                                   η=(1.0, 1.0, 1.0), E=(0.01, 0.02, 0.03))
const M0_THIN = M0Leakage(M0_GRAY; center=(0.0, 0.0, 0.0), r_core=0.001, feedback=false,
                          optical_depth=false)

# The steady radial solution of `(r² n)′ = (η − κ n) r²` in the uniform medium
# (`ρ = 1`): `r² n = (η/κ)(r² − 2r/κ + 2(1 − e^{−κr})/κ²)`, and `η r³/3`
# without absorption. In flat space at rest `N = n`.
m0_exact(η, κ, r) = κ == 0 ? η * r / 3 :
                    η / κ * (r^2 - 2r / κ + 2 / κ^2 * (1 - exp(-κ * r))) / r^2

# The run in the uniform medium (the ball's profile with `ρ_out = ρ_in = 1`)
# on 16³ (`roots = 2`) or 32³ (`roots = 4`), to `t_end`: the radially
# streaming solution at `r ≤ t` has reached its steady state exactly, since
# its past light cone along the ray holds the whole ray. The medium is the
# scheme's exact steady state (|v| ≈ 1e−19): with the ball's ramp the matter
# scheme smears the density's kinks at rest, and the M0 error measured
# against the initial density grew with time (step 18: 1.3e−3 at t = 0.7,
# 2.1e−3 at t = 1.2 on 16³).
m0_ball_run(roots, t_end) = computed_once((:m0_ball, roots, t_end)) do
    evolve!(Float64, m0_ball(; roots, ρ_out=1.0), Val(3); N=8, t_end=t_end, limiter=:mc,
            neutrinos=M0_THIN)
end

# `(x, N, 𝓔)` of species `i` at every owned cell of a run's state.
function m0_cells(r, i)
    p, u = r.p, r.u
    uN = statearray(u, p.sets, M0.SEG_NU)
    out = Tuple{NTuple{3,Float64},Float64,Float64}[]
    for b in axes(uN, 5), idx in CartesianIndices(size(uN)[1:3])
        x = coordinates(p.f.U, b, Tuple(idx) .+ 3)
        push!(out, (x, uN[Tuple(idx)..., M0.nu_N(i), b], uN[Tuple(idx)..., M0.nu_E(i), b]))
    end
    return out
end

function m0_error(r, i, rmax)
    errs = [abs(N - m0_exact(M0_GRAY.η[i], M0_GRAY.κa[i], sqrt(sum(abs2, x))))
            for (x, N, _) in m0_cells(r, i) if sqrt(sum(abs2, x)) ≤ rmax]
    return sum(errs) / length(errs)
end

# A forest on `[−1, 1]ᴰ` with `roots` per dimension and outer faces, for the optical depth.
od_forest(::Val{D}, roots) where {D} =
    Forest(ntuple(_ -> roots, D); N=8, periodic=ntuple(_ -> false, D),
           extents=ntuple(_ -> (-1.0, 1.0), D))
