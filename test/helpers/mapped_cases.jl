# What the mapped-patch tests share (steps 24–26, rungs P1a, P1b and P2 of "Every patch:
# the ladder" in `CODE.md`): the ideal gas and its plane waves with no field on the box
# `[0, 1]ᴰ` under a wavy layout (`helpers/wavy_box.jl`), the problem on a layout, the owned
# cells, the convergence rates, the uniform ideal state with a uniform field, and the
# bitwise comparison. Moved out of `mapped_cells_tests.jl`, `mapped_fields_tests.jl` and
# `geometry_tests.jl`, whose names `mapped_fields_tests.jl` and `annulus_tests.jl` used,
# when every test file came to run on its own. A helper, not a test: every test process
# includes it first (`TEST_HELPERS` in `test_groups.jl`), after `helpers/wavy_box.jl`.

using TreeMultiPatch: layout_forest

const MC = TreeGRRMHD
const MC_EOS = TreeGRRMHD.EntropyEOS
const MC_GAS = MC.case_gas(Float64, 5 // 3)

# A plane wave on the ideal gas, with no field, on the box `[0, 1]ᴰ`: `k` the wave
# vector (`2π` times integers, one period across the box along each axis), `v₀` the
# background flow. The entropy wave carries `ρ = ρ₀(1 + A sin(k·(x − v₀ t)))` at the
# uniform pressure `p₀`, an exact solution at any amplitude; the sound wave is the linear
# acoustic wave about a fluid at rest, `ρ = ρ₀(1 + A sin φ)`, `v = c_s A sin φ k̂`,
# isentropic, `φ = k·x − c_s|k|t`, `c_s² = Γp₀/(ρ₀h₀)`, exact to `O(A²)`. `A = 0` is a
# uniform flow. In the gas's entropy window for `p₀ = ρ₀ = 1` and `A ≤ 1/10`. The entropy
# is the ideal gas's `s(K) = s(K₀) + ln(K/K₀)/(Γ − 1)` (checked against EntropyEOS's
# `polytropic_entropy`, which allocates, at construction), so that the callback allocates
# nothing in a kernel.
struct MCPlaneWave{T}
    k::SVector{3,T}
    v₀::SVector{3,T}
    ρ₀::T
    p₀::T
    Γ::T
    A::T
    c_s::T
    sound::Bool
    s₀::T
end

@inline mc_entropy(w::MCPlaneWave, K) = w.s₀ + log(K * w.ρ₀^w.Γ / w.p₀) / (w.Γ - 1)

@inline function (w::MCPlaneWave{T})(x::SVector{3,T}, t) where {T}
    kn = sqrt(sum(w.k .* w.k))
    if w.sound
        a = w.A * sin(sum(w.k .* x) - w.c_s * kn * t)
        ρ, K, v = w.ρ₀ * (1 + a), w.p₀ / w.ρ₀^w.Γ, w.v₀ + (w.c_s * a / kn) * w.k
    else
        ρ = w.ρ₀ * (1 + w.A * sin(sum(w.k .* (x - w.v₀ * t))))
        K, v = w.p₀ / ρ^w.Γ, w.v₀
    end
    z = zero(SVector{3,T})
    return ρ, v, mc_entropy(w, K), T(1 // 2), z, z
end

struct MCNoPotential end
@inline (::MCNoPotential)(x::SVector{3,T}, t) where {T} = zero(SVector{3,T}), zero(T)

function mc_wave_case(D; sound=false, A=0.0, k=ntuple(_ -> 1, D), v₀=(0.0, 0.0, 0.0),
                      roots, layout=nothing, provider=Flat(), 𝔅̄=nothing)
    ρ₀, p₀, Γ = 1.0, 1.0, 5 / 3
    c_s = sqrt(Γ * p₀ / (ρ₀ + Γ / (Γ - 1) * p₀))
    kv = SVector{3}(ntuple(i -> i ≤ D ? 2π * k[i] : 0.0, 3))
    s₀ = MC_EOS.polytropic_entropy(MC_GAS, p₀ / ρ₀^Γ)
    w = MCPlaneWave(kv, SVector{3}(Float64.(v₀)), ρ₀, p₀, Γ, Float64(A), c_s, sound, s₀)
    @assert mc_entropy(w, 0.8) ≈ MC_EOS.polytropic_entropy(MC_GAS, 0.8) rtol = 1e-14
    return MHDCase(Float64, Val(D); fields=w, potential=MCNoPotential(), eos=MC_GAS,
                   MC.recovery_options(MC_GAS, 1e-9)..., model=Vacuum(), provider, 𝔅̄,
                   periodic=true, extents=ntuple(_ -> (0.0, 1.0), D),
                   roots=ntuple(_ -> roots, D), layout)
end

mc_box(D, roots; ε=0.04, frame=:mesh) =
    WavyBox(ntuple(_ -> 0.0, D), ntuple(_ -> 1.0, D), ntuple(_ -> roots, D), ε; frame)

mc_problem(case, layout; N=8, limiter=:mc) =
    MHDProblem(mhd_fields(Float64, layout_forest(Float64, layout; N); layout), case;
               limiter)

# Every owned cell's index and block, of a problem's cell set.
mc_cells(p::MHDProblem{T,D}) where {T,D} =
    [(Tuple(I), b) for b in 1:nblocks(p.f.U)
     for I in CartesianIndices(ntuple(_ -> p.f.U.forest.N, D))]

# The convergence rates between successive resolutions.
mc_rates(errs) = log2.(errs[1:(end - 1)] ./ errs[2:end])

# A uniform ideal state with a uniform field: the background `𝔅̄`, the flow `v`, `E = −v ×
# B` in the case's metric.
struct MFUniform{T}
    ρ::T
    v::SVector{3,T}
    s::T
    E::SVector{3,T}
    B::SVector{3,T}
end
@inline (u::MFUniform{T})(x::SVector{3,T}, t) where {T} =
    (u.ρ, u.v, u.s, T(1 // 2), u.E, u.B)

# Two `Float64` arrays equal bit for bit, signed zeros and NaNs included.
bits_equal(a, b) = size(a) == size(b) && reinterpret(UInt64, a) == reinterpret(UInt64, b)
