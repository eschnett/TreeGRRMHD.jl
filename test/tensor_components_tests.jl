# Step 27a: the sets as tensor components; step 28, the staggered sets as chart
# components in groups (AMR-16, TreeAMR 0.3.9; `chart_components`). Every Cartesian set a
# schedule is built for declares its variables as components of TreeAMR's `TensorField`s
# (TreeAMR 0.3.6, its M24; `set_components` in `src/fieldsets.jl`, "Every patch:
# symmetric balls" in `CODE.md`),
# and TreeAMR derives what a mirror, a quarter turn and a half turn do to each variable.
# Every forest of this package today is a brick without mirrors or turns, where the
# derivation changes nothing; it is checked here on the forests that have them, against the
# keywords written by hand the way a downstream writes them (TreeHydro's `state_parity`,
# TreeGeneralizedHarmonic's `_component_parity` and `_component_rotation`), independently of
# TreeAMR's `src/tensors.jl`.

using KernelAbstractions: CPU

const TC = TreeGRRMHD

# Each Cartesian set's variables written out by hand, slot by slot ("Field sets" in
# `CODE.md`, and the slot constants in `src/`): a field's name and its index tuple.
const TC_DECLARED = (
    U=[(:D, ()), (:S, (1,)), (:S, (2,)), (:S, (3,)), (:τ, ()), (:DYₑ, ()), (:Ds, ()),
       (:𝔈, (1,)), (:𝔈, (2,)), (:𝔈, (3,))],
    W=[(:ρ★, ()), (:s, ()), (:Yₑ, ()), (:u, (1,)), (:u, (2,)), (:u, (3,)), (:E, (1,)),
       (:E, (2,)), (:E, (3,))],
    Φ=[(:Φ̃, ())],
    Mv=vcat([(:α, ()), (:β, (1,)), (:β, (2,)), (:β, (3,))],
            [(:γ, (i, j)) for i in 1:3 for j in i:3], [(:K, (i, j)) for i in 1:3 for j in i:3]),
    Nν=[(:ν, ()) for _ in 1:6],
    Nτ=[(:τ, ()) for _ in 1:12])

# A component's parity under the mirror of axis `d`: odd where `d` occurs an odd number of
# times among its indices.
tc_parity(idx, D) = ntuple(d -> isodd(count(==(d), idx)) ? OddParity : EvenParity, D)

# The signed variable map of a turn in the plane `(d1, d2)`, index by index: under the
# quarter turn an index `d1` reads `d2` with a minus sign and `d2` reads `d1`, under the half
# turn both read themselves with a minus sign; the image of a symmetric tensor's indices
# sorted, and looked up among the set's variables. A scalar reads itself (a set of scalars
# only, `Nν` and `Nτ`, has every variable its own image).
function tc_turn(decl, d1, d2; half)
    return map(enumerate(decl)) do (v, (name, idx))
        isempty(idx) && return v
        s = 1
        img = map(idx) do i
            half && i in (d1, d2) && (s = -s; return i)
            !half && i == d1 && (s = -s; return d2)
            return !half && i == d2 ? d1 : i
        end
        return s * findfirst(==((name, Tuple(sort(collect(img))))), decl)
    end
end

# The keywords for the maps `forest` has.
function tc_keywords(decl, forest::Forest{D}, turn) where {D}
    kw = (; parity=[tc_parity(idx, D) for (_, idx) in decl])
    turn === :quarter && (kw = merge(kw, (; rotation=tc_turn(decl, 1, 2; half=false))))
    turn === :half && (kw = merge(kw, (; halfturn=tc_turn(decl, 1, 2; half=true))))
    return kw
end

# The bricks with mirrors and turns: a mirror at the low face of every axis; the quarter and
# the half turn as a seam of the `(x, y)` plane, in 3D over a mirror at the low face of `z`,
# as an octant's (TreeAMR's `seam_forests`).
function tc_forests(D)
    out = Any[("mirrors", Forest{Float64}(ntuple(_ -> 2, D); N=8,
                                         reflecting=ntuple(_ -> (true, false), D)), nothing)]
    if D >= 2
        zlow = ntuple(d -> d == 3 ? (true, false) : (false, false), D)
        push!(out, ("a quarter turn", Forest{Float64}(ntuple(_ -> 2, D); N=8, reflecting=zlow,
                                                     rotating=(1, 2)), :quarter))
        push!(out, ("a half turn", Forest{Float64}(ntuple(_ -> 2, D); N=8, reflecting=zlow,
                                                  halfturn=(1, 2)), :half))
    end
    return out
end

@tier_each (D == 2 ? :quick : :gate) @testset "Each Cartesian set's derived declarations are the hand-written keywords: D=$D" for
        D in 1:3
    # Guards the declarations of step 27a: a slot declared as the wrong component (a vector
    # slot as a scalar, `S_x` where `S_y` is stored, an upper triangle in another order), a
    # missing or extra slot, or a set not closed under a turn, shows here as a parity, a
    # rotation or a half turn that differs from the keywords a downstream writes by hand —
    # the declaration every mirror and turn would act through on a symmetric ball.
    sets = D == 3 ? keys(TC_DECLARED) : filter(!=(:Mv), keys(TC_DECLARED))
    for (what, forest, turn) in tc_forests(D), set in sets
        decl = TC_DECLARED[set]
        cs = TC.set_components(set)
        @test length(cs) == length(decl)
        centering = set in (:Φ, :Mv) ? vertexcentered(D) : cellcentered(D)
        fc = FieldSet{Float64}(forest, length(cs); G=3, centering, components=cs)
        fk = FieldSet{Float64}(forest, length(cs); G=3, centering,
                               tc_keywords(decl, forest, turn)...)
        same = isequal(fc.parity, fk.parity) && isequal(fc.rotation, fk.rotation) &&
               isequal(fc.halfturn, fk.halfturn)
        same || @info "$set on $what in $(D)D differs" fc.parity fk.parity fc.rotation fk.rotation fc.halfturn fk.halfturn
        @test same
        # The host copy of a device's set is built with the same declarations.
        h = TC.host_twin(fc)
        @test h.components == cs && isequal(h.parity, fc.parity) &&
              isequal(h.rotation, fc.rotation) && isequal(h.halfturn, fc.halfturn)
    end
    # One anchor written out in full: `U` under the quarter turn, `S_x → −S_y`, `𝔈_x → −𝔈_y`.
    if D >= 2
        _, q, _ = tc_forests(D)[2]
        U = FieldSet{Float64}(q, TC.NU; G=3, components=TC.set_components(:U))
        @test U.rotation == [1, -3, 2, 4, 5, 6, 7, -9, 8, 10]
    end
end

@testset "The sets the package builds carry their components; the staggered sets in the chart basis, grouped" begin
    # Guards a constructor that drops `components`: a Cartesian set built without them
    # cannot be built on a reflecting or turning forest at all; and the staggered sets'
    # declarations (AMR-16, TreeAMR 0.3.9): a staggered set declared in the Cartesian basis
    # states what is false on a patch whose axes are not the Cartesian ones, a member left
    # out of its chart group is refused across a glue that exchanges its axes, and a
    # component past `D` declared in the chart basis would leave its ghosts beyond a
    # kinked glue unwritten, where as a Cartesian scalar it is interpolated.
    forest = Forest{Float64}((2, 2, 2); N=10)
    f = mhd_fields(Float64, forest)
    @test f.U.components == TC.set_components(:U)
    @test f.W.components == TC.set_components(:W)
    @test f.Φ.components == TC.set_components(:Φ)
    @test all(s -> s.components === nothing, (f.B..., f.P, f.X))
    A = TensorField(:A, 1; basis=:chart)
    @test [only(f.A[j].components) for j in 1:3] == [A[1], A[2], A[3]]
    @test [only(f.EMF[j].components) for j in 1:3] ==
          [TensorField(:EMF, 1; basis=:chart)[j] for j in 1:3]
    FS = TensorField(:FS, 2; basis=(:cartesian, :chart))
    @test all(d -> f.F[d].components[2:4] == [FS[i, d] for i in 1:3], 1:3)
    @test all(d -> f.F[d].components[1] == TensorField(:FD, 1; basis=:chart)[d], 1:3)
    @test f.AG.sets === f.A && f.FG.sets === f.F && f.EG.sets === f.EMF
    # In 2D the group is the two members along the mesh's axes, and `A_z` a Cartesian
    # component, a scalar at the vertices that no map moves.
    f2 = mhd_fields(Float64, Forest{Float64}((2, 2); N=10))
    @test f2.AG.sets === f2.A[1:2] && f2.EG.sets === f2.EMF[1:2]
    @test only(f2.A[3].components) == TensorField(:A, 1)[3]
    @test only(f2.A[3].components) != A[3]
    periodic = Forest{Float64}((2, 2, 2); N=10, periodic=(true, true, true))
    @test VertexMetricSet(Float64, periodic; boundary=nothing).M.components ==
          TC.set_components(:Mv)
    @test TC.OpticalDepth(Float64, forest).Nτ.components == TC.set_components(:Nτ)
    gray = GrayRates{Float64}(; κa=(0.0, 0.0, 0.0), κs=(0.0, 0.0, 0.0), η=(0.0, 0.0, 0.0),
                              E=(1.0, 1.0, 1.0))
    nu = TC.m0_state(M0Leakage(gray; center=(0.0, 0.0, 0.0), r_core=0.001, feedback=false,
                               optical_depth=false),
                     f, TC.default_ops_U(), CPU(), TC.case_gas(Float64, 5 // 3), Cartesian())
    @test nu.Nν.components == TC.set_components(:Nν)
    @test all(d -> nu.Fν[d].components ==
                   [TensorField(Symbol(:F, q, i), 1; basis=:chart)[d]
                    for i in 1:3 for q in (:N, :𝓔)], 1:3)
    @test nu.FνG.sets === nu.Fν
    @test_throws "chart_components" TC.set_components(:A)
    @test_throws "declares none" TC.chart_components(:B, 3, 1)
end
