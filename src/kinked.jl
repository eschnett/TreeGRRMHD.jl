# Beyond a kinked glue (step 28, rung P4; "Across a glue" in `CODE.md`). A chart component
# is no scalar across a kink, so TreeAMR leaves the ghosts of `A_d`'s chart group beyond a
# kinked glue unwritten (its M25, until AMR-17), and a curl taken across the line between a
# patch's own edges and the ghosts there would hand the reconstruction an `O(h)` field. So
# beyond a kinked glue the fields come from the cells' interpolated set `W`, which carries,
# on a layout with a kinked glue, the cell's Cartesian densitized `𝔅ⁱ` and its Cartesian
# `A_i` (`W_B`, `W_A`):
#
# 1. at the owned cells, before `W`'s fill, `𝔅ⁱ` from the cell's faces (`cell_field`) and
#    `A_i = K^a_i Ā_a` from the mean `Ā_a` of its edges along each axis
#    ([`kinked_slots!`](@ref));
# 2. after `W`'s fill, every stored face of `B_d` beyond a kinked glue takes the mean of
#    its one or two stored cells' `𝔅` projected on its own area `𝐒_d`, every stored edge
#    of a chart member `A_a` the mean of its stored cells' `A_i` contracted with its chord
#    `ℓ_a`, and `W` is floored there into the EOS's window ([`kinked_ghosts!`](@ref);
#    AMR-18, whose bounded interpolation would make the floor unnecessary); and
# 3. `ghost_kernel!` takes a ghost cell's field there from its `𝔅ⁱ`.
#
# A point is beyond a kinked glue when it lies past a face of its block that
# [`kinked_faces`](@ref) marks: outside its patch's box across such a face. Every other
# stored face is `curl A`, as on a brick. Such a ghost is not divergence-free, and nothing
# asks it to be: no owned face is ever computed from it. The edges beyond a kinked glue
# are read by the gauge only (`ψ` at the vertices of a glued face, and the gauge flux
# there); `A_z`, a Cartesian scalar in 2D, is interpolated by TreeAMR.

# Whether the local point `n` of staggers `C` lies beyond a kinked face of its block, `kf`
# its block's `(low, high)` flags per dimension: past the low face (`n ≤ 0`; a vertex-like
# `n = 1` lies on the face itself), or past the high one (`n ≥ N + 1 + C`).
@inline beyond_kinked(kf::NTuple{D,NTuple{2,Bool}}, n::NTuple{D,Int}, C::NTuple{D,Int},
                      N) where {D} =
    any(ntuple(e -> (@inbounds(kf[e][1]) && n[e] ≤ 0) ||
                    (@inbounds(kf[e][2]) && n[e] ≥ N + 1 + C[e]), Val(D)))

# The mean of `A_a` over the `2^k` edges along `a` of the cell `n` (`k` the edge's
# vertex-like dimensions: the others than `a` up to `D`, all of them for `a > D`).
@inline function cell_edge_mean(Aa, n::NTuple{D,Int}, b, GA, ::Val{a}) where {D,a}
    C = edge_staggers(Val(D), Val(a))
    M = 1 << sum(C)
    acc = zero(eltype(Aa))
    for k in 0:(M - 1)
        # The `k`-th corner over the vertex-like dimensions, bit by bit.
        off = ntuple(Val(D)) do e
            C[e] == 0 ? 0 : (k >> (count(==(1), ntuple(f -> f < e ? C[f] : 0, Val(D))))) & 1
        end
        acc += @inbounds Aa[stored(ntuple(e -> n[e] + off[e], Val(D)), GA)..., 1, b]
    end
    return acc / M
end

# Step 1, at the owned cells: `𝔅ⁱ` and `A_i` into `W`'s slots `W_B` and `W_A`.
@kernel function kinked_slots_kernel!(Ww, @Const(A1), @Const(A2), @Const(A3), @Const(B1),
                                      @Const(B2), @Const(B3), @Const(origins),
                                      @Const(spacings), geom, patches, ::Val{D}, ::Val{GW},
                                      ::Val{GA}, ::Val{GB}) where {D,GW,GA,GB}
    I = @index(Global, NTuple)
    b = I[D + 1]
    n = ntuple(e -> I[e], Val(D))
    h = @inbounds spacings[b]
    o = @inbounds origins[b]
    𝔅 = cell_field(geom, patches, o, h, n, b, cell_𝔅((B1, B2, B3), n, b, GB, Val(D)))
    Ā = SVector(cell_edge_mean(A1, n, b, GA[1], Val(1)), cell_edge_mean(A2, n, b, GA[2], Val(2)),
                cell_edge_mean(A3, n, b, GA[3], Val(3)))
    K = inverse_jacobian(geom, patches, o, h, n, Val(cell_staggers(Val(D))), b)
    A = transpose(K) * Ā                               # `A_i = K^a_i Ā_a`
    s = stored(n, GW)
    pair = w_pair(𝔅)
    @inbounds for i in 1:3
        Ww[s..., W_B + i - 1, b] = pair[i]
        Ww[s..., W_A + i - 1, b] = A[i]
    end
end

# The `W` slots `v₀ … v₀ + 2` of the stored cell `n` as a vector.
@inline w_vec(Ww, n, GW, b, v₀) =
    @inbounds SVector(Ww[stored(n, GW)..., v₀, b], Ww[stored(n, GW)..., v₀ + 1, b],
                      Ww[stored(n, GW)..., v₀ + 2, b])

# The stored cell `n`'s Cartesian `𝔅ⁱ` from `W`'s pair `𝔅_{jk}`.
@inline w_field(Ww, n, GW, b) = w_pair(w_vec(Ww, n, GW, b, W_B))

# Whether the local cell `n` is stored in a set of ghost width `G`.
@inline is_stored(n::NTuple{D,Int}, G, N) where {D} =
    all(ntuple(e -> 1 - G[e] ≤ n[e] ≤ N + G[e], Val(D)))

# Step 2, a face set `B_d`: every stored face beyond a kinked glue the mean of its one or
# two stored cells' `𝔅` on its own area (along a missing `d`, its one cell's).
@kernel function kinked_faces_kernel!(Bd, @Const(Ww), @Const(kinked), @Const(origins),
                                      @Const(spacings), geom, patches, N, ::Val{D}, ::Val{d},
                                      ::Val{GB}, ::Val{GW}) where {D,d,GB,GW}
    I = @index(Global, NTuple)                       # stored: `stored = true`
    b = I[D + 1]
    n = ntuple(e -> I[e] - GB[e], Val(D))
    C = face_staggers(Val(D), Val(d))
    if beyond_kinked(@inbounds(kinked[b]), n, C, N)
        T = eltype(Bd)
        lo = d ≤ D ? shift(n, d, -1) : n
        inlo, inhi = is_stored(lo, GW, N), d ≤ D && is_stored(n, GW, N)
        𝔅 = (inlo ? w_field(Ww, lo, GW, b) : zero(SVector{3,T})) +
            (inhi ? w_field(Ww, n, GW, b) : zero(SVector{3,T}))
        m = T(inlo + inhi)
        S = face_area(geom, patches, @inbounds(origins[b]), @inbounds(spacings[b]), n,
                      Val(d), b)
        @inbounds Bd[I[1:D]..., 1, b] = sum(S .* 𝔅) / m
    end
end

# Step 2, an edge set `A_a` of the chart group (`a ≤ D`): every stored edge beyond a kinked
# glue the mean of its stored cells' `A_i` along its chord. AMR-17's workaround: TreeAMR
# interpolating the chart group with the maps' Jacobians would write these ghosts and
# retire `W`'s slots of `A_i`.
@kernel function kinked_edges_kernel!(Aa, @Const(Ww), @Const(kinked), @Const(origins),
                                      @Const(spacings), geom, patches, N, ::Val{D}, ::Val{a},
                                      ::Val{GA}, ::Val{GW}) where {D,a,GA,GW}
    I = @index(Global, NTuple)                       # stored: `stored = true`
    b = I[D + 1]
    n = ntuple(e -> I[e] - GA[e], Val(D))
    C = edge_staggers(Val(D), Val(a))
    if beyond_kinked(@inbounds(kinked[b]), n, C, N)
        T = eltype(Aa)
        acc, m = zero(SVector{3,T}), 0
        # The cells around the edge: offsets 0 or −1 along its vertex-like dimensions.
        M = 1 << sum(C)
        for k in 0:(M - 1)
            c = ntuple(Val(D)) do e
                C[e] == 0 ? n[e] :
                n[e] - ((k >> count(==(1), ntuple(f -> f < e ? C[f] : 0, Val(D)))) & 1)
            end
            if is_stored(c, GW, N)
                acc += w_vec(Ww, c, GW, b, W_A)
                m += 1
            end
        end
        ℓ = edge_chord(geom, patches, @inbounds(origins[b]), @inbounds(spacings[b]), n,
                       Val(a), b)
        @inbounds Aa[I[1:D]..., 1, b] = sum(ℓ .* acc) / T(m)
    end
end

# Step 2, `W`'s ghost cells beyond a kinked glue: `ρ★` at least the projection's floor,
# `Yₑ` within the EOS's bounds and `s` within its window at that `ρ★` and `Yₑ`. An
# interpolated ghost within half a cell of the patch across's own glued face is
# extrapolated, and can leave the window (AMR-18: TreeAMR's bounded interpolation across
# a glue would make this unnecessary).
@kernel function kinked_floor_kernel!(Ww, @Const(kinked), eos, ρ_min, N, ::Val{D},
                                      ::Val{GW}) where {D,GW}
    I = @index(Global, NTuple)                       # stored: `stored = true`
    b = I[D + 1]
    n = ntuple(e -> I[e] - GW[e], Val(D))
    if beyond_kinked(@inbounds(kinked[b]), n, cell_staggers(Val(D)), N)
        T = eltype(Ww)
        s = I[1:D]
        @inbounds begin
            ρ = max(Ww[s..., W_RHO, b], T(ρ_min))
            lo, hi = EntropyEOS.yₑ_bounds(eos)
            y = clamp(Ww[s..., W_YE, b], T(lo), T(hi))
            sr = EntropyEOS.srange(eos, ρ, y)
            Ww[s..., W_RHO, b] = ρ
            Ww[s..., W_YE, b] = y
            Ww[s..., W_S, b] = clamp(Ww[s..., W_S, b], T(sr.s_min), T(sr.s_max))
        end
    end
end

"""
    kinked_slots!(p::MHDProblem)

`W`'s slots of a kinked glue at the owned cells, from `B_d` and `A_d` as the curl and the
potentials' fill left them: the cell's `𝔅ⁱ` and `A_i` (step 1 of the pass beyond a kinked
glue). Nothing where `W` has no such slots.
"""
function kinked_slots!(p::MHDProblem{T,D}) where {T,D}
    f = p.f
    f.W.nvars == NW_KINKED || return p
    map_blocks!(kinked_slots_kernel!, f.W, f.W.work, f.A[1].work, f.A[2].work, f.A[3].work,
                f.B[1].work, f.B[2].work, f.B[3].work, p.origins, p.spacings, p.geometry,
                p.patches, Val(D), Val(f.W.G), Val(GA_of(f)), Val(GB_of(f));
                workgroupsize=p.workgroupsize)
    return p
end

"""
    kinked_ghosts!(p::MHDProblem)

After `W`'s fill, every stored face of `B_d` and every stored edge of `A`'s chart members
beyond a kinked glue from `W`'s slots, and `W` floored there (step 2 of the pass beyond a
kinked glue; "Across a glue" in `CODE.md`). Nothing where `W` has no such slots.
"""
function kinked_ghosts!(p::MHDProblem{T,D}) where {T,D}
    f = p.f
    f.W.nvars == NW_KINKED || return p
    N = f.U.forest.N
    GW = f.W.G
    for d in 1:3
        Bd = f.B[d]
        map_blocks!(kinked_faces_kernel!, Bd, Bd.work, f.W.work, p.kinked, p.origins,
                    p.spacings, p.geometry, p.patches, N, Val(D), Val(d), Val(Bd.G), Val(GW);
                    stored=true, workgroupsize=p.workgroupsize)
    end
    for a in 1:D
        Aa = f.A[a]
        map_blocks!(kinked_edges_kernel!, Aa, Aa.work, f.W.work, p.kinked, p.origins,
                    p.spacings, p.geometry, p.patches, N, Val(D), Val(a), Val(Aa.G), Val(GW);
                    stored=true, workgroupsize=p.workgroupsize)
    end
    map_blocks!(kinked_floor_kernel!, f.W, f.W.work, p.kinked, p.eos, p.proj.ρ_min, N,
                Val(D), Val(GW); stored=true, workgroupsize=p.workgroupsize)
    return p
end

# What `ghost_kernel!` reads of a kinked glue: the blocks' flags where `W` has the slots,
# `nothing` (the brick's launch, as before step 28) otherwise.
kinked_arg(p::MHDProblem) = p.f.W.nvars == NW_KINKED ? p.kinked : nothing

# The neutrinos' ghosts beyond a kinked glue at least zero (step 31; AMR-18's workaround):
# `N`, `𝓔`, τ and κ are not negative, and a ghost that the glue's interpolation
# extrapolates from a surface or a front beside it can be.
@kernel function kinked_positive_kernel!(w, @Const(kinked), N, ::Val{D}, ::Val{G},
                                         ::Val{NV}) where {D,G,NV}
    I = @index(Global, NTuple)                       # stored: `stored = true`
    b = I[D + 1]
    n = ntuple(e -> I[e] - G[e], Val(D))
    if beyond_kinked(@inbounds(kinked[b]), n, cell_staggers(Val(D)), N)
        for v in 1:NV
            @inbounds w[I[1:D]..., v, b] = max(w[I[1:D]..., v, b], zero(eltype(w)))
        end
    end
end

"""
    kinked_positive!(fs, kinked)

Every variable of the cell set `fs` at least zero in its ghosts beyond a kinked glue, after
its fill: the neutrinos' `Nν` and `Nτ` (step 31; AMR-18). `kinked` is
[`kinked_faces`](@ref)' flags on `fs`'s backend, or `nothing`, which does nothing.
"""
kinked_positive!(fs, ::Nothing; workgroupsize=nothing) = fs
function kinked_positive!(fs, kinked; workgroupsize=nothing)
    D = length(fs.G)
    map_blocks!(kinked_positive_kernel!, fs, fs.work, kinked, fs.forest.N, Val(D), Val(fs.G),
                Val(fs.nvars); stored=true, workgroupsize)
    return fs
end

# `fs`'s flags of a kinked glue on `backend`, `nothing` on a layout without one.
kinked_flags(fs, geom, backend) =
    has_kinked_glue(geometry_layout(geom)) ? to_backend(backend, kinked_faces(fs, geom)) :
    nothing
