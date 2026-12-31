# A solver's data at the points of a mesh ("The sample" in `CODE.md`): every distinct
# position once, on worker processes, and kept in a file.
#
# FUKA keeps its EOS in global state and evaluates serially, about 1.5 ms a point and 1 s a
# call for reading its file, so a mesh's points are cut into calls of 10⁴ or more and
# handed to `Distributed` workers, each with FUKA to itself. `sample_columns` knows FUKA
# only through the function it is given, so the tests hand it an analytic solution.

using Distributed
using HDF5
using SHA
import FUKA

const FUKA_FIELDS = FUKA.fields(FUKA.BNS)

"""
    unique_positions(x, y, z; tol = 1e-7) -> (; first, copy)

The distinct positions among the points: `first[k]` is the index of the first point at the
`k`th of them and `copy[i]` the position that point `i` is a copy of. A vertex that several
blocks share is listed by each at a position that may differ in the last bits. Two points
are one when they round to the same multiple of `tol`; a pair that straddles the rounding's
edge stays two, which costs an evaluation and changes no number.
"""
function unique_positions(x, y, z; tol=1e-7)
    seen = Dict{NTuple{3,Int},Int}()
    first, copy = Int[], Vector{Int}(undef, length(x))
    for i in eachindex(x)
        key = (round(Int, x[i] / tol), round(Int, y[i] / tol), round(Int, z[i] / tol))
        k = get!(seen, key) do
            push!(first, i)
            length(first)
        end
        copy[i] = k
    end
    return (; first, copy)
end

# The name of a sample: what it was evaluated from and where, bit for bit.
function sample_key(source::AbstractString, x, y, z)
    h = SHA.SHA256_CTX()
    SHA.update!(h, codeunits(source))
    for a in (x, y, z)
        SHA.update!(h, collect(reinterpret(UInt8, Vector{Float64}(a))))
    end
    return bytes2hex(SHA.digest!(h))
end

"""
    sample_columns(evaluate, x, y, z; source, cache = nothing)
        -> (; columns, points, evaluated, seconds)

`evaluate(x, y, z)`'s columns (a `NamedTuple` of vectors) at the points, evaluated once a
distinct position ([`unique_positions`](@ref)). `source` names the data and their version;
with a directory `cache` the columns at the distinct positions are kept there, in a file
named by `source` and the positions, and `evaluate` is not called when it is there. The
file holds the solver's data: it belongs on this machine, not in the repository. `points`
is the number of distinct positions, `evaluated` how many of them were evaluated now.
"""
function sample_columns(evaluate, x, y, z; source::AbstractString, cache=nothing)
    u = unique_positions(x, y, z)
    X, Y, Z = x[u.first], y[u.first], z[u.first]
    file = cache === nothing ? nothing :
           joinpath(cache, "sample-" * sample_key(source, X, Y, Z)[1:24] * ".h5")
    t0 = time()
    hit = file !== nothing && isfile(file)
    columns = if hit
        read_sample(file, source, X, Y, Z)
    else
        c = evaluate(X, Y, Z)
        file === nothing || write_sample(file, source, X, Y, Z, c)
        c
    end
    return (; columns=map(c -> c[u.copy], columns), points=length(X),
            evaluated=hit ? 0 : length(X), seconds=time() - t0)
end

function write_sample(file, source, X, Y, Z, columns)
    mkpath(dirname(file))
    tmp = tempname(dirname(file)) * ".partial"
    h5open(tmp, "w") do f
        attributes(f)["source"] = String(source)
        attributes(f)["fields"] = join(keys(columns), " ")
        for (n, a) in pairs((; X, Y, Z))
            f[String(n)] = a
        end
        for (n, a) in pairs(columns)
            f["columns/$n"] = a
        end
    end
    mv(tmp, file; force=true)                        # a file that is there is complete
    return file
end

function read_sample(file, source, X, Y, Z)
    return h5open(file, "r") do f
        read(attributes(f)["source"]) == source && read(f["X"]) == X && read(f["Y"]) == Y &&
            read(f["Z"]) == Z || throw(ArgumentError(
            "$file is not the sample of these points: its name matches and its positions or " *
            "its source do not. Delete it."))
        names = Tuple(Symbol.(split(read(attributes(f)["fields"]), ' ')))
        NamedTuple{names}(Tuple(read(f["columns/$n"]) for n in names))
    end
end

# --- FUKA --------------------------------------------------------------------------------

"The data's name in a sample's key: the solution's two files and its EOS, by content."
function fuka_source(info::AbstractString)
    dat = replace(info, r"\.info$" => ".dat")
    eos = FUKA.eos_path(FUKA.read_info(info).binary.ns1.eosfile)
    sums = map((info, dat, eos)) do f
        isfile(f) || throw(ArgumentError("FUKA's data are incomplete: there is no $f."))
        bytes2hex(open(sha256, f))
    end
    # The evaluator with the data: another release may evaluate or order its columns otherwise.
    versions = "FUKA $(pkgversion(FUKA)) FUKA_jll $(pkgversion(FUKA.FUKA_jll))"
    return "FUKA BNS " * versions * " " * join(sums, " ")
end

"""
    with_fuka(f, info; workers = 4, batch = 20000)

`f(evaluate)` with `evaluate(x, y, z)` FUKA's `read_solution` of the binary `info` on
`workers` processes started for it, `batch` points a call at most. `evaluate` starts them
at its first call, so a cached sample starts none; fewer points than a batch are evaluated
in one call.
"""
function with_fuka(f, info::AbstractString; workers::Integer=4, batch::Integer=20000)
    pids = Int[]
    function evaluate(x, y, z)
        if isempty(pids) && length(x) > batch
            append!(pids, addprocs(workers; exeflags=`--project=$(Base.active_project()) -t1`,
                                   env=["OPENBLAS_NUM_THREADS" => "1"]))
            Distributed.remotecall_eval(Main, pids, :(import FUKA))
        end
        length(x) ≤ batch && return FUKA.read_solution(FUKA.BNS, info, x, y, z)
        # Each call is sent its own points and nothing else.
        parts = [(info, x[I], y[I], z[I]) for I in Iterators.partition(eachindex(x), batch)]
        cols = pmap(a -> FUKA.read_solution(FUKA.BNS, a...), WorkerPool(pids), parts)
        return NamedTuple{FUKA_FIELDS}(Tuple(reduce(vcat, [c[n] for c in cols])
                                             for n in FUKA_FIELDS))
    end
    try
        return f(evaluate)
    finally
        isempty(pids) || rmprocs(pids)
    end
end
