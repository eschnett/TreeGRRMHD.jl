# Where the work runs.
#
# TreeAMR's M6 makes the *storage* decide: a backend keyword on `FieldSet`
# and `GhostSchedule` and nowhere else, after which `statevector` allocates
# where the field set lives, `regrid!` reallocates there, and every kernel
# takes its backend from the array it is handed. So an application that
# already goes through `map_blocks!` and `fill_by_coordinates!` is most of
# the way there, and what is left is only the places where *this* package
# keeps something of its own that a kernel reads.
#
# There are two such places, and this file is both of them: per-block
# metadata the right-hand side reads (the problem's spacings and origins,
# from step 5), and the reverse direction, bringing a field set back to the
# host so something that can only run there -- a plot -- can read it.
#
# Copied from TreeHydro and TreeGeneralizedHarmonic rather than depended on,
# as `precision.jl` is; TreeGH's copy is the one already on TreeAMR 0.2, whose
# field sets carry a rotation as well as a parity.

"""
    to_backend(backend, a)

`a` on `backend`: itself on the CPU, a fresh device array copied from it
otherwise.

The mesh does this for its own metadata — `block_origins` and
`block_spacings` are uploaded inside `fill_by_coordinates!` and
`firing_boxes` — and an application has to do it for its own. It is spelled
out here rather than reaching for `TreeAMR.todevice` on purpose: this
package is a physics package in TreeAMR's sense and uses the exported API
only, and `KernelAbstractions.allocate` is the whole of what that requires.

Its consumers will be the per-block geometry the problem carries, uploaded
once when the problem is built and read by the right-hand-side kernels at
every stage. See "Precision and devices" in `CODE.md`.
"""
to_backend(::CPU, a::AbstractArray) = a

function to_backend(backend::Backend, a::AbstractArray)
    dev = allocate(backend, eltype(a), size(a))
    copyto!(dev, a)
    return dev
end

"""
    eos_on(backend, eos)

`eos` where `backend`'s kernels read it: on the CPU, or for an `isbits` EOS (the ideal
gas, the hybrid), the same EOS; for a table (`GeometricEOS` around an `EOSTableView`) a
copy whose coefficient arrays live on the device, through EntropyEOS's `Adapt` rules
and `GeometricEOS`'s. A kernel's own adaptor would turn a device-resident table into an
`isbits` view, but it cannot upload a host array: without this a table reaches a device
kernel as host `Array`s and the launch is refused ("passing non-bitstype argument").
Called where an EOS enters the kernels: [`MHDProblem`](@ref), and [`case_on`](@ref) for the
case's initial data, Dirichlet hooks and interior. On a device a call copies the table, so
a problem uploads it once and its kernels read `p.eos`. See "Devices" in `CODE.md`.
"""
eos_on(backend::Backend, eos) = Adapt.adapt(backend, eos)

"""
    hostcopy(fs)

`fs` with its working array on the host: `fs` itself when it is already
there, a new field set over the same forest otherwise.

This is for the consumers that cannot be moved onto a device rather than
for ones that have not been: viewers, which read single points through
`blockview` and `coordinates` and hand them to a plotting package, which is
host code by nature. One copy at the top of a snapshot buys that, and every
line of figure code below it is unchanged.

**On the CPU it returns `fs` itself, not a copy.** Its consumers only read,
so a copy would be pure cost on the host path — which is the common one —
and returning the same object makes that explicit rather than leaving it to
a caller's `===` check. A caller that means to *write* to the result wants
[`hostcopy!`](@ref) into a field set of its own.

It is deliberately *not* how the numeric diagnostics will work. Conserved
totals, floor counts, `∇·B` and the stage-solve outcome counts run once per
chunk against the whole state, and a copy of the whole state per chunk is
hundreds of megabytes on a run worth putting on a device at all; those go
through `block_mapreduce` and `mesh_mapreduce` and stay where the data is.
"""
function hostcopy(fs::FieldSet)
    get_backend(fs.work) isa CPU && return fs
    return hostcopy!(host_twin(fs), fs)
end

# An empty field set on the host with `fs`'s whole layout, not merely its forest: a field
# set carries its own ghost width and centering, and either one left at its default would
# give the copy a differently shaped working array — which `hostcopy!` would then reject.
# `G` has no default at all, which is what turns the first of those mistakes into an
# error message instead of a wrong answer. Its declarations too, which a field set over a
# reflecting or turning forest cannot be built without: the components a Cartesian set
# declares (TreeAMR 0.3.6, [`set_components`](@ref)) and the parity, rotation and half
# turn, given or derived from them, which agree with them.
host_twin(fs::FieldSet{T}) where {T} =
    FieldSet{T}(fs.forest, fs.nvars; G=fs.G, centering=fs.centering, glue=fs.glue,
                components=fs.components, parity=fs.parity, rotation=fs.rotation,
                halfturn=fs.halfturn)

"""
    hostcopy!(dst, src)

`src`'s working array copied into `dst`'s, ghosts and all; returns `dst`.

The copying half of [`hostcopy`](@ref), split out so that it can be called
— and tested — without a device. `hostcopy` allocates the destination and
short-circuits on the host, so on a machine with no GPU the only part of it
that would otherwise run is the `return fs`; this is the other part, and a
CPU-to-CPU call exercises it for real.

The two field sets must have the same layout: the same forest, the same
`nvars`, the same per-dimension ghost widths and the same centering. That
is checked rather than assumed, because a mismatch in `G` or in the
centering changes the *shape* of the working array, and a `copyto!` between
two arrays of the same total length but different shapes would silently
transpose the data rather than fail. This package mixes all five
centerings, so the mistake is closer to hand here than in either sibling.
"""
function hostcopy!(dst::FieldSet, src::FieldSet)
    dst.forest === src.forest || throw(ArgumentError(
        "hostcopy! needs both field sets over the same forest: the block " *
        "order and the block count come from the leaf array, so two forests " *
        "with the same leaves today would still be a different copy tomorrow."))
    size(dst.work) == size(src.work) || throw(ArgumentError(
        "hostcopy! needs the same layout on both sides, got nvars " *
        "$(dst.nvars) / $(src.nvars), G $(dst.G) / $(src.G) and centering " *
        "$(dst.centering) / $(src.centering), which store " *
        "$(size(dst.work)) and $(size(src.work)). A field set carries its " *
        "own ghost width and centering, so a destination built without them " *
        "has a differently shaped working array."))
    copyto!(dst.work, src.work)
    return dst
end
