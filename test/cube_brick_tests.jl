# Step 27, rung P3 of "Every patch: the ladder" in `CODE.md`: the cube is the brick. On
# TreeMultiPatch's seven-patch ball every set of this package builds under `glue =
# :interpolate`, the staggered sets as AMR-16's chart groups (TreeAMR 0.3.9), the cube's
# per-block geometry is the brick's lattice, and a block of the cube whose stencils reach
# no glue has the `du` of the brick `[−Lc, Lc]³` of `n³` roots with the same leaves, bit
# for bit, in an analytic metric with structure. At one and four threads, as the suite
# runs; on a device in `device_tests.jl`. The case, the problems and the comparison are
# `cube_brick.jl`'s, which says what "reaches no glue" means and which blocks those are.
# Made under TreeAMR 0.3.3 (step 27), refused under 0.3.5 to 0.3.8, made again in step 28.
#
# **Nothing is claimed at a glue.** The cells' ghosts in the shells are interpolated, so
# that a block beside the cube's faces reads numbers the brick does not have, and the
# staggered sets' ghosts beyond a kinked glue are the pass after `W`'s fill's (rung P4),
# not the brick's. What the glues do is `kinked_disk_tests.jl`'s.

using TreeMultiPatch: layout_forest

@testset "The seven-patch ball builds every set under interpolated glues, its cube on the brick's lattice" begin
    # Guards the cube's coordinates on a ball ("On a forest of patches" in `CODE.md`): a
    # set refused on the ball (under `:copy` every set with ghosts is refused at the patch
    # corners; under `:interpolate` a set without a glue order), the cube's per-block corners
    # `o + s·lo` and spacings `s·h` not the brick's to the bit, its initial data not the
    # brick's, an initial state not unified, and a ghost the fill leaves unwritten — at the
    # cube's corners the ghosts lie beyond three glued faces at once, which TreeAMR 0.3.3
    # leaves unfilled under `:copy` on a self-glued patch (AMR-20): under `:interpolate`
    # on the ball every one is interpolated in a shell, and the primitives' NaN count per
    # block, the slot a ghost does not carry, is the brick's.
    P = computed_once(() -> cb_problems(), :cb_problems)
    pb, pl = P.pb, P.pl
    @test pl.geometry isa Mapped && pb.geometry isa Cartesian
    @test pl.geometry.s₀ === 0.5 && nblocks(pl.f.U) == 160
    blocks = cb_cube_blocks(pb, pl)
    @test length(blocks) == 64 && sort(getindex.(blocks, 2)) == 1:64
    @test all(((b, c, _),) -> Array(pl.spacings)[b] === Array(pb.spacings)[c] === 1 / 16,
              blocks)
    @test count(last, blocks) == 8
    # Every block on the cube's faces has a kinked face, and no other block of the cube
    # does: the claimed blocks are exactly those `kinked_faces` leaves alone.
    kinked = Array(pl.kinked)
    @test all(((b, _, inside),) -> inside == !any(d -> any(kinked[b][d]), 1:3), blocks)
    R = computed_once(() -> cb_rhs(pb, pl, P.case, P.lc), :cb_rhs)
    # To rounding (`cb_cpu_tol`): the exact state's kernels lay the cube's points out apart
    # from the brick's (TreeAMR 0.4's PoCL).
    s0 = cb_compare(pb, pl, R.ub, R.ul, blocks; tol=cb_cpu_tol(pb, R.ub))
    @info "The cube's exact state against the brick's: $(s0.ndiff) numbers beyond rounding; " *
          "the claimed blocks, set by set, within $(s0.worst) of the tolerance"
    @test s0.ndiff == 0
    @test isunified(R.ul, CB.state_sets(pl), CB.state_schedules(pl))
    @test allequal(R.nanb) && all(==(first(R.nanb)), R.nanl)
end

@testset "A block of the cube whose stencils reach no glue has the brick's du to rounding" begin
    # Guards rung P3: a kernel on the cube reading a logical position or spacing, or a
    # shell's geometry; a fill or a unify inside the cube that is not the brick's (a ghost
    # interpolated where it copies, a shared point taking a shell's copy); and anything
    # non-local in the right-hand side — what the glue changes must stay within the
    # stencils' reach of it. Kerr-Schild off the ball (`cube_brick.jl`), so that every
    # kernel's metric depends on its position. Measured: the 8 blocks equal, and every
    # point at least 3 cells from the cube's faces (the reach of a right-hand side: PPM's
    # three cells); the points that differ, 152461 numbers, lie within 2.5 cells.
    P = computed_once(() -> cb_problems(), :cb_problems)
    pb, pl = P.pb, P.pl
    blocks = cb_cube_blocks(pb, pl)
    R = computed_once(() -> cb_rhs(pb, pl, P.case, P.lc), :cb_rhs)
    c = cb_compare(pb, pl, R.dub, R.dul, blocks; tol=cb_cpu_rhs_tol(pb, R.ub),
                   allow=CB_CPU_ALLOW)
    @info "The cube against the brick, one right-hand side: the 8 blocks whose stencils " *
          "reach no glue equal to rounding: $(c.claimed) (set by set within $(c.worst) of the " *
          "tolerance); $(c.ndiff) numbers differ beyond it, the deepest $(c.reach) " *
          "cells from the cube's faces (nothing is claimed at a glue)"
    @test c.claimed
    @test c.reach < 3
    @test maximum(abs, statearray(R.dub, pb.sets, 1)) > 0
    @test all(isfinite, R.dul)
    @test isunified(R.dul, CB.state_sets(pl), CB.state_schedules(pl))
end

@tier :full @testset "After one step the cube is the brick beyond the step's reach of a glue" begin
    # Guards the same through a step of the integrator (the stage solve, both limiters and
    # the step cache, pointwise; the stages' sums over the state vector, elementwise):
    # nothing reaches farther than three right-hand sides of SSP3(4,3,3)'s explicit part.
    # Measured: every point at least 9 cells from the cube's faces equal, the deepest that
    # differs 8.5 cells in (380507 numbers), so after one step the 8 blocks of the
    # right-hand side's claim are not all equal: on this ball, `N = 8` and `n = 4`, they
    # begin 8 cells in.
    P = computed_once(() -> cb_problems(), :cb_problems)
    pb, pl = P.pb, P.pl
    blocks = cb_cube_blocks(pb, pl)
    R = computed_once(() -> cb_rhs(pb, pl, P.case, P.lc), :cb_rhs)
    sb, sl = cb_step(pb, R.ub), cb_step(pl, R.ul)
    c = cb_compare(pb, pl, sb, sl, blocks; tol=cb_cpu_tol(pb, sb))
    @info "The cube against the brick, one step: $(c.ndiff) numbers differ beyond rounding, the deepest " *
          "$(c.reach) cells from the cube's faces"
    @test c.reach < 9
    @test c.ndiff > 0
    @test all(isfinite, sl)
    @test isunified(sl, CB.state_sets(pl), CB.state_schedules(pl))
end
