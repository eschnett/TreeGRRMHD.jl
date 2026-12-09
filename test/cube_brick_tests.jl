# Step 27, rung P3 of "Every patch: the ladder" in `CODE.md`: the cube is the brick — on
# TreeMultiPatch's seven-patch ball a block of the cube whose stencils reach no glue has the
# `du` of the brick `[−Lc, Lc]³` of `n³` roots with the same leaves, bit for bit. Measured
# under TreeAMR 0.3.3 (step 27; `HISTORY.md`, "Multi-patch domains"), where the ball's
# staggered sets built with numbers at a glue that exchanges two axes that were wrong.
#
# **Since TreeAMR 0.3.5 the ball is refused** (AMR-16): an edge or a face set holds a
# component along a logical axis, which a glue that exchanges two axes carries onto another
# set, and TreeAMR refuses such a set across such a glue, copied or interpolated. So until
# AMR-16 gives the staggered sets a chart basis and a group of sets, this file asserts the
# refusal **(proposed)**, and step 28 makes the claims again, with `helpers/cube_brick.jl`'s case,
# problems and comparison, on the CPU and on a device (`PLAN.md`).

@testset "The seven-patch ball is refused at its first staggered set until AMR-16" begin
    # Guards the refusal TreeAMR 0.3.5 introduced: a ball whose edge sets were built across
    # a glue that exchanges two axes would fill and unify `A_1` here as `A_1` there, which
    # is `±A_2` there (`CODE.md`, AMR-16) — wrong without a word, as under TreeAMR 0.3.3. A
    # release that dropped the refusal, or a change that let a staggered set slip past it,
    # shows here; so does AMR-16 landing, when this testset becomes step 28's claims again.
    err = try
        cb_problems()
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    msg = err isa ArgumentError ? err.msg : ""
    @info "The seven-patch ball under TreeAMR $(pkgversion(TreeAMR)): " *
          first(msg, 160) * "… (AMR-16)"
    # The glue exchanges two axes, and the set refused is staggered by axis: `A_1`, an edge
    # set, cell-centered along 1 and vertex-centered along 2 and 3.
    @test occursin(r"is glued to face \(\d, \d, \d\) with axis \d of patch \d onto axis \d",
                   msg)
    @test occursin("an edge or a face set", msg)
    @test occursin("centering (:cell, :vertex, :vertex)", msg)
end
