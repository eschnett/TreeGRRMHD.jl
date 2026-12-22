# The TreeGH items of `CODE.md`'s "Upstream prerequisites". `[compat]` requires TreeGH
# 0.1.4, which holds every item the coupled script needs (GH-1, GH-3, GH-4, GH-7 and GH-11),
# so their probes are retired ("Retiring a probe" in `CODE.md`) and their names are a list:
# the cheapest thing that fails when a TreeGH release renames one. GH-2, registration, is
# still reported.

import Pkg

function gh_report(id, landed::Bool, what)
    @info landed ? "$id landed: $what" : "$id waiting: $what"
    return landed
end

# The public names the script and its tests read from TreeGH, by the item that added each.
const GH_NAMES = (
    :ADMMetric,                                                     # GH-1
    :rhs!, :adm_constraint!,                                        # GH-3 (`matter`)
    :prepare!, :stage_limit!, :step_limit!, :initial_state!,        # GH-4
    :evolved_sets, :max_speed, :settle!,
    :flags, :regrid_pairs, :rebuild, :constraint_norms,             # GH-7
    :GHProblem, :dt_spacing, :ball_case,                            # GH-11
)

@testset "TreeGH has the names the coupled script reads, public" begin
    # Guards the script against a TreeGH release that renames or hides a verb it calls.
    for name in GH_NAMES
        @test Base.ispublic(GH, name)
    end
end

@testset "GH-2 reported, with its workaround in place" begin
    # Guards nothing the suite needs, but says whether `[sources]` can lose its TreeGH
    # line: TreeGH in a registry this depot reaches.
    uuid = Base.PkgId(GH).uuid
    registered = any(r -> haskey(r, uuid), Pkg.Registry.reachable_registries())
    gh_report("GH-2", registered,
              registered ? "TreeGH is registered" : "TreeGH is unregistered; [sources]")
    @test true
end
