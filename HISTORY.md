# TreeGRRMHD.jl — History

How the package got where it is: who decided what and when, the
alternatives that were tried or rejected and why, measurements of code that
no longer exists or that later measurements replaced, upstream bugs since
fixed, and the version history. `CODE.md` describes the current design and
links here where a reason lives in the past; this file follows `CODE.md`'s
sections, with dates, and within a section runs in date order.

The entries use the step numbers of `PLAN.md`, the first plan's (steps 0–15), the
neutrinos' (steps 16–22) and the multi-patch domains' (steps 23–32):

- step 0 — scaffolding;
- step 1 — units, variables and the 3+1 primitive recovery;
- step 2 — pointwise physics;
- step 3 — the implicit stage solve;
- steps 4a–4c — the IMEX package, in its own repository (IMEXRungeKutta);
- step 5 — the staggered scheme in 1D: smooth problems (rung 1a);
- step 6 — shock tubes and the stiff limit in 1D (rung 1b);
- step 7 — 2D and 3D, and higher-order reconstruction (rung 2a);
- step 8 — coarse-fine faces and regridding (rung 2b);
- step 9 — analytic curved backgrounds (rung 3);
- step 10 — the TOV star in the Cowling approximation (rung 4);
- step 11 — the TOV star in a dynamical spacetime (rung 5);
- step 12 — the magnetized TOV star (rung 6);
- step 13 — tabulated EOS and Yₑ (rung 7);
- step 14 — precision, threads, devices, benchmark;
- step 15 — review pass;
- step 16 — the neutrino rates and opacities, pointwise (rung 8a);
- step 17 — the optical depth (rung 8b);
- step 18 — M0 transport, without feedback (rungs 8c, 8d);
- step 19 — coupling to the matter (rungs 8e, 8f);
- step 20 — the star with neutrinos (rung 8g);
- step 21 — neutrinos on MPI ranks;
- step 22 — review pass;
- step 23 — the geometry provider (rung P0 of `CODE.md`'s "Every patch: the ladder", as the
  rungs P1–P7 below);
- step 24 — the mapped cells (P1a);
- step 25 — the mapped fields (P1b);
- step 26 — the annulus (P2);
- step 27 — the cube is the brick (P3);
- step 27a — the sets as tensor components;
- step 28 — a kinked glue in 2D (P4);
- step 29 — the balls (P5);
- step 29a — an adaptive run on a ball;
- step 30 — the coupled star on a ball (P6);
- step 31 — the tabulated star with neutrinos on a ball (P7);
- step 32 — review pass.

The "rungs" are those of `CODE.md`'s "Validation ladder". The upstream
items `AMR-n`, `EOS-n`, `GH-n` and `SM-n` are those of `PLAN.md`, "Upstream
requirements".

**Contents**

- [Overview](#overview)
- [The steps of the plan](#the-steps-of-the-plan)
- [Goals](#goals)
- [Scope and non-goals](#scope-and-non-goals)
- [Upstream prerequisites](#upstream-prerequisites)
  - [TreeAMR](#treeamr)
  - [TreeGeneralizedHarmonic](#treegeneralizedharmonic)
  - [EntropyEOS](#entropyeos)
  - [SpacetimeMetrics](#spacetimemetrics)
- [The equations](#the-equations)
  - [Matter: total energy and momentum](#matter-total-energy-and-momentum)
  - [Maxwell](#maxwell)
  - [Ohm's law and the conductivity](#ohms-law-and-the-conductivity)
  - [Stress-energy for the spacetime](#stress-energy-for-the-spacetime)
- [Thermodynamics](#thermodynamics)
- [Primitive recovery](#primitive-recovery)
  - [Where the fields live](#where-the-fields-live)
  - [Field sets](#field-sets)
  - [Reconstruction](#reconstruction)
  - [Riemann solver](#riemann-solver)
  - [The electromotive force for `A`](#the-electromotive-force-for-a)
  - [Sources](#sources)
  - [Floors, the atmosphere and the magnetosphere](#floors-the-atmosphere-and-the-magnetosphere)
- [Time integration](#time-integration)
  - [The partition](#the-partition)
  - [The implicit stage solve](#the-implicit-stage-solve)
  - [The IMEX package](#the-imex-package)
- [Neutrinos](#neutrinos)
- [Spacetime coupling](#spacetime-coupling)
  - [The coupling contract](#the-coupling-contract)
  - [Two scripts](#two-scripts)
  - [Metric providers](#metric-providers)
  - [Metric at cells, faces and edges](#metric-at-cells-faces-and-edges)
  - [Matter to the vertices](#matter-to-the-vertices)
  - [Gauge for the TOV milestones](#gauge-for-the-tov-milestones)
- [The right-hand side](#the-right-hand-side)
- [Conservation at coarse-fine faces](#conservation-at-coarse-fine-faces)
- [Every state is unified](#every-state-is-unified)
- [Boundaries](#boundaries)
- [The interior](#the-interior)
- [Refinement](#refinement)
- [Julia version](#julia-version)
- [Precision and devices](#precision-and-devices)
- [Multi-patch domains](#multi-patch-domains)
- [Validation ladder](#validation-ladder)
- [Open questions](#open-questions)
- [Known risks](#known-risks)
- [The test suite](#the-test-suite)

## Overview

**Undated.** `CODE.md` used the markers of the sibling packages:
**(decided)** was a decision taken in review, beside **(proposed)** and
**(open)**. Its rule for changes was: "When the implementation shows this
document wrong or incomplete, amend it and say so — '(amended in step N)',
'(measured in step N)' — rather than diverging silently." The decisions so
marked, and the amendment notes, are recorded under the topics below.

**2026-09-23.** `CODE.md` records the reviewed design (2026-09-23).

## The steps of the plan

**2026-10-13, step 0 — Scaffolding.** *(Done, 2026-10-13, on `claude/step-0-scaffolding`.)*

`CODE.md`: "Julia version", "Upstream prerequisites". Waits: none (EOS-0 by workaround).

Changes:
- **`Project.toml`:**
  - deps: KernelAbstractions, StaticArrays, Adapt, TreeAMR (`"0.2"`; amended in step 0 from
    `"0.1.2"`), SpacetimeMetrics (`"1.6"`), EntropyEOS (`"1"`, by `[sources]` until EOS-0), and
    IMEXRungeKutta (`"1.4"`, by `[sources]`; added in step 0);
  - `julia = "1.11"`.
- **`src/`:**
  - `src/TreeGRRMHD.jl`, the module shell, replacing `hello`/`domath`;
  - `src/precision.jl` and `src/device.jl`, ported from TreeHydro (`to_backend`, `hostcopy`,
    `hostcopy!`).
- **`test/`:**
  - `test/Project.toml`, and `test/runtests.jl` with TreeHydro's duplicate-`const` guard;
  - `test/prerequisite_tests.jl`: every name this package calls exists; a SpacetimeMetrics metric
    runs as a kernel argument; one skipped-until-landed testset per upstream ID.
- **CI:** `.github/workflows/CI.yml` after TreeHydro's, with cells for 1.11 on macOS, 1 on Linux,
  1 on macOS, and 1 on Linux at 4 threads. It adds the unregistered dependencies by URL.
- **Docs:** `README.md`; `CLAUDE.md`'s "Current state" and "Commands".

Accept:
- `Pkg.test()` is green on 1.11 and on the current release.
- A clean `git archive` instantiates (with the URL adds) and passes.
- The prerequisite testsets report each upstream ID as landed or waiting.

**Steps 1 to 3.** Step 1, the pointwise recovery: `src/units.jl`, `src/metric3.jl`,
`src/variables.jl`, `src/prim2con.jl` and `src/con2prim.jl`. Step 2, the
pointwise physics: `src/metric.jl`, `src/stress_energy.jl`, `src/ohm.jl`,
`src/flux.jl`, `src/riemann.jl`, `src/emf.jl` and `src/sources.jl`. Step 3,
the implicit stage solve: `src/stage_solve.jl`, with
`MagnetizationCutoff(model, μ_max)` in `src/ohm.jl` tapering σ to zero where
`B²/D` exceeds `μ_max` (decided by Erik 2026-10-14; the bracketed
alternative is on `claude/step-3-bracketed-stage-solve`, not in the code).

**2026-10-14, steps 4a–4c.** Steps 4a–4c are done in the IMEX package's own
repository (`~/src/jl/IMEXRungeKutta`):
IMEXRungeKutta 1.4.0 is tagged, unregistered, and a dependency from step 0
(`PLAN.md`'s status, amended 2026-10-14). With the upstream releases of that
date, step 5, the first evolution, waited for nothing (AMR-1, EOS-1, EOS-2,
4b).

**Step 5** (the staggered scheme in 1D, rung 1a). Step 5's mesh code:
`src/fieldsets.jl`, `src/curl.jl`, `src/reconstruction.jl`,
`src/evolution.jl`, `src/driver.jl` and `src/cases/` (`em_wave_case`,
`alfven_wave_case`). The kernels are written for D = 1, 2, 3; step 7
validated 2D and 3D.

**Step 6** (shock tubes and the stiff limit, rung 1b). Non-periodic cases
get Dirichlet hooks from their own data (`DirichletBoundary` in
`src/driver.jl`; the potentials' are Dirichlet in the field, since step 8
TreeAMR's relative hook, AMR-7), the reset is counted as stage and step
limiter with the step limiter's injection (`reset_step!`, `ohm_tally`), and
`src/cases/shocktubes.jl` has Balsara 1–5, the resistive tube, Komissarov's
current sheet and the atmosphere tube. `bin/shocktube_reference.jl` made the
3200-cell references in `test/data/`; `bin/tableau_comparison.jl` made
`CODE.md`'s SSP3-vs-ARS table. **SSP3(4,3,3) is the default tableau**
(decided in step 6). Non-periodic runs were CPU-only until AMR-7 landed
(step 8); now every backend.

**Step 7** (2D, 3D and higher-order reconstruction, rung 2a). `limiter`
also takes `:ppm`, `:wenoz`, `:mp5`; every reconstruction an offset in the
differences `q_k − q₀` so that 2D/3D runs invariant along `y`/`z` are the 1D
run bit for bit; the initial data's Gauss average is in difference form for
the same reason. `max_div_B` and `evolve!`'s `after_step` monitor;
`src/cases/geometry.jl` and `src/cases/multid.jl`.
`bin/reconstruction_comparison.jl` made the per-reconstruction Balsara table
and `test/data/balsara3_ppm.ref`.

**Step 8** (coarse-fine faces and regridding, rung 2b; finished on TreeAMR
0.2.2). Both walls of a closed box prescribed alike (decided by Erik
2026-10-15; since TreeAMR 0.2.2 the potentials' `walls = :symmetric` and
relative hook, AMR-7 and AMR-8, where step 8 first had its own `low_walls!`,
`outer_points!`), so a uniform closed box is mirror-symmetric bit for bit;
the owned low wall is prescribed: zero tendency, copied into `u` by the
reset (`walls_to_state!`). `src/refinement.jl`; `evolve!` with a static or
an adaptive mesh (`adapt_case!` over every set, AMR-3). Decided by
measurement (`CODE.md`, "Refinement"): the matter's regrid Conservative
width 3 **bounded**; `A_j` conservative along the edge with point values of
**width 4** across it (AMR-9), `Φ̃` PointValue width 4 (`ops_Φ`); `ξ = 16/L`
on every mesh (`L` the longest side; Erik's decision, 2026-10-15); the
matter's ghost fill in **primitives** (Erik's decisions, 2026-10-15 and
2026-10-23): the scratch set `W = (ρ★, s, Yₑ, uⁱ, Eⁱ)`, copied at
same-level faces and prolongated **parent-centred** at refinement
boundaries (`default_ops_W`, Conservative width 3 bounded, Athena++'s
choice), recovery on owned cells only, `P` in ghosts by forward EOS
(`P_from_W`, also for owned cells), no ghost ever recovered, the conserved
ghosts never written by the scheme (only `regrid!`'s own fill); `CODE.md`,
"Refinement", records the three working fills and their branches. Every
fill applies the complete outer boundary condition in one TreeAMR fill
(Erik, 2026-10-15). The magnetic flux across levels holds to rounding as a
rate and as a state (but at an outer face: AMR-11). `bin/interface_order.jl`,
`bin/gauge_damping.jl`, `bin/field_loop_refined.jl`, `bin/ghost_fill.jl`
made `CODE.md`'s step-8 tables.

**2026-11-02, step 9** (analytic curved backgrounds, rung 3;
`claude/step-9-curved-backgrounds`). `src/cases/kerr_schild.jl` — Michel's
flow, `wald_case` and `bondi_case` on a Schwarzschild hole in Kerr-Schild
coordinates (`Analytic(KerrSchild(1))`), on the octant `[0, 4M]³` with the
hole at its corner and Dirichlet faces (the monopole's Dirac string leaves
through the corner); `src/interior.jl` — `HoleInterior(r_in; stage, step)`,
pasted by the reset first, as stage and step limiter, position-only
(proposed; `r_in = M`). Every kernel already read the metric at its own
point, so the scheme did not change; pointwise evaluation is 44% of a step
on a 16³ blast (`bin/metric_cost.jl`; kept: decided by Erik 2026-11-03, no
cache; caching is step 10's). `bin/curved_stationarity.jl` is the `t = 50M`
study (`CODE.md`, "Validation ladder" 3). Round 2 (2026-11-02): the
`t = 50M` study fails the predicted order, and `bin/curved_localise.jl`
located it: a mode that grows through the potentials' relative Dirichlet
hook (AMR-7) copying the gauge drift of `A` across the face; with the
potentials absolute in the ghosts both cases are stationary and second
order (`CODE.md`, "Validation ladder" 3, "Where the error lives"; the fix is
Erik's). Resets deep inside the hole, `r < (r_in + 2M)/2`, are not counted
(Erik, 2026-11-02; `CODE.md`, "The interior").

**2026-11-03, step 9, rounds 3 and 4.** Round 3 (option 1, decided by
Erik): `MHDCase(…; static_potential = true)` makes the potentials'
Dirichlet hooks absolute (`DirichletBoundary(…; absolute = true)`), valid
only for potentials that do not depend on `t`; the Kerr-Schild cases
declare it, every other case keeps the relative hook (AMR-7) and its output
bit for bit; the boundary testset in `test/curved_tests.jl` holds a gauge
offset out of `𝔅`. The design rule is in `CODE.md`, "Boundaries".
`bin/curved_localise.jl`'s `relhook=true` is the negative control,
`interior=false` the no-interior run. Round 4: `spinning_wald_case` (Wald's
uncharged field on a Kerr hole, `a = M/2`, `0.9M`, a passive floor fluid,
`Φ̃ = aB₀`, so `gauge_damping = 0`, `MHDCase`'s new field), `kerr_schild_r`;
the octant shifted by `L/256` in `z` off the `r = 0` disk;
`bin/curved_localise.jl kwald`. The `50M` study (jobs 588687–588689,
588704–588706): second order at `10M`, but `M/8 → M/16` at `50M` fails —
`a = M/2` 0.79–1.55, `a = 0.9M` 1.12–1.93; the Euclidean paste at
`a = 0.9M` misses `r₋` and grows, the ball in Kerr-Schild `r` does not
(`CODE.md`, "The spinning Wald case"; both for Erik). The interior (the
paste), the coarse-pair rates and the deduplication were decided by Erik
2026-11-03.

**2026-11-05.** Step 9 was accepted as is by Erik on 2026-11-05, including
round 4's spinning Wald case, whose `50M` drift fails the prediction on the
finest pair at both spins. That spacetimes with black holes are not
expected to work out of the box is recorded under [Known
risks](#known-risks) (`CODE.md`, "Known risks").

**2026-11-06/07, step 10** (the TOV star in the Cowling approximation, rung
4; `claude/step-10-cowling-tov`, branched from
`eschnett-claude/spacetime-hydro-coupling-144389`). Step 10, the Cowling TOV
star on `Analytic(TOVMetric)` (the analytic TOV metric), waits for nothing:
it no longer reads TreeGH (decided by Erik 2026-11-06; [The coupling
contract](CODE.md#the-coupling-contract)). It built `src/tov.jl` and `src/cases/tov.jl`;
the public verbs (`prepare!`, `rhs!`, `stage_solve!`, `stage_limit!`,
`step_limit!`, `max_rate`, `initial_state!`, `MHDProblem(fields, case; …)`);
the indexed provider calls and `PointwiseMetric` (the contract binds once
per centering; replaced by `VertexMetric` in round 2, 2026-11-08);
`:hlle_split` in `src/riemann.jl`. `bin/tov_cowling.jl` is the step-10
script; `bin/tov_study.jl`, `bin/tov_drift.jl` and `bin/tov_modes.jl` made
`CODE.md`'s rung-4 record. Built and measured, for Erik's review.

**2026-11-08.** Steps 0 (scaffolding), 1 (the pointwise recovery), 2 (the
pointwise physics), 3 (the implicit stage solve), 5 to 8 and 9 are done;
step 10 is built and measured, for Erik's review (`PLAN.md`'s status
paragraph, amended 2026-10-14, in step 9's rounds 2–4, 2026-11-06 and
2026-11-08, and `CLAUDE.md`'s "Current state" of that date). What the
steps delivered, as `CODE.md`'s status paragraph listed them (amended in
step 9, on 2026-11-06 and in step 10): steps 0 to 3 and 5 to 7 of `PLAN.md`
are done — the scaffolding; the pointwise layer: units, the variable
layouts, the point metric, `prim2con` and the 3+1 primitive recovery; the
pointwise physics a right-hand side evaluates; the implicit stage solve;
the staggered scheme on the mesh, with the vacuum electromagnetic wave and
the circularly polarized Alfvén wave in 1D (rung 1a); and the shock tubes,
the resistive tube swept over σ, the current sheet and the atmosphere in 1D
(rung 1b); and the scheme in 2D and 3D on a uniform mesh, with PPM, WENO-Z
and MP5 beside PLM (rung 2a) — as are steps 4a–4c in IMEXRungeKutta;
coarse-fine faces and regridding (rung 2b, step 8); and the analytic curved
backgrounds, the Wald solution and the magnetized Bondi flow on a
Kerr-Schild hole with its interior (rung 3, step 9).

Erik redesigned the coupling contract (TreeGH's PR 25,
merged 2026-11-08 as 61bcb75, builds GH-1 as `ADMMetric`): both directions
cross at TreeGH's owned vertices in 3+1 variables, and every conversion
between centerings is this package's. `CODE.md` ("The coupling contract",
"Metric at cells, faces and edges", "Matter to the vertices") and `PLAN.md`
(GH-1, GH-3, step 10's round 2, step 11) are amended; step 10 replaces its
`PointwiseMetric` with `VertexMetric`. Step 11 waits for GH-2 to GH-4 (GH-0
has landed, and GH-1 as `ADMMetric`, TreeGH's PR 25, on 2026-11-08).

**2026-11-08, step 10, round 2** (`src/vertex_metric.jl`,
`test/vertex_metric_tests.jl`) built this package's side of the
redesigned contract: `VertexMetricSet`, `vertex_metric!`, `VertexMetric`,
`SampledADM` (GH-1's reference); `PointwiseMetric` is gone;
`Analytic(TOVMetric)` stays the Cowling star's provider. Measured to 200 M
(`bin/tov_study.jl metric=vertex` with `bin/tov_compare.jl`, jobs
593624–593629; `CODE.md`, "Metric at cells, faces and edges"; the numbers
under [Validation ladder](#validation-ladder), 2026-11-09, step 10, round
2): the advected `√γ D s` just outside the surface, which alone does not
converge, was left for Erik.

**2026-11-10, step 10 accepted.** Erik accepted step 10, both rounds, as
built and merged (PR #6, 55da833; PR #7, 772f3ec): its decisions marked
**(proposed)** in `CODE.md` (the verbs `public`, not exported; the contract
on shared dependencies only; `VertexMetric` and `Mv`'s `G = 4`, width 6,
Dirichlet outer boundary, fallback and its count; the static-background
gauge; the TOV solve as built; the radius boxes) are decided, and `PLAN.md`
marks the step done. The same day TreeGH's `main` (c7bb895) was found to
carry GH-3 (79ad132) and GH-4 (0cd5f00), still as 0.1.1, unregistered;
step 11 started on `claude/step-11-dynamical-tov`. Step 10 as `PLAN.md`
gave it, at its acceptance:

> Built and measured, round 2 included; the items marked **(proposed)** are for Erik. The step
> reads no TreeGH. Its measurements against the acceptance list below are in
> [HISTORY.md, "Validation ladder"](HISTORY.md#validation-ladder), the changes to its scope in
> [HISTORY.md, "The coupling contract"](HISTORY.md#the-coupling-contract), and the current numbers
> in `CODE.md`, "Validation ladder" 4 and "Metric at cells, faces and edges" ("As built in step
> 10, round 2").
>
> **Inconsistent:** this step is not marked done, its items carry **(proposed)**, and round 2 is
> "for Erik"; `CLAUDE.md`'s former "Current state" (now [HISTORY.md, "The steps of the
> plan"](HISTORY.md#the-steps-of-the-plan)) said step 10 is "built and measured on
> `claude/step-10-cowling-tov`, for Erik's review". But the git log of `main` has "Merge pull
> request #6 from eschnett/claude/step-10-cowling-tov" (55da833) and, after "Step 10, round 2: the
> vertex metric under the redesigned coupling contract" (0e81ea9), "Merge pull request #7 from
> eschnett/eschnett-claude/coupling-contract-change-419d41" (772f3ec): both rounds are merged.
>
> `CODE.md`: "The coupling contract", "Metric providers", "Gauge for the TOV milestones",
> "Floors, the atmosphere and the magnetosphere", "Refinement", "Riemann solver".
> Waits: nothing. AMR-4 (strongly wanted) and AMR-3 (wanted) have landed.
>
> Changes:
> - **`src/tov.jl`:** the host TOV solve in isotropic coordinates, for the polytrope K = 100,
>   Γ = 2, ρ_c = 1.28e−3 (`IdealGasEOS` at `polytropic_entropy`).
> - **`TOVMetric <: SpacetimeMetrics.AbstractMetric`:** `isbits` and dual-generic. The step decides
>   its storage (a fixed-size spline, or an Adapt-ed device array) and records it.
>   **The Cowling star's provider is `Analytic(TOVMetric)`**, pointwise like every analytic
>   provider; its cost per call is measured against Kerr-Schild's 102 ns and 234 ns
>   (`bin/metric_cost.jl`).
> - **The potentials' outer boundary** is decided here. The Cowling TOV star is static, so if its
>   exterior field comes from an exact static potential, `static_potential = true` (option 1, the
>   case's own potential in the ghosts) applies as is; options 2 (a gradient-extrapolating
>   relative hook) and 3 (a gauge that damps a static `χ`) matter only for dynamic cases
>   (`CODE.md`, "Boundaries").
> - **This package's side of the coupling contract** **(proposed)** (`CODE.md`, "The coupling
>   contract"):
>   - the kernels accept a producer's pointwise metric beside `Flat` and `Analytic`: each kernel
>     binds it to the field set it runs over, and `point_metric` and `metric_gradient` pass the
>     point's `(I, b)` beside `x` (the analytic providers ignore it); `src/metric.jl`'s one
>     conversion serves both;
>   - a sampled adapter of any SpacetimeMetrics metric in the contract (test code, unless a case
>     needs it): bound to a field set, it evaluates `dmetric` at its points. It tests this side
>     before TreeGH has GH-1, and it is GH-1's reference.
> - **This package's verbs** **(proposed)**: `TreeGRRMHD.prepare!` (scatter, fill and recovery,
>   given a metric), `TreeGRRMHD.rhs!`, `stage_solve!`, `stage_limit!`, `step_limit!` and
>   `max_rate`, each taking the metric as a keyword, and `evolved_sets`, `initial_state!` and
>   `MHDProblem(fields, case; …)` (`evolve!`'s `build()`); `public`, not exported.
>   `mhd_integrator` and `evolve!` become compositions of them, bit for bit.
> - **The step-10 script** **(proposed)**: `CODE.md`'s sketch ("Two scripts") as a file in `bin/`,
>   which a test includes and runs for a few steps, so that the sketch stays code that runs.
> - **TreeGH is not a dependency** of the package (`[deps]`), in this step or later (`CODE.md`,
>   "The coupling contract"); how step 11's coupled tests load it is step 11's.
> - **`src/cases/tov.jl`**, with geometric refinement boxes.
> - **Round 2** **(proposed)**: **the vertex metric replaces `PointwiseMetric`** (`CODE.md`, "The
>   coupling contract", "Metric at cells, faces and edges"):
>   - `Mv`, a 16-variable vertex set `(α, β^i, γ_ij, K_ij)` at `G = 4`, built only for a run with
>     a producer's metric (`N ≥ 10`; an `ArgumentError` says why), PointValue width 6 in its
>     fill, its outer boundary Dirichlet from the case's own analytic provider;
>   - `vertex_metric!(mhd, adm)`: the owned vertices from any ADM adapter in `ADMMetric`'s form
>     (`at = adm(Mv)`, `(; α, β, γ, K) = at(n, b)`), then `Mv`'s ghost fill; it returns
>     `VertexMetric`, the provider the verbs take as `metric`;
>   - `VertexMetric`'s `point_metric` and `metric_gradient` at the indexed calls step 10 added:
>     vertices read, edges 4, faces 16 and cells 64 Lagrange points, `∂α`, `∂β`, `∂γ` from the same
>     interpolant at the cells, `K` interpolated; the multilinear fallback where `α ≤ 0` or `γ`
>     fails Cholesky, counted in `X`; the derivative layout (`MetricGradient` native 3+1
>     derivatives, or `∂_j g_ab` by the product rule) decided and recorded;
>   - the sampled adapter becomes a sampled **ADM** adapter: any SpacetimeMetrics metric's
>     `(α, β, γ, K)` at the owned vertices of the bound set (test code), GH-1's reference;
>   - `PointwiseMetric` and its per-centering binding are removed; the step-10 script is
>     unchanged, since it runs on `Analytic(TOVMetric)`.
>
>   As built, round 2 departs from this list (`Mv` in its own `VertexMetricSet`, the fill's time
>   an argument, the fallbacks counted by `metric_fallbacks`, the product rule, `SampledADM` in
>   `src/`): `CODE.md`, "Metric at cells, faces and edges" ("As built in step 10, round 2"), and
>   [HISTORY.md, "Metric at cells, faces and edges"](HISTORY.md#metric-at-cells-faces-and-edges).
>
> Accept:
> - **The contract:** a rung-3 case and the TOV star, run through the sampled adapter, reproduce
>   their `Analytic` runs to round-off (bit for bit where both compute the point alike). In round
>   2 the check is this package's, and the runs agree to the interpolation's truncation error,
>   not round-off:
>   - Through the sampled ADM adapter and `Mv`, on Kerr-Schild at `a = M/2` and on the TOV star,
>     two levels: `g` and `∂g` converge at 4th order against `dmetric` at every centering, the
>     outermost ghost layer of a `G = 3` cell set and the points next to a coarse-fine face
>     included; `K` at 4th order; the vertices bit for bit.
>   - The Cowling star through `VertexMetric` reproduces its `Analytic(TOVMetric)` run to
>     200 M, the difference converging at 4th order, with no fallback.
>   - `Flat` and `Analytic` runs are bit for bit unchanged.
> - **The script:** its `main` makes the run `evolve!` makes, bit for bit.
> - **Stationarity:** the central-density drift after 200 M converges at ≥ 1.5.
> - **Conservation:** rest mass to round-off, net of the outer boundary flux.
> - **Modes:** the F, H1 and H2 frequencies are within 3% of Font et al. (2002)'s Cowling values
>   (values copied with citation).
> - **Floored cells** at a coarse-fine surface for width 1, width 3, and limited (AMR-4)
>   **decide the prolongation**.
> - **Light-cone against split speeds** on the star **decides the Riemann speeds**.

**2026-11-15, step 12 — The magnetized TOV star (rung 6).** Started on
`claude/step-12-magnetized-tov`, based on step 11's draft PR #9 (63f5aa4) while
it is reviewed, at Erik's request. Built: `magnetized_tov_case`
(`src/cases/magnetized_tov.jl`), the field diagnostics
(`src/field_diagnostics.jl`), `test/magnetized_tov_tests.jl` and
`bin/magnetized_tov_study.jl`. Measured on the laptop (`CODE.md`, "Validation
ladder" 6), since every CPU node of Symmetry was down ("Not responding" from
08:00 that day; only the H200 nodes up), which also kept the suite off
Symmetry. The entropy fallback is blocked on EOS-3. Step 12 proposed:
- the Cowling spacetime for rung 6, rather than the coupled one;
- the exterior field, the static vacuum dipole of Schwarzschild (Wasserman &
  Shapiro 1983) in isotropic coordinates, `E = 0`, `Φ̃ = 0`;
- the interior field, the quadratic in `r̄²` matching the exterior to second
  order at the surface, and `B_c = 10⁻⁴` at the centre by default;
- the conductivity `MagnetizationCutoff(DensityProfile(σ₀, ρ_min), μ_max)`,
  with `σ₀ = 10⁶`, `μ_max = 10` in the suite and studies;
- `DensityProfile`'s shape kept, which step 2 left for rung 6 to settle;
- the diagnostics' definitions: `Σ|E·B|/ΣB²` inside, the drift
  `Σ|B − B₀|/Σ|B₀|`, the entropy fallback's trigger `½(E² + B²) > τ_fluid` and
  the policy's repairs counted with the atmosphere left out, the outcome map by
  region.

It also opened one question in `CODE.md`, "Open questions": whether the
conductivity should fall where the field's energy dwarfs the fluid's, since the
star's stage fallbacks just outside its surface do not move with `μ_max`.

Later the same day Symmetry's and Nibi's CPU nodes were both down (Nibi: 674
down, 82 drained from 08:10). Erik directed the CPU work to Nibi, then to
Trillium (SciNet; AMD EPYC 9655), and no CPU jobs onto Symmetry's H200 nodes; the
queued Symmetry jobs (598948, 598988–598992) and Nibi jobs (27443903–27443908)
were cancelled unrun. On Trillium the studies on the default box missed the plan's
claim that the exterior's drift converges, and the measurement that followed
(under [Validation ladder](#validation-ladder)) led step 12 to propose one more
decision: the case's `DensityProfile` cutoff `10⁴ ρ_min`, where it had been the
model's default 2.

**2026-11-16, step 12, after review: rung 6 runs coupled.** Erik reversed the
first of step 12's proposals, the Cowling spacetime for rung 6: "i also think
that Cowling isn't necessary, we should evolve the geometry" (passed on by the
step-11 session). Rung 6 now runs through `coupled/` (`problems(; case)`,
`coupled/magnetized_tov_study.jl`, two testsets in `coupled/coupled_tests.jl`).
The Cowling case, its suite test and `bin/magnetized_tov_study.jl` stay as the
cheaper check (proposed in step 12), since the package's suite runs without
TreeGH and the two spacetimes give the exterior's drift to three digits through
20 M. Erik also asked for the cutoff study to be repeated coupled, with a test
of whether the threshold scales with `ρ_min`; it does not (under
[Validation ladder](#validation-ladder) and [Ohm's law and the
conductivity](#ohms-law-and-the-conductivity)). The literature's resolutions
and diagnostics, from the same review, are now in `CODE.md`'s rung 6: neither
Dionysopoulou et al. (2013) nor GRaM-X measures the exterior's convergence,
and neither changes its σ threshold between Cowling and dynamical runs; the
rung's convergence criterion, stricter than theirs, is kept, at Erik's
direction.

**2026-11-18, steps 11 and 12 accepted.** Erik accepted steps 11 and 12 as
built and merged (PR #9, f61ac61; PR #10, e750557; PR #11, d05198f): "i
accept Steps 11 and 12". Step 11's two misses stand as measured — `ℋ`
outside at 1.76 over one 20 M window, and the rest mass's 1.3e−12 of 1.506
over 1000 M, entering with the atmosphere at the outer faces — and the run
at `h = 0.1875` that would tell whether the fourth order's H1 closes was not
made; it stays in `CODE.md`'s "Open questions". Step 12's decisions marked
**(proposed)** in `CODE.md` are decided: σ's shape kept and its threshold a
density of the star's, `ρ_cut = 10⁻⁶` the case's default; the exterior
dipole, the interior continuation and `B_c`'s convention; the conductivity;
Dirichlet boundaries up to the magnetized star; the Cowling case as the
cheaper check beside the coupled rung; the confined-field runs a study, not
a test; and rung 6's convergence criterion, stricter than the literature's.
So is step 11's perturbed star, the one item of that step still marked. The entropy fallback still
waits for EOS-3, so whether `D s` earns its keep stays open; GH-2 and GH-7
stay open with their workarounds. `CODE.md`'s list of TreeGH's items was
stale (GH-3 and GH-4 "have not" landed; how the coupled tests load TreeGH
"(open)") and now says what is so, and `README.md`'s status, which still
said steps 0 to 3 and 5 to 8, now says 0 to 3 and 5 to 12. The two steps as `PLAN.md` gave them, at
their acceptance:

> **Step 11 — The TOV star in a dynamical spacetime (rung 5)**
>
> `CODE.md`: "The coupling contract", "Spacetime coupling", "Time integration". Waits: GH-2
> (workaround: `[sources]`) and GH-7 (wanted; workaround). GH-1, GH-3 and GH-4 have landed on
> TreeGH's `main`.
>
> Changes:
> - **This package's verbs** are step 10's; this step adds `flags`, `regrid_pairs` (today's,
>   public) and `rebuild`, as the script's regrid needs them.
> - **This package's matter adapter** (`TreeGRRMHD.ADMMatter`): `(ρ, S_i, S_ij)`
>   at TreeGH's owned vertices, the mean of the `2^D` cells' `stress_energy` (its `S^ij` lowered),
>   2nd order, with a 4th-order option. Whether it stores them at the cells during `prepare!` or
>   computes them per call is measured and decided here.
> - **The coupled script**, `CODE.md`'s step-11 sketch ("Two scripts"):
>   - one IMEXRungeKutta integrator over both packages' sets;
>   - the explicit part: `TreeGH.ADMMetric` (or `TreeGH.prepare!`), `vertex_metric!` into `Mv`,
>     `TreeGRRMHD.prepare!` with that metric, and both `rhs!`;
>   - the implicit part: the Ohm stage solve with TreeGH's metric at `u★` (TreeGH's limiter never
>     inside it);
>   - the limiters composed; `Δt = min(GH, matter)`;
>   - regrid of every set, and the rebuild of both problems.
>
>   The script and the coupled tests live in `coupled/`, an environment of their own (decided by
>   Erik 2026-11-10). TreeGH's repeated fill is skipped by a key on its input: five fills per
>   step instead of eleven (accepted by Erik 2026-11-13; `CODE.md`, "Two scripts"). The regrid branch, unused
>   by the star's static boxes, gets a test of its own.
> - **The GH CFL factor under SSP3(4,3,3)'s explicit part**, measured here.
>
> Accept:
> - **The frozen metric:** TreeGH's `ADMMetric` of the TOV background, with its right-hand side
>   not called, reproduces step 10's Cowling run to truncation error (GH-1's downstream check).
> - **GH-3's static-matter check** passes with TreeGRRMHD's `(ρ, S_i, S_ij)`.
> - **Constraints:** the matter-corrected ADM constraints converge at ≥ 1.8 away from the surface
>   **(predicted)**.
> - **Modes:** F, H1 and H2 within 3% of Font et al. (2002)'s coupled values **(predicted)**.
> - **Conservation:** rest mass to round-off.
> - **Decides:** the largest stable GH `cfl` under SSP3, on the gauge wave and on the TOV star,
>   which becomes the default; and **the matter's transfer order (open)**.
>
> **State (2026-11-14).** Built and measured (`CODE.md`, "Validation ladder" 5).
>
> Done:
> - the frozen metric, to round-off;
> - GH-3's static-matter check (rate 1.87);
> - rest mass, to 1e−14 net of the reset's injection to `t = 1`; over 1000 M with the fourth
>   order and `ρ_min = 1e−12`, 5.4e−12 to 1.3e−12 of 1.506, converging at about 3 (at 1e−10,
>   5.3e−10 to 1.3e−10): **a miss**.
>   A scan of `ρ_min` (1e−10, 1e−12, 1e−14; jobs 598455–598457) shows it is atmosphere entering
>   at the outer faces, proportional to `ρ_min`, as is the reset's part; `ρ_c` and the constraints do not change;
> - the constraints at ≥ 1.8 to 1000 M on the finer pair, inside and outside, with the fourth
>   order and `ρ_min = 1e−12` (jobs 598575–598577), but for `ℋ` outside over 490–510 M, 1.76:
>   **a miss** in one 20 M window, between 1.96 and 2.01 on either side and 2.24 over
>   250–1000 M. At 1e−10 the least was 1.88 (597892–597894). With the mean the outside rate
>   fell to 1.74 after 500 M;
> - the modes: F −0.02% at `h = 0.375` in the unperturbed runs (+0.67% with the mean). H1 and H2 are excited along
>   their eigenfunctions (`δv`) and measured in the difference from the unperturbed run. With the
>   mean they are within 3% from `h = 0.375`, and at `h = 0.25` within 0.13% and 0.39%. They decay
>   by the scheme's dissipation, as `h⁻²`. Unperturbed, with the mean they missed (+8.38%,
>   −10.56%); with the fourth order H1 holds (−1.43%, −0.83%, −0.64% at `h = 0.6, 0.5, 0.375`)
>   and H2 misses (+9.82% at `h = 0.375`), the mean's start having hidden H1 among the
>   spacetime's lines (found in step 12's review; `CODE.md`, "Validation ladder" 5, "Modes");
> - the GH `cfl`: 1.10 on the star, so `cfl_gh = 1/2` (accepted by Erik, 2026-11-13);
> - `ADMMatter`: the mean computed per call, and the fourth order from a stored cell set with
>   its fallback to the mean at the surface (both accepted by Erik, 2026-11-13);
> - TreeGH's damping `γ0 = 1/(10M)` (accepted by Erik, 2026-11-13); the first studies, at `γ0 = 1/M`,
>   collapsed near 400 M (`HISTORY.md`, "Two scripts");
> - the matter's transfer order: fourth order, the script's default (Erik, 2026-11-13), from the
>   constraints at `t = 0`; the perturbed modes do not decide it (the unperturbed ones favour it,
>   above). At `h = 0.25` to 300 M, its H1 and H2 are +0.8% and +0.5%, against the mean's +0.1%
>   and +0.4%.
> - the atmosphere: `ρ_min = 1e−12` for the coupled runs, the script's default (Erik,
>   2026-11-14), with the three 1000 M studies rerun at it (jobs 598575–598577).
>
> Open for Erik: whether the constraint miss in one window is accepted; a run at `h = 0.1875` to see
> whether the 4th order's 0.8% in H1 closes.

> **Step 12 — The magnetized TOV star (rung 6)**
>
> `CODE.md`: "Ohm's law and the conductivity", "Floors, the atmosphere and the magnetosphere",
> "Primitive recovery". Waits: EOS-3 (wanted).
>
> Changes:
> - `DensityProfile` for σ.
> - An interior poloidal `A_φ` continued by an exterior dipole, sampled on edges.
> - Vacuum `E` outside.
> - The entropy fallback, wired to EOS-3.
> - Diagnostics: field energy inside and outside the star, `E·B`, and `|q|`.
>
> Accept:
> - **∇·B** at round-off.
> - **The exterior dipole** stays the initial field to truncation error, and the drift converges.
> - **Inside the star**, `E·B → 0` at truncation error.
> - **The stage-solve outcome map** in the star is recorded.
> - **With and without the entropy fallback**, the failure counts **decide whether `D s` earns its
>   keep (open)**.
>
> **State (2026-11-17).** Built and measured (`CODE.md`, "Validation ladder" 6); the studies
> and the suite ran on Trillium (AMD EPYC 9655), since Symmetry's and Nibi's CPU nodes were down
> (Erik, 2026-11-15: use Trillium).
>
> Done:
> - `magnetized_tov_case` (`src/cases/magnetized_tov.jl`): rung 4's Cowling star threaded by the
>   static vacuum dipole of Schwarzschild outside the surface (Wasserman & Shapiro 1983), its
>   quadratic continuation in `r̄²` inside, `E = 0`, `Φ̃ = 0`, under
>   `MagnetizationCutoff(DensityProfile(σ₀; ρ_cut, power), μ_max)` with σ's threshold a density,
>   `ρ_cut = 10⁻⁶` (Erik, 2026-11-17: "Yes, build it"), so that `ρ_min` leaves σ unchanged;
>   `DensityProfile`'s shape kept;
> - the diagnostics (`src/field_diagnostics.jl`): field energy inside and outside, `E·B`, `|q|`,
>   the drift of `B`, the entropy fallback's trigger, the outcome map; the study script
>   `bin/magnetized_tov_study.jl`;
> - ∇·B at round-off: at most 3.4e−16;
> - rung 6 runs coupled (Erik, 2026-11-16: evolve the geometry), through `coupled/`
>   (`coupled/magnetized_tov_study.jl`, two testsets in `coupled/coupled_tests.jl`); the Cowling
>   case, test and study stay as the cheaper check;
> - the exterior dipole: coupled, the drift outside the star converges at 1.4–2.6 to 50 M
>   (`h = 0.5, 0.375, 0.25`), on the Cowling metric at 1.2–2.3 (`h = 0.75, 0.5, 0.375`) — once σ
>   is zero below `ρ = 10⁻⁶`, a density of the star's and not a multiple of `ρ_min` (measured at
>   `ρ_min = 10⁻¹⁰` and `10⁻¹²`). At the literature's threshold, `ρ_min`, or at `100 ρ_min` it does not (rates
>   0.3–0.7 over the first 10 M): a miss that decided the cutoff;
> - `E·B` inside converges at 1.7–2.5 (coupled 1.7–2.3); the constraints, coupled, at 1.7 or
>   better, the same at every threshold;
> - the outcome map, recorded: fixed point everywhere inside the star; outside, `σ = 0` but for
>   the band just outside the surface, where the fallback takes 4.1%, 0.004% and 0.0006% of the
>   stages by resolution (coupled at `h = 0.5 … 0.25`: 0.004%, 0.0006%, 0);
> - after review: the squared profile (`power = 2`, `cutoff = 1`) changes nothing on the
>   dipole star; the confined-field star of Dionysopoulou et al. (2013) and GRaM-X: its numerical
>   loss converges at 2.4–4.3 (`h = 0.75 … 0.25`), σ's excess decay converges and scales near
>   1/σ₀, and at σ₀ = 100 the central field falls two decades by 9.65 ms;
> - the confined-field star coupled (Erik, 2026-11-17: "Confined star coupled"): its central
>   field follows the Cowling star's to 0.4% at `h = 0.5, 0.375, 0.25`, the numerical loss
>   converging at 2.9–4.2 and σ's excess scaling near 1/σ₀; at σ₀ = 100 two decades by 9.65 ms;
>   at σ₀ = 10⁶ no late rise to 9.85 ms; F and H1 from `ρ_c` within 0.6% of linear theory;
> - the suite at one thread, at four, with bounds checks and in the clean checkout, 26635/26635
>   each at 01ff9cf, 26658/26658 at a237712 and 26664/26664 at 4edf568, and the coupled suite,
>   25/25 three ways, then 32/32 with the magnetized star, on Trillium (`HISTORY.md`, "The test
>   suite").
>
> Blocked:
> - the entropy fallback, on **EOS-3**: without it, the counts are measured (the energy inversion
>   fails outside the atmosphere in at most 10 cells at a time over 50 M); with it, nothing can be
>   measured, so whether `D s` earns its keep stays open.

**2026-11-18, AMR-5 found landed.** Erik pointed out that AMR-5
(`workgroupsize` on `map_blocks!`) is done. It landed in TreeAMR 0.2.1
(a0a977b), as `CODE.md`'s list of TreeAMR's items and `PLAN.md`'s table
already said, but step 14 still listed it under "Waits" and `CODE.md`'s
AMR-5 item did not say how it landed. Step 14 now waits for nothing.

> **Step 14 — Precision, threads, devices, benchmark**
>
> Waits: nothing. AMR-5 (wanted) has landed in TreeAMR 0.2.1.
>
> Changes:
> - Device tests behind `TREEGRRMHD_TEST_BACKEND` (`cuda`, `metal`).
> - A Float32 smoke run.
> - Bit-identical states across thread counts.
> - Benchmark scripts giving ns per cell per RHS phase, after TreeGH's step 9.
>
> Accept:
> - **CUDA Float64:** the Cowling TOV matches the CPU run to recorded differences.
> - **Metal Float32:** the smoke run is recorded, pass or fail.
> - **The per-phase timing table** is recorded.
>
> **State (2026-11-19).** Built and measured (`CODE.md`, "Precision and devices": "Threads",
> "Devices", "The per-phase table"); the cluster runs went through SimLaunch specs in `jobs/`
> on Symmetry (the suite and the thread scan on AMD nodes, everything on a device on one H200).
>
> Done:
> - **CUDA Float64:** the Cowling star to 200 M on an H200 matches the same run on its node's
>   CPU in `ρ_c` at every 10 M to 26 ulp, in a tenth of the time.
> - **Metal Float32:** passes — the device tests 152 of 152, and the Cowling star at the
>   script's default size to 200 M, 2.6·10⁻⁵ of `ρ_c` from the `Float64` run; on the H200 at
>   `Float32` within 3.0·10⁻⁵ (job 606641).
> - **The per-phase table**, recorded on the CPU at 1–64 threads (cn101) and on the H200 at
>   both types, both recoveries and two sizes; no workgroup shape gains more than 2% a step,
>   so the backend's choice stays.
> - Bit-identical at one and four threads (`test/threading_tests.jl`, three runs); the device
>   tests at both types with both recoveries, 304 of 304 on the H200.
> - `workgroupsize` through `MHDProblem` and `evolve!`; the phases as named functions;
>   `bin/benchmark.jl`, `bin/backend.jl` and `backend=`/`type=` on `bin/tov_cowling.jl`.
> - The split recovery is a device's default, fused the CPU's (decided by Erik 2026-11-20):
>   the split is 14–15% faster a step on the H200 and 5% slower on the CPU.
> - The block-owner partition measured at Erik's request (2026-11-20, job 606773): within
>   1% of `:even` at 8–64 threads and on a mesh eight times the size, so AMR-12 was not
>   written.
> - The device claim's counts are looser than first written: a block's share of the
>   recoveries, not `sqrt(eps)`, and the flag word without its not-converged bit at
>   `Float32`. Kept so by Erik (2026-11-20), against a tenth of a share, which would still
>   have left twelve times the largest difference measured (0.008 of a share).
>
> Reported to SimLaunch by Erik (2026-11-20):
> - A study re-snapshotted under the same name keeps environments marked compiled
>   that are not (job 606333 failed "not precompiled"); `--run` did not take a thread list's
>   label (`scan`), only each `scan-tN` (it does now); `prepare` refuses a whole spec when one run asks for
>   more cores than a site's node has; and there is no way to refresh one script of a prepared
>   study, so `bin/benchmark.jl` was copied into `grrmhd-step14-2` by hand for job 606643.

**2026-11-24, step 14 accepted.** Erik accepted step 14 as built, measured and merged (PR #13,
4c15565): "i accept step 14". Its three acceptance items stand as recorded above, and its
decisions were taken on 2026-11-20: the split recovery as a device's default, no AMR-12, and
the device claim's looser counts.


> **Step 13 — Tabulated EOS and Yₑ (rung 7)**
>
> Waits: nothing (EOS-4 landed in EntropyEOS 2.3.0).
>
> Changes:
> - A TOV star on a real table (SFHo or DD2), with tests gated by `ENTROPYEOS_TABLE_DIR`.
> - β-equilibrium initial data.
> - `Yₑ` advection.
>
> Accept:
> - Stationarity as in steps 10 and 11.
> - The `D Yₑ` integral conserved to round-off.
> - Gated tests skip cleanly when the variable is unset.
>
> **State (2026-11-21).** Built and measured (`CODE.md`, "Thermodynamics", "Validation ladder"
> 7), on EntropyEOS 2.3.0 (v2.3.0, 542c32c).
> Erik's choices (2026-11-20): the star at the slice's cold edge, measured before any fix; the
> Cowling and the coupled star both as full studies; DD2 for the suite's tests, SFHo as a
> second Cowling study. The studies ran on Symmetry's AMD nodes through SimLaunch specs in
> `jobs/`: the Cowling stars as jobs 607056–607061, the coupled star as 607062, 607068 and
> 607064, the matter outside the star as 607220 and 607248–607251, the Cowling star to 1000 M
> as 607606, the suite as 607067.
>
> Done:
> - `cold_barotrope` (`src/tov_table.jl`) on EOS-4's slice, the TOV solve generic over the
>   barotrope (the polytrope bit for bit), the star's matter as a `TOVComposition` apart from
>   the metric, `tabulated_tov_case` with a cold atmosphere at `ρ_min`, the reset's `D Yₑ`
>   and entropy-floor tallies; `table=` on `bin/tov_study.jl` and
>   `coupled/tov_coupled.jl`, and `diag=` on `bin/tov_study.jl`.
> - **Gated tests skip cleanly**: without `ENTROPYEOS_TABLE_DIR` the five gated testsets are
>   one broken test each and named at the end of the run; with it, 26785 of 26785 three ways
>   ("The test suite"); the coupled suite's three gated testsets (`coupled/tabulated_tests.jl`)
>   pass with the tables.
> - **Stationarity, Cowling**: the drift averaged over 160–200 M converges at 1.53, 1.90 (DD2)
>   and 2.45, 2.60 (SFHo) at `h = 0.75, 0.5, 0.375`; the drift at 200 M misses on one pair
>   each (1.40, 1.07), where the oscillation's half-range is larger than the drift.
> - **Stationarity, coupled** (DD2, `h = 0.6, 0.5, 0.375`, to 1000 M): the constraints converge
>   at 1.8 or better on the finer pair to 260 M, inside and outside, then fall to 1.41–1.66
>   as the star's oscillation grows, e-folding in about 330 M at every `h`; on the Cowling
>   metric the same star's oscillation is damped. **A miss, open.**
> - **`D Yₑ` to round-off**: over 200 M on the Cowling metric, to 2·10⁻¹⁶ net of the reset at
>   `h ≤ 0.5`; at `h = 0.75` the shed matter leaves through the outer faces, and finer meshes
>   do not shed it. Over 1000 M on the Cowling metric `D Yₑ` moves by 1.6·10⁻¹³ where the rest
>   mass holds to 4.7·10⁻¹⁶. **Holds over 200 M; over 1000 M open.** Coupled, the rest mass and
>   `D Yₑ` move by 2–8·10⁻¹² with the atmosphere at the outer faces, as rung 5's.
> - The cold edge measured: the entropy floor fires on 0.3–0.5% of the star's cell-steps, nearly
>   all in the first 50 M, and not at all in the coupled runs but six cells; no fix proposed.
>
> Proposed (in `CODE.md`, "Thermodynamics"): the barotrope's surface at `ρ_min`, and the
> atmosphere cold, keeping the replaced state's `Yₑ`.
>
> Found while measuring:
> - SimLaunch refuses `submit --run B` while run A of the same checkpointed spec runs, so the
>   coupled studies became one spec per run (`tabulated-tov-coupled-mid.toml`,
>   `-fine.toml`); for Erik to pass on.
> - Study `grrmhd-step13-1516278e305c` on Symmetry is left over from the first specs; for Erik
>   to delete.

**2026-11-22, step 13: why the coupled star's oscillation grows.** The coupled star's growing
line (2.8–3.0 kHz) is its own coupled F mode: on the Cowling metric the same star's F is at
4.2–4.4 kHz and damped, and the late `ℋ` inside is dominated by the line's second harmonic
(5.7 kHz).
The script advances TreeGH and the matter in one integrator, so no exchange lag drives it.
Two hypotheses, tested at `h = 0.6` to 600 M on Symmetry's `amdq`:
- **TreeGH's constraint damping, as in GH-8** (`jobs/tabulated-tov-coupled-damping.toml`, commit
  8b77484, study `grrmhd-step13-8b77484fcb70`, jobs 607869–607873, about 2.5 h each): rejected.
  The mode grows at `γ0 M = 0, 1/20, 1/10, 1/5` alike, and `γ2 = −1/2`, which suppressed GH-8's
  mode, makes it grow from 100 M.
- **The box** (`jobs/tabulated-tov-coupled-box.toml`, commit defaef5, study
  `grrmhd-step13-defaef57027b`, jobs 607905 and 607906, 4.3 and 5.0 h): confirmed. With the
  star's mesh unchanged and the box widened to `L = 48` and 96, the e-folding goes from 340 M
  to about 1800 M and to a decay, and the line moves from 2.82 to 2.88 and 3.04 kHz. TreeGH's
  Dirichlet outer boundary reflects what the star sends out.

The tables are in `CODE.md`, "Validation ladder" 7. The coupled study's miss at `L = 24` is
therefore the box, and the study on a wider box is open, for Erik to decide.

**2026-11-24, step 13: the coupled study at `L = 96`.** Erik chose to rerun the coupled study
on the widest box of the test (`jobs/tabulated-tov-coupled-wide.toml`, `-wide-mid.toml`,
`-wide-fine.toml`, commit 892a43f, study `grrmhd-step13-892a43f86d5a`, Symmetry `amdq`, jobs
608225, 608226, 608227 and 609114; 8.3, 16.2 and 46.1 h). The `h = 0.375` run outlived its
24 h job and was continued from its checkpoint at 520 M with `simlaunch resubmit`. All three
reached 1000 M. The oscillation is damped and levels off, the F line sits at 3.08–3.15 kHz at
every `h`, and the finer pair converges at 1.8 or better except outside around 100 M (1.0–1.4)
and at 750 M (1.78). The rest mass net of the reset gains up to 1.3·10⁻¹⁰, ten times
`L = 24`'s loss and of the other sign, not separated. Measured with throwaway scripts in the
session's scratchpad (fits of a damped sinusoid on a grid; numpy only, since scipy was not
installed). The tables are in `CODE.md`, "Validation ladder" 7; whether this meets step 13's
coupled acceptance is Erik's call.

**2026-11-24, step 13 accepted.** Erik accepted step 13 as built and measured: "i accept step
13". The coupled study stands as measured at `L = 96`, with its misses outside around 100 M
(1.0–1.4) and at 750 M (1.78) on the finer pair, and the `L = 24` study as the record of the
outer boundary's effect. `D Yₑ` over 1000 M on the Cowling metric, the F line beyond `L = 96`
and the rest mass the wide box gains stay in `CODE.md`'s "Open questions". The step's two
proposals in `CODE.md`, "Thermodynamics", are decided: the cold barotrope on EOS-4's slice, and
the barotrope's surface at `ρ_min` with a cold atmosphere keeping the replaced state's `Yₑ`.
At Erik's request the leftover studies `grrmhd-step13-1516278e305c`,
`grrmhd-step13-8b77484fcb70` and `grrmhd-step13-defaef57027b` were deleted from Symmetry; the
last two had been fetched into `simlaunch-data/` first.

> **Step 15 — Review pass**
>
> - Read `CODE.md` against the code once more.
> - Mark rungs 1–7 *(Done.)*.
> - Update `README.md`'s status, `CODE.md`'s status paragraph and `CLAUDE.md`'s "Commands".
> - Move anything still marked **(predicted)** or **(open)** to measured, or to "Possible
>   extensions".
> - Delete this file.

**2026-11-24, step 15: the review pass, and `PLAN.md` retired.** Erik's choices
(2026-11-24): the upstream requests still waiting move into `CODE.md` ("Requests still
waiting"); the plan's ground rules that still apply fold into `CLAUDE.md`'s "Conventions" and
"Repository facts"; no new runs, so each open question became a known risk or a possible
extension as measured; and the **(proposed)** markers stay until Erik decides them one by
one. Six readers checked `CODE.md` against the code section by section, and each finding was
checked again before `CODE.md` changed. What was wrong, and is now as the code has it:
- **The regrid** was described as step 8 first built it — a complete fill of its own first,
  and no hook for a potential in `regrid!` — where `regrid_pairs` passes every evolved set its
  own hook and `regrid_state!` fills nothing first; `W` was missing from the sets passed
  `=> nothing`, and the potentials' low walls are written by the reset.
- **The boundaries**: `AllVariables` was said of every set (the potentials take the relative
  hook, or the absolute one when static); the matter's ghost fill was said to be `U`'s
  conserved hook (the scheme fills `W` through `primitive_boundary`); "the Kerr-Schild cases"
  declare static potentials (the three stars do too); the potentials' options 2 and 3 were
  "open for step 10's outer boundary" (the stars take option 1).
- **Counts and names**: `X` has 34 slots, not 31, with the `D Yₑ` injection and the entropy
  floor's tallies; `solve_ohm_stage` takes `proj` and `model`; `TOVMetric{T,NK,E}`;
  `VertexMetric` refuses the coordinate forms of `point_metric`; `problems` takes `order`,
  `ρ_min` and `case`; `forget_fill!` runs after the other verb; the ball at `r_in = M` is
  about 0.8% of the octant, not 0.4%; the Löhner indicator always reads all three fields;
  `default_ξ` takes a case's own `gauge_damping`; the 2D/3D bit identity is tested under four
  and two reconstructions, not every one; `central_density` is in `src/driver.jl`.
- **Upstream**: the retired probes include EOS-4 and EOS-8 to EOS-11; AMR-2 and AMR-3 are
  landed; `[sources]` takes IMEXRungeKutta from `main` (not the 1.4.0 tag) and EntropyEOS at
  `v2.3.0`; `tov_boxes!` reads `Forest`'s field `leaves`, the one non-export used.
- **Numbers that had moved**: the default-tolerance round trip (about 10⁻¹² since EntropyEOS
  2.0, not 9.8·10⁻¹³) and the `Float32` smoke run (2.3·10⁻⁵, not 3.6·10⁻⁵); the 2D explosion
  is exactly symmetric since both walls are prescribed; rung 3's finest pair holds for every
  variable but the charge.
- **The inventory**: the Tests list named the test helpers' old homes;
  `test/precision_tests.jl`, `test/units_tests.jl`, `src/cases/gauge.jl`, the experiment
  scripts in `bin/` and two rung-7 specs were not listed; CI's coupled job was left out of
  "Julia version".
- Every **Inconsistent:** note is resolved and gone (eleven in `CODE.md`, one each in
  `README.md` and `CLAUDE.md`, three in `PLAN.md`).

Not changed, for Erik: rung 2b's tables were measured with the ghost fill of the time
(PointValue width 2) and are not rerun with today's parent-centred fill; the relative-hook
tables of rung 3 measure a configuration no case uses now and could move here. The plan's
preamble, its ground rules and the agent brief, as they stood when the file was deleted:

> For the sessions that implement TreeGRRMHD, one step at a time. The **design** lives in
> `CODE.md`. Read it first, in full: it is authoritative. This file is only the work breakdown:
> - what each step changes, and what it must not change;
> - what each step must measure and record;
> - and, because this package stands on siblings that are still growing, exactly what it needs
>   from them.
>
> `CLAUDE.md` has the mechanics. Delete this file when the last rung is marked *(Done.)* in
> `CODE.md`.
>
> The current status is `CODE.md`'s status paragraph; how the steps went, and when each upstream
> item landed, is in `HISTORY.md`, "The steps of the plan" and "Upstream prerequisites". The
> "state" column of the table in [Upstream requirements](CODE.md#requests-still-waiting) has each item.
>
> The steps follow `CODE.md`'s validation ladder (rungs 1–7):
> - It is preceded by the pointwise physics and the IMEX package.
> - It is followed by a device step and a review pass.
> - Every step ends in a green suite and a `CODE.md` update.
>
> - Read `CLAUDE.md` first. Then read this file's ground rules and the step, `CODE.md`'s "Sharp
>   edges", then the `CODE.md` sections the step names.
> - **Work on a branch** named `claude/step-N-<slug>`, off `main`. For steps 4a–4c, the branch is in
>   the IMEX package's repository.
>   - Commit in TreeAMR's style: implement, then measure, then record, with the measured numbers in
>     the commit body.
>   - **Do not merge into `main` and do not push.** Report the branch and its commits.
> - **Never edit a sibling checkout** (TreeAMR, TreeGeneralizedHarmonic, EntropyEOS,
>   SpacetimeMetrics, TreeHydro; IMEXRungeKutta outside steps 4a–4c).
>   - If a listed upstream item has not landed, do everything that does not depend on it, and
>     report the step as blocked on that item's ID.
>   - If the step needs something upstream that is not listed, or a listed item turns out to be
>     insufficient, write the requirement in the format of
>     [Upstream requirements](CODE.md#requests-still-waiting) and report it.
>   - A workaround listed here is allowed, and is marked in the code with the item's ID. Any other
>     workaround is not.
> - **Dependencies resolve from releases, never from sibling checkouts.**
>   - TreeAMR and SpacetimeMetrics come from the General registry.
>   - Unregistered ones are named by URL in `Project.toml`'s `[sources]`, which Julia 1.11 and
>     later read; the floor is 1.13 (CODE.md "Julia version"). That covers EntropyEOS until EOS-0
>     and the IMEX package, and will cover TreeGH and its unregistered dependencies until GH-2. CI,
>     the clean-checkout check and a developer all resolve them the same way, so CI adds nothing by
>     hand.
> - **Julia 1.13 floor**. Be generic in `T` and in the backend from the first line:
>   - `T` is a leading positional argument (default `Float64`); `backend` is a keyword (default
>     `CPU()`).
>   - No float literals where `T` is in play; every callback is `isbits`; per-block metadata goes
>     through `to_backend`.
>   - Physics is validated in `Float64`; `Float32` is a smoke test.
> - **Tests are small.**
>   - Sizes: 1D up to 400 cells, 2D up to 128², 3D with `N = 8` blocks on a few roots.
>   - Time: under about 60 s per test file, and the whole suite under about 10 min at one thread.
> - Before and after each step, run the full suite at the default thread count, at
>   `julia_args = ["--threads=4"]`, and once with `--check-bounds=yes`, each at the floor (Julia
>   1.13) and at the current release (the same until 1.14 is released), and the clean-checkout
>   check under the floor (`CLAUDE.md`, "Commands").
> - **Spec-first.**
>   - When the step shows `CODE.md` wrong or incomplete, fix `CODE.md` to describe the current
>     state, and record in `HISTORY.md` what changed, when and why.
>   - Replace each **(predicted)** the step measures, and decide each **(open)** the step owns.
>   - Never loosen an assertion to get green. Report the failure instead.
> - **Testset names are claims.** Each opens with a comment naming the failure mode it guards.
>   Rates, drifts and iteration counts are asserted as numbers with tolerances.
> - One step at a time; the next starts from a green suite on `main`.
>
> ## Running a step as an agent
>
> This is TreeGH's pattern.
> - **One implementation agent per step**, in its own worktree, with the brief below. At most one
>   runs at a time, because each step depends on the previous one.
> - The agent does not ask questions mid-step. Where it would have asked, it decides, marks the
>   decision **(proposed)** in `CODE.md`, records in `HISTORY.md` that step N proposed it, and lists
>   it in the report.
> - **The reviewer:**
>   - checks out the branch and runs the suite at one and four threads;
>   - reads the `CODE.md` diff;
>   - walks the acceptance list against the report;
>   - merges only then.
>
>   A failed item goes back to the same agent with the finding, not to a new agent, and the
>   reviewer does not fix it themselves.
>
> **The brief** (replace `N`):
>
>     You are implementing step N of PLAN.md in the Julia package at <path>. Read CLAUDE.md,
>     then PLAN.md's "Ground rules", "Upstream requirements" (the items step N waits for) and
>     step N, then CODE.md's "Sharp edges" and the CODE.md sections step N names. Work on the
>     branch claude/step-N-<slug> in this worktree; commit in TreeAMR's style with measured
>     numbers in the commit body; do not merge, push, or touch TODO.md or any sibling checkout.
>     Do all of step N. If part of it is blocked — an upstream item not landed, a device you do
>     not have — finish everything else and say exactly what is blocked, by which ID. Never
>     loosen an assertion to get green. When you would ask a question, decide, mark it
>     "(proposed)" in CODE.md, record in HISTORY.md that step N proposed it, and list it in the
>     report. End with the report PLAN.md specifies.
>
> **The report**, in this order:
> 1. the branch and its commits, one line each;
> 2. the acceptance list, each item marked *done*, *measured* (with the number), or *blocked*
>    (with the ID or reason);
> 3. the suite's summary lines at one and at four threads, verbatim;
> 4. every `CODE.md` change, quoted, with the `HISTORY.md` entry that records it;
> 5. the decisions it took, each marked (proposed);
> 6. anything the next step should know, and any new upstream requirement, in the format below.
>

**2026-11-24, step 15: 59 proposals decided as built.** Erik decided the 59 decisions
`CODE.md` marked **(proposed)** whose code does what they say: "Decide A as built". Each lost
its marker. They are, by `CODE.md`'s sections: the device metadata uploaded with
`KernelAbstractions.allocate`; the covariant momentum source and its being the default; the
background `𝔅̄ⁱ`, densitized; σ as an `isbits` model in `src/ohm.jl`, `conductivity_slope`,
`MagnetizationCutoff` and `μ = +∞` where `D ≤ 0`; `GeometricEOS`; the recovery seeded from
the state; the velocity from the rapidity; the round trip measured against `𝓔 = τ + D`; the
policy flags as the only validity signal; `P` at 30 slots and the diagnostics set `X`; the
reconstructed variables, PLM and the higher orders; the light-cone fluxes and
`physical_flux`; the UCT-HLL EMF, its kernel and the additive corner `E`; the reset writing
back every repaired cell; `cfl = 2/5`; the stage solve per cell and stage, writing only `E`,
carrying `u = W v`, its rank-one term, its branch rule and its tolerance; the metric
providers, the one derivative-order conversion, `D = 3` coupling, `Mv`'s width 6 and the
derivatives evaluated at the sources; the right-hand side's order, `P_from_W` at owned
cells, the charge and the gauge averages; rung 2b's flux claim as a rate, the corner EMF
accepted, the PointValue negative control and the outer-face mismatch recorded; the
Dirichlet hooks, the low walls in the state and the refined box's asymmetry recorded; the
indicator, the regrid, the initial and the static mesh, and `W`'s variables; and rung 1b's
references, `plateau_error`, the current sheet's quasi-static start and the atmosphere tube.
Still marked: the entropy fallback (waits for EOS-3), two stage-solve ideas never built (a
predictor in the atmosphere at `OHM_SIGMA_ZERO`, near-null predictors in the sweep), and
SSP2(2,2,2) "kept for debugging", available in IMEXRungeKutta but run by nothing here.

**2026-11-24, step 15: the last four proposals moved to "Possible extensions".** Erik: "Move
them to extensions". The entropy fallback stays described in `CODE.md`'s "Primitive
recovery" as a design not built, waiting for EOS-3; the predictor in the atmosphere at
`OHM_SIGMA_ZERO`, the near-null predictors in the stage solve's sweep, and SSP2(2,2,2) as a
debugging tableau (available from IMEXRungeKutta, run by nothing here) are listed as possible
extensions. `CODE.md` now has no **(proposed)** and no **(open)** marker.

**2026-11-24, step 15 accepted.** Erik accepted step 15, the review pass, as done: "i accept
step 15". It was the plan's last step. Two things it noted stay as they are: `tov_boxes!`
reads TreeAMR's unexported `forest.leaves`, and rung 2b's tables stand as measured with the
old ghost fill, not rerun.

**2026-11-24, an independent review after the plan.** At Erik's request a reviewer with no
part in building the package read the design, the code and the retired `PLAN.md`. It found
no error in the equations, the fluxes, the EMF, the stage solve or the recovery, and a 2D
oblique Alfvén wave with one root refined converged as the uniform mesh does (L∞ 2.08–2.26
against 2.12–2.27, N = 8 to 32). It found claims and tests that were weaker than they read,
and Erik had them fixed ("Yes, fix them"):
- **Rung 6's inside numbers were the tableau's.** `Σ|E·B|/ΣB²` 9.27e−5 and `|E|/|B|`
  1.10e−2 inside the magnetized star (`h = 1`, 2 M) were attributed to the truncation of a
  poloidal field and to the star's velocity; under ARS(4,4,3) they are 2.92e−9 and 1.92e−3,
  with the field's drift unchanged (1.684e−2). They are SSP3(4,3,3)'s per-step offset of `𝔈`.
  `CODE.md` (rung 6, "Known risks") and the test say so now, and a `@full_tier` testset runs
  both tableaux.
- **Three stars' stationarity was a loose bound.** The Cowling polytrope's `|Δρ_c/ρ_c| < 5%`
  against a measured −3.33% passed the covariant momentum source scaled by 0.8, 0.9 and 1.1
  (−4.55%, −3.93%, −2.68%). The drift is now held to its measured value within 0.1%, which
  catches 2% in the source; DD2's (−0.824%, a bound of 2% before) likewise; the magnetized
  star's `E·B`, `|E|/|B|`, drifts and exterior energy within 10% of their measured values,
  where bounds of two to four times them stood.
- **Two assertions said less than their names.** The interior's "outside is the evolution's"
  was `!=` on two vectors, true if one entry differed; it now counts the points outside equal
  to the solution (2103 of 56808). "Approaches the ideal answer at the rate 1/(σΔt)" asserted
  a ratio below 10; measured, the ratio runs 0.0107 … 0.995, bounded above but not below, so
  the name now claims "at least as fast" and the bound is 1.1.
- **"Known risks" gained** the tableau's offset, step 11's two misses (`ℋ` outside at 1.76,
  H2 about 10% off) with the suite's lack of any coupled convergence test, and the vertex
  metric's analytic outer ghosts beside TreeGH's evolved low walls, a candidate (not
  measured) for the `L = 96` rest-mass gain.

One finding did not hold: that finite σ is checked in an evolution only up to a constant
factor. The current sheet's distance to the erf profile of `η = 1/σ` (9.56e−4 of `B₀`,
asserted ≤ 2e−3) fixes σ itself. Not acted on: an evolution on a `Yₑ`-dependent EOS on
GitHub's CI (EntropyEOS's synthetic table, used pointwise only), a coupled convergence test,
and the design critiques — one global `ξ` for the gauge leak at refinement boundaries,
Dirichlet-only outer boundaries, no subcycling.

**2026-11-24, threads, devices and MPI together: a design.** Erik asked for the package to
run on threads, devices and MPI in any combination, and for the design first. Threads and
one device already worked; MPI was unused ("Not yet a production code"), and the coupled
script built its matter sets on the host only. An audit found the driver's numbers already
global (every one a `mesh_mapreduce`), no refusal that depends on a rank's data, and
`tov_boxes!`'s read of the replicated `forest.leaves` safe under MPI; what is missing is the
communicator keyword, the host diagnostics (per-rank sums today), output from one rank,
distributed checkpoints in place of `serialize`, the coupled run on a device, and tests.
`CODE.md`'s "Running distributed" was the design, **(proposed)**, after TreeHydro's and
TreeGH's, with one upstream request, AMR-13 (the communicator verbs public), proposed.

**2026-11-25, running distributed: built.** Erik implemented AMR-13 in TreeAMR 0.2.11
("AMR-13 has been implemented in the newest version of TreeAMR. with this, implement the
design as written"). Built as designed, with these changes and findings:

- **A collective call gated by the rank's blocks.** The first distributed run of a
  non-periodic case (the magnetized atmosphere tube at two ranks) failed in TreeAMR's
  exchange with `Invalid MPI_Request`: `MHDProblem`'s `haswalls`, which gates the reset's
  fill of `Φ̃`, was `any(any, low_walls)` over the rank's own blocks, so only the rank
  holding the low face filled. It is now `!all(forest.periodic)`, the same value serially,
  and `CODE.md` has the rule as a sharp edge. The audit of 2026-11-24 had missed it: it
  looked for refusals and host sums, not for a collective call behind a per-rank condition.
  The coupled script's fill key had the same shape (a skip of a collective fill decided
  from the rank's segment) and now agrees it over the ranks.
- **`evolve!`'s block counts** (`nblocks`, and each chunk's) are `nleaves`, the mesh's, so
  that they compare across rank counts; serially the same numbers.
- **The tests follow TreeGH's pattern** rather than the design's separate runs at 1, 2 and
  3 ranks: one `mpiexec -n 3` launch of two threads per rank runs every case over three
  ranks, two, one and none, and the checkpoint is written at three ranks and restarted at
  three, two, one and serially (the design said written at 2, restarted at 3). The "2 ranks
  of 2 threads" run is every group's, since every rank has two threads. CI runs it at three
  ranks in a job of its own (the design said a cell at 2), as TreeGH does.
- **`profile_1d`** gathers to every rank, not to rank 0 only (`allgatherv`); so does
  `gather_profile`.
- **A restart is bit for bit**, as the design left to measure: the step cache holds nothing
  across a step. Only `totals0`, a sum, differs at rounding when the checkpoint was written
  at another rank count.
- **Measured** on the laptop (M-series, 12 cores): the MPI workload, 63 lines per group and
  202 checks, all equal (bit for bit, sums to `10⁻¹²`), in 140 s; the serial checkpoint
  tests 16 of 16; `bin/tov_study.jl` (`N = 8`, two roots, three chunks) gave the same
  series byte for byte serially, at two ranks of two threads, and resumed at two ranks from
  a serial checkpoint; `test/device_tests.jl` under `mpiexec -n 2` with the CPU standing in,
  77 of 77 on each rank; the coupled workload (`coupled/mpi_workload.jl`, two ranks of two
  threads, 23 lines per group), 52 of 52, the study resumed from a two-rank checkpoint that
  holds TreeGH's set beside the matter's. The coupled workload's first run failed with a
  bug of the workload itself: each rank resumed from a path of its own (`mktempdir`), which
  TreeIOHDF5's collective load refuses on every rank, as it should.
- **On two H200s** (`jobs/device-mpi.toml`, study `device-mpi-20261125a` of the uncommitted
  tree, Symmetry job 611159, two ranks of four threads on cn111 or cn113 through HPC-X):
  `test/device_tests.jl` under MPI, 306 of 306 on each rank in 18 min 41 s, every run
  distributed over both devices against the same distributed over both hosts. The
  distributed host runs' counts are the serial ones (the magnetized star's resets 1905184
  and 1890680 at `Float64`, as in the serial device job). The site's MPI recipe loads the
  `nvhpc-hpcx-cuda12` module, whose `libcudart` and `libcusparse` CUDA.jl then finds on
  the library path and warns about; harmless here, and SimLaunch's site profile's to
  settle, not this package's. Not run: the coupled run on a real device, and anything on
  more than one node.

**The neutrinos' plan.** `PLAN.md` held steps 16–22 from the design (2026-11-25) until step
22 retired it; its ground rules, its brief for an implementation agent, its upstream table and
its steps, as the file last read (the steps' *Built* notes were added as each was built):

> **Ground rules, every step**
>
> - Read `CLAUDE.md`, then this file's ground rules and the step, then
>   `CODE.md`'s "Sharp edges" and "Neutrinos", then the other `CODE.md`
>   sections the step names.
> - **Work on a branch** `claude/step-N-<slug>` off `main`. Commit in
>   TreeAMR's style: implement, then measure, then record, with the measured
>   numbers in the commit body. **Do not merge and do not push**; report the
>   branch and its commits.
> - **Never edit a sibling checkout.** If an upstream item has not landed, do
>   everything that does not depend on it and report the step as blocked on
>   its ID. A need that is not listed goes in `CODE.md`'s "Requests still
>   waiting", in its format, and in the report. No workaround that the
>   request does not list.
> - **A run without neutrinos is today's, bit for bit.** Every step keeps
>   `neutrinos = nothing` the default and asserts that the existing suite's
>   results do not change; a step that cannot keep this stops and reports.
> - Generic in `T` and the backend from the first line; every callback and
>   model `isbits`; no float literals where `T` is in play. Physics in
>   `Float64`; `Float32` a smoke test.
> - **Tests are small** (`CLAUDE.md`, "Conventions", "Tests"); each new
>   testset goes in a tier, and a run several testsets read is made by
>   `computed_once`. Studies at production size are scripts in `bin/`, run as
>   SimLaunch specs in `jobs/`.
> - Before and after each step, the full suite three ways at the floor, and
>   the clean-checkout check (`CLAUDE.md`, "Commands").
> - **Spec-first.** Where the step shows `CODE.md` wrong or incomplete, fix
>   it to describe the current state and record in `HISTORY.md` what changed,
>   when and why. Decide each **(open)** the step owns. Never loosen an
>   assertion to get green; report the failure.
> - One step at a time; the next starts from a green suite on `main`.
>
> **Running a step as an agent**
>
> As in the first plan: one implementation agent per step, in its own
> worktree, at most one at a time. The agent does not ask questions mid-step:
> where it would have asked, it decides, marks the decision **(proposed)** in
> `CODE.md`, records in `HISTORY.md` that step N proposed it, and lists it in
> the report. The reviewer runs the suite at one and four threads, reads the
> `CODE.md` diff, walks the acceptance list against the report, and merges
> only then; a failed item goes back to the same agent.
>
> **The brief** (replace `N`):
>
>     You are implementing step N of PLAN.md in the Julia package at <path>.
>     Read CLAUDE.md, then PLAN.md's "Ground rules", "Upstream requirements"
>     and step N, then CODE.md's "Sharp edges", "Neutrinos" and the sections
>     step N names. Work on the branch claude/step-N-<slug> in this worktree;
>     commit in TreeAMR's style with measured numbers in the commit body; do
>     not merge, push, or touch TODO.md or any sibling checkout. Do all of
>     step N; if part of it is blocked, finish everything else and say
>     exactly what is blocked, by which ID. Never loosen an assertion to get
>     green. When you would ask a question, decide, mark it "(proposed)" in
>     CODE.md, record in HISTORY.md that step N proposed it, and list it in
>     the report. End with the report PLAN.md specifies.
>
> **The report**, in this order: the branch and its commits, one line each;
> the acceptance list, each item *done*, *measured* (with the number) or
> *blocked* (with the ID); the suite's summary lines at one and four threads,
> verbatim; every `CODE.md` change, quoted, with its `HISTORY.md` entry; the
> decisions taken, each (proposed); anything the next step should know.
>
> **Upstream requirements**
>
> One item, stated in full in `CODE.md`, "Requests still waiting":
>
> | ID | what | needed by | state |
> |---|---|---|---|
> | EOS-12 | the composition on the device | step 16, step 20 | landed, EntropyEOS 2.4.0 (registered; `[compat]` `"2.4"`) |
> | EOS-13 | the nucleons' own `μ_n`, `μ_p` in `Composition` | step 20 | withdrawn: the scattering blocking reads the free gas's degeneracy, from the density |
>
> Nothing upstream waits for any step: `RJS96Rates` reads only EOS-12's
> composition.
>
> **Step 16 — Rates and opacities, pointwise (rung 8a)**
>
> *Built* (2026-11-25, on `claude/step-16-neutrino-rates`): the Fermi integrals, both
> rate models, the effective rates, the table form refusing another table's
> composition (EOS-12, landed in EntropyEOS 2.4.0) and their tests; `HISTORY.md`,
> "The steps of the plan", has what changed from this brief. The DD2 values move
> to step 20; the mass `X_l` holds is EntropyEOS's measurement (34%). The
> scattering blocking was later changed to the free gas's, from the density, and
> EOS-13 withdrawn (`HISTORY.md`, "EntropyEOS").
>
> `CODE.md`: "Neutrinos" ("Leakage"), "Thermodynamics", "Precision and
> devices". Waits: EOS-12 for the DD2 reference values only.
>
> Changes:
> - `src/neutrinos/fermi.jl`: `F_k(η)`, `k = 0 … 5`; decide the fits, which
>   is the **(open)** this step owns, by their accuracy against quadrature
>   and their cost.
> - `src/neutrinos/rates.jl`: the `Composition` type (EntropyEOS's, once
>   EOS-12 lands; until then a local `isbits` stand-in with the same ten
>   fields and EOS-12's conventions, `μ_ν = μ_e − μ̂` and `μ̂` including `Q`,
>   marked with EOS-12), `RJS96Rates` and `GrayRates`, each returning per
>   species `R`, `Q`, `κ^α_a`, `κ^α_s`, `n^β`, `e^β`, `E^β` in code units; the
>   references in the docstrings.
> - `src/neutrinos/leakage.jl`: `R^eff`, `Q^eff` from the rates and `τ^α`.
> - Two decisions on EOS-12's side of the rates: confirm against RJS96's
>   appendix that the Pauli-blocking factors take `(μ̂ − Q)/T`, the one place
>   `Q` is subtracted; and decide whether `Y_np` takes `2Yₑ − 1`, as for free
>   nucleons, or `X_p − X_n`, where nuclei and α hold much of the matter —
>   the **(open)** of that name, decided by the rates' change on DD2 between
>   the two at `log ρ` 11–13 (and its limit at `η̂ → 0`, a branch).
> - `bin/neutrino_reference.jl`, writing `test/data/` reference values;
>   `test/neutrino_rates_tests.jl`; the EOS-12 probe.
>
> Accept:
> - The Fermi integrals within the chosen fits' stated accuracy of
>   quadrature over `η ∈ [−50, 150]`, the error asserted as a number.
> - The rates against the reference values to a stated tolerance; the two
>   limits of `R^eff` (`τ → 0`, `τ → ∞`) and the branch at `R = 0`.
> - Allocation-free in a CPU kernel at `Float64` and `Float32`, and under
>   `--check-bounds=yes`.
> - The mass `X_l` holds where the rates ignore it, stated as a number on
>   DD2.
> - With EOS-12 landed: the DD2 values through `composition`, and
>   `M0Leakage` refusing a composition that does not `match` its EOS; else
>   that half reported as blocked on EOS-12.
>
> **Step 17 — The optical depth (rung 8b)**
>
> *Built* (2026-11-25, on `claude/step-17-optical-depth`): `OpticalDepth` and its tests;
> `HISTORY.md`, "The steps of the plan", has what changed from this brief — after a
> regrid τ is transferred and not reconverged, and `Nτ` has one ghost layer.
>
> `CODE.md`: "Neutrinos" ("The optical depth", "Field sets and interface"),
> "Field sets", "Refinement". Waits: none.
>
> Changes:
> - The `Nτ` set; `src/neutrinos/optical_depth.jl`: `κ` into `Nτ`, the sweep
>   over `3^D − 1` neighbours, the outer faces' `τ = κ = 0`, the sweeps to
>   convergence at the initial data and after a regrid, `τ`'s transfer at
>   `regrid!`.
> - `test/optical_depth_tests.jl`.
>
> Accept:
> - A uniform-`κ` sphere (`GrayRates`) against `κ (R − r)`: the overestimate
>   along the diagonals measured and asserted, and the face-neighbour
>   stencil's `√D` shown for contrast in the test.
> - The sweeps to convergence equal to the cells across, to within a stated
>   margin; one sweep per step following a sphere that moves at `v = 0.1`.
> - `τ` across a coarse-fine face and through a regrid within a stated
>   tolerance of the uniform mesh's.
>
> **Step 18 — M0 transport, without feedback (rungs 8c, 8d)**
>
> *Built* (2026-11-25, on `claude/step-18-m0-transport`): M0 on the forest and its tests;
> `HISTORY.md`, "The steps of the plan", has what changed from this brief — periodic forests
> refused, the luminosity tally moved to step 20, 8d on the Cowling star.
>
> `CODE.md`: "Neutrinos" ("M0", "In the time integrator", "Field sets and
> interface"), "Reconstruction", "Riemann solver", "The partition",
> "Conservation at coarse-fine faces", "Boundaries". Waits: none.
>
> Changes:
> - The `Nν` and `Fν_d` sets; `M0Leakage(rates; center, r_core, feedback)`
>   and `MHDProblem`'s `neutrinos` keyword; `src/neutrinos/m0.jl`: `k^α`, `χ`,
>   `r_core`, minmod reconstruction, the upwind flux, emission, the
>   closed-form implicit absorption at the start of each implicit stage, the
>   outer faces, the luminosity and number flux into `X`.
> - Decide `N_min`, the **(open)** this step shares with step 19.
> - `test/m0_tests.jl`; a `bin/` study for the finer resolutions.
>
> Accept:
> - The uniform sphere's steady state against `(r² n)′ + κ r² n = η r²`,
>   converging at 1.8 or better away from the surface; the front at `r = t`.
> - The spread across rays measured on a beam (a narrow emitting region off
>   the centre), stated as a number.
> - 8d: on Schwarzschild (Kerr-Schild, `a = 0`), `𝓔/N` constant along rays
>   to a stated tolerance, and the mean energy at infinity `χ` times the
>   emitted one.
> - `N`, `𝓔 ≥ 0` everywhere; `Σ N` and `Σ 𝓔` conserved to round-off net of
>   emission, absorption and the outer faces, across coarse-fine faces and a
>   regrid.
> - A run with `neutrinos = nothing` is the existing suite's, bit for bit.
>
> **Step 19 — Coupling to the matter (rungs 8e, 8f)**
>
> *Built* (2026-11-25, on `claude/step-19-neutrino-coupling`): the feedback and its tests;
> `HISTORY.md`, "The steps of the plan", has what changed from this brief — 8f against the
> coupled problem's closed form in a uniform medium, since M0 refuses a periodic box.
>
> `CODE.md`: "Neutrinos" ("Coupling to the matter", "In the time
> integrator"), "Sources", "The implicit stage solve", "Floors, the
> atmosphere and the magnetosphere". Waits: none.
>
> Changes:
> - The matter's sources: emission explicit, in the source kernel, skipped
>   in atmosphere cells; the matter's share of the absorption in the implicit
>   stage, from the solved `N`, `𝓔`, before Ohm's solve; `R^eff Δt/n_e` per
>   chunk into `X`.
> - `test/neutrino_coupling_tests.jl`.
>
> Accept:
> - 8e: `√γ D Yₑ + N_{ν_e} − N_{ν̄_e}`, and in flat space the matter's energy
>   plus `Σ 𝓔`, to round-off net of the outer faces and the reset, across
>   coarse-fine faces and a regrid, in 2D and 3D.
> - 8f: a uniform hot periodic box (`GrayRates`), its `Yₑ`, `T`, `N` and `𝓔`
>   against the ODE integrated to tolerance, through the approach to
>   `R^eff = κ^eff n`, at the order the frozen coefficients allow (measured
>   and stated).
> - The stage solve's outcome counts unchanged on the existing cases.
>
> **Step 20 — The star with neutrinos (rung 8g)**
>
> `CODE.md`: "Neutrinos" (all of it, "Field sets and interface" for the
> composition and the checkpoint), "Thermodynamics", "Validation ladder" 7
> and 8g, "The per-phase table", "Devices". Waits: nothing upstream.
>
> Decided with Erik (2026-11-26): the composition travels with `M0Leakage`;
> `T` from the warm start; the hot star a hot barotrope in hydrostatic
> equilibrium; the luminosity through a spherical shell inside the domain, the
> outer faces' outflow only the computational check; checkpoints within this
> step, before the long studies; MPI a step of its own (21).
>
> *Built* (2026-11-26, on `claude/step-20-neutrino-star`): 20a, 20b and 20c, and 20d's
> scripts and specs (`bin/neutrino_star.jl`, `bin/benchmark.jl neutrinos=true`,
> `coupled/tov_coupled_study.jl s= neutrinos=`, `test/device_tests.jl`'s hot star with
> neutrinos, `jobs/neutrino-star*.toml`, `jobs/benchmark-neutrinos.toml`); the Symmetry runs
> are in `CODE.md`, rung 8g. Not accepted yet: the cold star heats on the mesh, and the
> matter scheme heats it alone, mostly in its outer layers (2026-11-27, without neutrinos at
> three `h` and three reconstructions), so its neutrinos and the hot star's luminosities
> are that heating's; what rung 8g claims of them is Erik's call (`CODE.md`, "Open
> questions"), as is bounding M0's mean energy. The NaN the reset met in the cold run at
> `h = 0.375` was M0's absorption at the ν_e front, `Inf·0`, fixed. Found on the way: the optical depth's sweep had allocated at
> every neighbour since step 17 (53 times faster now), and with neutrinos `P` carries state
> between steps (`CODE.md`, "Sharp edges").
>
> **20a, the composition in the kernels.**
> - `M0Leakage(rates; composition, …)`, refused as `CODE.md` says;
>   `TabulatedRates` into the kernels; `RJS96Rates` gains the units' density.
> - `cell_rates` and the optical depth's opacities from `P`'s `ρ★`,
>   `exp10(u_solved)` and `Yₑ`, zero by a branch where `ρ★ ≤ 0` or the warm
>   start is not finite.
> - Accept: on the synthetic table, a cell's rates in the kernel equal
>   `neutrino_rates` at its state bit for bit; the refusals; the kernels
>   allocation-free and inferred at `Float32` and `Float64`.
>
> **20b, checkpoints with neutrinos.**
> - `save_run` writes `Nν`'s segment and `Nτ`; `restore_run!` reads them;
>   the recipe holds the `M0Leakage`. `evolve!` refuses neutrinos only with
>   `comm`.
> - Accept: a run with neutrinos (`GrayRates`, a static mesh, and one regrid
>   of an adaptive one) restarted from its checkpoint is the run that never
>   stopped, bit for bit; a restart with another `M0Leakage` is refused.
>
> **20c, the stars.**
> - `hot_barotrope(slice, eos; s, ρ_surface)` beside `cold_barotrope`;
>   `tabulated_tov_case(…; s)` for the hot star (cold without `s`).
> - `neutrino_luminosity(p, u, t; r_L, width)`.
> - In the suite, DD2-gated, on the `h = 1` star to `t` of a few M: lepton
>   number (matter plus neutrinos) conserved net of the outflow to round-off;
>   the cold star's neutrino totals below a measured bound; the hot star's
>   emission, its central temperature and the sign of its `dYₑ/dt` as
>   measured numbers. The shell's luminosity of a uniform emitting medium
>   against its closed form (`GrayRates`, no table).
> - Accept: the testsets as stated, each in its tier.
>
> **20d, the studies.**
> - `bin/neutrino_star.jl` (`key=value`: `star=cold|hot`, `s`, `h`,
>   `t_end`, `r_L`, `width`, `checkpoint`), its `jobs/` specs: the cold star
>   to 1000 M; the hot star at three `h` for the convergence of `L` and the
>   mean energies; the step's cost measured first, which decides which runs
>   checkpoint.
> - The same star coupled to TreeGH in `coupled/`.
> - A neutrino row in `bin/benchmark.jl`; the hot star on an H200 against the
>   CPU (`jobs/`).
> - Accept: the cold star's luminosity below the bound found; the hot star's
>   rates stated; the device within a stated number of ulp of the CPU.
>
> **Step 21 — Neutrinos on MPI ranks**
>
> `CODE.md`: "Running distributed", "Neutrinos". Waits: step 20.
>
> *Built* (2026-11-29, on `claude/step-21-neutrino-mpi`): nothing of the neutrinos needed
> code of its own across ranks — their fills, flux correction and regrid are TreeAMR's, and
> the optical depth's convergence, the totals, the luminosity and the tally were
> `mesh_mapreduce`s already — so the step is `evolve!`'s refusal removed and the claim
> tested: `test/mpi_workload.jl`'s hot ball with neutrinos, static and adaptive, and the
> adaptive run restarted from a three-rank checkpoint at three, two and one ranks and
> serially (`CODE.md`, "Distributed tests"); `bin/neutrino_star.jl` takes `mpi=true`. The
> full suite three ways and the clean-checkout check are not yet run on Symmetry.
>
> The neutrinos' fills, reductions (the optical depth's convergence, the
> totals, the luminosity) and regrid across ranks, and `evolve!`'s refusal
> of `comm` with neutrinos removed. Accept: the MPI comparison
> (`test/mpi_tests.jl`) extended to a run with neutrinos, bit for bit against
> one rank; a checkpoint written at one rank count restarted at another.
> The neutrino scheme is not finished until this step is.
>
> **Step 22 — Review pass**
>
> `CODE.md`: all of it. Waits: none.
>
> Changes: the neutrino sections reread against the code, each (proposed)
> of steps 16–21 decided with Erik, `CODE.md`'s status paragraph updated,
> this plan moved into `HISTORY.md` and deleted.
>
> Accept: rung 8 marked *(Done.)*; the full suite three ways and the
> clean-checkout check green.

**2026-11-25, step 16 — Rates and opacities, pointwise (rung 8a).** The neutrinos' plan
(`PLAN.md`, steps 16–21), on `claude/step-16-neutrino-rates`, cut from the design commits
rather than `main`, which does not have them yet. Built: `src/neutrinos/fermi.jl`,
`rates.jl`, `leakage.jl` and `test/neutrino_rates_tests.jl` (11 305 tests, 10.4 s on the
M3 Pro); the EOS-12 probe. Blocked on EOS-12 at first: the DD2 values through
`composition`, the mass `X_l` holds, and the mismatch refusal; after EOS-12 landed the
same day, the refusal is built (`RJS96Rates(T, units, table, cv)`) and the mass is
EntropyEOS's measurement, and only the DD2 values wait, for EOS-13.
- **The formulas are RJS96 Paper I's own** (A&A 311, 532; arXiv:astro-ph/9509006,
  Appendices A and B), read from its PDF. The restatements first consulted differ from it:
  Galeazzi et al. (2013) label the nucleon blocking factors inconsistently, print
  `−η_ν` inside the blocking exponentials, `F₃/F₄` for the pairs' mean energy and
  `(1 − Z/A)` unsquared, and use `1/4` for nucleon scattering; Rosswog & Liebendörfer
  (2003) also use `1/4`, `σ₀ = 1.76e−44` and `g_A = 1.25`. Paper I has
  `C_{s,n} = (1 + 5g_A²)/24`, `C_{s,p} = (4(C_V − 1)² + 5g_A²)/24`, transport cross
  sections, and neglects scattering on nuclei. arXiv:astro-ph/9606181, at first taken for
  it, is Paper II.
- **Bremsstrahlung and coherent scattering from BRT06**, which RJS96 lacks: Eq. 142 with
  `ζ = 1/2`; the number from their spectrum, Eq. 145, mean energy `(2.4/1.1) T` per
  neutrino, half the 4.364 T they quote per pair (the spectrum integrates to 0.504 of the
  pair's energy, so it is per neutrino). Scattering on nuclei as a transport cross section
  (⅔ of BRT06's total), for consistency with RJS96's nucleons (proposed).
- **The Fermi integrals exactly, not by fits** (the "(open)" of their fits): the CRVZ
  acceleration of the alternating series below zero and the reflection formula above, the
  weights computed in `BigFloat` when the method compiles. With the weights recomputed by
  the recurrence in every call, 117 ns a call; precomputed, 9 ns; the rates at one state,
  2.4 μs and 0.35 μs.
- **`X_p − X_n` for RJS96's `2Yₑ − 1`** in the nucleons' blocking (the "(open)" of
  `Y_np`): with nuclei present `2Yₑ − 1` divided by the table's `exp(η_p − η_n) − 1` does
  not tend to `X_n`, and can be negative or exceed it.
- **Measured**: the Fermi integrals within 2.1 ulp (`Float64`) and 3.1 ulp (`Float32`) of
  128-bit quadrature on `η ∈ [−60, 120]`; detailed balance of ν_e capture against
  absorption, non-degenerate, `e^{Q/T}` to 4e−11; the pair emission 0.9953 of BRT06's
  Eq. 121 at `η_e = 0`, `T = 10 MeV`; `Float32` within 13 `eps · (1 + |η|)` of `Float64`.
- **Two failures found and fixed by the tests**: `F₄/F₂` was 0/0 where both integrals
  underflow (`η_ν = −3200`), now `fermi_ratio`, with `Eβ` carried in `SpeciesRates`; and
  `exp(−x) Y_np` was `Inf·0` at `x = −213` in `Float32`, now `(X_n − X_p)/expm1(x)`.
- **Changed from the plan**: the reference values are RJS96's and BRT06's formulas written
  out in cgs inside the test, not a `bin/` script and `test/data/` file — they check the
  folding of constants and units into the prefactors without a data file to regenerate.
  `RJS96Rates` holds only constants and takes the composition as an argument; the view
  goes with `M0Leakage` (proposed). The rates turned out to need the nucleons' own
  `μ_n`, `μ_p` and the table's baryon mass, which EOS-12 does not carry: an addendum
  (`CODE.md`, "Requests still waiting"), not yet sent.

**2026-11-25, step 17 — The optical depth (rung 8b).** On `claude/step-17-optical-depth`,
cut from step 16's branch. Built: `src/neutrinos/optical_depth.jl` (`OpticalDepth`, the
`Nτ` set and its work set, `opacities!`, `sweep!`, `converge!`, `depth_regrid_pairs`,
`rebuild`) and `test/optical_depth_tests.jl` (35 tests, 43 s on the M3 Pro).
- **The design's regrid rule was wrong.** It said the sweeps repeat to convergence after
  each regrid and take "a few", since τ is transferred. Measured: reconverging after a regrid
  took 19 sweeps against 20 from zero. A Bellman–Ford fixed point is reached only once the
  boundary's information has crossed the whole path, whatever the start. The transferred τ
  is within 1.29 `κ h_fine` of the converged one, the coarse mesh's own resolution, so after
  a regrid the sweeps go on one per step from it; `converge!` runs only at the initial data.
- **`Nτ` has one ghost layer**, not the three of the design's table: the sweep reads one,
  and three would triple the fill of twelve variables (proposed).
- **Measured**: bit for bit a plain Bellman–Ford's fixed point, in as many sweeps (64² in 24,
  32³ in 12); oblique planes on 32³ at depths `4h … 0.35`, `τ/κd` 1.000, 0.916, 0.972, 0.990,
  0.976 for the normals (1,0,0), (1,1,0), (1,1,1), (2,1,0), (3,2,1), against 1.000, 1.313,
  1.732, 1.171, 1.372 with face neighbours alone; a uniform sphere within −0.65 … +0.30 `κh`
  (64²) and −0.76 … +0.07 `κh` (32³) of `κ (R − r)`; one sweep per step 0.69 `κh` behind a
  sphere of 13 cells' radius moving at `v = 0.1` for 150 steps; across a coarse-fine face
  within `κ h_fine` (exactly one fine step of the staircase) of the uniform fine mesh.
- **Also decided**: Jacobi sweeps, so that a sweep is the same at any thread count; a fully
  periodic forest refused; faces declared reflecting or outflow filled by the schedule, so
  neutrinos escape only through the hook's faces.

**2026-11-25, step 18 — M0 transport, without feedback (rungs 8c, 8d).** On
`claude/step-18-m0-transport`, cut from step 17's branch. Built: `src/neutrinos/m0.jl` (the
closure, the upwind flux, the closed-form absorption, `M0Leakage`, `NuEscape`, the kernels and
the scheme's hooks, `initial_depth!`, `neutrino_totals`); `Nν` as the state vector's segment 6,
held with its fluxes and the optical depth by `MHDProblem` and handed back by `rebuild`;
`evolve!`'s `neutrinos` keyword; `test/m0_tests.jl` (26 tests); `bin/m0_ball.jl` and
`jobs/m0-ball.toml`.
- **A periodic forest is refused.** On a periodic box `Σ N` drifted by `10⁻⁶` in six steps
  although every right-hand side summed to `10⁻¹⁸` at the start and every face shared by two
  blocks matched: the blocks either side of a periodic face see it at `x = ±L`, where the
  radial direction points opposite ways, so they carry it at different velocities.
- **The first background was not static**: `p = 1` against `ρ = 10⁻⁶` outside the ball (an
  ultra-relativistic atmosphere) moved at `v ≈ 0.5`, and a 1000:1 ramp at `p = 10⁻⁴` still at
  `0.09` — the scheme reconstructs entropy and density apart, so a steep ramp at uniform
  pressure has non-uniform face pressures. 𝓔/N then read 1.4 E, correctly, since χ ≠ 1 for
  moving gas. The tests use a 4:1 ramp, `|v| < 3·10⁻⁵`.
- **The first conservation test was wrong**: the upwind scheme's numerical diffusion carries
  a pulse's tail to the outer faces of a 16³ box within 15 steps, so the totals fell by
  `10⁻⁵`. The test now checks the spatial operator — `Σ du` plus the outer-face outflow, zero
  to `5·10⁻¹⁷` — and the regrid's transfer separately.
- **The face velocities.** First built from the two cells' fluid `uⁱ`, not the design's
  reconstructed `uⁱ`; Erik asked what argued for that, and the answer was only that the
  kernel then reconstructs three variables fewer and that at rest the two agree. He decided
  to reconstruct `uⁱ` by minmod and to add a test with the fluid moving (2026-11-25). A
  ball carried by a smooth jet (2D, `v = 0.3 exp(−y²/0.09)`, uniform pressure, so each layer
  advects exactly) measured both: inside `r ≤ 0.5`, behind the light front, `N`'s
  self-convergence from 32² to 128² was 1.90, 1.96, 2.00 with the cells' values and 2.07,
  2.07, 2.09 reconstructed, the 64²→128² differences 2.73, 3.93, 4.48 against 2.22, 3.42,
  4.02 `·10⁻⁴`. Including the front, a moving kink, both fell to about 1.6, which first
  looked like the face velocities' doing; the matter's density converged at 2.6 there. On
  the jet's axis `𝓔/N` is the Doppler factor times `E` to 0.70% and 0.81% (64²), unchanged
  by the reconstruction, since one velocity carries both `N` and `𝓔`.
- **The steady-state test moved from the ball to a uniform medium.** The 64³ run on Symmetry
  (job 611506, the ball at `t = 0.7`) gave rates of 1.97, 1.75, 1.65 from 32³, against
  2.21–2.25 from 16³; at `t = 1.2` the 16³ errors were larger, not equal (2.1e−3 against
  1.3e−3): the matter scheme smears the ball profile's kinks at rest, and the M0 error was
  measured against the initial density. In a uniform medium the gas stays at rest to
  `10⁻¹⁹`, the errors at `t = 0.7` and `1.2` agree to three digits, and the radial solution
  is closed-form; the 16³ errors fell from 1.6–1.9% to 0.35–0.48%, and the rates to 32³ are
  1.71, 2.08, 2.25 (κ = 4, 1, 0). The ball remains for the bit-for-bit check, where its gas
  moves.
- **MC, not minmod.** On 64³ (Symmetry job 611526's study) the uniform medium converged at
  1.78, 1.83, 2.01 from 32³ (κ = 4, 1, 0). Not the integrator: ARS(4,4,3) gave SSP3(4,3,3)'s
  errors to four digits, `κΔt ≈ 0.01` being far from stiff. Not the centre: inside `r < 0.2`
  the rates were 2.2–2.3; the shortfall was in `0.2 ≤ r ≤ 0.6`, 1.70, 1.74, 1.96. Every
  grid line through the radial field crosses a smooth extremum of `N`, which minmod clips by
  a factor of two; with MC for `N` and `𝓔` the outer band converged at 2.16, 2.22, 2.24 and
  its 64³ errors halved (4.8, 7.3, 9.0 against 2.2, 4.0, 5.1 `·10⁻⁵`). The design said
  minmod; Erik decided MC, for `N`, `𝓔` and `uⁱ` alike (2026-11-25). With it the 16³ errors
  are 0.28–0.32% (minmod 0.35–0.48%), the rates to 32³ 1.99, 2.18, 2.25, the jet's
  2.13–2.20, the front 0.31%; along a diagonal the error fell from 2.1% to 0.55%, along an
  axis it is 2.7% (minmod 2.3%), the limiter's at the extremum across the axis.
- **Decided**: `N_min` zero, a branch on `N, 𝓔 > 0` (the "(open)"). **Proposed**:
  `optical_depth = false` for the transport's tests, so that the emission does not depend on the swept τ's staircase
  error. **Decided by Erik** (2026-11-25, "agreed"): the outer-face luminosity tally moved to
  step 20, with `neutrino_totals` meanwhile; rung 8d on the Cowling star rather than
  Kerr-Schild, whose matter would fall.
- **Measured** (with MC): see `CODE.md`, "Neutrinos", "M0" — 0.28–0.32% on 16³, rates
  1.99–2.25 to 32³; the front to 0.31%; axis 2.7%, diagonal 0.55%; conservation
  `6·10⁻¹⁷`, regrid `8·10⁻¹⁶`; the Cowling star's `𝓔/N` within 1.9% of `⟨αE⟩ = 0.776`; the closure null and normalized to
  rounding, `χ = √(1 − 2M/r)` for a static fluid on Kerr-Schild at `r = 6M`.

**2026-11-25, step 19 — Coupling to the matter (rungs 8e, 8f).** On
`claude/step-19-neutrino-coupling`, cut from step 18's commit. Built: the matter's share of the
emission in `m0_rhs_kernel!` and of the absorption in `m0_absorb_kernel!`, both off in
atmosphere cells by a branch; Ohm's stage solve on a shifted copy of u★'s matter
(`M0State.shifted`); `X_NU_RATE` (`NX` 35) and `neutrino_tally`; `feedback = true` allowed;
`initial_depth!` always prepares `P`; `test/neutrino_coupling_tests.jl` (16 tests).
- **A NaN found by the reset's flags.** The first coupled run repaired 285 374 cells in 20
  steps (flags ATMOSPHERE and NONFINITE), and a regrid afterwards moved the lepton number by
  `10⁻¹²`. SSP3(4,3,3)'s first stage is implicit, so the run's first stage solve came
  before any right-hand side had filled `P`, still the allocation's zeros: the closure divides
  by `α = 0`, and the matter's deposit multiplied `κ = 0` by it. Without feedback the
  absorption is skipped where `κ = 0`, which is why step 18 never met it. Fixed by branching
  the deposits (the "masks branch, never multiply" rule) and by `initial_depth!` preparing
  `P`; the tests now assert no cell was repaired, and the regrid moves the lepton number by
  `2·10⁻¹⁶`.
- **8f without a periodic box.** M0 refuses periodic forests (step 18), so the brief's one-zone
  box cannot run; the coupled problem in a uniform medium has a closed form instead, checked
  at every cell. Its first version at `p = 10⁻²` missed Δτ by 3.8% on 16³ and 3.9% on 32³:
  the absorbed neutrinos' push moves the gas, and the enthalpy flux `(τ + p) v` changes τ by
  about `τ + p` of the deposit, which the closed form leaves out; at `p = 10⁻⁴` Δτ is within
  0.25% and converges at 2.38.
- **Δ√γ D Yₑ converges at 1.37**, against 2.04–2.13 for `N` and 2.38 for Δτ; identical at a
  quarter of the step, so spatial, and the matter scheme's: its MC clips the extremum the
  deposited Yₑ has at the centre (rung 7: 1.69–1.86 for a smooth advected Yₑ).
- **Measured** (`CODE.md`, "Neutrinos", "Coupling to the matter"): the right-hand side's
  lepton and energy balances to `3·10⁻¹⁶` of the cancelling magnitudes, an implicit stage
  `< 10⁻¹⁷` of the state, a regrid `2·10⁻¹⁶`; the coupled exchange on 16³ within 0.5–0.8%
  (`N`), 0.85% (Δ√γ D Yₑ), 0.25% (Δ√γ τ); the emission's largest `|d ln(√γ D Yₑ)/dt|` 0.061.
- **The conservation tests' scales**: first normalized by the neutrinos' terms alone, the
  balances read `10⁻¹¹` — the matter's τ, `10⁻²` against deposits of `10⁻⁶`, rounds at
  `ε·τ`; normalized by every magnitude that cancels they read `10⁻¹⁶`.

**2026-11-25, the neutrinos merged with "Running distributed".** PR 18 (steps 16–19)
conflicted with `main` after PR 16: `CODE.md`'s known risks and `HISTORY.md`'s entries were
additions on both sides, kept both; `evolve!` had gained `comm`, `checkpoint`, `restart` and
a restart path. `evolve!` now takes both sets of keywords, builds the problem with
`neutrinos`, converges the initial optical depth on the fresh path, and refuses neutrinos
with a checkpoint, a restart or `comm`: the optical depth is outside the state vector, so a
checkpoint would not hold it, and nothing of the neutrinos' had run across ranks
(`PLAN.md`, "Neutrinos with checkpoints and MPI ranks").

**2026-11-26, step 20 — The star with neutrinos (rung 8g).** On
`claude/step-20-neutrino-star`, cut from PR 18's branch after it was merged with `main`.
Erik decided the step's six choices, two of them changed from the draft: the luminosity is
measured through a spherical shell inside the domain, since the outer boundary is not a
physical one (the outer faces' outflow only the computational check), and checkpoints with
neutrinos come within the step, before any run of more than a few hours, while MPI ranks
are a step of their own (21) without which the scheme is not finished; the review pass
became step 22. The other four as drafted: the composition travels with `M0Leakage`; `T`
from the warm start; the hot star a hot barotrope in hydrostatic equilibrium rather than a
perturbed cold star; the suite's runs short at `h = 1`, the long ones `bin/` studies.
- **20a.** `M0Leakage(rates; composition)`, `TabulatedRates` into the kernels,
  `RJS96Rates` with the units' density; on the synthetic table the opacity kernel's κ
  equals the pointwise rates at all 254 filled cells bit for bit.
- **20b, and `P` between steps.** The first neutrino restart differed from the run that
  never stopped by 1e−12: a step's first implicit stage absorbs with the cell's latest
  recovery in `P`, which the uninterrupted run carried over from its previous step and
  the restart had not. The adaptive restart already agreed, since its regrid prepares `P`
  from the state at every chunk boundary; so now does `evolve!` (`resume_neutrinos!`), and
  both restarts are exact. The same makes a monitor that refreshes `P` change a run with
  neutrinos, which `evolve!`'s docstring had said could not happen (now a sharp edge).
- **20c.** The hot barotrope at `s = 1` on DD2: 26.3 MeV at the centre, 1.51 M☉ at the
  cold star's central density (cold 1.404); `s = 0.5` 12.7 MeV, 1.431 M☉; `s = 2` leaves
  the table's entropy window above the star's densities. The hot star's matter, with the
  cold slice's `Yₑ`, emits more ν̄_e than ν_e, so its `Yₑ` rises: `PLAN.md`'s
  "deleptonization" had the sign wrong for this star.
- **The cold star is not cold on the mesh.** The slice is at 0.01 MeV, but the recovered
  cell averages of the initial data are 4.4 MeV at the centre and 6.4 MeV where the density
  falls, at `h = 1`: the Gauss quadrature's averages of the conserved variables are exact
  to its order, and a small error in the energy of degenerate matter is a large
  temperature. At `t = 2M` its neutrinos hold 40% of the hot star's energy; its emission is
  the discretization's, and rung 8g's bound becomes its fall with `h`.
- **The optical depth's sweep allocated at every neighbour since step 17.** The kernel
  reassigned `best` in its neighbour loop and captured it in an `ntuple` closure, which
  Julia boxed: 7.7 µs a cell at four threads on the laptop, twice a right-hand side and a
  third of a step with neutrinos. With the update a function of its own (`relax_through`)
  it is 145 ns, the arithmetic unchanged. With it a step with neutrinos costs 1.26 times
  one without (laptop, DD2 at `h = 1`).
- **The Symmetry runs** (2026-11-27, at 8697f7b; study `full-suite-8697f7b07b08`, jobs
  614157–614167; the numbers in `CODE.md`, rung 8g, and "The tabulated star's cost"). The
  studies took less than estimated: `h = 0.375` to 100 M 40 min (1.37 s a step at 64
  threads), the cold star to 1000 M at `h = 0.5` 2.5 h (0.69 s a step), the coupled run
  29 min against 4 h. What they found: the cold star heats on the mesh, its central
  temperature first order in `h` at the start (3.3, 2.2, 1.7 MeV) and rising with time
  (2.2 → 10.5 MeV in 1000 M at `h = 0.5`), its neutrinos as bright as the hot star's, so
  rung 8g's cold-star bound was not stated and the question opened; lepton number's
  change net of the reset is the neutrinos' outflow, to 1–4% against the shell's lagged
  flux; the reset's injected `D Yₑ` was NaN in the cold run at `h = 0.375`; the H200 runs
  the hot star with neutrinos as the host does (470 of 470); a step with neutrinos costs
  1.18 times one without at 64 threads on M1. Erik had the results recorded before the
  heating is investigated.
- **What heats the cold star** (2026-11-27; `bin/neutrino_star.jl` gained `neutrinos=false`,
  radial `profile`s and `nanprobe`; `jobs/neutrino-star-heating.toml`, studies
  `cold-star-heating` and `cold-star-nan`, jobs 615769–615785 and 615802). The matter
  scheme alone: without neutrinos the central temperature follows the same curve (3.31 →
  7.06 → 7.22 MeV at 0, 50, 100 M at `h = 0.75`, against 7.17 with them; 6.90 against
  6.91 at 200 M at `h = 0.5`). The profiles put most of the heat in the outer layers, with
  MC, PPM and WENO-Z alike, and the centre's in MC's clipping, which WENO-Z does not do;
  the numbers are in `CODE.md`, rung 8g. In the middle layers MC even lowered the entropy
  (`s` 0.09 → 0.03 at `r = 3.75`, `h = 0.5`), numerical as the heating is. WENO-Z's
  lepton number net of the reset, −1.2·10⁻⁶, looked like a conservation error and was its
  surface wind leaving through the box's faces.
- **The literature** (a survey, its citations not all checked against the papers):
  surface heating of isolated stars is generic. Galeazzi, Kastaun, Rezzolla & Font 2013
  (PRD 88, 064009, Sec. VI A) saw spurious standing shocks heat a cold LS220 star's
  surface (PPM, HLLE, Cowling) and its leakage luminosity, and evolve cold stars without
  leakage; Gittins et al. 2025 (PRD 111, 023049) report 1–4 MeV in isolated DD2 stars in
  WhiskyTHC, more for a moving star, with no remedy yet; Radice et al. 2022 (MNRAS 512,
  1499) surfaces above 10 MeV in the inspiral and an artificially large luminosity before
  merger, less at higher resolution; Kiuchi et al. 2022 (PRD 106, 124041) blame HLLE's
  smearing of the surface and use HLLC; entropy-limited fluxes (Guercilena, Radice &
  Rezzolla 2017; Doulis et al. 2022) and well-balanced schemes (Gaburro, Castro & Dumbser
  2021) are the remedies in print. WhiskyTHC's M0 is switched on only near merger, and
  evolves the mean energy rather than `𝓔` (Radice et al. 2016, App. A; 2018, Eq. 9).
- **The NaN in the reset's tally** was M0's. `nanprobe` found it at `t = 0.57`, in 24
  cells at the surface on the axes, `√γ τ` and `√γ D Yₑ` not finite and `√γ D` finite,
  and the laptop reproduced it step for step: at the ν_e front MC limits `N` and `𝓔`
  apart, one cell received `𝓔 = 1.1e−15` and no `N` beyond its own emission
  (`7.5e−182`), `κ^eff ∝ E²` overflowed, and `κ N` was `Inf·0`. The matter's share is
  now the absorbed amounts `a N★`, `a 𝓔★`, the same numbers and finite for every `κ`
  (`CODE.md`, "In the time integrator"), and the reproduction's tally stays finite, as
  does the whole run repeated on Symmetry (study `cold-star-nan-fixed`, job 615848, 100 M,
  no `nanprobe` report; its luminosities at 100 M within 0.3–1% of job 614162's). Erik
  chose the fix and left bounding `E` open. The rates themselves were finite at every
  state tried, 24 057 of them, off the table included.


**2026-11-27, `main`'s TreeAMR 0.3 merged into the neutrinos.** Erik merged PR 21 (step
20) into PR 18's branch, and `main` had moved to TreeAMR 0.3's closed blocks (PR 22). The
textual conflicts were `MHDProblem`'s parameters and constructor only: `main` dropped
`lowwall` and `haswalls`, the neutrinos had added `neutrinos`; both kept. M0's fluxes then
followed the matter's: `UnifySchedule` and `unify!` at coarse-fine faces in place of
`InterfaceSchedule` and `restrict_interfaces!`, the flux launch without `closed = true`; its
kernels' positions take the block corners through `point_x` unchanged. The package resolved
EntropyEOS 2.6.0 under `[compat]` "2.5" (a seed table for cold temperature solves, unused
here: our views are built without it). The coupled suite became a spec of its own
(`jobs/coupled-suite.toml`), run on Symmetry for the first time. `main`'s diagnostic
scripts `bin/front_investigation.jl`, `bin/recovery_cost.jl` and `bin/recovery_cost_hooks.jl`
still use the removed API (`haswalls`, `walls_to_state!`, `restrict_interfaces!`,
`closed = true`, `lowwall`); they were left as `main` has them.

**2026-11-29, step 21: the neutrinos on MPI ranks.** Erik asked for step 21 after TreeAMR
0.3. Mapping the neutrino code found nothing rank-dependent: `Nν`'s and `Nτ`'s fills, `Fν`'s
`unify!` and the regrid of their sets are TreeAMR's; the optical depth's convergence
measure, `neutrino_totals`, `neutrino_luminosity` and `neutrino_tally` were
`mesh_mapreduce`s from the start (steps 17–20), so every rank takes the same number of
sweeps; and the checkpoint's `Nν` and `Nτ` go through TreeIOHDF5 like the matter's sets.
So the step removed `evolve!`'s refusal of `comm` with neutrinos (and the testset that
asserted it, replaced by the same run over a one-rank communicator, bit for bit) and
extended the MPI comparison. The first try took `m0_tests.jl`'s ball at rest for the
adaptive run, and its mesh never moved after the initial adaptation: the gas is static, and
on 2² roots the buffer refined every block. The workload's ball is hot instead (`p = 1`
inside `r = 0.1`, a ramp to `r = 0.35`, on 4² roots), which regrids once by `t = 0.15`, 28
blocks to 52, with no reset. On the laptop the MPI tier passed 328 of 328 checks, the
launch 164 s (140 s before). `bin/neutrino_star.jl` gained `mpi=true`: its central
temperature and profiles are combined over the ranks, rank 0 writes. On DD2's cold star
(16³, `h = 3`, to `t = 2`), two ranks wrote the serial run's series and profiles digit
for digit, the summary's lepton balance −1.7e−16 against −1.8e−16, and a two-rank
checkpoint at `t = 1` resumed serially wrote them again.
Erik then asked for a neutrino case in the coupled suite's MPI test as well: the coupled
script's `main` takes `neutrinos` (passed to `problems`, `P` prepared from the state at
each chunk boundary as the study does, and nothing without them, so the fills of a run
without neutrinos are unchanged), and `study(; neutrinos)` takes an `M0Leakage` as given,
on any star, so the polytrope runs with gray rates and no table. `coupled/mpi_workload.jl`
runs its three cases a second time with neutrinos; 112 of 112 checks on the laptop (52
before), the launch 127 s.

**2026-11-29, step 22: the review pass, and the neutrinos' `PLAN.md` retired.** Erik
decided the two questions step 20 had left and the Neutrinos section's four proposals
("Open questions", 2026-11-29): rung 8g claims the cold star's luminosity as the mesh's
floor, M0's mean energy stays unbounded (both now known risks), and the four proposals
stand as built. Rung 8 is marked *(Done.)*. A reader checked `CODE.md`'s Neutrinos section
against `src/neutrinos/` and the hooks, and each finding was checked against the code before
`CODE.md` changed. What was wrong, and is now as the code has it:
- `neutrino_luminosity` was written with a `t` it does not take, and without its refusal of
  `width ≥ r_L`; `neutrino_totals` is weighted by `h^D`, and both refuse a problem without
  neutrinos.
- The optical depth's sweep was said to take `κ` "from the step's result"; it takes it from
  `P` as the step's last stage left it, since the step limiter's reset does not refresh `P`.
  The absorption's coefficients were said to come from "the step cache, or `P`"; only `P`.
- `ℓ_cn` averages the two cells' metric before one square root, not two distances.
- The rates are evaluated per right-hand side, per implicit stage and per sweep, not only
  per right-hand side; the empty-cell branch is the tabulated rates' only.
- `M0State` holds the `OpticalDepth`, not `M0Leakage`, the configuration; `reset_depth!` was
  undocumented; `X_NU_RATE` is written only with feedback; `Nν`'s `G` is the matter's.
- `GrayRates` is keyword-only and refuses negative values; `M0Leakage` refuses an `r_core`
  not positive and finite and a `center` not of three coordinates; a restart refuses a
  checkpoint whose neutrinos, or optical depth, do not match the problem's.
- Rung 8a promised reference values kept in `test/data/`; step 16 tested against the cgs
  formulas, detailed balance and BRT06's fits instead, which the rung now lists, as the
  Tests section now lists the files' other testsets.
- Two docstrings disagreed with `CODE.md`: `converge!` said reconverging after a regrid
  takes "a few" sweeps (step 17 measured as many as from zero), and `checkpoint_sets` said
  it returns five pairs (with neutrinos six or seven).
- Step numbers on decisions in the Neutrinos section went, as `CLAUDE.md` asks.
Left as found: `CODE.md`'s rule that helpers shared between test files live in files of their
own, which `neutrino_coupling_tests.jl` and `neutrino_star_tests.jl` break by using
`m0_tests.jl`'s and `optical_depth_tests.jl`'s helpers; a refactor of the tests, not a fact
of the design. `PLAN.md`'s text moved above, before step 16, and the file was deleted.

**The multi-patch plan.** `PLAN.md` held steps 23–32 from the design (2026-12-02) until step
32 retired it; its ground rules, its brief for an implementation agent, its upstream table and
its steps, as the file last read (the steps' *State* notes were added as each was built). What
the steps measured and proposed is under [Multi-patch domains](#multi-patch-domains).

> **Ground rules, every step**
>
> - Read `CLAUDE.md`, then this file's ground rules and the step, then
>   `CODE.md`'s "Sharp edges", "Multi-patch domains" and "Multi-patch: every
>   patch", then the other `CODE.md` sections the step names.
> - **Work on a branch** `claude/step-N-<slug>`, from the previous step's tip
>   until that step is merged into `main`, then from `main`. Commit in
>   TreeAMR's style: implement, then measure, then record, with the measured
>   numbers in the commit body. **Do not merge and do not push**; report the
>   branch and its commits.
> - **Never edit a sibling checkout.** If an upstream item has not landed, do
>   everything that does not depend on it and report the step as blocked on
>   its ID. A need that is not listed goes in `CODE.md`'s "Requests still
>   waiting", in its format, and in the report. No workaround that the
>   request does not list.
> - **`layout = nothing` is today's, bit for bit.** Every step keeps the brick
>   the default and asserts that the existing suite's results do not change;
>   a step that cannot keep this stops and reports.
> - Generic in `T`, `D` (2 and 3; 1 where the brick is) and the backend from
>   the first line; the geometry provider and every layout `isbits`; no float
>   literals where `T` is in play; a kernel's arguments under 32 KiB.
> - **Tests are small** (`CLAUDE.md`, "Conventions", "Tests"); each new
>   testset goes in a tier, and a run several testsets read is made by
>   `computed_once`. Layouts that exist only for tests live in
>   `test/helpers/`, written against TreeAMR's atlas interface.
> - **Tests run on Symmetry**, the AMD nodes (Trillium when they are down);
>   the laptop runs smoke tests only. Before and after each step, the full
>   suite three ways at the floor, and the clean-checkout check (`CLAUDE.md`,
>   "Commands").
> - **Spec-first.** Where the step shows `CODE.md` wrong or incomplete, fix
>   it to describe the current state and record in `HISTORY.md` what changed,
>   when and why. Decide each **(open)** the step owns. Never loosen an
>   assertion to get green; report the failure.
> - One step at a time; the next starts from a green suite.
>
> **Running a step as an agent**
>
> One implementation agent per step, at most one at a time. The agent does not
> ask questions mid-step: where it would have asked, it decides, marks the
> decision **(proposed)** in `CODE.md`, records in `HISTORY.md` that step N
> proposed it, and lists it in the report. The reviewer reads the diff and
> the `CODE.md` diff, walks the acceptance list against the report and the
> suite's logs, and sends a failed item back to the same agent.
>
> **The brief** (replace `N`):
>
>     You are implementing step N of PLAN.md in the Julia package at <path>.
>     Read CLAUDE.md, then PLAN.md's "Ground rules", "Upstream requirements"
>     and step N, then CODE.md's "Sharp edges", "Multi-patch domains",
>     "Multi-patch: every patch" and the sections step N names. Work on the
>     branch claude/step-N-<slug>; commit in TreeAMR's style with measured
>     numbers in the commit body; do not merge, push, or touch TODO.md or any
>     sibling checkout. Run the suites on Symmetry (load the symmetry-hpc
>     skill; rsync the tree without .git and Manifest*.toml to
>     /home/eschnetter/claude/<name>, one sbatch job on the AMD nodes, logs
>     under /mnt/beegfs/eschnetter/claude/; stop and report if ssh symmetry
>     fails). Do all of step N; if part of it is blocked, finish everything
>     else and say exactly what is blocked, by which ID. Never loosen an
>     assertion to get green. When you would ask a question, decide, mark it
>     "(proposed)" in CODE.md, record in HISTORY.md that step N proposed it,
>     and list it in the report. End with the report PLAN.md specifies.
>
> **The report**, in this order: the branch and its commits, one line each;
> the acceptance list, each item *done*, *measured* (with the number) or
> *blocked* (with the ID); the suite's summary lines at one and four threads
> and with bounds checks, verbatim; every `CODE.md` change, quoted, with its
> `HISTORY.md` entry; the decisions taken, each (proposed); anything the next
> step should know.
>
> **Upstream requirements**
>
> Stated in full in `CODE.md`, "Requests still waiting":
>
> | ID | what | needed by | state |
> |---|---|---|---|
> | — | TreeMultiPatch in General (its plan's M3) | nothing | landed (0.1.5, the first on TreeAMR 0.4, is the bound; `[sources]` dropped) |
> | — | TreeAMR 0.3.6: a set's variables as tensor components (its M24) | step 27a | landed (registered 2026-12-06; TreeIOHDF5 0.2.5 the first to admit it) |
> | AMR-16 | chart components across a group of sets and glues, on M24 | step 28 on, and P3's ball since TreeAMR 0.3.5 | landed, TreeAMR 0.3.9 (its M25, registered 2026-12-11; TreeIOHDF5 0.2.9 the first to save a chart set) |
> | AMR-22 | a group's members' hooks in `regrid!` (found in step 28) | step 29 (P5), a ball refined | landed, TreeAMR 0.3.10 (registered 2026-12-12; TreeIOHDF5 0.2.10 the first to admit it); `regrid_pairs` hands `A`'s group |
> | AMR-23 | a group of sets in the several-set initial adaptation (found in step 29) | step 29a, an adaptive `evolve!` on a layout | landed, TreeAMR 0.3.12 (TreeIOHDF5 0.2.12 the first to admit it); `adapt_case_layout!` hands `A`'s group |
> | MP-1 | a kinked layout in 2D, `FivePatchDisk` | step 28 | wanted; workaround: the disk in `test/helpers/`, marked MP-1 |
> | AMR-18 | bounded interpolation across a glue | step 31, whose optical depth does not converge on a ball without it | landed, TreeAMR 0.4.3 (`glue_positive`, registered 2026-12-24); the matter does not take it |
> | GH-11 | the coupling on a ball (with GH-7, the regrid verbs and a segment's norms) | step 30 | landed, TreeGH 0.1.4 (0f5abe8, tagged 2026-12-18, not registered; `[sources]` at `main`); the script calls the verbs, and `coupled/gh7.jl` is gone (step 30) |
> | AMR-17, AMR-19 | covector ghosts; a face kind per set | — | later |
> | AMR-20 | a patch corner beyond three glued faces, filled or refused | step 23's test (found there) | wanted; workaround: the test leaves the corners out, marked AMR-20 |
> | AMR-24 | a CPU launch in a workgroup the kernel can run (found moving to TreeAMR 0.4) | the tabulated star on the CPU | landed, TreeAMR 0.4.1 (registered 2026-12-17); the workaround came out |
> | AMR-21 | the relative hook handed the ghost's patch | step 26 on, a case whose potential depends on `t` (found in step 24) | wanted; step 26 runs static potentials only, the annulus's field waves wait |
>
> Steps 23–27 waited for nothing. What TreeAMR 0.3.3 builds was checked on
> 2026-12-02 (`HISTORY.md`, "Multi-patch domains"): every set of this package
> on `PolarAnnulus` under `glue = :copy`, and on `SevenPatchBall` under
> `glue = :interpolate` (`:copy` is refused at the patch corners), where the
> staggered sets' numbers at a glue that exchanges two axes are wrong until
> AMR-16. TreeAMR 0.3.5 to 0.3.8 refused those staggered sets on the ball
> (checked on 2026-12-07 under 0.3.6: `cb_problems()` was refused at the first
> edge set), so step 27's claims held under 0.3.3 and 0.3.4 and waited for
> AMR-16; step 27a waited for nothing. AMR-16 landed in TreeAMR 0.3.9, and step
> 28 made step 27's claims again under it.
>
> **Step 23 — The geometry provider changes nothing (P0)**
>
> `CODE.md`: "On a forest of patches", "The mapped patch", "Metric
> providers", "Precision and devices". Waits: none.
>
> Changes:
> - **`Project.toml`, `test/Project.toml`:** TreeMultiPatch in `[deps]`, by
>   URL in `[sources]` (`https://github.com/eschnett/TreeMultiPatch.jl`,
>   `rev = "main"`), `[compat]` `"0.1.2"`; the comment above `[sources]` says
>   why.
> - **`src/geometry.jl`** (new): `GeometryProvider`; `Cartesian()`;
>   `Mapped(layout, s₀)`, `isbits`; `geometry_on(backend, g)`; the queries a
>   kernel asks at a point of a block — position, chord `ℓ_a`, vector area
>   `𝐒_a`, volume `V`, `J`, `K`, `𝒥`, `s_p` — of which this step implements
>   `Cartesian`'s, the folded constants, and on an affine patch the same
>   through `affine_map`. The branch is per block, on the block's patch,
>   inside one launch: a per-block `patches` vector uploaded beside `outer`,
>   and `affine_patch` decides.
> - **The `layout` keyword** on `mhd_fields`, both `MHDProblem` forms,
>   `MHDCase`, `rebuild` and `VertexMetricSet`; `layout = nothing` is
>   `Cartesian()` and today's code path, selected by type. On an affine
>   patch the per-block `origins` and `spacings` are physical, `o + s·lo`
>   with the block's integer corner kept and `s·h`.
> - **Every kernel that reads `origins` or `spacings`** takes the provider:
>   the face fluxes, the matter's right-hand side, the curl, the
>   electromotive force, the potentials' and the gauge's right-hand sides,
>   the charge, the light speed, the wall rates, the interior, the initial
>   cell averages and potentials, `VertexMetric`'s gradient, the neutrinos'
>   kernels. On `Cartesian` the arithmetic is today's, operation for
>   operation.
>
> Accept:
> - The suite green, no assertion changed.
> - **Bit for bit against `main`**: `du` after one `rhs!`, and the state after
>   a few steps, for one case of each kind — the 1D shock tube, the 2D rotor,
>   the 3D Cowling star with the vertex metric, the star with neutrinos —
>   equal to the bit; how it was compared and the cases in the commit body.
> - A brick under a one-patch affine atlas of the test's own
>   (`test/helpers/`, `s` a power of two) has the brick's `du` bit for bit,
>   in 2D and 3D, at one and four threads.
> - The kernels allocate nothing; a kernel's arguments under 32 KiB.
>
> **Step 24 — The mapped cells (P1a)**
>
> `CODE.md`: "The mapped patch", "The scheme on a mapped patch" (the cells,
> the sources, the time step, positions), "Conservation at coarse-fine
> faces". Waits: none.
>
> Changes:
> - **`Mapped`'s queries**, from the vertices' positions `chart_map(layout,
>   ξ_v, p)` with `ζ = s₀ ξ`: the chord, the vector area as half the cross
>   product of the face's diagonals (in the patch's orientation), the
>   trilinear cell's volume; `J`, `K`, `𝒥` from `chart_jacobian`. Computed
>   where a kernel needs them, stored nowhere.
> - **The fluxes**: `physical_flux` and `light_cone` take the covector `n_a`
>   (the `Val(d)` methods kept for `Cartesian`, so that P0 holds); the
>   Riemann speeds over `V`, its dissipation on `V U`; `F_d` per logical
>   area; `du` divided by `V`.
> - **The sources**: `VertexMetric`'s gradient along the logical axes
>   contracted with `K` at the cell; an analytic provider unchanged.
> - **The time step**: the light cone along each logical axis.
> - **Positions** through `chart_map` in the hooks, a case's `fields`, the
>   interior and the neutrinos' centre; `U` initially by quadrature over the
>   mapped cell.
> - **The totals** `Σ V hᴰ U`: `conserved_totals`, `conserved_scales`,
>   `l1_errors`, `ohm_tally`'s volume terms, the neutrino totals.
> - **`test/helpers/`**: `WavyBox`, one patch, `isbits`, a smooth periodic
>   displacement of the brick (the brick's forest, periodic as the wave
>   tests' are).
>
> Accept, with `B = 0`:
> - A uniform flow stays uniform to rounding, in 2D and 3D; the negative
>   control, the same with `patch_frame`'s areas and volumes at the centres,
>   does not (its drift as a number).
> - Sound and entropy waves converge at the brick's order against the
>   brick's solution, in 2D and 3D, rates as numbers with tolerances.
> - The totals to rounding.
>
> **Step 25 — The mapped fields (P1b)**
>
> `CODE.md`: "The scheme on a mapped patch" (`𝔅`, the face-normal field, the
> electromotive force, the gauge, the charge, positions, the background
> `𝔅̄`), "Where the fields live". Waits: none.
>
> Changes:
> - The cell's field `B^i = J^i_a 𝔅̄^a / (𝒥 √γ)`; the face state's field
>   moved along `J^i_a` until `𝐒_a,i B^i √γ` is the face's `𝔅^a`.
> - `uct_hll_emf` in logical components: `E_d = ℓ_d^i γ_ij E^j`, `β^a =
>   K^a_i β^i` at the edge, the light cones along the transverse logical
>   axes.
> - `ψ = αΦ − β^a A_a` at a vertex with `β^a = K^a_i β^i`; the `Φ̃` equation
>   with `|𝒥|` at the edges and the vertex and `γ^{ab} = K^a_i K^b_j γ^{ij}`.
> - The charge with each neighbour's own `n_a`.
> - The initial `A_d`: the case's Cartesian `A` at the edge's midpoint
>   contracted with the chord. The background `𝔅̄` adds `𝐒_a,i 𝔅̄^i` to a
>   face.
>
> Accept:
> - A uniform state with a uniform field stays to rounding (and the negative
>   control does not); `∇·𝔅` to rounding.
> - The electromagnetic and Alfvén waves and the resistive tube converge at
>   the brick's orders against the brick's solutions, in 2D and 3D.
> - The totals to rounding. P1 marked *(Done.)* in `CODE.md`.
>
> **Step 26 — The annulus (P2)**
>
> `CODE.md`: "Across a glue" (the smooth glue), "The outer boundary",
> "Boundaries". Waits: none.
>
> Changes:
> - **`outer_faces` on a forest of patches** — a face is outer where it is not
>   glued — and `kinked_faces` beside it (none on the annulus), replacing
>   the brick-only `outer_faces` in `src/evolution.jl`; both uploaded as
>   today. (Step 23 wrote the first, `outer_faces(fs, ::Mapped)` through
>   `neighbor_keys`, and lifts nothing yet: `check_geometry` refuses an outer
>   face on a layout, which this step lifts.) If this needs TreeAMR internals, say so and propose the query as
>   a request in `CODE.md`'s format.
> - Every set on `PolarAnnulus` with `glue = :copy`, `s₀ = 1`; the flux and
>   electromotive-force sets unified across the glue as at a block face.
> - The wall and the outer hook on a curved face, positions through the
>   atlas.
>
> Accept:
> - A wave around the ring converges at the brick's order.
> - The rotor off-centre runs, with a wall inside and the hook outside.
> - The totals and the flux through every glued face to rounding; `∇·𝔅` to
>   rounding; `isunified` holds for every state.
>
> **Step 27 — The cube is the brick (P3)**
>
> `CODE.md`: "On a forest of patches" (the cube's coordinates), "Every patch:
> the ladder", "Distributed tests". Waits: none.
>
> Changes:
> - Every set on `SevenPatchBall` under `glue = :interpolate`, with
>   `affine_map(layout, 1)` giving the cube's physical origins and spacings
>   and `s₀ = 2Lc/n`. The staggered sets' numbers at a glue that exchanges
>   two axes are wrong until AMR-16; the test says so, marked AMR-16, and
>   claims nothing at a glue. (Since TreeAMR 0.3.5 refuses those sets on the
>   ball, step 27a asserts the refusal and step 28 makes the claims again.)
>
> Accept:
> - With an analytic metric, every block of the cube whose stencils reach no
>   glue has the `du` of the brick `[−Lc, Lc]³` of `n³` roots with the same
>   leaves, bit for bit (`Lc` and `n` powers of two), at one and four
>   threads and on the device (the CPU stands in in the suite;
>   `jobs/device-tests.toml` on an H200).
>
> **Step 27a — The sets as tensor components**
>
> `CODE.md`: "Every patch: symmetric balls" (the declarations), "Points and
> mesh elements", "Every patch: the ladder" (P3), the compat paragraph under
> "Upstream prerequisites". Waits: none (TreeAMR 0.3.6).
>
> Changes:
> - `[compat]` `TreeAMR = "0.3.6"`, in the package and in `coupled/`; the
>   compat paragraph says why (M24) and which TreeIOHDF5 admits it.
> - Every Cartesian set declares its variables by `components`, in the
>   Cartesian basis: `U`, `W`, `Φ̃`, `Mv`, `Nν`, `Nτ`, and every other set a
>   schedule is built for (`D`, `τ`, the densities and `Φ̃` scalars; `S_i`,
>   `𝔈^i`, `uⁱ`, `β^i` vectors; `γ_ij`, `K_ij` symmetric). The staggered
>   sets declare nothing until AMR-16, whose chart basis they need: a
>   Cartesian declaration of `A_d` would be false on a patch whose chart
>   axes are not the Cartesian ones.
> - The ball under TreeAMR 0.3.5 and later: `cube_brick_tests.jl` and the
>   device test assert that `cb_problems()` is refused (an `ArgumentError`
>   naming an edge set across a glue that exchanges its axes), marked AMR-16,
>   in place of the claims, which step 28 makes again **(proposed)**, Erik's
>   to confirm.
> - The `quick` tier fits GitHub's 60 minutes at one thread with room: it
>   ran 59m32s on step 26's pull request and was cut off on step 27's. The
>   annulus's and the ball's slower testsets go to `@full_tier` or
>   `@serial_tier` as `CLAUDE.md`'s rule places them.
>
> Accept:
> - `bin/bitwise_compare.jl` holds every case to `main` (6c692ba) bit for
>   bit: the declarations change no number on a forest without mirrors or
>   turns, which is every forest of this package today.
> - Each set's derived action is what a keyword declaration would give,
>   checked by building the set both ways in one test.
> - The suite green at one and four threads, with bounds checks, and from a
>   clean checkout, under TreeAMR 0.3.6; the `quick` tier at one thread under
>   45 minutes on GitHub.
>
> **Step 28 — A kinked glue in 2D (P4)**
>
> `CODE.md`: "Across a glue", "Conservation across a glue", "Known risks"
> (the gauge at a patch corner). Waits: **AMR-16**; MP-1, or its workaround.
>
> Changes: the staggered sets (`A_d`, `EMF_d`, `F_d`, `Fν_d`) declared as
> chart components and filled and unified as AMR-16's groups; `W`'s six slots
> and the pass after its fill that writes `B_d` and `A_d` beyond a kinked glue
> and floors `W` there; `kinked_faces` filled. First, P3 again: the ball
> builds, and step 27's claims, on the CPU and on a device, are made as step
> 27 made them, in place of step 27a's assertion of the refusal.
>
> Accept: rung P3's claims again, under AMR-16; rung P4 as `CODE.md` states
> it, and its three measurements recorded: the order through a kinked glue in
> L1 and L∞, the mean of two Riemann fluxes against the lowest patch's, and
> the gauge pulse through a corner.
>
> *State (2026-12-11, branch `claude/step-28-kinked-glue`):* built. P3's
> claims made again under TreeAMR 0.3.9; P4 on the five-patch disk
> (`test/helpers/five_patch_disk.jl`, MP-1's workaround) measured as `CODE.md`'s
> ladder records: the order, the budget, the gauge pulse, the charge, the rotor
> and the explosion, and the vortex about a corner, once its entropy was kept
> inside the gas's box. The mean of the two fluxes is the only rule TreeAMR's
> stage A has, so the lowest patch's was not measured against it. AMR-22 landed
> in TreeAMR 0.3.10 (2026-12-12): `regrid_pairs` hands `A`'s group with its
> members' hooks, bit for bit the members' regrid on the brick, so step 29 finds
> the regrid it needs. The local
> run, Metal's device tests and the clean-checkout check pass; the gate passed
> on 5ba5f85 (Trillium: bounds 391 s, threads 253 s, MPI 237 s; an H200: `Float64`
> 625 s, `Float32` 607 s, over their ten minutes, so the ball's device testset
> moved to the full tier, after which the GPU half passed on 49be245 in 409 s and
> 380 s); with the vortex, the gate passed on eb07816 (bounds 340 s, threads 222 s,
> MPI 236 s; `Float64` 339 s, `Float32` 316 s). The full tier passed on 2e6234b on
> Symmetry at Julia 1.13, each run on a node of `amddebugq` (bounds-checked 1742 s, four
> threads 1299 s, MPI 620 s), and the device full tier on an H200 (476 of 476, 46m27s).
>
> **Step 29 — The balls (P5)**
>
> `CODE.md`: "Every patch: ranks, devices and checkpoints", "Refinement on a
> ball". Waits: AMR-16.
>
> Accept: rung P5 as `CODE.md` states it, over one, two and three ranks, from
> a checkpoint, and on a device against the host. Stored against recomputed
> geometry measured, which decides that **(open)**.
>
> *State (2026-12-12, branch `claude/step-29-balls`):* built and measured on the laptop;
> `CODE.md`'s ladder has the numbers, `HISTORY.md` ("Multi-patch domains") the record.
> `evolve!` takes a static mesh, checkpoints and restarts on a layout; an adaptive run
> there waited for AMR-23 (found here: TreeAMR's several-set initial adaptation took no
> group), which step 29a adopts; a static mesh and a script's regrid refine a ball's cube.
> The blast, the Cowling star and the magnetized star on the seven-patch ball are the
> brick's where they should be; the magnetized star found the potentials' hook at a curved
> outer face writing the Cartesian `A_d` (fixed, guarded on the annulus), and the device run
> found the light speed's kernel refused by Metal (fixed). The ball runs over one, two and
> three ranks and from a checkpoint bit for bit, and on Metal as on the host. The geometry
> stays recomputed **(proposed)**: about 8% of a ball's step. The gate passed on a20478a
> (Trillium: bounds 412 s, threads 263 s, MPI 291 s; an H200: `Float64` 550 s, `Float32`
> 518 s), and the full tier on c9d948c on Symmetry (bounds-checked 2849 s, of the
> `amddebugq` hour; four threads 1287 s; MPI 745 s; the device full tier on an H200, 556 of
> 556 in 44m22s; under MPI on two H200s, 550 of 551 in 50m09s, the one broken the cube
> against the brick, not run under MPI).
>
> **Step 29a — An adaptive run on a ball (AMR-23)**
>
> `CODE.md`: "Refinement on a ball", "On a forest of patches". Waits: **AMR-23**.
>
> Changes: `[compat]` `TreeAMR = "0.3.12"`, `TreeIOHDF5 = "0.2.12"` (the first to admit it),
> and `TreeAMR = "0.3.12"` in `coupled/`; `adapt_case!` on a layout hands `A`'s chart group
> with its members' hooks and initial data at the mapped positions; `evolve!` lifts its
> refusal of `maxlevel > 0` on a layout; the probe retired, the request into `HISTORY.md`.
>
> Accept: an adaptive run under a one-patch affine atlas the brick's bit for bit; an adaptive
> blast on a ball whose cube refines and no shell does, every state unified; the suite green
> as every step's, from a clean checkout once both releases are registered.
>
> *State (2026-12-14, branch `claude/step-29a-amr-23`):* built and measured; with TreeAMR
> 0.3.12 and TreeIOHDF5 0.2.12 from General the local run (355 s), the device tests on
> Metal and the clean-checkout check (497 s) pass, and the gate tier of the three files it
> changes (519 s). Not run: the cluster gate and full tier.
>
> **Step 30 — The coupled star on a ball (P6)**
>
> `CODE.md`: "The coupled script on a ball", "The metric and the matter on
> every patch", "The coupling contract", "Two scripts", "Matter to the vertices",
> "Validation ladder" 5 and 7, rung P6. Waits: none (GH-7 and GH-11 landed in
> TreeGH 0.1.4). Branch `claude/step-30-coupled-ball`, from `main` once PR 38 (the
> GH-11 documents) is merged.
>
> **The star and the ball** **(proposed)**, so that the ball's cube is rung 5's
> brick: rung 5's polytrope (`K = 100`, `Γ = 2`, `ρ_c = 1.28e−3`, PPM, the fourth-order
> transfer, `ρ_min = 1e−12`, `γ0 = 1/(10M)`, `γ2 = 0`, TreeGH's frozen sampled gauge
> source) on `ThirteenPatchBall(24, Rm, 96, (4, m, m′))` (measured: `(24, 64, 96, (4,
> 2, 1))`, below), the cube `[−24, 24]³` of
> `4³` roots with one box level about the star, `h = 0.6, 0.5, 0.375` on the star at
> `N = 10, 12, 16`, as rung 5's studies. The sphere is at 96, the half-width of the
> brick it is compared with. `Rm` satisfies TreeAMR's condition at the largest `G`
> of any set (`Mv`'s 4: `Rm > √3 · 24 · (1 + 8/(4N))`, so `Rm ≈ 52` at `N = 10`);
> `m` makes the inner shells' radial spacing at the cube's faces about the cube's
> root spacing, so the kept blocks leave the star's box free ("Refinement on a
> ball"); `m′` and the outer shells' grading are set by the cost measured below.
> This package has run only the seven-patch ball; nothing in the scheme is
> specific to it.
>
> **The reference** **(proposed)**: no polytrope has run on an `L = 96` brick (rung
> 5's studies are `L = 24`; rung 7's `L = 96` runs are the tabulated star). The step
> runs it: rung 7's wide mesh (`L = 96`, four roots, three box levels, the same `h`
> on `[−12, 12]³`) with rung 5's star, to 1000 M, through `tov_coupled_study.jl`
> as it is.
>
> Changes:
> - **First, the baseline.** Instantiate `coupled/` against TreeGH's `main` (0.1.4)
>   and run the coupled suite three ways (`jobs/coupled-suite.toml`), and the
>   package's gate: green before anything changes. It has not run since TreeAMR 0.4.
> - **GH-7's downstream check, then the workaround out.** The script's regrid,
>   constraint norms and flags through `GH.flags`, `GH.regrid_pairs`, `GH.rebuild`
>   and `GH.constraint_norms`; `GH.flags` returns the vector alone, and
>   `GH.regrid_pairs` carries TreeGH's hook. The check (GH-7's, now in
>   `HISTORY.md`): on the existing regrid testset, the run through the verbs is the
>   workaround's bit for bit, measured once with both in the tree; then
>   `coupled/gh7.jl` and its `include` are deleted and every `GH-7` marker goes.
>   `step_count` reads `GH.dt_spacing(gh)` in place of `minimum_spacing`, the
>   brick's same number.
> - **The probes retired.** `[compat]` `TreeGeneralizedHarmonic = "0.1.4"` in
>   `coupled/Project.toml` beside its `[sources]` line; by "Retiring a probe",
>   the probes of what it guarantees (GH-1, GH-3, GH-4, GH-7, GH-11) are deleted
>   and their names join the name lists. GH-2's report stays.
> - **`Mv` across a glue.** On a layout its operators interpolate across a glue
>   at width 6, as "The metric and the matter on every patch" states;
>   `default_ops_M()` names no glue order today. The brick's operators unchanged.
> - **`ADMMatter` on every patch**, as "The metric and the matter on every patch"
>   states: the fourth order interpolates `V√γ` times the cells' values and
>   divides by `V√γ` interpolated, `V` the cell's volume from the geometry
>   provider. Today the stored form weighs by `√γ` alone, which is right only on
>   an affine patch; the eight-cell mean is a convex mean and stays as it is. The
>   cells beyond a glue are `P`'s ghosts, as `prepare!` filled them. On an affine
>   patch, and on the brick, the adapter's numbers do not change, bit for bit.
> - **The script on a layout.** `problems` takes `layout` (and the ball's
>   parameters on the command line and in the study): `layout_forest`,
>   `tov_boxes!(…; layout)`, `GH.ball_case` for TreeGH's case (the box the ball's
>   bounding cube, the sphere under the hook), `GH.GHProblem(forest, ghcase; q,
>   layout)`, `mhd_fields(…; layout, glue = :interpolate)`, `MHDProblem(…;
>   layout)`, `VertexMetricSet(…; layout, boundary)`, and the star's case on the
>   layout (`MHDCase(case; layout)`). `layout = nothing` is today's script, bit for
>   bit. The study's masks (`r < 6`, `r ≥ 10`) are physical radii on every patch,
>   and "outside" adds the band `10 ≤ r ≤ 96` that both domains share, so that the
>   ball and the `L = 96` brick are compared over the same points.
> - **Checkpoints on the ball**: the study's checkpoint holds TreeGH's set beside
>   the matter's with the layout in its recipe, as step 29's do; a restart on
>   another layout is refused.
>
> Accept (the suite's, in `coupled/`; small: the ball at `N = 10`, roots `(2, 1,
> 1)`, a few steps):
> - The script through TreeGH's verbs is the workaround's bit for bit (once, in
>   the report), and the existing coupled suite unchanged.
> - `Mv` on the ball, filled from TreeGH's `ADMMetric` of the star: at the cube's
>   interior vertices the brick's `[−Lc, Lc]³` with the same leaves to rounding
>   (two kernels; "The CPU is a device"); `α`, `β`, `γ` against the analytic
>   star at every owned vertex to rounding, and `K`, and its interpolation to the
>   cells, converging at order 4 on every patch from `N = 10` to `20`.
> - `ADMMatter` on the ball against the analytic star's `(ρ, S_i, S_ij)`: at
>   order 4 and 2 on every patch for the fourth-order and the mean transfer, the
>   copies of a glued vertex agreeing to truncation, the cube the brick's to
>   rounding.
> - `ℋ − 16πρ` at `t = 0` inside the star is the brick's (rung 5's mesh) to
>   rounding, and converges at order 4 on every patch.
> - The coupled star on the ball runs a few steps: the rest mass the reset's
>   injection to `1e−14` relative, no fallback, every state unified, `Δt` from
>   `GH.dt_spacing`; a regrid of the cube moves every set and conserves rest mass;
>   a restart from its checkpoint is the run bit for bit.
> - The package's suite: the brick bit for bit (`bin/bitwise_compare.jl` against
>   `main`), the ball's P5 claims unchanged, the new package-side testsets
>   (`Mv`'s glue order and `ADMMatter` on a layout, which need no TreeGH) in
>   their tiers.
>
> Measure, then ask Erik before the studies (each is a cluster job beyond the
> gate and the full tier, `CLAUDE.md`):
> - **The cost**: a step of the ball against a step of the `L = 96` brick at
>   `h = 0.6`, its `Δt` (TreeGH measured its ball's step 2.5 times smaller, set by
>   the inner shells' logical spacing), and the wall clock to 1000 M each implies
>   at the three `h`. With it, `m′` and the grading, and which `h` the studies run.
>   Run over ranks, the split's loss without AMR-14's weights ("On a forest of
>   patches").
> - **The studies** (`jobs/`, SimLaunch specs, checkpointed): the ball and the
>   `L = 96` brick at the agreed `h`, to 1000 M; `bin/tov_modes.jl ref=coupled` on
>   each series.
>
> Accept (rung P6, the studies), each tolerance **(proposed)**:
> - **The constraints at `t = 0`** are the brick's at the same `h`, inside the star
>   to rounding.
> - **The modes**: F and H1 on the ball within 1% of the `L = 96` brick's at each
>   `h`, and within rung 5's 3% of Font et al. (2002); H2 is not claimed, as rung 5
>   does not.
> - **The constraints to 1000 M**, inside and outside, against the `L = 96` brick:
>   the rates on the finer pair at least 1.8, as rung 5's acceptance, and the norms
>   outside over the shared band no larger than the brick's. TreeGH measured `ℋ`
>   beside a star that straddles a glue pre-asymptotic on three inner shells; the
>   star here is inside the cube, and a rate that falls short in the shells is
>   reported, not loosened.
> - **The central density's drift and the rest mass**, as rung 5 measures them,
>   against both bricks.
>
> Not changed: the brick's script and every coupled run on it, bit for bit; the
> package's results on every layout P0–P5 measured.
>
> Then: `CODE.md`'s rung P6 *(Done)* with the numbers, "The metric and the matter
> on every patch" and "The coupled script on a ball" marked built, the studies in
> `HISTORY.md`, and this step's state below.
>
> *State (2026-12-21, branch `claude/step-30-coupled-ball`):* done; rung P6 is in `CODE.md`'s
> ladder, the studies in `HISTORY.md`. All to 1000 M, on the ball and on the `L = 96` brick at
> three `h`: F and H1 within 0.5% of the brick's, the constraints inside the star the brick's,
> the rest mass to round-off. Two items of the acceptance miss, both `ℳ` outside the star: its
> rate on the finer pair over 240–510 M, on the brick too, and its size, up to 1.3 times the
> brick's at `h = 0.6` (`CODE.md`, "Known risks"). Not measured: the split's loss over ranks
> without AMR-14's weights (the studies ran on threads), and the bands short of the sphere at
> the finer `h`. The brick is `main`'s (97fd6a1) bit for bit (`bin/bitwise_compare.jl`). The
> gate ran on 2c5f96f; since then only `coupled/tov_coupled_study.jl` and the documents changed.
> As built: the coupled suite's baseline against TreeGH
> 0.1.4 passed on Symmetry (job 644147: 156 of 156 at one thread in 26m16, at four in
> 21m47, bounds-checked in 50m28 of the job's hour). Through TreeGH's verbs the script is the workaround's run bit for bit, state and
> record, with a regrid and without, and `coupled/gh7.jl` is gone; `[compat]` requires
> TreeGH 0.1.4 and its probes are a name list. `Mv` is interpolated across a kinked glue
> at width 6 (refused on a ball before). `ADMMatter`'s fourth order on a curved patch
> weighs the averages by the Gauss mean of `|𝒥|` and the point values by `|𝒥|` at the
> centre: the trilinear volume `cell_volume` for both, as first written, left the shells
> at order 2 (measured). The ball: `Rm = 64`, `m = 2`, `m′ = 1` **(proposed)**: at `Rm = 52`
> the inner shells' radial cells over the cube's corners halve the matter's `Δt`; at 64
> the cube binds it, as on the brick, and `m = 1` is refused (the shells' ghosts reach the
> star's box). 408 blocks at `N = 10` against the `L = 96` brick's 232; on Symmetry (job
> 644206, cn092, EPYC 7532, 64 threads, to 20 M at `h = 0.6`) a coupled M takes 26.4 s on the
> ball against 16.1 s on the brick, 1.64 times, both 11 steps an M; `ρ_c` after 20 M the
> same to 11 digits. A regrid of the cube on a ball whose inner roots are
> free was measured once and is not in the suite (448 blocks). The coupled suite with the
> step's changes passed on Symmetry (job 644193: 181 of 181 at one thread in 31m08, at four in
> 25m23, bounds-checked in 37m27). The local run on 2c5f96f passed: the quick tier in 559 s (5630,
> 15764 and 16746 passed in the three groups; the files that spawn 51 and 6, in 118 s), the
> device tests on Metal 1.13.0 in `Float32` in 84 s (18 passed). The gate on 2c5f96f passed,
> not posted (the branch has no pull request): Trillium job 3165734, bounds-checked 1092 s,
> four threads 380 s, MPI 318 s; Symmetry's H200 job 644517, `Float64` 328 s, `Float32` 320 s.
> The bounds-checked run's 1092 s was a cold PoCL cache, the first gate since TreeAMR 0.4
> (`neutrino_star_tests` 1086 s, `tabulated_tov_tests` 1043 s): run again with it warm (job
> 3165813) it passed in 460 s.
>
> **Step 31 — The tabulated star with neutrinos on a ball (P7)**
>
> `CODE.md`: "Neutrinos" (all of it), "The outer boundary" (the neutrinos), "Across a
> glue", "The scheme on a mapped patch", "Known risks" (M0's mean energy, the cold star's
> heating), "Validation ladder" 7 and 8g, rung P7. Waits: none (GH-11 landed in TreeGH
> 0.1.4, and AMR-18, found by the step's own tests, in TreeAMR 0.4.3). Branch `claude/step-31-neutrino-ball`, from
> `main`.
>
> What is brick-only in the code is the neutrinos' part: `M0Leakage` refuses every layout,
> `OpticalDepth` a non-affine patch. The matter, the checkpoints and the coupled script run
> on a ball already, but only with a polytrope or an ideal gas: no table has been run on
> one, so the step runs the star without neutrinos there first.
>
> **The star and the ball** **(proposed)**: rung 8g's hot DD2 star (`s = 1`, `ρ_c =
> 9.4e−4`, MC, `ρ_min = 1e−10`, `r_core = 1`) on its Cowling metric, on rung P6's ball
> `ThirteenPatchBall(24, 64, 96, (4, 2, 1))`, whose cube with one box level is 8g's brick
> `[−24, 24]³`, at 8g's `h = 0.75, 0.5, 0.375` (`N = 8, 12, 16`; the ball takes the box at
> each, 408 blocks, checked). The hot star, since the cold one's luminosity is the mesh's
> heating.
>
> **The references** **(proposed)**: 8g's brick, run again (its runs predate TreeAMR 0.4),
> and the `L = 96` brick (four roots, three box levels), whose faces are what the rung
> compares the sphere with.
>
> **Measured while planning** (2026-12-22, a throwaway prototype of the changes below on
> the laptop, not committed; `GrayRates`, flat space, seven-patch balls):
> - **The optical depth needs a floor beyond a kinked glue.** With `Nτ` interpolated at
>   width 2 and nothing else, a surface near a glue leaves negative `κ` in the ghosts that
>   extrapolate (AMR-18), and the sweep's minimum carries them inward: none of three such
>   cases had converged after 1500 sweeps, `τ` at −14 and −24 in two of them. A medium that
>   fills the ball has no such ghost and converges. With the ghosts floored at zero every
>   case converges, in 8 to 50 sweeps, `τ` within −0.79 … +0.38 `κh` of `κ (R − r)` (`h`
>   the mesh's longest cell diagonal over `√3`), against the brick's −0.76 … +0.30.
> - **M0 through the glues is as accurate as on the brick.** 8c's uniform medium on
>   `SevenPatchBall(0.4, 1.2, (2, 2))` at `N = 8`, `t = 0.7`, inside `r ≤ 0.6`: L1 errors
>   1.16, 2.02 and 2.47·10⁻⁴ for the three species against the brick's 1.18, 2.12 and
>   2.67·10⁻⁴; `𝓔/N` the emitted energy to `4·10⁻¹⁵`, no negative `N`. One resolution
>   only: the rate is this step's to measure.
>
> Changes:
> - **First, the baseline**: the gate and the coupled suite three ways
>   (`jobs/coupled-suite.toml`) on `main`, green before anything changes.
> - **The table on a ball, without neutrinos**: DD2's star on its Cowling metric, before the
>   neutrinos' code is touched; what it finds is fixed first.
> - **`Nν` and `Nτ` on a layout.** Both built with `mhd_fields`' glue (`:interpolate` where
>   the layout has a kinked glue) and the matter's operators, whose glue order is 2 ("Across
>   a glue"); `m0_state` hands the layout to `OpticalDepth`. The two refusals go, and
>   `test/annulus_tests.jl`'s assertion of one turns into the claim. A forest periodic in any
>   direction stays refused.
> - **The floor beyond a kinked glue**, after `Nν`'s fill and after `Nτ`'s in each sweep:
>   `N`, `𝓔`, `τ` and `κ` at least zero in the ghosts `kinked_faces` marks. For `Nτ` it is
>   needed (above); for `Nν` it keeps the upwind flux positive where a front crosses a glue
>   **(proposed**, not measured). It is AMR-18's workaround extended, so AMR-18's request
>   lists it, with a downstream check that retires it, before the code has it.
> - **M0's fluxes**: the closure's velocity contracted with the face's covector,
>   `v^i n_a,i`, on each side; `Fν_d` per logical area, as `F_d`. `Fν`'s chart group is
>   unified across a glue already (step 28).
> - **M0's tendencies**: the flux difference over `V h`, as the matter's. The emission, the
>   absorption and the matter's share are pointwise and do not change.
> - **The sweep's distance**: between the two cells' mapped centres, a ghost's in the
>   block's own continuation, with the two cells' mean metric. `OpticalDepth` carries the
>   origins for it, through `rebuild` too.
> - **`neutrino_luminosity`** weighs each cell by `V` (today by `hᴰ` alone, right only on an
>   affine patch); `neutrino_totals` does already.
> - **`neutrino_outflow(p)`** (new) **(proposed)**: per species the number and the energy
>   leaving through the outer faces, the sum of `Fν_d` over them as the last right-hand side
>   left it, by `mesh_mapreduce`, on a brick, on a layout and on a device: the sphere's
>   luminosity on a ball, the faces' on a brick. The tests' own host sums become its check.
> - **`bin/neutrino_star.jl`**: `ball=Lc,Rm,R1,n,m,m′` as the coupled study's, `backend`
>   and `type` (`bin/backend.jl`), several shells (`r_L`, `width` lists), the outflow in the
>   series; its profiles and central temperature take positions through the provider and copy
>   from a device.
> - Every kernel branches on `brick_block` and keeps the brick's arithmetic, so that the
>   brick is `main`'s bit for bit.
>
> Accept (the suite's; small, `GrayRates` but where DD2 is named; the quick tier takes 2D on
> the five-patch disk, the gate the balls):
> - **The brick bit for bit**: `bin/bitwise_compare.jl` against `main`, its star with
>   neutrinos among the cases; and a one-patch affine atlas the brick's bit for bit.
> - **DD2's star without neutrinos** on a small ball: `ρ_c` the brick's, as P5's polytrope,
>   the rest mass and `D Yₑ` net of the reset to `1e−14`, the shells' atmosphere at rest
>   (DD2-gated).
> - **The optical depth**: 8b's uniform sphere with its surface in the shells, across a glue
>   and in the cube: converged, no `τ` or `κ` negative, `τ` within `±κh` of `κ (R − r)`; the
>   negative control without the floor recorded once, in the report.
> - **M0's steady state** through the cube's faces and corners converges at 1.8 or better,
>   and at each `h` is no worse than 1.1 times the brick's error.
> - **Conservation**: in a right-hand side `Σ V hᴰ du` plus `neutrino_outflow` is zero to
>   rounding for `N` and `𝓔`, and with feedback for the lepton number and, in flat space, the
>   energy; each glued face's `Fν` one number after the unify; every state unified.
> - **The front** (8c's, `r = t`) through a glue and a patch corner leaves no negative
>   `N` or `𝓔` beyond rounding and no non-finite tally.
> - **The luminosity** of the uniform emitter through a shell in the cube, one across the
>   glues and one in the shells, and `neutrino_outflow` through the sphere, each the radial
>   solution's at the brick's accuracy.
> - **Distributed**: a ball with neutrinos, feedback and an optical depth over one, two and
>   three ranks is the serial run bit for bit, and restarted from the three-rank checkpoint
>   the uninterrupted run (`test/mpi_workload.jl`).
> - **On a device**: the same ball in `test/device_tests.jl`, at `Float32` and `Float64` the
>   host's to the tolerances its other runs hold; DD2's hot star with neutrinos on a ball in
>   the device full tier.
> - **The coupled script**: DD2's hot star with neutrinos on the suite's ball (`N = 10`, a
>   few steps, before the neutrinos reach the sphere): rest mass and lepton number net of the
>   reset to `1e−14`, no fallback, and the study's restart bit for bit. Without DD2 the
>   polytrope with gray rates.
>
> Measure, then ask Erik before the studies (each is a cluster job beyond the gate and the
> full tier, `CLAUDE.md`):
> - **The cost** of a step of the ball against both bricks at `h = 0.5`, on 64 threads. 8g's
>   finest run took 40 min to 100 M on 120 blocks; the ball has 408 and the `L = 96` brick
>   232, so at the same cost a block the finest ball to 300 M is about 7 h (an estimate).
> - **The split over ranks**, which step 30 left: the ball at `h = 0.5` on one node as 64
>   threads and as 4 and 8 ranks, the slowest rank's step against the mean's, for AMR-14's
>   weights.
> - **One H200** against the node, the same run.
> - **The studies** (`jobs/`, SimLaunch specs): the hot star on the ball and
>   the `L = 96` brick at the three `h` to 300 M, on 8g's brick to 100 M, shells at `r_L =
>   16` (`width = 4`) and 80 (`width = 8`). To 300 M because the front reaches the sphere at
>   about 100 M and the brick's corners, 166 away, at about 170 M.
> - **The coupled star with neutrinos** at `h = 0.5` to 100 M on the ball, as 8g's.
>
> Accept (rung P7, the studies), each tolerance **(proposed)**:
> - **The luminosities at `r_L = 16`** on the ball are 8g's brick's to `10⁻³` at each `h`,
>   the star and the shell lying in the cube and the neutrinos only leaving it.
> - **Through the sphere**: `neutrino_outflow` on the ball is the inner shell's luminosity,
>   lagged by the light's travel, to 4% (8g's own agreement of shell and budget).
> - **Against the brick's faces**: averaged over 200–300 M, the sphere's number and energy
>   luminosities and mean energies are the `L = 96` brick's faces' to 4%, each boundary
>   against the inner shell delayed by the light's travel time to it (Erik, 2026-12-23), and
>   the difference falls with `h`.
> - **Lepton number** net of the reset is the outflow integrated in time, to 4%.
> - **Distributed and on a device**: the `h = 0.5` ball run over ranks is the threaded one
>   bit for bit, and on the H200 its luminosities are the host's to `sqrt(eps)`.
> - **Coupled**: rest mass net of the reset to round-off, as P6, and lepton number too until
>   the front reaches the sphere. The study records no luminosity; its `Σ𝓔` and `ρ_c` are
>   recorded beside the Cowling ball's, with no tolerance (PPM against MC).
> - A number that misses is reported, not loosened.
>
> Erik's to choose, not part of the acceptance:
> - **Rung 7's coupled study on the ball**, the cold DD2 star without neutrinos: whether the
>   oscillation that the `L = 24` box feeds decays on the ball as it does at `L = 96`. It is
>   the reason the balls were built ("Multi-patch domains"). At `h = 0.6` to 600 M first;
>   the cost from the cost job.
> - **The coupled run on a device**, never made ("Known risks"): `coupled/device_tests.jl`
>   on an H200 would set its tolerances.
>
> Not changed: the leakage rates, the closure, the time integrator's split, the brick's
> results, and every layout's results without neutrinos.
>
> Then: `CODE.md`'s rung P7 *(Done)* with the numbers, "Neutrinos" and "The outer boundary"
> stating what runs on a layout and the floor, "Code layout" and "Tests"; the studies in
> `HISTORY.md`; and this step's state here.
>
> *State (2026-12-24, branch `claude/step-31-neutrino-ball`):* built, on TreeAMR 0.4.3, whose
> `glue_positive` (AMR-18) the optical depth's sweeps need to converge on a ball;
> the studies ran on 2026-12-22 and 23 and are in `CODE.md`'s ladder. They meet the acceptance,
> the sphere compared with the brick's faces with the light's travel time (Erik, 2026-12-23;
> 2.0, 1.8 and 0.7%; at equal times 5–10% for ν_e, over the 4%). On an H200 the ball is the
> host's run in the digits written. The baseline
> coupled suite passed (181 of 181 three ways, job 647318), and the brick is `main`'s bit for
> bit. The acceptance's items for the suite pass on Symmetry (job 647369), the 1.1 times the
> brick's error on a ball whose shells are as fine as its cube. As built beyond the list: DD2's
> star on a ball needed no change; the pulse and the affine atlas run in 3D only, a testset's
> time being its kernels' compilation. `CODE.md` has the measurements, `HISTORY.md` the record.
> The local run and the coupled suite three ways pass; on Metal at `Float32` a ball with
> neutrinos is the host's run. Not done yet: the gate on it.
>
> **Step 32 — Review pass**
>
> `CODE.md`: all of it. Waits: none.
>
> Changes: the multi-patch sections reread against the code, each (proposed)
> of steps 23–31 decided with Erik, `CODE.md`'s status paragraph updated,
> this plan moved into `HISTORY.md` and deleted.
>
> Accept: rung P7 marked *(Done.)*; the full suite three ways and the
> clean-checkout check green.

**2026-12-24, step 32: the review pass, and the multi-patch `PLAN.md` retired.** Erik asked for it
in a session of its own, independent of the one that built steps 30 and 31. It read the
multi-patch sections of `CODE.md` against `src/`, `test/` and `coupled/`, and measured where a
claim or a test looked weak. Erik accepted every recommendation the same day; the decisions and
the measurements are under [Multi-patch domains](#multi-patch-domains). What `CODE.md` had
wrong, and now has as the code does:
- Neutrinos on a layout were said to be refused, and nothing to read `kinked` until P4.
- The cube of a ball was said to have the brick's bits (P3, P5, "On a forest of patches"),
  which since TreeAMR 0.4 it has to rounding, as "The CPU is a device" already said.
- The blast's entropy floors were put down to the glue's extrapolating stencil.
- `Mv`'s walls were described by a keyword TreeAMR 0.3 removed; the compat floor read 0.2.2 and
  TreeGH's version 0.1.1; GH-7 was listed as waiting; `Mapped` was said to take at most 64 bytes.
- P7's comparison of an H200 with the host stopped at 5 M, before the front had crossed
  `r = 16`; the run to 300 M replaces it.
- The status paragraph and the sections' introductions each stopped at a different rung, and
  "What is decided, and what is open" repeated every proposal beside its own place, two of them
  obsolete. "Code layout" lacked three scripts and the jobs of steps 30 and 31.
- The comments in `src/` that waited for AMR-16 and AMR-18, or marked a choice (proposed).

## Goals

**Undated.** Three goals were marked (decided), decisions taken in review:
resistive GRMHD with a magnetosphere; a magnetized TOV star as the first
science target; and ∇·B = 0 to round-off, on every level and across every
regrid, by the vector potential.

## Scope and non-goals

**Undated.** "No neutrinos" and "Upstream changes are Erik's" were marked
(decided).

**Step 0.** "Not yet a production code" was amended in step 0: this item
used to say "no MPI and no I/O until TreeAMR has them".

**2026-11-06.** "No mesh machinery" was amended when each producer was to
interpolate its own data.

**2026-11-08.** "No mesh machinery" was amended again: interpolation
within a block between centerings lives here in both directions, the
matter's `(ρ, S_i, S_ij)` from cells to TreeGH's vertices and the metric's
`(α, β^i, γ_ij, K_ij)` from TreeGH's vertices to this package's cells,
faces and edges; that this package is the only one with mixed centerings
was decided by Erik 2026-11-08 ([The coupling
contract](CODE.md#the-coupling-contract)). "No spacetime evolution" was
amended the same day: the matter's `(ρ, S_i, S_ij)` and the metric's
`(α, β^i, γ_ij, K_ij)` are both at TreeGH's vertices.

## Upstream prerequisites

**Undated.** The section was amended with `PLAN.md`.

**Step 0.** That `src/device.jl` uploads its own metadata with
`KernelAbstractions.allocate` rather than reaching for TreeAMR's internal
`todevice` was proposed in step 0.

**Step 0.** The rule in `PLAN.md`, "Upstream requirements", that additive changes stay in the same
minor series read 0.1.x for both TreeAMR and EntropyEOS until step 0 amended it to TreeAMR 0.2.x
and EntropyEOS 1.x. The state column of the table of upstream requirements was added in step 0.

**2026-10-14.** The state was given as the **state on 2026-10-14**
(amended in step 3, after the reviewer ran the suite against the new
releases). That a landed item whose release the compat floor requires has
no probe any more was decided by Erik 2026-10-14. On that date EntropyEOS
was **1.0.0** on its `main`, not registered (EOS-0 waiting), with
`EntropyEOS = "1"`: EOS-1 and EOS-2 had landed in it; EOS-3 and EOS-4 had
not. TreeAMR was bounded by its minor series, `TreeAMR = "0.2"`, and from
2026-10-14 by `"0.2.1"`.

**2026-10-14.** The rule for retiring a probe (`PLAN.md`, "Upstream requirements": once an item
has landed and `[compat]` requires a release that contains it, its testset is deleted from
`test/prerequisite_tests.jl`) was decided by Erik 2026-10-14. The state column was amended the
same day.

**Step 5.** The TreeAMR entry was amended in step 5: step 5, which needed
AMR-1, is done on it.

**2026-10-15.** The SpacetimeMetrics entry (it requires Julia 1.11, below
the floor here, 1.13) was amended 2026-10-15.

**Step 8.** The compat floor became `TreeAMR = "0.2.2"` (amended in
step 8), the release AMR-7 to AMR-10 are in; since step 8 AMR-7 to AMR-10
are among the landed items without a probe. `test/upstream_behaviour_tests.jl`
was empty and removed, since step 8 took the bounded prolongation into its
refinement tests.

**Step 8.** The state column was amended in step 8.

**2026-10-21.** The state column was amended.

**2026-10-24.** The state column was amended.

**2026-10-26.** The state column was amended; it is stated as of this date.

**2026-11-06.** Until this amendment, TreeGH was to become a dependency in
step 10.

**2026-11-08.** Amended: TreeGH's `main` is 0.1.1, with `adm_vars` and
`ADMMetric`, and Adapt as a new direct dependency; before, the entry read
TreeGeneralizedHarmonic **0.1.0** on its `main`. GH-1 landed 2026-11-08.

**2026-11-08 (`PLAN.md`'s status).** EOS-1 and EOS-2 have landed in
EntropyEOS 1.0.0, EOS-8 in 1.1.0, EOS-9 in 2.0.0, EOS-11 in 2.1.0 and EOS-10
in 2.2.1; the package resolves 2.0.0 since 2026-10-24, 2.2.0 since 2026-10-26
and 2.2.1 since 2026-10-30 (still unregistered: EOS-0, EOS-3 and EOS-4
waiting). TreeAMR 0.2.1 is registered with AMR-1, AMR-2, AMR-3 and AMR-5,
and AMR-4 and AMR-6 in a different form, and 0.2.2 (the compat floor since
step 8) with AMR-7 to AMR-10 (AMR-11, added in step 8, waiting);
SpacetimeMetrics 1.7.0 with SM-1, whose workaround is gone. TreeGH's `main`
is 61bcb75, 0.1.1 (GH-0 and GH-1 landed, GH-1 as its PR 25; GH-3, GH-4 and
GH-6 waiting; GH-5 withdrawn; unregistered; amended 2026-11-08).


**2026-11-24, step 15: `PLAN.md`'s table at its retirement.** The items still waiting moved
to `CODE.md`, "Requests still waiting"; the table as it stood:

| ID | package | priority | needed by step | summary | state |
|---|---|---|---|---|---|
| AMR-1 | TreeAMR | req | 5 | state vector over several field sets | landed in TreeAMR 0.2.1 |
| AMR-2 | TreeAMR | wanted | 6 | per-set boundary hooks in `regrid!` | landed in TreeAMR 0.2.1 |
| AMR-3 | TreeAMR | wanted | 8 | `adapt_to_initial_data!` over several sets | landed in TreeAMR 0.2.1 |
| AMR-4 | TreeAMR | strongly wanted | 10 | limited conservative prolongation | landed in TreeAMR 0.2.1, as `bounded = true` |
| AMR-5 | TreeAMR | wanted | 14 | `workgroupsize` on `map_blocks!` | landed in TreeAMR 0.2.1 |
| AMR-6 | TreeAMR | later | — | device boundary hook that reads the interior (outflow) | landed in TreeAMR 0.2.1, as outflow faces |
| AMR-7 | TreeAMR | later, workaround | 14 | device boundary hook relative to the nearest owned point | landed in TreeAMR 0.2.2, as `Relative` (workaround dropped) |
| AMR-8 | TreeAMR | wanted, workaround | — | symmetric walls: the owned low wall filled like the high one | landed in TreeAMR 0.2.2, as `walls = :symmetric` (workaround dropped) |
| AMR-9 | TreeAMR | wanted | — | a flux-conservative transfer of edge sets | landed in TreeAMR 0.2.2, as `vertex_prolongation` |
| AMR-10 | TreeAMR | req | 8 (re-measurement), 10, 12 | bounded PointValue interpolation | landed in TreeAMR 0.2.2 |
| AMR-11 | TreeAMR | wanted | — | the relative hook consistent across levels where an outer face meets a coarse-fine face | waiting |
| AMR-14 | TreeAMR | wanted | — | the curve split into threads' and ranks' parts by a weight per leaf | waiting |
| EOS-0 | EntropyEOS | req, workaround | 0 | register in General | landed in General (1.0.0, 2026-10-24); `[sources]` dropped 2026-11-25 |
| EOS-1 | EntropyEOS | req | 5 | `AbstractEOS` interface | landed in EntropyEOS 1.0.0 |
| EOS-2 | EntropyEOS | req | 5 | analytic Γ-law and hybrid EOS | landed in EntropyEOS 1.0.0 |
| EOS-3 | EntropyEOS | wanted | 12 | public fixed-entropy inversion; entropy from energy | waiting |
| EOS-4 | EntropyEOS | later | 13 | cold β-equilibrium slice keyed by pressure | landed in EntropyEOS 2.3.0 |
| EOS-5 | EntropyEOS | — | — | was: no policy repair creates rest mass; notes kept for Erik | withdrawn |
| EOS-6 | EntropyEOS | — | — | a density raised to the atmosphere's gets the atmosphere's velocity | superseded by EOS-8 and the wrapper |
| EOS-7 | EntropyEOS | — | — | the atmosphere's entropy in the atmosphere band | not pursued |
| EOS-8 | EntropyEOS | req | — | report the density floor: `FLAG_POL_ρ_FLOORED` | landed in EntropyEOS 1.1.0; in 2.0.0 the `ρ_min` face (bit 11) |
| EOS-9 | EntropyEOS | proposed (experiment) | 12 | step 4's endpoint branches edge-consistent and guarded, the hot one onto the entropy ceiling (`S_CEILED`, density clamped and reported), atmosphere flags without the discarded state's, `check_con_state` sharing the diagnosis, step 1 on `D_max` only | landed in EntropyEOS 2.0.0 (tag `v2.0.0`, unregistered), as the two-level projection; the atmosphere's flags keep level 1's bits |
| EOS-10 | EntropyEOS | wanted | — | `con2prim_finish`'s nested fallback allocation-free under `--check-bounds=yes` | landed in EntropyEOS 2.2.1 |
| EOS-11 | EntropyEOS | req | — | `con2prim_safe`'s validity test of the `s` and `Yₑ` faces, with its slack, public, for the reconstruction | landed in EntropyEOS 2.1.0, as `inside_window`; `[compat]` `"2.2"` |
| EOS-14 | EntropyEOS | wanted | — | a warm evaluation without sampling its temperature bracket's ends | landed in EntropyEOS 2.4.2; `[compat]` `"2.4.2"` |
| EOS-15 | EntropyEOS | wanted, workaround | — | the atmosphere decided without level 1: `policy_decides`, `policy_atmosphere` | landed in EntropyEOS 2.5.0; `[compat]` `"2.5"`, workaround dropped |
| EOS-16 | EntropyEOS | wanted | — | a state below a table's cold edge found without the Newton budget and the bracket scan | waiting |
| GH-0 | TreeGH | req | 11 | land step 8 on `main` | landed (by inspection) |
| GH-1 | TreeGH | req | 11 | `(α, β^i, γ_ij, K_ij)` at TreeGH's owned vertices, a pointwise adapter | landed as `ADMMetric` on TreeGH's `main` (PR 25, 61bcb75; still 0.1.1, unregistered) |
| GH-2 | TreeGH | req, workaround | 11 | registration; registry-satisfiable compat; Julia floor | open, see below |
| GH-3 | TreeGH | req | 11 | matter input, a pointwise `matter` adapter returning `(ρ, S_i, S_ij)` | landed on TreeGH's `main` (79ad132; 0.1.1, unregistered) |
| GH-4 | TreeGH | req | 11 | RHS and limiters callable from a script: `TreeGH.prepare!`, `TreeGH.rhs!`, … | landed on TreeGH's `main` (0cd5f00; 0.1.1, unregistered), the regrid pieces split off as GH-7 |
| GH-5 | TreeGH | — | — | was: ghost width `≥ q/2 + 1`, wanted, step 10; not needed: the interpolation reads this package's own `G = 4` vertex set | withdrawn |
| GH-6 | TreeGH | later | — | gauge driver, radiative boundary, excision, Ψ₄ | waiting |
| GH-7 | TreeGH | wanted, workaround | 11 | the regrid verbs (`flags`, `regrid_pairs`, `rebuild`) and `constraint_norms(p, u, t)` on a segment | waiting |
| GH-8 | TreeGH | note | — | constraint damping on a star: `γ0 = 1/M` grows a mode with matter; no change requested | written, not sent |
| SM-1 | SpacetimeMetrics | wanted, workaround | 9 | allocation-free `ExtrinsicCurvature`, also from one `dmetric` | landed in SpacetimeMetrics 1.7.0 (workaround dropped) |

### TreeAMR

**Undated.** The requests AMR-1 to AMR-6 as written in `PLAN.md`, "Upstream requirements":

*AMR-1 — A state vector over several field sets (req, step 5).*

**What.** Implement the multi-set state functions TreeAMR's `CODE.md` already specifies
(CODE.md:1386–1395), plus segment accessors.

**API.** These are new methods; the single-set methods in `src/state.jl` are unchanged.
```julia
statelength(sets::Tuple{Vararg{FieldSet}}) -> Int              # Σᵢ statelength(sets[i])
staterange(sets, i::Integer) -> UnitRange{Int}                 # segment of set i
statevector(sets) -> AbstractVector                             # zeroed, on the sets' backend
stateview(u::AbstractVector, sets, i) -> AbstractVector         # view(u, staterange(sets, i))
statearray(u::AbstractVector, sets, i) -> AbstractArray         # statearray(stateview(u,sets,i), sets[i])
scatter!(sets, u::AbstractVector)
gather!(u::AbstractVector, sets)
```

**Semantics.** As now in `CODE.md`, "TreeAMR" (AMR-1).

**Upstream acceptance.**
- `scatter!`/`gather!` round-trip in D = 1, 2, 3 over this tuple, with each segment bit-identical
  to that set's own `statevector`:
  - a cell set (`G=3`, 10 vars);
  - three edge sets (`G=3`, 1 var);
  - a vertex set (`G=3`, 1 var);
  - a face set (`G=0`, 10 vars).
- Aliasing holds.
- Single-set reductions on `stateview` equal those on a separate vector.
- A mismatched forest, backend or eltype throws.
- The same round trip on a device backend, where CI has one.

**Downstream check.** The same round trip over TreeGRRMHD's own tuple, in D = 1, 2, 3.

*AMR-2 — Per-set boundary hooks in `regrid!` (wanted, step 6).*

**Why.** `regrid!` passes one `boundary` to every pair (regrid.jl:556). An
`AllVariables` hook is length-checked against each set's `nvars` (ghosts.jl:326), so one hook
cannot serve sets with different `nvars`.

**API.** `regrid!(forest, pairs; flags, buffer=0, boundary=nothing, transfer=true)` also accepts
the pair `fs => (schedule, hook)`. That hook is used for this set's pre-transfer `fill_ghosts!`
and overrides `boundary`. `fs => schedule` and `fs => nothing` are unchanged.

**Acceptable instead:** document as supported what regrid.jl/ghosts.jl:461 do today. With
`boundary = nothing`, the outward ghost regions keep what the caller put there, so a caller may
fill each set with its own hook immediately before `regrid!`.

**Workaround until then:** exactly that. The code is marked `AMR-2`.

**Upstream acceptance.** Regridding a cell set and a vertex set with different `nvars` and
different Dirichlet hooks in one call transfers exactly what two single-set calls transfer.

*AMR-3 — `adapt_to_initial_data!` over several sets (wanted, step 8).*

**API.**
```julia
adapt_to_initial_data!(pairs; initial, flag | flags, buffer=0, maxpasses=10, boundary=nothing)
    -> (schedules::Tuple, passes, converged)
```
- `pairs = (fs₁ => ops₁, …)`.
- `initial = (init₁, …)` gives one `AllVariables` or per-variable callback per set.
- `flags` receives the tuple of sets.
- Every set is refilled after every pass.

**Workaround until then:** adapt the matter set alone, then create the other sets on the final
forest and fill them with `fill_by_coordinates!`. This is marked `AMR-3`.

*AMR-4 — Limited conservative prolongation (strongly wanted, step 10).*

**API.**
```julia
Operators(; prolongation=3, restriction=2, family=Conservative, limiter=:minmod | :mc | :none)
```
`:none` is the default and stays bit-identical to today. `limiter` is only allowed with
`Conservative` and `prolongation = 3`.

**Semantics**, per variable, for each coarse cell `c` with average `ū_c` and face neighbours
`ū_{c±e_d}`:
- **Slopes:** `s_d = L(ū_{c+e_d} − ū_c, ū_c − ū_{c−e_d})`, with
  `L = minmod` or `MC(a, b) = minmod(2a, 2b, (a+b)/2)`.
- **Children:** `ū_c + φ Σ_d σ_d s_d / 4`, with `σ_d = ±1` by the child's side.
- **Scale:** `φ = min(1, (M − ū_c)/Σ_d|s_d|/4, (ū_c − m)/Σ_d|s_d|/4)`, where `M` and `m` are the
  max and min over `ū_c` and its `2D` face neighbours. `φ = 1` if every `s_d = 0`.
- Hence every child lies in `[m, M]`. No new extremum means positivity is preserved.
- The `2^D` children average exactly to `ū_c`.
- It is used both by ghost-fill prolongation and by the regrid transfer.
- `G ≥ 1`, as today for width 3.
- It is nonlinear, so it is not a `Stencil1D` tensor product. It needs its own kernel, chosen in
  `run_group!` (ghosts.jl:105–129) from the group's operators. Which way to carry the family
  there is TreeAMR's design call.

**Upstream acceptance.**
- Conservation: `total_mass` is conserved to round-off through ghost fill and regrid, on random
  data.
- Linear data are reproduced exactly (the limiter is inactive) in D = 1, 2, 3.
- No new extrema on step-function and random data.
- TreeHydro's entropy wave keeps an L1 rate ≥ 1.9 across a coarse-fine face.
- TreeHydro's step-9 shock crossing floors no cell with `:minmod`.

**Downstream check.** Still standing; in `PLAN.md`, AMR-4.

*AMR-5 — `workgroupsize` on `map_blocks!` (wanted, step 14).*

`map_blocks!(kernel!, fs, args...; closed=false, stored=false, workgroupsize=nothing)` passes
`workgroupsize` through to the KernelAbstractions launch; the default is unchanged. It is also on
TreeGH's list.

*AMR-6 — A device-capable boundary hook that reads the interior (later).*

This is for outflow conditions. Today the region form is CPU-only (ghosts.jl:347–356).

**Step 0.** The *(later)* item on MPI (M7), checkpoints (M9, now
TreeIOHDF5's) and point interpolation (M11) was amended in step 0.

**Step 0.** On AMR-2: TreeAMR 0.2.0 refuses `fs => (schedule, hook)` today, but by a field access
on the tuple inside `check_regrid_set!` (regrid.jl:827) — a `FieldError` at Julia 1.12 and later,
an `ErrorException` at 1.11 — rather than an `ArgumentError` saying which pair forms it takes.
Whichever way AMR-2 is answered, that refusal should be an `ArgumentError`.

**2026-10-14.** AMR-4 landed in another form, TreeAMR 0.2.1, commit
902042a (amended 2026-10-14). Until then the workaround was width 1 near
surfaces. AMR-6 landed in another form, TreeAMR 0.2.1, commit a983419
(amended 2026-10-14). Until then the workaround was Dirichlet from the
initial or analytic exterior, which is what the TOV milestones need
anyway.

**2026-10-14.** AMR-4 landed in another form, TreeAMR 0.2.1, commit 902042a: not a choice of
limiter but a property, `Operators(; prolongation=3, restriction=2, family=Conservative,
bounded=true)`, the semantics of the request with the slope fixed to MC (the rest of its
semantics in `CODE.md`, "TreeAMR"). Its commit message records what upstream assumes of this
package (quoted in `CODE.md`, "Refinement") — a design point steps 8 and 10 take up.
`test/upstream_behaviour_tests.jl` checks, in D = 1 and 2, that a surface (1 to 1e−13) refined
everywhere stays positive and within range and keeps its total, where the unbounded operator
overshoots; it moves to step 8's refinement tests. Until 2026-10-14 this was the AMR-4 probe
in `test/prerequisite_tests.jl`, retired when `TreeAMR = "0.2.1"` came to guarantee it.

AMR-6 landed in another form, TreeAMR 0.2.1, commit a983419: not a hook but an outflow face kind
(`CODE.md`, "TreeAMR"). Its probe, which checked that both outflow faces of a one-dimensional
forest copy their nearest cell into the ghosts, was retired on 2026-10-14 (`TreeAMR = "0.2.1"`
guarantees it).

**Step 5.** AMR-1's state vector over `evolved_sets(f)` and its check in
`test/scheme_tests.jl` were used from step 5.

**Step 6.** AMR-7 was added in step 6.

**Step 5.** AMR-1's downstream check was done in step 5: `test/scheme_tests.jl`, "AMR-1
downstream" (described in `CODE.md`, "TreeAMR").

**Step 6.** AMR-7 was added to `PLAN.md`, "Upstream requirements":

*AMR-7 — A device-capable boundary hook relative to the nearest owned point (later, step 14;
workaround).*

**Why.** A non-periodic case's potentials take Dirichlet data *in the field*: each ghost of `A_j`
and `Φ̃` holds the nearest evolved point's value plus the case's difference between the two
points, so that `𝔅 = curl A` in the ghosts is the case's while the level of `A` follows the
evolution. A Dirichlet `A` itself is wrong under any tableau whose explicit and implicit abscissae
differ (`CODE.md`, "Boundaries"). That hook reads the block's interior, which only TreeAMR's region
form allows, and the region form is CPU-only (ghosts.jl:893–911). AMR-6 as landed (outflow faces)
copies the nearest owned value, which is this with a zero difference.

**API.** A per-cell form that also receives the nearest owned point:
```julia
CellBoundary(Relative((xg, xr, v, δ) -> Δ))        # ghost = value at r + Δ
CellBoundary(Relative(AllVariables((xg, xr, δ) -> Δs)))
```
with `r` the ghost's index clamped, along each outward direction, to the owned range
`G+1 … G+N` (the shared high plane of a vertex-like dimension counting as a ghost).

**Semantics.** Run as a kernel on every backend, in the same phase as today's hooks (after
the copies and restrictions, before the prolongations), so the value read at `r` is the
block's own owned value.

**Upstream acceptance.** On a CPU it writes bit for bit what the equivalent region-form hook
writes; on a device, a linear field with a constant-difference condition is reproduced in the
ghosts in D = 1, 2, 3, on every centering.

**Workaround until then:** the region form, `DirichletAt` for the potentials in
`src/driver.jl`, marked `AMR-7`. Every non-periodic case therefore runs on the CPU only.

**2026-10-15.** AMR-10 was decided by Erik 2026-10-15.

**2026-10-15, step 8.** AMR-7 gained a third requirement, decided by Erik 2026-10-15 ("an outer
boundary condition needs to be applied always"):
- **The complete condition, in every fill TreeAMR makes.** A relative hook must be able to express
  the whole condition — every point beyond an outer face, the wall's rows next to another block
  included — in every fill TreeAMR makes, `fill_ghosts!`, `regrid!`'s pre-transfer fill and
  `adapt_to_initial_data!`'s, so that nothing TreeAMR reads (a prolongation's coarse source next
  to a wall, a transfer) holds a partial value. The rows next to a coarser neighbour need its
  prolongated ghosts, so either the hook runs (again) after the prolongations for those points, or
  TreeAMR runs a second boundary phase after them; and a prolongation that reads a coarse corner
  row must read the completed one, which today takes a second exchange. **Acceptance:** with a
  relative hook, one `fill_ghosts!` is the condition's fixed point — a second fill changes nothing
  bit for bit — on a two-level mesh whose coarse-fine face meets an outer face, in D = 2, 3;
  `regrid!` with the hook transfers what a complete fill would give.

**2026-10-15, step 8.** AMR-8 was added in step 8, decided by Erik 2026-10-15, "option 1":

*AMR-8 — Symmetric walls: the owned low wall filled like the high one (wanted; workaround).*

**Why.** TreeAMR's ownership is half-open: along a vertex-like dimension a block owns
`G+1 … G+N`, so at a non-periodic face the domain's high wall plane `G+N+1` belongs to nobody and
is filled like a ghost — by the hook at an outer face, by the derivation at a reflecting one, by
the clamp at an outflow one — while the low wall `G+1` is owned and evolved (TreeAMR's `CODE.md`,
"Centerings", documents and accepts this). So `𝔅` on a box's high boundary face is the case's and
on its low one the evolution's, and a closed box is not mirror-symmetric: 1.3e−4 in a 16³ blast
after three steps (measured in step 7), 1.0e−1 of a variable's scale at `t = 1/4` (step 8). The
same asymmetry is in every vertex-like set of every application with walls.

**API.** An opt-in per field set, since it writes owned points:
```julia
FieldSet{T}(forest, nvars; G, centering, walls = :half_open)   # today's behaviour, the default
FieldSet{T}(forest, nvars; G, centering, walls = :symmetric)
```

**Semantics.** Under `walls = :symmetric`, `fill_ghosts!` also fills the owned low wall `G+1` of
every vertex-like dimension at a non-periodic low face by the same rule as the high wall at the
high face of that kind:
- an **outer** face: the hook, which is handed the wall plane as the first plane of its region
  (the low region becomes `1 … G+1`);
- a **reflecting** face: the derivation — `0` for a variable odd in that dimension, the one-sided
  fold for an even one — exactly as the high wall is derived;
- an **outflow** face: the clamp, from the nearest evolved point `G+2`.

Every ghost beyond the low wall, and every point the hook or the schedule fills relative to the
nearest evolved point, then reads `G+2` along that dimension, as the high side reads `G+N`. On every
backend, in the phases the high wall is filled in today, and across ranks. The state vector is
unchanged — the wall stays an owned point; an application that wants the filled wall in its state
gathers it after the fill. A cell-like dimension has no wall and is unaffected; `:half_open` stays
bit-identical to today.

**Upstream acceptance.** In D = 1, 2, 3 and every centering with a vertex-like dimension, on a
forest closed in every dimension by each face kind, under a reflection of the domain: data
symmetric under the reflection fill symmetrically, bit for bit, both walls included; a linear field
with a constant-difference hook is reproduced on both walls; `:half_open` writes exactly what it
writes today; a device fill matches the CPU's.

**Downstream check.** `test/prerequisite_tests.jl`, "AMR-8", detects the keyword
(`hasmethod(FieldSet{Float64}, Tuple{Forest,Int}, (:walls,))`), never a version; skipped with an
`@info` until then. When it lands, the potentials are built with `walls = :symmetric`, `low_walls!`
is deleted, and the closed-box tests of `test/multid_cases_tests.jl` stay bit for bit.

**Relation to AMR-7.** AMR-7 asks for a device-capable relative hook; with AMR-8 the evolved range
it clamps into starts at `G+2` along a vertex-like dimension at a low outer face, and the low wall
is one of the points it fills. Both are needed to delete the potentials' CPU-only region form and
this package's two kernels (`low_walls!`, `outer_points!`).

**Workaround until then** (`low_walls!` and `outer_points!` in `src/driver.jl`, marked `AMR-8`):
`map_blocks!` kernels, so on every backend, reading only in-block points. The first prescribes the
owned low walls of `A₁, A₂, A₃, Φ̃` at every outer face by the mirror of the hook's high-wall rule
(the nearest evolved point plus the case's difference) — in the state vector, inside the limiter
passed as both `stage_limiter` and `step_limiter` (beside the reset), so it persists, and in each
potential's working array before every ghost fill, so every fill sees it at its own time. The
second refills every point beyond an outer face after the fill (AMR-7, above). Only faces with this
package's Dirichlet hooks; reflecting and outflow faces are TreeAMR's machinery and untouched.
The face kinds come from exported API: the block's origin against the extent, and the forest's
`periodic`, `reflecting` and `outflow` properties (TreeAMR's documented `getproperty`); the
unexported `facekind` is not needed.

**2026-10-15, step 8.** AMR-10 was added in step 8, decided by Erik 2026-10-15:

*AMR-10 — Bounded PointValue interpolation (req: step 8's ghost-fill re-measurement; steps 10,
12).*

**Why.** The matter's ghost fill will prolongate the *primitives* (`ρ`, `s`, `Yₑ`, `uⁱ = Wvⁱ`,
`Eⁱ`) and build each conserved ghost by `prim2con` with the ghost's own `B` — the curl of the
prolongated `A` — so that a ghost is an admissible state wherever its neighbours are, and its
electromagnetic energy and momentum are its own field's (step 8 measured, with conserved ghosts
bounded, 33 repaired ghost recoveries on a magnetized atmosphere across a coarse-fine face against
8 on the uniform mesh, the coarse field's energy landing in the fluid's). Primitives are point
values, so the fill needs a PointValue prolongation, and one that creates no new extremum — `ρ`
must stay positive at a stellar surface (ten orders of magnitude), `s` and `Yₑ` in their windows.
TreeAMR's `bounded = true` is the Conservative family's at order 3 or 1 only. The regrid stays
conservative (Conservative width 3, bounded, on the conserved variables), so totals are kept.

**API.**
```julia
Operators(; prolongation=w, restriction=r, family=PointValue, bounded=true)
```
accepted for every even `w ≥ 2` (`w = 2`, linear, is bounded already, and is accepted so that an
application switches widths without touching the flag, as Conservative order 1 is today), on every
centering — cell, vertex, face, edge — in `fill_ghosts!` (the prolongation, and the restriction
where a PointValue restriction interpolates rather than injects, as along a cell-like dimension,
whose fine centres do not coincide with the coarse one) and in `regrid!`'s transfer.
`bounded = false` stays bit-identical to today.

**Semantics**, per variable. Every interpolated value lies within `[m, M]`, the minimum and maximum
of the `2^D` source points that enclose the target point (the linear stencil's points), so monotone
data stay monotone and no new extremum is created. A suggested construction (TreeAMR's call):
`u = u_lin + φ (u_w − u_lin)`, with `u_lin` the multilinear interpolant from those `2^D` points,
`u_w` the width-`w` Lagrange interpolant, and `φ ∈ [0, 1]` the largest value keeping `u` in
`[m, M]` (`φ = 1` where `u_w` is in range already). Exact on linear data; of order `w` on smooth
data wherever no limiting is active; device-capable; across reflecting and outflow faces with their
parity and clamp rules.

**Upstream acceptance.** `bounded = false` bit-identical; linear data reproduced exactly in
D = 1, 2, 3 on every centering; no new extrema on step-function and random data; order `w` on a
smooth function with no extremum in the stencil; positivity: a profile dropping from 1 to 1e−13
stays positive, in the ghost fill and in the regrid.

**Downstream check.** `test/prerequisite_tests.jl`, "AMR-10": that
`Operators(; prolongation=4, restriction=4, family=PointValue, bounded=true)` is accepted (detected
by feature, never by a version; skipped with an `@info` until then — today it throws an
`ArgumentError`). When it lands: the ghost fill of the primitives on the atmosphere tube across a
coarse-fine face repairs no ghost — magnetized, against step 8's 33 with conserved ghosts — and step
8's ghost-fill table in `CODE.md` is re-measured with it.

**Workaround:** none, and none to keep. Until it lands the conserved, bounded ghost fill of step 8
runs (it is measured, and conservation does not depend on the ghost fill); it is what runs, not a
workaround, and is replaced when AMR-10 lands. The restructuring that follows is `CODE.md`'s
("Refinement", the ghost fill of the matter).

**Step 8.** AMR-8, AMR-9, AMR-10 and AMR-11 were added in step 8. AMR-4's
check (a surface refined everywhere stays positive and within range and
keeps its total) moved to `test/refinement_tests.jl` from
`test/upstream_behaviour_tests.jl` in step 8, and the matter's ghost fill
and regrid use the bounded operator since step 8. AMR-7's region-form
workaround and `outer_points!` are gone since step 8. AMR-8's workaround,
until it landed, was `low_walls!` and `outer_points!`, this package's
kernels ("Boundaries"); gone since step 8. AMR-9 had no workaround: until
it landed the state's flux across levels held to the potentials'
interpolation error; the potentials take it since step 8. AMR-10 had no
workaround: the conserved, bounded ghost fill ran until it landed; when it
landed, the matter's ghost fill took the primitives with it in step 8, at
width 2.

**Step 8.** AMR-4's check moved in step 8 to `test/refinement_tests.jl`; the matter's ghost fill
and regrid use the bounded operator since, and `test/upstream_behaviour_tests.jl`, then empty, is
gone until a landed item needs it again.

AMR-7 was amended in step 8 with two more things a relative hook must do, found when AMR-8's
workaround made a closed box mirror-symmetric bit for bit:
- **A point beyond an outer face alongside another block** — the wall's row in a corner region
  whose direction crosses a block face along one dimension and the outer face along another — must
  take `r` from the neighbour's data along the first (the block's own ghost there), not clamp it
  to the block's last owned column. The region form clamps along every outward direction, so the
  point two blocks share (the wall's row on the shared plane) came out block-dependent, which broke
  the mirror symmetry of a closed box (7.1e−6 in a 32² explosion) and made two blocks compute
  different fluxes at their common face next to the wall. The neighbour's ghost is filled by then
  only for a same-level or finer neighbour (copies and restrictions run before the hooks, the
  prolongations after), so the per-cell form should run, for those points, after the
  prolongations.
- **Under AMR-8** the evolved range along a vertex-like dimension at a low outer face is
  `G+2 … G+N`: the low wall `G+1` is then a boundary point, clamped like the high one.

**Step 8.** AMR-7's workaround, extended in step 8: after each fill of a potential, `outer_points!`
(a `map_blocks!` kernel over the stored points) refills every point beyond an outer face from the
nearest evolved point, taken across a block face along the dimensions it does not leave the domain
through, now that every ghost is filled; on a multilevel mesh a hookless `fill_ghosts!` (which
leaves those points as written) and `outer_points!` follow once more, after which a further fill
changes nothing. `regrid_state!` fills completely and gives `regrid!` no hook for the potentials;
`adapt_case!`'s criterion fills completely before reading. Measured before this: a regrid's
transfer read values 1.8e−10 off (of 1.2e−2) next to a wall and a block face; the single-pass
fill's ghosts were off by as much. Nothing TreeAMR reads is partial now; the cost is a second fill
of each potential on a multilevel mesh. Marked `AMR-7`/`AMR-8` in `src/driver.jl`.

**Step 8.** AMR-9 was added in step 8:

*AMR-9 — A flux-conservative transfer of edge sets (wanted).*

**Why.** With `B = curl A` the magnetic flux through a face is the circulation of `A` around it.
Across a coarse-fine face the coarse circulation equals the sum of the fine ones only if the coarse
`A_j` on an edge equals the mean of the two fine edges along it — which a transfer that is
conservative along the edge's own (cell-like) direction guarantees and the PointValue family, which
interpolates there, does not. Measured in step 8: on the oblique Alfvén wave over a two-level 2D
box, `Σ hᴰ 𝔅ᶻ = ∮ A · dl` around the periodic box drifts 5.8e−4 of its scale in an eighth of a
period (5.1e−17 on the uniform mesh), whatever the EMF correction does; at width 2, twice that.
The rate — the EMF correction's business — is consistent to rounding; the state is not.
`∇·𝔅 = 0` per cell is unaffected (structural).

**API.** The `Conservative` family accepted on a set with vertex-like dimensions, meaning
conservative along its cell-like dimensions and point-value along its vertex-like ones, with the
vertex-like width its own keyword:
```julia
Operators(; prolongation=3, restriction=2, family=Conservative, vertex_prolongation=4)
```
(`vertex_prolongation` even, `prolongation` odd as today; `bounded` refused here.) Or a family of
its own; the shape is TreeAMR's call.

**Semantics.** Tensor product, per dimension by its stagger: along a cell-like dimension the
conservative 1D operators (restriction the two-cell mean, prolongation of order `p` whose two
children average to the parent); along a vertex-like one injection and the width-`w` Lagrange
prolongation of PointValue. For an edge set, the line integral of `A` along every coarse edge
then equals the sum along its fine edges after a restriction, a prolongation, a ghost fill and a
regrid, so the circulation around every coarse face equals the sum around its fine faces; for a
face set, the flux through a coarse face is its fine faces' sum.

**Upstream acceptance.** On random edge data in D = 2, 3, after a ghost fill and after a regrid,
the circulation around every coarse face on a coarse-fine face, and around every coarse face a
regrid coarsened or refined, equals the sum of its fine faces' to rounding; linear data are
reproduced; a cell-centered set's `Conservative` operators are unchanged bit for bit.

**Downstream check.** `test/prerequisite_tests.jl`, "AMR-9": an edge set's `GhostSchedule`
accepts the operators above (detected by feature, never by a version; skipped with an `@info`
until then). When it lands, the potentials take it, and `test/refinement_tests.jl` asserts the
flux through the plane to rounding across levels.

**Workaround:** none needed for correctness — the flux across levels holds to the potentials'
interpolation error, and every rate to rounding.

**Step 8.** AMR-11 was added in step 8; its request stands in `PLAN.md`.

**Step 8.** AMR-7 to AMR-10 landed in TreeAMR 0.2.2, commit 624c99a (the items amended in step 8):

AMR-7 as asked: `CellBoundary(Relative(f))` and `CellBoundary(Relative(AllVariables(f)))` (their
semantics in `CODE.md`, "TreeAMR" and "Boundaries"), so that one fill — `fill_ghosts!`,
`regrid!`'s and `adapt_to_initial_data!`'s — is the condition's fixed point. `TreeAMR = "0.2.2"`
guarantees it; the probe is retired and `Relative` joins step 0's name list. Used since step 8
(`boundary_at`); the region-form hook and `outer_points!` are deleted (the workaround dropped in
step 8), and `test/refinement_tests.jl` checks the fixed point in one fill (from `NaN`-prefilled
arrays too) and that `regrid!` with the hooks transfers what a complete fill gives, bit for bit.

AMR-8 as asked: `FieldSet(…; walls = :symmetric)` has the fill write the owned low wall plane of a
vertex-like dimension at a low domain face by the high wall's rule (hook, mirrored derivation or
clamp from `G+2`). Upstream records an open item: on a refined mesh a vertex-like set is not
mirror-symmetric under either kind of wall (4.7e−5 in its test), half-open ownership at
coarse-fine faces. `TreeAMR = "0.2.2"` guarantees it; the probe is retired. Used since step 8 for
`A_j` and `Φ̃`; `low_walls!` is deleted (the workaround dropped in step 8). Its downstream check
holds: the closed-box tests of `test/multid_cases_tests.jl` stay mirror-symmetric bit for bit; a
refined closed box is not (1.1e−2, recorded in `test/refinement_tests.jl`). The owned wall the
fill writes is copied into the state by the reset (`walls_to_state!`) and has zero tendency.

AMR-9 as `Operators(; prolongation=p, restriction=2, family=Conservative, vertex_prolongation=w)`:
conservative along the cell-like dimensions, point values of even width `w` along the vertex-like
ones; a coarse edge's line integral is the sum of its fine edges' after every fill and regrid
(the rest of its semantics in `CODE.md`, "TreeAMR"). `TreeAMR = "0.2.2"` guarantees it; the probe
is retired. The potentials take it since step 8, and `test/refinement_tests.jl` asserts the flux
through the plane to rounding across levels and through a regrid, and every coarse face's flux the
sum of its fine faces' in 3D (but at an outer face: AMR-11).

AMR-10 as asked (its semantics in `CODE.md`, "TreeAMR"). `TreeAMR = "0.2.2"` guarantees it; the
probe is retired. The matter's ghost fill takes the primitives with it since step 8, at width 2
(wider ones clamp `ρ` and `s` independently: `CODE.md`, "Refinement"); its downstream check holds
— no ghost of the magnetized tube across a coarse-fine face is inadmissible (against 33 repaired
recoveries with conserved ghosts), `test/refinement_cases_tests.jl`.

**2026-10-23.** AMR-4's bounded operator is used by the matter's ghost
fill on the primitives `W` since 2026-10-23 (decided by Erik). Amended
2026-10-23 in AMR-10: the fill takes the
bounded conservative operator, AMR-4, centred on the parent, instead of
the PointValue interpolation of AMR-10 — decided by Erik; "Refinement".

**2026-10-23.** AMR-10 amended, decided by Erik: the fill now takes the bounded conservative
operator centred on the parent (AMR-4) on `W`; the PointValue operator stays the suite's width-4
control (`CODE.md`, "Refinement").

**2026-11-24.** AMR-13 proposed, with the design of "Running distributed":

*AMR-13 — The communicator verbs public (proposed).* **Why.** A distributed run combines
some host values over the ranks itself: the diagnostics' sums, a decision from the file
system or the clock. TreeAMR's own verbs do that (`commrank`, `commsize`, `allgather`,
`allgatherv`, with serial methods), but they were internal, so TreeHydro and TreeGH each
called them qualified and carried the same `rank_reduce`, `agree_any`, `agree_refusal` and
`isroot`. **API.** Either the four verbs exported, or TreeHydro's `rank_reduce` and
`agree_refusal` exported beside `mesh_mapreduce`. **Semantics.** Collective, the same result
on every rank, the serial method returning its argument and gathering nothing. **Upstream
acceptance.** The serial methods return their inputs; at 2 and 3 ranks the results are in
rank order, identical on every rank, and a rank with no blocks takes part. **Downstream
check.** The names in `test/prerequisite_tests.jl`. **Workaround:** the qualified calls.

**2026-11-25.** AMR-13 landed in TreeAMR 0.2.11 (TreeAMR's ef797d8, Erik): the four verbs,
`Communicator` and `SerialCommunicator` are `public`, not exported (their names are
generic); `communicator(forest)` and `communicator(fs)` return the forest's; `allgatherv`
refuses a non-`isbits` element type serially too. `rank_reduce` and `agree_refusal` stay the
applications' (TreeAMR records them as open). `[compat]` is `TreeAMR = "0.2.11"`;
`test/prerequisite_tests.jl` checks the six names are public and not exported, so the item
never had a probe. `src/distributed.jl` calls them qualified through `communicator`.

**2026-12-11, AMR-16 landed (step 28).** TreeAMR 0.3.9, its M25 (TreeAMR's PR 67, merged
2026-12-11, released with TreeIOHDF5 0.2.9, which saves a chart set), delivered AMR-16 on
M24's terms: `TensorField(…; basis = :chart)` or one basis per index, `SetGroup(sets...)`
checked closed under every map of the forest and against the layout, its fill, `unify!`,
stage A over the members, `regrid!`, `adapt_to_initial_data!` and its place in the state
functions; the symmetries on patches landed with the rest. Two things differ from the
request: a chart set's schedule needs no atlas (it has no glue plan, its ghosts beyond a
kinked entry being unwritten until AMR-17), and `interpolate` of a chart set on a forest of
patches is refused. One acceptance item was not tested upstream as written, a group
regridded in one `regrid!` beside an interpolated Cartesian vertex set; `regrid!` of a group
takes no hooks for its members (AMR-22). `[compat]` became `TreeAMR = "0.3.9"`, `TreeIOHDF5 =
"0.2.9"`; the probe was retired and `SetGroup` joined the prerequisite test's names. The
request as it stood (amended 2026-12-07 onto M24):

*AMR-16 — Chart components across sets and glues (req, multi-patch).*

**Why.** [Multi-patch: every patch](CODE.md#multi-patch-every-patch), "Across a
glue". The circulation of `A` along a chart edge, its electromotive force
and the matter's flux through a chart face are components in a patch's
**chart basis**, along its chart axes: the one-forms `A_a` and `EMF_a`, and
a flux whose face index `a` is a chart index. Each component has a centering
of its own, along `a`, so one field's components lie in `D` sets. A glue
between two shells of a ball exchanges a radial chart axis with a
tangential one, so the image of `A_1` here is `±A_2` there, a variable of
another set. On a glued face an edge or a face is one element of both
patches, and its number is one number up to that sign.

TreeAMR 0.3.6 has the pieces (its "Variables and their symmetries", M24): a
set's variables declared as components of a `TensorField`, the action of a
signed permutation on them (`variable_action`), and a `RotationPair`, two
sets that hold each other's images under a quarter turn. It leaves out
what this asks: the chart basis, a field's components across more sets
than a pair, and what a glue does to components. Since 0.3.5 it refuses an
edge or a face set across a glue that exchanges its axes, copied or
interpolated, with ghosts or as a unify schedule, so no staggered set of
this package builds on a ball.

**API** (exported; the names are TreeAMR's to choose).
```julia
A  = TensorField(:A, 1; basis = :chart)                 # A_a, a chart one-form
Fρ = TensorField(:Fρ, 1; basis = :chart)                # the mass flux through chart face a
FS = TensorField(:FS, 2; basis = (:cartesian, :chart))  # S_i's flux through chart face a
As = ntuple(d -> FieldSet(forest, 1; centering = edgecentered(D, d), G,
                          components = [A[d]]), D)
grp = SetGroup(As)                              # as a RotationPair, of D sets
schedules = GhostSchedule(grp, ops; atlas)      # one per set, built together
fill_ghosts!(grp, schedules; boundary = hooks)
unify!(u, sets, schedules); isunified(u, sets, schedules)   # `sets` may hold groups
statevector(sets); scatter!(sets, u); gather!(u, sets); regrid!(forest, (grp => schedules, …))
```

**Semantics.**
- **The chart basis.** A field's `basis` is `:cartesian`, `:chart`, or a
  tuple naming one for each index: a matter flux is TreeHydro's `F^{ia}`
  with its first index the conserved vector's Cartesian one and its face
  index `a` in the chart basis. Where a forest has no atlas, or a patch is
  affine and unturned, the chart axes are the Cartesian ones, and a set
  declared in the chart basis fills, unifies and regrids as the same set
  declared in the Cartesian basis, bit for bit.
- **A group** is the sets of one state that hold a field's components, on
  one forest, with one element type and backend. Under every map the
  forest applies — a mirror, a quarter or half turn, and a glue entry's
  signed permutation — each variable's image is a variable of a set of the
  group, and that set's layout is the map's image of the source set's
  (centering and ghost widths, `check_glue_layout`'s question asked of the
  group). Anything else is refused, naming the component. A `RotationPair`
  is a group of two, and a set closed under every map a group of one.
- **The rule.** At a glue entry whose map is the signed permutation `P`, a
  component goes to the one component `variable_action` gives, with its
  sign: `P` acts on the chart indices and the identity on the Cartesian
  ones (0.3.6's rule for a glue). The orientation needs no rule of its own:
  a flux is a vector index and a curl's flux an antisymmetric pair, as
  TreeAMR's `B_jk`.
- **Where a glue copies** — a turned entry, and `glue = :copy` on a
  layout whose maps join smoothly — the ghosts across are copies of the
  image set's points through the rule, and edges and corners prolongate
  and restrict through it. Under the identity map this is today's fill,
  bit for bit.
- **At a kinked entry** a chart component is no scalar, since the basis
  turns with the chart, and is not interpolated. An element on the glued
  face, the line of a patch corner included, is a point of every patch
  that holds it, and the fill and `unify!` make its copies their mean in
  stage A, each read through the rule, the mean formed as
  `x₁ + Σ (x_m − x₁)/M` so that copies that agree stay as they are. The
  ghosts beyond a kinked entry are not written by the fill until AMR-17:
  the application writes them, or the set has none (`G = 0`). A Cartesian
  set beside the group is interpolated there as today.
- **Counting.** The primary mask marks one copy of each element, and a
  fold with `primaries = true` counts each once.
- **Regridding.** `regrid!`'s guard for a set interpolated across a glue
  holds for a group: no refinement boundary at a kinked entry.
- **Ranks.** A group's sets and their bases enter `actionhash`, so a group
  declared differently on two ranks is refused on all of them.
- **Beside a symmetry.** A mirror reverses, and a turned entry turns, the
  chart axes of the patch it acts on, and the rule follows. This part may
  land after the rest: this package's reduced balls come after its full
  one.
- **Still refused:** an edge or a face set that is in no group, at a glue
  entry that exchanges its axes (0.3.5's refusal), and a group whose
  images are not its own.
- **Not asked:** chart components interpolated beyond a kinked glue
  (AMR-17); a group at a refinement boundary on a kinked glue; a map
  composed with an internal symmetry.

**Upstream acceptance.**
- On a brick cut into patches, glued as it was and with the patches' axes
  exchanged and reversed, the chart one-form `A` in its `D` edge sets and
  the flux `(Fρ, FS)` in its `D` face sets, with ghosts: the fill,
  `unify!`, `isunified`, the folds and a regrid are the brick's bit for
  bit, up to the rule's signs.
- On the seven-patch ball `(2, 1)` and on a kinked layout in 2D, an edge
  group and a face group, with `G = 0` and with ghosts: after `unify!`
  every element on a glue holds one number, up to its sign, on every patch
  holding it, at the corner lines of three and four patches too; a second
  `unify!` changes no bit; the face group's unified numbers on the two
  sides of a glue sum to zero as outward fluxes; a fold over the primaries
  counts the distinct edges.
- The same beside a Cartesian vertex set interpolated across the glues, in
  one state vector and one `regrid!` that refines the cube away from the
  glue.
- Over one, two and three ranks, and on a device.

**Downstream check.** `TensorField(:A, 1; basis = :chart)` is accepted
(`test/prerequisite_tests.jl` logs `waiting: AMR-16` until it is, since
step 27); then the ball's problem builds again, P3's claims are made again
(step 28), and rung P4 of [Every patch: the ladder](CODE.md#every-patch-the-ladder).

**Workaround:** none. Since TreeAMR 0.3.5 no staggered set of this package
builds a schedule on a ball. The annulus (rung P2) does not need it: its
glue is the identity.

**2026-12-12, AMR-22 landed (step 28).** TreeAMR 0.3.10 (TreeAMR's PR 81, released with
TreeIOHDF5 0.2.10, the first to admit it) delivered AMR-22 as asked, for a pair as for a group:
`regrid!(forest, group => (schedules, hooks); …)` fills the group before its transfers as
`fill_ghosts!(group, schedules; boundary = hooks)` does, `hooks` one hook for every member or
a tuple of one per member, a member's `nothing` taking the call's `boundary`; it refuses
`group => (nothing, hooks)`, a hooks tuple of the wrong length and a tuple as the call's
`boundary`. `regrid_pairs` then handed `A`'s group with its members' schedules and hooks
(`grouped`) in place of the members alone: the adaptive rotor (`N = 8`, `maxlevel = 1`, to
`t = 1/10`, 32 steps and 3 regrids to 64 blocks) is the members' run bit for bit.
`[compat]` became `TreeAMR = "0.3.10"` (TreeIOHDF5 0.2.10 follows, 0.2.9 admitting
TreeAMR only to 0.3.9); the probe was retired. A layout still refuses refinement until
rung P5. The request as it stood:

*AMR-22 — A group's members' hooks in `regrid!` (wanted).*

**Why.** Step 28 found it. Every fill applies the complete outer boundary
condition ("Sharp edges"): `regrid!` fills each set before its transfer with
the set's own hook, `fs => (schedule, hook)`, so that a prolongation beside
an outer face reads the condition's ghosts. TreeAMR 0.3.9 takes a
`SetGroup` as `group => schedules`, one schedule per member, and fills the
group before its transfers with the call's single `boundary` alone. `A`'s
chart members each have their own hook (the potentials' Dirichlet data, the
prescribed walls), so a group's regrid would fill them without it. A brick
regrids `A`'s members as sets alone, which TreeAMR allows there (a member's
schedule refuses a fill alone only where the group has a stage A, at a
kinked glue); a layout does not regrid until rung P5, whose balls refine the
cube and need the group form, their sphere an outer face.

**API.** `regrid!(forest, group => (schedules, hooks); …)`, `hooks` a tuple of
one hook per member (or one for all), as `fill_ghosts!(group, schedules;
boundary = hooks)` takes them.

**Semantics.** The group's fill before its transfers is `fill_ghosts!(group,
schedules; boundary = hooks)`; everything else as `group => schedules`.

**Upstream acceptance.** A group of two edge sets with different Dirichlet
hooks on a brick with an outer face, regridded as a group with its hooks
and member by member with theirs: every stored point equal to the bit.

**Downstream check.** `test/prerequisite_tests.jl` probes the form (refused,
`waiting: AMR-22`); then `regrid_pairs` hands `A`'s group with its members'
hooks, and rung P5 refines a ball.

**Workaround:** on a brick, `A`'s members regridded alone with their hooks
(`regrid_pairs`); none on a layout, which refuses refinement until P5.

**2026-12-14, AMR-23 landed (step 29a).** Found in step 29, amended after a review against
TreeAMR's source, and delivered by TreeAMR's PR 89 (merged at 18c3588, released as TreeAMR
0.3.12, registered on 2026-12-14 (General#180507, the tree of TreeAMR's 1fbbcd1), with
TreeIOHDF5 0.2.12 the same day, the first to admit it (General#180521)), as the amended
request asked, for a
`RotationPair` as for a group: in the several-set `adapt_to_initial_data!` an element `group
=> operators`, `group => (operators, hooks)` or `group => nothing`, the criterion handed the
group itself in its slot, a member's `nothing` hook taking `boundary`, one callback for every
member or one each, and a tuple as the call's `boundary` refused. `adapt_case!` on a layout
(`adapt_case_layout!`) then hands `A`'s group with its members' hooks, its initial data the
hooks' own callbacks at the mapped positions (`A_d` a circulation on a curved patch), and
`evolve!` lifted its refusal of `maxlevel > 0` on a layout. `[compat]` became `TreeAMR =
"0.3.12"`, `TreeIOHDF5 = "0.2.12"`, in the package and `TreeAMR = "0.3.12"` in `coupled/`; the
probe was retired. The request as it stood:

*AMR-23 — A group in the several-set initial adaptation (wanted).*

**Why.** Step 29 found it (rung P5). `evolve!` with `maxlevel > 0` adapts the
mesh to the case's data before it writes the initial state (`adapt_case!`), every
set of the problem in one cycle of TreeAMR's several-set
`adapt_to_initial_data!(pairs; initial, flags, …)`, each element `fs =>
operators` or `fs => (operators, hook)` with a `FieldSet`. On a forest of patches
with a kinked glue that exchanges axes — every ball — `A`'s members are a chart group
(AMR-16), and a member alone is refused there (`ArgumentError: face (2, 2, 1) is
glued to face (4, 1, 1) with axis 2 of patch 2 onto axis 1 of patch 4, and this set
is vertex-centered along the one and cell-centered along the other …`); the group
itself is refused as an element (`the several-set form takes fs => …`). The one-set
form takes a group (`adapt_to_initial_data!(group, operators; initial, …)`), and
`regrid!` takes one with its members' hooks since AMR-22, so the cycle has
everything but the element.

**API.** In `adapt_to_initial_data!(pairs::Tuple; initial, flag, flags, buffer,
maxpasses, boundary, atlas)` an element `group::SetGroup => operators` or `group
=> (operators, hooks)`, `hooks` one per member as `regrid!` takes them, or `group =>
nothing`. Its `initial` entry is one callback for every member or a tuple of one per
member, as the one-set group form takes it (`WithPatch` among the forms, as
`fill_by_coordinates!` takes it), and `nothing` for `group => nothing`. The returned
schedules hold the group's tuple in its place. Optional, for the same cost: a
`RotationPair` element alike (`pair => operators`), which the several-set form refuses
as it refuses a group while `adapt_members!` and `regrid!` already treat the two alike,
so that a ball with a rotating seam could later run adaptively without a request.

**Semantics.** The group is filled with its callbacks, member by member, and its
ghosts as `fill_ghosts!(group, schedules; boundary = hooks)` fills them (its schedules
`GhostSchedule(group, operators; atlas)`), and regridded with the other elements in
one `regrid!` per pass, as an element `group => (schedules, hooks)` is. A member whose
hook is `nothing` takes the call's `boundary`, as AMR-22 settled for `regrid!`, so that
no member reaches `fill_ghosts!(group, …)` without one. `group => nothing`, with
`nothing` as its `initial`, resizes the members only, as `fs => nothing` does. The
criterion (`flags = sets -> …`) receives the `SetGroup` itself in the group's slot,
not its members spread (as TreeAMR's tuple forms of the state functions spread them,
`member_sets`): slot `i` is element `i`, in the order of `initial` and of the returned
schedules, and the group's slot is what the one-set group form's `flags` receives. The
cycle's `regrid!` runs without transfer, so a group's hooks never run inside it: they
act in the cycle's own fills, the one before the criterion and the final one. On a
forest whose glues exchange no axes (a brick) each member gets what the member alone
as an element would, bit for bit; across a turned glue that copies they differ, a
member's ghost read from the member the glue carries it onto where a set alone reads
from itself.

**Upstream acceptance.** On the seven-patch ball an edge group beside a cell set,
adapted with a criterion of the block's position alone (or of the cell set's data,
the group runs given the same flags): the converged mesh and every member's data the
one-set group form's and the cell set's alone, bit for bit; on a brick the group
element bit for bit its members as elements. The hooks, as AMR-22's acceptance had
them: a criterion that reads a ghost beyond the outer sphere that the members' hooks
write, with one member's hook `nothing` to cover the fallback to `boundary`; and the
negative control, without the hooks, in which the `NaN` those ghosts hold reaches the
criterion.

**Downstream check.** `test/prerequisite_tests.jl`'s testset "AMR-23" adapts `A`'s
group on the ball and logs `waiting: AMR-23` while TreeAMR refuses it. When it lands,
`adapt_case!` hands `A`'s group with its hooks and maps the initial data's positions
through the atlas (`WithPatch`), `evolve!` lifts its refusal of `maxlevel > 0` on a
layout, and `test/ball_tests.jl` gains an adaptive blast on a ball whose cube refines.

**Workaround:** none: an adaptive run on a layout is refused, naming AMR-23. A
static mesh (`refine`, `tov_boxes!` with its layout) and a script's regrid
(`regrid_state!`, the coupled script's) refine a ball's cube today.

#### AMR-24 — A CPU launch in a workgroup the kernel can run (landed in TreeAMR 0.4.1)

**2026-12-16.** Found moving to TreeAMR 0.4 and requested as below; Erik decided the same
day that the workaround goes into this package's tests, specs and scripts and the fix
into TreeAMR as 0.4.1. **2026-12-17:** landed in TreeAMR 0.4.1 (eschnett/TreeAMR.jl#95),
which caps every CPU launch by owner at 64 work-items a workgroup
(`TREEAMR_CPU_WORKGROUP` changes it at load time). Checked against this package by the
session that made it: `tabulated_tov_tests.jl` and `neutrino_star_tests.jl`, without
forced bounds checks, with DD2 and PoCL's own limit raised to 4096, 310 of 310 in 1005 s
at four threads on a Symmetry node. `[compat]` took `TreeAMR = "0.4.1"` and TreeIOHDF5
0.2.14, its first release to admit 0.4.1, and the workaround came out. The request as it stood:

**Why** (as requested). On the CPU, TreeAMR 0.4 launches a block as one workgroup, up to the kernel's
own cap as PoCL reports it, in slabs where the block is over it ("The CPU backend" in
TreeAMR's `CODE.md`). The tabulated star's stage solve, `ohm_kernel!` (`stage_solve!`'s
`map_blocks!` over `U`, ten variables, blocks of 8³), compiled without forced bounds
checks, crashes there: PoCL reports a cap of 166 work-items for it, TreeAMR launches slabs
of 128 (8×8×2), and 75 launches run before the 76th dies, `SIGSEGV` or `SIGBUS` with the
bit pattern of a `Float64` as the faulting address, at one thread and at four, on Apple's
M3 and on a Trillium node; a cell that takes a deeper branch of the solve, presumably,
needs more than the cap allows for. With PoCL's device limit `POCL_MAX_WORK_GROUP_SIZE`
at 64 it runs and the tabulated tests pass; at 128, 256 and 512 it crashes.
Bounds-checked it runs at the default size, and every other kernel runs at its own. So
PoCL's reported cap is more than this kernel can hold.

**API.** None new: TreeAMR's CPU launch (`launch_by_slab!`) does not hand a heavy kernel
workgroups as large as PoCL's reported cap, so that every kernel runs at the size the
launch picks. This is being made as TreeAMR 0.4.1 **(open)**. The bug in PoCL's cap goes
to KernelAbstractions or PoCL, with this kernel as its reproducer (the tabulated
star's `evolve!` in `test/tabulated_tov_tests.jl`, with `POCL_MAX_WORK_GROUP_SIZE` set
above 128).

**Semantics.** The launch's result is unchanged by the bound: a block in several
workgroups is the same block, as `launch_by_slab!` already makes it when a kernel's cap is
below the block.

**Upstream acceptance.** A kernel with a large private frame (enough to spill, as a
tabulated EOS's inlined interpolation does) launched over a block larger than the bound
runs, and its result is the result at one workgroup per item.

**Downstream check.** `test/tabulated_tov_tests.jl` and `test/neutrino_star_tests.jl`
run with the workaround removed. Until then `test/runtests.jl`, `coupled/runtests.jl` and
`bin/tables.jl` (which every script that reads a table includes) set
`POCL_MAX_WORK_GROUP_SIZE = 64` before any kernel runs, unless it is set already; marked
AMR-24. It has no probe: a crash cannot be tried in a testset.

#### AMR-25 — A CPU workgroup a large kernel compiles in (landed in TreeAMR 0.4.5)

**2026-12-30.** Found by the coupled suite on pull request 52, whose tabulated tests did not finish
under TreeAMR 0.4.4, and requested as below; Erik held the pull request for it. The same day it
landed in TreeAMR 0.4.5 (eschnett/TreeAMR.jl#109), without the keyword: the cause is not the size
but the shape. PoCL does not finish compiling a heavy kernel in a workgroup whose last extent over 1
is 2 (of 34 shapes compiled there, exactly those), so TreeAMR takes one row where it would have
taken two. `[compat]` took `TreeAMR = "0.4.5"`. The request as it stood:

**Why** (as requested). TreeAMR 0.4.4 cuts a block into workgroups that divide it, so that no
launch has a partial one: at the cap of 64 a block of `20³` goes in slabs of 40
(20×2) where 0.4.3 took 60 (20×3), and one of `10³` in 50 (10×5), not 60. PoCL
compiles a kernel for its workgroup's size, and at 40 the tabulated star's
initial state (`cell_average_kernel!` with DD2, `N = 20`, `Float64`) does not
compile in a useful time on Symmetry's AMD nodes (EPYC 7543, AVX2): not in 50
minutes from an empty cache, nor in the two hours of the coupled suite, where
nearly all of the time is in one function of LLVM's SLP vectorizer
(`BoUpSLP::isGatherShuffledSingleRegisterEntry`). Under 0.4.3, everything else
the same, the set-up takes 131 s from an empty cache (job 659583; at `N = 10`
175 s, and 189 under 0.4.4). The coupled suite's tabulated tests are the only
ones that need it; the gate and the full tier pass under 0.4.4.

**API.** A keyword of `map_blocks!` and `launch_by_owner!` that bounds the CPU
workgroup for one launch (`cpu_workgroup`, the default today's cap), or a
default rule that avoids the case.

**Semantics.** The workgroup is the largest leading slab that divides the block
within the bound: thread count and number of blocks still do not enter, so the
bits stay what 0.4.4 promises. A device ignores it.

**Upstream acceptance.** A launch with a bound of one line of a block runs in
workgroups of that line, gives the same bits at one thread and at four, and
without the keyword nothing changes.

**Downstream check.** The coupled suite's `tabulated_tests` pass on an AVX2
node from an empty PoCL cache.

**Not known**: which other sizes compile. `TREEAMR_CPU_WORKGROUP`, read at load
time, bounds every kernel's workgroup, so a run at 20 would tell whether one
line of the block does; it would also make every other kernel's groups smaller.

**Workaround:** none in the code. The coupled suite's tabulated tests run under
TreeAMR 0.4.3.

#### AMR-18 — Interpolation across a glue without negative weights (landed in TreeAMR 0.4.3)

*2026-12-24, landed* (TreeAMR's pull request 102), adopted in step 31. Asked for as a wish in
step 28, for the matter, with the value clamped into its bracket; made a requirement on
2026-12-23 by the optical depth, and changed to weights that are not negative, which Erik took.

**Why.** A patch's cell centres end half a cell short of its faces, so a ghost
across a glue can lie past the last of them, where even the stencil of width 2
extrapolates, with a negative weight. The optical depth's sweep takes a minimum
over the neighbours: where a ghost falls as its source rises, a disturbance goes
round between two patches for ever. On `SevenPatchBall(1, 3, (2, 1))` at `N = 8`,
with 10% noise on the opacity, 28 of 30 media that fill the ball never settled at
`Float64`, nor 28 of 30 stars in the cube with a thin atmosphere; the changes from
one sweep to the next reached twice the value itself. On a larger ball the usual end
is a flicker of a few last digits, which `Float64`'s tolerance of `10⁻¹⁰` hides and
`Float32` cannot resolve: DD2's hot star with neutrinos failed so on an H200. Smooth
data converge, and so does a brick always, a refined one too (48 of 48).

**API.** `Operators(…; glue = 2, glue_positive = true)`, `false` by default and
refused for a wider `glue`, whose weights are negative between the points too.

**Semantics.** Along each dimension where the ghost lies past the last centre, the
nearest centre alone with weight 1; linear between centres as before, bit for bit.
Every weight is at least zero and they sum to one, so a sweep is monotone, reaches an
exact fixed point from `τ = 0`, and never enlarges a difference. The ghosts concerned,
most of those nearest a glue, are first order.

**Why not the value clamped into its bracket**, which this request first asked for:
it bounds a ghost and is not monotone. TreeAMR's measurement: 441 of 480 noisy media
settled with the clamp, all 480 with the keyword.

**Not for the matter.** A first-order ghost beside every glue would cost it about an order
there (not measured), so `U`, `W` and `Nν` keep the extrapolating stencil and their floors:
`W`'s into the EOS's window (`kinked_floor_kernel!`), `Nν`'s at zero (`kinked_positive!`),
since a surface, a shock or a front crossing a glue hands them a new extremum. A
second-order stencil without negative weights, between the target block's last cell and the
patch across, would serve them **(later)**. *(Measured in step 32: "Multi-patch domains".)*

**Downstream check.** `test/neutrino_ball_tests.jl`: noisy media across the glues of the
five-patch disk and the seven-patch ball reach a fixed point to the last bit, at both types,
and from a random start no change grows; with the extrapolating weights both fail.

### TreeGeneralizedHarmonic

**Undated.** GH-4's verbs were `gh_*` names, and "the coupled driver lives
here". The paragraph on TreeGH's CFL factor under an SSP3 explicit tableau
was amended with `PLAN.md`.

**Undated.** GH-0 as first written: the step-8 branches, with tip `claude/step-8f-matrix` (47
commits ahead), widen `GHProblem`, `gh_rhs_kernel!` and `evolve!`:
- `accounting`, `target`, `fits`, `t_target`;
- the stage limiter;
- an `INT = :fitted` interior.

**Undated.** GH-5 as requested (wanted, step 10), kept for TreeGH's reference:

*GH-5 — Ghost width `≥ q/2 + 1`.*

- Relax `all(g -> g == q ÷ 2 + 1, U.G)` (evolution.jl:540–546) to `≥`.
- Add a `G` keyword to `evolve!` (driver.jl:243).

The survey found every kernel offsets by `Val(G)` and every stencil reach comes from the weights,
so this is a check change plus a test. It lets a 4th-order vertex→cell interpolation reach every
stored cell of a `G = 3` matter set.

**2026-09-25.** GH-2's Julia floor was settled on 2026-09-25: every Tree* package's floor is 1.11,
so TreeGH's pin to 1.11 no longer constrains TreeGRRMHD, and TreeGH is an ordinary dependency
rather than a weak one behind `TreeGRRMHDTreeGHExt` (CODE.md "Julia version").

**2026-10-05.** TreeGH's `W` became the sixth `Val` of its kernel (GH-3's `Val(HASMATTER)` would
be the seventh).

**Step 0.** GH-0 landed by inspection: TreeGH's `main` (fbfd416, 2026-10-09) has
`accounting`, `t_target`, the `:fitted` interior and the stage limiter, and its `CLAUDE.md` records
steps 8a–8f as done. The suite cannot check it until TreeGH is a dependency.

GH-2 was amended in step 0: TreeGH 0.1.0 is on the registered TreeAMR 0.2, which settles the part
about TreeAMR features being in a released TreeAMR. Its workaround was amended in step 0: it was
"CI adds TreeGH and KorzynskiSpin".

**2026-10-15.** GH-2 amended: TreeGRRMHD's floor is now 1.13, above TreeGH's 1.11, which still
does not constrain it; nothing is asked of TreeGH.

**2026-10-16.** GH-2 amended: every Tree* package's floor is now 1.13 (Erik's decision).

**2026-11-06.** The section was amended from the decisions of 2026-11-05
in The coupling contract: every item is step 11's now, GH-1 and GH-3 are
adapters supplied by the producer, and GH-5 is withdrawn (2026-11-06).

GH-0 amended: it was step 10's, which no longer reads TreeGH.

GH-2 amended: it was step 10's. TreeGH is no longer a dependency of this package (`CODE.md`, "The
coupling contract").

GH-4 amended: the verbs are TreeGH's own under names this package shares, decided by Erik
2026-11-05, and a script calls them, not a driver here (`CODE.md`, "The coupling contract"). They
were `gh_fill_ghosts!`, `gh_rhs_prepared!`, `gh_rhs!`, `gh_max_speed`, `gh_step_limit!` and
`gh_stage_limit!`, exported, and "the coupled driver lives here". The names module-qualified were
decided; the signatures stay proposed. The bullet on `CODE.md`'s step-11 sketch ("Two scripts")
was added 2026-11-06.

GH-1 rewritten 2026-11-06 (see 2026-11-08 for the earlier forms); GH-3 amended 2026-11-06 (see
2026-11-08).

GH-5 withdrawn 2026-11-06: how the metric reaches the outermost ghost layer of a `G = 3` cell set
was then TreeGH's own choice behind GH-1.

**2026-11-08.** Amended, the contract redesigned by Erik (`CODE.md`, "The coupling contract"):
both adapters answer at TreeGH's owned vertices, in 3+1 variables, and every conversion between
centerings is this package's.

GH-1 rewritten: the metric crosses at TreeGH's owned vertices. From 2026-11-06 to 2026-11-08 the
request was a `FourMetric` adapter answering `g_ab`, alone or with `∂_c g_ab`, at every point of
any of this package's sets, ghosts included, TreeGH interpolating, 4th order in the outermost ghost layer of a `G = 3` cell set; before that, `NC`,
`unpack_sym4` and `pack_sym10` under public names, `U.work`'s layout and
`vertex_state_at(work, idx, b, inv_h, Val(q)) -> (h, Π, ∂h)`, so that this package could decode
and interpolate (the table's summary: "was `g_ab` at this package's points, before that step 10's
public vertex metric"). TreeGH's layout stays private.

The request as rewritten: **What.** `(α, β^i, γ_ij, K_ij)` at TreeGH's owned vertices, from an
adapter built from its prepared state and bound to this package's vertex set `Mv` (`CODE.md`,
"Metric at cells, faces and edges").

GH-1 landed 2026-11-08, TreeGH's PR 25, 61bcb75, as `ADMMetric` (its API and semantics in
`CODE.md`, "TreeGeneralizedHarmonic" and "The coupling contract"; TreeGH's `CODE.md`, "The coupling
contract with TreeGRRMHD"). **Upstream acceptance** (TreeGH's, in its PR 25: 17 claims in
`admvars_tests.jl`).
- On a two-level Kerr-Schild mesh at `N = 10`, the adapter is `adm_vars` bit for bit at every
  owned vertex, after its own scatter and fill.
- Inside a consumer's `map_blocks!` over a `G = 4` vertex set the metric is the host's bit for
  bit, and `K` agrees to 5.6 eps of its largest value.
- Refusals; no allocation; `Adapt` reaches both arrays. Metal at `Float32` agrees with the CPU
  to 0.76 eps (`K` 36 eps). Not yet run: an H200.

**Downstream check** (step 10 for this package's side, step 11 for TreeGH's). Step 10's sampled
ADM adapter of a SpacetimeMetrics metric, in `ADMMetric`'s form, is the reference: through `Mv`
and this package's interpolation, `g` and `∂g` converge at 4th order against `dmetric` at every
point of every centering, the outermost ghost layer of a `G = 3` cell set included. (The step-11
half stands in `PLAN.md`, GH-1.)

GH-3 amended, the contract redesigned by Erik (`CODE.md`, "The coupling contract"): the adapter
returns `(ρ, S_i, S_ij)` and TreeGH assembles `T_ab` with its own metric. From 2026-11-06 to
2026-11-08 it returned the covariant `T_ab`; before that the input was a vertex-centered `Tsrc`
field set — 10 components, `G = 0`, packed as in `NC` — that this package wrote before each
right-hand side and that TreeGH's rebuilds carried. The kernel term, the monitors and the
acceptance are otherwise unchanged.

GH-5 amended 2026-11-08: since then how the metric reaches the outermost ghost layer is this
package's: the interpolation reads its own vertex set `Mv`, which has `G = 4`, and TreeGH's ghost
width does not enter the contract; not needed since then.

**Undated, step 11.** The GH CFL factor under SSP3(4,3,3)'s explicit part is measured in step 11.
It replaces the former upstream item.

**2026-11-10.** GH-3 (79ad132) and GH-4 (0cd5f00) found landed on TreeGH's `main` (c7bb895,
0.1.1, unregistered); GH-4's regrid pieces (`flags`, `regrid_pairs`, `rebuild`) and
`constraint_norms(p, u, t)` are not built, and step 11 requests them as GH-7 (decided by Erik
2026-11-10, with a workaround composed from TreeGH's exports meanwhile). The two requests as
`PLAN.md` gave them:

> ### GH-3 — Matter input (req, step 11)
>
> The adapter returns `(ρ, S_i, S_ij)` and TreeGH assembles `T_ab` with its own metric (`CODE.md`,
> "The coupling contract").
>
> **API** (proposed; the verbs are GH-4's; TreeGH's `CODE.md` has the same form).
> ```julia
> TreeGH.rhs!(du, p::GHProblem, t; matter = nothing)
> at = matter(U::FieldSet)          # bound to TreeGH's vertex set
> (; ρ, S, Sij) = at(n, b)          # at an owned vertex
> ```
>
> **The `matter` argument.**
> - `nothing`, or an adapter that, bound to TreeGH's vertex set, returns at an owned vertex `ρ`,
>   `S::SVector{3,T}` and a symmetric `Sij::SMatrix{3,3,T}`: `ρ = n^a n^b T_ab`,
>   `S_i = −γ_i^a n^b T_ab`, `S_ij = γ_i^a γ_j^b T_ab`, covariant, not densitized, in `G = c = 1`
>   and the metric's length unit.
> - TreeGH calls it at its owned vertices only and never stores it; whether the provider computes
>   per call or stores is the provider's choice.
> - It adds a seventh `Val`, `Val(HASMATTER)` with `HASMATTER = matter !== nothing` (`W` became
>   the sixth). With `false`, the kernel is bit-identical to today.
>
> **Kernel.** With the head's `α`, `β^i`, `γ^ij`:
> ```
> T_tt = α² ρ − 2α β^i S_i + β^i β^j S_ij
> T_ti = −α S_i + β^j S_ij
> T_ij = S_ij
> T    = γ^ij S_ij − ρ
> msrc += 16π · α · sqrtγ · pack_sym10(T_ab − g_ab · T / 2)
> ```
> - `∂ₜh` is unchanged. Inside an interior layer the term is weighted by `w`, like the rest of `F`.
> - The coefficient follows from notes/formulation.md §1–2. `R^H_ab = 8π(T_ab − ½g_abT)` makes
>   `S0 → S0 − 16πT̄_ab`, and the source enters as `−α√γ S0`.
> - The adapter runs inside TreeGH's hottest kernel: it must be device-clean, and on the CPU it
>   is called once per SIMD lane (TreeGH's `CODE.md`).
>
> **Monitors.**
> - `adm_constraint!` subtracts `16πρ` from `ℋ` and `8πS_i` from `ℳ_i` directly.
> - The `∂ₜ∂ₜg` reconstruction inside `adm_constraint_kernel!` includes the matter term.
> - `gh_constraint!` is unchanged.
>
> **Lifecycle.** Nothing to carry: `matter` is an argument of each call, and the caller builds
> it from its own prepared state, after a regrid as before it.
>
> **Upstream acceptance.**
> - `HASMATTER = false` is bit-identical to today.
> - A static non-vacuum test metric: pass as `matter` the projections `(ρ, S_i, S_ij)` of
>   `G_ab/8π` from SpacetimeMetrics' `EinsteinTensor` at each vertex, and freeze `H = −Γ[g]`.
>   - The RHS then vanishes at order `q` under refinement.
>   - The matter-corrected `ℋ` and `ℳ_i` vanish at order `q`, and do not without the matter
>     terms.
>
> **Downstream check.** The same test with TreeGRRMHD's `(ρ, S_i, S_ij)` from a TOV star
> (step 11).

> ### GH-4 — RHS and limiters callable from an external integrator (req, step 11)
>
> The verbs are TreeGH's own under names this package shares, and a script calls them, not a
> driver here (`CODE.md`, "The coupling contract").
>
> **API** (the names module-qualified; the signatures proposed).
> ```julia
> TreeGH.prepare!(p::GHProblem, u::AbstractVector, t)  # scatter!(p.U, u) and the fill gh_rhs! does
>                                                      # today; returns the prepared state (GH-1)
> TreeGH.rhs!(du::AbstractVector, p::GHProblem, t; matter = nothing)
>                                                      # kernel launch only; precondition: prepare!
>                                                      # at (u, t); `matter` is GH-3's
> TreeGH.max_speed(p::GHProblem, u::AbstractVector, t) # today's unexported max_speed_of
> TreeGH.step_limit!(u::AbstractVector, p, t)          # integrator-free gh_step_limiter!
> TreeGH.stage_limit!(u::AbstractVector, p, t)         # integrator-free gh_stage_limiter!
> gh_rhs!(du, u, p, t)   # unchanged: prepare!(p, u, t); rhs!(du, p, t)
> ```
>
> **Semantics.**
> - Declared `public`, not exported (proposed): this package declares the same names, and a
>   script that loads both qualifies them.
> - `u` and `du` may be contiguous segment views (`stateview`, AMR-1).
> - `evolve!` should be a composition of public functions. Name any piece that is still inlined:
>   - the per-chunk `dt`/steps;
>   - the rebuild after `regrid!`;
>   - the buffer width;
>   - the initial fill;
>   - the record.
>
>   Several are already exported: `indicator_flags`, `GHProblem`, `fill_exact!`, `dirichlet`,
>   `constraint_norms` and `adm_constraint!`.
> - `CODE.md`'s step-11 sketch ("Two scripts") calls these pieces as
>   `TreeGH.GHProblem(forest, case; q)` (building its own vertex set on a given forest),
>   `TreeGH.evolved_sets`, `TreeGH.initial_state!` (`fill_exact!` into a segment), `TreeGH.flags`
>   (`indicator_flags`), `TreeGH.regrid_pairs` (`U => schedule`) and `TreeGH.rebuild`. The names
>   are proposed; what the script needs is that each piece exists and takes a segment.
>
> **Upstream acceptance.**
> - `gh_rhs!` is bit-identical to today.
> - `TreeGH.prepare!` and `TreeGH.rhs!` on a segment of a two-set state vector equal `gh_rhs!` on
>   a standalone vector.
> - The limiters on a segment equal the SciML-hook versions.

**2026-12-19.** GH-7 and GH-11 found landed in TreeGH 0.1.4 (its PR 56, merged as
0f5abe8 and tagged `v0.1.4`, not registered; the gate on Symmetry passed on the PR's head,
05468d7, job 644126), reported by the TreeGH session and checked against its `main`. The
coupled environment takes it through `[sources]` at `main`, as before. Where TreeGH departs
from the requests: `regrid_pairs` leaves out `diag` and a sampled `Hsrc`, which GH-7 named
`=> nothing`, since `rebuild` makes them anew and `evolve!` never moved them; `regrid_pairs`
carries the hook with the set; `constraint_norms(p, u, t)` runs `gh_constraint!` as well, as
the workaround does; `GHProblem(forest, case)` defaults `ops` to TreeGH's interface-order
rule; the cube's `ADMMetric` is the brick's to rounding, not bit for bit, as the request
rewritten on 2026-12-18 already said. `coupled/gh7.jl` stays until the coupled script calls
the verbs. The two requests as `CODE.md` last gave them:

> ### GH-7 — The regrid verbs and the constraint norms of a segment (wanted; workaround)
>
> What a coupled script needs beyond GH-4 to regrid TreeGH's set together
> with this package's in one `regrid!`, and to monitor the constraints of a
> segment. TreeGH's `CODE.md` ("The verbs (GH-4)") lists them as not built.
>
> **API** (module-qualified, `public`, not exported; the names are this
> package's, so that the script reads the same for both packages).
> ```julia
> TreeGH.flags(p::GHProblem, u, t; buffer = 0, travel = 0) -> flags
>                      # gh_indicator!(p, u, t; buffer, travel) on a segment `u`
> TreeGH.regrid_pairs(p::GHProblem, t) -> Tuple
>                      # (p.U => (p.schedule, dirichlet(p.case, t)),) and every other set of
>                      # `p` that lives on the forest, `=> nothing`
> TreeGH.rebuild(p::GHProblem, t) -> GHProblem
>                      # after `regrid!`: a new GhostSchedule with `p`'s operators, `Hsrc`
>                      # resampled, `diag` reallocated, every keyword of `p` carried over
> TreeGH.constraint_norms(p::GHProblem, u, t; matter = nothing, mask = …) -> NamedTuple
>                      # adm_constraint!(p, u, t; mask, matter), then constraint_norms(p)
> ```
>
> **Semantics.**
> - `flags` and `constraint_norms` scatter `u` (a contiguous segment, as for
>   GH-4) and so invalidate a preceding `prepare!`, like every monitor.
> - `regrid_pairs` returns pairs for TreeAMR's `regrid!` over several sets:
>   the caller concatenates them with this package's and calls `regrid!`
>   once. The hook is the one `evolve!`'s `regrid_mesh` passes today.
> - `rebuild` is `regrid_mesh`'s rebuild without the `regrid!`, the
>   `statevector` and the limiter, which the script does over every set. It
>   does not run `stage_limit!`: the script does, on the gathered segment.
>
> **Upstream acceptance.**
> - `evolve!`'s regrid, rewritten as `flags`, `regrid!` over
>   `regrid_pairs`, `rebuild`, `statevector`, `gather!` and `stage_limit!`,
>   is bit-identical to today's on a refined hole fixture.
> - On a segment of a two-set state vector, each verb equals the standalone
>   call.
>
> **Downstream check** (in `coupled/`). The script's regrid branch, with
> TreeGH's verbs in place of the workaround, is bit-identical to the
> workaround's.
>
> **Workaround** (marked `GH-7` in `coupled/gh7.jl`): the four composed in
> the script from TreeGH's exports (`gh_indicator!`, `dirichlet`,
> `GHProblem(U, schedule, case; q)`, `GhostSchedule`, `adm_constraint!`,
> `constraint_norms(p)`), reading `GHProblem`'s fields `U`, `schedule` and
> `case`.

> ### GH-11 — The coupling on a ball (req)
>
> What the coupled script calls on TreeGH's cube and shells ([The coupled
> script on a ball](CODE.md#the-coupled-script-on-a-ball)), for [Multi-patch
> domains](CODE.md#multi-patch-domains). TreeGH's `evolve!` runs on the ball (TreeGH's
> `CODE.md`, "The cube and the shells"): its right-hand side with the matter
> adapter in its kernel, the step's spacing, every gauge source, the constraint
> monitors, the regrid with the atlas and the checkpoints. What a coupled script
> calls in its place is not built there: the problem on the script's forest,
> `ADMMetric` in the shells, GH-7's verbs and GH-9's start. This item says which
> pieces the contract needs, and in what form.
>
> **API** (module-qualified and `public`, as GH-4's and GH-7's).
> ```julia
> gh = TreeGH.GHProblem(forest, case; q, layout)   # on the script's forest of patches
> adm = TreeGH.ADMMetric(TreeGH.prepare!(gh, ug, t)); at = adm(Mv)
>                      # `at(n, b)` at an owned vertex of any block
> TreeGH.rhs!(dug, gh, t; matter)          # `matter(gh.U)` called on every patch
> TreeGH.dt_spacing(gh) -> T               # the spacing `Δt = cfl · spacing / max_speed` is of
> TreeGH.flags(gh, u, t; …), TreeGH.regrid_pairs(gh, t), TreeGH.rebuild(gh, t)   # GH-7's
> TreeGH.constraint_norms(gh, u, t; matter)                                      # GH-7's
> TreeGH.initial_state!(ug, gh, adm, t)    # GH-9's start from 3+1 data
> ```
>
> **Semantics.**
> - **`GHProblem` on a given forest** builds its vertex set and schedule on
>   the script's forest, with the layout as the schedule's atlas and the
>   sphere's hook, as `ball_problem` does on a forest of its own and as GH-4's
>   brick form does. *Not built:* `ball_problem` makes its own forest, and the
>   brick's set is made inside `evolve!`.
> - **`ADMMetric` on the cube** binds to a vertex set on the
>   same forest and answers at the owned vertices of the cube's blocks, both
>   planes of a glued face included, with the brick's accuracy: `α`, `β`, `γ`
>   the decoded state, `K` at order `q` from the cube's stencil in physical
>   units, reading TreeGH's interpolated ghosts beyond the glue. *Right by
>   construction* (`p.spacings` is the cube's physical spacing), untested.
> - **`ADMMetric` in the shells** answers at the owned vertices
>   of every other block too, in Cartesian components, `K` from the shell's
>   own stencil through the chain rule. The copies of a glued vertex agree in
>   `α`, `β` and `γ`, TreeGH's state being unified, and differ in `K` by the
>   two stencils' truncation. *Today it is wrong silently*: a shell's `K` is
>   differentiated along the logical axes with the logical spacing, and no
>   chain rule is applied. Until it is built, a ball's adapter should refuse
>   by name.
> - **The matter adapter is called at the owned vertices of every block**,
>   the shells' included, and at every copy of a glued point. This package's
>   adapter answers `(ρ, S_i, S_ij)` in Cartesian components everywhere.
>   *Built*: the shells' kernel (`gh_shell_head`) adds the matter's source at
>   every copy, never yet tested with matter.
> - **Both adapters are device code**, called inside a kernel on every
>   backend, the CPU included (TreeAMR 0.4, [The CPU is a
>   device](CODE.md#the-cpu-is-a-device)), as on a brick.
> - **`dt_spacing`** is the ball's `hmin` (the cube's physical spacing or
>   a shell's logical spacing over its logical speed, the least over the
>   ranks) and `minimum_spacing(forest)` on a brick. *Built and exported*;
>   this item asks only that the coupling contract name it.
> - **The regrid verbs carry the atlas**: `flags` keeps every block a regrid
>   keeps at its level beside a glue (TreeAMR's `kept_blocks`, 0.3.12, as
>   TreeGH's own `glue_kept`), `regrid_pairs`' hook is the sphere's, and
>   `rebuild` passes the layout to the new schedule, since TreeAMR's `regrid!`
>   takes no atlas. Built inside `evolve!`; GH-7's verbs are not built on the
>   brick either.
> - **`constraint_norms` on a ball** takes the matter as on a brick, its
>   norms weighted by the volume element, each glued point once. *Built* as
>   `adm_constraint!(…; matter)` and then `constraint_norms(p)`; the one call
>   is GH-7's.
> - **A gauge source on a ball** is TreeGH's and the script's to choose.
>   *Built*: every kind runs on the ball, the sampled one sampled through the
>   atlas (`sample_gauge_source!(…; layout)`), so the brick's star's frozen
>   sampled source ("Gauge for the TOV milestones") is available there.
> - **`initial_state!` from 3+1 data on a ball** takes its derivatives
>   through the chart in the shells; in the cube it is the brick's. *Refused
>   today* (`refuse_on_ball`).
> - **A checkpoint** of a ball restores with the atlas. *Built* for `evolve!`:
>   TreeIOHDF5 saves the forest of patches and the interpolated set, and the
>   recipe records the layout. A coupled script's checkpoint is its own, as on
>   a brick.
>
> **Upstream acceptance.**
> - On a ball with an analytic metric, `ADMMetric` at the cube's interior
>   vertices is the brick's adapter on the brick `[−Lc, Lc]³` at the same
>   leaves, to rounding (two kernels' arithmetic, [The CPU is a
>   device](CODE.md#the-cpu-is-a-device)), and `K` converges at order `q` on the cube's
>   glued faces and on every patch.
> - TreeGH's static star with its matter (`test/matter_tests.jl`) at the
>   centre of the cube: the right-hand side and the matter-corrected
>   constraints vanish at order `q` on every patch, and again with the star
>   displaced so that it straddles a glue.
> - GH-7's and GH-9's acceptance, on the ball.
>
> **Downstream check** (in `coupled/`). The coupled star on a ball against
> the brick's: rung P6 of [Every patch: the ladder](CODE.md#every-patch-the-ladder).
>
> **Workaround:** none for the adapters and the verbs.

### EntropyEOS

**Undated.** EOS-1 was marked (decided). EOS-2 was amended with
`PLAN.md`, which also moved this item from rung 4 to step 5: the synthetic
table cannot host the flat-space tests.

**Undated.** The requests EOS-1 and EOS-2 as written in `PLAN.md`, "Upstream requirements":

*EOS-1 — An abstract EOS interface (req, step 5).*

**API.**
```julia
abstract type AbstractEOS{T<:AbstractFloat} end
struct EOSTableView{T,A} <: AbstractEOS{T} … end        # unchanged fields
# Required of every subtype — exactly what con2prim, con2prim_safe, prim2con and default_policy use:
evaluate(eos, ρ★::Real, s::Real, yₑ::Real, u_guess::Real) -> EOSPoint     # generic in the number
                              # type (ForwardDiff duals); allocation-free; never throws
srange(eos, ρ★, yₑ) -> SRange             # physical entropy window; finite
srange_extended(eos, ρ★, yₑ) -> SRange    # ⊇ srange; finite; U strictly increasing in s on it
logρ_bounds(eos) -> (x_lo, x_hi)           # log10 ρ★; finite
yₑ_bounds(eos) -> (y_lo, y_hi)             # finite
κ(eos) -> T                                 # exported (today unexported, on EOSTable only)
Base.eltype(eos); narrow(eos, S)           # instances isbits; Adapt is the identity for isbits
```

**Changes.**
- Retype every method now typed `eos::EOSTableView{S}` to `AbstractEOS{S}`. That is `evaluate`
  (including the promoting method, adapter_eval.jl:714), `srange`, `srange_extended`, and the
  methods in con2prim.jl, prim2con.jl and state_policy.jl.
- Replace the field reads `eos.x_lo`, `eos.x_hi`, `eos.y_lo`, `eos.y_hi` in state_policy.jl
  (lines 102, 106, 122–123, 150–153, 177, 231–236, 399, 502) with the accessors.

**Required of every `EOSPoint`.**
- `p = ρ²U_ρ`, `h = 1 + U + p/ρ`, `cs² = (2ρU_ρ + ρ²U_ρρ)/h`, `T̂ = U_s`.
- `U_ρs` is consistent with the others. con2prim's Jacobian uses `cs²`, `U_s` and `U_ρs`
  (con2prim.jl:192–214).
- An analytic EOS may return `u_solved = NaN`, `iters = 0` and `flags = 0`.

**Upstream acceptance.**
- The existing suite is bit-identical.
- A test-only toy subtype runs `con2prim_safe` end to end.

*EOS-2 — Analytic Γ-law and hybrid EOSes (req, step 5).*

**API.** Every parameter is a required keyword.
```julia
IdealGasEOS{T}(; Γ, K_ref, s_ref, s_window::NTuple{2}, ρ_bounds::NTuple{2},
               yₑ_bounds::NTuple{2}) <: AbstractEOS{T}
HybridEOS{T,N}(; ρ_breaks::NTuple{N-1}, K₀, Γs::NTuple{N}, Γ_th, K_th_ref, s_ref,
               s_window, ρ_bounds, yₑ_bounds) <: AbstractEOS{T}
polytropic_entropy(eos::IdealGasEOS, K) -> s       # the s with K(s) = K
```

**Definitions.** Units are the caller's (any consistent density unit). `κ = 1`, so `ρ★ = ρ`;
`yₑ` enters only the bounds.
- **`IdealGasEOS`:**
  - `K(s) = K_ref·exp((Γ−1)(s − s_ref))`
  - `U = K(s) ρ^{Γ−1}/(Γ−1)`, `p = K(s) ρ^Γ`
  - `T̂ = U_s = (Γ−1)U = p/ρ`, `h = 1 + ΓU`, `cs² = Γp/(ρh)`

  The polytrope `p = Kρ^Γ` is this EOS at the fixed entropy `polytropic_entropy(eos, K)`. A
  purely barotropic EOS (`U_s ≡ 0`) cannot be offered: the (s, w) Newton's Jacobian is singular
  there (con2prim.jl:213, 236).
- **`HybridEOS`:**
  - `U = U_cold(ρ) + K_th(s) ρ^{Γ_th−1}/(Γ_th−1)`.
  - `U_cold` is the piecewise polytrope with `p_cold` and `ε_cold` continuous, `ε_cold(0) = 0`,
    and the standard integration constants.
  - `K_th(s) = K_th_ref·exp((Γ_th−1)(s − s_ref))`, so `p = p_cold + (Γ_th−1)ρU_th` and
    `T̂ = (Γ_th−1)U_th > 0` on the window.
- `s_window` is finite with `s_min > 0`; `ρ_bounds` is finite (it sets the default `ρ_ceiling`).
- Everything is `isbits`.

**Upstream acceptance.**
- `EOSPoint` identities against ForwardDiff derivatives of `U`, to round-off.
- `con2prim_safe ∘ prim2con` is the identity to 1e−12 relative on random states: `ρ` across the
  bounds, `s` across the window, `W ≤ 10`, `B² = 0` and `≠ 0`. Checked in Float64, with a
  Float32 smoke run.
- `default_policy(eos, ρ_atm)` works, and its repairs are invertible.
- `isbits`, allocation-free and `@inferred`.
- The gated GPU test runs `con2prim` on both EOSes.

**Downstream check.** The step-1 3+1 round trip on `IdealGasEOS` at Γ = 4/3, 5/3 and 2.

**Step 0.** EOS-0 was amended in step 0: it used to say "CI adds it by
URL". EOS-1's difference from the request (`κ` stays unexported, called
qualified) was amended in step 0. That the TOV polytrope `K = 100, Γ = 2`
is `IdealGasEOS` at `polytropic_entropy(eos, 100)` was checked in step 0.

**Step 0.** EOS-0 was amended in step 0; until then it read 0.1.x, and a `Pkg.add(url=…)`
before `instantiate`.

EOS-1 landed in EntropyEOS 1.0.0 (recorded in step 0), except that `κ` stays unexported and is
documented as `EntropyEOS.κ(eos)`; this package calls it qualified (`CODE.md`, "EntropyEOS").

EOS-2 landed in EntropyEOS 1.0.0 (recorded in step 0). Its suite states the round trip with the
errors divided by EntropyEOS's conditioning factors rather than as a raw 1e−12 (the factors, the
bounds and step 0's measurements are in `CODE.md`, "Primitive recovery"). Step 0's prerequisite
test ran the hydrodynamic-mode call on both EOSes.

**Step 1.** EOS-2's downstream check was done in step 1: `test/recovery_tests.jl`.

**2026-10-14.** EntropyEOS 1.0.0 with `EntropyEOS = "1"` (see "Upstream
prerequisites" above).

**2026-10-14.** The EOS-1 probe was retired on 2026-10-14 (`EntropyEOS = "1"` guarantees it); its
names joined the prerequisite test's EntropyEOS name list. The EOS-2 probe was retired on
2026-10-14 (`EntropyEOS = "1"` guarantees it): `test/recovery_tests.jl` makes the same call
through the 3+1 layer on the Γ-law gas, and `HybridEOS` is next exercised here by the step that
first uses it.

**2026-10-16.** EOS-5 was added by the front investigation as "no policy repair creates rest
mass".

**2026-10-17.** EOS-5 was **withdrawn 2026-10-17** by Erik pending the sweep in [Floors,
the atmosphere and the magnetosphere](#floors-the-atmosphere-and-the-magnetosphere), "Investigation (2026-10-16)". What was kept, as the notes of
`PLAN.md`'s

*EOS-5 — Withdrawn (2026-10-17): notes on two repairs at the edge of the valid range:*

The framing was wrong: EntropyEOS's design is a well-defined range of allowed thermodynamic
states, inside which `con2prim`/`prim2con` always succeed, with every state outside projected back
into it — and very low densities must be raised back to the atmosphere, so `cons.D ≤ in.D`
contradicts the design (and the proposal itself broke it for `D_in < ρ_atm`). The defect the
investigation found is narrower. What remains are two observations, for Erik to judge on their own
merits, with the criterion consistent with the valid-range design, **`D_out ≤ max(D_in, D_atm)`**
(`D_atm` the atmosphere state's `D`, `ρ_atm` at rest):

- **(i) A state projected to the atmosphere density gets the atmosphere's velocity (rest).** The
  `S_FLOORED` branch of `con2prim_safe`'s step 4 (τ below the coldest state at the momentum) raises
  `ρ₁ = clamp(D/cosh w₁, ρ_atm, ρ_ceiling)` to `ρ_atm` but keeps the near-light-like rapidity `w₁`
  of the coldest-state solve, writing `(ρ_atm, W ≈ |S|/ρ_atm)` — up to the cap, `W = 100`, and
  `D_out = ρ_atm W` up to 100 `ρ_atm` — at the edge of the valid range rather than a natural
  projection. Writing the atmosphere state there (`policy_atmosphere`, at rest) satisfies
  `D_out ≤ max(D_in, D_atm)`; the released branch does not. Measured as variant B (both the
  in-process emulation and the reset-side form; the table in `CODE.md`).
- **(ii) A hot near-vacuum state goes to the entropy ceiling with `D` kept, not to `ρ_ceiling`.**
  The step-4 test "τ above the hottest state" calls `pol_collapse`, which writes `ρ = ρ_ceiling`
  (10⁶ for the shock gas) unless `collapse_to_atmosphere` — for a cell at `D ≈ 2 ρ_atm`, which is no
  collapse; every blow-up of the tube was this branch. The converged path's projection would have
  written `s_max` with `D` kept, which satisfies the criterion; the collapse write does not.
  Measured 2026-10-17: with `atm_trigger = 3` the branch never fires; with (i) alone (EOS-6) it
  still does — the magnetized ideal atmosphere and the cut-off tube at `Bʸ = 10⁻²` blow up in 48 of
  48 runs — and either this note or the existing option `collapse_to_atmosphere = true` closes it
  (both measured; the option needs no upstream change).

(i) was written out as EOS-6 below, now superseded (EOS-8); (ii) stays a note — the existing
`collapse_to_atmosphere` does its job in the cases that set it, and the entropy ceiling instead
remains Erik's call.

EOS-6 was added 2026-10-17, the front investigation's sweep, variant B; a candidate for Erik, not
decided:

*EOS-6 — A density raised to the atmosphere's gets the atmosphere's velocity.*

**Why.** `con2prim_safe`'s step 4, `S_FLOORED` branch, raises `ρ₁ = D/cosh w₁` to `ρ_atm` and
keeps the coldest-state rapidity `w₁`, writing `(ρ_atm, W ≈ |S|/ρ_atm)` at the edge of the valid
range; the atmosphere tube's `W` spikes, its extra rest mass and the discrete switch that makes it
chaotic are this write ([Floors, the atmosphere and the magnetosphere](#floors-the-atmosphere-and-the-magnetosphere),
"Investigation (2026-10-16)" and its 2026-10-17 sweep).

**API.** None new: a change of that branch, under the same flags.

**Semantics.** Where the branch would raise the density to `ρ_atm` (`D/cosh w₁ < ρ_atm`), return the
atmosphere state (`policy_atmosphere`: `ρ_atm` at rest, the atmosphere's `s` and `Yₑ`), flagged
`FLAG_POL_ATMOSPHERE | FLAG_POL_S_FLOORED`. Every other path unchanged bit for bit. The output is
inside the valid range and `D_out = D_atm ≤ max(D_in, D_atm)`.

**Upstream acceptance.** Random inputs with `τ` below the coldest state at their momentum, across
the density box: every output inside the valid range, `D_out ≤ max(D_in, D_atm)`, no output with
`ρ = ρ_atm` and `w > 0` from this branch, and every output a fixed point of `con2prim_safe`; the
converged path and the other branches bit for bit (the existing suite).

**Downstream check.** `test/atmosphere_tests.jl`: the magnetized atmosphere tube asserts no fallback
and `W < 6` (with `collapse_to_atmosphere = true` in its policy, see below), and runs `10⁻¹⁵` apart
agree to `10⁻¹⁰`; the ARS row of the ideal magnetized atmosphere (`ars.t.injected_D ≥ 1`) goes.

**Workaround** (measured, no upstream change): the reset writes the atmosphere at rest where the
policy's repair holds more rest mass than the cell (`S_FLOORED` or `W_CAPPED` with
`ρ cosh w > D`), and the cases' policy sets `collapse_to_atmosphere = true` — variant
`Breset+coll`: on the tube on all three meshes the same numbers as the in-process form to every
digit printed, but it does not reach the recoveries inside the stage solve (the magnetized ideal
atmosphere under ARS reaches `W = 53` where the in-process form stays at 4.3). Without the
collapse option either form leaves the collapse branch open (the note above).

EOS-7 was added 2026-10-17, variant C; for completeness, as Erik asked for every variant that needs
an EntropyEOS change:

*EOS-7 — The atmosphere's entropy in the atmosphere band.*

**Semantics.** A state whose density, after the policy's own projection, lies in the atmosphere
band `ρ < atm_trigger · ρ_atm` takes the atmosphere's entropy (`policy_atmosphere(…).s`), `ρ`, `w`,
`Yₑ` kept, flagged `S_CEILED`/`S_FLOORED` by the direction; with `s_atm` set to the window's floor
(an existing option) this is a cold atmosphere. Inside the valid range, `D_out = D_in`. **Not
recommended:** measured, it does nothing for the tube's chaos on its own (blow-ups 0, 1 and 5 of 48
on the three meshes, against 0, 0 and 3; `W` at the cap in the median run) and nothing beyond B or
the trigger when combined. Acceptance and downstream check would follow EOS-6's pattern if it were
taken up.

**2026-10-21.** EOS-6 was **superseded 2026-10-21** (design agreed by Erik with EntropyEOS's
review): EntropyEOS does not decide where the state goes; it reports what its repair did
(`FLAG_POL_ρ_FLOORED`, EOS-8, landed in 1.1.0), and this package's recovery wrapper writes the
atmosphere at rest on that flag (`CODE.md`, "Sharp edges"; [Floors, the atmosphere and
the magnetosphere](#floors-the-atmosphere-and-the-magnetosphere), 2026-10-21).

EOS-7 was not pursued, 2026-10-21.

EOS-8 was added 2026-10-21; design agreed by Erik with EntropyEOS's review; superseding EOS-6. Its
text, which is 1.1's:

*EOS-8 — Report the density floor (req; landed in EntropyEOS 1.1.0, unregistered).*

**Why.** `con2prim_safe`'s entropy-floor branch (τ below the coldest state at the momentum) raised
the density to `ρ_atm` at the coldest state's rapidity without saying so, writing `W ≈ |S|/ρ_atm`
and adding rest mass; this package needs to know when that happened to put such a point at rest
itself.

**API** (EntropyEOS 1.1.0, origin/main 43923c7): `FLAG_POL_ρ_FLOORED` (bit 16: ρ raised to `ρ_atm`
without an atmosphere reset, i.e. `ρ cosh w > D` — the rapidity cap, which raises ρ while keeping
`D`, does not set it); `FLAG_POL_ρ_CEILED` (bit 13, now also the branch's silent upper clamp);
`FLAG_POL_ρ_CLAMPED = ρ_FLOORED | ρ_CEILED` (test with `& != 0`); `FLAG_POL_ANY` including bit 16;
`policy_atmosphere` exported. Nothing else of the policy changed.

**Downstream.** `src/con2prim.jl` branches on `flags & FLAG_POL_ρ_FLOORED != 0` alone and returns
the atmosphere at rest (`policy_atmosphere`, its EOS point by `evaluate`), adding
`FLAG_POL_ATMOSPHERE`; `test/recovery_tests.jl`, "A density the policy raised to the atmosphere's is
the atmosphere at rest", at `Float64` and `Float32` (in a kernel, inferred, allocation-free, bit 16
through `P` and the diagnostics). `[compat]` `EntropyEOS = "1.1"`; the names join
`test/prerequisite_tests.jl`'s list, and no probe is kept (the rule above).

**Is it guaranteed in a clean checkout?** Yes, while EOS-0 is open: `[sources]` names
`rev = "main"`, so a tree without a `Manifest.toml` resolves EntropyEOS at `main`'s head, and
`[compat]` `"1.1"` then requires that head to be ≥ 1.1.0 and < 2 — a `main` without the flag (or a
2.0) fails to resolve rather than loading silently. An existing `Manifest.toml` pinned at 1.0.0 no
longer satisfies `[compat]`; `Pkg.update("EntropyEOS")` (or deleting the manifest) fixes it. Once
EntropyEOS is registered, `[compat]` alone guarantees it.

**2026-10-22.** EOS-9 was added 2026-10-22 on the experiment branch
`claude/no-collapse-to-atmosphere` for Erik's question whether `collapse_to_atmosphere` can go;
rewritten the same day after his review in six questions, Q1–Q6, with his decisions on Q3 (b) and
Q6 (a); proposed, not decided. Measurements: `bin/endpoint_measure.jl`,
`bin/front_investigation.jl`; emulation: `bin/hot_projection.jl`, `HOT_PROJECTION = 2`;
[Floors, the atmosphere and the magnetosphere](#floors-the-atmosphere-and-the-magnetosphere), "Investigation (2026-10-22)". The request as
written:

*EOS-9 — Step 4's endpoint branches: edge-consistent, guarded, reporting facts.*

**Why.** When `con2prim_safe`'s solve fails, step 4 diagnoses the state with two endpoint solves at
the edges of the entropy window and projects it — the cold branch (τ below the coldest state at the
momentum) onto `s_min`, the hot branch (τ above the hottest) today onto the collapse ceiling
`ρ_ceiling`. Measured on EntropyEOS's synthetic table (whose window depends on `ρ`), across the box,
hydrodynamic and MHD mode, about 4000 inputs per branch and mode:
- the hot branch writes `ρ_ceiling` for every input it diagnoses — a hot near-vacuum cell is no
  collapse; in the magnetized tubes this was every blow-up, and `collapse_to_atmosphere` (an
  excision option for collapsing stars) is today's only way round it;
- both branches solve at `srange(D/cosh w_ref)`'s edge but write the state at `ρ₁ = D/cosh w₁`: the
  edge there differs (cold: by 1.5·10⁻⁵ of the window, in 94% of inputs; hot: by 2·10⁻³ median, up
  to 0.27), so the written rapidity belongs to another `h` — the cold branch's momentum is off by
  `3·10⁻⁸` (the solver's tolerance is `10⁻¹²`), and a hot projection at `sr_ref`'s ceiling (the
  first form of this request) by 0.4% median and 5.6% at most, with `s` up to 0.27 of the window
  inside it rather than at its edge;
- the endpoint solves themselves: every cold one converged; of about 29,000 hot ones, 166 ended at
  the residual's floating-point floor just above tolerance (`|f₁|/cosh w ≤ 8 tol`; 93 out of
  iterations with the bracket already at the floor, the rest a collapsed bracket) — none capped,
  none non-finite, and no diagnosis changed with a solve 1000× tighter and 10× longer (nor at
  `ρ₁`). In the tubes every endpoint solve converged (584 to 1318 per run);
- step 1's `τ_max` (the largest `ρh` on a 5×3 grid, times `W_cap²`) stopped 8% (hydrodynamic) and
  11% (MHD) of the hot inputs before any solve and wrote `ρ_ceiling` for states the table
  represents.

**API.** None new. Changes of `con2prim_safe`'s steps 1 and 4 and of `check_con_state`; the flags
are the existing ones.

**Semantics.**
1. *(Q1) One edge-consistent root find per branch*, for the diagnosis and the projection alike: the
   rapidity `w` with `f₁(w) = 0` at `s = s_edge(D/cosh w)` inside the residual (`s_min` of
   `srange(D/cosh w, Yₑ)` for the cold branch, `s_max` for the hot), one 1D root find on
   `[0, w_max]` (measured: Illinois, 20–30 evaluations, no failure in about 15,000 inputs; it agrees
   with the fixed point `ρ ↦ s_edge(ρ) ↦ w ↦ D/cosh w`, which needs 4 passes cold and 13–17 hot,
   in every input, to `10⁻⁹` in `w`). The branch is taken on the sign of `f₂` there (cold `f₂ > 0`,
   hot `f₂ < 0`). Testable: `s_out` is at the edge of `srange(ρ_out)`; `S_out = S_in` to the
   solver's tolerance unless `W_CAPPED` (measured: at most `7·10⁻¹⁰`, median `10⁻¹⁵`); and no valid
   state exists at `ρ_out`'s window (the sign of `f₂` at the edge). The cold branch's projection
   (already shipped) is included.
2. *(Q2) Guards.* A branch is taken only if its root find found a root — `f1_converged`, or a
   bracket around a sign change collapsed to the floating-point floor (the measured endpoint
   solves that missed the tolerance are all of this kind), or the root lies beyond `w_max`
   (`f₁(w_max) < 0`: capped legitimately, `W_CAPPED`) — and the returned `w` and `f₂` are finite. A
   root find that ran out of iterations with an open bracket, or met a non-finite residual, gives no
   diagnosis; if neither branch has one, the existing "neither diagnosis fits: excise" path
   (`FLAG_POL_ATMOSPHERE`). This governs the diagnosis (the sign of `f₂`) and the projected rapidity,
   for both branches.
3. *(Q3, decided (b): EntropyEOS reports facts, the application decides.)* The hot branch's
   projection is `(ρ₁ = D/cosh w₁, s_max(ρ₁), Yₑ = ye_in, w₁ = min(w, w_cap))`, the density clamped
   into `[ρ_atm, ρ_ceiling]` exactly as the cold branch clamps it: raised to `ρ_atm` with
   `FLAG_POL_ρ_FLOORED`, lowered to `ρ_ceiling` with `FLAG_POL_ρ_CEILED` — never replaced by the
   atmosphere. Whether a floored state is put at rest is the application's rule (TreeGRRMHD's: the
   atmosphere at rest, `D_out ≤ max(D_in, D_atm)` — this package's criterion, not EntropyEOS's).
4. *(Q4) Flags describe the returned state, both ways.* Where the whole state is replaced by the
   atmosphere, return `FLAG_POL_ATMOSPHERE` and its cause (`FLAG_POL_NONFINITE`) only, not the
   clamps of the discarded state (today the converged path returns `W_CAPPED | ATMOSPHERE` when the
   capped state falls below `ρ_atm`). The hot branch's output may carry `FLAG_POL_S_CEILED` (bit 11,
   what the converged path sets for an entropy above the window), `W_CAPPED` (a legitimate cap
   only), `ρ_FLOORED`, `ρ_CEILED`, `YE_CLAMPED` (the projection is passed `ye_in`, not `ye_c`, as the
   cold branch's is); `FLAG_POL_CEILING` is left to the collapse test. Every flag set describes
   something that happened to the returned state, and every clamp that happened is flagged.
5. *(Q5) `check_con_state` changes with it:* its endpoint diagnosis and `con2prim_safe`'s step 4
   share one routine (today they bracket differently — `check_con_state` takes the union of the
   windows at `D` and at `D/cosh w_max`), its hot case returns `FLAG_POL_S_CEILED` (`CEILING` only
   for `D > D_max`), and its contract reads: it predicts which repair applies, not its clamps.
6. *(Q6, decided (a).)* Step 1 stays pure arithmetic and only `D > D_max` short-circuits to
   `pol_collapse`; `τ − B² > τ_max` with `D ≤ D_max` falls through to the solve (and to step 4 if it
   fails), and the `τ_max` test leaves `check_con_state`'s cheap mode too (whether `τ_max` stays in
   `PolicyOptions` is EntropyEOS's call). The `D_max` collapse reports `FLAG_POL_ρ_CEILED` (and
   `W_CAPPED` where it caps) alongside `FLAG_POL_CEILING`.

**Upstream acceptance.** On the synthetic table (directly and through a `ρ`-dependent window),
random inputs across the density box, hydrodynamic and MHD mode, aimed at either branch:
- `s_out` at the edge of `srange(ρ_out)`, `|S_out − S_in| ≤` a small multiple of the solver's
  tolerance unless `W_CAPPED`, and `f₂` at the edge of the right sign;
- the flags in both directions (each set flag describes the returned state; each clamp is flagged),
  and an atmosphere replacement carrying `ATMOSPHERE` and its cause only;
- `check_con_state`'s branch flag equals `con2prim_safe`'s for every input reaching step 4;
- the guards: inputs constructed so that an endpoint root find cannot converge or turns non-finite
  excise with `FLAG_POL_ATMOSPHERE`;
- every output a fixed point of `con2prim_safe`; the converged path and every other branch bit for
  bit, but the atmosphere flags of item 4; `τ_over` with `D ≤ D_max` no longer reaching
  `pol_collapse`.

**Downstream check.** `collapse_to_atmosphere` removed from the atmosphere tubes (`case_policy`), and
the suite green as it stands — measured with the emulation: 25940 pass at one thread (Julia 1.13);
without it (released 1.1.0, the option off) the three assertions of the ideal magnetized atmosphere
fail (it blows up). The tubes' numbers: those of `claude/atmosphere-at-rest` on every mesh to the
digits printed, but the ideal atmosphere under ARS (`−4.5·10⁻⁹` of rest mass where the option
added `5.6·10⁻⁸`); step 3's sweep loses fallbacks (36, 78, 103 → 33, 74, 90 without the cutoff;
the stage solve in a kernel 47 → 48 of 48 at `Float64` and `Float32`).

**Workaround:** `collapse_to_atmosphere = true` in the cases with a magnetized atmosphere (as on
`claude/atmosphere-at-rest`).

**2026-10-24.** EOS-8 and EOS-9 amended, EntropyEOS 2.0: `[compat]` is `"2"` and `[sources]`
pins the tag `v2.0.0` from 2026-10-24. In 2.0 `FLAG_POL_ρ_FLOORED` is bit 11 and means the state lies on the `ρ_min` face (the
momentum lowered to `w = acosh(D/ρ_min)`, `D` raised only where it was below `ρ_min`);
`FLAG_POL_ρ_CLAMPED` and `policy_atmosphere` are gone, and the atmosphere at rest on that flag is
EntropyEOS's `apply_policy`, which this package calls (EOS-9). (The EOS-8 text of 2026-10-21 above
is 1.1's.)

EOS-9 landed in EntropyEOS 2.0.0, tag `v2.0.0` (7d68ddb), unregistered; `[sources]` pins the tag,
`[compat]` is `"2"`, so no probe — there never was one. It landed as a redesign, EntropyEOS's
two-level projection (its `CODE.md`, "State policy"; `HISTORY.md`, 2026-10-22 and 2026-10-23),
which subsumes the request: level 1, `con2prim_safe` onto `ProjectionOptions(ρ_min, ρ_max, w_cap)`,
decides the active faces by one diagnosis along the entropy edges (items 1, 2 and 5: the
edge-consistent root find, the guards, `check_con_state` sharing the diagnosis); the hottest state
is projected onto the `s_max` face with `D` and `S` kept and τ lowered, `S_CEILED` (item 3, without
the density clamp: a density pushed below `ρ_min` is the `ρ_min` face instead, `ρ_FLOORED`);
`τ_max` and `D_max` are gone (item 6: `D > ρ_max cosh w_cap` is the `ρ_max` face, `ρ_CEILED`;
`CEILING` is retired). Item 4 was rejected upstream (decided by Erik): level 2,
`apply_policy(eos, in, out, proj, pol)`, keeps level 1's bits and adds `ATMOSPHERE`, since the bits
say why. The face rules differ from 1.1 for states 1.1 had repaired (w_cap keeps τ, ρ_max keeps S
and τ, the s faces keep S), and a failed solve is `NOT_CONVERGED`, which `apply_policy` sends to the
atmosphere. Downstream: `collapse_to_atmosphere` and `case_policy` are gone, and the recovery calls
`apply_policy` (`CODE.md`, "Primitive recovery"; the measurements are in [Floors, the atmosphere and
the magnetosphere](#floors-the-atmosphere-and-the-magnetosphere), 2026-10-22 and 2026-10-24). The request of 2026-10-22 (above) was thereby resolved, overtaken by EOS-9
landed in EntropyEOS 2.0.

EOS-5's note (ii) was resolved 2026-10-24: overtaken by EntropyEOS 2.x's level 1, EOS-9, which
projects such a state onto the entropy ceiling with `D` kept; no case sets
`collapse_to_atmosphere`.

EOS-10 was added 2026-10-24, EntropyEOS 2.0:

*EOS-10 — The nested fallback allocation-free under `--check-bounds=yes`.*

**Why.** `test/recovery_tests.jl`, "A state the projection put on the ρ_min face is the atmosphere
at rest", asserts that both recoveries allocate nothing, at `Float64` and `Float32`. Under
`--check-bounds=yes` (one of the suite's three standard runs) it fails, and only there: measured on
the laptop and on Symmetry with `@allocated` on the EntropyEOS calls alone, on the input
`Con2PrimIn(D = 5·10⁻¹⁰, τ = 10⁻⁹ − 5·10⁻¹³, D_Y = D/2, S_par = 0, S_perp = 10⁻⁸, B² = 0)` (Γ = 2
gas, `ρ ∈ [10⁻¹⁰, 10⁻²]`, `default_projection(eos, 10⁻¹⁰)`, cold guesses) — level-1 flags `0x8800`
(`ρ_FLOORED | S_FLOORED`), solver result `failed_no_bracket` — `con2prim_safe` allocates **272 B at
`Float64` and 144 B at `Float32`**, all of it in `con2prim_safe_finish` → `con2prim_finish` (the
nested fallback); `con2prim_safe_start`, `con2prim_start` and `apply_policy` allocate nothing, and
without bounds checks nothing does. 272 B and 144 B are the size of one `MVector{33,T}`
(`bracket_scan`'s stack scratch: 33·8 = 264 B plus a header; 33·4 = 132 B, aligned) — inferred from
the size, not traced: with `@inbounds` disabled the indexing's `BoundsError` path can capture the
vector, so it escapes and is not promoted to the stack. EntropyEOS 1.1 allocated twice as much,
544 B and 288 B, on the same testset's input of then. EntropyEOS's own `CODE.md` ("Allocation
gates") skips its gates under `--check-bounds=yes`, saying the property cannot hold there.

**API.** None new. `bracket_scan` (or whatever holds the scratch) non-escaping with bounds checks
on: e.g. the indices checked explicitly against `NMAX` with a throw that does not capture the
buffer, or an immutable `NTuple` scratch updated by `Base.setindex`.

**Semantics.** Unchanged results, bit for bit.

**Upstream acceptance.** EntropyEOS's allocation gates run under `--check-bounds=yes` too, on a
state that reaches the nested fallback.

**Downstream check.** The two `rec_allocations(...) == 0` assertions of that testset pass under
`--check-bounds=yes` (today 4 failures in that run, the suite's only ones). Decided by Erik
2026-10-24: it stays an upstream request, and the bounds-checked run's four failures are known,
waiting on it (the assertion is not loosened or skipped here).

**2026-10-26.** Amended, EntropyEOS 2.2: the tag is `v2.2.0` (`[sources]` pins it from
2026-10-26), `[compat]` `"2.2"`. EOS-10 re-checked 2026-10-26, EntropyEOS 2.2.0: unchanged. The same input still
allocates 272 B at `Float64` and 144 B at `Float32` under `--check-bounds=yes` (laptop, `@allocated`
on `con2prim_safe` alone; nothing without bounds checks), and the bounds-checked suite fails the
same four assertions (Symmetry). 2.1 and 2.2 changed `bracket_scan`'s arguments (the confined
search's `w_lo`), not its scratch. Still waiting.

EOS-11 was added 2026-10-26; the request was point 1 of the 2026-10-24 discussion of EntropyEOS
2.0, answered before it was filed:

*EOS-11 — The validity test of `con2prim_safe`, public (req; landed in EntropyEOS 2.1.0).*

**Why.** Since 2.0.0 `con2prim_safe` accepts a converged root unflagged when it lies within the
face slack of the entropy window (10⁻⁷ of the window's width at `Float64`; one ulp for `Yₑ`) and
returns it as it is, so a state with `policy_flags == 0` can lie a little outside the exact window
— 5.5·10⁻⁹ of the window below `s_min` on the reproducer, a cold re-solve of a state the stage
limiter had written onto that face. The reconstruction tested face states against the exact
window, rejected such a cell's faces, and its positivity fallback, which substitutes the cell's own
value, could not repair them: under ARS(4,4,3) every perturbed cut-off atmosphere tube blew up
(`CODE.md`, "Reconstruction"; [Floors, the atmosphere and the magnetosphere](#floors-the-atmosphere-and-the-magnetosphere),
"EntropyEOS 2.0" and "The ARS(4,4,3) regression").
Options put to Erik: test with `check_prim_state` (also tests `ρ` and `w`, which would change the
reconstruction near vacuum); export the slack, or a predicate for the `s` and `Yₑ` faces; clamp
accepted roots onto the window upstream or downstream.

**API** (EntropyEOS 2.1.0, fa50e3c; decided by Erik, HISTORY 2026-10-24): `inside_window`, exported
(its semantics in `CODE.md`, "EntropyEOS"). Rejected upstream: exporting `face_slack` (two
conventions, and its value would become API) and clamping accepted roots (the primitives would no
longer reproduce the returned conservatives to the tolerance, and a fed-back clamped output needs
a Newton step).

**Downstream.** `admissible_fluid` (`src/reconstruction.jl`) calls `inside_window` in place of its
exact window and `Yₑ`-range tests and keeps its own `ρ > 0`, finite, and finite-`u` conditions;
`test/scheme_tests.jl`, "The positivity fallback admits every state con2prim_safe returns
unflagged" (the reproducer's state at an MC minimum, the slack's edges, `Yₑ` one and two ulps
out). `[compat]` `EntropyEOS = "2.2"`, `[sources]` the tag `v2.2.0`; `inside_window` joins
`test/prerequisite_tests.jl`'s list, and no probe is kept (the rule above). Measured in
[CODE.md, "Floors, the atmosphere and the magnetosphere"](CODE.md#floors-the-atmosphere-and-the-magnetosphere),
"The perturbed atmosphere tubes" (re-measured 2026-10-26). In the table its state read "landed in EntropyEOS
2.1.0, as `inside_window` (decided by Erik)".

**2026-10-30.** EOS-10 landed in EntropyEOS 2.2.1 (2026-10-30; its HISTORY, 2026-10-29), which
keeps the scan's scratch on the stack under bounds checks, bit for bit: the cause
was `MVector`'s bounds check passing the buffer to `BoundsError`; both of the scan's buffers are now
wrapped in a scratch type whose check does not capture them, with bit-identical results, and
EntropyEOS's allocation gates now run under `--check-bounds=yes` too. EntropyEOS 2.2.1 is still
unregistered: `[sources]` pins the tag `v2.2.1`, `[compat]` `"2.2.1"`, since 2026-10-30, on
`claude/entropyeos-2.2`; `[compat]` requires 2.2.1, so there is no probe. So the bounds-checked
run's four allocation failures are gone.

**2026-11-20.** EOS-4 rewritten. The step-0 request was
`beta_equilibrium(eos::EOSTableView, ρ★; T_MeV) -> (yₑ, s, converged)` and
`cold_slice(eos, ρ★s; T_MeV) -> (yₑ, s, p, U)`: a bracketed secant for `μ̃(ρ★, s(T), yₑ) = 0` on
`yₑ_bounds`, with `s(T)` from `sigma_extended`. It gave no reason for being upstream. Asked by
Erik why it was needed, Claude found that it could be written here from public API (`EOSPoint.μ̃`,
`sigma_extended`, `yₑ_bounds`), and that the reason to keep it upstream was trust in `μ̃`, which
no one had compared with a table's chemical potentials (`read_stellarcollapse` kept no `mu_e` or
`muhat`). Erik took it to EntropyEOS, which answered with PR 15 (version 2.3.0), in two versions:

- **First (a6cf6d1).** `beta_equilibrium(table, eos, ρ★)`: the zero of the table's `munu` on its
  coldest row, the state on the fitted EOS's cold edge, and where `munu` has several zeros in
  `Yₑ` (DD2 and SFHo at 10^7.8–10^11.7 g/cm³) the least `∫ munu dYₑ` at fixed density. It
  measured `μ̃` off from `munu` on the cold edge by several MeV (percentiles 1/50/99 % on SFHo
  −17.6/0.3/8.8 MeV), up to about 2400 MeV near 10¹⁴ g/cm³ on LS220, so `μ̃` is not the
  criterion. Checked here on DD2, DD2 repaired and SFHo (4000 densities each, laptop): every
  state inside `inside_window` and through `con2prim_safe` unflagged, 0.7 µs a call; but `p`
  fell with `ρ` wherever the choice switched between zeros (`Yₑ` 0.506 ↔ 0.45): DD2 by 13.6 % at
  log ρ = 8.32, SFHo at 8.04, 8.27, 9.00 (by 18.3 %) and 11.10 (by 1.3·10⁻⁴), which no star in
  hydrostatic equilibrium can follow. Taking instead, over every zero, the least `h` at fixed
  pressure (the Gibbs free energy per baryon as `T → 0`) never took the `Yₑ ≈ 0.506` branch on
  SFHo and left `ρ` monotone in `p`. Erik passed that on.
- **Second (1e324e4).** `cold_beta_slice(table, eos)` builds the slice once; `beta_equilibrium(
  slice; p | ρ★ | g)` looks a state up. At each pressure, the least Gibbs free energy
  `g = 1 + U − T̂s + p/ρ★ + c_E·Yₑ` on the fitted EOS, the energy corrected by the rest masses the
  tables' ε leaves out; `μ_ν = mu_e − muhat + c₀`, with `c₀` per table family. Phase transitions
  are density jumps at constant `p` and `g`, listed in `jumps`. It found none on DD2, SFHo or
  LS220, and four on SRO LS220. Checked here on the same tables, 3000 lookups by pressure each:
  `ρ★`, `p` and `g` monotone along the slice and along the lookups; the asked pressure returned
  to 3·10⁻¹²; the table's `munu` at the results below 10⁻¹² MeV; nothing clamped; every state
  inside `inside_window` and through `con2prim_safe` unflagged (`s` to 1.2·10⁻⁵); 28 µs a lookup;
  `Yₑ` on SFHo at log ρ = 8, 10, 12, 13, 14, 14.5, 15 is 0.453, 0.401, 0.167, 0.034, 0.021,
  0.055, 0.067. What the star's solve takes from these measurements is in `CODE.md`,
  "Validation ladder" 7.

PLAN.md's EOS-4 was rewritten to the second version, and `test/prerequisite_tests.jl`'s probe
checks for `cold_beta_slice` and `beta_equilibrium` on a `ColdBetaSlice` (false on 2.2.1 and on
the first version, true on the second). The pin waits for the tag.

*EOS-4 — Cold β-equilibrium slice (later, step 13; landed in EntropyEOS 2.3.0).* The request
as `PLAN.md` held it when it landed:

**Why.** Step 13's star on a real table (DD2 or SFHo) needs the cold, neutrinoless
β-equilibrium composition along the star: `Yₑ` and `s` at each pressure, and the EOS there.
Which zero of `μ_ν` a star takes where there are several, and how `μ_ν` follows from a table's
`mu_e`, `muhat` and energy, is knowledge of the tables, so the solve is EntropyEOS's. The
fitted `EOSPoint.μ̃` is not good enough for it: on the cold edge it is off from the table's
`munu` by MeV ([HISTORY.md, "EntropyEOS"](HISTORY.md#entropyeos), 2026-11-20).

**API** (EntropyEOS PR 15, head 1e324e4, version 2.3.0; open, not merged):
```julia
cold_beta_slice(table::RawTable, eos::EOSTable; refine=8, munu_offset=nothing,
                energy_offset=nothing) -> ColdBetaSlice
beta_equilibrium(slice::ColdBetaSlice; ρ★ | p | g) -> BetaEquilibrium   # exactly one key
```
`BetaEquilibrium` carries `ρ★`, `yₑ`, `s`, `point::EOSPoint`, `g` (the Gibbs free energy per
unit rest mass) and `flags`; the slice lists its phase transitions in `jumps`.

**Semantics this package relies on.**
- At each pressure the slice takes the composition of least Gibbs free energy. Along it `ρ★`,
  `p` and `g` never decrease; where the composition changes, the density jumps at constant `p`
  and `g`, and a `ρ★` inside the gap throws `ArgumentError`.
- A state lies on the fitted EOS's cold edge, `s = srange(eos, ρ★, yₑ).s_min`, at the table's
  lowest temperature.
- A lookup by `p` returns that pressure to rounding, with `μ_ν = 0` there.
- Host-side and `Float64`; the table must be the one the EOS was built from.

**Upstream acceptance.** As PR 15 tests it: on the real tables, monotone in `ρ★`, `p` and `g`;
lookups by pressure round-trip to 10⁻⁸; `μ_ν = 0` at the results; a constructed phase
transition located to 10⁻⁸ in pressure.

**Downstream check.** `test/prerequisite_tests.jl` detects `cold_beta_slice` and
`beta_equilibrium` on a `ColdBetaSlice`. Checked by hand on PR 15's head on DD2, DD2 repaired
and SFHo ([HISTORY.md, "EntropyEOS"](HISTORY.md#entropyeos), 2026-11-20): the slice's
monotonicity, lookups by pressure, `munu` at the results, and a static state at every result
through `inside_window` and `con2prim_safe`, unflagged. Once tagged, `[sources]` pins `v2.3.0`
and `[compat]` requires `"2.3"`, and the probe is retired.

**Workaround:** none; step 13 waits.

**2026-11-20, later.** EntropyEOS 2.3.0 was released: the tag `v2.3.0` is 542c32c, the merge
of PR 15, whose tree is the head 1e324e4 checked above. Step 13 pinned it the same day:
`[sources]` the tag `v2.3.0` and `[compat]` `"2.3"`, in the package and in `coupled/`; the
EOS-4 probe was retired and its names joined `test/prerequisite_tests.jl`'s list.

**2026-11-25.** EOS-0 found landed: the suite at 23f31cd (Symmetry job 611693) reported
EntropyEOS in a reachable registry, as the suites at dae7097 and before had, unnoticed. It
has been in General since 1.0.0 (2026-10-24), every release since registered too, 2.3.0 on
2026-11-20 and 2.4.0 on 2026-11-25. At Erik's request the `[sources]` entry went, in the
package and in `coupled/`, and with it the EOS-0 probe; `[compat]` `"2.3"` stays, so a
clean checkout now resolves 2.4.0, which adds the composition on the device for the
neutrino work and nothing this package calls.

**2026-11-25, later.** The performance work's requests had taken EOS-12, EOS-13 and EOS-14
(23f31cd, PR 17), while the neutrino work (`claude/step-19-neutrino-coupling`) had taken
EOS-12 for the composition on the device, landed in EntropyEOS 2.4.0 under that ID and
cited so in EntropyEOS's `HISTORY.md`, and EOS-13 for the nucleons' own chemical
potentials. At Erik's request the performance work's moved: the atmosphere decided
without level 1 is EOS-15, the state below the cold edge EOS-16; EOS-14, the evaluation
without its bracket's ends, kept its ID.
**2026-11-25, EOS-12.** Written for the neutrinos' `RJS96Rates`
("Neutrinos"), first as a method on the EOS's own view: `composition(eos,
ρ★, T, yₑ)` with `μ_ν = μ_e − μ̂ + munu_offset`, the fields `X_n`, `X_p`,
`X_α`, `X_h`, `Ā`, `Z̄`, plain trilinear interpolation. EntropyEOS's review
the same day replaced it with the request now in `CODE.md`:
- a `CompositionTable` and `CompositionView`, opt-in and separate from the
  EOS's view, since the eight fields are 160–270 MB per table;
- one convention for every table, `μ̂` including `Q` and `μ_ν = μ_e − μ̂`
  computed rather than read from `munu`, which on O'Connor–Ott LS220 lacks
  `−Q` below 10⁸ g/cm³;
- `X_l`, the light clusters, without which the four RJS96 species miss up
  to 30% of the mass on DD2;
- `Ā`, `Z̄` as `X_h`-weighted means, so that the tables' fill values where
  `X_h = 0` (4 and 1.8 on LS220) never enter.

This package's review asked for three more, all taken into the second
version: the `Q` warning narrowed to `η_ν`, since RJS96's Pauli-blocking
factors still take `(μ̂ − Q)/T`, with `q_np(cv)` so that `Q` is not
hard-coded twice; a fingerprint and `matches(cv, eos)`, since a composition
paired with another table's EOS would convert `ρ★` silently wrong; and
acceptance tests that `X_h Ā` and `X_h Z̄` are continuous where `X_h → 0`.
The request's downstream paragraph (confirming `(μ̂ − Q)/T`, and `Y_np`
from `2Yₑ − 1` or `X_p − X_n`) moved to `PLAN.md`, step 16.

**2026-11-25, EOS-12 landed.** EOS-12 landed in EntropyEOS 2.4.0 (its PR 16, merged as
85fac77), registered in General the same day. Erik: "no need to pin, a compat setting
should do": on the neutrino branch EntropyEOS left `[sources]` in the package and in
`coupled/` too, resolving from General by `[compat]` `"2.4"`, and the EOS-0 and EOS-12
probes were retired; EOS-12's names joined the prerequisite test's list. EOS-0 had landed
long before, unnoticed (the entry above, made on `main` the same day); the two branches
met when PR 17 and PR 18 were merged. EOS-12's request, as accepted, is the second version described in the entry above; EntropyEOS
implemented it with these differences:
- on O'Connor–Ott LS220 below 10⁸ g/cm³ `μ_ν` is the table's `munu` − Q, not + Q (the
  table's `munu` lacks the −Q there; `μ_ν` follows `mu_e − muhat` everywhere);
- the node test's entry point is `EntropyEOS.composition_index(cv, fi, fj, fk)`, in
  fractional 0-based grid indices, unexported: through `log10` a node cannot be hit
  exactly;
- on a device that flushes subnormals, where `X_h` is subnormal in Float32, the fallback is
  taken where the host does not take it, so only `X_h Ā`, not `Ā`, can be compared; and
  `X_h Ā` is exact only to `floatmin(T) Ā`;
- the measured O'Connor–Ott offset is −Q to 0.6 eV.

EntropyEOS's findings: O'Connor–Ott LS220 is noisy where its nuclei dissolve (now under
`CODE.md`'s "Known risks"); `κ` does not identify a table (DD2's and SFHo's agree to
1e−10); without `X_l` the four RJS96 species miss up to 34% of the mass on DD2 and SFHo,
7% on SRO. Validated there: macOS 36 605 tests; Metal Float32 bitwise the host; Fir H100
CUDA Float64 and Float32, device against host 8.6e−16 and 5e−7; on the real tables
`μ_ν = munu` at every node to 9e−13 MeV (7.5e−11 on O'Connor–Ott apart from 88 nodes) and
`|μ_ν| ≤ 3.5e−12 MeV` on the cold β-equilibrium.

Of step 16's addendum, the baryon mass turned out not to be needed: the built table's
provenance carries it (`EOSTable`'s `m_B_table_g`, and `m_B_star_g = κ m_B`), and
`RJS96Rates(T, units, table, cv)` reads it there. The nucleons' own `μ_n`, `μ_p` became
EOS-13. Step 16's two questions EntropyEOS left to this package were already answered:
RJS96 (A5) writes the equilibrium `η_{ν_e} = η_e + η_p − η_n − Q/T` with `η_n`, `η_p`
without rest masses, so with EOS-12's `μ̂` the nucleons' blocking takes `(μ̂ − Q)/T` and
`η_ν = μ_ν/T` takes no `Q`; and `Y_np` takes `X_p − X_n`.

**2026-11-26, EOS-13 withdrawn.** The draft sent to EntropyEOS asked for two more fields
of `Composition`, `μ_n` and `μ_p` in MeV "without rest masses", shifted to one convention
for every table as EOS-12 shifts `muhat`, so that `μ_n − μ_p = μ̂ − Q`; accepted at the
nodes and on the synthetic table; probed by `hasfield(EntropyEOS.Composition, :μ_n)`, with
`CompositionPoint` taking both as keywords until then. It was for Bruenn's scattering
blocking in RJS96 (A7, A8), `X_N/(1 + ⅔ max(η_N, 0))` with `η_N = μ_N/T`.

EntropyEOS's reply questioned the physics first. Bruenn's formula comes from a free gas, so
its `η_N` is the kinetic degeneracy, about `E_F/T` when degenerate; the tables' `μ_n − m_n`
also holds the mean-field potential and the effective mass. At `T ≈ 1 MeV` it is −15 MeV at
`log ρ` 14.42, `Yₑ` 0.5 (SRO LS220, DD2), where the free gas's `E_F(n_n)` is 37 MeV, so the
table's value would turn the blocking off where it is strong; and 598 MeV against 136 MeV at
`log ρ` 15, `Yₑ` 0.1 (DD2). Had the fields been wanted, the identity `μ_n − μ_p = μ̂ − Q`
would not have fixed their common shift, which is what the blocking reads: the tables'
reference masses differ (SRO and O'Connor–Ott LS220 `m_n` for both; DD2 and SFHo `m_u`, so
"as EOS-12 shifts `muhat`" would have left them about 8 MeV high with the draft's acceptance
test still passing). They proposed measuring the reference mass per table against the ideal
gas, an absolute acceptance test, and storing `μ_n` alone, since `μ_p = μ_n − μ̂ + Q` holds
at every node.

This package agreed with the physics point: the mean field shifts the initial and final
nucleon alike, and only the phase space counts. In A5 the same symbols mean the
thermodynamic potentials, and there the table's are right (EOS-12's `μ̂`), as they are in
the absorption blocking (A13, A14), where `U_n − U_p` shifts the Q-value. Erik withdrew
EOS-13. The blocking is now the free non-relativistic gas's, from `n_N = X_N n_b` and `T`,
which `RJS96Rates` already has, so nothing is needed upstream, not even the baryon mass on
the device. Measured against the exact `ξ = F₋½/(2F_½)` over `η ∈ [−8, 40]` (the trapezoid
rule in `u = √x`): Bruenn's interpolation with the exact `η` is off by up to 26% (at `η = 0`), the
same with `η → E_F/T` by about 25%, and `X/√(1 + (⅔ E_F/T)²)`, which was taken, by 4.9% (at
`η = 0`), with both of Bruenn's limits. `CompositionPoint` lost its two fields and the
keywords, the probe was removed. No neutrino test had read a table, so no validated number
changed; the cgs reference in `test/neutrino_rates_tests.jl` follows the new blocking.

The same reply announced EntropyEOS 2.4.1, which corrects EOS-12's `μ̂` on O'Connor–Ott
LS220 by Q (its `munu`, which 2.4.0 trusted, subtracts a further Q above 10⁸ g/cm³); this
package moves to it separately. Their unconfirmed hint that O'Connor–Ott LS220's density
counts baryons in `m_n` rather than `m_u` went back to them as a question, with whether
`m_B_table_g` and `m_B_star_g` are the same mass. The hint did not hold: from the first
law at fixed `ρ` and `Yₑ` (`m_B = ∫T ds/Δε`, `log ρ` 4–8, `T` 2–60 MeV, Richardson to zero
step) the baryon mass is `m_u` on O'Connor–Ott LS220 (0.99999), DD2 and SFHo (1.00000),
and `m_n` on SRO LS220 (1.00866 `m_u`); the `−T ln(m_n/m_u)` residual was in that table's
`mu_n`, `mu_p`, which nothing here reads. The two masses differ by `κ`, each paired with
its own density, `n_b = ρ★/m_B★ = ρ_table/m_B_table`, which `RJS96Rates` already did;
`m_B_table_g` is what the EOS is built with, so SRO LS220 needs `M_NEUTRON_G`. Both went
into `CODE.md`'s "Leakage".

**2026-11-26, EntropyEOS 2.4.1.** EntropyEOS 2.4.1 (its PR 17, 63f4374) fixes `μ̂` and `μ_ν`
on O'Connor–Ott LS220, which 2.4.0 had off by `Q = 1.293 MeV`: `μ̂` too high (`muhat + Q`)
and `μ_ν` too low (`mu_e − muhat − Q`). 2.4.0 had read the table's `muhat` convention off its
`munu`, which differs from `mu_e − muhat` by `−Q` above 10⁸ g/cm³ and not below, and taken
the larger region to be right. Reviewing this package's EOS-13 draft (entry above) showed the opposite:
every table's raw `muhat` includes `Q`, O'Connor–Ott LS220's as well (in the hot, dilute
region its `muhat` is `Q + T ln[(X_n/X_p)(m_p/m_n)^{3/2}]` to 10 keV on both sides of
10⁸ g/cm³, and in uniform matter SRO LS220's to 0.05–0.2 MeV), and that table's `munu`
subtracts a further `Q` above 10⁸ g/cm³. So `μ_ν` is the table's `munu` below 10⁸ g/cm³
and `munu + Q` above. The Hempel tables (DD2, SFHo) and SRO LS220 are unchanged. EntropyEOS
now reads the convention off the free nucleons, for the composition and for the cold
β-equilibrium slice alike; O'Connor–Ott LS220's slice moved with it, `Yₑ` at 10¹² g/cm³
from 0.211 to 0.193 (SRO LS220: 0.194).

This corrects three statements above: the EOS-12 request's premise that this table's
`munu` "lacks `−Q` below 10⁸ g/cm³" (it has an extra `−Q` above), and, among 2.4.0's
differences, "`μ_ν` is the table's `munu` − Q" below 10⁸ g/cm³ and "the measured
O'Connor–Ott offset is −Q" (both 0). The rates were right throughout: they take
`η_ν = μ_ν/T` and `(μ̂ − Q)/T` from the composition as it is, so only their input changes.
`[compat]` moved to `"2.4.1"` in the package and in `coupled/`, so that no resolution
admits 2.4.0's values. Nothing in the suite reads O'Connor–Ott LS220 (the table tests read
DD2; the rates' tests the synthetic table), so no test or reference value changed.

**2026-11-26.** EOS-14 landed in EntropyEOS 2.4.2 (EntropyEOS PR 19, registered in
General): a warm `evaluate` samples its bracket's ends only when the solve heads for one,
its output 2.4.1's bit for bit but for `iters` where the entropy lies outside the extended
window; `evaluate_windowed` is unchanged. Measured before the release, with EntropyEOS
pinned to the merge commit (d2829e4) beside 2.4.1 in one job each (study `eos14-1`,
`jobs/eos14-*.toml`; DD2 star, M2, `Float64`, ns a cell): `face_fluxes` 23.6 → 18.6 on an
H100 and 52.8 → 38.4 on a 192-core Trillium node (8 ranks of 24 threads), the right-hand
side 48.2 → 43.5 and 113.6 → 99.7, a step 281.2 → 268.5 and 447.3 → 406.8 (Trillium jobs
1419587, 2942609); `recover`, `stage_solve` and `reset`, through `evaluate_windowed`,
unchanged. At Erik's request `[compat]` went to `"2.4.2"`, in the package and in
`coupled/`, and the EOS-14 entry left `test/prerequisite_tests.jl`'s performance-only list.
The request as it was written:

> **Why.** `evaluate(eos, ρ, s, yₑ, u_guess)` on a table solves `s(x, u, y) = s`
> for the log-temperature `u` (`solve_u`), and samples both ends of the
> extended bracket first, before its warm start is used: two of the five or so
> B-spline samples of a warm evaluation, whose result (the entropy window)
> only `evaluate_windowed`'s callers read. On the DD2 star the face states
> and the ghosts' `P` are a little over half of a step and spend half of their
> `solve_u` on those two samples (the profile of `bin/profile.jl`).
>
> **API.** None new: `evaluate` faster.
>
> **Semantics.** From a warm start, `solve_u` iterates first and samples an
> end of the bracket only when an iterate leaves it or the iteration stalls;
> the same converged `u` to the solver's tolerance, the same flags.
> `evaluate_windowed` keeps its window.
>
> **Upstream acceptance.** `evaluate` on a real table at random states, from
> cold and from warm starts at several distances, agrees with today's to the
> solve's tolerance, with the samples counted.
>
> **Downstream check.** None by `hasmethod`; `bin/benchmark.jl case=dd2`'s
> `face_fluxes` and `fill_primitives` rows.

**2026-11-26, later.** EntropyEOS accepted EOS-15 with four changes, and Erik accepted them
for this package: the lower bound is `ρ_min·(1 − face_slack)`, since between it and `ρ_min`
level 1 still solves (the request and "The two levels" had said it decides by `D` alone
below `ρ_min`); the atmosphere keeps the `YE_FLOORED`/`YE_CEILED` bit that
`clamp_yₑ(D_Y/D)` sets without a solve; a named `policy_atmosphere(eos, in, proj, pol)`
replaces `apply_policy(…, nothing, …)`; and its output reports `converged_newton`, no
iterations, `solved = false`, as level 1's `ρ_FLOOR` and `ρ_CEIL` branches do, where the
workaround's `nan_safe_out` said `failed_max_iter`. This package added to the request that
both functions be kernel-safe at `Float32` and `Float64` and use only interface methods an
EOS wrapper already forwards. Nothing here reads `base.result` or `solved`, and no test
expects the atmosphere's flags to be `ATMOSPHERE` alone. EntropyEOS also restated EOS-16's
mechanism (the Newton never clamps `s`; the temperature solve pins at `u_ext_lo`) and asked
two questions: on the DD2 star over 50 M (`bin/s_floors.jl`, Trillium job 2942711, 873
steps on M1) the step limiter floors the entropy on 362 non-atmosphere cells a step on
average, at most about 550, about 0.8% of the star, while a cold recovery of `uⁿ⁺¹` finds
none, so the cells below the edge appear within a step, where every recovery but the first
stage's predictor is warm; and each step's first recovery is cold, from `state_guesses`.

**2026-11-27.** EntropyEOS 2.4.3 (EntropyEOS PR 20, its own proposal after the EOS-14
measurement: `con2prim`'s residual called `evaluate_windowed` only to clamp the Newton's
step in `s` to a quarter of the window): each table carries a lower bound on the window's
width, a new optional interface method `s_width_bound` (default 0); a step within a
quarter of it is taken without sampling the window, and the residual calls `evaluate`.
Outputs are 2.4.2's bit for bit but for `iters` beyond the extended window. Measured
before the release on its head (eb50ad1), with `GeometricEOS` forwarding the method,
against 2.4.2 (study `window-bound-1`, `jobs/window-bound-*.toml`; DD2 star, M2, `Float64`,
ns a cell, one run each): a step 269.3 → 257.9 on an H100 (job 1419867), 408.9 → 407.2 on a
192-core Trillium node, 8 ranks of 24 threads (job 2943920), within the node's run-to-run
variation of its phase rows (5–17%); the phase rows, cold recoveries outside a step, did not
move on the H100. At Erik's request `[compat]` went to `"2.4.3"`, in the package and in
`coupled/`, `GeometricEOS` forwards `s_width_bound`, and `test/units_tests.jl` checks the
forward on the synthetic table (8.42 there; 0.545 on DD2), the only test that would notice
it missing.

**2026-11-27, later.** EOS-15 landed in EntropyEOS 2.5.0 (EntropyEOS PR 21) as accepted,
with one addition: `policy_decides` is also false above level 1's density ceiling,
`ρ_max·cosh(w_cap)·(1 + face_slack)`, where level 1 decides by `D` alone, which matters only
for an `atm_trigger` above `ρ_max·cosh(w_cap)/ρ_min`. At Erik's request the workaround went
(this package's `policy_decides`, which read the unexported `proj_ρ_min` and
`pol_atm_trigger`, and the `nan_safe_out` placeholder): `two_levels` asks
`EntropyEOS.policy_decides` and takes `policy_atmosphere`, the two-phase recovery's first
pass leaves those cells out of the second and the third asks again, and `[compat]` went to
`"2.5"`, in the package and in `coupled/`. What changes downstream: the cells between
`ρ_min·(1 − face_slack)` and `ρ_min` skip the solve too, and the skipped cells' flags carry
the `YE` bit and their `base.result` reads `converged_newton`; the states are the same. The
EOS-15 probe was retired and the two names joined `test/prerequisite_tests.jl`'s list.
Measured after the switch (study `perf-current-1`, `jobs/perf-current-*.toml`; M2, H100,
job 1425194): the polytrope's step from 191.6 to 84.9 ns a cell, the DD2 star's from 257.9
(EntropyEOS 2.4.3's head) to 188.4. The cause is the lower bound: after one step 14% of the
polytrope's cells (68160 of 491520 on M2's mesh at `N = 8`, all atmosphere) have `D` just below
`ρ_min`, inside `[ρ_min·(1 − face_slack), ρ_min)`, which the workaround's bound `ρ_min` still
sent to a solve and to the uncompacted second pass. A 192-core Trillium node (job 2951444):
the DD2 star 399.5 ns, the polytrope 192.9. The request as it was last written
(2026-11-26):

> **Why.** `apply_policy` sends every finite input with `D < atm_trigger·ρ_min`
> to the atmosphere whatever level 1 returned, and on a table such inputs are
> most of a run's atmosphere and its dearest recoveries (EOS-16). A caller
> that skips level 1 there needs the decision and the output EntropyEOS's own
> call would give, without its unexported internals.
>
> **API** (exported; as EntropyEOS proposed it and Erik accepted, 2026-11-26).
> ```julia
> policy_decides(eos, in::Con2PrimIn, proj::ProjectionOptions, pol::PolicyOptions) -> Bool
> policy_atmosphere(eos, in, proj, pol) -> Con2PrimSafeOut   # meaningful where policy_decides
> ```
>
> **Semantics.**
> - `policy_decides` is true exactly where `apply_policy` writes the atmosphere
>   for every level-1 output, and level 1 would run a solve: a finite input,
>   `B² ≥ 0`, `proj_ρ_min·(1 − face_slack) ≤ D < pol_atm_trigger·proj_ρ_min`
>   (below that level 1 decides by `D` alone, without a solve).
> - `policy_atmosphere` there returns the state `apply_policy` writes after
>   `con2prim_safe`, bit for bit — the state, `cons` and the `EOSPoint` — with
>   `policy_flags = ATMOSPHERE` plus the `YE_FLOORED` or `YE_CEILED` that
>   `clamp_yₑ(D_Y/D)` sets (no solve needed), and, as level 1's own `ρ_FLOOR`
>   and `ρ_CEIL` branches, `base.result = converged_newton`, no iterations,
>   `solved = false`. Outside `policy_decides` it is unspecified but does not
>   throw.
> - Both are `@inline`, allocation-free and non-throwing, generic over `T`, and
>   run in a GPU kernel on an `EOSTableView`; they call only interface methods
>   an EOS wrapper already forwards (or the request names any new one).
>
> **Upstream acceptance.** On random inputs either side of both bounds, where
> `policy_decides`, the state, `cons` and the `EOSPoint` equal
> `apply_policy(con2prim_safe(…))`'s bit for bit and the flags are as above;
> elsewhere it is false. Both evaluated in a kernel (or isbits-only) at
> `Float32` and `Float64`.
>
> **Downstream check.** `policy_decides` and `policy_atmosphere` exported.
>
> **Workaround** (marked `EOS-15` in `src/con2prim.jl`, `policy_decides`
> and its two callers): the bounds from the unexported `proj_ρ_min` and
> `pol_atm_trigger`, and `apply_policy` on the unexported `nan_safe_out(T)`,
> whose `policy_flags` are 0. Only for the skip of level 1 in "The two levels"
> ("Primitive recovery"); without it, nothing. Its lower bound is `ρ_min`, not
> `ρ_min·(1 − face_slack)`, so in that band (10⁻⁷ of `ρ_min` wide at `Float64`) level 1
> still solves before the policy discards it; the state is the same either way. On
> landing, the workaround goes; the hand-off's third pass then checks `policy_decides`
> again and takes `policy_atmosphere`'s output without `apply_policy`.

### SpacetimeMetrics

**Step 2.** SM-1 was added in step 2; the 432 bytes per call of
`ExtrinsicCurvature(m, p)` were measured in step 2 (Julia 1.11 and 1.13).

**Step 2.** SM-1 was added in step 2:

*SM-1 — Allocation-free extrinsic curvature (wanted, step 9; workaround).*

The `Analytic` provider needs `K_ij` at every cell of every right-hand side, inside a kernel.
SpacetimeMetrics 1.6's `ExtrinsicCurvature(m, p)` allocates 432 bytes per call (Julia 1.11 and
1.13, Kerr-Schild), which a device kernel cannot do, and it differentiates the metric a second time
where the provider already holds one `dmetric` result.

**What.** Make the existing method allocation-free, and add a method that takes the result of one
`dmetric` call.

**API.**
```julia
ExtrinsicCurvature(m::AbstractMetric, p::AbstractVector) -> SMatrix{3,3}     # unchanged, 0 bytes
ExtrinsicCurvature(g::SMatrix{4,4}, dg::SArray{Tuple{4,4,4}}) -> SMatrix{3,3} # new; dg[a,b,c] = ∂_c g_ab
```

**Semantics.**
- The same `K_ij = −(∂ₜγ_ij − D_iβ_j − D_jβ_i)/(2α)` as today, symmetric.
- `ExtrinsicCurvature(m, p) == ExtrinsicCurvature(dmetric(m, p)...)`.
- Generic in the element type (dual numbers included), `isbits` in and out, no allocation.

**Upstream acceptance.**
- `@allocated ExtrinsicCurvature(KerrSchild(1, 0.5), p) == 0` after a warm-up call, and the same
  for the new method, at `Float64` and `Float32`.
- The two methods agree bit for bit on Kerr-Schild, boosted Kerr-Schild and a gauge wave.

**Downstream check.** `test/prerequisite_tests.jl`, "SM-1": the item has landed when the new
method exists (`hasmethod`) and the old one allocates nothing (`@allocated`); then the upstream
`K_ij` must agree with this package's `extrinsic_curvature` to 1e-13 of `max |K|` on boosted
Kerr-Schild.

**Workaround** (amended in step 2): `extrinsic_curvature(α, β, sdg)` in `src/metric.jl`, marked
`SM-1`, computes `K_ij` from the provider's own `dmetric` result. It agrees with upstream's to
4.3e−16 (measured in step 2). When SM-1 lands, `metric_gradient(::Analytic, …)` calls
`ExtrinsicCurvature(g, sdg)` and the local function goes.

**2026-10-14.** SM-1 landed in SpacetimeMetrics 1.7.0.

**2026-10-14.** SM-1 landed 2026-10-14, SpacetimeMetrics 1.7.0: done; the compat is
`SpacetimeMetrics = "1.7"` (which requires Julia 1.11, the floor), and the prerequisite test
compared upstream's `K_ij` with the former workaround's formula, kept in the test, and checked that
both methods allocate nothing. The probe was retired 2026-10-14, `SpacetimeMetrics = "1.7"`
guaranteeing it: the comparison with the formula moved into `test/pointwise_tests.jl`'s
metric-provider testset (what it checks today in `CODE.md`, "SpacetimeMetrics"); the SM-1 downstream
check above was retired with it.

## The equations

**2026-10-13, step 2 — Pointwise physics.** *(Done, 2026-10-13, on `claude/step-2-pointwise`.)*

`CODE.md`: "Maxwell", "Ohm's law and the conductivity", "Stress-energy for the spacetime",
"Riemann solver", "The electromotive force for `A`", "Sources", "Metric providers" (pointwise).
Waits: none.

Changes:
- **`src/flux.jl`:** `physical_flux(m, cons, prim, E, B, ::Val{d}) -> NTuple{10}` and
  `light_cone(m, Val(d))`.
- **`src/riemann.jl`:** `riemann_flux(::Val{:llf | :hlle}, …)`.
- **`src/ohm.jl`:** `Vacuum`, `Constant`, `DensityProfile` and `IdealConductor`, plus
  `ohm_current`.
- **`src/stress_energy.jl`:** `(𝓔, S_i, S^ij)` and `T4_lower`.
- **`src/sources.jl`:** geometric sources in both the Valencia form and the `½√−g T^{ab}∂ⱼg_ab`
  form, and the Maxwell and gauge sources.
- **`src/emf.jl`:** the pointwise UCT–HLL EMF from four edge states.
- **`src/metric.jl`:** `Flat()` and `Analytic(m)`, evaluated pointwise via SpacetimeMetrics. This
  is the one place the derivative index order is converted.

*(Amended in step 2:)* as built, a face state is the tuple `(cons, prim, E, B)`, so the solvers are
`riemann_flux(Val(:llf | :hlle), m, L, R, Val(d))`; the EMF is
`uct_hll_emf(m, E, Bᵃ, Bᵇ, Val(d))`; a provider answers `point_metric(p, t, x)` and
`metric_gradient(p, t, x)`, the latter a `MetricGradient` with `dg[j,a,b] = ∂_j g_ab` and `K_ij`;
the conductivity is `conductivity(model, prim)`. `src/metric3.jl`'s products became `mul3` (plain
`*` and `+`) so that a kernel stays bit-identical to the host. The test file is
`test/pointwise_tests.jl`, and `test/Project.toml` gained ForwardDiff.

Accept:
- **Consistency:** `F(U, U)` equals the physical flux for both solvers. The direction-`d` flux
  equals the permuted direction-1 flux in flat space.
- **The signs `CODE.md` says a test pins:**
  - `∂ₜE = ∇×B − j` and `∂ₜA = −E − ∇Φ` in flat space;
  - the shift terms against IllinoisGRMHD's ideal `∂ₜA_i = ε_ijk vʲBᵏ − ∂ᵢ(αΦ − βʲA_j)`, with the
    coordinate velocity, on random states and metrics.
- **Sources:** the two momentum-source forms agree to round-off on Kerr-Schild at random points.
- **Stress-energy:** `n^a n^b T_ab = 𝓔` and `−γ_i^a n^b T_ab = S_i`.
- **Ohm:** `j = 0` for `E = −v×B` with `q = 0`.
- Everything is kernel-callable, and compiles at Float32.

*(Measured in step 2, worst over Julia 1.11 and 1.13:)* consistency 0 (LLF) and 2.2e−16 (HLLE);
the relabelled directions 4.7e−16 (flat) and 6.8e−16 (Kerr-Schild); the plane wave 6.3e−16; the
IllinoisGRMHD EMF 1.4e−15; the momentum-source forms 5.4e−16; the projections of `T_ab` 8.0e−16;
`|j|` at `E = −v×B` 2.3e−16 of `σW|B|`; the layer is bit-identical in a CPU kernel at `Float64` and
`Float32`, inferred and allocation-free. Beyond the list: HLLE with the UCT EMF is the exact upwind
solver of vacuum Maxwell in a constant curved metric (3.9e−16), and the energy source is Banyuls et
al.'s (5.6e−16). Every bound is at least ten times the measurement; `CODE.md` has the rest.

### Matter: total energy and momentum

**Step 2.** `geometric_source` in `src/sources.jl` was built in step 2,
and the agreement of its two forms (5.4e−16, 1.2e−15, 5.6e−16) was
measured in step 2. That the covariant form is the default was proposed in
step 2; its cost (Julia 1.11, `Float64`, one call, Apple M3 Pro: 36 ns
against 50 ns, 41 ns against 74 ns) was measured in step 2.

**2026-11-09.** The design said that `D s` is advected only as a fallback
for the primitive recovery and is reset from the recovered `s` wherever
the energy inversion succeeds (proposed; whether it earns its keep is
(open)). Amended 2026-11-09: as built, the reset rewrites `D s` only where
the policy repaired the cell, and the resynchronisation was tried and not
adopted (Erik, 2026-11-09; "Open questions").

### Maxwell

**Undated.** "The charge density is derived, not evolved" was marked
(decided). The uniform background field was first stated as
`𝔅̄ⁱ = √γ B̄ⁱ` with constant `B̄ⁱ`.

**Step 2.** The EMF's agreement with IllinoisGRMHD's form, the flux of
`𝔈`, and the plane wave in the Lorenz gauge were measured in step 2.

**Step 5.** Amended in step 5: the densitized `𝔅̄ⁱ` is the constant
(proposed in step 5), not `B̄ⁱ`.

### Ohm's law and the conductivity

**Step 2.** That the models are in `src/ohm.jl` and that
`conductivity(model, prim)` takes the whole primitive state, with
`DensityProfile`'s form, `IdealConductor`'s handling and the `σ = 0` mask,
was proposed in step 2; the current at `E = −v × B` (2.3e−16) and the
fluid-frame bracket (4.4e−16) were measured in step 2.

**2026-10-14.** σ → 0 where the plasma is magnetically dominated was
decided by Erik 2026-10-14, after step 3's review. That `μ_max` is required
and has no default, and that a physically motivated larger value trades a
small fallback rate, were decided by Erik 2026-10-14. A globally
convergent stage solve for that regime, a bracketed search over the
fluid's rapidity that leaves no fallback at `f ≤ 0.03` and 0.02% at
`f = 0.1`, is kept on the branch `claude/step-3-bracketed-stage-solve` and
is not in the code.

**2026-10-14, step 3, after review.** *(Amended in step 3 after review; decided by Erik 2026-10-14:)* the fallback rate was not
acceptable — with the predictor's non-ideal fraction `f = |E★ + v×B|/|B|` fixed, the corner
`b²/ρ ≥ 10`, `σΔt ≤ 10²` fell back on 0.17%, 3.5%, 8.0% and 20.9% at Γ = 2 for
`f = 10⁻³, 10⁻², 0.1, 1`. Two remedies were built: a globally convergent bracketed stage solve
(kept, unmerged, on `claude/step-3-bracketed-stage-solve` for a draft PR) and, in the code, σ → 0
where the plasma is magnetically dominated. Added: `MagnetizationCutoff(model, μ_max)`
(`src/ohm.jl`), a `C¹` taper of any finite σ in `μ = B²/D` from `μ_max/10` to `μ_max`, constant
within a stage; `conductivity(model, prim, μ)` and `magnetization(m, B, D)`. Accept: the
sweep asserts, at fixed `f ∈ {10⁻³, 10⁻², 0.03, 0.1, 0.3, 1}` with the cutoff, no fallback at
`f ≤ 0.1` over the whole grid at every Γ; the model's own testset (continuous, monotone, zero
beyond the taper, refuses `IdealConductor`, bit-identical in a CPU kernel, allocation-free,
inferred, and `MagnetizationCutoff(model)` without `μ_max` throws). `μ_max` is required, with no
default: each case and driver states its own (decided by Erik 2026-10-14), and the tests pass it
explicitly. Measured: `μ_max = 10`, the largest tested at which sixteen seeds (41,472 problems per
Γ and `f`) show no fallback at `f ≤ 0.1` (nor at `f ≤ 0.3`); at `f = 1`, 0, 3, 3 (Γ = 4/3, 5/3,
2). The table, and the fallbacks a physically motivated `μ_max = 50–100` costs, are in `CODE.md`,
"Ohm's law and the conductivity".

**Step 3.** `conductivity_slope` was proposed in step 3.
`MagnetizationCutoff` as built was proposed in step 3 (the conductivity
table gave "(step 3)" for its use). The safe value `μ_max = 10` was
measured in step 3.

**Step 6.** `μ = +∞` where `D ≤ 0` was proposed in step 6.

**2026-11-17, step 12, after review: the case takes the density.** Erik
approved the threshold as a density in the magnetized case ("Yes, build it",
passed on by the step-11 session). `DensityProfile` gained the keyword form
`DensityProfile(σ₀; ρ_cut, power)`, `ρ_atm = ρ_cut` with `cutoff = 1`; its
positional `cutoff · ρ_atm` form is unchanged. `magnetized_tov_case`'s
`cutoff = 10_000` became `ρ_cut = 1e-6` (proposed in step 12), and the study
scripts' key `cutoff` became `rhocut`. Since `10⁴ · 10⁻¹⁰` is `10⁻⁶` in
`Float64`, as are the other studied products (`100 · 10⁻¹⁰`, `10⁴ · 10⁻¹²`,
`10⁶ · 10⁻¹²`), the conductivity at every studied point is bit for bit what
the studies ran, so their records stand without a rerun; the new testset checks
it on the initial data at 15625 points, and that σ is the same at
`ρ_min = 10⁻¹²`.

**2026-11-16, step 12, after review: the threshold is a density.** In the
evolved spacetime, at `h = 0.5`, `ρ_min = 10⁻¹²` with `cutoff = 10⁴` (σ zero
below `10⁻⁸`) drifts as `ρ_min = 10⁻¹⁰` with `cutoff = 100` does, and
`cutoff = 10⁶` (`10⁻⁶`) as `10⁴` at `10⁻¹⁰` does, to three digits at 10 M
(jobs 2873331–2873334). `CODE.md` had listed among the cutoff's costs that it
scales with `ρ_min`; the measurement says the threshold should not: it belongs
to the star, `ρ = 10⁻⁶` here (proposed in step 12), and the case's
`cutoff · ρ_min` is a parametrization that has to be rescaled with `ρ_min`.
The case taking the density itself was proposed (built the next day, above).

**2026-11-15, step 12, later.** The shape was kept, but the magnetized star
needs its own threshold: `cutoff = 10⁴` (proposed in step 12; the case's
default), measured under [Validation ladder](#validation-ladder) the same day.
The paragraph below was written before that measurement, at `cutoff = 2`.

**2026-11-15, step 12.** `DensityProfile`'s shape, which step 2 left for
rung 6 to settle "against Palenzuela (2013)", is kept as proposed (proposed in
step 12): the profiles in use are of its family (GRaM-X's resistive module,
`σ₀ max(1 − D_atm/D, 0)²`; Dionysopoulou, Alic & Rezzolla 2015, a smoothed
step at `100 D_atm`), and on the magnetized star the stage's fallbacks do not
move with the conductivity: 18920 of 646912 stages outside the star at
`σ₀ = 10⁶`, `μ_max = 10`; 18888 at `σ₀ = 10³`; 18528 at `μ_max = 1`; 16960 at
`μ_max = 0.1` (`h = 1`, `t = 2M`, laptop). The sentence "rung 6 settles its
shape against Palenzuela (2013)" was replaced in `CODE.md` by the decision and
its reasons.

**2026-11-16, step 12, after review.** Erik asked for step 12's decisions to be
compared with the literature (the review's notes, passed on by the step-11
session). `DensityProfile` gained `power` (`power = 2`, `cutoff = 1` is the
squared profile of Dionysopoulou et al. 2013, Eq. 50, and of GRaM-X, Eq. 61,
in `ρ`; `power = 1` bit for bit the old form). On the dipole star at
`h = 0.75` to 20 M (Trillium, jobs 2870559, 2870560) the squared profile drifts
in the shell by 0.132 at threshold 1 and 0.139 at 100, against 0.139 for the
linear one at 2 and at 100, with the same share of fallbacks in the band
(49.2%, 48.1%). So "the shape is kept" stands (proposed), and the threshold,
not the shape, decides. `CODE.md` now says that the case's `10⁴ ρ_min` is
above every published threshold (`D_atm`; `100 D_atm` in Dionysopoulou, Alic &
Rezzolla 2015, for binaries; 50–400 `ρ_atm` for Palenzuela 2013's
force-free switch), why, and what it costs; and that the magnetization or
field-energy switch stays the open question, with Palenzuela 2013's as the
nearest published version. Citations corrected: the Ohm section said
Dionysopoulou, Alic & Rezzolla 2015 alone, a binaries paper; the magnetized
star's source is Dionysopoulou et al. 2013 (arXiv:1208.3487). Rung 6 said "a
vacuum dipole exterior (Palenzuela 2013)": Palenzuela 2013 has a force-free
exterior around a rotating star; the electrovacuum dipole exterior is
Dionysopoulou et al. 2013's (LORENE), and step 12's exact form is Wasserman &
Shapiro 1983. The conductivity table's row named Palenzuela 2013 for the
same reason.

### Stress-energy for the spacetime

**Step 2.** `stress_energy` and `T4_lower` in `src/stress_energy.jl` were
built in step 2, and their checks (8.0e−16, 5.5e−16, 1.2e−15, 3.3e−16)
measured in step 2.

## Thermodynamics

**Undated.** "EntropyEOS everywhere" and "Analytic EOSes come from
EntropyEOS" were marked (decided). The bullets "Analytic EOSes come from
EntropyEOS" and "A polytrope is a Γ-law at fixed entropy" were amended with
`PLAN.md`.

**Step 1.** The units adapter `GeometricEOS(eos; density)` was proposed
in step 1; the density unit 6.1758e17 g/cm³ and the adapter's agreement
(9.1e-15; 3.0e-15 and 8.4e-13) were measured in step 1. EOS-2 landed
before step 1, so the synthetic table serves only as the table the units
adapter is checked on (amended in step 1).

**Step 5.** The warm-start bullet used to say: "Warm starts (`u_guess`,
the previous `log₁₀ T`) are carried per cell in the primitive set and
passed to every EOS call, including those at reconstructed face states."
Amended in step 5: every recovery is seeded from the state itself
(proposed in step 5), and not from `P`. The recovery cost of 0.86 µs a
cell on the Alfvén wave was measured in step 5.

**2026-10-23.** Decided by Erik 2026-10-23, amended 2026-10-24: the
right-hand side is pure in `(u, t)` outside a step; a step is pure in `uⁿ`
— the step cache.

## Primitive recovery

**Undated.** The pure-hydrodynamic recovery (subtract the electromagnetic
energy and momentum, project to EntropyEOS's scalar form with `B² = 0`, call
`con2prim_safe`) was marked "(decided)" in `CODE.md`.

**2026-10-13, step 1 — Units, variables and the 3+1 primitive recovery.** *(Done, 2026-10-13, on `claude/step-1-recovery`.)*

`CODE.md`: "Conventions", "Thermodynamics", "Primitive recovery". Waits: none. EOS-2 had landed,
so the tests run on `IdealGasEOS`; the synthetic table checks the units adapter (amended in
step 1).

Changes:
- **`src/units.jl`:** geometric ↔ EntropyEOS run units, with one density factor and κ. *(Step
  1:)* `EOSUnits`, and `GeometricEOS`, an `AbstractEOS` that applies the factor inside the EOS
  interface.
- **`src/variables.jl`:** index constants and `NTuple` accessors for the 10 cell variables and
  for `P`'s layout.
- **`src/metric3.jl`:** an `isbits` pointwise `Metric3{T}` (α, βⁱ, γ_ij, γ^ij, √γ), with the
  ε-tensor cross products and `ideal_E`.
- **`src/prim2con.jl`:** `prim2con(eos, m, prim, E, B) -> cons`, the 3+1 form including the EM
  parts.
- **`src/con2prim.jl`:**
  - `con2prim_hydro(eos, opts, pol, m, cons, E, B, guesses) -> (prim, flags)` subtracts the EM
    parts, projects, calls `con2prim_safe` in hydro mode, and rebuilds `vⁱ`.
  - `con2prim_ideal(…)` is the `B² ≠ 0` call used as the ideal seed.

Accept:
- `con2prim_hydro ∘ prim2con` is the identity on random states, to 1e−12 relative in the
  conserved variables and, in the primitives, to EntropyEOS's own conditioned bounds (errors
  divided by `κ_ρ` and `κ_s`, below 3e−11 and 1e−10; see EOS-2). A raw 1e−12 in the primitives
  is not attainable (proposed in step 0). *(Step 1:)* "relative" is per component for `D`,
  `D Yₑ` and `𝔈`, and against the energy density `τ + D` for `S_i` and `τ`; `√γ D s` is not an
  input of the recovery and is checked through `s` (proposed in step 1). At EntropyEOS's default
  tolerance this measures 9.8e−13, since 1e−12 is `con2prim`'s own stopping criterion; so the
  conserved round trip is asserted with `Con2PrimOptions(tol = 1e−14)`, where it measures at most
  5.4e−14 (`τ` per itself, Julia 1.11; 4.6e−14 at 1.13), over 18× inside the bound, and the
  default-tolerance number is recorded (amended in step 1 after review).
  - `W ≤ 10`;
  - random metrics, from Kerr-Schild at random points and random boosts;
  - random E and B with EM energy up to 100× the fluid's.
- `con2prim_ideal` recovers `v` when `E = −v×B`.
- The units adapter round-trips, and `M☉`'s density unit equals 6.176e17 g/cm³ to 1e−4.
- The atmosphere flags are exercised.
- Everything is callable from a CPU kernel.

**Step 0.** The statement that the recovery's inversion is conditioned, not
uniform, is an amendment of step 0. Step 0 measured the raw 8.9e−10 in `s`
that `CODE.md` cites ("Primitive recovery"), while over step
0's prerequisite test's 24 states (retired with EOS-2's probe, 2026-10-14)
the conditioned errors were at most 2.1e−14 in `ρ` and `w` and 1.7e−13 in
`s`.

**Step 1.** The scalar form first said `S_⊥ = 0`; it was amended in step 1
to `S_⊥ = |S|`, for the reason now in `CODE.md` ("Primitive recovery").
The velocity rebuilt as `vⁱ = tanh w · Sⁱ/|S|`, measuring `S_i` and `τ`
against the energy density `𝓔 = τ + D`, and `con2prim_hydro` returning
EntropyEOS's policy flags as they are were proposed in step 1. Step 1
measured the 7e-11 in the conserved `D` of the round trip (the literal
`vⁱ = Sⁱ/(ρhW²)`) against 4e-14, and the round-trip errors through the 3+1
layer (`test/recovery_tests.jl`). The conserved round trip with
`Con2PrimOptions(tol = 1e−14)` and its conditioned primitives (3.0e−14 in
`(ρ, w, v)`, 2.7e−13 in `s`) were measured in step 1, and amended in step 1
after review, which found the default-tolerance assertion fragile. Step 1
measured 5.1e−14 and 5.4e−14 (against `𝓔`, and `τ` against itself) at
`Γ = 5/3` at Julia 1.11, before the metric products stopped contracting.

**Step 2.** Amended in step 2: the conserved round trip at `tol = 1e−14`
that `CODE.md` states ("Primitive recovery": at `Γ = 2`, at Julia 1.11 and
1.13 alike) is step 2's, after the metric products stopped contracting (see
"Precision and devices").

**Step 1.** `PLAN.md`'s sharp edge on EntropyEOS's output velocity (take the
magnitude from the returned rapidity, not from `|S|/(ρhW²)`) was amended in
step 1.

**Step 3.** `con2prim_hydro` was split at the fluid's share (`field_budget`,
`fluid_recovery`) in step 3, so that the stage solve calls the same recovery
bit for bit.

**2026-10-21.** Decided by Erik: one exception, the one decision this
package adds to EntropyEOS's policy: where the flags say the policy raised
the density to the atmosphere's without resetting the state
(`FLAG_POL_ρ_FLOORED`, EntropyEOS 1.1, EOS-8), both recoveries return the
atmosphere at rest. Until 2026-10-22 it was flagged by adding
`FLAG_POL_ATMOSPHERE` to the discarded state's flags.

**2026-10-21.** The sharp edge on EntropyEOS's levels was added, with this
package's atmosphere rule of 2026-10-21.

**2026-10-22.** Decided by Erik: the atmosphere replacing a floored state is
flagged `FLAG_POL_ATMOSPHERE | FLAG_POL_ρ_FLOORED` — the replacement and its
cause ("Floors, the atmosphere and the magnetosphere"). The same day's
experiment (`claude/no-collapse-to-atmosphere`) emulated the decision
EntropyEOS 2.0 later made upstream for "τ above the hottest state": where
keeping `D` at the momentum puts `ρ` below `ρ_min`, the `ρ_min` face is
taken instead and level 2 writes the atmosphere at rest.

**2026-10-23.** **Measurement (2026-10-23): recovery counts and costs**
(branch `claude/recovery-cost`, not a PLAN.md step; `bin/recovery_cost.jl`,
which redefines the recovery's two `con2prim_safe` calls and the passes
in-process and is the code bit for bit with its counters off; Julia 1.13,
Apple M3 Pro, one thread, load 4–15 on 12 cores; ideal gases as the cases
set them). Per owned cell and SSP3(4,3,3) step the scheme makes **11
recoveries that run EntropyEOS's cold seed** — 3 right-hand sides, 3 stage
limiters, 1 step limiter, 4 stage predictors (or `IdealConductor`'s single
ideal recovery): `state_guesses` gives `s` but no `w`, and `con2prim` runs
`cold_seed` whenever `s` or `w` is missing — plus the stage iterations,
which are warm (0 to 5.5 a step). The conserved bounded ghost fill
(emulated: step 8's first fill, the tree at 7605986) adds
`3((N + 2G)/N)^D − 3` ghost recoveries (1.8 in 1D at `N = 10`, 2.7 in 2D at
16, 13.1 in 3D at 8: the 5.36 holds); the primitive fill (this tree's)
none. A cold-seeded call costs 0.75–1.3 µs (2.0–2.2 µs in the 3D blast,
with about 4 Newton iterations and 4% nested fallbacks), a warm iteration
0.22–0.25 µs; recoveries are 48–53% of the step on the 1D waves (100 cells,
where kernel launches dominate the rest), 67–75% on the tubes and in 2D,
73% in 3D, and 51–82% with the conserved fill (whose step is 5–15% longer
in 1D and 2D, 64–74% in 3D). Pointwise, `con2prim_safe` from a warm start
10⁻³–10⁻² away costs 0.4–0.7 µs on the Γ = 5/3 gas against 1.4–1.7 µs cold
(median) and 2.4–3.5 µs on EntropyEOS's synthetic table through
`GeometricEOS` against 10–11 µs; the advected `s` alone saves nothing (the
same time and iterations as fully cold). Estimated savings, as a fraction of
the step, primitive fill / conserved fill (the recorded calls of three steps
replayed both ways):

| case | recoveries / cell / step | share of step | (a) step-local seeds | (b) reuse: RHS, first predictor | (c) ghost copies |
|---|---|---|---|---|---|
| EM wave, `Vacuum`, 100 | 11 / 12.8 | 48% / 51% | 36% / 37% | 13%, 4% | — / 7% |
| Alfvén wave, ideal, 100 | 11 / 12.8 | 53% / 56% | 39% / 40% | 14%, — | — / 8% |
| resistive tube σ = 10, 10², 10³, 200 | 13.7–16.0 / +1.8 | 70–75% / 73–76% | 52–56% / 52–55% | 17–19%, 6% | — / 9–10% |
| magnetized atmosphere tube, 200 | 12.5 (3.3 no solve) / 14.3 | 67% / 70% | 48% / 49% | ≤ 19%, 6% | — / 9% |
| rotor, 64² | 11 / 13.7 | 75% / 79% | 60% / 59% | 20%, — | — / 11% |
| Orszag–Tang, 64² | 11 / 13.7 | 75% / 79% | 58% / 56% | 20%, — | — / 15% |
| spherical blast, 16³, `N = 8`, `G = 3` | 11 / 24.1 | 73% / 82% | 69% / 64% | 22%, — | — / 26% |
| resistive tube σ = 10², two levels | 16.5 / 18.4 | 70% / 77% | 49% / 48% | 16%, 5% | — / 8% |
| rotor, two levels, 7168 cells | 11 / 13.7 | 74% / 80% | 60% / 61% | 20%, — | — / 10% |

(a) seeds every recovery but the step limiter's from the cell's latest one
in the step (the cache started by the step limiter's cold recovery of
`uⁿ⁺¹`): the right-hand side's then costs 0.1 µs (its input is the stage
limiter's bit for bit), the stage limiter's 0.1 µs (0–0.2 Newton iterations
from the stage solve's last recovery, whose input is within 10⁻¹⁰ of
`τ + D` of it everywhere — bit for bit where σ = 0, in 7–12% of the
resistive tubes' cells), a predictor 0.14–0.28 µs. (b) needs no
seed: the right-hand side's owned recoveries have the stage limiter's
input bit for bit wherever the limiter wrote nothing (100% off the
atmosphere tube, 80% on it), and the first predictor the step limiter's
(non-ideal σ), so reusing those recoveries changes no result; (a) includes
most of (b). (c) every same-level ghost of the conserved fill holds its
source's `U`, and recovers its `P`, bit for bit but the sign of a zero (1.8
million checks), so exchanging `P` would replace those recoveries.
Correctness: warm-seeded answers differ from today's by at most 10⁻¹¹ in
`ρ`, `s`, `w`, never in the policy's flags, except where the thermal energy
is a tiny part of `τ` (`s` up to 1.3·10⁻⁴ at the atmosphere tube's front,
within EntropyEOS's conditioned bound); run with real step-local seeds the
final states move by 4·10⁻¹⁴ (tube), 6·10⁻¹³ (rotor), 1·10⁻¹² (atmosphere
tube), stage counts and the injected mass unchanged, and under the
primitive fill 1D = 2D, the turned run, one chunk = two and one thread =
four stay bit for bit. Under the conserved fill, ghosts seeded from their
own history break 1D = 2D and the turn, and Orszag–Tang's totals drift 26
ulp instead of 1 (a face's two blocks see `P` that differ at the
tolerance): there the ghosts would need their owner's `P` (c). EntropyEOS,
for Erik: on the synthetic table near rest (`W = 1.005`) 16–26% of states
end in the nested fallback whatever the seed. *(Measured, for Erik; no
change to the code, which decision is his.)* *(Resolved 2026-10-23:
overtaken by Erik's decision of (a), (b) and (c) below; the share near rest
is EntropyEOS's.)*

Decided by Erik (2026-10-23): (a), (b) and (c) are all to be done; (c) is
the parent-centred primitive fill, which this tree already ran, now the only
one ("Refinement"), with the dead `prim2con` of the conserved ghosts
removed. (a) and (b) became the step cache (stage 3 of the recovery plan,
2026-10-24). The same day Erik decided "the two-phase con2prim everywhere",
CPU only (built as stage 4 of the recovery plan, 2026-10-30).

**Stage 1 of the recovery plan.** No ghost is ever recovered (stage 1), so
the step cache, built later, has owned cells only.

**2026-10-24, EntropyEOS 2.0** (stage 2 of the recovery plan). **The two
levels** were added to `CODE.md` as an amendment of 2026-10-24, EntropyEOS
2.0; tag `v2.0.0`, 7d68ddb, through `[sources]`, `[compat]` `"2"`. The
package's exception of 2026-10-21 became EntropyEOS's own level 2, and the
flags of an atmosphere keep level 1's bits. Level 2 *is* this package's rule
of 2026-10-21, so the wrapper's own `atmosphere_at_rest` and `floored` are
gone. One difference from 2026-10-22's decision: the atmosphere's flags are
level 1's bits plus `ATMOSPHERE`, not `ATMOSPHERE | ρ_FLOORED` alone
(EOS-9's Q4, rejected upstream by Erik: the bits say why); every tally that
reads them (`X_POLICY`, the reset's `FLAG_POL_ANY`) is unchanged by that.
The options: 1.x's `ρ_atm` is `ρ_min`, its `ρ_ceiling` `ρ_max`, and `w_cap`
moved into `proj`; `default_policy`, `policy_derive_bounds`, `D_max` and
`τ_max` are gone (`τ_max` stopped states the table represents, EOS-9), and
with them `case_policy`. The flags were renumbered to bits 8–17 (`W_CEILED`
17 is 1.x's `W_CAPPED`); `CEILING`, `ρ_CLAMPED` and `YE_CLAMPED` are gone.

What moves against 1.1, and why (EntropyEOS's `HISTORY.md`, 2026-10-23):

- **The face semantics.** 1.1 clamped primitives and regenerated every
  conservative; 2.0 keeps each conservative a face does not free. `w_cap`
  keeps τ (1.1 kept `s`: the capped cell now heats, bounded by the `s_max`
  face), `ρ_max` keeps `S` and τ (1.1 kept `w` and `s`), the `s` faces keep
  `S` (1.1 kept `w`). A failed solve with `D ≥ ρ_min` is slowed onto the
  `ρ_min` face rather than given mass (and so, here, the atmosphere), and an
  energy above the hottest state keeps `D` and `S` and lowers τ
  (`S_CEILED`, EOS-9) where 1.1 collapsed it to `ρ_ceiling`.
- **`seed_passes` 5** (was 3), the cold seed's passes, with a direct seed
  for tables: every cold recovery starts from a different (better) seed, so
  every result at the default tolerance moves by up to that tolerance, and
  the solver's iteration counts move with it; with `tol = 10⁻¹⁴` they do
  not (measured below).
- **`s_atm`**: kept at 1.x's midpoint, measured both ways (`CODE.md`,
  "Primitive recovery", "The two levels"). *(Decided by Erik 2026-10-24:)*
  `s_atm` stays the explicit 1.x midpoint (`recovery_options`).
- **Why EOS-9 needs no `collapse_to_atmosphere`**: `CODE.md`, "Primitive
  recovery", "The two levels"; the atmosphere tube drops it (measured below
  and in "Floors, the atmosphere and the magnetosphere").

What moves in the suite (Julia 1.13, one thread, Symmetry cn112, against
the stage-1 branch at d94bcf5 in the same job; every other printed number
agrees to the solver's tolerance or better):

- **At the solver's tolerance**, everywhere a cold recovery runs: the
  round-trip and convergence diagnostics (`con2prim_hydro ∘ prim2con`
  conditioned errors within 2× either way, the default-tolerance conserved
  round trip 1.07·10⁻¹², 1.21·10⁻¹², 8.5·10⁻¹³ against 9.8·10⁻¹³,
  6.8·10⁻¹³, 6.8·10⁻¹³ — `seed_passes` 5), the Alfvén, oblique, Balsara,
  resistive and current-sheet L1 errors in their 12th digit or beyond, the
  drift tallies (`0.0046` → `0.0085` ulp a step and the like), the
  `Float32` smoke run (3.6·10⁻⁵ → 2.3·10⁻⁵).
- **The face rules**: the Jacobian test's central difference crossed the
  entropy floor on one draw of 200 (0.17), now stepped off the face
  (`test/stage_solve_tests.jl`); step 3's sweep ("The implicit stage
  solve").
- **The flags**: the atmosphere tubes' `|` of policy flags reads 2304
  (`ATMOSPHERE | ρ_FLOORED`, bits 8 and 11) and 100608 (and bits 15, 16)
  where 1.1 printed 256 and 66816; the tallies are the same.
- **ARS(4,4,3) near the vacuum** (see "Floors, the atmosphere and the
  magnetosphere"): the hydrodynamic rarefaction's resets 131/110 →
  133/116; the ideal magnetized atmosphere `5.6·10⁻⁸` → `−2.0·10⁻⁹` of
  rest mass, `W` 4.11 → 4.13 (SSP3: `−6.6·10⁻⁹` → `−7.8·10⁻⁹`, `W` 4.01 →
  3.99); the coarse-fine magnetized tube `−1.4012·10⁻⁸` → `−1.4027·10⁻⁸`.
- **The bounds-checked run**: EOS-10 (PLAN.md).

**2026-10-24, stage 3 of the recovery plan.** **The step cache**
(`with_step_cache`; the entry and `two_levels` in `src/con2prim.jl`, the
cache on `MHDProblem`, the seed tallies in `X`; `evolve!(…; step_cache =
false)` the negative control; `test/step_cache_tests.jl`;
`bin/recovery_cost.jl steptime`) was built on
`claude/recovery-pipeline-3`: (a) and (b) of the 2026-10-23 measurement,
decided by Erik 2026-10-23. Its sharp edge was added the same day. Amended 2026-10-24: the right-hand side's
recovery and the ghosts divided by `√γ` (`· inv(√γ)`, so that the keys agree
in curved space); in flat space `√γ = 1` exactly and the two are the same
numbers, so the change moved nothing — the flat-space suite's output is the
same with and without it.

**What moves, against stage 2 on the same node** (every printed number of
the suite; the rest of them move in their last digits, as warm seeds answer
to the tolerance rather than to rounding): the uniform-flow testset's slow
flows (`vˣ = ±1/2`) **break their bound**: `1.06·10⁻¹¹`, `8.1·10⁻¹¹`,
`1.68·10⁻¹¹`, `8.4·10⁻¹¹` of a variable's scale (SSP3, ARS) against
`≤ 10⁻¹¹`, where stage 2 had `0.9–1.9·10⁻¹²` (the fast flows are
unchanged, `≤ 1.0·10⁻¹²`). Why: `CODE.md`, "Primitive recovery", "The
uniform flow: to the tolerance". **The bound is kept and fails; for Erik**
*(resolved 2026-10-30, decided by Erik: option (a), the drift to the
recovery's tolerance, `≤ 10³·tol`, plus the 1000-step run — "The uniform
flow: to the tolerance")* (accept the tolerance-level drift and say so in
the bound; or ask EntropyEOS for a warm start that always polishes with one
Newton step after its residual test, which would restore rounding at a
small cost; or a tighter `tol` in the cases). Besides: the ARS(4,4,3)
near-vacuum rows, chaotic at rounding (2026-10-24, above), move as they do
under any perturbation — the rarefaction's min ρ `1.0·10⁻¹⁰` →
`2.1·10⁻¹⁰` and resets 133/116 → 139/113, the ideal magnetized atmosphere
`−7.85·10⁻⁹`, `−2.03·10⁻⁹` → `−7.64·10⁻⁹`, `+2.81·10⁻⁹` (SSP3, ARS), `W`
3.99, 4.13 → 4.00, 4.01; the coarse-fine magnetized tube `−1.4027·10⁻⁸` →
`−1.4012·10⁻⁸`; the `Float32` Alfvén smoke `8.5575·10⁻⁵` → `8.5421·10⁻⁵`;
drift tallies within their spread (static two-level 0.146 → 0.122 ulp,
tracked Balsara 0.015 → 0.011, oblique 1.49 → 1.31, adaptive rotor 0.040 →
0.054, Orszag–Tang's asymmetry `3.9·10⁻¹³` → `1.4·10⁻¹³`); Balsara 3 with
PPM in the 9th digit. The atmosphere tubes' counts and the resistive
tube's stage branches are unchanged. The `· inv(√γ)` unification alone
(3495217) gives the stage-2 output exactly (one thread, cn081, every line).

**2026-10-24, EntropyEOS 2.0.** The sharp edge was amended for EntropyEOS
2.0's two levels, `con2prim_safe` onto `ProjectionOptions` and
`apply_policy` with `PolicyOptions`. With the step cache the two calls moved
into one function, `two_levels`, which `fluid_recovery` and
`ideal_recovery` go through.

**2026-10-26, EntropyEOS 2.1 and 2.2.** **EntropyEOS 2.1 and 2.2**
*(amended 2026-10-26; tag `v2.2.0`, f26afca, through `[sources]`,
`[compat]` `"2.2"`)*. Three changes reach this package:

- **`inside_window`** (2.1.0, EOS-11): `con2prim_safe`'s own test of the `s`
  and `Yₑ` faces, with its slack, which the reconstruction now calls
  ("Reconstruction"). It answers point 1 of the 2026-10-24 discussion — a
  root within the slack is returned unflagged and as it is — in the form
  Erik chose over exporting the slack or clamping accepted roots.
- **The search confined to the density box** (2.2.0; HISTORY, 2026-10-24):
  the seed, the Newton and the fallback stay at `w ≥ acosh(D/ρ_max)`, with
  `ρ_max` widened by the face slack. Every state with `D ≤ ρ_max` comes back
  bit for bit; no state of this package's cases comes near `ρ_max` (`10⁴` and
  `10⁶` for the cases' gases), and no printed number of the suite moved by it
  (measured below).
- **The sound-speed flags** (2.2.0), bits 18 and 19 of the evaluation's flags
  ("The two levels", "The flags"; added to `CODE.md` as an amendment of
  2026-10-26, EntropyEOS 2.2).

The C++ 1.2.0 table-building port of 2.2.0 (`crop_table`, `SeamDefect`, the
`T_HI_ROWS_DROPPED` attribute, the u-high ratio lock) touches only tables
built or read from files; every case here runs an analytic ideal gas, and the
tests' synthetic table is built in memory (`make_synthetic_table`), so none of
it applies.

*Measured 2026-10-26* (Symmetry, AMD EPYC 7532 throughout, Julia 1.13;
`claude/entropyeos-2.2` against stage 3 at 4929c94 on EntropyEOS 2.0.0, the
stage-3 one-thread suite in the same job on the same node, cn079). The suite's
output is stage 3's to every digit but for:

- **The reconstruction's admissibility** (the slack band, "Reconstruction"),
  which moves only ARS(4,4,3) near the vacuum, chaotic at rounding until now:
  the ideal magnetized atmosphere under ARS `2.81·10⁻⁹` → `−5.00·10⁻⁹` of rest
  mass (energy `−2.354·10⁻⁵` → `−2.434·10⁻⁵`, `W` 4.015 → 4.002; SSP3's row is
  unchanged), the ARS rarefaction's smallest density `2.1433251·10⁻¹⁰` →
  `2.1433185·10⁻¹⁰` (resets 139/113, unchanged), and the coarse-fine
  atmosphere tube's unbounded width-4 negative control, a run that goes
  non-finite, 72 → 71 ghosts below `ρ_atm`. Step 6's tableau comparison
  (`bin/tableau_comparison.jl`, both trees in one job on cn085) moves in the
  same rows and in Balsara 3 under ARS, whose undershoot the reset fills (L1
  `D`, `τ`, `𝔅ʸ` 0.369, 18.3, 0.0572 → 0.366, 18.2, 0.0573, plateau 3.84% →
  3.62%, injected `τ` `2.26·10⁻²` → `2.31·10⁻²`, resets 6/5 unchanged); its
  every other line is the same. That these moves are the reconstruction's and
  not the confined search's is inferred: the search returns every state with
  `D ≤ ρ_max` bit for bit, and the perturbed tube runs below match the
  emulation of the slack alone, on 2.0, to every digit.
- **The test count**, 26268 → 26296 (see "The test suite").

Unchanged to every digit: the uniform flow's four failures (above, 2026-10-24,
"What moves, against stage 2"), step 3's sweep, the shock tubes against their
stored references (no reference regenerated), every SSP3 atmosphere row, the
drift tallies, the `Float32` smoke run, the seed tallies of every case of
`bin/recovery_cost.jl steptime`. The bounds-checked run fails EOS-10's four
assertions as before (272 B and 144 B). The perturbed tube runs are under
[CODE.md, "Floors, the atmosphere and the magnetosphere"](CODE.md#floors-the-atmosphere-and-the-magnetosphere),
"The perturbed atmosphere tubes", and the step time below.

*Re-measured 2026-10-26, EntropyEOS 2.2* (`bin/recovery_cost.jl steptime`,
the same script; Symmetry cn086, AMD EPYC 7532, one job, one pinned thread;
`claude/entropyeos-2.2` against stage 3 at 4929c94, two rounds each,
interleaved; ms per step as in `CODE.md`'s "Measured 2026-10-24"). The 2.2
tree is **1–3% slower** per step with the cache (Alfvén 5–7%, the EM wave
2–3%, the 2D and 3D cases −1 to 4%) and 1–5% without; the seed tallies are
the same in every case:

| case | stage 3 | 2.2 | change | no cache, stage 3 | no cache, 2.2 |
|---|---|---|---|---|---|
| EM wave, `Vacuum`, 100 | 1.464, 1.487 | 1.506, 1.517 | +2.9%, +2.0% | 3.072, 3.059 | 3.202, 3.188 |
| Alfvén wave, ideal, 100 | 1.652, 1.624 | 1.736, 1.740 | +5.1%, +7.2% | 3.489, 3.446 | 3.640, 3.615 |
| resistive tube σ = 10, 200 | 3.442, 3.472 | 3.527, 3.572 | +2.5%, +2.9% | 8.574, 8.594 | 8.772, 8.761 |
| resistive tube σ = 10², 200 | 3.415, 3.444 | 3.503, 3.548 | +2.6%, +3.0% | 8.507, 8.501 | 8.626, 8.653 |
| resistive tube σ = 10³, 200 | 3.211, 3.246 | 3.312, 3.330 | +3.2%, +2.6% | 8.260, 8.279 | 8.393, 8.415 |
| magnetized atmosphere tube, 200 | 3.183, 3.183 | 3.234, 3.214 | +1.6%, +1.0% | 8.587, 8.589 | 8.733, 8.768 |
| rotor, 64² | 58.06, 57.54 | 58.73, 58.27 | +1.2%, +1.3% | 159.7, 158.8 | 162.2, 161.7 |
| Orszag–Tang, 64² | 65.78, 64.18 | 65.60, 65.54 | −0.3%, +2.1% | 171.8, 170.3 | 172.0, 172.8 |
| spherical blast, 16³ | 103.0, 103.1 | 104.5, 107.4 | +1.5%, +4.1% | 259.2, 260.5 | 262.8, 262.4 |
| resistive tube σ = 10², two levels | 4.350, 4.335 | 4.422, 4.425 | +1.7%, +2.1% | 10.63, 10.61 | 10.78, 10.76 |
| rotor, two levels, 7168 cells | 109.2, 106.5 | 108.6, 108.1 | −0.6%, +1.5% | 297.9, 295.0 | 300.0, 299.1 |

Not split between its two candidates: EntropyEOS's confined search, which
made warm `Float64` calls 2–4% slower on an H200 (its HISTORY, 2026-10-25:
the `acosh` of the density floor, recovered in the first stage only) and
which every recovery pays, and `inside_window`, which costs the reconstruction
what the exact test cost plus one multiplication per face. The cache's saving
is unchanged (57–64%; in `CODE.md`). *(Decided by Erik 2026-10-30:)* the 1–3%
is accepted, and not attributed further.

**The uniform flow under 2.2** (re-measured 2026-10-26, every run above):
`1.0602831660·10⁻¹¹`, `8.1098066854·10⁻¹¹`, `1.6805728171·10⁻¹¹`,
`8.4017111996·10⁻¹¹` (`vˣ = −½`, `+½`; SSP3, ARS) — stage 3's numbers to every
digit, so the four failures stand, at one and four threads, in the clean
checkout and with bounds checks. Nothing in 2.1 or 2.2 addresses warm starts
returning at the tolerance (point 2 of the 2026-10-24 discussion).

**2026-10-30.** **The uniform flow: to the tolerance**, decided by Erik
2026-10-30 (option (a) of 2026-10-24's three): the testset's bound became
`≤ 10³·tol` (10⁻⁹) after 13 steps, where it was `≤ 10⁻¹¹`, plus the
1000-step run, `≤ 2·10³·tol`. The table of how the change grows was measured
on the laptop the same day.

**2026-10-30, stage 4 of the recovery plan.** **The two-phase recovery**
(`start_kernel!`, `finish_kernel!` and the site's own kernel, through the
per-owned-cell `Handoff` on `MHDProblem`; `test/two_phase_tests.jl`;
`bin/recovery_cost.jl steptime` times both, `finish` counts the share that
reaches finish) was built on `claude/recovery-pipeline-4` (decided by Erik 2026-10-23: "the
two-phase con2prim everywhere", CPU only). "The two levels" was amended the
same day: outside the stage solve's iterations level 1 runs as EntropyEOS's
two phases and level 2 in a kernel of its own. As built, whether the CPU
keeps the split or fuses was left to Erik: "Whether the CPU keeps the split
or fuses is Erik's decision (measured below)", and after the measurement
(`CODE.md`, "Measured 2026-10-30": the split is slower on the CPU) "*Whether
the CPU keeps the split or fuses is Erik's decision.*"

**2026-11-02.** Decided by Erik: **fused is the default** (`two_phase =
false` in `MHDProblem` and `evolve!`); the split stays in the code, tested
bit for bit against fused, for a GPU step to turn on. This resolved the
open decision of 2026-10-30.

**2026-11-20, step 14.** Decided by Erik: **the default is the backend's**
(`two_phase = nothing`): fused on the CPU, split on a device, where on an
H200 the split is 14–15% faster a step (`CODE.md`, "Devices"). The
benchmark's specs name their recovery since, so that its table reproduces.

**Step 9.** The step cache's curved-space keys were exercised in step 9: on
the Kerr-Schild cases, with the interior, one integration, two and a restart
agree bit for bit ("Validation ladder" 3).

**2026-11-15, step 12.** The entropy fallback paragraph of `CODE.md` was
amended: it is blocked on EOS-3 (the fixed-entropy inversion is internal to
EntropyEOS, and this package adds no second inversion), and what it would act
on is now counted by `field_diagnostics` (its trigger and the policy's
repairs, the atmosphere left out). Its definition of the fluid's energy read
`τ_fluid = τ − D − ½(E² + B²)`; this package's `τ` is `𝓔 − D` already, so it
now reads `τ − ½(E² + B²)`, which is what the 2026-10-16 investigation's
harness computed (`field_budget`).

**2026-11-16, step 12, after review.** The entropy fallback's paragraph now
names its precedent: Palenzuela (2013) falls back to the isentropic `p = Kρ^Γ`
near a star's surface; Dionysopoulou et al. (2013) treat a failed cell as
atmosphere; GRaM-X has no fallback.

**2026-11-25, performance before production.** Profiling the DD2 star
(`bin/profile.jl case=dd2`, Erik's request to find the performance problems
before larger runs) found the recovery 95% in EntropyEOS's `cold_seed`: from
`state_guesses`' `(s, NaN, NaN)` a missing rapidity makes `con2prim_start`
manufacture the whole seed, `s` included — 58–75 µs a recovery on DD2, where
2026-10-23 had found 10–11 µs on the synthetic table and noted that the
advected `s` alone saved nothing. In three rounds:

1. **The zero-pressure rapidity** where the input has no field (then
   `seed_rapidity`): 0.9–3.3 µs per test state, the result within the
   tolerance (Δs ≤ 1.2·10⁻¹¹). It moves the cold-seeded recoveries of the
   ideal-gas cases within their tolerance too, and the magnetized
   atmosphere tube's reset count with and without the step cache parted by
   3 of 36163 (`test/step_cache_tests.jl`, which holds them equal; one cell
   a chunk in the tube's front, one of its 80–115 resets; the counts in
   PR 16: 36162 both); the same cells move its recovered `ρ` by 4.9·10⁻¹¹
   (2.4·10⁻¹² before), against the testset's 5·10⁻¹¹. Reported to Erik, who
   accepted both (2026-11-25): the testset now allows that tube's counts to
   differ by 12 and its recovered state by 2·10⁻¹⁰, margins of 4.
2. **Why the cold seed was dear**: `GeometricEOS` forwarded `evaluate`, the
   windows and the bounds, but not EntropyEOS's two optional methods, so a
   table seen through it took their generic defaults — `entropy_from_energy`
   a bisection in `s` over the whole extended window with an evaluation a
   step, where the table's is one temperature solve, and
   `evaluate_windowed` two more samples in every Newton residual. Forwarded:
   a cold seed 3.2–3.6 µs, a warm recovery 0.52–0.58 µs (was 0.7).
3. **The advected `s` as a seed** then measured worse than none on the
   table: in the DD2 star a cell average's advected `s` is 0.30 where the
   recovery finds 1.02 (degenerate matter's energy hardly depends on `s`),
   below the window in 33088 of 35928 star cells, and the Newton took 8.4
   iterations from it (7.8 µs a star cell, 11 times an atmosphere cell's),
   none from the cold seed. On the ideal-gas stars the advected `s` with the
   rapidity is the best seed (0.7–0.8 µs against the cold seed's 1.4–1.7).
   So `recovery_seed` keeps it only inside the EOS's window: DD2's star 4.0
   and 5.5 µs at rest and moving, the ideal gases unchanged. Measured: the
   four seeds over the stars' initial data (`CODE.md`, "Warm starts").

Not tried: a rapidity from a pressure at `(D, s)` through one EOS evaluation,
which costs about as much as the Newton step it might save; a field-aware
seed, a cubic's root this package would copy from EntropyEOS's
`seed_z_solve`.

The same profile found most of what remained in the atmosphere's recoveries
below the table's cold edge, each 32–41 µs to an answer the policy discards
(`CODE.md`, "The two levels", the skip of level 1; EOS-15, EOS-16),
and half of each forward EOS evaluation in its bracket's ends (EOS-14).
The skip was proposed with its measurement (a step 25% cheaper on M1 at four
threads on the M3 Pro, at the cost of level 1's bits on those cells); Erik kept
it on 2026-11-25, to be revisited when EOS-16 is available. He kept the DD2
star's device run in the suite as it is, outside `@full_tier`, the same day, and
left a device's default recovery split, with the fused recovery's 6.5% on the
DD2 star (an H200) documented for a run on a table to choose: a default that
depends on the EOS would rest on one table, one mesh and one device. The
first device run of a table found two faults (`CODE.md`, "Devices"). The
measurements are in `CODE.md`, "The tabulated star's cost", and the first
measurements over nodes, on Symmetry, in [Precision and devices](#precision-and-devices).

### Where the fields live

**Undated.** That TreeAMR's centerings put each quantity where its equation
puts it (cells, edges, faces, vertices) was marked "(decided)".

### Field sets

**Step 1.** Step 1 laid out `P`'s 30 slots in `src/variables.jl` and amended
the table, which had said "~25". The metric derivatives and `K_ij` the
sources read were not in `P` yet: step 2 was to decide the form of the
sources, and with it whether they are stored or interpolated on the fly
(proposed in step 1).

**Step 2.** That the metric derivatives and `K_ij` are not stored and `P`
stays at 30 slots was proposed in step 2.

**Step 5.** The field sets were built in step 5 (`src/fieldsets.jl`,
`mhd_fields(T, forest; G = 3)`), with the light speed in `X`; the
diagnostics set `X` was proposed in step 5. The operators were proposed in
step 5, the `A` width staying (open) until step 8: Conservative width 3 for
`U`, PointValue width 4 (prolongation and restriction) for `A` and `Φ̃` —
the scheme's order plus one, rounded up to even. Nothing in step 5 refines,
so they only had to pass TreeAMR's checks. The design then said that `A`'s
PointValue width must be at least the scheme's order plus one "(open, to be
measured as TreeWave and TreeGH measured theirs)".

**Step 6.** Added to `X` in step 6: the cells the reset wrote as the step
limiter, and the change those writes made to `√γ D` and `√γ τ` (the reset's
injection).

**Step 7.** Added to `X` in step 7: `h∇·𝔅`.

**Step 8.** Decided in step 8: width 4 for `A` and `Φ̃` by the
interface-order table, and the matter's width 3 **bounded** (TreeAMR's
MC-bounded prolongation) in the ghost fill and the regrid — see "Refinement".
Amended in step 8, when TreeAMR 0.2.2 landed AMR-9: `A_j` take the
conservative family on a staggered set (point values of width 4 across the
edge: AMR-9, decided in step 8), and `ops_Φ` is `Φ̃`'s own keyword since step
8. The set `W` (`ρ★, s, Yₑ, uⁱ = Wvⁱ, Eⁱ`, the matter's ghost fill) was
added in step 8, prolongated with PointValue width 2.

**2026-10-21 and 2026-10-24.** The description of `P`'s policy flags was
amended on 2026-10-21 and on 2026-10-24 (EntropyEOS 2.0: bits 8–17,
`FLAG_POL_W_CEILED` the highest).

**2026-10-23.** Decided by Erik: `W` is prolongated Conservative width 3,
bounded, centred on the parent (step 8's was PointValue width 2). Since
2026-10-23 the matter `U`'s ghosts are not written by the scheme.

**2026-10-24.** Added: the recoveries' seeds per site in `X`, and the step
cache (the cell's latest recovery in the step: EntropyEOS's input and
output).

**2026-11-06.** The `Tsrc` row amended: it was the vertex set GH-3 read.

**2026-11-08.** The `Tsrc` row amended to `(ρ, S_i, S_ij)`; it was `T_ab`.
The `Mv` row added, the coupling contract redesigned; `Mv` was built in step
10, round 2.

### Reconstruction

**Step 5.** The PLM reconstruction and the face state were built in step 5
(proposed in step 5); the keyword `limiter` is step 5's name. The fluid
group's test was then exact: `Yₑ` outside the EOS's window or `s` outside
`srange(eos, ρ, Yₑ)` made it inadmissible.

**Step 7.** PPM, WENO-Z and MP5 were built in step 7 (proposed in step 7
unless marked otherwise); PLM's offset form computes the step-5 bits
unchanged. Measured in step 7: MP5's instability at the default CFL 2/5
(Balsara 3's dense shell, the reset firing on Balsara 3 and 4), and the
Alfvén wave's convergence under PPM, WENO-Z and MP5.

**2026-10-26, EntropyEOS 2.1.** The admissibility test became
`inside_window` (EOS-11). Until then it tested the exact window, which since
EntropyEOS 2.0 a recovered cell could fail. What it cost is under "Floors,
the atmosphere and the magnetosphere", 2026-10-24 ("EntropyEOS 2.0") and
2026-10-26 ("The ARS(4,4,3) regression").

### Riemann solver

**Undated.** In the design, the split speeds (fluid speeds for `D`, `D Yₑ`,
`D s`, light speed for the rest) and a resistive HLLC were (open), to be
decided by measurement on the TOV star.

**Step 2.** `src/flux.jl` and `src/riemann.jl` were built in step 2; the
face state `(cons, prim, E, B)` taken by `physical_flux` was proposed in step
2, and the consistency, direction and light-cone figures were measured in
step 2.

**Step 10; 2026-11-08.** The split speeds (`:hlle_split`) were measured in
step 10 on the Cowling star; the light cone stays, decided by Erik
2026-11-08. HLLC stays (open).

### The electromotive force for `A`

**Step 2.** `uct_hll_emf` in `src/emf.jl` was proposed in step 2, and its
agreement with the physical flux of the HLL middle state, to 3.9e−16,
measured in step 2.

**Step 5.** `emf_kernel!` was built in step 5 (proposed in step 5).

**Step 7.** The additive corner value of `E` under every reconstruction was
proposed in step 7; for PLM it is exactly step 5's
`E + σₐ slopeₐ/2 + σ_b slope_b/2`.

### Sources

**Step 2.** `src/sources.jl` (`geometric_source`, `explicit_source`,
Ampère's source split into its explicit and stiff parts) was built in step 2.

### Floors, the atmosphere and the magnetosphere

**Undated.** The design first read: "EntropyEOS's policy defines the
atmosphere (`ρ_atm`, triggers, ceilings) and `con2prim_safe` applies it; a
limiter resets `v = 0` in atmosphere cells and writes back only those cells,
as TreeHydro's does (proposed)." Step 5 built the reset to write back every
cell the policy repaired (`FLAG_POL_ANY`), not the atmosphere alone.

**2026-09-25.** "The reset is both the stage limiter and the step limiter",
then (proposed), was amended on 2026-09-25.

**Step 5.** `reset_atmosphere!` was built in step 5; writing back every cell
the policy repaired was proposed in step 5. In step 5's smooth runs it writes
nothing.

**Step 6.** From step 6 the two roles are counted apart (`reset_atmosphere!`
the stage limiter, `reset_step!` the step limiter), and the step limiter's
injection is summed.

**Step 8.** The magnetized atmosphere tube was chaotic at rounding level
(fallbacks, injected energy, `W`) until 2026-10-21's atmosphere at rest;
under EntropyEOS 2.0 its perturbed runs are clean but not all the same run.

**2026-10-16.** **Investigation (2026-10-16)** *(branch `claude/front-investigation`, not a
PLAN.md step; `bin/front_investigation.jl`, and the 2026-10-17 sweep's
`bin/policy_variants.jl`, removed 2026-10-21 with the decision below (2026-10-21) —
commit ec4f044 has it; nothing in `src/` changed until the decision)*: why the magnetized
atmosphere tube (rung 1b; `Bʸ = 10⁻³`, `Constant(10³)` cut off at
`μ_max = 10`, 200 cells, SSP3(4,3,3)) is chaotic at rounding level, with
`W` spiking to 30–100 at the front and fallbacks there, while the
hydrodynamic tube is not. The harness is `bin/ghost_robustness.jl`'s (its
48 perturbed initial states, and its numbers to every digit for the
baseline).

- **The first cause: the field's truncation error lands in the fluid's
  share.** `τ` and `S_i` are totals and the recovery subtracts
  `½(E² + B²)` and `ε E × B` of the cell's own `E` and `B`; the scheme does
  not conserve the quadratic field energy of cell values, so the
  numerical dissipation of `E` and `B` becomes fluid energy and momentum —
  as kinetic energy dissipated by a total-energy hydro scheme becomes
  heat. For a field moving with the front the deposit is nearly null
  (`δτ ≈ |δS|`), and where the fluid's own energy is small against the
  field's it *is* the fluid's share. Ahead of the dense front the
  light-cone HLLE flux leaves cells a little above the atmosphere trigger
  (`D ≈ 2–50 ρ_atm`) inside the electrovacuum (`μ = B²/D ≈ 30–500`,
  `σ = 0`) where the front piles up its field (`Bʸ` to 7·10⁻³,
  `Eᶻ ≈ −vBʸ`). Over the unperturbed run's 1894 such cell-steps
  (`1.02 ρ_atm < D < 10⁻⁴`) the share's `|S_f|/(τ_f + D)` has median 0.979
  (max 0.9999) and `s` median 38.9, up to the window's ceiling 40 (456
  `S_CEILED` writes), `e_em/τ_f` median 2.0, max 8.7·10⁴; the hydrodynamic
  tube has 370 such cell-steps at median 0.818 and `s ≤ 36.4`. The
  mechanism alone: `em_wave_case` (`σ = 0`, whose exact solution leaves the
  fluid at rest) with `½b² = 5·10⁻⁷` over a gas at `ρ = 10⁻⁷`, `s = 1`:
  after one period at 50 cells `s` is at the window's ceiling (3/2)
  everywhere and `|vˣ|` reaches 0.25 (200 cells: 1.1·10⁻³, `s` ≥ 1.28; 800
  cells: 7·10⁻⁵, `s` ≥ 1.18); at `ρ = 10⁻³` `vˣ ≤ 6·10⁻⁶`, at `ρ = 1`
  10⁻⁹.
- **What turns it into spikes, mass and chaos: EntropyEOS's repairs of an
  inadmissible share.** (a) `τ` below the coldest state at the momentum
  (`S_FLOORED`, the share crossed the light cone): the policy keeps the
  momentum at `s_min` and clamps `ρ = D/cosh w` *up* to `ρ_atm`, so the
  written state has `W = |S_f|/ρ_atm` (to the cap) and `D = ρ_atm W`.
  The `W` spikes are these states and their next steps (`D/W ≈ ρ_atm`; 23
  of the unperturbed run's 34 cell-steps with `W > 20` are that step's
  write), and its 115 `S_FLOORED` writes inject `+4.8·10⁻⁸` of rest mass
  and `+1.8·10⁻⁶` of energy, more than the run's total (`4.5·10⁻⁸`,
  `1.1·10⁻⁶`; the atmosphere and entropy-ceiling writes take some back).
  The same state 1% lower in `D` is reset to the atmosphere at rest.
  (b) `τ` above the hottest state with the solve failed: the policy
  diagnoses a collapse and writes `ρ_ceiling = 10⁶` — every blow-up traced
  (`D ≈ 5·10³ = 10⁶ h`), e.g. at `D = 2.3·10⁻⁸`, `τ_f = 3.9·10⁻⁶`,
  `e_em = 8.6·10⁻⁵`, an advected `s` of −4.7.
- **The chaos is numerical, one discrete switch.** Two runs 10⁻¹⁵ apart
  agree to 10⁻¹² for 32 steps (rounding growth, nothing exponential);
  at step 33 (`t = 0.066`) the stage-4 predictor of the cell at
  `x = 0.0675` is below the trigger in one run and `S_FLOORED` in the
  other; one run writes the atmosphere, the other `W = 7.2` and seven
  times the mass, and the relative difference of `D` jumps from 1.1·10⁻¹²
  to 0.86 in that step. The front's foot then differs at O(1) for the rest
  of the run (`bin/front_investigation.jl diverge`).
- **The fallbacks are a symptom.** All 100 of the unperturbed run are
  taper cells beside that foot, `μ ∈ [6.9, 10]`, at
  `f = |E★ + v × B|/|B| ∈ [0.71, 0.96]` — beyond step 3's sweep — every one
  with repaired iterates; scanning `u = Wvˣ` (W ≤ 200), none has an
  admissible root (7 have no admissible share at any velocity, 93 have
  admissible shares and no root): the stage has no solution, and the
  lagged velocity is the right answer. Re-solved under B + hot they still
  fall back; they do not arise once (a) is consistent.
- **Not the cause:** the `q v` current (`q = ∇·E ≡ 0` here, `E = Eᶻ(x)`;
  removing it changes nothing, bit for bit); the ghost fill (the uniform
  mesh too); resolution (400 cells: 2/48 blow-ups, fallbacks 0 / 197 /
  547).

Controls, uniform mesh, 48 runs each, the released policy (blow-ups;
largest `W` min / median / max; fallbacks):

| control | blow-ups | max `W` | fallbacks | chaotic |
|---|---|---|---|---|
| the tube (baseline) | 0/48 (0–7.4%) | 29.8 / 81.8 / 100 | 0 / 26 / 238 | yes |
| `Vacuum` everywhere | 0/48 | 4.94 | 0 | no: the hydrodynamic tube to every digit (no current, no pulse) |
| `Bʸ = 0` under the cutoff | 0/48 | 4.94 | 325* | no |
| `IdealConductor` | 0/48 | 18.6 | 0 | no |
| `Bʸ = 10⁻⁴` | 0/48 | 4.9 | 366* | no |
| `Bʸ = 10⁻²` | 47/48 | 100 | 0 | — |
| `ρ_atm = 10⁻⁶` / `10⁻⁴` | 0/48 | 4.8 / 3.9 | 367* / 580* | no |
| `μ_max = 30` / `100` | 0/48 | 19.9 / 32 / 100; 15 / 21 / 37 | 6 / 34 / 244; 325* … 344 | yes |
| ARS(4,4,3) | 15/48 (20–45%) | 75 / 100 / 100 | 14 / 42 / 358 | yes |
| ideal, ARS(4,4,3) | 48/48 | — | — | — |

\* Atmosphere predictors where σ > 0: a predictor below the trigger is
repaired, its share never equals the totals', and the stage cannot
converge (all 325 at `Bʸ = 0`, where `E★ = 0` and the fallback's `E` is
`E★`: harmless, but counted). Where `B²/ρ_atm < μ_max/10` the atmosphere
conducts under the cutoff. A predictor in the atmosphere could take
`OHM_SIGMA_ZERO` (proposed, for Erik; the proposal is in [CODE.md, "Floors, the atmosphere and the magnetosphere"](CODE.md#floors-the-atmosphere-and-the-magnetosphere)).

Candidates (48 runs each; uniform; refined `[0, 0.2)` with this tree's
parent-centred primitive fill; refined with the conserved bounded fill,
`git archive 7605986`): blow-ups, injected `D` (median; one value where all
48 agree to the digits printed), fallbacks (median / max), largest `W`
(median / max), and what the hydrodynamic tube does:

| candidate | uniform | refined, primitive fill | refined, conserved fill | hydrodynamic tube |
|---|---|---|---|---|
| baseline | 0/48; 3.9e−8; 26 / 238; 82 / 100 | 0/48; 3.6e−8; 72 / 279; 92 / 100 | 3/48; 3.4e−8; 49 / 425; 87 / 100 | — |
| B + hot (EOS-5 as first proposed; withdrawn, see below) | 0/48; **−1.2e−8**; 0; **4.8** | 0/48; −1.4e−8; 0; 5.0 | 0/48; −1.4e−8; 0; 5.0 | bit for bit |
| Breset + coll (B in our reset, `collapse_to_atmosphere`) | as B + hot | as B + hot | as B + hot (2026-10-17) | bit for bit |
| `collapse_to_atmosphere` alone | as baseline | as baseline | 0/48, else as baseline | bit for bit |
| `w_cap` at `W = 10` | 0/48; 1.7e−8 (1.3 … 2.0); 0; 10 | 0/48; 1.3e−8; 0 / 1; 10 | **13/48**; 1.2e−8; 0 / 1; 10 | bit for bit |
| `atm_trigger = 10` | 0/48; −1.1e−8; 0; 4.8 | 0/48; −1.4e−8; 0; 4.9 | 0/48; −1.3e−8; 0; 5.0 | moves: −1.2e−8, `W` 4.87 |
| magnetization ceiling `B²/D ≤ 100` (mass added at rest) | 0/48; +7.8e−8; 0; 5.9 | 0/48; +1.2e−7; 0; 19.3 / 19.5 | 0/48; +1.2e−7; 0; 18.8 | bit for bit |
| the atmosphere where `B²/D > μ_max` | 0/48; −1.1e−8; 0; 4.8 | 0/48; **−3.0e−7**; 0; 4.9 | 0/48; **−4.6e−7**; 0; 4.9 | bit for bit |
| fixed-`s` recovery where `e_em > τ_f` (EOS-3's route) | 0/48; −1.2e−8; 0; 4.8 | 0/48; −1.4e−8; 0; 5.0 | 0/48; −1.4e−8; 0; 5.0 | bit for bit |

(A ceiling at `B²/D ≤ 10 = μ_max` went non-finite in every run; not
pursued.) Every row but the baseline,
`collapse_to_atmosphere` alone and the `W` cap is the same run in all 48
perturbations: two runs 10⁻¹⁵ apart differ by 1.6·10⁻¹³ (uniform),
7.6·10⁻¹³ (refined) and 2.9·10⁻¹³ (conserved) of `D` under B + hot — and by
0.8, 4.2 and 3.7 times `D` (relative, in a cell of the foot) under the
released policy; 1.4·10⁻¹⁰ under the ceiling.

**2026-10-17.** **EOS-5, as first proposed here, is withdrawn** (Erik, 2026-10-17): its
criterion, "no policy repair creates rest mass" (`D_out ≤ D_in`),
contradicts EntropyEOS's design — a well-defined range of allowed states,
inside which `con2prim`/`prim2con` always succeed, with every state
outside projected back into it, very low densities raised back to the
atmosphere — and broke it itself for `D_in < ρ_atm`. The criterion
consistent with that design is `D_out ≤ max(D_in, D_atm)`. The defect is
narrower: the `S_FLOORED` branch raises `ρ` to `ρ_atm` but keeps the
near-light-like rapidity `w₁`, writing `(ρ_atm, W ≈ |S|/ρ_atm)` at the
edge of the valid range. Its two parts stay as notes in PLAN.md's EOS-5;
the first part is variant B below (EOS-6); the second is "hot". The
2026-10-16 measurements under that emulation are the rows "B + hot"
below (identical code), and the suite's verdict on it (one failure, the
ARS row of the ideal magnetized atmosphere) stands.

**The sweep of 2026-10-17** *(Erik's variants; proposed reading below,
Erik decides)*. `bin/policy_variants.jl` emulates every variant in-process
— it redefines `EntropyEOS.default_policy` and `con2prim_safe`, so it
reaches every recovery: the right-hand side's, the stage solve's
predictor and iterates, the reset's — and `bin/front_investigation.jl
matrix MESH VARIANT` runs it (the conserved fill from `git archive
7605986` with both files copied in). The variants:
- **A`k`**: `atm_trigger = k` (EntropyEOS's existing over-correcting
  reset: the atmosphere where `D < k ρ_atm`; default 1.01);
- **B**: where the `S_FLOORED` branch would raise the density to `ρ_atm`,
  the atmosphere at rest (EOS-6) — in-process; **Breset**: the same in
  our reset only (a repair holding more rest mass than the cell is
  written as the atmosphere), which does not reach the stage solve;
- **C**: the entropy reset in the atmosphere — a state whose density,
  after the policy's projection, lies in the band `ρ < atm_trigger ρ_atm`
  takes the atmosphere's entropy, and `s_atm` is set cold (the window's
  floor). Today EntropyEOS's `default_policy` leaves `s_atm = NaN`, which
  `policy_atmosphere` takes as the *middle* of the physical window (20.5
  of the shock gas's 1 … 40, not cold); every atmosphere write already
  sets `s` (and `D s`) to it, so advected hot entropy survives only in
  cells above the trigger, and the `S_FLOORED` branch writes `s_min`;
- **coll**: `collapse_to_atmosphere = true` (an existing option);
  **hot**: "τ above the hottest state" goes to `s_max` with `D` kept.

Per mesh (48 runs; uniform; refined `[0, 0.2)` with the parent-centred
primitive fill; refined with the conserved bounded fill), each cell:
blow-ups (95% Wilson where not 0/48) · fallbacks median / max · largest `W`
median / max · injected `D` and `τ` (the reset's net writes over the run)
median / max · how far two runs 10⁻¹⁵ apart drift (largest relative `D`
difference at `t = 0.4`) · the reset's step-limiter writes per run
(median). One value where all 48 agree to the digits printed.

| variant | change needed | uniform | refined, primitive fill | refined, conserved fill | hydrodynamic tube | suite (25405 tests) |
|---|---|---|---|---|---|---|
| released (A1.01) | — | 0/48 · 26/238 · 82/100 · 3.9e−8/7.6e−8, 8.5e−7/3.5e−6 · **0.8** · 10876 | 0/48 · 72/279 · 92/100 · 3.6e−8/5.1e−8, 1.3e−7/1.3e−6 · **4.2** · 25696 | **3/48** (2.1–17%) · 49/425 · 87/100 · 3.4e−8/5.6e−8, 8.6e−8/1.7e−6 · **3.7** · 25877 | `D` −8.4e−12, `W` 4.936, 11686 writes (refined −1.6e−11, 5.104; conserved −1.5e−11, 5.116) | pass |
| A2 | option | 0/48 · 0/1 · 22/61 · 7.8e−9/1.4e−8, −5.0e−7/−1.7e−7 · 0.82 · 11984 | 0/48 · 0/33 · 24/100 · −3.2e−9/3.0e−9, −1.4e−6/−8.4e−7 · 8.9e−3 · 27976 | 3/48 (2.1–17%) · 0/20 · 26/100 · −3.0e−9/8.2e−9, −1.4e−6/−5.9e−7 · 7.3e−4 · 28080 | moves: −2.7e−9, `W` 4.856 (refined −9.5e−9) | 3 fail: the SSP3 ideal magnetized atmosphere **blows up** (4.6e3); the two coarse-fine atmosphere assertions |
| A2.5 | option | 0/48 · 0/0 · 12/100 · −5.6e−9/1.1e−8, −6.8e−7/4.6e−7 · 4.5 · 12022 | — | — | moves: −8.1e−9, `W` 4.865 | — |
| **A3** (= A5 = A10 = A20, every digit) | option | 0/48 · 0 · 4.8 · −1.1e−8, −7.3e−7 · 4.7e−14 · 12031 | 0/48 · 0 · 4.9 · −1.4e−8, −1.5e−6 · 2.8e−13 · 28036 | 0/48 · 0 · 5.0 · −1.3e−8, −1.5e−6 · 8.1e−14 · 28143 | **moves**: −1.17e−8, `τ` −4.1e−8, `W` 4.869, 12031 writes (refined −1.41e−8, 5.048; conserved −1.40e−8, 5.046) | 3 fail: the ARS ideal row (5.1e−9, not ≥ 1); the coarse-fine hydrodynamic injection (−1.4e−8, not ≤ 1e−10); the width-4 control (`τ` −7.2e−8, not ≥ 1e−5) |
| B | EntropyEOS (EOS-6) | 0/48 · 0 · 4.8 · −1.2e−8, −7.4e−7 · 1.6e−13 · 12010 | 0/48 · 0 · 5.0 · −1.4e−8, −1.5e−6 · 7.6e−13 · 27973 | 0/48 · 0 · 5.0 · −1.4e−8, −1.5e−6 · 2.9e−13 · 28057 | bit for bit | 1 fail: the SSP3 ideal magnetized atmosphere **blows up** (1.1e4) |
| Breset | our reset | as B, every digit | as B | as B | bit for bit | 1 fail: as B (9.6e3) |
| **B + coll** | EOS-6 + option | as B | as B | as B | bit for bit | 1 fail: the ARS ideal row (5.6e−8) |
| **Breset + coll** | our reset + option | as B | as B | as B | bit for bit | 1 fail: the ARS ideal row (4.9e−8) |
| B + hot (2026-10-16's EOS-5) | EntropyEOS | as B | as B | as B | bit for bit | 1 fail: the ARS ideal row (−4.5e−9) |
| C | EntropyEOS (EOS-7) + option | 0/48 · 17/188 · 100/100 · 4.2e−8/6.9e−8, 1.2e−6/3.4e−6 · 0.85 · 10882 | 1/48 (0.4–11%) · 71/479 · 100/100 · 3.7e−8/5.7e−8, 1.8e−7/1.9e−6 · 0.78 · 25848 | **5/48** (4.5–22%) · 91/300 · 100/100 · 3.5e−8/6.4e−8, 9.9e−8/6.3e−6 · 3.8 · 25968 | the colder initial atmosphere: −8.3496e−12, `W` 4.9356869 | 1 fail: the width-4 control (`τ` −2.5e−10) |
| B + C | EOS-6, EOS-7 + option | 0/48 · 0 · 4.8 · −1.2e−8, −7.4e−7 · 1.4e−13 · 12000 | 0/48 · 0 · 5.0 · −1.4e−8, −1.5e−6 · 9.0e−13 · 28000 | 0/48 · 0 · 5.0 · −1.4e−8, −1.5e−6 · 6.9e−14 · 28077 | as C | 2 fail: B's and C's |
| A3 + C | option + EOS-7 | 0/48 · 0 · 4.8 · −1.1e−8, −7.3e−7 · 1.8e−13 · 12031 | 0/48 · 0 · 4.9 · −1.3e−8, −1.5e−6 · 8.3e−13 · 28037 | 0/48 · 0 · 5.0 · −1.3e−8, −1.5e−6 · 7.1e−14 · 28143 | as A3, to 8 digits | 3 fail: as A3 |
| A2 + B | option + EOS-6 | 0/48 · 0 · 4.8 · −1.2e−8, −7.3e−7 · 1.3e−13 · 12031 | 0/48 · 0 · 4.9 · −1.4e−8, −1.5e−6 · 1.1e−12 · 28033 | 0/48 · 0 · 5.0 · −1.4e−8, −1.5e−6 · 1.5e−13 · 28138 | as A2 | — |

Beyond the tube (uniform, 48 runs each: blow-ups; largest `W` median /
max; every entry deterministic but the released policy's and A3's under
ARS):

| variant | ARS(4,4,3) | `Bʸ = 10⁻²` | ideal, SSP3 | ideal, ARS | 400 cells | `μ_max = 30` |
|---|---|---|---|---|---|---|
| released | 15/48; 100/100 | 47/48 | 0/48; 18.6 | 48/48 | 2/48; 100/100 | 0/48; 32/100 (chaotic) |
| A2 | — | — | **48/48** | — | — | — |
| A3 | **1/48** (0.4–11%); 100/100, chaotic | 0/48; 16 | 0/48; 4.0 | 0/48; 100/100 | 0/48; 5.6 | 0/48; 4.8 |
| B, B + C | 0/48; 7.0 (7.8) | **48/48** | **48/48** | **48/48** | 0/48; 5.6 | 0/48; 4.8 |
| Breset | — | — | **48/48** | **48/48** | — | — |
| B + coll | 0/48; 7.0 | 0/48; 16 | 0/48; 4.8 | 0/48; 4.3 | 0/48; 5.6 | — |
| Breset + coll | 0/48; 7.0 | 0/48; 16 | 0/48; 5.5 | 0/48; **53** | 0/48; 5.6 | — |
| B + hot | 0/48; 7.0 | 0/48; 16 | 0/48; 4.8 | 0/48; 4.3 | 0/48; 5.6 | 0/48; 4.8 |
| A3 + C | 2/48; 68/100 | 0/48; 16 | 0/48; 4.0 | 0/48; 100/100 | 0/48; 5.6 | 0/48; 4.8 |

What else moves in the suite (Julia 1.13, one thread; the released
policy through the emulation reproduces every printed number): under
every variant with a working reset the magnetized tube (`W` 6.63 → 4.76
… 4.80, fallbacks 92 → 0, injected rest mass `5.0·10⁻⁸` → `−1.1 …
−1.2·10⁻⁸`) and its coarse-fine run; the ARS rarefaction's floor
(2.7·10⁻¹⁰ → 1.0·10⁻¹⁰ under B and A5, 2.2·10⁻¹⁰ under A10, unchanged
under A3); SSP3's ideal magnetized atmosphere (1.56·10⁻⁹ → about
−6.7·10⁻⁹, `W` 4.83 → 4.0); under A`k` the hydrodynamic tube and its
coarse-fine run. Step 3's sweep moves only where the collapse branch is
changed: under hot (fallbacks without the cutoff 36, 78, 103 → 33, 74,
90; the `Float64` kernel test 47 → 48 of 48) and under coll (35, 69, 92,
and in the cutoff sweep at `μ_max = 10` the row `Γ = 2`, `f = 1` from 1
to 4 fallbacks; *corrected 2026-10-21*, this said `Γ = 4/3`, 0 → 4 — every
row `f ≤ 0.3` stays at none under both).

**Reading** *(proposed, for Erik; decided 2026-10-21 as B + coll, with B
in this package's recovery wrapper on EntropyEOS's new flag — below, 2026-10-21)*:
- **The smallest trigger that works is 3.** A2 and A2.5 keep the chaos
  (two runs drift 0.8 and 4.5 times `D` apart on the uniform mesh, `W` to
  100) and A2 blows up the ideal magnetized atmosphere; A3, A5, A10 and
  A20 are the same run to every digit printed, deterministic on all three
  meshes, `W ≤ 5`, no fallback, and hold at 400 cells, `Bʸ = 10⁻²`,
  `μ_max = 30` and under ideal SSP3. It works by resetting the HLLE
  precursor before it builds up (a cell next to a reset one never reaches
  `3 ρ_atm` in one step here), not by touching the defect — a margin
  between 2.5 and 3 that depends on the flux and the step. It needs no
  change but the cases' policy, but it moves the hydrodynamic tube
  (−1.2·10⁻⁸ … −1.4·10⁻⁸ of rest mass, 3% more writes), fails three
  assertions written for the released policy, and leaves ARS chaotic
  (1/48 blow-ups; the ideal atmosphere at `W = 100`).
- **B is the defect's own fix** and leaves the hydrodynamic tube and
  every result without a magnetized atmosphere bit for bit — but **not on
  its own**: the collapse branch then fires (the ideal magnetized
  atmosphere and `Bʸ = 10⁻²` blow up in 48 of 48 runs), so it needs
  `collapse_to_atmosphere` (an existing option) or hot. **B + coll** is
  clean in every case measured, ARS included, deterministic everywhere,
  and fails only the ARS row of the ideal atmosphere — which every working
  variant fails, since that row was this policy artefact.
  **Breset + coll** needs no upstream change and is the in-process form
  to every digit on the tube on all three meshes and in the suite, but it
  does not reach the stage solve: the ideal atmosphere under ARS reaches
  `W = 53` (4.3 in-process).
- **C does nothing** for the tube on its own (0, 1 and 5 of 48 blow-ups,
  `W` at the cap) nor on top of A3 or B: the precursor's trouble is its
  momentum, not its entropy.
- So: **Breset + coll now** (TreeGRRMHD-side, the existing option in the
  cases' policy, no upstream wait), with EOS-6 upstream if Erik agrees that
  a density raised to the atmosphere's should take the atmosphere's
  velocity; hot instead of coll if the cutoff sweep's 4 fallbacks matter.
  A3 if Erik prefers EntropyEOS's existing reset and accepts the moved
  hydrodynamic tube. Either way the ARS assertion (`ars.t.injected_D ≥ 1`)
  and, under A3, the two coarse-fine atmosphere assertions are Erik's to
  restate.

Step 3's pointwise sweep need not be extended to decide this: the front's
fallbacks have no admissible root, and a sweep built backwards from known
solutions cannot contain them; nor does the safe `μ_max` depend on them.
The class of predictors the sweep could add is proposed in [CODE.md, "Floors, the atmosphere and the magnetosphere"](CODE.md#floors-the-atmosphere-and-the-magnetosphere).

**2026-10-21.** **A density raised to the atmosphere's is the atmosphere at rest**
*(decided by Erik 2026-10-21, with EntropyEOS's review; EOS-5 withdrawn,
EOS-6 superseded, the decision kept in this package and keyed on a flag
that reports a fact — the investigation above, 2026-10-16 and 2026-10-17)*. EntropyEOS 1.1.0 (EOS-8,
unregistered, through `[sources]`; `[compat]` `"1.1"`) reports
`FLAG_POL_ρ_FLOORED` (bit 16) where a repair raised `ρ` to `ρ_atm` without
an atmosphere reset, i.e. wrote `ρ cosh w > D` — its entropy-floor branch,
which kept the coldest state's rapidity at the momentum, `W ≈ |S|/ρ_atm`.
(The rapidity cap raises `ρ` too but keeps `D`, and does not set it.)
- **Where:** `src/con2prim.jl`, the one wrapper around `con2prim_safe` —
  `fluid_recovery` (under `con2prim_hydro`) and `ideal_recovery` (under
  `con2prim_ideal`) are its only two calls, so the reset, the right-hand
  side's `P`, the stage solve's predictor, iterates and ideal seed, and
  `IdealConductor`'s stages all see it; none of them uses EntropyEOS's
  conserved output, every one rebuilds the conserved state with this
  package's `prim2con` (checked 2026-10-21).
- **What:** `flags & FLAG_POL_ρ_FLOORED != 0`, tested alone — not tied to
  `S_FLOORED`, EntropyEOS's internal path — returns the atmosphere at rest,
  `policy_atmosphere(eos, pol, D Yₑ/D)`, its EOS point by `evaluate` (the
  stage solve's Jacobian reads it), flagged `FLAG_POL_ATMOSPHERE |
  FLAG_POL_ρ_FLOORED` — the replacement and its cause, not the discarded
  state's clamps (amended 2026-10-22, decided by Erik: as EOS-9 asks of
  EntropyEOS's own atmosphere replacements; on the branch
  `claude/no-collapse-to-atmosphere`). A branch, no mask multiplied;
  `isbits`, allocation-free, inferred, and the same bit for bit in a CPU
  kernel at `Float64` and `Float32` (`test/recovery_tests.jl`).
- **This package's rule** *(decided by Erik 2026-10-22, option (b):
  EntropyEOS reports facts, the application decides)*: a density the policy
  floored is the atmosphere at rest, so every state this package writes
  holds `D_out ≤ max(D_in, D_atm)` (`D_atm = ρ_atm`, the atmosphere at
  rest). The criterion is TreeGRRMHD's, enforced by this wrapper — not a
  property EntropyEOS promises; EntropyEOS's floored output itself raises
  `D`. The tallies are unchanged by the narrower flags: a floored stage is
  still counted as repaired (`X_POLICY`), its two bits reach the stages' `|`
  (`X_POLICY_OR`), and the reset writes it (`FLAG_POL_ANY`).
- **The collapse branch** *(gone in EntropyEOS 2.0, and with it the
  option's use; see "EntropyEOS 2.0" below)*: a hot near-vacuum cell whose energy lies above
  the hottest state of the window is, to the default policy, past the
  collapse ceiling, and is written at `ρ_ceiling` (10⁶ for the shock gas):
  every blow-up of the magnetized tube. The cases with a magnetized
  atmosphere set EntropyEOS's existing `collapse_to_atmosphere`
  (`case_policy` in `src/cases/shocktubes.jl`; today `atmosphere_tube_case`,
  hydrodynamic or magnetized — without a field the branch never fires and
  the hydrodynamic tube is the same bit for bit). Not the other cases: the
  shock tubes, the current sheet, the waves and the 2D/3D cases hold no
  near vacuum, and the near-vacuum rarefaction is hydrodynamic and never
  reaches the branch (its numbers below are unchanged by it); a star's
  magnetosphere (steps 10 and 12) will need it and states it in its case.
  Its cost, measured with the option set in every policy of the suite
  (2026-10-17): step 3's sweep gains fallbacks — without the cutoff 36,
  78, 103 → 35, 69, 92, and with it at `μ_max = 10` the row `Γ = 2`,
  `f = 1` goes from 1 to 4 (every row `f ≤ 0.3` stays at none); as set
  now, per case, the sweep is untouched. Writing such a state at the
  entropy ceiling with `D` kept instead (the note in PLAN.md's EOS-5) does
  not cost the sweep anything, and is Erik's call. *(Resolved 2026-10-24:
  overtaken by EntropyEOS 2.0's level 1, EOS-9, whose `S_CEILED` keeps `D`.)*
- **Measured with the real 1.1.0** (`bin/front_investigation.jl`; the same
  48 perturbed runs as before), every number the emulated "B + coll" gave,
  to every digit printed: on the uniform mesh, the refined mesh with the
  parent-centred primitive fill and with the conserved bounded fill, 0/48
  blow-ups, no fallback, largest `W` 4.8, 5.0, 5.0, injected `D`
  −1.2·10⁻⁸, −1.4·10⁻⁸, −1.4·10⁻⁸ and `τ` −7.4·10⁻⁷, −1.5·10⁻⁶,
  −1.5·10⁻⁶ in every run; two runs 10⁻¹⁵ apart 1.6·10⁻¹³, 7.6·10⁻¹³,
  2.9·10⁻¹³ apart; 12010, 27973, 28057 step-limiter writes a run; the
  hydrodynamic tube bit for bit on all three. Beyond the tube (uniform):
  ARS(4,4,3) 0/48, `W` 7.0, 23 fallbacks; `Bʸ = 10⁻²` 0/48, `W` 16; the
  ideal magnetized atmosphere 0/48 under SSP3 (`W` 4.8) and under ARS
  (`W` 4.3, where the reset-only form reached 53); 400 cells 0/48, `W`
  5.6; `μ_max = 30` 0/48, `W` 4.8. The only differences from the emulation
  are its reach and a reported bit: the stages' `|` of policy flags now
  carries bit 16 (66816 where it was 1280), and step 3's sweep, whose
  policies no longer set `collapse_to_atmosphere`, prints what it did
  before.
- **The suite** (Julia 1.13, one thread; and the clean-checkout check,
  which resolves EntropyEOS 1.1.0 from `main`): 25873 pass and one broken —
  the ARS row of the ideal magnetized atmosphere (`ars.t.injected_D ≥ 1`;
  ARS now injects 5.6·10⁻⁸ at `W` 4.1), marked `@test_broken` pending
  Erik's decision. *(Decided by Erik 2026-10-22:)* that row now asserts
  what is true — neither tableau runs away there: injected rest mass
  within 10⁻⁶ (measured −6.6·10⁻⁹ and 5.6·10⁻⁸), energy within 3·10⁻⁴
  (−1.7·10⁻⁵, −2.4·10⁻⁵), final `W ≤ 5` (4.01, 4.11) — a regression check of
  this recovery ([CODE.md, "The partition"](CODE.md#the-partition) has the re-measured comparison); and the
  magnetized tube asserts no fallback again, on the uniform mesh and on the
  refined one of `test/refinement_cases_tests.jl` (none in any of 48
  perturbed runs on all three meshes). The suite then passes whole, 25876
  tests (Julia 1.13, one thread). What moves against the released policy: the magnetized
  tube (`W` 6.63 → 4.80, fallbacks 92 → 0, injected `5.0·10⁻⁸`,
  `1.7·10⁻⁶` → `−1.18·10⁻⁸`, `−7.4·10⁻⁷`) and its coarse-fine run
  (`−1.4·10⁻⁸`, `−1.5·10⁻⁶`); SSP3's ideal magnetized atmosphere
  (`1.56·10⁻⁹` → `−6.63·10⁻⁹`, `W` 4.83 → 4.01); and the one
  hydrodynamic case, ARS's near-vacuum rarefaction, whose undershoot the
  wrapper now puts at rest (`ρ` 2.7·10⁻¹⁰ → 1.0·10⁻¹⁰, resets 161/118 →
  131/110; its assertion, `≤ 10⁻⁹`, holds; SSP3's row is unchanged).

**2026-10-22.** **Investigation (2026-10-22)** *(branch `claude/no-collapse-to-atmosphere`,
an experiment for Erik, not decided — *(resolved 2026-10-24: overtaken by
EOS-9 in EntropyEOS 2.0, and no case sets `collapse_to_atmosphere`)*;
`bin/hot_projection.jl`,
`bin/endpoint_measure.jl`, `bin/front_investigation.jl`; EOS-9 in PLAN.md,
rewritten the same day after Erik's review in six questions)*: can the
atmosphere tubes do without `collapse_to_atmosphere`, an excision choice
meant for collapsing stars? **Yes, with one EntropyEOS change, EOS-9:** step
4's two endpoint branches made edge-consistent and guarded, the hot one
projecting onto the entropy ceiling with `D` and the momentum kept (up to
the rapidity cap) and the density clamped into the box and reported —
never `pol_collapse`. With it and the option off, every measured row is as
clean as with the option and the hydrodynamic tube is bit for bit; without
it the ideal magnetized atmosphere and `Bʸ = 10⁻²` blow up in every run.

*What 1.1.0 does* (origin/main 43923c7). When the solve fails, step 4 solves
the momentum at the two edges of the window `sr_ref = srange(D/cosh w_ref)`
(`w_ref` the failed solve's rapidity). τ below the coldest state there
(`f₂ > 0` at `s_min`): the state is written at `ρ₁ = D/cosh w₁`, clamped
into `[ρ_atm, ρ_ceiling]` (reported since 1.1.0), at `s_min` of
`srange(ρ₁)`; τ above the hottest (`f₂ < 0` at `s_max`): `pol_collapse`,
`ρ_ceiling` at `s_max`, unless `collapse_to_atmosphere`. Step 1 sends
`D > D_max` and `τ − B² > τ_max` to `pol_collapse` before any solve.
`D_max = ρ_ceiling W_cap`, `τ_max = max ρh(s_max) W_cap²` over a 5×3 grid:
`10⁸` and `1.5·10²⁰` for the shock gas, `10⁶` and `1.6·10¹¹` for the waves'
gas, 0.1 and 21 for EntropyEOS's test `HybridEOS`, `10¹⁷` and `1.2·10¹⁹` in
g/cm³ for the synthetic table (0.16 and 19.6 through `GeometricEOS`) — no
state of this package's cases comes near them.

*Measured on the synthetic table* (`bin/endpoint_measure.jl table`; its
window depends on `ρ`, the analytic EOSes' does not; random valid states
across the box, hydrodynamic and MHD, `τ` scaled down or up; about 4000
inputs reaching step 4 per branch and mode, the same in g/cm³ and through
`GeometricEOS`):

| | cold branch (hydro / MHD) | hot branch (hydro / MHD) |
|---|---|---|
| edge at `ρ₁` against at `ρ_ref`, fraction of the window (median / max) | 1.5·10⁻⁵ / 2.1·10⁻⁵, both | 2.1·10⁻³ / 0.11; 2.1·10⁻³ / 0.27 |
| diagnosis flips at `ρ₁`; with a solve 1000× tighter and 10× longer | 0; 0 | 0; 0 |
| endpoint solve: converged / at the precision floor / capped / non-finite | all / 0 / 0 / 0 | 99.1% / 0.9% (≤ 8 tol) / 0 / 0; 99.8% / 0.2% / 0 / 0 |
| 1.1.0: output, `\|ΔS\|/\|S\|` (median / max) | at `s_min(ρ_out)`, 1.7·10⁻⁸ / 3·10⁻⁸ | `ρ_ceiling` for every input |
| first EOS-9 emulation (`sr_ref`'s ceiling, then projected): `\|ΔS\|/\|S\|`; `s_out` below the edge | — | 0.43% / 5.5%; 0.33% / 5.6%, `s_out` up to 0.27 of the window below the edge (MHD) |
| fixed point `ρ ↦ s_edge(ρ) ↦ w ↦ D/cosh w`: passes; `\|ΔS\|/\|S\|` max | 4; 6.5·10⁻¹², 1.1·10⁻¹¹ | 13–17; 3.3·10⁻¹⁰, 1.0·10⁻⁹ |
| edge solve (one root find, `s = s_edge(D/cosh w)` inside): evaluations; `\|ΔS\|/\|S\|` max; agrees with the fixed point | 20–30; 1.3·10⁻¹⁰, 3.6·10⁻¹¹; all | 20–30; 4.6·10⁻¹⁰, 6.7·10⁻¹⁰; all |
| EOS-9 as rewritten (emulated): `s_out` at the edge; `\|ΔS\|/\|S\|` median / max; flags | yes; 7·10⁻¹⁶ / 1.3·10⁻¹⁰; `S_FLOORED`, `\| ρ_FLOORED` on 3 and 5 | yes; 2·10⁻¹⁵ / 6.7·10⁻¹⁰; `S_CEILED`, `\| ρ_CEILED` on 17 and 9 |

Step 1's `τ_max` stopped 8% (hydro) and 11% (MHD) of the inputs aimed at the
hot branch, writing `ρ_ceiling` for states the table represents. In the
tubes (`bin/endpoint_measure.jl tubes`) every endpoint solve converged — 584
diagnoses in the cut-off tube, 1042 at `Bʸ = 10⁻²`, 875 and 1318 in the
ideal atmosphere under SSP3 and ARS — and no diagnosis flipped with the
longer solve. The endpoint solves that missed the tolerance on the table
all sat at the residual's floating-point floor (`|f₁|/cosh w ≤ 8 tol`, 93
of 166 out of iterations with the bracket already collapsed, the rest
collapsed earlier): the guards accept a bracket collapsed around a sign
change as a root.

*The formulation chosen*, the edge solve: one root find gives the diagnosis
and the projection at the same density, the momentum to the solver's
tolerance, `s` exactly at the edge, in 20–30 evaluations, where the fixed
point needs 4 (cold) to 17 (hot) full solves for the same answer; the
first emulation, at `sr_ref`'s ceiling, missed the momentum by up to 5.6%.
Erik's decisions are in the request: the density clamped and reported in
the hot branch as in the cold one, never the atmosphere (Q3 (b)); flags
that describe the returned state both ways, the atmosphere replacing a
state carrying only `ATMOSPHERE` and its cause (Q4); `check_con_state`
sharing the diagnosis (Q5); step 1 on `D_max` only, the `D_max` collapse
reporting `ρ_CEILED` (Q6 (a)).

*Measured in the tubes* (48 perturbed runs each; the recovery wrapper's
atmosphere at rest on in every column; blow-ups; largest `W` median/max;
fallbacks; injected rest mass; two runs 10⁻¹⁵ apart):

| | option on, 1.1.0 (470e8d9) | **option off, EOS-9 as rewritten** | option off, first EOS-9 emulation | option off, 1.1.0 (control) |
|---|---|---|---|---|
| uniform | 0/48; 4.8; 0; −1.2e−8; 1.6e−13 | same; 4.4e−14 | same; 1.6e−13 | same |
| refined, primitive fill | 0/48; 5.0; 0; −1.4e−8; 7.6e−13 | same; 2.4e−12 | same | same |
| refined, conserved fill | 0/48; 5.0; 0; −1.4e−8; 2.9e−13 | same; 1.6e−13 | same | same |
| hydrodynamic tube (3 meshes) | −8.4e−12, −1.6e−11, −1.5e−11 | bit for bit | bit for bit | bit for bit |
| ARS(4,4,3) | 0/48; 7.0; 23; −1.2e−8 | same | same | same |
| `Bʸ = 10⁻²` | 0/48; 16; 1; −8.5e−9 | same (8928 hot projections, all floored and capped) | same | **48/48** |
| ideal, SSP3 | 0/48; 4.8; 0; −6.6e−9 | 0/48; 4.8; 0; −6.7e−9 (8976, 8448 floored) | same | **48/48** |
| ideal, ARS | 0/48; 4.3; 0; +5.6e−8 | 0/48; 4.3; 0; −4.5e−9 (17,856, 17,040 floored) | same | **48/48** |
| 400 cells; `μ_max = 30` | 0/48; 5.6; 0 — 0/48; 4.8; 0 | same | same | same |
| step 3's sweep without the cutoff: fallbacks Γ = 4/3, 5/3, 2 | 36, 78, 103 | **33, 74, 90**; the kernel test 48 of 48 at `Float64` and `Float32` (47) | 33, 74, 90 | 36, 78, 103 |
| step 3's sweep with the cutoff | 0 at `f ≤ 0.3`; 1 at Γ = 5/3 and 2, `f = 1` | same | same | same |
| suite (Julia 1.13, one thread) | 25876 pass | **25940 pass** (with this branch's tightened recovery test) | 25876 pass | 3 fail: the ideal magnetized atmosphere blows up |

In the cut-off tube, at 400 cells, at `μ_max = 30` and under ARS the hot
branch never fires: there the option was already idle. Where it fires, the
rewritten projection floors the density (the cell's `D/cosh w` lies below
`ρ_atm` nearly always) and reports it; this package's wrapper then writes
the atmosphere at rest — the same states the first emulation sent to the
atmosphere inside EntropyEOS, so the tubes' numbers agree to the digits
printed, but the decision is now ours. On this branch the plain suite
(without the emulation) fails those three assertions: it is an experiment,
and EOS-9 is what it waits for.

**2026-10-24.** The section's opening was amended for EntropyEOS 2.0: the
valid range became level 1's and the atmosphere level 2's, with no collapse
ceiling, and the text of 2026-10-21 above was kept as 1.1's record. From
then on the recovery calls `con2prim_safe` and `apply_policy`, the
atmosphere tube no longer sets `collapse_to_atmosphere`, and the rule of
2026-10-21 is unchanged — now `apply_policy`'s own rule on 2.0's
`ρ_FLOORED` ([CODE.md, "Floors, the atmosphere and the magnetosphere"](CODE.md#floors-the-atmosphere-and-the-magnetosphere), "A density raised to the atmosphere's is the atmosphere
at rest").

**EntropyEOS 2.0** *(amended 2026-10-24, EntropyEOS 2.0; tag `v2.0.0`; stage 2 of the
recovery plan, `claude/recovery-pipeline-2`; Symmetry, AMD EPYC 7532 and
7543 nodes, Julia 1.13, `bin/front_investigation.jl` — its new `beyond`
mode runs the rows beyond the tube, the 1.1 control with this file's
`beyond` copied onto the stage-1 tree, `HOT_PROJECTION=0`)*.

The 48 perturbed runs (as before; blow-ups with a 95% Wilson interval;
injected `D` min / median / max; fallbacks; largest `W` min / median /
max; two runs `10⁻¹⁵` apart, the largest relative difference of `D`), 2.0
with `s_atm` at the midpoint (the package's choice), 2.0 with its default
`s_atm` (the window's minimum), and 1.1 with `collapse_to_atmosphere`
(the control, reproducing the numbers above to every digit on the uniform
mesh and beyond the tube; its refined row as recorded above):

| | 2.0, `s_atm` midpoint | 2.0, `s_atm` minimum | 1.1 + collapse (control) |
|---|---|---|---|
| uniform | 0/48; −1.2e−8 (all); 0; 4.8 / 4.8 / 7.1; **1.4e−4** | 0/48; −1.2e−8; 0; 4.8 / 4.8 / 6.0; 1.7e−13 | 0/48; −1.2e−8; 0; 4.8; 1.6e−13 |
| refined, primitive fill | 0/48; −1.4e−8; 0; 5.0 / 5.4 / 11.0; **1.3e−4** | 0/48; −1.4e−8; 0; 5.0 / 5.0 / 11.8; **2.0e−4** | 0/48; −1.4e−8; 0; 5.0; 7.6e−13 |
| hydrodynamic tube (uniform; refined) | −8.3517666767e−12, `W` 4.9356884465, 11686 writes; −1.6335e−11 | −8.3661885391e−12, `W` 4.9356868767, 11686; −1.5695e−11 | −8.3517666780e−12, 4.9356884465, 11686; −1.6e−11 |
| ARS(4,4,3) | **48/48** (injected `D` 5.1e−6 … 1.1e−5, 12 runs on the laptop) | **48/48** | 0/48; −1.2e−8; 23; 7.0 |
| `Bʸ = 10⁻²` | 0/48; −2.1e−8 / −1.1e−8 / −8.7e−9; 0 / 1 / 1; 4.5 / **26** / **100** | 0/48; 0 / 1 / 1; 4.1 / **25** / **100** | 0/48; −8.5e−9; 1; 16 |
| ideal, SSP3 | 0/48; −9.0e−9 / −7.8e−9 / −7.2e−9; 0; 4.7 / 4.8 / 5.1 | 0/48; −8.1e−9 / −7.8e−9 / −1.4e−9; 0; 4.7 / 4.8 / 5.1 | 0/48; −6.6e−9; 0; 4.8 |
| ideal, ARS | **42/48** (injected 5e−7 … 9e−7 where not) ; 14 / 26 / 58 | **47/48** | 0/48; +5.6e−8; 0; 4.3 |
| 400 cells | 0/48; −1.5e−8; 0; 5.6 | 0/48; −1.5e−8; 0; 5.6 / 5.6 / 10.3 | 0/48; −1.5e−8; 0; 5.6 |
| `μ_max = 30` | 0/48; −1.2e−8; 0; 4.8 | 0/48; −1.2e−8; 0; 4.8 | 0/48; −1.2e−8; 0; 4.8 |

"Blow-up" is the harness's (defined in [CODE.md, "Floors, the atmosphere and the magnetosphere"](CODE.md#floors-the-atmosphere-and-the-magnetosphere), "The perturbed atmosphere tubes"); under
ARS it is the rest mass, `10⁻⁶` to `10⁻⁵` of a box holding 0.5, at a
modest `W` (5–7 in the cut-off tube), not 1.1's runaway to `10⁴`. Step 6's
tableau comparison re-measured (`bin/tableau_comparison.jl`, unperturbed):
Balsara, the resistive tube and the current sheet as before to the digits
of its table but Balsara 3 under ARS (L1 `D`, `τ`, `𝔅ʸ` 0.375, 18.7,
0.0591 → 0.360, 18.1, 0.0608, plateau 4.20% → 3.34%, resets 3/3 → 8/6, injected τ
`2.8·10⁻³` → `6.1·10⁻²`: ARS's undershoot at a strong shock, which the
reset fills, here too); the atmosphere rows SSP3 as before (hydrodynamic
`−8.4·10⁻¹²`; ideal `−7.8·10⁻⁹`, `W` 3.99; cut off `−1.2·10⁻⁸`, 0
fallbacks), ARS hydrodynamic `4.4·10⁻⁷` (1.1: `1.2·10⁻⁹`), ideal
`−2.0·10⁻⁹`, `W` 4.13, cut off `5.6·10⁻⁶` with 22 fallbacks and 33
recoveries, the rarefaction `1.5·10⁻⁶`, resets 133/116.

So **SSP3(4,3,3), the default, is unchanged on the uniform mesh** (but
the cut-off tube with the midpoint `s_atm` is no longer the same run in
every perturbation, though every one is clean), **and ARS(4,4,3) near the
vacuum regresses**: 1.1 was deterministic in every row; 2.0 puts large
negative `D` (to `−2.7·10⁻⁴` in the cut-off tube, `−7·10⁻⁵` in the
hydrodynamic one) into a few cells at the dense front at the end of a
step, which the reset fills with the atmosphere — all of the injected
rest mass. What was ruled out, by experiments on the laptop (12 perturbed
runs each, hydrodynamic and cut-off tube under ARS): the entropy faces on
the converged path (1.1's rule — `s` clamped, the root's `ρ` and `w` kept
— emulated in-process changes nothing), `seed_passes` (3 changes
nothing), `NOT_CONVERGED` (none occurs), a discontinuous recovery (none of
the stage limiter's recoveries jumps under a `10⁻¹³` perturbation, in
either version), and the repairs themselves (the states repaired above the
trigger are the same kinds and counts, 25 `S_FLOORED` and 22 floored to
the atmosphere against 1.1's 28 and 25, and 1.1's `con2prim_safe` on 2.0's
inputs returns the same conserved state to `10⁻⁸`). Bisected upstream: the
stage-1 tree on EntropyEOS 8879f4f (1.1's API, the commit before 2.0's
projection) is 1.1 to every digit; this tree on ab8eb9b ("Implement the
two-level projection") already regresses. In the magnetized ideal tube
under ARS the `S_CEILED` writes add to it: keeping `S` while lowering τ
turns heat into bulk motion, `W` 1.08 → 2.99 for one write (75 writes, a
median 1.11 times the unprojected root's `W`, at most 2.77), where 1.1
kept the rapidity. *(Decided by Erik 2026-10-24:)* accepted for now —
ARS is not the default and SSP3 is clean — and being isolated separately
(a TreeGRRMHD level 2 of its own cannot undo level 1's choice of face).
*(Amended 2026-10-26:)* isolated, and fixed by EntropyEOS 2.1's
`inside_window` (below); no longer accepted, gone.

**2026-10-26.** **The ARS(4,4,3) regression: cause, mechanism and fix** *(amended
2026-10-26, EntropyEOS 2.1; the investigation of 2026-10-24 on
`claude/recovery-pipeline-2` and `-3`, Symmetry job 581987)*.

- **Cause.** Since ab8eb9b (2.0's two-level projection) `con2prim_safe`
  accepts a converged root unflagged when it lies inside every face *to the
  slack* — 10⁻⁷ of the window's width for `s` at `Float64` — and returns it
  as it is; 1.1 clamped the same root onto `s_min` and flagged it
  `S_FLOORED`. The reproducer (ideal gas Γ = 5/3, `s` window (1, 40), `ρ_min =
  10⁻⁸`, the right-hand side's cold re-solve of a cell the stage limiter had
  just written onto the `s_min` face): 2.0 returns `s = 0.999999784528953`,
  5.5·10⁻⁹ of the window below `s_min`, with `policy_flags == 0`, where 1.1
  returned `s = 1`, `S_FLOORED` (`ρ`, `w` the same). Thermal energy is about
  10⁻¹⁰ of τ there, so `s` is fixed only to the solve's conditioning. The
  reconstruction tested face states against the *exact* window.
- **Mechanism.** A cell in the slack band is a local minimum of `s`; MC gives
  it zero slope, so its face values are its own value and fail the exact
  test, and the positivity fallback, which substitutes the cell's value,
  cannot repair them: the whole fluid group of that face goes to first order.
  Under ARS(4,4,3) the switch happens at stage 4, whose explicit weight is
  `b̃₄ = −7/4`: the first-order face raises the `D` flux into the neighbouring
  cell, and the negative weight subtracts it from a cell holding about
  `ρ_min`. Every large negative end-of-step `D`, down to `−7·10⁻⁵`, lay one
  cell downstream of a stage-4 slack cell, and together they accounted for
  all of the injected mass. Under SSP3 every weight is positive: no blow-up,
  but the same switch made the runs sensitive at rounding (the uniform
  cut-off tube's perturbed runs 1.4·10⁻⁴ apart, the `Bʸ = 10⁻²` tube at
  `W` 26–100).
- **The emulation** (job 581987, cn112, the stage-2 tree with the exact test
  widened by a slack of 0 or 10⁻⁷ of the window, 48 perturbed runs a row): at
  slack 0 (the code as it was) the faces the window test sent to the fallback
  numbered 1216 (cut-off tube, ARS), 27331 (ideal, ARS), 259 (hydrodynamic,
  ARS), 85 (cut-off tube, SSP3), 5683 (ideal, SSP3) and 923 (`Bʸ = 10⁻²`) over
  the 48 runs, with 48/48 and 42/48 blow-ups in the first two and the
  hydrodynamic ARS tube injecting `1.2·10⁻⁹ … 8.9·10⁻⁷` (median `4.3·10⁻⁷`); at
  slack 10⁻⁷ none, every row deterministic, the cut-off and ideal ARS rows
  0/48, hydrodynamic ARS `1.2·10⁻⁹` in every run (1.1's), `Bʸ = 10⁻²` SSP3
  1.1's `−8.5·10⁻⁹` and `W` 16.
- **The fix**: the reconstruction tests validity the way `con2prim_safe`
  does, `inside_window` (EOS-11; [CODE.md, "Reconstruction"](CODE.md#reconstruction)). Clamping the root onto
  the window, upstream or here, was rejected upstream: the primitives would
  no longer reproduce the returned conservatives to the tolerance.

Re-measured the same day ([CODE.md, "Floors, the atmosphere and the magnetosphere"](CODE.md#floors-the-atmosphere-and-the-magnetosphere), "The perturbed atmosphere tubes"): every
row deterministic again, but the ideal magnetized atmosphere under SSP3 and
under ARS still differing from 1.1. Not chased; **for Erik**. *(Resolved
2026-11-02: investigated 2026-10-30 and accepted by Erik, below.)*

**2026-11-02.** The ideal magnetized atmosphere's `W = 100` under
ARS(4,4,3), investigated 2026-10-30 on EntropyEOS 2.2.1 ([CODE.md, "Floors, the atmosphere and the magnetosphere"](CODE.md#floors-the-atmosphere-and-the-magnetosphere), "The ideal
magnetized atmosphere's `W = 100`"), accepted, decided by Erik 2026-11-02.
Not pursued: a TreeGRRMHD level 2 sending `S_CEILED` states to the
atmosphere still spikes (`W` 27; 65 if limited to `ρ < 1.1 ρ_min`).

## Time integration

### The partition

**Undated.** One IMEX Runge–Kutta integrator over the multi-set state
vector was marked "(decided)". An earlier version of the section called
SSP3(4,3,3) stiffly accurate; it was amended with PLAN.md to say that
neither SSP3(4,3,3) nor SSP2(2,2,2) is stiffly accurate.

**Undated.** IMEXRungeKutta's validation (step 3) measured SSP3(4,3,3)'s
L-stability and stiff-limit order; its A-stability by the E-polynomial was
"computed in step 1".

**Step 5.** The stored `𝔈`'s first-order convergence under
SSP3(4,3,3) and its projected second order under ARS(4,4,3) were measured
in step 5 (`test/wave_tests.jl`). The section then said: "SSP3(4,3,3) stays
the default (proposed in step 5); step 6's stiff-limit and atmosphere runs
are where to compare the two". `evolve!` as described in "As built" was
built in step 5 (`src/driver.jl`); `cfl = 2/5` was proposed in step 5
(TreeHydro's, under SSP3(4,3,3)'s explicit part, which is SSPRK(3,3)).

**Step 6.** "SSP3(4,3,3) stays the default; the question is closed"
(decided in step 6, on the comparison's measurements — Erik left the choice
to them). The cut-off atmosphere tube's stages in step 6's draw: ARS 7
fallbacks and 33 recoveries against SSP3(4,3,3)'s none and 6. In step 6
ARS(4,4,3) in the magnetized ideal atmosphere (`Bʸ = 10⁻³`, `B²/ρ = 100`)
was recorded injecting `2.6·10⁴` of rest mass into a box that holds 0.5 and
running away to `W = 49`.

**Step 7.** `cfl` began to default to `default_cfl(limiter)` (2/5, and 1/5
for MP5), and `after_step(p, u, t)` was added — rung 2a's `∇·𝔅` monitor
(`max_div_B`). The initial data's Gauss average was amended in step 7 to
its difference form. The step-5 form, `Σ w_q f_q` over the `3^D` nodes with
the weights multiplied out, rounded a constant to a neighbouring float, and
was the whole of the 2.7e−15 by which step 5's 2D check missed the 1D run
(see "The right-hand side").

**Step 8.** The current sheet's distance reads 9.559·10⁻⁴ and 9.560·10⁻⁴
(SSP3, ARS) "as it has since step 8's walls — rung 1b —".

**2026-10-21, 2026-10-22.** *(Amended 2026-10-22, decided by Erik: the
decision stands.)* The magnetized ideal atmosphere's runaway under ARS(4,4,3)
recorded in step 6 was EntropyEOS's repairs, not ARS: the entropy-floor
branch wrote `ρ_atm` at `W ≈ |S|/ρ_atm`, the collapse branch `ρ_ceiling`
("Floors, the atmosphere and the magnetosphere"). With a floored recovery
put at rest and the tube's `collapse_to_atmosphere` (2026-10-21) neither
tableau runs away there (the numbers are in `CODE.md`, "The partition"),
and the row no longer argues either way. The others still do, and the
default stands on them. The cut-off tube's stages became deterministic
(before 2026-10-21: 7 and 33 against none and 6 in step 6's draw).

The four atmosphere rows of the comparison were re-measured 2026-10-22
(`bin/tableau_comparison.jl atmosphere`, with the atmosphere-at-rest
recovery and EntropyEOS 1.1.0). The "before" values below are step 6's and,
where they differ, the tree just before 2026-10-21's decision, measured the
same day:

| case (200 cells) | SSP3, before | ARS, before |
|---|---|---|
| rarefaction into `10⁻⁸` (atmosphere `10⁻¹⁰`): min ρ; resets stage/step | — | before 2026-10-21: 2.1·10⁻¹⁰; 152/114 in step 6, 2.7·10⁻¹⁰; 161/118 since step 8 |
| atmosphere tube, `B = 0`: injected `D`, `τ` | — | before 2026-10-21: 2.4·10⁻⁹, 1.2·10⁻⁸ |
| atmosphere tube, ideal, `Bʸ = 10⁻³`: injected `D`, `τ`; max W at the end | before 2026-10-21: 1.6·10⁻⁹, −2.5·10⁻⁷; 4.83 | before 2026-10-21: 2.6·10⁴, 5.3·10¹³; 48.9 in step 6, 1.6·10⁴, 2.7·10¹³; 100 since step 8 — the policy artefact |
| atmosphere tube, `Constant(10³)` cut off at `μ_max = 10`: injected `D`, `τ`; fallbacks; most recoveries | before 2026-10-21: 2.5·10⁻⁸, 6.9·10⁻⁸; 0; 6 in step 6, 5.0·10⁻⁸, 1.7·10⁻⁶; 92; 33 since step 8 — chaotic | before 2026-10-21: 4.6·10⁻⁸, 1.5·10⁻⁶; 7; 33 in step 6, 6.8·10³, 2.4·10¹³; 725; 33 on the step-8 tree — chaotic |

("—": the original table gave no earlier value for that cell.)

**2026-11-10, step 11.** TreeGH's CFL factor under SSP3(4,3,3)'s explicit
part was measured with `coupled/gh_cfl.jl` on Symmetry (jobs 595054 and
595055, amddebugq, EPYC 7532).

How the scan works:
- TreeGH runs alone, and its implicit part is a copy.
- A factor counts as stable if the final RMS error stays finite and within
  100 times the error at the grid's first factor, times `(cfl/0.1)³`.

The results:
- **TreeGH's gauge wave** (`A = 1/20`, periodic, `h = 1/16`, `q = 4`,
  `ε_KO = 1/2`, `γ0 = 1`, `γ2 = −1/2`, to `t = 20`): stable at every factor
  from 0.10 to 1.50, under both tableaux. At 1.50 the error is 1.28e−2
  under SSP3(4,3,3) (4.62e−3 at 0.85) and 4.56e−3 under RK4 (4.25e−3 at
  0.10).
- **The star** (`N = 12`, one box level, `h = 0.5`, the matter held fixed,
  to `t = 100`): the error is 7.1328e−4 at every factor from 0.10 to 1.10,
  5.48e−3 at 1.15, 14.1 at 1.20 and `NaN` at 1.25. So the limit is 1.10.
  The scan's own criterion passed 1.15 and 1.20: it is too loose for a
  stationary case, whose error does not grow with the factor.
- **RK4 on the star** did not run within the job's hour.

`cfl_gh = 1/2` is proposed, half of 1.10, replacing the script's 1/4
(TreeGH's RK4 value). At `cfl_gh = 1/4` on the star, the two bounds are
6.48/h steps per M for TreeGH and 6.55/h for the matter. So the studies run
at 1/4 (jobs 595057–595059) take the same step counts as a run at 1/2.

### The implicit stage solve

**2026-09-25.** "The solve writes only `E` into `U`" was amended
2026-09-25 (the earlier wording is not recorded).

**2026-10-13, step 3 — The implicit stage solve.** *(Done, 2026-10-13, on `claude/step-3-stage-solve`.)* The review round that followed (2026-10-14) is under "Ohm's law and the conductivity".

`CODE.md`: "The implicit stage solve". Waits: none.

Changes: `src/stage_solve.jl`, with
```julia
solve_ohm_stage(eos, opts, pol, σ, m, cons★, E★, B, γΔt, guesses; iters) -> (E, prim, result, iters)
```
It contains:
- the Sherman–Morrison `E(v)`;
- the fixed-point iteration;
- Newton on `v`, with the Jacobian method decided and recorded;
- the ideal seed;
- the lagged-`v` fallback;
- `OhmStageResult` flags.

Accept:
- **σ = 0:** `E = E★` exactly, and the primitives are exactly the hydro recovery.
- **`IdealConductor`:** `E = −v×B` to round-off, with the ideal recovery's primitives.
- **The sweep:** on the grid `σγΔt ∈ 10^{−3…8}` × `b²/ρ ∈ 10^{−4…4}` × `W ∈ {1, 2, 10}`:
  - the full-system residual is ≤ 1e−10 at every converged point;
  - no NaN appears;
  - the branch map (fixed point, Newton or fallback) and the maximum iteration counts are
    recorded "(measured in step 3)".
- Allocation-free and kernel-callable.

*(Amended in step 3:)* as built, the signature is
`solve_ohm_stage(eos, opts, pol, σ, m, cons★, E★, B, γΔt, guesses; stage) -> (E, prim,
result, recoveries)`, with `stage::OhmStageOptions` for the tolerance and the limits, and
`result::OhmStageResult` two bit words (the solve's branch and modifiers, and EntropyEOS's
policy flags). The iteration runs on the fluid's share of the energy and momentum rather than
on `v`, with the velocity carried as `u = W v`; the Jacobian is analytic; repaired iterates are
replaced by the repaired state's share; `conductivity_slope` (`src/ohm.jl`) gives Newton
`∂σ/∂ρ`. `con2prim_hydro` and `con2prim_ideal` are split (`field_budget`, `fluid_recovery`,
`ideal_recovery`) so that the solve's recoveries are theirs bit for bit. The tests are
`test/stage_solve_tests.jl`, on stage problems built backwards from a known solution.

*(Measured in step 3, Julia 1.11 and 1.13:)* σ = 0 gives `E === E★` and the hydro recovery
`isequal`; `IdealConductor` gives `E = −v × B` to 5.6e−13 of `|B|`. Over the sweep, eight
problems a point at Γ = 4/3, 5/3 and 2: no NaN; at every converged point Ohm's law to 3.3e−16
and the matter to 1.5e−12 of `τ + D`; the fixed point takes every point with `b²/ρ ≤ 10⁻³` in
at most 6 recoveries, Newton the rest in at most 10 where no iterate needed a repair and 32
where some did; the fallback takes 36, 78 (77 at 1.11) and 103 of 2592 points, all at
`b²/ρ ≥ 10` and `σΔt ≤ 10²`, where both seeds are inadmissible but once. Beyond the list: the
analytic Jacobians agree with central differences to 1.1e−8 and 8.3e−8; the stage equations
have more than one root in that corner; under IMEXSSP3433 a resting cell's field decays at
orders 2.92 and 2.96 with its matter bit for bit; the solve is bit-identical in a CPU kernel at
`Float64` and `Float32`, inferred and allocation-free. Every bound on a residual or an error is
at least ten times the measurement, except where a bound is a theorem the measurement attains
(the stiff limit of `ohm_E`, `≤ 1 + 10⁻⁶`); the counts have room of 1.6× (recoveries) and 2×
(fallbacks); `CODE.md` has the rest.

**2026-10-14.** The magnetization cutoff, which takes σ to zero where the
uncut sweep falls back, was decided 2026-10-14.

**Step 3.** The specification was a three-dimensional root find for `v`,
`R(v) = v − V_c2p(S − E(v) × B, τ − ½(E(v)² + B²))`; step 3 amended it:
the same map, iterated on the fluid's share of the energy and momentum
instead.

Before step 3 the section had this open question:

**Clamps inside a Newton residual** (open). The Newton iteration on `v`
calls `con2prim_safe` in every residual, and `con2prim_safe` clamps
(atmosphere, ceilings, the rapidity cap). Where a clamp is active, the
residual is flat, and a Jacobian through it is singular.
- grim hit this, and moved its clamp out of the residual (reported by
  IMEXRungeKutta's survey, grim commit `df67cbb`).
- KHARMA instead backtracks the Newton step to keep `ρ` and `u` positive,
  and fills failed cells from their neighbours afterwards.

Where `con2prim_safe` reports a repair inside the iteration, the likely
answer here is to leave Newton for the fixed point or the ideal seed, and
to flag it. Rung 1's σ × magnetization sweep decides.

Step 3 built `solve_ohm_stage` (`src/stage_solve.jl`) and closed that
question ("decided in step 3, closing the (open) above"): the repaired
state's own share (`fluid_share`), the halved Newton step
(`OHM_BACKTRACKED`) and the flag (`OHM_REPAIRED`); leaving Newton for the
fixed point at a repair, the guess above, was not needed. In step 3 also:
the iteration on the fluid's share (amended in step 3); the allocation-free,
bit-identical kernel at `Float64` and `Float32`, Newton on `X` falling back
on 40 points against Newton on the velocity's 191, the derivatives'
agreement with central differences (1.1e−8 and 8.3e−8), the sweep and the
cost (all measured in step 3); the velocity carried as `u = W v`, the
`conductivity_slope` term, the choice of branch and the convergence test
(proposed in step 3); the analytic Jacobian (decided in step 3). The
section said that "step 5 counts them per chunk" of the
`OhmStageResult` flags.

**2026-10-24.** Under EntropyEOS 2.0 `test/stage_solve_tests.jl`'s bound on
the seeded fallbacks moved from 3 to 12 (a margin of 1.5), the only
assertion of the sweep that moved. Decided by Erik 2026-10-24: the bound of
12 is approved, for the uncut sweep only; the cutoff sweep the scheme runs
is unchanged.

### The IMEX package

**Undated.** IMEXRungeKutta.jl as the integrator was marked "(decided)".

**Undated.** Steps 4a–4c, the IMEX package, are done in its own repository, `~/src/jl/IMEXRungeKutta`,
following its `CODE.md`, its own plan, and its `CLAUDE.md` for the mechanics. They are independent
of steps 1–3 and may run before them.

What TreeGRRMHD needs from it:
- **4b**, which step 5 waits for: the integrator with the contract of `CODE.md`'s "The IMEX
  package", over TreeAMR's flat state vector.
- **4c:** SSP3(4,3,3) and SSP2(2,2,2), validated, with SSP3(4,3,3)'s L-stability and
  stiff-limit order recorded. Amend `CODE.md`'s "The partition" with them.
- A tag (v0.1.0). Registration is Erik's call; until then the package is added by URL.

**2026-09-24.** The specification moved to IMEXRungeKutta's `CODE.md`. The
section then said: "When its validation measures SSP3(4,3,3)'s L-stability
and stiff-limit order, amend The partition." That was done: "The partition"
records IMEXRungeKutta's validation of SSP3(4,3,3).

**2026-09-24.** *(Amended 2026-09-24: the steps' contents moved to that repository.)*

**2026-09-25.** The item on the tendency taken before the stage limiter
(the reset as both stage and step limiter) was amended 2026-09-25.

**2026-10-13, step 0.** *(Amended in step 0:)* done. IMEXRungeKutta is at v1.4.0, with `IMEXSSP3433`, `IMEXSSP222`,
both limiters and the `solve_imp!` contract; `CODE.md`'s "The partition" carries its
measurements. It is a dependency from step 0, through `[sources]`.

**Step 0.** The four per-step counts of IMEXRungeKutta (3 explicit
evaluations, 4 stage solves, 3 stage-limiter calls, 1 step-limiter call)
were measured in step 0. IMEXRungeKutta was a dependency from step 0,
through `[sources]`, so that the contract was checked before step 5 built
on it (proposed in step 0).

**2026-10-24.** With the step cache, the requirement was added that a step
is never retried or rejected, that its step limiter is its last call, and
that an exception leaves `integ.u = uⁿ`.

## Neutrinos

**2026-11-25.** Erik asked for a simple neutrino scheme, suggesting
GRaM-X's M0. GRaM-X has no neutrino treatment (Shankar et al. 2022 names M1
as future work); M0 is THC's, Radice et al. (2016, arXiv:1601.02426; revised
in 2018, arXiv:1809.11161), always paired with a leakage scheme. The design
in `CODE.md`, "Neutrinos", follows the 2018 version. Erik decided its six
choices as drafted, with these alternatives turned down:

- **M0 on the forest, not on a spherical grid of rays.** Radice et al.
  solve M0 on its own grid (a uniform 3096 × 32 × 64 spherical grid to
  756 km in 2018; rays at `Δr ≃ 244 m` in 2016), first-order and fully
  implicit along each ray. Here that would need a second grid, TreeAMR's
  point interpolation onto it, and an interpolation of our own back to the
  cells, and conservation across coarse-fine faces would be lost. On the
  forest the light-speed CFL that Maxwell's equations already impose costs
  nothing extra; the price is diffusion across the rays.
- **M0's energy equation in conservative form**, with the number's flux,
  rather than Radice et al.'s advective Eq. 9: the same equation where `∂_t`
  is Killing, and with it the energy conserved to round-off.
- **The matter's source along `k^μ`**, rather than Radice et al.'s
  `G^μ = Q u^μ`, which conserves energy only up to the Doppler difference
  between `−u_t` and `χ`.
- **Absorption implicit and closed-form**, before Ohm's stage solve, with
  the coefficients frozen at the cell's latest recovery, rather than
  explicit: the factor `(E/E^β)²` makes it stiff where hot neutrinos reach
  cold matter. Coupling it into the stage solve's Newton was not
  considered worth the cost for a scheme this approximate.
- **Neilsen et al. (2014)'s optical depth over all `3^D − 1` neighbours**,
  rather than the `2D` face neighbours, whose L1 distance overestimates `τ`
  by up to `√D` along a diagonal.
- **A separate field set and `src/neutrinos/`**, rather than six more
  slots in the matter's `U` (a run without neutrinos would no longer be
  today's bit for bit) or a sibling package now ("Possible extensions" had
  read "neutrino leakage and M1 as a separate package on the same forest";
  the rates are kept free of the mesh so that they can move when M1 needs
  them).

The scope's "No neutrinos" became "leakage plus M0 only". Not verified
against the papers' text, only against summaries of it: the diffusion
constant `𝒟 = 6` (the extracted 2018 text reads "66"; 6 is Rosswog &
Liebendörfer's) and the 2016 appendix's equations.

## Spacetime coupling

### The coupling contract

**2026-11-05.** The step-11 discussion of 2026-11-05. Decided by Erik
2026-11-05: no framework (a script owns the loop); the verbs are each
package's own, under shared names; data passes through pointwise
functions; the adapters live in the producers. Proposed 2026-11-05: the
contract uses only what both packages already depend on.

**2026-11-06.** The section was added 2026-11-06, from that discussion.
The contract of 2026-11-06 had TreeGH's adapter answer `g_ab`, alone or
with `∂_c g_ab`, at every point of any of this package's sets, ghosts
included, 4th order in the outermost ghost layer of a `G = 3` cell set, and
this package supply a covariant `T_ab`. Step 10 built this package's side
of it: `PointwiseMetric(gm, f)` bound the producer's adapter **once per
centering** (cells to `P`, faces to `B[d]`, edges to `A[j]`, vertices to
`Φ̃`; accepted for step 10 by Erik 2026-11-08), and every kernel calls
`point_metric(prov, t, x, Val(C), n, b)` with its point's staggers and
local index. The indexed calls stay: `VertexMetric`, which replaces
`PointwiseMetric`, needs the staggers and the index exactly as they are.

**2026-11-06, step 10.** *(Amended 2026-11-06, decided by Erik: the step no longer reads TreeGH.
It was "The vertex metric and the TOV star in the Cowling approximation", waiting on GH-0, GH-1
and GH-2, with a frozen `GHMetric` provider that decoded TreeGH's vertex state and interpolated it
here. The adapters live in the producers now (`CODE.md`, "The coupling contract", decided by Erik
2026-11-05), so that interpolation is TreeGH's (GH-1), and the frozen TreeGH metric is checked
against this step's run in step 11.)*

This package's verbs were moved from step 11 to step 10 on 2026-11-06, because step 10's script
calls them.

*(Withdrawn 2026-11-06:)* from step 10's changes, `src/vertex_metric.jl`, the frozen `GHMetric`
with its caching decision, the 64-, 16- and 4-point interpolations and the outermost-ghost-cell
option: all TreeGH's now, behind GH-1.

Step 10's acceptance, the contract: *(Amended 2026-11-06: the 4th-order interpolation check moved
to GH-1's upstream acceptance.)*

Step 11: *(Amended 2026-11-06: a coupled run is a script that calls both packages' verbs and
passes data through the producers' adapters, decided by Erik 2026-11-05 (`CODE.md`, "The
coupling contract"). It was a coupled driver in this package that filled TreeGH's `Tsrc`.)*

**2026-11-06.** The sharp edge on adapters was "`T_ab` must be in `Tsrc`
before any TreeGH call that reads it"; amended 2026-11-06 to "an adapter is
a snapshot of its producer's prepared state".

**2026-11-08.** What crosses, and where, was redesigned by Erik 2026-11-08
(TreeGH's PR 25 and its `CODE.md`, "The coupling contract with
TreeGRRMHD"), superseding the contract of 2026-11-06. Decided by Erik
2026-11-08: both directions cross at TreeGH's vertices, in 3+1 variables;
every conversion between centerings is this package's (from this package's
proposal). The adapters "still" live in the producers, but each answers at
the vertices only.

**2026-11-08, step 10.** *(Amended 2026-11-08: the contract redesigned by Erik makes the
interpolation this package's again, from its own vertex set filled at TreeGH's owned vertices;
round 2 of step 10. The step still reads no TreeGH.)* The withdrawn interpolations: *(Amended
2026-11-08: the interpolations and the outermost layer return here in round 2, from `Mv` at
`G = 4`; `GHMetric`'s decoding of TreeGH's private state does not.)*

Round 2 of step 10, "The vertex metric replaces `PointwiseMetric`": *(Added 2026-11-08, the
contract redesigned by Erik; round 2, proposed, for Erik.)*

Step 10's acceptance, the contract: *(Amended 2026-11-08, round 2: the check is this package's
again, and the runs agree to the interpolation's truncation error, not round-off.)*

Step 11's matter adapter, `TreeGRRMHD.ADMMatter` (proposed): amended 2026-11-08, it was a `T_ab`
adapter, `StressEnergy`.

**2026-11-08.** The same sharp edge amended for the 3+1 variables
`(ρ, S_i, S_ij)` and `Mv`, refilled by `vertex_metric!` from each new
`ADMMetric`.

### Two scripts

**2026-11-06.** The two sketches (proposed) were added 2026-11-06.

**Step 10.** The step-10 sketch was built in step 10 as
`bin/tov_cowling.jl` (`CODE.md`, "Two scripts", "As built").

**2026-11-08.** The comment on `metric_at` in step 11's sketch ("this
package's vertex set filled from it …, which every kernel interpolates")
was amended 2026-11-08, with the contract's redesign. The repeated-fill
item was amended 2026-11-08: each `metric_at` "now also" fills this
package's vertex metric set, so the same skip saves twice as much.

**2026-11-10, step 11.** The step-11 sketch was built as
`coupled/tov_coupled.jl`; its departures are in `CODE.md`, "Two scripts",
"As built". TreeGH's damping there is `ε_KO = 1/2`, `γ0 = 1/M`, `γ2 = 0`
(proposed). This is TreeGH's own recipe for its black-hole cases
(`TreeGeneralizedHarmonic/src/initialdata.jl`, GHSO2's measured
requirements), taken over for the star without a measurement of its own.

**2026-11-10, step 11: the damping.** The first studies (jobs
595057–595059: `N = 10, 12, 16`, `h = 0.6, 0.5, 0.375`, to 1000 M) ran with
`γ0 = 1/M` and all three failed near 400 M, with a `DomainError` from `sqrt`
in TreeGH's `metric_quantities` after an exponential collapse. To 80 M they
had looked converged. These were the `‖ℋ‖₂` rates with the matter, inside
`r < 6` and outside `r ≥ 10`:

| `t` (M) | inside | outside |
|---|---|---|
| 0 | 1.96, 2.00 | — |
| 20 | 2.23, 2.22 | 2.16, 2.15 |
| 40 | 2.24, 2.23 | 2.04, 2.03 |
| 60 | 2.21, 2.22 | 2.02, 2.01 |
| 80 | 2.18, 2.20 | 1.87, 1.92 |

But the norms grew at about the same rate at every resolution: inside,
1.16-fold by 80 M at `h = 0.375` and 8.6-fold by 247 M at `h = 0.6`. At
300 M they were 6.45e−3, 3.79e−3 and 1.76e−3, and the central density had
risen by 40%, 24% and 11%, after first drifting down (−5.35%, −3.70% and
−2.04% at 60 M).

The diagnosis used a script outside the package, run at `h = 0.6` unless
stated. It records, every 5 M:
- the constraints;
- the minimum lapse and the largest `|K|` at the owned vertices;
- the largest change of TreeGH's state.

It also has a mode that evolves TreeGH alone, with the initial star's
`ADMMatter` held fixed (TreeGH's limiters and step bound only).

TreeGH alone on the frozen matter:
- **`γ0 = 1/M`:** the change doubles every 25 M (an e-fold of about 36 M).
  At `h = 0.375` the rate is the same and the amplitude 2.5 times smaller,
  so the mode is seeded at second order by the truncation error and grows
  at a rate the resolution does not change. `ε_KO = 0` and a box twice as
  large (`L = 48`, eight roots) give identical interiors.
- **`γ0 = 0`:** bounded, but the constraints are noisy, `ℋ` up to 3e−4.
- **`γ0 = 1/(20M)`, `1/(10M)`:** flat; the change is 1.6–1.7e−2 and `ℋ`
  inside 3–5e−5. At `h = 0.375` and `1/(10M)`: 6.7e−3 and 1.6–2.2e−5
  (second order).
- **`γ0 = 1/(4M)`:** slow growth that saturates (1.5e−2 to 2.76e−2; at
  `h = 0.375`, 6.1e−3 to 1.1e−2).
- **`γ0 = 1/(2M)`:** grows, 2.7e−2 at 100 M and 0.43 at 500 M.
- **`γ0 = 4/M`:** `NaN` at 105 M.
- **`γ0 = 1/M`, `γ2 = −1/2`:** bounded, 3e−2, with `ℋ` 3e−4.

Coupled, to 250 M:
- **`γ0 = 1/M`:** the studies' growth repeats.
- **`γ0 = 4/M`:** the star disperses; the central density falls to 5.5e−5
  and the minimum lapse rises to 0.90.
- **`γ0 = 1/(4M)`:** stable. The central density oscillates between 1.13e−3
  and 1.21e−3, with a period near the F mode's; `ℋ` inside stays at 5–8e−5.
- **`γ0 = 1/M`, `γ2 = 1`:** crashes at 80 M.
- **`γ0 = 1/M`, `γ2 = −1/2`** (job 595410, to 390 M): stable, with `ℋ`
  inside at 6–9e−5, about twice that at `1/(10M)`.

So the cause was the damping proposed for step 11, not the coupling: it was
TreeGH's near-hole value applied everywhere. `γ0 = 1/(10M)` (TreeGH's
far-zone value for a hole), `γ2 = 0`, is proposed instead and is the
scripts' default (`problems`' keyword `γ0M = 1/10`). With it, the coupled
suite passed at one thread, at four and with bounds checks (22 tests each;
4m41.2s, 2m47.4s, 4m48.1s; jobs 595411–595413). The studies were restarted
as jobs 595407–595409; at `h = 0.6` the run is stable to 300 M, `ℋ` inside
at 3.2–5.4e−5 throughout.

`cfl_gh`'s scan (`coupled/gh_cfl.jl`, "Time integration" above) was
measured at `γ0 = 1/M` and not repeated.

**2026-11-10, step 11: the repeated fill.** The fill is keyed on its input
in the script (`FillKey`, proposed). The item had been (open):

> Whether the script skips a fill when a limiter reports that it wrote
> nothing, or `prepare!` does, is step 11's to decide.

Its cost had been estimated from TreeGH's H200 measurements: the seven
extra fills at 3–7 ns per point and step, against TreeGH's 20 ("estimated,
not measured"). The item also said one fill per distinct state, four, would
do.

Measured before the key, in job 595056 (cn091, EPYC 7532):
- **`N = 16`, one box level, 64 threads** (120 blocks, 491520 owned
  vertices):

  | Piece | Time |
  |---|---|
  | One step | 2.49 s |
  | One fill (TreeGH's `prepare!` and `Mv`'s) | 58 ms (117 ns per vertex) |
  | TreeGH's `prepare!` alone | 26 ms |
  | TreeGH's right-hand side | 9.6 ms |
  | The matter's `prepare!` | 48 ms |
  | The matter's `rhs!` | 357 ms |

  The seven extra fills are 16.2% of the step.
- **`N = 12`, one thread:** the step takes 20.6 s and a fill 0.64 s, so the
  seven extra fills are 21.8%.

Why neither of the item's alternatives:
- TreeGH's limiters report nothing.
- A `prepare!` that skips itself would be an upstream change.

The key compares the state itself instead. It includes `t`, so that a run
whose boundary data depend on time is unaffected. Without `t`, the key
would skip one more fill per step: the step limiter's and the next first
stage solve's see the same state at different `t`. So a step fills five
times, not four.

Measured with the key in job 595135 (cn104, EPYC 7543), one step without
the key against one with it, on the same node:

| Run | Every fill | Keyed | Shorter |
|---|---|---|---|
| `N = 16`, 64 threads | 2.56 s | 2.08 s | 18.8% |
| `N = 12`, one thread | 16.2 s | 13.2 s | 18.6% |

The six skipped fills (59 ms each at 64 threads) account for 0.35 s of the
0.48 s saved; the rest was not localised. In the same job the coupled
suite passed whole at one thread, at four and with bounds checks (22 tests;
3m37.5s, 2m47.2s, 3m31.1s).

### Metric providers

**Step 2.** `Flat` and `Analytic` were built in step 2 (`src/metric.jl`).
The conversion from SpacetimeMetrics' derivative-last `dmetric` in
`src/metric.jl` and nowhere else was proposed in step 2. `K_ij` was
computed there from the same `dmetric` call: SpacetimeMetrics'
`ExtrinsicCurvature` differentiated the metric a second time and allocated
432 bytes per call at Julia 1.11 and 1.13, which a device kernel cannot
(measured in step 2); the two agreed to 4.3e−16. That local computation was
the workaround of SM-1 (amended in step 2).

**2026-10-14.** SM-1 landed in SpacetimeMetrics 1.7.0;
`metric_gradient(::Analytic, …)` now calls its allocation-free
`ExtrinsicCurvature(g, dg)` on the same `dmetric` result, and the pointwise
layer is still bit-identical in a CPU kernel.

**Step 5, step 9.** Every kernel since step 5 already called
`point_metric(provider, t, x)` at its own point, so rung 3 needed no change
in the scheme, only the cases. The cost of the `Analytic` provider was
measured in step 9 (`bin/metric_cost.jl`), and the choice (pointwise, or a
per-stage cache) was proposed in step 9, for Erik.

**2026-11-03.** Resolved 2026-11-03, decided by Erik: pointwise, no cache;
the background is stationary, but the analytic cases are affordable. The
same day Erik asked for the deduplication of the vertex and edge
evaluations; it was not done, and measured why. Sharing across invocations
by storage of the metric, or of `ψ`, at every vertex and edge was excluded
by the request. Decided by Erik 2026-11-03: leave it; it folds into step
10's caching decision. Caching was step 10's, deferred by Erik 2026-11-03.

**2026-11-03, step 10's plan.** The Cowling star's provider is `Analytic(TOVMetric)`, pointwise
like every analytic provider (decided by Erik 2026-11-03).

**2026-11-06.** The producer's pointwise metric was `GHMetric`, TreeGH's
vertex-centered `(h_ab, Π_ab)` decoded and interpolated here, frozen for
the Cowling runs and evolved for the coupled ones, one code path for both.
The Cowling star runs on `Analytic(TOVMetric)` instead, decided by Erik
2026-11-06, and step 11 checks the frozen TreeGH metric against that run.
From 2026-11-06 caching was the producer's decision, and the deduplication
folded into it.

**Step 10.** `Analytic(TOVMetric)` was built in step 10, and its per-call
cost was measured in step 10. The list of providers then said: "A
producer's pointwise metric, in the coupling contract: TreeGH's (GH-1,
step 11), and a sampled SpacetimeMetrics metric in the same contract, which
tests this package's side of it (step 10)."

**2026-11-08.** The contract redesigned: the producer's metric is
`VertexMetric` now (proposed). It replaces step 10's `PointwiseMetric`, and
it is close to the `GHMetric` of before 2026-11-06, with TreeGH's private
`(h_ab, Π_ab)` replaced by the 3+1 variables, decoded on TreeGH's side.
Caching is this package's decision again (amended 2026-11-08).

### Metric at cells, faces and edges

**Step 2.** That the derivatives and `K_ij` are not stored but evaluated
where the sources are was proposed in step 2.

**Step 9.** The outermost ghost layer was open since step 9.

**2026-11-06.** From 2026-11-06 it was TreeGH's, behind a `g_ab` adapter
answering at every centering.

**Step 10.** Before 2026-11-06 the metric at cells, faces and edges was
this package's, in step 10.

**2026-11-08.** This package's again since 2026-11-08, decided by Erik in
the contract's redesign. `N ≥ 10` for every coupled run (TreeAMR's vertex
invariant `N ≥ 2G + 2` at `G = 4`) was found by TreeGH 2026-11-08. The
ghosts' PointValue width 6 was to be "measured in the step that builds
it". The fallback to multilinear weights was proposed by this package,
recorded by TreeGH 2026-11-08, with "a tally in `X`" counting it. Amended
2026-11-08: the outermost ghost layer is settled by `Mv`'s `G = 4`; GH-5
stays withdrawn. The design then had this open item:

**The derivative layout** (open). `MetricGradient` holds `∂_j g_ab` and
`K_ij`, with `d_lapse` and `d_shift` derived from them. The vertex metric
gives `∂α`, `∂β`, `∂γ` directly, so either `MetricGradient` gains them
natively (and `Analytic` converts `dmetric` to them) or `src/metric.jl`
assembles `∂_j g_ab` by the product rule, a second conversion beside
`spatial_gradient`, round-tripped by `d_lapse` and `d_shift`. Decided by
the step that builds it, bit for bit against the step-10 runs where the
kernels have not changed.

**2026-11-08, step 10, round 2.** Step 10, round 2 built `Mv`
(`src/vertex_metric.jl`) and decided the derivative layout: `MetricGradient`
unchanged, `gradient_from_adm` by the product rule. The fallback is counted
by `metric_fallbacks`, not by a tally in `X`. `PointwiseMetric` is gone; the
indexed calls stay.

**2026-11-08, step 10, round 2.** *(Built 2026-11-08, `src/vertex_metric.jl`,
`test/vertex_metric_tests.jl`; `CODE.md`, "Metric at cells, faces and edges", "As built in step
10, round 2".)* Departures from step 10's plan for round 2: `Mv` lives in its own
`VertexMetricSet(T, forest; boundary)`, not in `MHDFields`, so `MHDProblem` is unchanged;
`vertex_metric!(vm, adm, t)` takes the fill's time; the fallbacks are counted by
`metric_fallbacks`, a diagnostic pass, not in `X`; the derivative layout is the product rule
(`gradient_from_adm`), `MetricGradient` unchanged; the sampled adapter is `SampledADM` in `src/`,
since the study uses it too; `regrid_pairs` is `public`. `bin/tov_study.jl metric=vertex
state=…` and `bin/tov_compare.jl` make the 200 M comparison.

### Matter to the vertices

**2026-11-05.** The estimate of the stored form's reads (about 80 values
per vertex) against the per-call form's (about 5000 reads) was made
2026-11-05, for `T_ab`.

**2026-11-06.** The average was written into `Tsrc`, a vertex set TreeGH
read. The alternative of 2026-11-06 averaged eight cells' `T_ab`, each
assembled with that cell's interpolated lapse and shift.

**2026-11-08.** Amended 2026-11-08, the contract redesigned: the section
was "Stress-energy to the vertices", the covariant `T_ab` averaged; now
`(ρ, S_i, S_ij)` are averaged and TreeGH assembles `T_ab` with the vertex's
own `α` and `β`.

**2026-11-10, step 11.** `ADMMatter` computes per call (proposed). Job
595056 measured it against a stored form: the same numbers bit for bit,
and less than 1% of a step apart (`CODE.md`, "Matter to the vertices", has
the times).

The 2026-11-05 estimate assumed that a call interpolates each cell's metric
again from `Mv`, about 5000 reads. In fact `P` holds the cell's metric
after `prepare!`, so a call reads 8 × 30 values.

The `Tsrc` row of "Field sets" went with the decision. It had read:
"`(ρ, S_i, S_ij)` at cells, only if this package's matter adapter stores
it (step 11, (open))".

**2026-11-11, step 11.** The transfer order is second order, the mean of
the `2^D` cells (proposed). It had been (open), with "a 4th-order option
kept". `PLAN.md` asked for it to be decided from the long studies'
constraints and modes. These converge at about 2 and put F within 1%, and
their misses point elsewhere (`CODE.md`, "Validation ladder" 5). The
4th-order option was never built, so this is not a measured comparison.

**2026-11-12, step 11.** Erik passed on two comments from colleagues about
H1 and H2: the modes may need a higher resolution, and `T_ab` must reach the
spacetime code at 4th order. The second was right about the constraints:
the mean had been the largest error in the matter TreeGH sees. Erik agreed
to build the 4th order and to run `h = 0.25`. The stored form
(`ADMMatter(p, M; order)`, `adm_matter_set`) was built for it, since 64
cells per call would cost eight times the mean's work. The 4th order is
proposed as the transfer. Measured:

- **On the static star, at `h = 2, 1, 0.5`** (`test/adm_matter_tests.jl`,
  `r ≤ 4`, relative to `e_c` and `p_c`):

  | | `ρ` | `S_ij` |
  |---|---|---|
  | mean | 1.68e−1, 4.74e−2, 1.23e−2 (rates 1.82, 1.95) | 2.95e−1, 8.85e−2, 2.33e−2 |
  | 4th order | 5.19e−2, 4.72e−3, 3.27e−4 (rates 3.46, 3.85) | 1.25e−1, 1.05e−2, 1.95e−4 |

- **`ℋ` inside the star (`r < 6`) at `t = 0`**, in the coupled script on
  the study's mesh (`L = 24`, four roots, one box level):

  | `h` | mean | 4th order |
  |---|---|---|
  | 0.6 | 3.54e−4 | 3.45e−6 |
  | 0.5 | 2.47e−4 | 1.69e−6 |
  | 0.375 | 1.39e−4 | 5.38e−7 |
  | 0.3 | 8.91e−5 | 2.21e−7 |

  The rates are 1.96–2.00 and 3.93–3.98. Outside (`r ≥ 10`), both are the
  same, at TreeGH's truncation error. In a 4 M smoke run at `h = 0.6`,
  `ℋ` inside after 1 M was 6.4e−5 with the 4th order and 3.5e−4 with the
  mean.

- **The modes** (`bin/tov_overtones.jl`, orders 6, 8, 10, the
  ranges over the orders). At `h = 0.5` the 4th-order pair (jobs 596595,
  596596) ran to 300 M in 1 h 41 min. The mean's pair is 596448 against
  the unperturbed 595408, cut to the same window. The `h = 0.375` pairs
  are at 155 M, and below them the same pairs to 300 M (the 4th order's
  jobs 596597, 596598, 3 h 56 min):

  | `h`, window | transfer | H1 kHz, `τ` | H2 kHz, `τ` |
  |---|---|---|---|
  | 0.5, 3–300 M | mean | 3.887, 3.898, 3.918; 87–106 M | 5.763, 5.786, 6.084; 43–59 M |
  | 0.5, 3–300 M | 4th order | 3.949, 3.974, 4.000; 75–87 M | 6.062, 6.214 (order 8: 5.512 and 6.992); 45–47 M |
  | 0.375, 3–155 M | mean | 3.915, 3.970 (order 6: 4.036, residual 35%) | 5.743, 6.010 (order 6: 6.799) |
  | 0.375, 3–155 M | 4th order | 3.994, 3.994, 4.012; 168–370 M | 5.890, 5.970 (order 6: 6.400) |
  | 0.375, 3–300 M | mean | 3.950, 3.936, 3.902; 133–173 M | 5.916, 5.807, 6.033; 78–88 M |
  | 0.375, 3–300 M | 4th order | 4.018, 4.003, 3.942; 119–145 M | 5.953, 5.854, 6.067; 59–78 M |

  Against Font et al.'s 3.955 and 5.916 kHz. Over 3–155 M at `h = 0.5`,
  both transfers' fits spread by 0.2–0.35 kHz in H1, so that window is
  too short at that resolution. F's amplitude in the difference is
  about 10⁻³, a tenth of H1's, and its fits (1.2–1.5 kHz) measure nothing.
  To 300 M at `h = 0.375`, the two transfers differ by less than the
  spread over the model orders, and both are within 3% in H1 and H2.
  The 4th order's best fit (order 10) leaves 3.6% of the signal against
  the mean's 6.8%.

  **2026-11-13.** The `h = 0.25` pairs finished at 300 M (jobs 596586,
  596587 with the mean in 15 h 20 min; 596599, 596600 with the 4th order
  in 15 h 44 min), and the mean's `h = 0.6, 0.5, 0.375` runs at 1000 M
  (596447–596449; 596449 in 12 h 26 min). The fits over 3–300 M at
  `h = 0.25`, orders 6, 8, 10:

  | transfer | H1 kHz; `τ` | H2 kHz; `τ` | residual |
  |---|---|---|---|
  | mean | 3.960, 3.956, 3.957; 435–441 M | 5.939, 5.923, 5.927; 138 M | 12.4%, 9.4%, 9.3% |
  | 4th order | 3.989, 3.987, 3.989; 384–389 M | 5.952, 5.943, 5.951; 134–135 M | 10.2%, 7.5%, 7.0% |

  and over 3–1000 M with the mean: `h = 0.6` H1 3.799, 3.816, 3.829 and
  H2 6.385, 6.340, 6.124; `h = 0.5` H1 3.901, 3.890, 3.961 and H2 6.062,
  5.652, 5.813; `h = 0.375` H1 3.950, 3.938, 3.921 and H2 5.899, 5.762,
  6.029. So the step-11 miss in H1 and H2 (+8.38%, −10.56% from the
  unperturbed runs, whose windows held spacetime lines) was the
  measurement's, not the scheme's: excited along their eigenfunctions,
  they reach Font et al.'s Table II to 0.1–0.4% with the mean. The 4th
  order sits above it by 0.8% in H1 and 0.5% in H2. It was expected to
  agree better, and it did not; a single resolution with each cannot
  say why.

**2026-11-13.** Erik made the fourth order the coupled script's default
(`problems`, `main` and `study` in `coupled/`, `order = 4`), on the
constraints. Until then the default had been the mean, and every coupled
study before jobs 596595–596600 ran with it. The coupled suite's
second-order constraint test now names `order = 2`, and the other coupled
tests run at the new default, so `regrid_all`'s rebuild of the stored set
is now under test.

**2026-11-13.** Erik accepted three of step 11's proposals: TreeGH's CFL
factor `cfl_gh = 1/2` under SSP3(4,3,3), TreeGH's damping `γ0 = 1/(10M)`
on the star, and the key that skips TreeGH's repeated fill (`FillKey`, five
fills per step instead of eleven). He asked for the two misses, the
constraints' rate outside the star and the rest mass over 1000 M, to be
remeasured with the fourth-order transfer: jobs 597892–597894, `h = 0.6,
0.5, 0.375` to 1000 M, the last two resumed from the 300 M checkpoints of
596596 and 596598.

**2026-11-13.** Erik accepted the other two: `ADMMatter(p)` computed per
call, kept beside the stored form, which the fourth order needs and which
the coupled script now uses by default; and the fourth order's fallback to
the mean where it would undershoot the eight nearest cells' `𝓔` or a
diagonal `S_ii`. A smooth blend (WENO-like) was considered and not built,
with no measured need. The fallback does not catch overshoots just inside
the surface, which leave the values positive.

**2026-11-13.** Jobs 597892–597894 reran the 1000 M studies with the
fourth-order transfer. Outside the star the miss closed; the rest-mass
budget halved but is still a miss. `CODE.md`, "Validation ladder" 5, now
carries these runs. Here are the mean's numbers from the earlier runs
(595407–595409) that `CODE.md` showed until then. They are window-averaged
rates between `h = 0.6, 0.5` and `h = 0.5, 0.375`:

| `t` (M) | `ℋ` inside | `ℳ` inside | `ℋ` outside | `ℳ` outside |
|---|---|---|---|---|
| 0 | 1.96, 2.00 | — | 4.31, 4.10 | — |
| 20–30 | 1.95, 1.96 | 2.09, 2.07 | 1.88, 1.88 | 1.86, 1.84 |
| 95–105 | 2.12, 2.23 | 2.19, 2.32 | 1.87, 1.90 | 1.88, 1.92 |
| 240–260 | 2.02, 2.15 | 2.11, 2.29 | 1.79, 1.85 | 1.87, 1.91 |
| 490–510 | 1.83, 1.99 | 1.99, 2.21 | 1.70, 1.79 | 1.77, 1.87 |
| 740–760 | 2.02, 2.22 | 1.85, 2.14 | 1.65, 1.87 | 1.68, 1.81 |
| 900–1000 | 1.78, 2.01 | 1.78, 2.11 | 1.63, 1.74 | 1.62, 1.74 |

- **`ℋ` at `h = 0.375`:**
  - inside it fell from 1.4e−4 at `t = 0` to 1.9e−5 by 25 M and stayed at
    1.4–1.6e−5;
  - outside it grew again after 500 M, from 1.1e−6 to 1.4e−6.
- **With the fourth order:**
  - outside, the norm is 0.9–1.2e−7 from 250 M on, and the finer pair's
    rate is 1.88 or better throughout;
  - inside, `ℋ` at 1000 M is 9.6e−6 against 1.5e−5, while `ℳ` is 1.05e−5
    against 8.5e−6.
- **The central density**, relative to `t = 0`, with the mean:
  - over 50–70 M: −9.55%, −6.72%, −3.79% (rates 1.93, 1.99);
  - over 900–1000 M: −14.49%, −9.19%, −4.41% (rates 2.50, 2.55);
  - after 200 M, a drift of 8.3e−5, 4.9e−5 and 2.0e−5 per M.

  With the fourth order, the start's drop is four times smaller, −0.95%
  over 50–70 M at `h = 0.375`, and converges at about 3. The later drift is
  about the same, 2.4e−5 per M.
- **The rest mass** over 1000 M, its change net of the reset: 1.0e−9,
  6.1e−10, 2.6e−10 with the mean, and 5.3e−10, 3.2e−10, 1.3e−10 with the
  fourth order. Both converge at about 3 (2.8, 3.0 and 2.8, 3.1).
- **What it costs:** the `h = 0.375` run took 32,256 s from 300 M to
  1000 M, about 78 M per hour.

The first fallback rule considered was to fall back wherever the
interpolation left the eight nearest cells' range. It would have fired at
the star's centre too, where the true value lies above every cell's, so the
rule only guards against undershoots.

### Gauge for the TOV milestones

**2026-11-06, step 10.** `TOVMetric` as this package's provider for the
Cowling star, `Analytic(TOVMetric)`, with no TreeGH: step 10, decided by
Erik 2026-11-06. `src/tov.jl` and `src/cases/tov.jl` were built in step 10
(`CODE.md`, "Gauge for the TOV milestones", "As built", proposed).

## The right-hand side

**Step 5.** As first built (`src/evolution.jl`, `mhd_rhs!`), the kernels were
written for `D = 1, 2, 3` and step 5 validated `D = 1`. Steps 2 and 3 of the
order were one kernel over the stored cells (`primitive_kernel!`): the
provider's metric at the cell, `B` from the faces, `E = 𝔈/√γ`, the recovery
from `state_guesses` (see "Thermodynamics"), all thirty slots of `P`. `q` was
a second kernel over the owned cells, by centered differences of the
ghost-filled `𝔈` (proposed in step 5). The second-order averages of the
potentials' right-hand side were proposed in step 5.

Cost (measured in step 5, Julia 1.13, Apple M3 Pro, one thread, the
Alfvén wave on 400 cells in 40 blocks): 0.77 ms for a right-hand side, of
which the recovery over the 640 stored cells is 0.55 ms; 0.39 ms for an
implicit stage (`IdealConductor`) and 0.34 ms for a reset, which also
recovers every cell. A step of SSP3(4,3,3) — 3 right-hand sides, 4
stages, 4 resets — is 5.2 ms, a quarter of it the resets.

In 2D and 3D, a run of either wave that is translation-invariant in `y`
(and `z`) agreed with the 1D run to 2.7e−15 after seven steps, in a check
made while writing the kernels and not in the suite — compiling the 2D and
3D paths costs about 30 s, and their validation, bit for bit, was step 7's.

**2026-10-15, step 8.** The order of the right-hand side (proposed in the
design) was amended in step 8, when AMR-10 let the matter's ghost fill take
the primitives, decided by Erik 2026-10-15. Until step 8 the exchange was in
conserved variables, as TreeHydro decided, and `con2prim` ran over every
stored cell. Step 8 made step 3 three passes (`primitive_kernel!` over the
owned cells, the fill of `W`, `ghost_kernel!` over the ghosts); that owned
cells take `P` through `P_from_W` too was proposed in step 8.

**Step 7.** The whole difference between the 2D/3D runs and the 1D run was
the initial data's Gauss weights (see the driver in "The partition"); with
the average in difference form the 2D and 3D runs are the 1D run bit for
bit, under every reconstruction, and nothing in the right-hand side changed
(measured in step 7, "Validation ladder" 2a).

**Step 8.** The sharp edge "The RHS never mutates `u`" said that the stage
limiter writes only atmosphere cells; amended in step 8: also the
potentials' owned low walls at the low domain faces, which the reset copies
into `u` (`walls_to_state!`).

**2026-10-23.** Until 2026-10-23 `ghost_kernel!` also wrote the conserved
ghost by `prim2con`, which nothing read; the conserved ghosts are no longer
written (amended 2026-10-23, decided by Erik).

**2026-10-24.** That the right-hand side is pure in `(u, t)` outside a step,
and inside a step of `evolve!` recovers through the step cache so that a step
is pure in `uⁿ`, was amended 2026-10-24, decided by Erik 2026-10-23. The
implicit stage's seeding from the step cache was added the same day
(amended 2026-10-24).

**2026-11-06.** Step 5 of the order used to be "`T_ab` at cells, averaged to
vertices into `Tsrc`, and TreeGH's right-hand side, if evolved" (amended
2026-11-06: nothing of TreeGH's; in a coupled run the script calls TreeGH's
right-hand side, reading through this package's adapter).

**2026-11-08.** Until 2026-11-08 TreeGH's right-hand side read `T_ab`
through this package's adapter; since the redesigned coupling contract it
reads `(ρ, S_i, S_ij)`.

## Conservation at coarse-fine faces

**Step 8.** First measured in step 8 (`test/refinement_tests.jl`; MC, HLLE,
SSP3(4,3,3), static two-level meshes and adaptive ones), before the
potentials' conservative transfer and the matter's ghost fill in
primitives:
- The totals: the Alfvén wave of rung 1a on 64 cells with the middle half
  refined, a quarter period, drifted 0.008 ulp of a total's scale a step
  with the flux fixup and 1.5·10¹⁰ without; along the diagonal on 2 × 2
  roots of 8² with one refined, 0.12 and 3.3·10¹¹. Balsara 1 on its box made
  periodic, tracked by two levels more through ten regrids, 0.017 and
  1.4·10⁷; the rotor, adaptive, 0.036 through two regrids.
- The magnetic flux, as a rate: to 1.7e−18 of a largest rate of 5.2e−3 (2D,
  Orszag–Tang's initial data, 16 faces) and 8.7e−19 of 7.8e−3 (3D, the
  spherical blast in its closed box, 192 faces) with the correction, and
  0.025 of 0.029 and 0.0037 of 0.0078 without it. Stating PLAN.md's step-8
  claim as the rate was proposed in step 8.

The current numbers were re-measured at the end of step 8, with the
potentials' conservative transfer and the matter's ghost fill in
primitives. "Which block's EMF" (accepted, not corrected) was proposed in
step 8.

The magnetic flux as a state was not to rounding under the PointValue
operators step 8 began with; the conservative transfer was requested as
**AMR-9**, which landed in TreeAMR 0.2.2. The state's measurement with it
was made in step 8, and its negative control (the PointValue family) was
proposed in step 8. "Not at an outer face" was measured in step 8 and
proposed there as accepted and recorded; **AMR-11** was added to `PLAN.md`
in step 8.

## Every state is unified

**2026-12-01. Every stored state is unified, by construction** (Erik's decision,
for TreeAMR and every application of it, TreeAMR's `docs/src/unified.md`; it
replaced TreeAMR's of 2026-11-27, "TreeAMR does not unify a state for you … one
`unify!` per read is the cheapest"). Until then `l1_errors` unified a copy of
`u` before its norm, and every other reader of `u` — the outputs, the
checkpoints, the coupled script — read the copies
as the integrator left them. The matter's cells have no shared point, and
`A_j`'s copies on a coarse-fine face stayed close through the EMFs' `unify!`, so
the drift was `Φ̃`'s: 0.59 of its scale in ten steps of the gauge pulse with half
its box refined. And the potentials' prescribed walls followed the scheme's own
`du`, leaving the hook by the truncation error: 2.2e−5 of `A_z`'s scale in
twenty steps of the current sheet on `[−0.3, 0.3]`.

Now `rhs!` writes the walls' `du` as the hook's rate and ends with
`unify!(du)`; the initial data, the interior's paste and a restart unify after
they write; a regrid gathers through a fill with the hooks (`gather_state!`,
also in `coupled/tov_coupled.jl`'s regrid, with TreeGH's `settle!` for its
segment); `l1_errors` no longer unifies. TreeAMR 0.3.3 is the floor, for
`isunified` and `unified_deviation`, which `test/unified_tests.jl` and the MPI
workload use; beside it the package resolved only once TreeIOHDF5 0.2.2, the
first to admit 0.3.3, was registered the same day. The relative hook's rate was a choice among three, put to Erik:
`du(x_r)` alone, exact wherever the case's difference `f(x_w) − f(x_r)` does
not move (every case but the current sheet); `du(x_r)` plus that difference's
`∂ₜ` by a centred difference in `t`, exact to the integrator's error
everywhere at the cost of rounding's `ε/δ` where the difference is constant;
or zero, exact only for the absolute hook. **Erik chose the centred difference.**
Bits changed where copies had drifted (the potentials on coarse-fine faces and
at the walls), and with them any number read from `u` directly there; numbers
from the filled working arrays changed at rounding. See `CODE.md`, "Every
state is unified".

Two assertions changed with it. The regrid's comparison with step 8's first
arrangement (`refinement_tests.jl`) gathered that arrangement's state with a
plain `gather!`, which now leaves 18 points of `A_z` 2.4e−7 off (of 1.1e−2):
the coarse copies and the refined root's wall row as the transfer made them.
The reference is gathered through `gather_state!` too, and the two agree bit
for bit as before. The interior's count of points outside equal to the
solution (`curved_tests.jl`, 2103 of 56808 under TreeAMR 0.3.0, held to 2200)
rose to 4894 of 61808: every one a potential's prescribed wall, whose rate is
the absolute hook's, zero for the stationary Bondi flow. The count is now
split at the walls: none of the 56914 points off them equals the solution
(held to 100), and all 4894 on them do.

## Boundaries

**2026-10-14.** Outflow conditions were waiting for AMR-6; TreeAMR 0.2.1 has
outflow faces (amended 2026-10-14).

**Step 5.** `MHDProblem`'s `boundary` (`nothing` or one hook per evolved
set), AMR-2 having landed. Step 5's waves were periodic; step 6's shock
tubes were the first to pass hooks.

**Step 6.** `DirichletBoundary` and `case_boundary` in `src/driver.jl`
(proposed in step 6). The uniform flow at `vˣ = 0.999` that lost a fifth of
its density in the last cell under a Dirichlet `A` was measured in step 6.
The potentials' hook, Dirichlet in the field, first read the interior in
TreeAMR's region form, CPU-only, and was requested as AMR-7 in `PLAN.md`.

**Step 6.** The sharp edge on the two abscissae, and with it the
potentials' Dirichlet data in the field, was added in step 6.

**2026-10-15, step 8.** *(Amended in step 8; decided by Erik 2026-10-15,
"option 1":)* both walls are prescribed. Both the low wall and the points
beyond an outer face were this package's kernels until TreeAMR 0.2.2
(`low_walls!`, `outer_points!`, and on a multilevel mesh a second, hookless
fill and `outer_points!` again). That one fill applies the complete
condition was decided by Erik 2026-10-15: "an outer boundary condition needs
to be applied always".

*Measured in step 8* (with this package's kernels): the explosion in a box
its precursors reach — `[−2, 2]²` at 32², minmod, `t = 1/4` — was 7.1e−6
(`x → −x`) and 6.7e−5 (`y → −y`, fields reversed) of a variable's scale from
its mirror image before, and the spherical blast in the closed 16³ box
1.3e−2 and 1.0e−1; with both fixes both are their own mirror images bit for
bit. The 3D smoke test moved to the closed box. The 2D explosion at 64² on
`[−6, 6]²` and the rotor, symmetric to 2.5e−17 and 2.6e−27 in step 7, became
exactly symmetric too. Every other number the suite prints moved in its last
digits at most — the shock tubes' L1 errors and boundary budgets, the
uniform flows through the faces (1.33e−12 → 1.24e−12 of a variable's scale
at most), the current sheet's rates — since their faces see nothing but
precursors before `t_end`; the one exception is the current sheet run on to
`t = 9`, whose field has diffused to the faces by then: its L1 distance to
the erf profile went from 9.30e−4 to 9.56e−4 of `B₀`, the low face's `𝔅`
now the profile's as the high one's was.

"The low walls in the state" was proposed in step 8, at the reviewer's
request. That a refined closed box need not be mirror-symmetric before the
stars was proposed in step 8.

**2026-10-15, step 8.** The outer boundary condition is applied in full
after every fill (decided by Erik 2026-10-15). The sharp edge was amended in
step 8 twice: first this package's `outer_points!` and a second fill, then
TreeAMR's — since TreeAMR 0.2.2 one TreeAMR fill does it, the potentials'
relative hook (AMR-7) and symmetric walls (AMR-8).

**Step 7.** *(Measured in step 7:)* the potentials' hooks were not
mirror-symmetric. The box's low boundary vertex is a block's first owned
point and was evolved, while its high boundary vertex is the last block's
shared plane, which no block owns and the hook fills from the vertex before
it — so `𝔅` on the high boundary face was the case's, and on the low one the
evolution's. As long as nothing but the light-cone fluxes' exponentially
small precursors reaches the faces the difference is that small: a 2D
explosion 30 cells from its faces kept its mirror symmetries to 2.5e−17, but
a spherical blast in a 16³ box, whose precursors reach the faces within a
step, came out 1.3e−4 asymmetric there after three steps, and the 3D smoke
test ran periodic. Whichever later rung needed a symmetric closed box would
have to fill the high boundary vertex from the evolved side, or evolve it.

**Step 8, TreeAMR 0.2.2.** *(Amended in step 8:)* since TreeAMR 0.2.2 the
potentials' hook is TreeAMR's relative hook (AMR-7), a kernel; the CPU-only
restriction came from the region form alone and is gone. The low walls and
the outer points are TreeAMR's (`walls = :symmetric`, AMR-8, and the relative
hook, AMR-7). A regrid through `regrid_state!` transfers bit for bit what
step 8's first arrangement (a complete fill of this package's, then
`regrid!` with no hook for the potentials) transferred. The hook evaluates
`f(x_g) + (u(x_r) − f(x_r))` where `outer_points!` evaluated `u(x_r) + (f(x_g)
− f(x_r))`, so the potentials' outer points moved by rounding: every number
the suite prints for a non-periodic case moved in its last digits at most
(see "Validation ladder"). *(Measured in step 8, with TreeAMR 0.2.2's
symmetric walls and relative hook:)* both closed boxes are still their own
mirror images bit for bit, and nothing printed by a uniform-mesh case moved —
the uniform flows, the shock tubes' budgets, the current sheet (9.56e−4) and
the atmosphere tubes to every digit.

**2026-11-03, step 9.** "The potentials' boundary must pin the gauge or keep
a gradient a gradient" is a design rule from step 9's round 2; decided by
Erik 2026-11-03: option 1 for static potentials (`MHDCase(…;
static_potential = true)`, decided by Erik 2026-11-03).

**2026-11-03, step 9.** *(Added in step 9, decided by Erik 2026-11-03:)* step 10's plan decides
the potentials' outer boundary.

**2026-11-26, TreeAMR 0.3 (closed blocks, its M22; the review's port in
its step 10).** A block owns both face planes of a vertex-like dimension,
so the potentials' low *and* high walls are own points; the `walls`
keyword and AMR-8's symmetric walls are gone. The potentials' hooks are
built with `wall = :prescribed`, which writes both walls at every fill;
`low_walls`, `on_low_wall`, the zeroed wall `du` and `walls_to_state!`
(with the reset's fill of `Φ̃` that fed it) are removed, as TreeAMR's
migration note says. The state's wall entries are now evolved and never
read: one step from a state whose 408 (434 refined) wall entries are
perturbed by 1 gives the same state off the walls bit for bit. Measured
against TreeAMR 0.2.12 → 0.3: the closed 3D blast box's coarse-fine faces
on an outer face miss their fine faces' flux by 7.5e−6 → 1.4e−16 (AMR-11
resolved); the closed box with its middle refined is mirror-symmetric to
1.1e−2 → 7.2e−15 in `U` and 1.3e−2 → 7.0e−15 in `A_z` (TreeAMR's open
item closed); the uniform closed boxes stay bit for bit. Positions are
formed by TreeAMR's `nodeposition` (`block_corners`), the fluxes and EMFs
unified by `unify!` (`InterfaceSchedule` and `restrict_interfaces!` are
gone), and `l1_errors` unifies the state first. The gauge-offset test now
offsets every own edge, the closed box: offsetting `1:N` left the copies
on the high face planes, which may be the primaries, without the offset,
and the fill unified a non-gradient into `A` (0.31 of `max |𝔅|`).

## The interior

**2026-11-02, step 9.** The rules for resets inside the hole (not counted
deep inside, counted in radial layers, no special cases) were decided by
Erik 2026-11-02, with a fourth: "The paste stays as built (both limiters,
`r_in = M`) for now; its form is not decided." *Note (round 2):* recorded
that the first table was measured under the relative potential hook, whose
boundary mode dominated the outside error (the note, with its numbers, is in `CODE.md`,
"The interior"), and announced that round 3 measures the interior again.

**Step 9.** The interior was added in step 9, proposed in step 9 throughout,
the form a decision for Erik. PLAN.md's step 9 asked for TreeGH's answer.
The first measurement (`bin/curved_stationarity.jl`, jobs 588101–588103) was
made under the relative potential hook.

**2026-11-03, step 9, round 3.** "No interior, the ordinary reset inside"
(option 3) was measured in step 9, round 3, for Erik's open decision on the
interior. Round 1's `−4.0·10⁻³` beyond `r = M`, without the interior, is the
net charge of the singularity's neighbourhood that this measurement shows.
Decided by Erik 2026-11-03: the hard paste, both limiters, `r_in = M`, for
the analytic rung-3 cases (proposed in step 9; round 3's measurement).

## Refinement

**2026-10-14.** *A design point for steps 8 and 10* (recorded 2026-10-14;
nothing was redesigned yet): the paragraph on TreeAMR's bounded
prolongation (AMR-4) and the split it expects, now in `CODE.md`,
"Refinement", ended: "Steps 8 and 10 must decide whether to follow that split — which set the ghost fill
acts on, how `P` is refilled after a fill, and what the reset limiter does to
a prolongated conserved state — and record it here." Step 8 followed it.

**Step 5.** `A` and `Φ̃` PointValue width 4, prolongation and restriction,
was step 5's proposal; step 8 measured it.

**2026-10-15, step 8.** *(Amended in step 8, decided by Erik 2026-10-15:
"choose the same ξ on all meshes":)* `ξ = 16/L` on every mesh. The complete
outer boundary condition before `regrid!` (and no hook for a potential in
`regrid!`) was amended in step 8, decided by Erik 2026-10-15. The matter's
ghost fill in primitives was decided by Erik 2026-10-15.

*As built in step 8, when AMR-10 landed* *(superseded 2026-10-23 by the
parent-centred fill; the measurements stand as measured)*
(`primitives_from_sets!`, `P_from_W`, `ghost_kernel!` in `src/evolution.jl`):
the set `W` (proposed in step 8, with Erik's list of variables) and the
recovery on the owned cells only, as now, but at every ghost cell also the
conserved ghost from `prim2con`, and `W` filled with PointValue operators:
- **The width** *(proposed in step 8, by the measurements below)*: **2**,
  with `bounded = true` (which width 2 does not need: it is the multilinear
  interpolation, accepted with the flag so that a width can be tried
  without touching it). Width 2 interpolates every variable with the same
  convex weights, so a ghost is a mixture of the states that bracket it. At
  widths 4 and 6 the bound clamps each variable on its own, which keeps
  every primitive in range but not the *state* consistent: where the
  atmosphere tube's front starts on a coarse-fine face, a coarse ghost
  restricted from a dense cell (`ρ = 0.088`, `s = 23.7`) and a heated
  atmosphere cell (`ρ = 10⁻⁸`, `s = 31.4`) took a density of 0.028 and the
  bracket's highest entropy, a pressure of 5.1 between neighbours at 0.2
  and 10⁻¹⁰; the reset then injected 5.4e−4 of energy (width 6: 1.8e−3),
  and the magnetized tube blew up at width 4. A per-variable bound does
  not make a thermodynamically admissible state out of a mixture; only
  common weights do. That costs the smooth interface order a little in L∞
  in 2D (below).

Measured on the atmosphere tube (a gas at `ρ = p = 1` into a `10⁻⁸`
atmosphere, 200 cells, `[0, 0.2)` refined, which the front crosses; over the
run: the interior ghosts the policy would repair for anything but the
atmosphere — with conserved ghosts the recovery of the ghost's conserved
state, with primitive ghosts `check_prim_state` of the ghost's primitives —
and the rest mass and energy the reset injected; `bin/ghost_fill.jl`, the
conserved rows from the tree before this change, `git archive 7605986`):

| | hydrodynamic: repaired ghosts; injected `D`, `τ` | magnetized (`Bʸ = 10⁻³`, cut off at `μ_max = 10`) |
|---|---|---|
| uniform (conserved fill) | 0; −8.4e−12, −2.2e−10 | 8; 2.5e−8, 6.9e−8 |
| uniform (primitive fill) | 0; −8.4e−12, −2.2e−10 | 0; 5.0e−8, 1.7e−6 |
| conserved, unbounded | 9 (non-finite: `D < 0`); 2.0e−9, 1.5e−8 | 120 (non-finite); 4.2e−8, 8.6e−7 |
| conserved, bounded (step 8's first) | 0; −1.5e−11, −2.5e−10 | 33 (`W` capped, entropy window); 3.5e−8, −6.1e−8 |
| primitives, width 2 (**chosen**) | 0; 5.6e−9, 2.4e−9 | 0; 5.4e−8, 1.3e−6 |
| primitives, width 4 | 0; −6.5e−12, **5.4e−4** | 0; **2.5e3, 5.3e12** |
| primitives, width 6 | 0; 1.9e−12, **1.8e−3** | 0; 4.6e−8, 1.2e−6 |
| primitives, width 4 unbounded | 71 below `ρ_atm`; −2.4e−6, non-finite | 17 (+ 72 below `ρ_atm`); non-finite |

The magnetized injections are not comparable between rows below 10⁻⁶: the
magnetized tube is chaotic at that level — perturbing its initial state by
10⁻¹⁵ moves the uniform run's injected energy between 3.9e−8 and 2.1e−6
(measured in step 8, on the tree before and after the change alike) — and
the primitive fill's owned `P` differs from the recovery's by rounding,
which moved the uniform row. The hydrodynamic tube is not chaotic: its
uniform row is the same to every digit in both fills.

What the measurements say *(proposed in step 8, for Erik; resolved
2026-10-23, decided by Erik: the parent-centred primitive fill, the only one
since)*: the primitive fill keeps every ghost admissible — no ghost the
policy would repair, none below the atmosphere, magnetized as well (the
AMR-10 downstream check, against 33 repaired recoveries with conserved
ghosts) — but on the hydrodynamic tube it injects 5.6e−9 of rest mass where
the bounded conserved fill injected 1.5e−11 and the uniform mesh 8.4e−12:
mixing primitives (a coarse ghost restricted from a dense and an atmosphere
cell) makes more internal energy than mixing the conserved state, which is
the energy-conserving mixture. Not an error — the reset's injection is a
correction the scheme accounts — but larger than step 8's first fill, and
an argument for prolongating the pressure instead of the entropy, which
needs the entropy from `(ρ, p)` (EOS-3), or for keeping width 2. The fill
ran as Erik decided, at width 2, until that was settled. *(Settled
2026-10-23 by Erik: the parent-centred fill.)*

Smooth data across coarse-fine faces with the width-2 primitive fill (the
Alfvén wave of "The operators", potentials at width 4,
`bin/interface_order.jl ghost=w`), `S_y` / `S_x` L1 / L∞ rates:

| matter's ghost fill | 1D, one period | 2D diagonal, an eighth |
|---|---|---|
| conserved, width 3 bounded (step 8's first) | 2.11 / 2.04 | 2.14 / 2.02 |
| primitives, width 2 (**chosen**) | 2.09 / 1.97 | 2.13 / 1.85 |
| primitives, width 4 | 2.11 / 2.01 | 2.12 / 2.06 |
| primitives, width 6 | 2.11 / 2.01 | 2.12 / 2.05 |

(L∞ of `S_x` at 32² in 2D: 1.14e−2 at width 2, 8.0e−3 at width 4, against
7.6e−3 and 2.0e−3 uniform coarse and fine.) Width 2 keeps second order in
L1 and loses a little in L∞ in 2D — the linear interpolation's error at a
fine ghost is `O(h²)`, which the reconstruction there differentiates.

**2026-10-15, step 8 — Coarse-fine faces and regridding (rung 2b).**

`CODE.md`: "Conservation at coarse-fine faces", "Refinement", "Field sets".
Waits: AMR-2, AMR-3 (workarounds allowed).

Changes:
- **The refined paths:** `InterfaceSchedule` and `restrict_interfaces!` on both `F_d` and
  `EMF_d`.
- **Regrid over every set:**
  - `U`: Conservative, width 3;
  - `A` and `Φ̃`: PointValue, width `w`;
  - `P`, `B_d`, `F_d`, `EMF_d` and `Tsrc`: `=> nothing`.
- **The indicator:** Löhner on `ρ`, `|B|` and `|E|`.
- **The driver:** chunked, with a regrid between chunks.

Accept:
- **Static two-level mesh:** every conserved integral is conserved to round-off with the fixups,
  and leaks without them.
- **Magnetic flux:** the flux through a coarse face equals the sum through its fine faces to
  round-off with the EMF correction, and does not without it.
- **∇·B** at round-off on both levels, and after every regrid.
- **Field loop across a coarse-fine face:** energy and shape are recorded against a uniform-fine
  control.
- **The interface-order table** of the Alfvén wave crossing a coarse-fine face, for `A`/`Φ̃`
  widths `w ∈ {2, 4, 6}`. It **decides the (open) width**.
- **Spurious `B`** at refinement boundaries against the gauge damping `ξ` **decides `ξ`**.
- **A tracked shock tube** with regrids stays conservative.

*(Done, 2026-10-16: on `claude/step-8-refinement` on 2026-10-15 but for what waited on AMR-7 to
AMR-10, and the rest on `claude/step-8-finish` once TreeAMR 0.2.2 had them — see "The finish"
below.)* *(As first reported, 2026-10-15: done except **the ghost-fill re-measurement, blocked
on AMR-10**: Erik decided on 2026-10-15 that the matter's ghost fill prolongates the primitives
with a bounded Lagrange interpolation, which TreeAMR does not offer yet; the conserved, bounded
ghost fill runs until then, and step 8's atmosphere table is re-measured with the primitives when
AMR-10 lands.)* *(Amended in step 8:)* as built:
- **First, Erik's decision of 2026-10-15 ("option 1")**: both walls of a closed box are prescribed
  (AMR-8's workaround, `low_walls!`, and `outer_points!` for the corner rows the region-form hook
  got wrong; `CODE.md`, "Boundaries"), so a closed box is mirror-symmetric bit for bit and the 3D
  smoke test runs closed. New upstream item **AMR-8**; AMR-7 amended.
- **The refined paths** needed nothing new in the right-hand side: `restrict_interfaces!` on `F_d`
  and `EMF_d` was there from step 5. `src/refinement.jl`: `mhd_flags` (Löhner on `ρ`, `|B|`,
  `|E|`), `regrid_pairs`, `regrid_state!` (regrid every set, rebuild, gather, low walls, the
  post-regrid reset as step limiter); `rebuild(p; …)`; `evolve!` gains `refine` (a static mesh),
  `maxlevel`, `refine_tol`, `coarsen_tol`, `buffer`, `ε`, `ε_g`, `maxpasses`, `ops_U`, `ops_A`,
  `fixup`, `roots`, `after_regrid`, and returns `nregrids`, `passes`, `nblocks`, `totals0`;
  `adapt_case!` (AMR-3). `gauge_pulse_case` (`src/cases/gauge.jl`). `bin/interface_order.jl`,
  `bin/gauge_damping.jl`, `bin/field_loop_refined.jl`.
- **Decided by measurement** (`CODE.md`, "Refinement"): the potentials' width 4; the matter's
  width 3 *bounded*, in the ghost fill and the regrid; `ξ = 16/L` on every mesh (`default_ξ`, `L`
  the box's longest side; amended, decided by Erik 2026-10-15 — first 0 on uniform meshes); the ghost fill in conserved variables, bounded, measured — and
  *(decided by Erik 2026-10-15)* to become primitives with a bounded Lagrange prolongation and
  the conserved ghosts by `prim2con`, once AMR-10 lands; the regrid stays conservative.
  *(Amended 2026-10-23, decided by Erik:)* the primitives are copied at same-level faces and
  prolongated with the bounded conservative operator centred on the parent; the conserved ghosts
  are no longer written (nothing reads them); `ghost_vars` is gone (`CODE.md`, "Refinement",
  which records the three working fills).
- Tests: `test/refinement_tests.jl` (the AMR-4 surface moved here, conservation, the magnetic flux,
  the tracked tube, `∇·𝔅` through regrids, the flux through the plane) and
  `test/refinement_cases_tests.jl` (the field loop, the interface order, the gauge pulse, the
  atmosphere across a coarse-fine face); `test/upstream_behaviour_tests.jl` removed, empty.

*(Measured in step 8; `CODE.md`, "Conservation at coarse-fine faces", "Refinement" and "Validation
ladder" 2b, has the rest:)*
- **Static two-level mesh:** every total but `𝔈`'s to 0.008 (1D) and 0.12 (2D) ulp of its scale a
  step with the fixups; 1.5·10¹⁰ and 3.3·10¹¹ without.
- **Magnetic flux:** the rate through a coarse face equals the sum through its fine faces to
  1.7e−18 (2D) and 8.7e−19 (3D) of the largest rate with the EMF correction, 85% and 48% of it off
  without. As a state it does not hold to rounding: the flux through the plane drifts 5.8e−4 of its
  scale across a level, the potentials' interpolation along an edge — **AMR-9** (new, wanted).
- **∇·B:** at most 2.0e−16 of `max |𝔅|` on every level, after every step and every regrid.
- **Field loop across a coarse-fine face:** energy and `A_z` error between the uniform coarse and
  fine controls (0.801 against 0.623 and 0.844 of the initial energy at `t = 1/2`; 0.584 against
  0.206 and 0.619 at `t = 4`).
- **Interface order:** width 2 loses the order at the face (L∞ 0.91 in 1D, 0.33 in 2D), width 4
  keeps it (2.04, 2.02), width 6 is width 4 — **the width is 4**.
- **`ξ`:** a pure gauge pulse across a coarse-fine face leaves 5.3e−2 of spurious `|𝔅|` after two
  light crossings undamped, 1.4e−3 at `ξ = 16/L`, with no effect on the Alfvén wave's errors —
  **`ξ = 16/L`**, on every mesh (decided by Erik 2026-10-15; on a uniform mesh it moved only the
  2D oblique wave's `A_x` errors, 2.77 → 2.769 and 2.05 → 2.07 in rate, and last digits elsewhere).
- **Tracked shock tube:** Balsara 1, periodic, ten regrids, 0.017 ulp a step (1.4·10⁷ without the
  fixup), nothing repaired.

**Step 8.** *As built in step 8* (`src/refinement.jl`, `evolve!` in
`src/driver.jl`): proposed in step 8 unless marked otherwise. The operators
were decided in step 8 (the matter Conservative width 3, bounded, then in
its ghost fill and its regrid; `A` and `Φ̃` PointValue width 4). The
interface-order table was first measured with `A_j` PointValue; after AMR-9
it was re-measured, and the width stayed 4 (decided in step 8 again). With
the matter's ghost fill in primitives at width 2 as well (AMR-10) the
potentials' widths 2, 4, 6 gave 1.91 / 0.88, 2.09 / 1.97, 2.08 / 1.97 in 1D
and 1.45 / 0.08, 2.13 / 1.85, 2.13 / 1.84 in 2D: width 4 again.

The gauge damping was decided in step 8. As first decided it was 16 over
the shortest side on a refined mesh and 0 on a uniform one. The pure gauge
pulse was first measured with the PointValue potentials of step 8's first
form (2 × 2 roots of 16² with one refined, to `t = 2`):

| `ξ` | 0 | 1 | 4 | 16 | 64 |
|---|---|---|---|---|---|
| `max |𝔅|` over the run | 0.107 | 0.103 | 0.093 | 0.079 | 0.054 |
| `max |𝔅|` at `t = 2` | 5.3e−2 | 2.1e−2 | 6.6e−3 | 1.4e−3 | 3.3e−4 |
| `max |Φ̃|` at `t = 2` | 0.25 | 8.3e−2 | 4.0e−3 | 9.4e−5 | 5.2e−4 |

against at most 5.3e−15 on the uniform mesh at any `ξ`. Without damping the
pulse kept crossing the faces of the periodic box and the spurious field
stayed (at 8² roots it grew, 0.079 at `t = 1` to 0.18 at `t = 2`). The
oblique Alfvén wave on the same mesh moved in the fifth digit of its L1
errors at most for any of these `ξ`. 16 was where the remainder had fallen
by 40 and `Φ̃` by 2600 within two light crossings; at 64 the field's
remainder was smaller but five times more `Φ̃` was left at `t = 2`. In the
suite's 8² version the undamped field at `t = 2` went from 0.18 to 0.049 and
the damped one from 1.2e−3 to 1.6e−5 with AMR-9 and AMR-10 (0.044 and 1.9e−5
with AMR-9 alone).

**Step 8, the ghost-fill experiments.** *Experiment (branch
`claude/step-8-ghost-entropy-density`; decided against 2026-10-23):* `W`
holding the densities `ρ★ s`, `ρ★ Yₑ` (`ghost_vars = :density`, the default
on that branch), and also `ρ★ uⁱ` (`:mass`), so that with common weights the
ghost's entropy is mass-weighted; `bin/ghost_entropy.jl` has the
measurements, reported to Erik. In short: at width 2 every ghost's pressure
and entropy stay within their neighbours' range and the magnetized tube
never blew up in twelve perturbed runs (the specific-`s` fill did, twice),
but the hydrodynamic tube injects 1.6e−8 of rest mass, more than the
specific fill — the injection is not the entropy's but any point-value
fill's: a fine ghost inside a coarse cell at a front holds mass the coarse
cell does not (2.96e−6 against 1e−8), which the light-cone HLLE flux draws
out of the coarse cell through the coarse-fine face. Widths 4 and 6 are not
robust in either form.

The *second experiment* (branch `claude/step-8-ghost-athena`) was the
parent-centred fill, the code since (decided by Erik 2026-10-23); its table
in `bin/ghost_entropy.jl` was reported to Erik. The *third experiment*
(branch `claude/step-8-ghost-robustness`, from `claude/step-8-ghost-athena`)
measured the three fills' robustness over 48 perturbed runs; both are in
`CODE.md`, "Refinement".

**Step 8.** `PLAN.md`'s sharp edges said: **`regrid!` takes one boundary
hook for all sets** (until AMR-2); also, `adapt_to_initial_data!` adapts one
set (until AMR-3); the workarounds are in those items. Amended in step 8:
both have landed and are used without workarounds: `regrid_pairs` gives
each evolved set its own hook, `adapt_case!` adapts every set at once. The
sharp edge on a regridded run's initial totals (`evolve!`'s `totals0`) was
added in step 8.

**2026-10-16.** *(Investigation 2026-10-16, "Floors, the atmosphere and the
magnetosphere":)* the `W` spikes in the robustness runs are EntropyEOS's
`S_FLOORED` repairs, the blow-ups its collapse branch, on every mesh.

**2026-10-16, step 8, the finish.** *The finish (2026-10-16, `claude/step-8-finish`, on TreeAMR 0.2.2; `CODE.md` has the details,
marked "amended/measured/proposed in step 8"):*
- **TreeAMR 0.2.2** (`TreeAMR = "0.2.2"`): the probes of AMR-7 to AMR-10 retired, the items
  marked landed; `Relative` joins the exported-name list.
- **AMR-7, AMR-8**: the potentials have `walls = :symmetric` and the relative hook;
  `low_walls!`, `outer_points!`, the region-form hook, the second fill and the hookless
  `regrid!` are gone. One fill is the complete condition's fixed point (from `NaN` too), and
  `regrid!` with the hooks transfers bit for bit what the old arrangement did. The low wall is
  owned but prescribed: the RHS writes zero there, and the reset copies the filled walls into
  `u` (`walls_to_state!`; tested: 190/214 wall entries held bit for bit after every step, `du = 0`
  there, a perturbed wall changes nothing). Non-periodic cases run on every backend (not tried on
  a device here). Uniform closed boxes stay mirror-symmetric bit for bit; a refined one is
  asymmetric by 1.1e−2 — TreeAMR's open half-open item, recorded.
- **AMR-9**: `A_j` conservative along the edge with point values of width 4 across it, `Φ̃`
  PointValue width 4 (`ops_Φ`). The magnetic flux holds as a state: the plane's flux to 2.2e−16
  across levels and through a regrid, every coarse face's flux its fine faces' sum to 1.4e−16 in
  3D, with or without the EMF correction (the transfer's property; PointValue: 1.5e−3) — except
  at an outer face, 1.2e−5 (AMR-11, new, wanted). The interface order re-measured: width 4 stays.
  The gauge pulse's spurious field at `t = 2` fell 3-fold at `ξ = 0` and 190-fold at 16/L.
- **AMR-10**: the matter's ghost fill prolongates `W = (ρ★, s, Yₑ, uⁱ, Eⁱ)`, PointValue bounded,
  **width 2** (proposed), with its own hook; `P` in ghosts by forward EOS evaluation, conserved
  ghosts by `prim2con` with the ghost's own `B`; the regrid stays conservative. No ghost
  inadmissible on the atmosphere tubes (magnetized: against 33 repaired with conserved ghosts);
  widths 4 and 6 clamp `ρ` and `s` independently and inject energy (5.4e−4) or blow up; width 2
  injects 5.6e−9 of rest mass where the conserved fill injected 1.5e−11 — **for Erik**
  *(resolved 2026-10-23, decided by Erik: the parent-centred primitive fill)*. Smooth
  order across coarse-fine faces kept (2D L∞ 1.85 against 2.02).
- **Found**: the magnetized atmosphere tube is chaotic at rounding level (0 to 144 fallbacks,
  `W` 4.6 to 90 under 10⁻¹⁵ perturbations, before and after); its "no fallback" assertion now
  holds hydrodynamically, with a fallback rate ≤ 0.2% magnetized (proposed). *(Decided by Erik
  2026-10-22: "no fallback" magnetized too, on the uniform and the refined mesh of the suite —
  the tube is deterministic under the atmosphere-at-rest recovery of 2026-10-21; `CODE.md`,
  "Floors, the atmosphere and the magnetosphere".)*

**2026-10-21.** *Decided by Erik 2026-10-21:* a floored state is the
atmosphere at rest (EntropyEOS 1.1's `FLAG_POL_ρ_FLOORED`, in the recovery
wrapper) and the tube's policy sets `collapse_to_atmosphere`; the robustness
table stays the record of the released policy, and the ghost fill's choice
is unchanged and Erik's.

**2026-10-23.** Decided by Erik: the parent-centred primitive fill, the only
one since. *(Amended 2026-10-23: until then `ghost_kernel!` also rebuilt
every conserved ghost by `prim2con`, which nothing read; step 8's PointValue
width-2 fill of `W` was the default until the parent-centred operator
replaced it after the experiments, and the experimental density forms of `W`
— `ghost_vars = :density`, `:mass` — were removed from `src/`.)* The density
experiment was decided against. "Three working fills, to revisit when the
physics gets harder" was recorded 2026-10-23 at Erik's request.

**2026-10-24.** *(Amended 2026-10-24, EntropyEOS 2.0:)* the robustness
measurement of the parent-centred fill on 2.0's projection was added to the
record.

## Julia version

**Undated.** Before 2026-09-25 the floor was `julia = "1.10"` wherever
possible, and a weak-dependency split (`TreeGRRMHDTreeGHExt`) had been
proposed for TreeGH.

**Undated.** TreeHydro had measured the coverage's cost at 3.14x at 1.13
before, against 1.04x at 1.11.

**2026-09-25.** `julia = "1.11"` was decided: all the Tree* packages —
TreeAMR, TreeWave, TreeHydro, TreeGeneralizedHarmonic and this one — shared
the 1.11 floor, so that an unregistered dependency can be located with a
`[sources]` entry, a 1.11 key, rather than added by URL. That also removed
the reason for the weak-dependency split proposed earlier: TreeGH's pin to
1.11 (its `LinearAlgebra = "1.11"` compat entry, its `[sources]` entries,
and ApparentHorizonFinder and KorzynskiSpin, whose checkouts both declare
1.11) was satisfied by this package's floor, so TreeGH could be an ordinary
dependency and `TreeGRRMHDTreeGHExt` was not needed for the version's sake.

**Step 0.** `Project.toml` names EntropyEOS and IMEXRungeKutta by their
GitHub URLs (amended in step 0; the plan had CI run `Pkg.add(url = …)`).

**2026-10-15.** Erik raised the floor from 1.11 to 1.12, and then to 1.13 by
his rule that the floor is raised when the older version is more than about
20% slower (amended 2026-10-15, twice). 1.11 with bounds checks (the same
suite as the 1.12/1.13 comparison, the same afternoon) took 6m05s and 204 s
of compiling, close to 1.12's.

What 1.11 and 1.12 needed and 1.13 does not is gone. The suite's
allocation probe (`rec_allocations`, now in `test/recovery_states.jl`) was a
`Vararg{Any,N}`-specialized method because 1.11 did not specialize a plain
`args...` there and boxed the result, 16–672 bytes a call on all 50 of the
probe's calls, where 1.12 and 1.13 allocate nothing either way. Nothing in
the package or the suite was there for 1.12 alone.

**2026-10-16.** Every Tree* package got the 1.13 floor, and its CI tests only
1.13 (amended 2026-10-16: Erik's decision for all of them; until then the
siblings kept 1.11, which did not constrain this package, since a
dependency's floor below this package's is satisfied by every version this
package supports). CI had a fourth cell, macOS at the current release, which
repeated the 1.13 macOS cell until 1.14; CI now tests only the floor
(amended 2026-10-16).

**2026-11-05.** The CI cells run in two tiers, the same in every Tree*
repository (2026-11-05, Erik).

**2026-11-06.** *(Amended 2026-11-06:)* TreeGH is not a dependency of this
package at all now; see "The coupling contract".

**2026-11-24, step 15: the measurements behind the CI tiers**, moved here from `CODE.md`'s
"Julia version". The pull-request cells had taken 10–33 min (the threaded one the slowest), 52
of the last 80 commits on `main` touched only Markdown, and macOS cells queued behind the other
repositories', since the account runs five at once. On GitHub's runners, with bounds checks,
the suite had taken 14 minutes at one thread and 32 at four (the step-9 pull request,
2026-11-05). The four-thread time was not the 3D or curved runs, which ran faster threaded (the
curved file 197 s → 127 s), but the 1D studies: 4–8 times their one-thread time (the
reconstructions' Alfvén waves 41 s → 278 s, the Alfvén wave across coarse-fine faces 13 s →
185 s, the shock tubes about 40 s → 296 s). The skipped counts then were 3 in `quick` and 32 in
`threaded`, before steps 12 and 13 marked more testsets.

## Precision and devices

**Step 0.** The design (generic `T` and backend, `Float64` physics, `Float32`
smoke test, `src/precision.jl`, `src/device.jl`) was proposed in step 0. The
SpacetimeMetrics metric as a bit-identical `isbits` kernel argument was
measured in step 0.

**Step 1.** The pointwise layer of step 1 (`Metric3`, `prim2con`,
`con2prim_hydro`, `con2prim_ideal`, `GeometricEOS` around a table) was
measured in step 1.

**Step 2.** Step 2's layer was measured in step 2. Step 2 needed one change:
StaticArrays' matrix product accumulates with `muladd`, which LLVM fused
differently in the kernel and on the host, so three of the 79 numbers
differed in the last bit; `lower`, `raise`, `dot_up` and `dot_down` were
changed to multiply with plain `*` and `+` (`mul3`; amended in step 2).

**Step 3.** The stage solve on every branch was measured in step 3.

**Step 5.** The scheme's and the driver's kernels (geometry as `to_backend`
arrays, physics as `isbits` arguments, generic in `T`, the Alfvén wave in
`Float32`) are step 5's.

**2026-11-19, step 14.** Until step 14 the section was *(Proposed.)*: nothing
had run on a device, and the claim on one was left to this step. What step 14
found and changed:

- **The first device run crashed the compiler.** On Metal (Apple M3 Pro,
  Metal.jl 1.11.1, Julia 1.13.4) the Alfvén wave compiled every kernel up to
  the gauge right-hand side, where LLVM's inliner died with a bus error. Each
  term of the kernel's divergence compiled alone, and two terms written out
  compiled; `sum(ntuple(j -> … Val(j) …, Val(D)))` did not, nor did it with a
  larger stack. The sum is written out (`gauge_divergence`), adding in the
  order `sum` over a tuple adds, so the host's bits did not change (checked on
  10⁵ random triples). After it, everything ran.
- **`bin/tov_cowling.jl` asked for `partition = :even`** whatever the state
  was, and IMEXRungeKutta refuses it on a device array; it now picks it as
  `mhd_integrator` does, which gained a `partition` keyword so that the
  benchmark can time the broadcast on the CPU.
- **The thread claim** had been stated since step 0 and asserted nowhere;
  `test/threading_tests.jl` (TreeHydro's, with this package's three runs)
  found it true at one and four threads.
- **The device test's yardsticks**, TreeHydro's, needed two changes, both
  measured on Metal at `Float32`. The drift bound held for the seven conserved
  totals and not for `𝔈ˣ`, whose total is not conserved (the current is its
  source): host and device both drifted by 6.5·10⁻⁶ against a bound of
  2.2·10⁻¹⁰ from its own scale; the comparison takes the seven, as the host
  suite's `md_conserved` does. And the Alfvén wave's error norms on 100 cells
  differed by up to 6·10⁻⁴ of themselves (`S_z`, `A_y`) and 5·10⁻³ (`𝔈ˣ`,
  rounding alone), above `sqrt(eps) = 3.5·10⁻⁴`: the errors there are 10⁻⁴ of
  the state. On 40 cells the wave's six components differ by at most 8·10⁻⁵;
  the test runs 40 and compares those six. The step cache's warm and reused
  seeds differed by up to a few hundred thousand on the star (a reuse needs
  the input bit for bit), their sum and the cold seeds not at all; the star's
  policy and reset counts by 24–112 of 1.9–2.5·10⁶. Every other count of the
  four runs was equal, with both recoveries: 152 of 152.
- **The counts' first bound was wrong.** The test held the policy's and the
  reset's counts to `sqrt(eps(T))` of themselves, which asks for equality at
  `Float64`. On an H200 (job 606353) the atmosphere tube's counts at `Float64`
  differed by 2 of 17848 and 1 of 13380, and at `Float32` the policy's flag
  word gained `FLAG_POL_NOT_CONVERGED` from one cell of the star: 6 of 304
  failed, every other assertion held at both types with both recoveries. The
  bound is now what the test guards against, a block's share of the chunk's
  recoveries, and the not-converged bit is left out of the flag word at
  `Float32` (`CODE.md`, "Devices").
- **The rerun on the H200** (job 606423, the bounds revised): 304 of 304, at
  both types with both recoveries. The fused recovery, which calls
  EntropyEOS's two levels in one kernel, ran on CUDA.jl 6.4.2, the version
  whose fault EntropyEOS's `HISTORY.md` records; so the split, built for the
  device, is not needed there to run, only measured faster (`CODE.md`,
  "Devices"); Erik made it a device's default on 2026-11-20 ("Primitive
  recovery").
- **A workgroup size given as a number is a row.** The first H200 table
  timed `workgroupsize = 64, 128, 256` (job 606355): a step two to six times
  slower than the backend's choice (`CODE.md`, "Devices"). KernelAbstractions pads an integer
  with ones, so the workgroup is 64–256 points along the block's first axis,
  which has 16 (CUDA.jl's own choice fills that axis first); most threads
  idle. On Metal the same, 64 against the default, was 3.1 times slower.
  `bin/benchmark.jl` now takes a shape (`16x4`), and the table's sizes are
  shapes (job 606643): within −2% to +5% of the backend's choice, and
  16×16×2, 512 threads, did not launch (255 registers a thread). The default
  stays (`CODE.md`, "Devices").
- **The block-owner partition was claimed, then measured** (2026-11-20). `CODE.md` said
  the owner partition "was measured not to pay" and that it could gain only part of the
  16% that `:even` gains over the broadcast; neither was so, since only `:even` and the
  broadcast had been timed. At Erik's request `bin/benchmark.jl` gained a `step_owner`
  row, built from TreeAMR's unexported `threadchunks` as TreeHydro and
  TreeGeneralizedHarmonic build theirs, and `jobs/benchmark-partition.toml` timed it on
  cn095 (job 606773, 21 min, study `grrmhd-step14-4` snapshotted from the uncommitted
  tree on 4ba35d3): within 1% of `:even` everywhere (`CODE.md`, "The per-phase table").
  So AMR-12, the export of `threadchunks`, was not written. TreeHydro's 2–2.7× was the
  owner partition against the serial broadcast, not against a threaded one.
- **The Cowling star's spec ran out of time.** `jobs/tov-cowling-device.toml`
  ran its three runs in turn in four hours: the H200 at `Float64` took
  22 min, its CPU twin on the node's 8 cores 3.6 h, and the `Float32` run was
  killed at the limit seconds after it started (job 606354). The CPU twin now
  runs last, in six hours, and the `Float32` run ran alone (job 606641).
- **The tabulated star over nodes, first on Symmetry** (2026-11-25). The DD2 star's
  scaling over nodes was first measured on Symmetry's AMD nodes, 8 ranks of 8 threads a
  node (seconds a step, the slowest rank's best of three):

  | mesh | 1 node | 2 nodes | 4 nodes |
  | --- | ---: | ---: | ---: |
  | M2 (job 611312, cn090–093) | 5.73 | 3.52 | 8.91 |
  | M2 (job 611210, cn083–084, 086, 090; before the EOS forwards) | 6.04 | 3.72 | 2.14 |
  | M3 (job 611312, cn090–093) | 34.08 | 18.98 | 17.71 |

  On cn090–093 every phase alone got faster on 4 nodes but `fill_potentials` (0.017 s on 2
  nodes, 0.103 on 4; on M3 0.069 and 2.0) and the reset, which fills `Φ̃` too. The same code
  on cn083–084, 086, 090 took 2.08 s a step under HPC-X and 2.17 under MPICH (job 611356;
  `fill_potentials` 0.093 and 0.034 s): the slow step followed the nodes, not the code or
  the MPI library. Eight nodes hung under HPC-X's Open MPI 4.1.7 through mpi_abi_wrapper
  (SimLaunch's `mpiabi`): every rank waited in the first collective, `MPI_Comm_dup` in
  TreeAMR's `communicator`, inside `ompi_comm_nextcid`, on every set of 8 nodes tried, at 1
  and 8 ranks a node, at 1 and 8 threads, with HCOLL off, with UCX restricted to RC and over
  TCP; 4, 6 and 7 of the same nodes worked, and MPICH_jll (`jll`) ran the dup and an
  `Allreduce` on the same 8 nodes in 0.094 s. Round trips between the nodes were normal
  (3.2–3.8 µs at 8 B, 22–34 µs at 64 KiB, 710 µs at 4 MiB) on both node sets. Erik
  confirmed that Symmetry's InfiniBand setup is irregular, so at his request the scaling
  was measured again on Trillium and Fir, where 8 nodes run under Open MPI and a step
  scales smoothly (`CODE.md`, "The tabulated star's cost"); the per-rank imbalance of the
  recovery is the same at both. `jobs/perf-mpi-nodes.toml` now runs 1, 2 and 4 nodes.

- **The metric's tables uploaded** (2026-11-26). Asked how this package's speed compares
  with GRaM-X's, Claude set the published numbers (Shankar et al. 2022, Sec. V: 2.6·10⁷
  cell updates a second for a table under RK4 on one V100; AsterX, Kalinani et al. 2024,
  Table 2, 2.7·10⁷ on one MI250X die) against the DD2 star's 352–376 ns a cell on an H200,
  about 9 times slower a device and 40–50 times a unit of hardware. Erik asked first what
  ideal MHD would gain: `bin/benchmark.jl explicit=true` times the same step under the
  purely explicit SSPRK(3,3) (no stage solve, three resets), which on Trillium (study
  `ideal-step-1`, Trillium was the least busy of Symmetry, Fir and Trillium that day) gave
  454.5 against 402.3 ns a cell on a 192-core node (8 ranks of 24 threads, job 2941366) and
  394.5 against 338.6 (split recovery) and 362.9 against 322.1 (fused) on an H100 (job
  1418476), 1.13–1.17 times; M3 ran out of the H100's 80 GB. Then why a step is slow:
  Nsight Compute on one right-hand side (studies `why-slow-2`, `why-slow-3`; `bin/profile.jl
  external=true`) found every kernel register-bound (12.5–25% occupancy) and storing
  600–1400 values a thread to local memory against 20–300 loads — the signature of an
  argument copied to the stack — and the EMF kernel's DRAM 82% busy on it. Shrinking
  `TOVMetric`'s tables from 129 knots to 9 (`NK=9`, a key `bin/benchmark.jl` and
  `bin/profile.jl` gained for it) took the polytrope's right-hand side from 46.0 to 18.3 ns
  a cell and its step from 303.0 to 193.4, the DD2 star's step from 394.5 to 276.8 (jobs
  1418588, 1418650). So the tables are now uploaded once (`provider_on`, `CODE.md`,
  "Devices"): at 129 knots the polytrope's right-hand side is 17.7 ns and its step 191.6,
  the DD2 star's 47.9 and 279.7, the magnetized star's step 356.9 on 8.8·10⁵ cells (job
  1418794); the device tests pass on the H100 (386 of 386, job 1418802) and on Metal (154
  of 154), the quick tier at four threads on the laptop (26799 passed, 7 broken as
  before). Also measured, at 129 knots by value: the polytrope's step 303.0 ns at
  `Float64`, 147.7 at `Float32`; the DD2 star's 275.1 at `Float32`; on one laptop thread
  (N = 8) the table makes a right-hand side 4.8 times the polytrope's. What remains is in
  `CODE.md`, "Where a device's step goes".

**2026-12-16, TreeAMR 0.4 (version 0.2.0).** TreeAMR 0.4.0 moved to KernelAbstractions
0.10, whose CPU backend is PoCL: a CPU kernel is compiled as device code. The package went
to `TreeAMR = "0.4"`, `KernelAbstractions = "0.10"`, TreeIOHDF5 0.2.13 and TreeMultiPatch
0.1.5, the first releases of each on TreeAMR 0.4; TreeMultiPatch now comes from General, its
`[sources]` entry dropped. What the move found:

- **One kernel did not compile.** `face_areas_by_query` formed `Val(a)` from an `ntuple`
  closure's index, constant only where the closure was inlined; the Ohm kernel on the
  wavy 2D mesh's analytic frame (a test geometry whose `face_area` is not inlined) left it
  dynamic, which PoCL refused. The three directions are now written out. Two test
  callbacks (`prereq_values`, `sc_values`) summed over a range and built an `ntuple` of
  run-time length; the stage solve's kernel test built `MagnetizationCutoff` inside the
  kernel, whose constructor formats its refusal. Both now use device code only.
- **A Trillium node found no PoCL device**: `/home` is read-only there and PoCL keeps its
  cache in `~/.cache/pocl`. The Trillium sites of the gate's and full tier's specs set
  `POCL_CACHE_DIR` on scratch (found by this and the sibling ports the same day), one
  cache for every study, since a cold compile of the tabulated kernels is most of a
  gate's budget. SimLaunch then took both over (eschnett/SimLaunch.jl#10, #11: one cache
  on scratch per site and architecture, the second at this package's suggestion), and the
  specs' entries came out.
- **Bit-identity between kernels and the host, and between kernels' layouts, did not
  survive.** PoCL's `sin`, `exp`, `log` and `^` are not Julia's, so the kernel-callability
  tests (the pointwise physics, the metric, the conversions, the DD2 recovery, the stage
  solve, the rates, the vertex metric) failed bit for bit; and on x86 PoCL's vector
  functions round apart from its scalar ones, so a point's value depended on its lane: on a
  Trillium node 312 of 4099 values of one expression differed between one wide launch and
  launches of one item, and the 2D run translation-invariant along `y` was no longer the 1D
  run bit for bit (at one thread it still was; the lanes move with the workgroups PoCL cuts
  a launch into, which follow the thread count). Compiling the suite's kernels unvectorized
  (`POCL_VECTORIZER_FORCE_VECTOR_WIDTH = 1`, in a cache directory of its own, since PoCL's
  cache does not key on it) restored the 2D runs but not the cube against the brick, nor
  the host comparisons. Erik decided (2026-12-16) to relax the claims instead: between
  kernels and against the host to rounding, the solves to their tolerance with a cell in
  32 allowed another branch, and a right-hand side's claimed numbers one in 256, where a
  limiter's input lay within rounding of its switch ("The CPU is a device" in `CODE.md`).
  A first normalization by each variable's, then each set's, largest value showed the 2D
  MP5 run 0.23 apart: the gauge's set is zero in the Alfvén wave, rounding noise its only
  scale; by the state's largest value the runs are 9.2·10⁻¹⁶ apart. The turned run against the run
  along `x` still held bit for bit on Trillium's nodes; on Symmetry's AMD nodes at four
  threads, with TreeAMR 0.4.1's workgroups of 64, it did not, and it went to rounding as
  well (2026-12-17). The iterative solves
  differ by more than rounding because an iteration that stops at its tolerance carries a
  rounding difference to that scale: the stage solve 123 tolerances at `Float64` and 470 at
  `Float32` on a Trillium node, one `Float32` cell of 48 with the entropy's floor on the
  host and not in the kernel.
- **The tabulated stage solve crashed** (AMR-24): `ohm_kernel!`'s 76th launch, in slabs of
  128 work-items under the cap of 166 PoCL reports for it, at 64 not; bounds-checked it
  ran, which hid it from the gate's one-thread run, while the four-thread run never
  finished the DD2 files. The tabulated kernels' first compile takes 14 minutes in PoCL's
  register allocator. The suite and the table scripts capped the workgroup at 64 until
  TreeAMR bounded a CPU launch, which Erik decided goes into TreeAMR 0.4.1 (2026-12-16);
  it landed the next day, and the workaround came out before the merge (AMR-24 in
  "Upstream prerequisites").
- **The hot DD2 star's device run moved to the full tier on the CPU**, as the cold one was:
  4m51 at four threads, and more than the gate's bounds-checked run holds.
- **CI keeps PoCL's cache** between runs, as TreeAMR's does.

**2026-12-22, TreeAMR 0.4.2.** Its M26 brought the checkpoint functions back from the
companion package TreeIOHDF5 as TreeAMR's own exports, in its HDF5 extension. So
`[compat]` took `TreeAMR = "0.4.2"` and HDF5 0.17 replaced TreeIOHDF5, whose last release
(0.2.15) only re-exports TreeAMR's functions and does not admit TreeAMR 0.5; the calls are
`TreeAMR.save_checkpoint` and `TreeAMR.load_checkpoint`. The files and their names did not
change.

**2026-12-22, the stars' tables on Metal.** Found while step 31 was built: the device tests'
full tier on Metal refused the magnetized star ("Kernel arguments passed by value are limited
to 4096 bytes, got one of 4260 bytes"; Metal.jl 1.13.0, Julia 1.13.5). The upload of the
metric's tables (`provider_on`, 2026-11-26) had left them by value inside the case's `fields`
and `potential`, because the hooks run on the boundary and the initial data once; Metal.jl
1.11.1, on which the stars had passed, handed Metal an argument of any size, and 1.13
checks. On `main` (79f62a2) the Cowling star (4236 bytes) and the DD2 star (7276) were refused
as well. The quick tier's device run is the wave's, so nothing
before the full tier showed it. `case_on` now uploads them (`CODE.md`, "Devices"), and a quick
testset with a stand-in device holds the stars' arguments under the limit. Storing the metric
once instead of twice in each star would have been enough for the polytrope's stars (about
2.1 KB) but not for DD2's (5.2 KB), and every GPU thread would still have copied the tables,
so it was not taken; `StaticTOVMetric`, the alias for the tables by value, came out. On the
CPU, against `main`: `bin/bitwise_compare.jl`'s four cases equal to the bit, and so were the
initial state, one right-hand side and seven steps of the magnetized star with the dipole and
with the confined field, the perturbed Cowling star and the DD2 star (`N = 8`, three roots,
one level), with the same allocations a right-hand side, and an adaptive rotor and an
adaptive magnetized star. The device tests' full tier on Metal (Apple M3 Pro, one thread,
1672 s): 234 passed, the magnetized and the DD2 star among them with both recoveries, their
central densities the host's to 1.2·10⁻⁷ and the resets within 64 of 1.9·10⁶; the cube against
the brick skipped, as Metal has no `Float64`; and the hot DD2 star with neutrinos refused with
both recoveries, on `main` as here, for another reason: `M0Leakage`'s composition is a
`Float64` table whatever the run's type (`placed`, `src/neutrinos/m0.jl`), which Metal cannot
hold. The quick tier passed on the laptop in 458 s (16746, 5694, 15764 and 51 passed).

The stars on CUDA followed on 2026-12-25: the device tests' full tier
(`jobs/device-tests.toml`, study `treegrrmhd-device-0587272`, Symmetry job 649316 on cn113;
0587272, `main` with this change and before step 31; CUDA.jl 6.6.0, TreeAMR 0.4.2, EntropyEOS
2.7.0, Julia 1.13.5) passed 556 of 556 on an H200 in 53m16s, at both types and with both
recoveries. At `Float64` the central densities of the magnetized star, the DD2 star and the
hot DD2 star with neutrinos are the host's to 8·10⁻¹⁶, with equal reset counts; at `Float32`
they are the host's to 3·10⁻⁷ and the resets differ by at most 98 of 1.9·10⁶ (a block's share
is 1.4·10⁴). The largest arguments were measured on Metal only.

**2026-12-25, the neutrinos' composition at the run's type.** What was left of the entry
above: `placed` uploaded `M0Leakage`'s composition at `Float64` whatever the run's type, so
Metal refused the hot DD2 star with neutrinos, and step 31's on the seven-patch ball as well
(`main` at c1f8d47). It is now narrowed to the run's type first (EntropyEOS's `narrow`). A
`Float64` run reads the very table it read: the hot star on the brick is `main`'s to the bit
after four steps on the CPU (2346840 numbers, and the neutrinos' totals). A `Float32` run on
the CPU or CUDA, which read the `Float64` table, now reads the narrowed one. On Metal (Apple
M3 Pro, Metal.jl 1.13.0) the device tests' two hot stars pass with both recoveries: their
central densities are the host's to 2·10⁻⁷, their resets within 8 of 1.9·10⁶ on the brick and
equal on the ball. The quick tier passed on the laptop in 446 s (18973, 5011, 14336 and 51
passed). The change was not run on CUDA.

## Multi-patch domains

**2026-12-01, the matter in the cube only (Erik).** On TreeGH's thirteen-patch ball this
package evolves its sets — the matter, `𝔈`, `A`, `Φ̃` — in the Cartesian cube, patch 1, and the
shells hand TreeGH `T_ab = 0`. The alternative was the matter on every patch: a curvilinear
finite-volume scheme in the shells, the edge-centered `A` and its electromotive force across
kinked glues that permute the axes, and at least two upstream items (variable maps across a
glue, and a staggered set that survives one). It was set aside, not ruled out, because a
binary's matter stays inside a cube of `±60–80 M` through its merger, and the cube keeps the
scheme as it is. The price is no ejecta, no fields and no magnetosphere beyond the cube. The
occasion was the star under `H ≡ 0` on a brick, whose Dirichlet faces at `L = 24` and `48`
reflect the gauge's transient into the star (the study is on the binary's branch,
`claude/bns-initial-data`); Erik's two fallbacks were faces far away under coarse levels, and
TreeGH's ball with the star confined to its central box.

**2026-12-02, the first design.** `CODE.md`, "Multi-patch domains (proposed)", was first
written from that decision, TreeAMR 0.3.3's and TreeMultiPatch 0.1's designs and TreeGH's step
B5: every set on patch 1 through a restricted field set (AMR-15), the cube's faces as outer
faces under the brick's Dirichlet hooks, the cube's affine map applied once in the problems'
per-block geometry, the vertex metric extrapolated beyond the cube's faces, `ADMMatter` zero in
the shells, and what a coupled script needs of TreeGH there (GH-11). It was never committed
and nothing of it was built.

**2026-12-02, a new approach (Erik).** The same day Erik asked for the design again, with
every earlier multi-patch decision for this package set aside. The cube-only design and its
request AMR-15, a field set on some of a forest's patches, are withdrawn; GH-11 keeps its
number and is rewritten. `CODE.md`'s section is now the scheme on every patch, proposed and
not built. What it chose, and against what:

- **Cartesian components at points, integrals on mesh elements.** The cell and vertex sets
  hold Cartesian tensor components, which TreeAMR interpolates across a kinked glue as scalars,
  as it does TreeGH's state; `A_d`, `EMF_d` and the fluxes are numbers of logical edges and
  faces, shared on a glue up to a sign. Set aside: patch-local components with the map in the
  metric (no free stream, and vectors to turn at every glue); and a Cartesian `A` at the
  vertices (it needs nothing upstream, and gives up the edge-centred curl).
- **The mesh through the mapped vertices**: chords, half the diagonals' cross product, the
  trilinear cell. Over TreeMultiPatch's analytic frame at a face's centre, because the six
  areas of a cell then sum to zero and a uniform state and a uniform field are exact.
- **One upstream item that blocks, AMR-16**, the family of sets an axis map permutes. TreeAMR
  0.3.3's `check_glue_layout` refuses an edge or a face set at a glue that exchanges two axes,
  for a set that copies and for one that interpolates alike (read in its `src/schedule.jl`),
  so no staggered set of this package builds a schedule on a ball.
- **`𝔅` beyond a kinked glue is interpolated as `𝔅`**, in `W`. The alternative weighed was
  the curl of `A`'s ghosts, interpolated by TreeAMR as a covector, which keeps "`𝔅` is the
  curl of `A`" in every ghost. The argument against, reasoned and not measured: two patches'
  solutions differ at a point by their truncation errors, so a
  difference across the line between own points and interpolated ghosts loses an order, and
  a curl there is first order. With `𝔅` in `W`, `A`'s ghosts beyond a kinked glue are read
  by the gauge only, and the covector interpolation became AMR-17, later.
- **Width 2 for the cells' ghosts across a glue**, bounded by construction but for the half
  cell beside the source patch's face; the bounded glue is AMR-18.
- **Reisswig et al. (2013, arXiv:1212.1191)** is the precedent for a finite-volume scheme
  between interpolated patches. As read on 2026-12-02 (its Sections II.3–II.4): cell-centred,
  the matter's ghosts between patches by second-order ENO interpolation, the matter in each
  patch's local basis and turned with Jacobian factors at the interpolation, the spacetime in
  the global Cartesian basis, refluxing at refinement boundaries and none described between
  patches.

Its six choices waited for Erik.

**2026-12-02, two designs, and three answers (Erik).** Erik read the every-patch design and
answered the same day: he has not decided between it and the cube-only design, and asked for
it to be written up as an alternative. So the decision of 2026-12-01 and the withdrawal above
are both set aside, and `CODE.md` holds two designs with the choice between them open: what
they share ("Multi-patch domains (proposed)"), "Multi-patch: the cube only" and "Multi-patch:
every patch". The cube-only text is the first design's, which had never been committed and
was rebuilt from the edits of the session that wrote it. AMR-15 is asked again, for that
design alone; AMR-16 to AMR-19 and MP-1 are the every-patch design's; GH-11 is one request
for both, the cube-only design's part of it marked. His answers to the six choices:

- **`𝔅` beyond a kinked glue interpolated, not curled: yes** (the every-patch design).
- **TreeMultiPatch as a dependency: yes.** The answer was to the every-patch design's
  question. The cube-only design had taken the cube's map from the script as an origin and a
  scale (`frame = (o, s)`), for the one reason of keeping TreeMultiPatch out of this
  package's dependencies, and had asked Erik to choose between that and the layout as the
  keyword. It now takes the layout as the every-patch design does. That is Claude's reading
  of the answer and not a separate decision of Erik's.
- **Refinement in affine patches only: yes.** In the cube-only design it holds by
  construction.
- **Every set on every patch**: not decided, as above.
- **`A`'s ghosts beyond a kinked glue, from `W` now and from TreeAMR as a covector later**:
  Erik asked why in that order. The reason is in `CODE.md`, "Across a glue": the covector
  needs a variable map across a glue from TreeAMR, a larger request than AMR-16, for ghosts
  that only the gauge reads, where `W`'s route needs nothing upstream. With that reason
  before him he answered **yes, from `W`**: AMR-17 stays a later request.
- **"Vertex-based geometry evaluated in the kernels"**: Erik asked what it meant. It was two
  questions in one item, now apart: where the areas, chords and volumes come from (the mapped
  vertices' positions, or the map's derivatives), which is a choice of design and still his;
  and whether they are stored or recomputed in each kernel, which is a measurement ("Open
  questions").

**2026-12-02, every patch (Erik).** Later the same day Erik chose the every-patch design and
asked for it to be built. His answers:

- **Every set on every patch.** The cube-only design is set aside, and with it its request
  AMR-15, a field set on some of a forest's patches, which is withdrawn; GH-11 keeps only
  what every patch needs. What the cube-only design was, so that it need not be rebuilt
  from the edits a third time (its full text is `CODE.md` at commit `85b80c8`, "Multi-patch:
  the cube only (proposed)"): the matter, `𝔈`, `A` and `Φ̃` on patch 1 alone, through
  AMR-15, by the brick's scheme with no kernel changed; the cube's glued faces outer faces
  to those sets, under the case's Dirichlet atmosphere and a conducting wall to the fields;
  the vertex metric on the cube, extrapolated cubically four planes beyond its faces from
  TreeGH's owned vertices; `ADMMatter` zero in the shells, so that TreeGH saw `T_ab = 0`
  there; and rungs M1 (the cube alone against the brick, bit for bit), M2 (the
  extrapolated metric's smoothness and the budget through the cube's faces) and M3 (the
  coupled star on a ball). Why it was set aside: nothing beyond the cube — no ejecta, no
  field, no magnetosphere, no neutrino luminosity at a distance — and matter reaching a
  face left the run, TreeGH's source with it; and none of its own work (AMR-15, the
  extrapolation, the adapter's zero) would have been used by the every-patch design, so
  the cube first and the shells later would have cost both.
- **The geometry from the mapped vertices**: chords, half the diagonals' cross product, the
  trilinear cell. Set aside: TreeMultiPatch's `patch_frame`, the map's derivatives at each
  face's and cell's centre, the curved cells' areas and volumes to `O(h²)`, with which the
  six areas of a cell do not sum to zero, and a uniform state and a uniform field are held
  only to truncation error.
- **AMR-16's shape stays open**, (proposed) in `CODE.md`.
- **This session builds rungs P0–P3**, the ones that need nothing upstream, as `PLAN.md`'s
  steps 23–27.

Two facts were found while writing the plan, and `CODE.md` corrected. **TreeMultiPatch is not
in the General registry** (0.1.2; `CODE.md` had said it was): it comes by URL in
`[sources]` until its plan's M3. And a check of what TreeAMR 0.3.3 builds, with this
package's own operators on `PolarAnnulus(1, 2, (4, 2))` and `SevenPatchBall(1, 4, (2, 1))`
at `N = 8`, every set filled with ones and unified: on the annulus every centering builds
under `:copy`; on the ball every `G = 3` set is refused under `:copy` at the patch corners,
and every set builds under `:interpolate`, the edge and face sets and the `G = 0` flux
sets' `UnifySchedule`s included, although at a glue that exchanges two axes it then takes
member `e` across for member `e`. So rung P3 needs nothing upstream after all, claiming
nothing at a glue, and AMR-16 gained a line: a lone member is refused there. Erik asked
which upstream items should come first; the answer, recorded in `PLAN.md`'s "Upstream
requirements", is none before step 23, and AMR-16 and MP-1 before step 28 (P4).

**2026-12-02, step 23: the geometry provider (rung P0).** Built: TreeMultiPatch a
dependency, by URL in `[sources]` of `Project.toml` and `test/Project.toml` (`[compat]`
`0.1.2`); `src/geometry.jl` with `Cartesian()` and `Mapped(layout, s₀)`; the `layout`
keyword on `mhd_fields` (with `glue`), both `MHDProblem` forms and `rebuild`, `MHDCase`,
`VertexMetricSet` and `OpticalDepth`; every kernel that read a block's corner or spacing
taking `(geom, patches)` beside them and asking `point_position` (the face fluxes, the
matter's right-hand side, the curl, the EMF, the potentials' and the gauge's right-hand
sides, the charge, the light speed, the wall rates, the stage solve, both limiters' and the
two-phase recovery's first pass, the ghost cells' `P`, the initial cell averages and
potentials, the interior, `SampledADM`, `VertexMetric`'s gradient, M0's four kernels and the
optical depth's sweep); the volume weights and rates through `geometry_spacing`.

Measured, the claim of P0 (`bin/bitwise_compare.jl`, written for it): against `main` before
the step (6c692ba, the code of df143d6), Balsara 1 (1D, PPM, 200 cells), the rotor (2D, MC,
64²), the Cowling star with the vertex metric (3D, two levels, `N = 10`) and the star with
M0's gray neutrinos, their optical depth and feedback (the same mesh): `du` after one
right-hand side and the state after 5, 4, 3 and 5 steps equal to the bit, 2812, 58912,
957504 and 1341504 numbers; a right-hand side allocates the same bytes on both trees
(183200, 285696, 4361296 and 4989104, KernelAbstractions' CPU launches). Measured on
Trillium (tri0634, AMD EPYC 9655, Julia 1.13.4, job 3006520), Symmetry's AMD nodes being
all taken that evening, and the same on the laptop (aarch64). On a
layout every launch captures the two arguments more, about 600 bytes a launch on the CPU
(on the laptop, the field loop's right-hand side, 8 blocks of 8²: 243552 bytes against the
brick's 228464, of which 4160 are TreeAMR's `unify!(du)` across a glue); the kernels
themselves allocate nothing, and the queries are allocation-free (a test).

Found while testing P0 under `AffineBox`, a periodic brick as one self-glued patch:

- **The primary of a wrap's corner.** Where a point's copies across the wrap differ, as
  they do in a metric that is not periodic (Kerr-Schild), the point where `2ᴰ` copies meet
  takes another copy as its unified value across a self-glued patch than across a periodic
  brick (in 3D the copies are equal on both, the unified value one of them in each; on a
  brick the copy at the high corner). Not a difference of this package's; the test holds
  every copy's tendency before `unify!(du)` there, and the unified `du` where the copies
  agree.
- **AMR-20.** TreeAMR 0.3.3 leaves the ghosts beyond three glued faces at once unfilled
  under `glue = :copy`, neither filling nor refusing them: `NaN` in the vertex metric
  `Mv` at the wrapped patch's eight corners, 8 × 4³ points of 16 variables, which the
  eight owned corner cells' metric gradient reads, falling back to the multilinear
  interpolant. Asked as AMR-20, wanted; the test leaves those out and counts them.

Proposed by step 23 (each **(proposed)** in `CODE.md`):

- **`Mapped`'s queries on a non-affine patch return `NaN` until P1**, and every constructor
  that takes a layout refuses a forest with a block on one (`check_geometry`), rather than
  computing positions or Jacobians there now: the plan gives those to step 24, with its
  tests.
- **One `s₀` for a layout**: the scale of its affine patches, which must all share it
  (`layout_scale` refuses otherwise), so that `J = I` on every affine patch.
- **P0 runs on forests that glue every face**: an outer face is refused, since its hooks
  would read TreeAMR's logical positions (step 24) and the outer faces of a forest of patches
  are step 26's. `outer_faces` on a forest of patches is written already, a face outer where
  `neighbor_keys` finds no block across it, every entry `false` under the refusal; step 26
  adds `kinked_faces`.
- **A case on a layout**: `MHDCase(…; layout)` and `MHDCase(case; layout)`; `evolve!`
  builds `layout_forest`, the case's roots and extents do not make the mesh, `periodic =
  true` says the case has no hooks, and `refine`, `maxlevel > 0`, `checkpoint` and
  `restart` are refused with a layout until P5.
- **Neutrinos on a layout are refused until P7**: M0 needs outer faces.
- **The queries' form** `(geom, patches, o, h, n, Val(C), b)`, `patches` a kernel argument
  of its own beside `geom` (`nothing` on a brick), as `PLAN.md` asked, rather than a
  provider that carries the device array; in P0 the kernels ask for positions only.

**2026-12-02, step 24: the mapped cells (rung P1a).** Built: `Mapped`'s queries off an
affine patch, from the mesh's vertices through `chart_map` (the chord; the vector area,
half the cross product of the face's diagonals; the trilinear cell's volume, `(1/3) Σ x̄_f
· 𝐒_f`, exact since `∫ x · d𝐒` over a bilinear face is `x̄ · 𝐒`) and `J`, `K`, `𝒥` from
`chart_jacobian`, replacing step 23's `NaN` placeholders; `brick_block`, the per-block
branch every mapped kernel takes, keeping the brick's arithmetic on a brick and an affine
patch; the covector forms of `physical_flux`, `light_cone`, `fluid_speeds` and
`riemann_flux`; the flux through `n_a = s_p 𝐒_a`, the divergence over `V h`, the time step
from the light cone of `∇ζ^a`, `VertexMetric`'s gradient contracted with `K`; the initial
cells (and the interior's) as the `|𝒥|`-weighted Gauss average over the mapped cell; the
totals `Σ V hᴰ` (`cell_weighted`); `MappedBoundary` for the hooks; the host diagnostics'
positions through the provider. Tests: `test/helpers/wavy_box.jl`, `WavyBox`, and
`test/mapped_cells_tests.jl`.

Measured (`test/mapped_cells_tests.jl`, the laptop, then the suite on Trillium):

- **The geometry is the mesh's.** On the wavy box (`ε = 0.04`, 16² and 16³ cells) a
  cell's six areas sum to zero within 4 eps of an area, and the volumes sum to the box's
  volume to rounding; on the seven-patch ball's three left-handed shells `s_p = −1`, every
  `n_a` along `+ζ^a` and every volume positive.
- **The brick through the mapped arithmetic.** With `ε = 0` the wavy box is the brick
  under the scale `1/2`, run through the non-affine branch: `du`, the rate and the totals
  equal the brick's to the bit in 2D and 3D (in a boosted Minkowski metric), every area
  and volume a power of two.
- **Free-stream preservation.** A uniform flow (`v = (0.3, −0.2, 0.1)`) through the wavy
  box to `t = 1/4` changes no cell variable at all, in 2D (38 steps) and in 3D in a
  boosted Minkowski metric (56 steps); with TreeMultiPatch's `patch_frame` at the faces'
  and cells' centres instead (the negative control) it drifts 1.8e−2 and 3.3e−2 of the
  variables' scales. The wavy map needed different wavenumbers along the axes (`m = (1, 2,
  1)`): with equal ones the analytic frame's areas sampled at the faces' centres close a
  cell to `O(h⁴)` by the symmetry of the mixed derivatives, and the control drifted at
  rounding.
- **The order.** The entropy and sound waves along the diagonal (`A = 1/10` and `10⁻⁵`),
  the unlimited centred slope (`:none`), L1 errors of `√γ D` against the exact solution:
  in 2D on 16², 32², 64² to `t = 1/2` the entropy wave's rates 2.88, 2.92 on the brick and
  1.79, 2.64 on the wavy mesh, the sound wave's 2.33, 2.14 and 2.20, 2.23; in 3D from 16³
  to 32³ to `t = 1/4`, 2.91 and 2.12, 2.43 and 2.05. Under PPM the sound wave on the wavy
  mesh was pre-asymptotic, 1.60 and 1.68 on to 64², 1.92 on to 128² (PPM's clipping at the
  extrema), so the test takes `:none`; the brick's own PPM rates were 2.00 and 2.08.
  The wavy mesh's errors are 2–7 times the brick's, at twice the steps (its smallest cells
  bind `Δt`).
- **The totals** drift 0.02–0.33 ulp of their largest scale a step.
- **The vertex metric's gradient** in Kerr-Schild (`M = 1/10`) on the wavy box `[1, 2] ×
  [0, 1]²`, at the cells whose stencils read only owned vertices off the block faces:
  3.8e−3, 4.2e−4 and 3.1e−5 of `∂g ≈ 0.1` at `N = 10`, 20, 40, rates 3.17 and 3.75.

- **The cost, a smoke measurement** (the laptop, one thread, 16³ cells in 8 blocks, the
  plane wave, PPM): a right-hand side on the wavy box 19.6 ms against the brick's 11.0
  ms, the mapped geometry recomputed at every face and cell (four maps a face, eight a
  cell, a Jacobian for the handedness); 0.72 against 0.51 ms on 16² cells. A right-hand
  side allocates 135472 bytes against 116336 (67952 and 53696 in 2D), the launches' two
  arguments more and the volume-weighted copies, the same for `ε = 0`: nothing per cell.
  Stored against recomputed geometry stays **(open)** for P5's measurement.

**Tiered after review** (asked by the reviewer: the file took 419 s at one thread on
Trillium, against `CLAUDE.md`'s "under about a minute a file"). Its testsets' times on the
laptop (aarch64, one thread, compilation included, in a fresh process): the geometry 4.4
and 3.9 s (2D, 3D), the left-handed shells 0.3 s, the brick through the mapped arithmetic
24.8 and 22.5 s, the uniform flow 37.4 and 46.7 s, the waves 64.5 s (2D) and 174.7 s (3D),
the vertex metric 1.3 s, the refusals 1.1 s. The 2D waves, and the 3D brick and uniform
flow (split from their `for D in (2, 3)` testsets into a 2D one in every tier and a 3D
one), joined the 3D waves in the full tier; nothing they run changed. The 2D uniform flow
now runs in the boosted Minkowski metric too, the provider type the brick testset compiles
for (47 s in flat space before, 37 s now; still 0 drift, the control 1.8e−2). The file:
74 s in the quick tier (4437 tests, four left out), 383 s in the full (4455). The quick tier of the
whole suite at one thread with `--check-bounds=yes` on Trillium (job 3007792): 43359 tests
passing and 20 left out, 26m53s; this file 73 s of it.

Found: **a closure that boxed.** The first suite on Trillium (job 3007304) failed at
`mapped_cells_tests.jl`'s `import EntropyEOS`, which the test environment does not have
(fixed in 6d4d51b), and `bin/bitwise_compare.jl` there held every array of the four cases
to `main` bit for bit but found the Cowling star's right-hand side with the vertex metric
allocating 57610304 bytes against 4361296: `VertexMetric`'s gradient contracted its
logical derivatives with `K` through a closure over variables assigned twice, which Julia
boxes on every path, the brick's included. A function now, and the initial cell average's
two closures likewise; the tests hold `metric_gradient` and `case_cell_average` to zero
allocations.

Found: **AMR-21.** A hook on a forest of patches maps TreeAMR's logical position through
the atlas, which needs the ghost's patch; TreeAMR 0.3.3 hands it to the hooks that set a
ghost outright (`WithPatch`) but refuses `Relative(WithPatch(f))`, so the potentials'
relative hook, which every case whose potential depends on `t` takes, has no form on a
layout. Asked as AMR-21 (wanted): no hook runs on a layout before P2, and a static
potential's absolute hook takes the patch today. Also found: refining one root of a 2 × 2
self-glued patch refines all four (TreeAMR's balance across the wrap), so the refusal
test refines one root of 4 × 4.

Proposed by step 24 (each **(proposed)** in `CODE.md`):

- **A field on a non-affine patch is refused until P1b** (`check_mapped_fields`): a
  background `𝔅̄ ≠ 0` at `MHDProblem`, a nonzero potential or electric field at the initial
  data. With `B = E = 0` and no potential, the fields' half computes zeros on any mesh, so
  the cells' scheme is exact without step 25's arithmetic.
- **A non-affine patch's leaves at one level** (`check_geometry`), rather than letting a
  coarse-fine face inside a curved patch run the brick's flux correction.
- **The Riemann solver's dissipation on `U_R − U_L`**, with the light cone of the face's
  covector: the logical system's HLLE with one `V` at the face, which cancels.
  `CODE.md` had "the speeds `…/V` and the dissipation on `V U`"; with the two cells'
  volumes in the jump a uniform state would be dissipated, so the text now says which
  `V`, and that it cancels.
- **The time step from `K` at the cell's centre**, the light cone of `∇ζ^a`, rather than
  the faces' `n_a/V`, `O(h²)` apart.
- **The initial `U` as the curved cell's `|𝒥|`-weighted mean** (`3ᴰ` Gauss points mapped,
  normalized by their own weights, so a uniform state is its own average bit for bit),
  while `V` is the trilinear cell's.
- **The hooks on a layout through `WithPatch`** (`MappedBoundary`), the relative potential
  hook refused until AMR-21.

**2026-12-03, step 25: the mapped fields (rung P1b).** Built: the fields' half of the
scheme on a non-affine patch, each kernel branching on `brick_block` so that the brick and
an affine patch keep their arithmetic: the background's flux `𝐒_d · 𝔅̄` through each face
(`curl_kernel!`); the cell's Cartesian field from its faces (`cell_field`, through
`cell_face_areas`, the cell's six areas from its eight mapped vertices), in the recovery,
the ghosts' `P`, the stage solve, the reset and the two-phase recovery's first pass; the
face state's normal field moved along `J_d` to the face's own flux (`face_state`'s mapped
method); the electromotive force in the edge's frame (`edge_frame`, `uct_hll_emf`'s mapped
method, `edge_pair_mapped`); the gauge's `β^a = K^a β` at the vertex and its flux of `|𝒥|
Φ̃` with `γ^{ab} = K^a K^b γ^{ij}` (`gauge_potential`'s and `gauge_flux`'s mapped methods);
the charge through the cell's own faces (`charge_kernel!`); the initial `A_d` at the
straight edge's midpoint contracted with the chord (`case_potential`); the potentials'
points weighted by `|𝒥|` in `l1_errors` (`point_weighted`), `outside_l1` and `field_l1`,
and the cells' `V` in `cell_profile` and the field diagnostics. `check_mapped_fields` and
its refusal are gone. `oblique_case` takes three directions. Tests:
`test/mapped_fields_tests.jl`; `helpers/wavy_box.jl`'s negative control reads the analytic
tangent at an edge and the analytic areas in a cell's field too.

Measured (`test/mapped_fields_tests.jl`, the laptop, one thread; then the suite on
Trillium, "The test suite"):

- **A uniform state with a uniform field stays uniform.** The flow `v = (0.3, −0.2, 0)`
  (`0.1` along `z` in 3D) through the background `𝔅̄ = (0.3, −0.2, 0.25)` under
  `IdealConductor`, in a boosted Minkowski metric, to `t = 1/4`: the cells change by 2.2e−16
  (2D, 38 steps) and 3.2e−16 (3D, 56) of the state's largest value, the owned faces' `𝔅` by
  4.2e−16 and 4.3e−16, `∇·𝔅` 3.2e−16 and 5.9e−16, the totals not at all; with the analytic
  frame at the faces', cells' and edges' centres (the negative control) the cells drift
  1.1e−2 and 9.8e−3, `∇·𝔅` 3.2e−3 and 3.3e−3.
- **The forms the design first wrote do not hold it.** Each was measured before it was
  replaced: the cell's field `J 𝔅̄/𝒥` with `J` at the centre is 1.9e−2 and 2.8e−2 off a
  uniform field on 16² and 16³ cells, where `M⁻¹ 𝔅̄` (the mean face areas) is 1.7e−16 off;
  the electromotive force's `β^a = K^a β` with `K` from `J` at the edge leaves the shift's
  term `O(h²)` off the Cartesian one along the chord, which the edge frame (`J` with its
  column along the edge the chord) makes exact; the face-normal fields' reconstructed jump
  at an edge is the faces' areas' variation for a uniform field, which the upwind term
  would dissipate; and the charge from each neighbour's own `n_a` does not close a cell,
  so a uniform `𝔈` had a charge of `O(h²)` and Ampère's `q v` term stirred the flow.
- **A uniform field's potential by the chord.** `½ 𝔅₀ × x` (in 2D `A_z` for the in-plane
  components) at the straight edges' midpoints contracted with their chords gives every
  face away from the wrap the flux `𝐒 · 𝔅₀` to 5.6e−16 (2D) and 4.2e−16 (3D), by Stokes'
  theorem.
- **The brick through the mapped arithmetic, with a field.** `ε = 0` on the box `[0,
  √2]²` and `[0, √3]³` (the scale `√2/2`, `√3/2`, not powers of two) under the oblique
  Alfvén wave in a boosted Minkowski metric: `du` the brick's to 1.2e−14 and 3.7e−14 of its
  scale, the potentials' scaled by the chord; the totals to 1.4 and 12.7 eps of the largest
  scale (in 3D `Σ V hᴰ D` 57 eps of its own: the vertices' positions round at `eps |x|`,
  the cells' volumes at about `16 eps`, alike in every cell).
- **The waves**, along the diagonal (`oblique_case`, now in 3D too, on `[0, √3]³`), MC,
  against the exact solution. The vacuum EM wave to `t = 1/4` on 16²–64²: `S_x` 1.83, 1.76
  on the brick and 1.67, 1.99 on the wavy mesh, `τ` 1.83, 1.76 and 1.68, 1.93, `𝔈ˣ` 1.74,
  1.83 and 1.93, 2.12, `𝔈ᶻ` 1.99, 1.95 and 2.15, 2.13. The Alfvén wave to an eighth of its
  period: `S_x` 1.97, 2.45 and 1.98, 2.31, `S_z` 2.27, 2.20 and 2.02, 2.52, `τ` 1.44, 2.09
  and 1.57, 2.08. From 16³ to 32³ (the EM wave to `1/8`, the Alfvén wave to `1/16` of its
  period): EM `S_x` 1.69 and 1.84, `τ` 1.77 and 1.78, `𝔈ˣ` 1.82 and 2.10, `𝔈ᶻ` 1.82 and
  1.91; Alfvén `S_x` 2.25 and 2.11, `S_z` 2.25 and 2.18, `τ` 2.42 and 1.88. The wavy mesh's
  errors are 1.4–4 times the brick's; the totals 0.13–2.6 ulp a step; `∇·𝔅` below 5.4e−16
  after every step.
- **The resistive tube** (`resistive_tube_case`'s states, `σ = 10`, made periodic with its
  left state on `[1/4, 3/4]`) to `t = 1/5`, MC, against a 1D brick run on 1024 cells
  interpolated to each cell's centre: from 16 to 64 cells, over the range, `D` 0.55 on the
  1D brick and 0.57 on the wavy mesh (2D), `S_x` 0.48 and 0.50, `τ` 0.63 and 0.74, `𝔈ᶻ`
  0.58 and 0.55; from 16³ to 32³, `D` 0.61 and 0.39, `S_x` 0.28 and 0.31, `τ` 0.51 and 0.66,
  `𝔈ᶻ` 0.77 and 0.46; the wavy errors 0.91–1.28 times the brick's. Between neighbouring
  resolutions the rates scatter from 0.28 to 0.82, on both meshes. Every stage resistive,
  none falling back.
- **P0 still holds.** `bin/bitwise_compare.jl` against step 24 (9ce49dc) on the laptop:
  every `du` and state of the four cases equal to the bit, a right-hand side allocating
  the same bytes (97168, 122096, 2208528, 2691136 on aarch64): the curl's and the charge's
  new `origins` argument is `nothing` on the brick. On Trillium, in the suite's job
  (3008060, AMD EPYC 9655, the same CPU type as step 24's job 3007392), against `main`
  (6c692ba): every `du` and state of the four cases equal to the bit, and a right-hand
  side allocating 183200, 285696, 4362304 and 4989104 bytes (Balsara 1, the rotor, the
  Cowling star with the vertex metric, the star with M0's neutrinos), step 24's bytes on
  Trillium to the byte; `main` 183200, 285696, 4361296 and 4989104, the vertex metric's
  1008 bytes more since P1a.

**The tests' bounds, set before the measurement and changed after it** (this step's own
assertions, before any commit): the wave rates had been asserted at 1.6 on every pair of
resolutions, which the brick's own Alfvén `τ` misses from 16² to 32² (1.44): now every rate
of both meshes at least 1.4 and the finest pair's at least 1.6. The tube's rates had been
asserted at 0.45 between neighbours, which the brick itself misses (0.28 for `S_x`, 0.38
for `𝔈ᶻ`): now the rate over the whole range at least 0.25 on both meshes, within 0.15 of
the brick's in 2D, and the errors within 1.5 times the brick's at each resolution. The
brick-through totals had been asserted at 16 eps of each total, which `D`'s misses in 3D
(57 eps, above): now 16 eps of the largest. The uniform state's drift had been taken per
variable, relative to the variable's own largest value, which for `S_z` in 2D is itself
rounding: now relative to the state's largest; and the faces' `𝔅` at the owned faces,
since in 3D the curl at the ghosts beyond three glued faces reads ghosts AMR-20 leaves
unfilled. A 3D tube to `t = 1/10`, tried to save time, fell at 0.24 for the wavy mesh's
`D` from 16³ (errors 1.07 times the brick's at 32³) and was put back to `t = 1/5`.

**Tiered**: the pointwise checks, the uniform field's faces and cell field (2D and 3D), the
2D uniform state and the 2D brick through the mapped arithmetic in every tier; the 3D
uniform state and brick, and the waves and the tube in 2D and 3D, in the full tier. On the
laptop (one thread, compilation included): 4.2, 6.2, 3.9, 59.5 and 10.3 s in every tier
(84 s), and 112, 10.5, 108, 255, 58 and 235 s more in the full (13 min).

**The cost, found after the suite on Trillium** (`test/mapped_cells_tests.jl`, whose
runs have `B = E = 0`, went from 419 to 850 s at one thread, the suite from 37 to 58
min). A right-hand side on the laptop (one thread, the best of 21 after warm-up, 2 × 2
roots of `N = 8`, PPM, a boosted Minkowski metric, the sound wave, with a field the
background `(0.3, −0.2, 0.25)` and a sinusoidal potential), the brick against the wavy
box (`ε = 0.04`), in ms:

| | 2D brick | 2D wavy, `B = 0` | 2D wavy, field | 3D brick | 3D wavy, `B = 0` | 3D wavy, field |
|---|---|---|---|---|---|---|
| step 24 (9ce49dc) | 0.77 | 0.95 | refused | 15.9 | 23.3 | refused |
| step 25 (8266ba5) | 0.74 | 1.89 | 2.05 | 15.7 | 71.7 | 72.9 |
| after the fix | 0.77 | 1.12 | 1.72 | 16.7 | 28.5 | 51.7 |

(the brick with a field 0.79 and 16.8 ms at step 24, 0.79–0.90 and 17.6–17.7 since; the
brick's code is the same, and the spread is the laptop's). The 3D wavy
box's phases at step 25 against step 24, `B = 0`: the curl 5.1 against 0.05, the
primitives' fill 12.6 against 1.9, the fluxes 11.4 against 9.5, the electromotive force
20.5 against 3.3, the tendencies 17.5 against 6.3. The profile put half the time in the
wavy map's sines and nearly a third in `chart_jacobian`, from three causes:

- **The test layout's Jacobian** (`helpers/wavy_box.jl`) evaluated `∂φ/∂u_a`, three sines
  and cosines, for each of its `D²` entries: 160 ns a call against the map's 17. Each
  axis's sine and cosine once now, 29 ns, the same numbers bit for bit at every point
  tried. Every `J`, `K` and `𝒥` the gauge, the fluxes and the edges' frames ask for, and
  the handedness `s_p` behind every `n_a` and `V`, got cheaper: 3D `B = 0` 71.7 → 53.8 ms.
- **The same vertices mapped several times in one stencil.** The charge took each of its
  six faces' `n_a` through `face_normal` and its volume through `cell_volume`, 32 maps and
  7 Jacobians a cell for its 8 vertices; the electromotive force's reconstruction of the
  face-normal fields took each of its 2 × 6 faces through `face_area`, 48 maps an edge
  for 28 vertices. Two queries now map a stencil's vertices once, each bit for bit the
  face-by-face numbers (tested): `cell_geometry` (the six areas, `s_p` and `V`; 8 maps
  and 1 Jacobian) and `face_row_areas` (the row of faces along the transverse axis).
- **The fields' arithmetic on no field.** With `𝔅̄ = 0` the curl mapped every stored face
  to add `𝐒 · 0`, the cell's field mapped its 8 vertices to invert `M` on `𝔅̄ = 0`, and
  the electromotive force mapped its 28 vertices to subtract `𝐒 · B★` with `B★ = 0`. A
  zero background now reaches the curl as its component alone (the brick's launch), and
  `cell_field` and the stencil's areas return at once on a zero field: outside a star's
  field as well as on the wavy box with `B = 0`.

The brick and an affine patch are untouched: `bin/bitwise_compare.jl` against `main`
(6c692ba) on the laptop, every `du` and state of the four cases equal to the bit, a
right-hand side allocating 97168, 122096, 2208528 and 2691136 bytes, step 25's. On the
wavy box every `du` is step 25's to the bit with `B = 0`; with a field only `Φ̃`'s
differs, by at most 5.0e−16 (1182 of its numbers in 3D): the Jacobians are the same
numbers standalone at every edge's midpoint, but inlined into the gauge's kernels they
compile to other roundings — the old layout alone, with `chart_jacobian` not inlined,
moves the same `du` by as much. Every assertion of the three files holds unchanged, and
every number their logs print is step 25's above. The files on the laptop (one thread,
full tier, compilation included, in one process): `mapped_cells_tests.jl` 385 s at step
24, 833 s at step 25, 415 s now; `mapped_fields_tests.jl` 595 s (13 min in the full
tier and 84 s in every tier before); `geometry_tests.jl` 91 s.

What is left bears on stored against recomputed geometry (**(open)**, P5's): with a
field the 3D wavy box's right-hand side is 2.9 times the brick's, against 1.7 with none,
and its electromotive force (17.1 ms, the brick's 3.2: 28 maps an edge), the curl (5.2
against 0.05: 4 maps a stored face) and the primitives' fill (6.8 against 1.8: 8 maps a
ghost cell's field) are the geometry recomputed, which stored areas would replace by
reads; the wavy map is three sines a point, and the balls' maps are their own cost.

Proposed by step 25 (each **(proposed)** in `CODE.md`, "The scheme on a mapped patch"):

- **The cell's field from the inverse of its mean face areas**, `M⁻¹ 𝔅̄`, rather than `J
  𝔅̄/𝒥` at the cell's centre (`CODE.md`'s first text): a uniform field exact.
- **The electromotive force in the edge's frame**, `J` with its column along the edge
  replaced by the chord, `β^a = K̃^a β` and the light cones of `K̃^a`, rather than `J` and
  `K` at the edge's midpoint: a uniform field's shift term exact.
- **The face-normal fields reconstructed as their departure** from the flux of the four
  cells' mean field, which the frame's areas add back: no jump, so no dissipation, for a
  uniform field on cells of unequal size (the Riemann solver's reasoning of step 24).
- **The charge through the cell's own faces**, the faces' means of `𝔈`, rather than each
  neighbour's `𝔈` with its own `n_a`: zero for a uniform `𝔈`.
- **The initial `A_d` at the straight edge's midpoint** (the mean of its two mapped
  vertices), which "the edge's midpoint" had left open: a linear potential exact.
- **A potential's point weighted by `|𝒥|`** in the volume integrals and means over the
  potentials (`point_weight`).

**2026-12-03, step 26: the annulus (rung P2).** Built: a layout's unglued face is an
outer face. `check_geometry` no longer refuses it (steps 23–25 did, every layout's forest
glued on every face); `outer_faces` on a forest of patches, step 23's through
`neighbor_keys`, now has true entries, which `wall_rates!` reads; `kinked_faces` beside it
(uploaded as the problem's `kinked`, `nothing` on a brick, read by nothing until step 28);
`has_outer_face`, with which `MHDProblem` and `VertexMetricSet` refuse a layout's forest
with an outer face and no hooks, as they refuse a brick that is not periodic; the vertex
metric's `boundary` provider at the mapped position (`metric_boundary`); `OpticalDepth` on
a non-affine patch refused until P7. Nothing upstream was needed: TreeAMR 0.3.3 builds
and unifies every set of the scheme on `PolarAnnulus(1, 2, (4, 2))` under `glue = :copy`,
its fills reaching the walls' ghosts through `WithPatch` with the ghost's own patch, as
the plan's check of 2026-12-02 had found for sets filled with ones. Tests:
`test/annulus_tests.jl`.

Measured (`test/annulus_tests.jl`, the laptop, aarch64, one thread):

- **The geometry beyond the walls and at a glue.** TreeMultiPatch continues the annulus's
  map past its circles (`r = r₀ + r′ ξ₂`); every stored cell's areas close it to 1.6e−16
  of an area and its volume is positive, at radii from 0.844 to 2.156, each cell's centre
  on the continued map to 4 ulp. The 64 faces on the four glues have one area from both
  patches to 6.1e−17 (patch `p`'s high face at `θ′ n₁ = π/2`, whose cosine is 6e−17, and
  patch `p + 1`'s low face at 0). No face of the annulus is kinked; every block of the
  seven-patch ball has one, exactly where the block across lies on another patch.
- **An open affine box is the brick.** The rotor (32², MC, Dirichlet hooks at every face,
  its zero potential declared static) on `AffineBox(…; wraps = false)` against the brick,
  to `t = 1/20`: the outer faces, the state, a right-hand side and the totals bit for bit
  (64² in the first version, the same).
- **A uniform state with a uniform field** (`𝔅̄ = (0.3, −0.2, 0.25)`, `v = 0.4 𝔅̄/|𝔅̄|`,
  so `E = 0` and the potential static) through both circles, to `t = 1/4`, MC: the cells
  change by 7.2e−16 of the state's largest value in 25 steps, the faces' `𝔅` by 2.0e−16,
  `∇·𝔅` below 3.8e−16 after every step, the totals by 0 (2.0e−16 of their scales on
  Trillium); every state unified.
- **Every glued face cancels.** After one right-hand side, `Σ V hᴰ du` of `D, S_i, τ, DYₑ,
  Ds` against the flux through the circles: 1.8e−16 and 2.9e−16 of the largest flux on the
  rotor (at `t = 0` and `1/50`), 5.0e−15 and 6.5e−15 on the uniform state, 2.4e−15 on the
  rotor at `t = 1/5` (`N = 16`). Without the unify (`fixup = false`) the two copies of a
  glued face's flux agree to 1.7e−16 of the largest, and of an edge's electromotive force to
  1.0e−16 of `|𝔅̄|`; with it they are one number.
- **The plane waves across the ring**, `k = (π/2)(1, 1)` (one period over `[−2, 2]²`), to
  `t = 1/2`, `:none`, L1 of `√γ D` against the exact solution: on the annulus of `(2R, R)`
  roots a patch (512, 2048, 8192 cells) the entropy wave 2.29e−4, 3.82e−5, 7.32e−6, rates
  2.58, 2.38, and the sound wave 3.41e−8, 8.49e−9, 2.17e−9, rates 2.01, 1.97; on the
  periodic brick `[−2, 2]²` of 1024 to 16384 cells 2.91, 2.78 and 2.14, 2.04, its errors
  2.2–3.7 times smaller. An earlier wavenumber, `(π/√2)(1, 1)`, which the periodic brick
  does not fit, gave 2.78, 2.62 and 2.25, 2.09 on the annulus.
- **The rotor off-centre.** `magnetic_rotor_case` twice its size (radius `1/5`, `Ω` halved),
  centred at `(0, 3/2)` on the glue between the first two patches, on 64 × 32 cells a patch,
  to `t = 1/5`: 41 steps, no reset, `D` from 0.9989 to 12.92, `∇·𝔅` below 2.1e−16 and
  every state unified after every step. Against the same rotor on the brick `[−1/2, 1/2] ×
  [1, 2]`, interpolated bilinearly to the annulus's cells within `0.4` of the centre, the
  L1 difference of `D` relative to its departure from 1: 0.11 against the brick's `32²`
  cells (a similar spacing), 0.30 against `64²` and 0.43 against `128²`; at twice the
  annulus's resolution (`N = 32`, measured once) 0.047 against `64²` and 0.25 against
  `128²`. The rotor's own error at these spacings is larger than the two meshes'
  difference, which shrinks with them.
- **The totals of the rotor are not conserved to rounding over the run**, and the test does
  not claim it: the numerical domain of dependence reaches the circles ahead of the
  physical fronts, changing cells 0.53 from the centre by more than 1e−12 by `t = 1/40`,
  and the walls' fluxes then move the totals, 3.1e−16 of their scales at `t = 1/40`,
  1.2e−11 at `1/10` and 3.1e−7 at `1/5` (the brick of `64²` cells 1.2e−11 at `1/5`). The
  per-right-hand-side budget above is the claim: what crosses a glue is what the circles
  do not see.

Found: **the tests' "boosted Minkowski metric" is Minkowski.** `boost(Minkowski(), v)` is
the Minkowski metric again, a Lorentz boost of flat space being an isometry: at `t = 0.3`,
`x = (0.5, 0.2, 0.1)` its `β` is 6e−18 and `γ − I` 6e−17. The comments of steps 23–25's
tests (`geometry_tests.jl`, `mapped_cells_tests.jl`, `mapped_fields_tests.jl`) call it
"uniform, with a shift and a non-trivial `γ_ij`"; their runs went through the `Analytic`
provider's code path with a shift of rounding. Not changed here; a metric with a uniform
shift for those tests is the reviewer's call. The annulus's uniform state runs in flat
space: with a shift `β` not along `𝔅`, `A` grows as `−t β × 𝔅`, a potential that moves,
which waits for AMR-21.

**The tests' bound changed after measuring** (before any commit): the budget of a right-hand
side had been asserted at 64 eps of the largest flux through the circles, which the rotor
missed, 2.4e−14 and 3.2e−14: its interior fluxes are about a hundred times its walls', and
the sum cancels each face's flux against its neighbour's, so its rounding is the largest
flux's through any face. Now relative to that, the same 64 eps (1.8e−16 and 2.9e−16 measured).
The deviation of the electromotive force's copies had been relative to its own largest value,
which on the uniform state, a flow along the field, is itself rounding (0.36 of it): now
relative to `|𝔅̄|` where that is larger.

Proposed by step 26 (each **(proposed)** in `CODE.md`):

- **A kinked face** is a glued face across which the grid does not continue node on node,
  `chart_aligned` not `true` along every dimension between the two patches (a layout without
  the method aligned only with itself, TreeAMR's rule), decided from the patches of the
  blocks across rather than from the block's position in its patch, which `CODE.md` had said
  and which cannot tell the annulus's smooth glue from a kinked one.
- **The annulus's inner circle is Dirichlet**, under the case's hooks like the outer one,
  rather than a solid wall: TreeMultiPatch's `reflecting` face kind at `r₀` mirrors a
  variable with a fixed parity, which a Cartesian vector on a curved wall does not have. The
  plan's "a wall inside and the hook outside" is read as the potentials' prescribed walls at
  the inner circle and the hook's ghosts beyond the outer one, both Dirichlet.

**Tiered**: the geometry, the open affine box, the uniform state, the hooks and the budget
in every tier; the plane waves and the rotor in the full tier. On the laptop (one thread,
standalone, compilation included) 6.5, 28.9, 22.3, 3.1 and 18.0 s (80 s), and 52.6 and
13.6 s more in the full tier; the open affine box was first run on 64² cells and the hooks'
refusal through `evolve!` (86 s in every tier), cut before the final suite. In the suite on
Trillium (job 3008830) the file took 135, 110 and 150 s in the full tier (one thread, four,
bounds checks) and 70 s in the quick tier with bounds checks.

Waiting: **AMR-21.** Every case on the annulus declares its potential static; the EM and
Alfvén waves across the ring, whose potentials move, wait for the relative hook handed the
patch.

**2026-12-03, a real shift in the mapped tests.** Step 26 found that steps 23–25's
"boosted Minkowski metric" is Minkowski's metric (above), so the mapped scheme's shift and
`γ_ij` terms had never run on a non-affine patch: the edge frame's `β^a = K^a_i β^i`, which
step 25 says makes a uniform field's electromotive force exact, `ψ = αΦ − β^a A_a`, the
`γ^{ab}` of the `Φ̃` equation, a covector's light cone with `βⁱnᵢ`, and the shift in the
covector flux. They now run in flat spacetime in linear coordinates,
`test/helpers/linear_minkowski.jl`: `t̂ = α t`, `x̂ = Λ(x + β t)` with `Λ` not orthogonal,
so that the four-metric is a constant matrix with the lapse `α = 0.8`, the shift `β = (0.2,
0.15, −0.1)` (`|β| = 0.27`) and `γ = ΛᵀΛ` (diagonal 1.2425, 0.89, 1.175, off-diagonal 0.1,
0.2425, 0.035, eigenvalues 0.86–1.47, `√γ = 1.1115`), and every derivative zero; a uniform
state is still an exact solution. Every claim held, with no change to `src/`; on the
laptop, one thread, before and after:

- **The uniform flow** (`mapped_cells_tests.jl`, to `t = 1/4`): the mesh's drift 0 → 6.7e−16
  in 2D (38 steps) and 0 → 0 in 3D (56 → 57 steps), under the bound of 4 eps; the analytic
  frame's 1.8e−2 → 1.5e−2 and 3.3e−2 → 2.0e−2; the totals 0 in both.
- **The uniform state with a uniform field** (`mapped_fields_tests.jl`): the cells 2.2e−16
  → 1.9e−16 (2D) and 3.2e−16 → 1.8e−16 (3D), the faces' `𝔅` 4.2e−16 → 2.1e−16 and 4.3e−16
  → 7.5e−16, `∇·𝔅` 3.2e−16 and 6.4e−16 unchanged, the totals 0 and 0 → 1.3e−16; the
  analytic frame's cells 1.1e−2 → 7.8e−3 and 9.8e−3 → 8.3e−3, `∇·𝔅` 3.2e−3 and 3.3e−3.
- **The brick through the mapped arithmetic**: without a field still equal to the bit in
  2D and 3D; with a field (the oblique Alfvén wave) `du` 1.2e−14 → 3.0e−14 and 3.7e−14 →
  3.9e−14 of its scale (bound 5.7e−14), the totals 1.4 → 0.18 and 12.7 → 6.4 eps of the
  largest scale.
- **The geometry provider** (`geometry_tests.jl`): the 3D brick under a one-patch affine
  atlas has the brick's `du`, `Δt`, totals and run (3 steps) bit for bit in the new
  metric.

**The vertex metric's testset stays in Minkowski's metric**, now `Minkowski()` itself: its
claim is the layout's fill and interpolation bit for bit, with the eight cells whose
gradient reads AMR-20's unfilled corners left out and their count asserted. In the new
metric the count was 36 cells, and 25, 6 and 32 edges of the three `A`s, differing by
rounding (the cells' `du` by 6e−14 of its scale), all beside the corners: a point whose
width-4 interpolant reads an unfilled corner falls back to width 2 (`admissible_adm` is
`false` on a NaN), and the two interpolants of a constant agree to the bit for `η`'s zeros
and ones but not in general (1.2425 by 2 ulp under the width-4 weights). The count is a
sharp claim only where both are exact. Once AMR-20 fills the corners the testset compares
everything, and the metric can change.

The files' times on the laptop, each alone, one thread, compilation included: in the
quick tier, before → after, `geometry_tests.jl` 114 → 117 s, `mapped_cells_tests.jl` 75
→ 75 s and `mapped_fields_tests.jl` 57 → 57 s; in the full tier 123, 426 and 617 s.

**2026-12-03, step 27: the cube is the brick (rung P3).** Built: the glue orders of
"Across a glue" in the default operators, `default_ops_U`, `_W` and `_A` at `glue = 2` and
`default_ops_Φ` at 4, which a set that copies across its glue ignores; without them TreeAMR
0.3.3 refuses every set under `glue = :interpolate` ("needs the order of the interpolation
across a glue"), and the plan's check of 2026-12-02 had built its sets with its own
operators. No kernel changed. Tests: `test/cube_brick.jl` (the case, the problems and the
comparison) and `test/cube_brick_tests.jl`; a testset of `test/device_tests.jl`; the AMR-16
probe in `test/prerequisite_tests.jl`.

Measured (`test/cube_brick_tests.jl`, the laptop, aarch64, at one and four threads, the
same bits): on `SevenPatchBall(1, 4, (4, 1))` at `N = 8` (160 blocks, 64 in the cube) with
every set interpolated across its glues, against the brick `[−1, 1]³` of `4³` roots with
Dirichlet hooks on every face, both `:ppm`, the same case — `ρ`, `p`, `v`, `E` varying along
every axis, `Yₑ = 1/2`, the static potential `A = (sin(πy + 0.3), sin(πz + 0.7), sin(πx +
1.1))/10` with `Φ̃ = sin(π(x − z))/20` and the background `𝔅̄ = (0.3, −0.2, 0.25)`, the field
the curl's, `Constant(10)` — in Kerr-Schild (`M = 1/4`, `a = 0.15`) translated to `(6, 1,
1/2)`, off the ball:

- **The lattice.** Every cube block's first cell and spacing (`1/16`) are a brick block's to
  the bit, and the initial state is the brick's on all 64 (no number differs).
- **One right-hand side.** The 8 blocks whose stencils reach no glue have the brick's `du`
  bit for bit; 152461 numbers differ elsewhere in the cube, none deeper than 2.5 cells from
  its faces, so every point at least 3 cells in is equal: the reach of a right-hand side,
  PPM's three cells. A block "whose stencils reach no glue" is one whose stored points, its
  `G = 3` ghost layers included, lie inside the cube; on this ball that is the inner `2³`,
  exactly the cube blocks without a kinked face.
- **One step** of `Δt = 1/256` (the ball's CFL step 0.0065, the shells' light speed binding;
  the brick's 0.0083): every point at least 9 cells in is equal, the deepest that differs
  8.5 cells in (380507 numbers), three right-hand sides of SSP3(4,3,3)'s explicit part. In
  an exploratory run at `Δt = 0.0065` the deepest was 7.5, the difference at 8.5 rounding
  to the brick's bits there by chance; 9 cells is the stencils' reach. So the 8 blocks,
  which begin 8 cells in, are not all equal after a step, and the test claims the points.
- **Every ghost is written.** Under `:interpolate` the ghosts of the cube's corner blocks
  beyond three glued faces are interpolated in the shells: the primitives' NaN count per
  block after a right-hand side, 2744 (the one slot a ghost does not carry), is the brick's
  in all 160 blocks; `du` and the state after the step are finite everywhere on the ball,
  and every state is unified. AMR-20, found under `:copy` on a self-glued patch, does not
  arise here.
- **The cost** (the laptop, one thread): a right-hand side 0.64 s on the ball against 0.20
  s on the brick; the file 51 s in the quick tier (the build and compilation, 47.6 s, and
  the comparison) and 80 s in the full tier (the step 28.5 s more); at four threads 49 s.

Found: **the shells' ghosts reach into the cube's centre.** Refining the cube's central `2³`
roots on both meshes, to compare "the same leaves" across a coarse-fine face as well, was
refused by TreeAMR: a ghost of the shell over the cube's `−x` face, 0.3125 of its radial
root beyond its inner face, lies 0.94 inside the cube, in a refined leaf, and a set
interpolated across a glue needs every block within reach of the glue at one level. With
`m = 1` the shells' radial cells are about `3/8` long, so `G = 3` of them reach most of the
way to the centre of a cube of half-width 1. Not pursued (refinement on a ball is P5's); the
reach is recorded in `CODE.md`, "Refinement on a ball", for the boxes' margin.

Proposed by step 27 (each **(proposed)** in `CODE.md`):

- **The glue orders in the default operators**, `U` and `A_d` at 2 beside `W`'s 2 and `Φ̃`'s
  4 ("Across a glue"), rather than a refusal of a ball until P4: `U`'s ghosts are never
  filled across a glue (`W`'s are), and `A_d`'s fill beyond a kinked glue is wrong until
  AMR-16 whatever its order, and P4's from `W` after it.
- **The claim after a step is per point**, every point at least 9 cells from the cube's
  faces, rather than per block: on a ball the suite can afford, the blocks whose stencils
  reach no glue lie within a step's reach.

**2026-12-03, step 27 on a device: to the device's rounding (Erik).** The plan claimed the
cube's `du` bit for bit on a device too. The device tests on an H200 (Symmetry job 625485,
at ed8cadb; SimLaunch resolved Julia 1.14.0-beta2 there, not the floor) passed every
device-against-host comparison, 470 tests, and failed the cube against the brick, 3 of 6:
every number of the cube differed somewhere, the deepest 15.5 cells in, the cube's centre.
Diagnosed with the case of `test/cube_brick.jl` on an H200 and an H100 (Trillium job
1479171):

- **Rounding, not a fault.** In the 8 claimed blocks the initial state's cells already
  differed, 216 numbers by at most 4.4·10⁻¹⁶ (of values up to 2.4), though both meshes call
  `cell_average` at the same `point_x`; `du` by at most 3.0·10⁻¹⁴ in the cells (of up to
  3.0) and 4·10⁻¹⁷ in the potentials. Each mesh's device run departs from its host run by
  more, 5.7·10⁻¹³ in `du`.
- **The cause is the `fma` contraction, and only it.** With it switched off the device's
  numbers are the CPU's claims bit for bit: the initial state equal on the whole cube, the 8
  blocks' `du` equal, the deepest difference 2.5 cells in after a right-hand side and 8.5
  after a step, as on the CPU. The two meshes' kernels are compiled for different providers
  (`Mapped`'s per-block branch takes the brick's arithmetic, inlined into other code), and
  the contraction differs between them.
- **CUDA.jl 6.4.2 has no switch for it.** `JULIA_LLVM_ARGS=-nvptx-fma-level=0` and
  `LLVM.clopts` change nothing: GPUCompiler 2.26 compiles through the NVPTX back-end of
  `NVPTX_LLVM_Backend_jll` with `fma_contraction = true` written into the call; `ptxas`
  runs without `--fmad=false`, and fuses a plain `mul.f64` and `add.f64` itself; and
  CUDACore runs the compiler in the world it froze at `__init__` (`invoke_frozen`), so a
  method redefined after loading reaches `@device_code_ptx` but not the kernel launched.
  Switched off for the diagnostic only, by all three: `mcgen` re-evaluated with the flag
  false, `ptxas` given `--fmad=false`, the frozen world moved to the current one; a kernel
  `a*b + c` then compiles to `DMUL` and `DADD`.

Erik chose the claim to the device's rounding over bit for bit with the contraction
switched off, which would rest on CUDA.jl's internals: on a device the test bounds each
set's difference between the cube and the brick by the brick's own departure from its host
run in that set, and claims the 8 blocks and the reach of what exceeds it (`CODE.md`,
"Precision and devices" and rung P3). The CPU's claims stay bit for bit.

Measured at 313909d on an H100 (Trillium job 1479279, Julia 1.13.4, CUDA.jl 6.4.2, 24
threads): `test/device_tests.jl` passes whole, 476 of 476, in 35 minutes. After one
right-hand side the brick's device run departs from its host run by 9.0·10⁻¹⁴ in the
cells and 2.8–5.7·10⁻¹³ in the potentials; within that the 8 blocks agree, and 152401
numbers of the cube differ by more (168434 at all), the deepest 2.5 cells in, as on the
CPU. After one step the bounds are 1.7·10⁻¹³ in the cells and 1.1–2.2·10⁻¹⁵ in the
potentials, and the deepest number beyond them 7.5 cells in (365245 numbers). Trillium's
GPU `debug` partition allows one hour, so `jobs/device-tests.toml` runs there with `--queue
compute`.

**2026-12-07, AMR-16 on TreeAMR's tensor components (Erik).** AMR-16 asked for an
`AxisFamily`: `D` edge or face sets, member `d` the component along logical axis `d`, a
glue's axis map `σ` carrying member `e` onto `sign(σ[e])` times member `|σ[e]|`, under a
new `glue = :shared` at a kinked entry; and, as its last point, that TreeAMR refuse a lone
member at a glue that exchanges two axes. TreeAMR reviewed it on 2026-12-03 (its
`HISTORY.md`, "Domain and boundaries"): the sign rule is right for a vector, a matter flux
or a circulation, and wrong for a flux formed by Stokes' theorem, which needs the
orientation, and a family should not declare a parity per variable either. Erik answered
both with tensor types, which became TreeAMR's M24: every field a tensor with a rank,
index symmetries and a basis, a set's variables declared as its components, and what each
map does to them derived, an axial vector stored as the antisymmetric pair it is dual to
(`𝔅^x` as `𝔅_yz`), which transforms with no orientation of its own. TreeAMR released the
refusal in 0.3.5 (2026-12-03), for a set interpolated across its glues and a unify
schedule too, and M24 in 0.3.6 (2026-12-06), in the Cartesian basis only; the chart basis,
a field's components across more sets than a `RotationPair`, and what a glue does to
components it left for AMR-16 and AMR-17. Erik asked on 2026-12-07 for this package's plan
and AMR-16 to follow: AMR-16 is now the chart basis, a group of sets holding a field's
components, and a glue's signed permutation acting on them through `variable_action`
([AMR-16](#treeamr)); AMR-17
interpolates a chart group beyond a kinked glue with the charts' Jacobians. Set aside with
the family: its name and type, the member rule written out by hand, and `glue = :shared`,
since the basis says what a glue does to a component. Proposed with it, each marked in the
request: a basis per index, so that a matter flux is Cartesian in its conserved index and
chart in its face index; a group as a `RotationPair` of `D` sets; and chart components
shared on a kinked glued face, not interpolated beyond it until AMR-17.

What 0.3.5 does to step 27: under TreeAMR 0.3.6 (resolved beside TreeIOHDF5 0.2.6, Julia
1.13, 2026-12-07) `cb_problems()` is refused at the ball's first edge set, `ArgumentError:
face (2, 2, 1) is glued to face (4, 1, 1) with axis 2 of patch 2 onto axis 1 of patch 4,
and this set is vertex-centered along the one and cell-centered along the other …`. Step
27's pull request resolved TreeAMR 0.3.3 beside TreeIOHDF5 0.2.2 on 2026-12-03; its claims
hold there, and are made again with AMR-16 in step 28. The plan gains step 27a,
which waits for nothing: TreeAMR 0.3.6 in `[compat]`, the Cartesian sets declared by
components, and P3's test asserting the refusal until AMR-16 **(proposed)** (`PLAN.md`).
The AMR-16 probe now asks whether `TensorField(:A, 1; basis = :chart)` is accepted, which
0.3.6 refuses.

**2026-12-07, step 27a: the sets as tensor components.** `[compat]` `TreeAMR = "0.3.6"`, in
the package and in `coupled/` (TreeIOHDF5 0.2.5 is the first to admit it; 0.2.6 resolves;
TreeGH's `main` resolves beside it). Every Cartesian set a schedule is built for declares
its variables by `components` (`set_components`, `src/fieldsets.jl`): `U` (`D`, `S_i`, `τ`,
`D Yₑ`, `D s`, `𝔈ⁱ`), `W` (`ρ★`, `s`, `Yₑ`, `uⁱ`, `Eⁱ`), `Φ̃`, `Mv` (`α`, `βⁱ`, `γ_ij` and
`K_ij` symmetric, the upper triangle row by row as stored), `Nν` and `Nτ` (scalars). No
set stores `𝔅ⁱ` as a Cartesian component today (`P`'s cell field has no schedule), so
the antisymmetric pair, whose `𝔅^y = 𝔅_zx = −𝔅_xz` TreeAMR's `B[1, 3]` could not hold
with the stored sign, was not needed. The staggered sets declare nothing until AMR-16,
and neither do the scratch sets without a schedule (`P`, `X`, the step cache), which a
forest with a mirror would need declared (`CODE.md`, "Every patch: symmetric balls").
`hostcopy`'s host set now takes the device set's glue, components and declarations. P3's
test and its device twin assert the ball's refusal (`ArgumentError` at `A_1`, the glue of
patches 2 and 4) **(proposed)**, `test/cube_brick.jl` kept for step 28.

Measured on the laptop (aarch64, Julia 1.13.4, TreeAMR 0.3.6, at a load of 9–13 from other
work on 12 cores): `bin/bitwise_compare.jl` against `main` (6c692ba, resolved to 0.3.6):
every `du` and state of the four cases equal to the bit (2812, 58912, 957504 and 1341504
numbers), a right-hand side allocating 97168, 122096, 2208528 and 2691136 bytes (`main`
2207664 for the vertex metric's, as since step 25). `test/tensor_components_tests.jl`:
each set's derived parity, quarter turn and half turn are the hand-written keywords on
bricks with mirrors in 1D to 3D and a seam in 2D and 3D, 125 tests in 7 s; a swapped pair
of `γ_ij` slots shows as a rotation that differs.

**The quick tier on GitHub.** Step 26's one-thread cell passed its tests at 59m32s and was
cut off at 60; step 25's, started the same minute on another runner, took 36m. GitHub's
per-file times of the two (the suite prints them) show the difference is the runner: every
file common to both took 1.5–1.9 times as long at step 26 (the median 1.62, step 23's and
the every-state-unified pull request's 1.30 and 1.49), and normalized by that factor the
step-26 tier is 2047 s of files against step 25's 1992 s. What steps 23–27 added to the
quick tier, normalized to step 25's runner: `geometry_tests.jl` 179 s, `mapped_cells_tests.jl`
89 s, `mapped_fields_tests.jl` 75 s, `annulus_tests.jl` 77 s, and the cube about 60 s
(Trillium's 51 s); against the laptop, GitHub's fast runner is 1.26 times as slow and the
slow one 2.07 (the median over the files that did not change). So the tier fits 60 minutes
on a fast runner with room and not on a slow one, which takes 1.6 times as long, and no
tiering of step 26's and 27's own testsets brings it under 45 minutes on every runner.
Moved, by the rule of `CLAUDE.md` (the files' times in the quick tier at one thread on the
laptop, in the suite, compilation included): `cube_brick_tests.jl` 45 s → 7 s, the refusal
in place of the claims; `geometry_tests.jl` 113 s → 69 s, its 3D right-hand side in a
shifted metric (29 s alone) and its 3D run (30 s) to `@full_tier`, split from their 2D
twins as step 24 split `mapped_cells_tests.jl`'s, the 3D kernels under the atlas in
Kerr-Schild and the vertex metric staying in every tier; `tensor_components_tests.jl` adds
8 s. Tried and not kept: the annulus's uniform state through both circles to `@full_tier`
saved 7 s of the file's 71 alone, its compilation moving to the next testset. The quick
tier of the whole suite at one thread, no bounds checks, on the laptop: 27m30s wall
(`103417 passed, 29 broken`, files 1602 s) at step 27's tip (a03e9bc, TreeAMR 0.3.3)
against 26m38s (`103521 passed, 30 broken`, files 1586 s) at step 27a, the 82 s the moves
saved partly hidden by the machine's other work (the other files 58 s slower). On
GitHub that is about 34 minutes of job on a fast runner and 55 on a slow one: under 45
on the first, not on the second. Left **(open)** in `CODE.md`, "Tests", Erik's to decide:
the two files whose quick-tier cost GitHub's four-vCPU runners multiply most,
`threading_tests.jl` (its subprocess at another thread count; 173–257 s there against 27 s
on the laptop) and the device tests' CPU stand-in (157–249 s against 100 s), out of the
quick tier, or a longer limit on the one-thread cell.

**2026-12-11, step 28: AMR-16's groups, P3 again and P4 on the five-patch disk.** Erik asked
on 2026-12-10 whether TreeAMR's PR 67 (M25) gave what this package needed; it did, but for
the two differences recorded under "Upstream prerequisites" (no atlas for a chart set's
schedule; `interpolate` of a chart set refused) and one acceptance item not tested
upstream as written. TreeAMR 0.3.9 was registered on 2026-12-11, and step 28 started on it
the same day (branch `claude/step-28-kinked-glue`).

- **The declarations.** `A_d`, `EMF_d`, `F_d` and `Fν_d` declare chart components
  (`chart_components`), each kind's members along the axes up to `D` one `SetGroup`. The
  request had named a group "a `RotationPair` of `D` sets"; TreeAMR built `SetGroup`, of
  which the pair is the group of two. A component past `D` (`A_z`, `EMF_z` in 2D) was first
  thought of as a chart component left alone by every map; as one its ghosts beyond a
  kinked glue would be unwritten, where as a Cartesian scalar TreeAMR interpolates them, so
  it is declared Cartesian (proposed).
- **The state.** `p.sets` stays the members, so that every segment index stays what it
  was; TreeAMR's unify and checks take `state_sets(p)` and `state_schedules(p)`, the group
  in place of its members. Making `p.sets` the grouped tuple was set aside: `p.sets[i]`
  would then count groups where `stateview` counts members.
- **The regrid.** TreeAMR's `regrid!` takes a group without its members' hooks, so
  `regrid_pairs` keeps `A`'s members alone, which a brick allows; on a layout that would be
  refused at a kinked glue, and a layout does not refine before P5. AMR-22 asks for the
  hooks.
- **The pass beyond a kinked glue** (`src/kinked.jl`), as "Across a glue" designed it, with
  `W`'s field held as the pair `𝔅_{jk}` (TreeAMR refuses `𝔅[3, 1]`, a component that is
  minus a stored one, so the slots hold `(𝔅ˣ, −𝔅ʸ, 𝔅ᶻ)`), the slots only on a layout with a
  kinked glue, and `W`'s hook given the case's potential, which the matter's hook does not
  carry. `mhd_fields` takes `glue = :interpolate` by default on such a layout, since
  `evolve!` builds its fields with the default and TreeAMR refuses `:copy` at the patch
  corners.

Measured on the laptop (Apple M3 Pro, Julia 1.13.5, TreeAMR 0.3.9):

- `bin/bitwise_compare.jl` against `main` (01d4da8) under 0.3.9: every `du` and state of
  the four cases equal to the bit; a right-hand side allocates 115200, 140672, 2650016 and
  3138944 bytes against `main`'s 98176, 122880, 2203056 and 2685184, the group fill and
  unify's. `bin/benchmark.jl N=8` at four threads: a right-hand side 763 ns a cell (`main`
  893), a step 3427 (3635), within the laptop's noise.
- P3 on `SevenPatchBall(1, 4, (4, 1))`: step 27's numbers, the 8 blocks bit for bit and
  152461 numbers differing, the deepest 2.5 cells from the cube's faces.
- P4 on `FivePatchDisk(1, 5/2, (2, 1))`: the uniform state a fixed point to 6.2e−15; the
  plane waves' rates in "Every patch: the ladder"; the budget of a smooth magnetized state
  1.2e−15, 2.7e−15 and 8.6e−15 of the largest flux at `N = 8, 16, 32`, `∇·𝔅` 1.1e−16 to
  4.3e−17; the copies of a glued face's flux before the unify 5.9e−3, 3.7e−3, 3.8e−3 apart
  under MC and 2.0e−2, 6.8e−3, 2.6e−3 under `:none`, of an edge's EMF 5.8e−3, 3.2e−3,
  1.8e−3 (MC) and 4.3e−3, 1.5e−3, 4.8e−4 (`:none`); the charge's error beside a kinked
  glue 4.4e−3, 1.7e−3, 8.3e−4 and elsewhere 9.2e−3, 2.7e−3, 8.4e−4.
- The gauge pulse (`w = 3/10`) at the square's corner, `ξ = 0`: `max|Φ̃|` and `max|A|`
  between 0.16 and 0.41 to `t = 20` at `N = 16` (2180 steps), 0.14 to 0.34 to `t = 100` at
  `N = 8` (5300 steps); `∇·𝔅` exactly 0 throughout.
- The rotor about the corner (`N = 16`, `t = 1/5`): 22 steps, no reset, `∇·𝔅` 1.3e−16.
  The explosion about the corner at half its size: to `t = 1` it reached the circle's
  Dirichlet data at `t ≈ 0.82`, where a cell beside the circle (`|x| = 2.46`) fell to the
  atmosphere's 10⁻¹⁰ (3797 resets); to `t = 7/10`, 77 steps, 2087 resets, least `D`
  7.5e−5, against the brick `[−5/2, 5/2]²` of `5²` roots, 56 steps, 1456 resets, least `D`
  9.4e−5. Centred at the origin to `t = 1`, 4588 resets and no cell below 10⁻⁵.
- **A vortex, tried and set aside.** A stationary relativistic vortex, `ρ = 1`, `v_φ = v₀
  s e^{(1 − s²)/2}`, `s = r/r₀`, `r₀ = 1/4`, its pressure from `dp/dr = ρhW²v²/r` by a
  quadrature, did not converge at `v₀ = 3/10` on the five-patch disk, about the corner or
  the centre, nor on the brick `[−1, 1]²` (the L∞ error of `D` 0.013, 0.034, 0.075 at `N =
  8, 16, 32`, `:none`; the same under MC); at `v₀ = 1/20` it converged on the brick at
  1.52, 1.92 in L1 and 0.13, 1.57 in L∞. The profile's shear, not the glue, was thought
  the likely cause, and P4's vortex was left open.
- **The vortex's cause found, and the vortex measured** (the same day, on Erik's request to
  make it work). One right-hand side of the exact state on the brick showed it: at `v₀ =
  3/10` the tendency of `τ` doubled with each refinement (L∞ 2.13, 4.27, 8.53, in the
  domain's corner cell), the mark of a jump in the state, not of an instability. The
  pressure, set to 1 at the outside, put the entropy below the gas's box `[1/2, 3/2]`
  (`srange`) in the core (`s ≈ 0.35`), and on the brick with `p = 1` at the centre above
  it at the edge (1.65), where the recovery clamps it. With the central pressure chosen
  so that the entropy is centred on 1 (0.66 to 1.34), the same vortex's tendency fell at
  second order or better in every component (L∞ of `τ` at 2.28, 2.92), and it converged
  to `t = 1` with `r₀ = 1/2`: on the brick at 2.41, 2.72 in L1 and 2.26, 3.05 in L∞, about
  the disk's corner 2.15, 2.33 and 2.08, 2.49, centred on the disk 2.51, 2.38 and 2.25,
  3.07. A Lamb–Oseen vortex (`v_φ ∝ (1 − e^{−s²})/s`, stable by Rayleigh's criterion)
  converged alike (about the corner 2.13, 2.24 and 1.94, 2.11), so the shielded profile's
  shear was not the trouble at `t = 1`. With `r₀ = 1/4` both converged in L1 but not yet
  in L∞ (the core two cells wide at `N = 8`). The testset defines the vortex by its
  four-velocity, `W v_φ = w₀ s e^{(1 − s²)/2}`, whose balance integrates in closed form,
  in place of a Simpson quadrature at every point the case and the hooks sample, which
  took the testset from 186 s to 39 s: about the corner 2.16, 2.32 in L1 and 2.06, 2.43 in
  L∞, on the brick 2.40, 2.74 and 2.11, 2.86, no reset. The rule became a sharp edge in
  `CODE.md`.
- **The gate** on 5ba5f85 passed: on Trillium bounds-checked at one thread 391 s, on four
  threads 253 s, the MPI comparison 237 s; on an H200 the device tests at `Float64` 625 s
  and at `Float32` 607 s, both over the gate's ten minutes a run (the file had taken 401 s
  in the gate before step 27a refused the ball). The ball's device testset, the cube
  against the brick with a host run of each for the device's rounding, moved to the full
  tier; on the CPU stand-in its claims are `cube_brick_tests.jl`'s, in the quick tier.
  The GPU half of the gate on 49be245 then passed at `Float64` in 409 s and at `Float32`
  in 380 s. With the vortex's testset, the gate on eb07816 passed: on Trillium 340 s
  bounds-checked, 222 s on four threads, 236 s for the MPI comparison; on an H200 339 s at
  `Float64` and 316 s at `Float32`.
- **The full tier** on 2e6234b ran on Symmetry, at Erik's word that `amddebugq` had free
  nodes while Trillium's `compute` held the job for priority (its start estimated ten hours
  out): `jobs/full.toml` gained a Symmetry site, its three runs submitted as a job each,
  since together they ask for 108 cores and a node there has 64. All passed at Julia 1.13
  (TreeAMR 0.3.10, which 2e6234b's compat admits): bounds-checked at one thread 1742 s,
  four threads 1299 s, the MPI comparison 620 s. The device full tier on an H200 passed 476
  of 476 in 46m27s. Its first run that day (59m36s, the same count) had run under Julia
  1.14.0-beta2, Symmetry's juliaup default since 2026-12, because `jobs/device-tests.toml`
  named no Julia where the gate's spec names 1.13; both specs now name the floor at
  Symmetry.

**2026-12-12, step 29: the balls (rung P5).** On `main` after step 28 (942a29a), TreeAMR
0.3.10, TreeIOHDF5 0.2.10, TreeMultiPatch 0.1.3, Julia 1.13.5, the laptop (Apple M3 Pro);
branch `claude/step-29-balls`.

- **What `evolve!` lifted.** A case on a layout takes a static mesh (`refine`; the affine
  patches only), checkpoints and restarts: the restart builds its sets on the case's
  layout, and the recipe holds the layout by value, so that a restart on another one is
  refused by name **(proposed)**. `maxlevel > 0` stays refused: `adapt_case!` is TreeAMR's
  several-set `adapt_to_initial_data!`, which takes `FieldSet` elements only, and on the
  ball `A`'s members are refused one by one across a glue that exchanges two axes. Writing
  the cycle here around `regrid!`, which takes the group since AMR-22, was set aside for a
  request, AMR-23 **(proposed)**: the cycle is TreeAMR's, and the one-set form already takes
  a group.
- **The flags and the boxes.** `mhd_flags(p)` returns `Keep` off the affine patches
  (`affine_flags`), and `tov_boxes!` takes the layout, its boxes in physical coordinates
  through `affine_map`, refusing one that reaches a block on its patch's face, as "Refinement
  on a ball" designed them. A regrid on `SevenPatchBall(1, 4, (4, 1))` that flags the cube's
  inner `2³` roots moves nothing (TreeAMR drops their flags: the shells' ghosts, three radial
  cells of `3/8`, reach them); with two radial roots (`R1 = 2.5`, 3, or four at `R1 = 4`) it
  refines them.
- **A bug in the potentials' hook on a curved face, found by the magnetized star.** On a
  non-affine patch the evolved `A_d` is the circulation along the edge's chord (step 25,
  `case_potential`), and the hook wrote the Cartesian component at a ghost or wall edge
  instead. P2's tests on the annulus had zero potentials only. On the ball the dipole's
  drift from its initial profile at `t = 2M` was 0.3–0.7% up to `r = 32` and 33% and 31% in
  the two bins under the sphere `|x| = 40` at `N = 8`, 8.0% and 69% at `N = 16`. The hook
  now writes the potential at the midpoint of the straight edge between the mapped vertices
  `ξ ∓ (h/2) e_d` contracted with the chord over `s₀ h`, with `h` the logical spacing of the
  patch's leaves, which `MHDProblem` hands it from the forest (`patch_spacings`; a
  non-affine patch's leaves are at one level) **(proposed**, rather than a request that
  TreeAMR hand a hook its block's spacing). The bins under the sphere then drift 0.067% and
  0.068% at `N = 8`. On the annulus a uniform `Bᶻ` from the linear potential `½ B₀ ẑ × x`
  shows it: with the old hook a face's `𝔅` was 14 `B₀` off and the cells' rate 2.1e4 of the
  field's pressure, with the new one 1.9e−15 and 4.8e−13.
- **The spherical blast** (Komissarov's weak-field explosion, spherical, at half its size)
  on `SevenPatchBall(1, 3, (2, 1))`, `N = 8` (the cube's `h = 1/8`; with `R1 = 2.5` the
  shells' corner cells bound `Δt` and the fast precursor reached the sphere by `t = 1.25`),
  against the brick `[−2, 2]³` at that `h`, MC, to `t = 1`: 79 steps (60); the dense shell's
  peak `D` along the six axes, six of the edge diagonals and the eight corner diagonals at
  the brick's radius every one, within 0.9% of its height; mirror images to rounding
  (4.0e−15), and the exchange `y ↔ z`, a symmetry of the blast in its field along `x` that
  the ball's ties do not keep, to 1.0e−9 along the axes and 1.1e−8 along the edges;
  `∇·𝔅` 3.0e−16; least `D` 8.1e−5 (9.7e−5). A front measured by a threshold (`D > 1.1·10⁻⁴`)
  was tried and set aside: the precursor it measures runs ahead of light on both meshes,
  numerical, and the brick's box caps it. The entropy floors are not the brick's: 14048
  against 80, every one in the shells' first layer beside the cube under MC (on the ball of
  `R1 = 2.5` to `t = 1.25`, in fifths of the run: 16, 176, 3800, 7224 and 3848, none deeper
  in the cube than three cells); under minmod there 1840 to the brick's 7584, the brick's
  beside its own faces. Bounded interpolation across a glue (AMR-18) is the remedy the request names.
- **The Cowling star** on `SevenPatchBall(16, 40, (4, 1))`, `N = 8`, the cube `[−16, 16]³`
  at `h = 1` (the suite's star's lattice): to `t = 4M` 40 steps (the brick `[−16, 16]³` of
  `4³` roots, 28), `ρ_c` −3.32930% against the brick's −3.32931%, the rest mass changed by
  the reset's injection to 1.4e−15 of it, every shell cell exactly at rest. With `R1 = 32` a
  ghost of the cube's corner (at `|x| = 32.04`) lay in no patch: the sphere must clear
  `√3 (Lc + G h)`.
- **The magnetized star** on the same ball, `h = 1`, `t = 2M`: 19 steps (14); the drift
  inside 1.68378e−2 against the brick's 1.68382e−2, between the surface and the cube's
  faces 1.08e−2 (1.07e−2), in the shells (bins at 16, 22, 28, 34, 40) 3.0e−3, 2.0e−3,
  9.3e−4, 6.7e−4; `∇·𝔅` 9.7e−17; `E·B` inside 6.83e−5, the brick's 9.27e−5 times 14/19,
  the tableau's `O(Δt)` offset. At `N = 16` the shells' drift is 9.0e−4, 4.5e−4,
  1.9e−4, 1.3e−4, rates 1.72, 2.14, 2.27, 2.34; inside 4.17e−3.
- **The refined cube is the refined brick.** On `SevenPatchBall(1, 3, (4, 2))` with
  `cube_brick.jl`'s case, a regrid refining the cube's inner `2³` roots on the ball and on
  the brick: the 64 refined blocks equal to the bit after the regrid and after a
  right-hand side (148031 numbers differ, all within 2.5 cells of the cube's faces), `∇·𝔅`
  3.6e−16.
- **Ranks, checkpoints, devices.** The blast on its ball at `N = 6`, two chunks, joined the
  MPI workload's gate part: over one, two and three ranks the serial run bit for bit, and
  restarted from the three-rank checkpoint the uninterrupted run (40 s at three ranks of
  one thread, compilation included). The workload's check that a state is unified went
  through the members one by one, which TreeAMR refuses across a kinked glue; it takes
  `state_sets` now. A run on the ball restarts from its checkpoint bit for bit
  (`checkpoint_tests.jl`, gate). The blast runs in `Float32` (the layout converted,
  `SevenPatchBall{Float32}`) and joined the device runs.
- **The gauge at a corner of the cube**, where it and three shells meet: a pulse (`w =
  3/10`, `ξ = 0`) to `t = 12` (948 steps) stays between 0.05 and 0.30 after the first
  crossing; `h ∇·𝔅` 3.9e−16, and the field the glues' mean of a point's copies leaves,
  `max|𝔅|`, 1.9e−8 of `max|A|/h` to `t = 3` (the brick `[−2, 2]³`'s Dirichlet walls leave
  1.3e−5).
- **Metal.** The ball's first device run that asks for `Δt` failed to compile on Metal
  (`InvalidIRError` in `light_kernel!`: `Val(d)` built in an `ntuple` closure on the
  mapped provider, the pattern "Sharp edges" forbids; step 28's device test on the ball
  computed right-hand sides only, on CUDA). Written out, in `maximum`'s order, so that
  every number is what it was; then the blast on Metal at `Float32` to `t = 1/4` takes the
  host's 20 steps, its `Δt` and resets, `ρ_max` 0.009892432 against 0.00989243.
- **Stored against recomputed geometry** (`bin/geometry_cost.jl`, one thread, P3's ball
  and case, `N = 8`, PPM): a shell's `chart_map` and `chart_jacobian` 4.1 and 4.2 ns a
  point; a right-hand side 704.7 ms on the ball against 197.4 ms on its brick (the cube's
  64 blocks), a shell cell 1.71 times a cube cell (the potentials' fill 1.80, the curl
  3.49, the face fluxes 1.29, the electromotive forces 2.33); under the profiler 17.9% of
  the ball's right-hand side in the queries and the maps, 24.8% of the shells' part; the
  right-hand sides 44% of a step (6.46 s). Storing could save at most about 8% of a step,
  less the loads, for twenty numbers a cell kept, uploaded and rebuilt at every regrid:
  recomputed **(proposed)**, the question closed.

**2026-12-14, step 29a: AMR-23 adopted.** Branch `claude/step-29a-amr-23` off `main` after
step 29 (fb73b5c). Developed against TreeAMR's `main` (1fbbcd1, version 0.3.12) beside a
TreeIOHDF5 whose compat admitted it, in a scratch environment, before either was registered.
`adapt_case!` on a layout is `adapt_case_layout!`: `A`'s members up to `D` as their group with
one hook per member, the schedules with the layout as their atlas, the initial data each
set's hook's own callback at the mapped point (`PointFill`), which on a curved patch makes
`A_d` the circulation along the chord, from the patches' spacings on the starting forest
(only affine patches refine). Measured on the laptop:

- Under a one-patch affine atlas the field loop's adaptive run (`maxlevel = 1`, two chunks)
  is the brick's bit for bit: both adapt in 2 passes to 20 blocks and take 8 steps.
- The blast on `SevenPatchBall(1, 3, (4, 3))`, `N = 6`, `maxlevel = 1`, to `t = 1/5`: the
  adaptation converges in 2 passes, the cube's inner `2³` roots refine (352 blocks to 408,
  64 at level 1, all in the cube) and the second chunk keeps them; `∇·𝔅` 3.1e−16; every set
  unified but `A`'s coarse copies on the coarse-fine faces, 4 ulp from their fine edges'
  restriction, as on the brick's adaptive run (where `isunified` is false the same way).

**2026-12-18, GH-11 brought up to date.** GH-11 was written on 2026-12-02, before TreeAMR's
releases from 0.3.4 on, against a TreeGH whose ball had its right-hand side alone. Read
against TreeAMR 0.4.1 and TreeGH's `main` (6816fc3), it was rewritten in `CODE.md`; it asks
for no piece the script did not already call:

- **What TreeGH has built on the ball is marked built**, no longer asked as missing: the
  matter adapter in the shells' kernel, the step's spacing, every gauge source (the sampled
  one through the atlas; the request and "The coupled script on a ball" said the ball
  refused it), the constraint monitors with the matter and `√g`-weighted norms, the regrid
  with the atlas and the checkpoints, all inside TreeGH's `evolve!`.
- **What is still missing is named**: `GHProblem(forest, case; q, layout)` on the script's
  forest, which the script called but the API block did not list; `ADMMetric` in the shells,
  whose `K` is today logical and unrefused; GH-7's verbs, on the brick too; GH-9 on the ball,
  refused by `refuse_on_ball`.
- **`step_spacing` became `dt_spacing`**, the name TreeGH exports for the same spacing.
- **The kept blocks are TreeAMR's** `kept_blocks` (0.3.12), which TreeGH's `glue_kept`
  follows, in place of `glue_frozen`'s fixed ring, which TreeGH found kept too little (its
  first marks refined nothing); also in "Refinement on a ball".
- **TreeAMR 0.4's CPU is a device**: both adapters are device code on every backend, and the
  acceptance's "bit for bit" between the cube's adapter and the brick's became "to rounding",
  a claim between two kernels.

**2026-12-19, step 30: the coupled star on a ball (rung P6), at the suite's size.** Branch
`claude/step-30-coupled-ball`, from PR 38's tip (25d266b), on TreeGH 0.1.4 (0f5abe8).

- **The baseline.** The coupled suite at 25d266b against TreeGH 0.1.4, on Symmetry (job
  644147): 156 of 156 at one thread (26m16), at four (21m47) and bounds-checked at one
  thread (50m28, of `amddebugq`'s hour).
- **GH-7's downstream check.** The script through `GH.flags`, `GH.regrid_pairs`,
  `GH.rebuild` and `GH.constraint_norms`, and `step_count` through `GH.dt_spacing`,
  against the script as it was with `coupled/gh7.jl`: two chunks to `t = 1` at `N = 10` on
  `[−16, 16]³`, without a regrid and with one (8 blocks to 64), the state and the record bit
  for bit. `gh7.jl` was deleted, `[compat]` requires TreeGH 0.1.4, and the probes of GH-1,
  GH-3, GH-4, GH-7 and GH-11 became a list of the public names the script reads.
- **`Mv` on a ball** was refused: built with TreeAMR's default `glue = :copy`, which a patch
  corner refuses. On a layout with a kinked glue it is now interpolated across it at
  width 6.
- **`ADMMatter`'s weights on a curved patch**, the Cowling star on a ball, the error in `ρ`
  over `e_c` inside the star at `N = 8` and `16`. First `V√γ` for both sums, `V` the
  trilinear cell's volume (`cell_volume`), on `SevenPatchBall(4, 12, (2, 1))`, `r ≤ 6`, the
  shells' vertices glues included: rate 1.18. With `|𝒥|√γ` at the centre for the point
  values: 1.99 there, and on `SevenPatchBall(2, 12, (2, 2))`, `r ≤ 5.5`, away from the
  glues, 2.14 (`9.1·10⁻⁴` at `N = 16`). With `V` the Gauss mean of `|𝒥|`, the initial
  state's rule for a curved cell's average, from which the trilinear volume differs at
  `O(h²)`: 3.95 there (`3.3·10⁻⁵`). The cube away from the glues, 3.99 in every version
  (`V = |𝒥| = 1`); the code before the step, without a volume, was not measured.
- **The ball's size.** `ThirteenPatchBall(24, Rm, 96, (4, m, m′))` at `N = 10` with one
  box level: `(52, 2, 1)` 408 blocks, the matter's `Δt` 0.0476 and TreeGH's 0.084, set by
  the inner shells' radial cells over the cube's corners (0.52); `(52, 3, 2)` 600 blocks,
  0.0315; `(64, 2, 1)` and `(72, 2, 1)` 408 blocks, the matter's `Δt` 0.0918, the cube's
  as on the `L = 96` brick (232 blocks, the same 0.0918, TreeGH's 0.176); `(64, 1, 1)`
  refused, a shell's ghost in a leaf of the star's box. One coupled M at `N = 10`, three
  threads on the laptop, the study's wall clock including the first step's compilation:
  the `L = 96` brick 60.9 s, the ball `(64, 2, 1)` 147.0 s, both 11 steps, `ρ_c` after
  1 M the same to 15 digits.
- **The cost on Symmetry** (`jobs/p6-cost.toml`, job 644206, cn092, EPYC 7532, 64 threads,
  the runs one after the other): to 20 M at `h = 0.6`, 220 steps each, the `L = 96` brick
  322.0 s and the ball `(24, 64, 96, (4, 2, 1))` 528.9 s, 1.64 times. After 20 M `ρ_c` agrees
  to 11 digits (−1.2111% of its start), `‖ℋ‖₂` inside the star to 4·10⁻⁴ relative
  (4.05·10⁻⁵), and outside (`r ≥ 10`, to each domain's edge) the ball's is 4.3·10⁻⁷ against
  3.1·10⁻⁷; the rest mass net of the reset to 1.3·10⁻¹⁵ and 1.7·10⁻¹⁵ of it.
- **A regrid of the cube on a ball**, measured once: `ThirteenPatchBall(16, 36, 48, (4, 3,
  1))`, `N = 10`, the matter's flags at `refine_tol = 0.05`: 448 blocks to 504, the cube's
  inner `2³` roots refined, no shell; the rest mass net of the reset to `5.5·10⁻¹⁵` of it;
  every state unified. On `(16, 36, 48, (2, 1, 1))`, the suite's ball, every cube block is
  kept.
- **The suite** (`coupled/ball_tests.jl`, on the laptop at three threads, 4m34): 11 of 11.
  The coupled suite with the step's changes on Symmetry (job 644193): 181 of 181 at one
  thread (31m08), at four (25m23) and bounds-checked (37m27); the ball's testsets gave the
  laptop's numbers.
- **The local run and the gate** on 2c5f96f. The quick tier passed in 559 s, the files
  that spawn in 118 s, the device tests on Metal in 84 s. The gate (not posted: no pull
  request yet): Trillium job 3165734, bounds-checked 1092 s, four threads 380 s, MPI 318 s;
  an H200 on Symmetry, job 644517, `Float64` 328 s, `Float32` 320 s. The bounds-checked
  run was over the ten minutes because the PoCL cache was cold, this the first gate since
  TreeAMR 0.4: `neutrino_star_tests` took 1086 s and `tabulated_tov_tests` 1043 s, the
  files this step does not touch. Run again on the warm cache (job 3165813) it passed in
  460 s, the slowest file `ball_tests` (454 s).

**2026-12-21, step 30: rung P6's studies.** Rung 5's polytrope to 1000 M on the ball
`ThirteenPatchBall(24, 64, 96, (4, 2, 1))` and on the `L = 96` brick, which no polytrope had
run on, submitted on 2026-12-19 (study `s30-p6`, `jobs/p6-studies*.toml`, Symmetry, 64
threads a run; Erik chose all three resolutions). The results are in `CODE.md`, "Every patch:
the ladder", P6.

| run | job | node | steps | wall clock |
|---|---|---|---|---|
| brick, `h = 0.6` | 644349 | cn087, EPYC 7532 | 11000 | 13208 s |
| ball, `h = 0.6` | 644349 | cn087, EPYC 7532 | 11000 | 22184 s |
| brick, `h = 0.5` | 644350 | cn099, EPYC 7543 | 14000 | 17247 s |
| ball, `h = 0.5` | 644351 | cn095, EPYC 7543 | 14000 | 30900 s |
| brick, `h = 0.375` | 644353 | cn103, EPYC 7543 | 18000 | 35140 s |
| ball, `h = 0.375` | 644356 | cn099, EPYC 7543 | 18000 | 67764 s |
| brick, `h = 0.6`, more bands | 645062 | cn110, EPYC 7543 | 11000 | 12238 s |
| ball, `h = 0.6`, more bands | 645062 | cn110, EPYC 7543 | 11000 | 20111 s |

- **The band.** The proposed acceptance compared the norms outside over `10 ≤ r ≤ 96`,
  and the ball's `ℋ` came out up to 1.81 times the brick's (`h = 0.6`, 900–1000 M; 1.57
  and 1.40 at `h = 0.5` and 0.375). That band ends on the ball's sphere, where its Dirichlet
  data are, and inside the brick. Erik had both `h = 0.6` runs made again with the bands to
  80, 70 and 60 (and 90 and 50); their first 19 columns are the first runs' digit for digit.
  Short of the sphere the ball's `ℋ` is the smaller. The guess that the band also explained
  `ℳ` was wrong: its ratio is about the same in every band.
- **`ℋ` over 900–1000 M at `h = 0.6`** by the band's end, 96, 90, 80, 70, 60, 50: the brick
  6.57, 6.86, 7.84, 9.50, 11.9 and 15.0·10⁻⁸, the ball 11.9, 6.46, 6.09, 7.05, 8.30 and
  10.3·10⁻⁸.
- **The mask at `r = 6`.** At `t = 0` the ball's `‖ℋ‖₂` inside was the brick's at `h = 0.5`
  and 0.375 and 9·10⁻⁴ off at 0.6, where vertices lie at `r = 6` and the two domains' positions
  round to either side of it. Over `r < 5.99` and `r < 6.01` the two agree to 5·10⁻¹¹, and the
  `L = 24` and `L = 96` bricks exactly.
- **What misses the proposed acceptance**, recorded and not loosened: the rate of `ℳ` outside
  on the finer pair over 240–510 M (1.70 and 1.34; the brick's 1.54 and 1.49), and `ℳ` outside
  no larger than the brick's. Erik had the rung written up as done with both stated.
- **The brick, bit for bit**: `bin/bitwise_compare.jl` on this tree against `main`
  (97fd6a1), the same dependencies, one thread on the laptop: every array of its four cases
  equal to the bit, the star through the vertex metric among them (957504 numbers). The
  study with the added bands still restarts on the ball bit for bit
  (`coupled/ball_tests.jl`'s testset, alone).
- **TreeGH's outer boundary**, read for the comparison (its `main`, 11f30c0): Dirichlet data
  are the only condition built, frozen for a binary; `evolve!` refuses a hole's run on a ball
  long enough for the sphere to reach the hole; its solved binaries' `ℋ` does not converge in
  the cells beside the boundary, and its runs are judged by radial bands.

**2026-12-22, step 31: the neutrinos on a ball (rung P7), at the suite's size.** On
`claude/step-31-neutrino-ball`, from `main` (dd2de26). The design is `CODE.md`'s "Across a
glue", "The scheme on a mapped patch" and "The outer boundary"; what the step found:
- **The baseline**: the coupled suite on `main` on Symmetry (job 647318), 181 of 181 at one
  thread in 24m54, at four in 19m03, bounds-checked in 31m24. The gate had passed on 4c9f421,
  whose tree `main`'s is.
- **The optical depth ran away without a floor.** With `Nτ` interpolated across the glues at
  width 2 and nothing else, none of three spheres with a surface beside a glue had converged
  after 1500 sweeps, `τ` at −14 and −24 in two of them (`SevenPatchBall(1, 3, (2, 1))` and
  `(2, 2)`): the ghosts that extrapolate hold a negative `κ`, and the sweep takes the
  minimum. A medium that fills the ball converged without it, in the same sweeps as with it.
  The floor at zero is AMR-18's workaround extended.
- **The first ball compared was too coarse to compare.** On `SevenPatchBall(0.4, 1, (2, 1))`,
  whose shells' radial cells are 1.5 times the cube's, M0's error across the glues was up to
  1.38 times the brick's at the cube's `h`, over the acceptance's 1.1. The comparison is made
  where the cells are equal, `SevenPatchBall(0.4, 1.2, (2, 2))`; the first ball stays in the
  gate for the transport to the sphere, held to its measured errors.
- **`neutrino_outflow`'s kernel was first a recursion over the dimensions**, which compiled in
  2D and left a dynamic call in 3D; it is written out per dimension.
- **A table on a ball**, never run before, needed nothing: DD2's star without neutrinos on
  the stars' ball is the brick's to `4·10⁻⁸` in `ρ_c`.
- **The brick bit for bit**: `bin/bitwise_compare.jl` on this tree against `main`, one
  Symmetry node, four threads (job 647369): every array of its four cases equal to the bit,
  the star with neutrinos among them (1341504 numbers).
- **The files the step changes**, the same job, side by side on the node with a cold PoCL
  cache: `neutrino_ball_tests` in the gate tier 50 passed in 627 s, in the full 62 in 870 s;
  the optical depth, M0 and coupling files (gate) in 361 s; the star, annulus and
  tensor-component files (gate) in 595 s; the MPI comparison (gate) 461 in 712 s; the device
  tests' full tier with the CPU standing in 168 in 1906 s, the hot DD2 star on the
  seven-patch ball 615 s of it. Nearly all of a new testset's time is the compilation of its
  kernels, so the pulse and the affine atlas were cut to their 3D instances afterwards.
- **The coupled suite with the step's changes** (job 647416): 186 of 186 at one thread in
  37m43 and at four in 31m51, on a cold PoCL cache; DD2's hot star with neutrinos on the
  suite's ball changes its rest mass by the reset's injection to `2.4·10⁻¹⁵` and its lepton
  number to `1.1·10⁻¹⁵`. The bounds-checked run was cut off at the job's hour and,
  run alone on the warm cache (job 647463), passed 186 of 186 in 44m07. DD2's star
  without neutrinos on a ball took 10m49 of `tabulated_tov_tests` cold (job 647413).
- **`bin/neutrino_star.jl` on a ball** ran there too: the hot star on `ThirteenPatchBall(16, 40,
  60, (4, 2, 1))` at `h = 1` to 2 M, lepton number net of the reset to `3·10⁻¹⁶` of it.
- **What a step costs** (jobs 647734, 647735, 647737; the hot DD2 star with neutrinos on its
  Cowling metric, `h = 0.5`, 64 threads, EPYC 7532, after the first M): 1.78 s on the ball
  (408 blocks), 1.23 s on the `L = 96` brick (232), 0.82 s on 8g's (120), 13 steps an M on
  each. At 5 M the ball's and the bricks' luminosity through `r = 16`, neutrino totals and
  central temperature agree in all seven digits written, but for the last one or two of the
  luminosity's.
- **Over ranks** (job 647738; one such node, the ball): 1.84 s a step as one rank of 64
  threads, 1.57 as 4 of 16, 1.81 as 8 of 8; the recovery on the slowest rank takes 1.20 and
  1.21 times the ranks' mean, what the split by leaf count loses without AMR-14's weights.
- **No DD2 star runs on the ball on an H200 yet** (job 647741): the kernel of `W`'s hook at the
  sphere takes 33.5 KiB of arguments against CUDA's 32, the star's tables by value in the
  hook's fields, potential and metric, and the hook carries the potential too on a layout
  with a kinked glue. The tables have to be uploaded with the case.
- **The first gate was cut off** (389539d, Trillium job 3196409, 2026-12-23): the bounds-checked
  run reached the job's twenty minutes with one file of 42 left, `tabulated_tov_tests`, whose
  new testset, DD2's star on the seven-patch ball, compiles a table's kernels on curved
  patches. It moved to the full tier. The others passed: four threads 512 s (that file 477 s of
  it), MPI 377 s, an H200 (job 649352) `Float64` 384 s and `Float32` 370 s.
- **The local run**: the quick tier in 492 s (three groups 257, 341 and 277 s, the files that
  spawn 147 s; `neutrino_ball_tests` 65 s of it). On Metal at `Float32` the device tests' full
  tier, without a table: the blast with neutrinos on the seven-patch ball is the host's run
  with either recovery; the magnetized star is refused at its first kernel, an argument of
  4260 bytes by value where Metal.jl takes 4096 (its fields' tables; not this step's, and
  outside the quick tier the local run asks of Metal).

**2026-12-23, step 31: rung P7's studies.** Study `s31-p7`, submitted on 2026-12-22 from the
tree committed as 5c1d4d8, Erik choosing all ten runs; Symmetry, 64 threads a run. The
results are in `CODE.md`, "Every patch: the ladder", P7.

| run | job | node | steps | s a step | elapsed |
|---|---|---|---|---|---|
| ball, `h = 0.375` | 647811 | cn107 | 5190 | 2.83 | 4h16 |
| ball, `h = 0.5` | 647813 | cn102 | 3900 | 1.54 | 1h44 |
| ball, `h = 0.75` | 647818 | cn086 | 2610 | 0.91 | 0h53 |
| `L = 96` brick, `h = 0.375` | 647820 | cn099 | 5190 | 1.76 | 2h41 |
| `L = 96` brick, `h = 0.5` | 647821 | cn109 | 3900 | 1.15 | 1h18 |
| `L = 96` brick, `h = 0.75` | 647822 | cn084 | 2610 | 0.79 | 0h45 |
| `L = 24` brick, `h = 0.375` | 647824 | cn088 | 1730 | 1.16 | 0h37 |
| `L = 24` brick, `h = 0.5` | 647826 | cn085 | 1300 | 0.73 | 0h19 |
| `L = 24` brick, `h = 0.75` | 647827 | cn083 | 870 | 0.49 | 0h17 |
| ball, coupled, `h = 0.5` | 647828 | cn095 | 1300 | 3.53 | 1h23 |

- **The acceptance against the brick's faces, changed by Erik** (2026-12-23). As proposed, the
  sphere's luminosities averaged over 200–300 M were to be the `L = 96` brick's faces' to 4%,
  the difference falling with `h`, at equal times; that is missed, ν_e 5–10% off and not
  falling, the energies of ν̄_e and ν_x 4.2% and 5.1% off at `h = 0.75`. It compared two
  boundaries at different distances at the same time, and a cube's faces are not even at one
  distance. Erik took the comparison with the light's travel time in its place, which holds. Each
  boundary against the brick's shell at `r = 16`, delayed by the light's coordinate travel time
  to it (for the faces the mean over the directions, 86 to 156 M), leaves the ball's sphere
  within 0.5% and the brick's faces within 2.3, 1.7 and 0.7%, nearly all of them below it.
- **The brick's shell at `r = 80`** agrees with its shell at `r = 16`, delayed, to 0.4%, as the
  ball's does to 0.8%: what is lost on the brick is lost between 80 and its faces.
- **The ball on an H200** (job 649315, cn113): `p7-cost-gpu.toml` again, from a trial merge
  of this step with `main` (0587272), which uploads a star's tables with its case (`case_on`).
  65 steps to 5 M, 0.344 s a step after the first M, 5.2 times the 64 threads' 1.778 s; the
  series is the host's (job 647737) in every digit written but for the numbers below
  `10⁻¹⁰⁰`. By 5 M the front has only begun to cross `r = 16`, so it is the neutrino totals and
  the central temperature that this compares.

**2026-12-23, step 31: the optical depth does not always converge on a ball.** The device
tests' full tier on an H200, split by type (Symmetry), passed at `Float64` (job 649733, 332 of
332 in 54m10) and failed at `Float32` (job 649734): DD2's hot star with neutrinos on the
seven-patch ball, with either recovery, was still changing after `converge!`'s 100000 sweeps.
The full tier on Trillium passed (job 3198059: bounds-checked 1944 s, four threads 883 s, MPI
360 s), as had the gate; no test had an uneven medium across a glue but that one, and at
`Float64` its flicker is below the tolerance.
- **What it is.** Gray opacities with noise on small balls, on the laptop, show two things: a
  flicker of a few last digits that never dies, and an oscillation of the size of `τ` itself
  beside the glues, at both types. Both come from the ghosts that extrapolate, whose negative
  weights make the sweep's minimum fall where a neighbour rises. A brick settles always. The
  floor at zero, found while planning the step, had stopped only the runaway.
- **What cures it**: weights that are not negative. Both the glue's value clamped into its bracket
  and the nearest centre alone, each in a scratch copy of TreeAMR, settled all of 180 media here;
  the request first asked for the clamp, as the more accurate. The TreeAMR session's harder media
  settled in 441 of 480 with it, and Erik took the nearest centre, `glue_positive` (TreeAMR's pull
  request 102, 75ca579), which settles all of them and cannot let a disturbance grow.
- **With it** (Symmetry, 2026-12-23 and 24, against that branch): the new testsets settle to the last
  bit in 21 to 58 sweeps, in 2D and 3D at both types, and fail with the old stencil; the full tier of
  `neutrino_ball_tests` in 742 s, the optical depth, coupling and star files (gate) in 715 s, the MPI
  comparison in 741 s (job 650010); the device tests' full tier at `Float32` on an H200 in 1830 s, the
  star that had failed among them (job 650011); the brick `main`'s (dd2de26) bit for bit.
- **On TreeAMR 0.4.3** (2026-12-24), before that tolerance: the full tier on Trillium (job 3206837),
  bounds-checked 1374 s, four threads 893 s, MPI 359 s; on an H200 at `Float64` (job 650877) 2077 s;
  the coupled suite on Symmetry, 186 of 186 at one thread in 36m03 and at four in 27m55; on the laptop
  the quick tier in 494 s and Metal's in 101 s.
- **`converge!`'s tolerance** became `max(10⁻¹⁰, 8 eps(T))`, Erik's decision (2026-12-24): `10⁻¹⁰` is below
  `Float32`'s resolution and asked for an exact fixed point there. The tests ask for that by
  `tol = 0`, so that they would find this fault again. At `Float64` nothing changes.
- **P7's studies stand**: the ball at `h = 0.5` to 300 M again, with it, on an H200 (job 650012, 0.26 s
  a step): from 100 M on every luminosity, outflow and total is the first study's to `10⁻⁶`.

**2026-12-24, step 32: the review, decided by Erik.** Every choice of steps 23–31 still marked
(proposed) was accepted as built, 25 of them, and the marks are gone from `CODE.md`:
- **With a reservation, the studies' ball** `ThirteenPatchBall(24, 64, 96, (4, 2, 1))`: it is
  what rungs P6 and P7 compare with the bricks, and no default for a production run. Its sphere
  lies where the `L = 96` brick's faces do, not far away, which is what a ball is for.
- **Measured against an alternative**: a cell's field from its mean face areas, the
  electromotive force in the edge's frame with the departures reconstructed, the charge through
  the cell's own faces, the initial `A_d` along the chord (step 25); the hook's circulation on a
  curved face, the geometry recomputed (step 29).
- **By argument or convention**: the dissipation on `U_R − U_L`, `Δt` from `K` at the cell's
  centre, the initial `U` a mean over the curved cell, one `s₀`, a curved patch at one level
  (steps 23, 24); a potential's point weighted by `|𝒥|` (25); what counts as kinked, the
  annulus's inner circle under the hooks (26); the glue orders, P3's claim per point (27); `A_z`
  Cartesian in 2D, the mean of a face's two fluxes (28); a case on a layout, the layout in the
  recipe by value (23, 29); the relative hook refused until AMR-21 (24); `neutrino_outflow` and
  the floor on `N` and `𝓔` (31); the reduced balls after the full one (the design).
- **Closed: width 4 for the cells across a glue**, no: its weights are negative between the
  points too. `Mv` beyond the sphere stays open, for a solved binary on a ball.

What the review measured (the laptop, Apple M3 Pro, Julia 1.13.5, TreeAMR 0.4.3; scripts outside
the repository):
- **The matter with `glue_positive`**, the alternative that AMR-18 had set aside by an argument.
  On the five-patch disk at `N = 8, 16, 32`, `:none`: the entropy wave 2.42, 2.29 in L1 and 1.63,
  1.07 in L∞ (as built 2.58, 2.51 and 2.42, 2.18), the sound wave 2.17, 2.06 and 1.56, 0.78
  (2.25, 2.09 and 2.24, 2.15). So it costs about an order in L∞ and a quarter of one or less in
  L1, and the matter keeps its stencil.
- **The blast's floors are not the stencil's.** On `SevenPatchBall(1, 3, (2, 1))` 14048 cells
  are floored as built and 13568 with `glue_positive`; on `(2, 2)`, whose shells' radial cells
  are the cube's, 976 (the brick 80).
- **The floor on `N` and `𝓔` is needed.** A pulse with noise over six decades through a corner:
  the least value −8.2e−3 of the peak on the disk and −4.7e−3 on the ball without the floor, 0
  with it. A smooth and a sharp pulse stay above −1e−18 without it, so the pulse test, which has
  a smooth one, passed without the floor.
- **M0 across the glues between shells** was exercised by no test and no study: every centre
  was the origin, whose rays lie in those glues, so that the flux through them was exactly zero.
  With the centre at `(0.12, −0.08, 0.06)` the flux there is 4% of the largest on the ball (8%
  on the disk), and on `SevenPatchBall(0.4, 1.2, (2, 2))` at `h = 0.05` and 1/30, to `t = 0.75`,
  the errors are within 1.05 times the brick's, their L1 rates across the glues 1.82, 1.71, 1.77
  (the brick 1.82, 1.82, 1.97).
- **Matter across those glues in 3D**, as untested (the blast and the stars are centred too): a
  uniform state with a uniform field a fixed point to 8.6e−15; an entropy wave with
  `k = (π/2, π/3, −π/4)` at `N = 8, 12, 16` at 2.51, 2.53 in L1 and 2.14, 2.11 in L∞.
- **Noise finds no instability.** From random `A` and `Φ̃`, `ξ = 0`, the largest value grows
  linearly, less than on the brick: to 1.43 of its start against 1.58 on the disk (1565 steps),
  1.33 against 1.47 on the ball (235 steps). 1% noise in `D`, `τ` and `S` decays.

Five tests closed what these found, each failing or blind before: noise beside a kinked glue
against the floor and without it (`neutrino_ball_tests.jl`, quick in 2D; one step without the
floor leaves −9.0e−4 of the largest value) and a noisy pulse beside the smooth one (gate); the
neutrinos' balance with its centre off the origin, the flux between the shells asserted (quick
and gate), and the steady state from there (full); a uniform state through the ball's glues
(`ball_tests.jl`, gate) and the oblique entropy wave (full); noise in the potentials on the disk
(`kinked_disk_tests.jl`, full); `ADMMatter`'s `ρ ≥ 0` over the star's surface where it crosses
the glues (`adm_matter_tests.jl`, quick).

Left as new work: the first coupled run on a GPU; the cold DD2 star coupled on a ball whose
sphere is at 200 or beyond; whether `ℳ`'s excess outside the star falls with `h` (P6's finer
pairs again with the shorter bands, about 42 h of a node).

## Validation ladder

**2026-10-14, step 5 — The staggered scheme in 1D: smooth problems (rung 1a).**

`CODE.md`: "Where the fields live", "Field sets", "Reconstruction", "Riemann solver", "The
electromotive force for `A`", "The right-hand side", "Time integration", "Boundaries".
Waits: **AMR-1** (EOS-1, EOS-2 and 4b have landed; amended in step 0). *(Amended 2026-10-14:)*
AMR-1 has landed in TreeAMR 0.2.1, so step 5 waits for nothing; AMR-2 and AMR-3 have landed too,
so steps 6 and 8 need no workaround for them.

Changes:
- **`src/fieldsets.jl`:** creates `U`, `A_{1,2,3}`, `Φ̃`, `P`, `B_d`, `F_d` and `EMF_d` for
  D = 1, 2, 3, with the centerings for the missing dimensions.
- **`src/curl.jl`:** `curl_A!` over the stored faces, plus `𝔅̄`, and the cell average of `B`.
- **`src/reconstruction.jl`:** PLM (minmod, MC) with the positivity fallback.
- **`src/evolution.jl`:** `MHDProblem`, and the kernels in the order of "The right-hand side":
  - con2prim (stored), `q = ∇·E`, fluxes (closed), EMF (closed edges);
  - the divergence and sources, the `A` update, and the gauge;
  - `mhd_rhs!` (the explicit part), and `ohm_solve!` (the stage solver over owned cells, calling
    step 3);
  - the atmosphere stage limiter.
- **`src/driver.jl`:** `evolve!(T, case, Val(D); N, …)` on a uniform mesh, chunked, with `Δt`
  from the light-speed CFL.
- **Cases:** `src/cases/em_wave.jl` and `src/cases/alfven_wave.jl`.

Accept:
- **Vacuum EM wave** (`Vacuum`, periodic, N = 50…400): L1 rate ≥ 1.9 with MC **(predicted)**.
- **Circularly polarized Alfvén wave** (`IdealConductor`): L1 rate ≥ 1.8 **(predicted)**.
- **Conservation:** rest mass, `S_i` and `τ` to round-off (flat and periodic, so the total energy
  and momentum have no sources).
- **Purity:** the RHS is pure, and never mutates `u`.

*(Done, 2026-10-14, on `claude/step-5-staggered-1d`.)* *(Amended in step 5:)* as built, the
files are as listed, plus `src/fieldsets.jl`'s diagnostics set `X` (per-cell tallies of the
stage outcomes and the resets, reduced per chunk by `ohm_tally`); the driver is `evolve!(T,
case::MHDCase, Val(D); N, t_end, chunk, cfl = 2/5, limiter, …)` with a case as data
(`MHDCase`: `fields(x, t)`, `potential(x, t)`, the EOS, the model, the provider, `𝔅̄`, the box),
exact initial data and references (Gauss cell averages for `U`, point values for `A`, `Φ̃`);
the cases are `em_wave_case` and `alfven_wave_case`. The kernels are written for D = 1, 2, 3 and
validated in 1D. The tests are `test/scheme_tests.jl` (centerings, the AMR-1 round trip, `∇·𝔅`
on random `A` in D = 1, 2, 3, purity, the constructor's refusals, the reconstruction's
fallback, the reset, chunking) and `test/wave_tests.jl` (the two waves). Decisions, each
(proposed in step 5) in `CODE.md`: the background `𝔅̄` is the constant *densitized* field; the
recoveries' warm starts come from the state (`s = D s/D`), not from `P`, so that the RHS is
pure bit for bit; the reset writes back any policy repair, not the atmosphere alone; `cfl =
2/5`; PointValue width 4 for `A` and `Φ̃` until step 8; `q` by centered differences at the
owned cells; SSP3(4,3,3) stays the default tableau, with a new (open) question against
ARS(4,4,3).

*(Measured in step 5, Julia 1.11 and 1.13, one and four threads, identical:)*
- **Vacuum EM wave:** L1 rates 1.938 (`𝔈ʸ`, `𝔈ᶻ`), 1.912 (`A_y`, `A_z`), 1.914 (`S_x`, `τ`),
  2.00–2.02 (`D`, `D Yₑ`, `D s`); the prediction holds.
- **Alfvén wave:** 2.089 (`S_y`, `S_z`), 2.10 (`A_y`, `A_z`), 2.09 (`𝔈`'s ideal projection),
  2.78–2.85 (`D`, `S_x`, `τ`, `D Yₑ`, `D s`); the prediction holds for all but the state's own
  `𝔈`, which converges at 0.85 because SSP3(4,3,3) is not stiffly accurate (each step ends
  `O(Δt)` off the equilibrium the stages impose; `CODE.md`, "The partition"). ARS(4,4,3) lands
  on it (2.10) for one more explicit evaluation a step, 8% more wall time.
- **Conservation:** `D`, `S_i`, `τ`, `D Yₑ`, `D s` drift at most 0.016 ulp of their scale per
  step (asserted ≤ 8). No stage was repaired, no reset fired; every stage was `OHM_SIGMA_ZERO`
  (EM wave) or `OHM_IDEAL` (Alfvén wave), one recovery each.
- **Purity:** `u` comes back bit for bit and the same `u` gives the same `du` bit for bit after
  another state was evaluated; the stage solve writes only `𝔈`.
- Beyond the list: `∇·𝔅` on random `A` (ghosts included, a two-level forest) is 0, 1.4e−16 and
  2.9e−16 of `max |𝔅|` in D = 1, 2, 3; the Alfvén wave in `Float32` lands within 4e−5 of the
  `Float64` error; one chunk and four chunks of the same `Δt` are bit-identical; a step of
  SSP3(4,3,3) on 400 cells is 5.2 ms at one thread (Apple M3 Pro, 1.13).

**2026-10-14, step 6 — Shock tubes and the stiff limit in 1D (rung 1b).**

`CODE.md`: "Validation ladder" 1, "Floors, the atmosphere and the magnetosphere".
Waits: AMR-2 (workaround allowed). *(Amended in step 5:)* AMR-2 has landed, and `MHDProblem`
takes one boundary hook per evolved set. Step 6 also decides the (open) tableau question of
step 5 (`CODE.md`, "The partition"): SSP3(4,3,3) leaves each step's `𝔈` `O(Δt)` off the stiff
equilibrium, and the step limiter reads it.

Changes:
- **`src/cases/shocktubes.jl`:**
  - Balsara 1–5 (GRaM-X Table I);
  - the resistive shock tube swept over σ (Komissarov 2007; amended in step 6: Palenzuela et
    al. 2009 and Dionysopoulou et al. 2013);
  - the self-similar current sheet (Komissarov 2007);
  - Dirichlet hooks per set.
- A host tool for reference solutions: a finer run of the same code.

Accept:
- **Current sheet:** L1 rate against the analytic erf profile ≥ 1.8 **(predicted)**.
- **σ sweep:** the L1 distance to the `IdealConductor` solution decreases monotonically over
  σ ∈ {0, 10, 10², 10³, 10⁶}.
- **Balsara 1–5:**
  - L1 self-convergence against an 8× finer reference ≥ 0.7 **(predicted)**;
  - plateau states within 2% of the published exact solutions (Giacomazzo & Rezzolla 2006;
    values copied with citation) **(predicted)**.
- **The stage solve:** outcome counts per run are recorded, and no cell ever holds an unflagged
  NaN.

*(Done, 2026-10-14, on `claude/step-6-shocktubes`.)* *(Amended in step 6:)* as built:
- `src/cases/shocktubes.jl`: `shock_tube_case` (any Riemann problem along `x`, `𝔅̄ˣ` the normal
  field, ideal or zero `E`), `balsara_case` with `BALSARA` (GRaM-X's Table 1, Giacomazzo &
  Rezzolla's Table 4), `BALSARA_EXACT` (their Tables 7–11, total pressure), `BALSARA_PLATEAUS`
  and `plateau_state`/`plateau_error`; `resistive_tube_case`; `current_sheet_case` with a
  pure-Julia `erf_series`; `atmosphere_tube_case`; `shock_gas`, a Γ-law gas with a wide
  entropy window.
- **The resistive tube is not Komissarov's** (amended in step 6): Komissarov 2007 has a current
  sheet and stationary shocks swept over η, but no shock tube swept over σ. The tube is
  Palenzuela et al. (2009, §5.1.3) and Dionysopoulou et al. (2013): `(ρ, p, Bʸ) = (1, 1, 1/2)`
  and `(1/8, 1/10, −1/2)`, `Bˣ = 0`, `Γ = 2`, σ ∈ {0, 10, 10², 10³, 10⁶} — the plan's own set.
- **Dirichlet hooks per set** in `src/driver.jl` (`DirichletBoundary`, `case_boundary`,
  `boundary_at`): the matter's Dirichlet, the potentials' Dirichlet in the field, CPU-only until
  AMR-7 (new, added in step 6). `MHDProblem` takes any hook `boundary_at` maps to one of
  TreeAMR's at the fill's time.
- The reset in its two roles (`reset_atmosphere!`, `reset_step!`), with the step limiter's
  injection in `ohm_tally`; `profile_1d`; `magnetization = +∞` at `D ≤ 0`.
- Host tools: `bin/shocktube_reference.jl` (the 3200-cell references in `test/data/`, how they
  were made in its header) and `bin/tableau_comparison.jl` (the table in `CODE.md`, "The
  partition").
- Tests: `test/shocktube_tests.jl`, `test/resistive_tests.jl`, `test/atmosphere_tests.jl`, and
  an AMR-7 probe.

*(Measured in step 6, Julia 1.11 and 1.13, one and four threads, identical; `CODE.md`,
"Validation ladder" 1b, has the rest:)*
- **Current sheet:** the prediction does not hold as stated. Against the erf profile the L1
  distance saturates at 1.1e−3 of `B₀` by 200 cells, the profile's own distance from the system's
  solution (the fluid's response and the displacement current). The acceptance is amended to the
  order against the next finer run, 2.53 and 2.58 (asserted ≥ 1.8), with the distance to the
  profile at Komissarov's resolution recorded (9.3e−4 at 200 cells, `t = 9`; asserted ≤ 2e−3).
- **σ sweep:** monotone, 0.392, 0.202, 0.0611, 0.0134, 1.73e−5 (L1 of `𝔅ʸ`, 200 cells), as
  `σ^−0.96` from 10³ to 10⁶; no fallback, at most 6 recoveries a stage.
- **Balsara 1–5:** self-convergence ≥ 0.7 for tests 1, 4, 5 and test 2's `τ`, `𝔅ʸ`; test 2's
  `D`, `S_x` at 0.66, 0.67 (a contact's `h^{2/3}`); test 3 not asymptotic below 800 cells (its
  dense shell), rates −0.02 to 0.53. The tests assert the measured rates. Plateaus within 2% in
  every window but test 3's `R4` (4.7% at 400 cells, 1.3% at 800); the thinnest regions have no
  window at 400 cells.
- **The stage solve:** every Balsara stage `OHM_IDEAL`; the resistive tube's and the current
  sheet's branch counts in `CODE.md`; no fallback in any default-tableau run; no non-finite
  value in any state (a negative `D` in a stage predictor is flagged non-finite by EntropyEOS and
  repaired inside the stage).
- **Atmosphere:** a 10⁸ ratio held, `ρ ≥ ρ_atm`; the step limiter's injection (`−8.4e−12` of
  rest mass hydrodynamically, `2.5e−8` magnetized with the cutoff, of 0.5) equals the totals'
  change to rounding.
- **The tableau:** SSP3(4,3,3) stays the default (decided in step 6 on the comparison in
  `CODE.md`, "The partition"; the open question is closed).
- **Atmosphere:** a shock tube with a 10⁸ density ratio exercises the limiter.

**Step 3.** The σ × magnetization sweep of the implicit stage solve that
rung 1 names was done in step 3, pointwise, on stage problems with a known
solution ("The implicit stage solve"); rung 1 records the branches an
evolution takes.

**Step 5.** Rung 1a was measured in step 5 (`test/wave_tests.jl`).

**Step 6.** Rung 1b was measured in step 6 (`test/shocktube_tests.jl`,
`test/resistive_tests.jl`, `test/atmosphere_tests.jl`). Proposed in step 6:
`plateau_error`; the current sheet started from the profile at `t = 1` with
the quasi-static `Eᶻ = ∂ₓBʸ/σ`; `atmosphere_tube_case`.

The resistive shock tube's citation was amended in step 6: Komissarov 2007
has no σ sweep, and the published tube is a Brio–Wu tube with `Bˣ = 0`,
not Balsara 1.

The current sheet: PLAN.md predicted an L1 rate ≥ 1.8 against the erf
profile, but the profile solves the diffusion limit and not the system, so
the distance saturates; the order was therefore measured against the next
finer run (amended in step 6). At Komissarov's 200 cells and `t = 9` the
distance to the profile was 9.3e−4 until step 8 prescribed the potentials'
low walls (9.6e−4 since).

The atmosphere tube, magnetized, as measured in step 6: the reset wrote
33,263 cells as the stage limiter and 11,054 as the step limiter and
injected `2.5·10⁻⁸` of rest mass and `6.9·10⁻⁸` of energy into the box
holding 0.5 of rest mass; the stages were 48,362 `OHM_SIGMA_ZERO` (the
cutoff), 111,572 fixed point and 66 Newton (61 from the ideal seed); no
fallback, at most 6 recoveries.

The potentials' relative Dirichlet hook (AMR-7) was chosen in step 6 for
potentials that grow in time.

**2026-10-15, step 8, decided by Erik.** The gauge damping `ξ = 16/L` on
every mesh (amended in step 8). Rung 2a's numbers before it: the Alfvén
wave along the diagonal's `A_x` rate 2.77 (MC) and 2.05 (WENO-Z, L1
3.67e−4, 8.62e−5, 2.14e−5), WENO-Z's drift 1.43 ulp. Nothing else the suite
printed moved; the 3D blast's `∇·𝔅` went from 1.2925e−16 to 1.2929e−16 and
the tilted field loop's `𝔅ᶻ` ratio in its 14th digit.

**2026-10-15, step 7 — 2D and 3D, and higher-order reconstruction (rung 2a).**

`CODE.md`: "Where the fields live", "Reconstruction". Waits: none.

Changes:
- **The scheme in D = 2, 3:** the 2D and 3D paths of steps 5–6, with the curl, the EMF in every
  direction, and the gauge at vertices.
- **Reconstruction:** PPM, WENO-Z and MP5, with `G = 3`.
- **Cases:** cylindrical explosion, magnetic rotor, Orszag–Tang, and field-loop advection on a
  uniform mesh.

Accept:
- **∇·B:** `max|∇·𝔅| h / max|𝔅| ≤ 1e−12` at every step of every 2D/3D run.
- **Direction independence:**
  - a 2D run that is translation-invariant in y equals the 1D run, bit for bit;
  - a run along y equals the run along x, transposed.
- **Higher order:** the Alfvén-wave rates of PPM, WENO-Z and MP5 are recorded.
- **Symmetry:** the rotor's and the explosion's symmetries hold to round-off.
- **Conservation:** `D`, `S_i` and `τ` to round-off.
- **3D:** a smoke run.

*(Done, 2026-10-15, on `claude/step-7-multid`.)* *(Amended in step 7:)* as built:
- **The 2D and 3D paths needed no change in the right-hand side.** Step 5's 2.7e−15 between a
  `y`-invariant 2D run and the 1D run was the initial data alone: the `3^D` Gauss weights
  multiplied out round a constant. The cell average is now the three-point rule one dimension
  at a time in difference form (`src/driver.jl`), and the runs agree bit for bit.
- **Reconstruction** (`src/reconstruction.jl`): `limiter` gains `:ppm`, `:wenoz`, `:mp5`
  (`G ≥ 3`, checked); every method an offset in the differences `q_k − q₀`, so a constant is
  reconstructed exactly and the offsets are odd and mirror-symmetric bit for bit. The EMF's
  corner `E` is `E₀ + δ_a + δ_b` with the method's offsets. MP5 runs at `cfl = 1/5`
  (`default_cfl`), its bound `1/(1 + α)`; at 2/5 it blew up Balsara 3.
- `max_div_B` and `evolve!`'s `after_step` monitor; `extruded_case`, `turned_case`,
  `oblique_case` (`src/cases/geometry.jl`); `cylindrical_explosion_case`,
  `magnetic_rotor_case` (GRaM-X), `orszag_tang_case`, `field_loop_case` (Beckwith & Stone
  2011) in `src/cases/multid.jl`; `bin/reconstruction_comparison.jl`.
- Tests: `test/reconstruction_tests.jl`, `test/multid_tests.jl` (direction independence),
  `test/multid_cases_tests.jl` (the diagonal wave and the standard tests); in
  `test/shocktube_tests.jl` the Balsara convergence testset is renamed to what it asserts, and
  Balsara 3 under PPM is asserted against PPM's own reference (`test/data/balsara3_ppm.ref`).
- TreeHydro has no PPM, WENO-Z or MP5 (the brief said it had): they are written here from
  the papers.

*(Measured in step 7; `CODE.md`, "Validation ladder" 1b and 2a, has the rest:)*
- **∇·B:** at most 2.4e−16 of `max |𝔅|` after every step of every 2D and 3D run (≤ 1e−12).
- **Direction independence:** bit for bit (`isequal`) between the 1D Alfvén wave and its
  extrusions in 2D (MC, PPM, WENO-Z, MP5) and 3D (MC, WENO-Z), and for Balsara 1 with Dirichlet
  faces; turned runs equal the turned runs with `==` — bit for bit but the sign of an exact
  zero, which `0 − 0 = +0` fixes whichever way the axes are turned.
- **Higher order:** Alfvén wave `S_y` rates 2.67 (PPM), 2.00 (WENO-Z, MP5) against MC's 2.09,
  errors 9× and 17× below MC's at 400 cells; the scheme stays second order (recovery from
  cell averages). Along the diagonal in 2D: 2.21–2.77 (MC), 1.97–2.05 (WENO-Z).
- **Symmetry:** explosion 2.5e−17 (minmod, 64²), rotor 2.6e−27 (MC, 64²); Orszag–Tang 1.9e−13,
  set by the recovery's tolerance of 1e−12 (5.3e−15 with it at 1e−14), asserted ≤ 1e−11; 3D
  periodic blast exactly symmetric. A closed box is not mirror-symmetric at its faces: the
  potentials' Dirichlet hook evolves the low boundary vertex and fills the high one (1.3e−4
  in a 16³ box whose faces the precursors reach; `CODE.md`, "Boundaries").
- **Conservation:** Orszag–Tang 0.056 ulp of a total's scale a step (0.037 at 1.11), field loop 0.25, the
  oblique wave 1.6 (asserted ≤ 8).
- **3D:** the spherical blast, 16³, 8 steps in the suite (15 once), no repair, no reset.
- **Balsara per reconstruction:** the table in `CODE.md`; PPM converges on Balsara 3
  (0.49–0.56 against itself), WENO-Z and MP5 do not usefully; WENO-Z and MP5 miss 2% in
  Balsara 4's `R4`, PPM in Balsara 2's `R5` (2.8%).

**Step 7.** Rung 2a was measured in step 7 (`test/multid_tests.jl`,
`test/reconstruction_tests.jl`), and the per-reconstruction Balsara table
of rung 1b (`bin/reconstruction_comparison.jl`) too. The suite's assertion
of Balsara 3 under PPM against PPM's own 3200-cell reference
(`test/data/balsara3_ppm.ref`, rates ≥ 0.4, every plateau within 2%) was
added in step 7. Step 7 changed the initial data's Gauss average, which
moves Balsara 1's MC reference in the last bit; the MC references were not
regenerated.

Translation invariance: step 5's 2.7e−15 was the initial data's Gauss
weights (amended in step 7: "The partition", the driver).

Decided in step 7: the turning claim is stated with `==` (the sign of a
zero is the one freedom); and for Orszag–Tang, "to round-off" means to the
recovery's tolerance where the recovery iterates.

The 3D blast in step 7 ran on the periodic `[−2, 2]³`; in a closed box it
was not symmetric, at the faces (see "Boundaries", measured in step 7).

**Step 8.** Rung 2b was measured in step 8 (`test/refinement_tests.jl`,
`test/refinement_cases_tests.jl`). With both walls prescribed (AMR-8's
workaround, "Boundaries") the 3D blast became symmetric bit for bit in the
closed box, where the suite then ran it; so did the explosion on
`[−2, 2]²` at 32² (amended in step 8).

Rung 2b's numbers before the end of step 8 (TreeAMR 0.2.2: the potentials
`A_j` conservative along the edge, AMR-9, and the matter's ghost fill in
primitives, PointValue width 2, AMR-10), each followed by the re-measured
value in brackets that `CODE.md` now gives:
- Conservation at coarse-fine faces: every total but `𝔈`'s drifted 0.008
  [0.013] (1D) and 0.12 [0.12] (2D) ulp of its scale a step on static
  two-level meshes with the flux fixup, 1.5·10¹⁰ [1.8·10¹⁰] and 3.3·10¹¹
  [5.4·10¹¹] without; through regrids, 0.017 [0.015] (Balsara 1, tracked,
  ten regrids) and 0.036 [0.037] (the rotor, two).
- Magnetic flux: the rate through every coarse face on a coarse-fine face
  equalled the fine faces' sum to 1.7e−18 (2D) and 8.7e−19 (3D) of the
  largest rate with the EMF correction, 0.85 and 0.48 of it without. As a
  state, the flux through the plane drifted 5.8e−4 of its scale across a
  level — the potentials' operators, AMR-9. *(Amended in step 8, AMR-9
  landed:)* with `A_j` conservative along the edge the state holds too
  (the numbers in `CODE.md`).
- The field loop across a coarse-fine face: at `t = 1/2`, 0.801 [0.803] of
  its initial energy, L1(`A_z`) 1.6e−6 [1.56e−6]; at `t = 4`, 0.584
  [0.589] and 4.2e−6 [4.16e−6].
- The interface order and the gauge damping: width 4 L∞ 2.04 [1.97] in 1D,
  2.02 [1.85] in 2D, width 2 0.91 [0.88] and 0.33 [0.08]; `ξ = 16/L`
  cleared 97% [99.95%] of a gauge pulse's spurious field within two light
  crossings.
- The tracked shock tube: conserved to 0.017 [0.015] ulp a step.

The atmosphere across a coarse-fine face, *(amended in step 8, AMR-10
landed:)* the ghost fill prolongated the primitives, width 2 (proposed): no
ghost inadmissible or below the atmosphere, hydrodynamically and magnetized
(where conserved ghosts had 33 repaired recoveries), but 5.6e−9 of rest
mass injected hydrodynamically against the conserved fill's 1.5e−11; at
width 4, 5.4e−4 of energy, and a blow-up magnetized (the tables in
"Refinement").

The magnetized atmosphere tube *(amended in step 8)*: **the magnetized tube
is chaotic at rounding level**, and its fallbacks, injected energy and
largest `W` are not properties of the scheme: perturbing its initial state
by 10⁻¹⁵ (twelve runs, on the tree before step 8's primitive ghost fill and
after it) gives 0 to 144 fallbacks of its 160,000 cell-stages, an injected
energy from 3.9·10⁻⁸ to 2.1·10⁻⁶ and a largest `W` from 4.6 to 90, while
every run stays finite, above the atmosphere, and conserves the totals but
for exactly what the reset injects. The primitive ghost fill, whose owned
`P` differs from the recovery's by rounding, moved the suite's run to 92
fallbacks, `2.5·10⁻⁸` → `5.0·10⁻⁸` of rest mass and `6.9·10⁻⁸` →
`1.7·10⁻⁶` of energy, and `W` 4.69 → 6.63; the test then asserted no
fallback hydrodynamically and a fallback rate of at most 0.2% magnetized
(proposed in step 8). The same holds for step 6's tableau comparison: "SSP3
no fallback, ARS 7" on this tube is one draw from that spread, and the
decision for SSP3(4,3,3) rested on its other rows (the near-vacuum
rarefaction, the ideal atmosphere). The hydrodynamic tube is not chaotic:
both fills give its numbers to every digit.

**What the end of step 8 moved elsewhere** (measured, every line the suite
prints, before and after, Julia 1.13): the symmetric walls and the relative
hook moved nothing a uniform-mesh case prints; the primitive ghost fill,
whose owned `P` goes through `P_from_W`, moved the uniform runs in their
last digits — the waves' L1 errors in the 12th to 15th, every rate to the
digits recorded unchanged, the drifts (Alfvén 0.0059 → 0.0046 ulp a step,
PPM 0.011 → 0.0056), the shock tubes' L1 errors in the 11th to 13th digit
(Balsara 3 under PPM in the 10th) and their boundary budgets within
3·10⁻¹⁴, the uniform flows through the faces 4.4·10⁻¹³ … 1.5·10⁻¹² of a
variable's scale, the current sheet's distance 9.559329e−4 → 9.559339e−4,
Orszag–Tang's asymmetry 1.9e−13 → 3.8e−13 (the recovery's tolerance;
asserted ≤ 1e−11), the rotor's drift 2.9e−16 → 4.0e−16; the 1D/2D/3D bit
identity, the turned runs and every mirror symmetry on a uniform mesh hold
bit for bit. Chaotic at rounding level, and so moved further: the
magnetized atmosphere tube (rung 1b), the near-vacuum rarefaction under ARS
(2.1e−10 → 2.7e−10, resets 152/114 → 161/118) and the ideal magnetized
atmosphere under ARS (2.6·10⁴ → 1.6·10⁴ of rest mass injected, `W` 49 →
100); SSP3(4,3,3)'s rows of both are the same to the digits recorded. The
3200-cell references in `test/data/` are not regenerated (proposed in step
8).

**2026-10-16.** The investigation of the magnetized atmosphere tube
(`bin/front_investigation.jl`): the cause — the field's truncation error in
the fluid's share, amplified by EntropyEOS's repairs at the edge of the
valid range — and the sweep of fixes, under "Floors, the atmosphere and the
magnetosphere".

**2026-10-21.** The decision of 2026-10-21 (a floored state is the
atmosphere at rest; the tube's policy sets `collapse_to_atmosphere`), under
"Floors, the atmosphere and the magnetosphere": the magnetized tube is then
deterministic with no fallback, and the suite's run prints `W` 4.80,
injected −1.18·10⁻⁸, −7.4·10⁻⁷.

**2026-10-22, decided by Erik.** The magnetized tube's assertion of a
fallback rate of at most 0.2% was replaced by "no fallback" magnetized as
well. *(Amended 2026-10-22:)* the ideal atmosphere's row of step 6's
tableau comparison was the policy artefact, and the re-measured comparison
in "The partition" — ARS 23 fallbacks, SSP3 none, both deterministic — is
what the tube said then.

**2026-10-23, decided by Erik.** The matter's ghost fill became the
parent-centred one: the atmosphere across a coarse-fine face then injects
−1.6e−11 of rest mass, as the conserved fill's.

**2026-10-24, EntropyEOS 2.0.** Without the option (`collapse_to_atmosphere`)
on 2.0's projection the magnetized tube's suite run prints the same; across
48 perturbed runs every one is clean, but no longer the same run.

**2026-10-30.** With the step cache the uniform flow crosses the box to the
recovery's tolerance (at most 8.4e−11 after 13 steps and 3.6e−10 after
1000; asserted `≤ 10³·tol` and `≤ 2·10³·tol`). Before, it crossed the box
unchanged to 1.7e−12 of its scale under either tableau.

**2026-11-02, step 9 — Analytic curved backgrounds (rung 3).**

`CODE.md`: "Metric providers", "Validation ladder" 3. Waits: none.

Changes:
- **The `Analytic` provider** at cells, faces, edges and vertices.
- **Kerr-Schild cases:** the Wald solution (`Vacuum`), and the Michel monopole or magnetized Bondi
  flow (`IdealConductor`).
- **The interior:** inside `r < r_in` (within the horizon), the state is relaxed to the analytic
  solution each stage. This is position-only, as TreeGH's interior is **(proposed)**.

Accept:
- **Stationarity:** for both cases, the L1 drift from the exact stationary solution after
  `t = 50M` converges at ≥ 1.8 **(predicted)**. *(Measured in step 9: **fails** — at `h = M/4,
  M/8, M/16` Wald's `D` 0.94 then 0.08 and its charge −0.11, the magnetized Bondi flow 1.1–1.2.
  Located in round 2 (`CODE.md`, "Validation ladder" 3, "Where the error lives"): Michel's flow
  alone converges at 2.4; the field cases carry a mode that grows through the potentials'
  relative Dirichlet hook (AMR-7), which copies the evolved potential's gauge drift across the
  face, closed through the Lorenz gauge; with the case's potential itself in the ghosts both
  cases are stationary and converge at 1.9–2.3 in `D` and `τ` (`M/4 → M/8`). The fix is a
  boundary design change, proposed for Erik. The suite asserts the short form, `t = M/2`, at
  ≥ 1.6, measured 1.73–2.48.)* *(Round 3, option 1 as built, decided by Erik 2026-11-03: the
  static potentials' boundary is the case's own; re-measured at `M/4`, `M/8`, `M/16`: `D`
  1.93–2.34, `τ` 2.06–2.27, Wald `𝔈` and `S_x` 1.94–2.01 — **holds**; Bondi's `S_x` and `𝔈`
  1.69 and 1.71 at `M/4 → M/8` (**fail**, measured, not loosened), 1.82 and 1.83 at `M/8 →
  M/16`; the charge 1.49–1.68. `CODE.md`, "Validation ladder" 3.)* *(Measured in step 9: holds
  on `M/8 → M/16`, the pair it is judged on (decided by Erik 2026-11-03): `D` 1.98–2.22, `τ`
  2.06–2.13, `S_x` 1.82–1.96, `𝔈` 1.83–2.01; the `M/4 → M/8` rates stand as measured, `M/4`
  putting only 8 cells between the hole's centre and the horizon.)*
- **Charge:** `|q|` from `∇·E` is recorded.
- **∇·B** at round-off.

*(Built, 2026-11-02, on `claude/step-9-curved-backgrounds`, and **open**: the stationarity
prediction fails — see "Accept" and `CODE.md`, "Validation ladder" 3; Erik wants the error
located before the step counts as done. `CODE.md` "Metric providers", "The interior" and
"Validation ladder" 3 have the details, marked "proposed/measured in step 9".)* *(Done,
2026-11-05: the error was located and fixed in round 3, option 1. Step 9 was accepted as is by
Erik, round 4's spinning Wald drift included. Black holes are left for future work; see
`CODE.md`, "Known risks".)* As built:
- **The provider** needed nothing new: every kernel already evaluated `point_metric` at its own
  point (cells, faces, edges, vertices) and `metric_gradient` at the cell since step 5.
  Measured: 102 ns and 234 ns a call on an EPYC 7532, **44% of a step** on the 16³ spherical
  blast (`Flat` against a Kerr-Schild hole of mass `10⁻³⁰⁰`); kept pointwise
  (*decided by Erik 2026-11-03: pointwise, no cache*; caching is step 10's, for `GHMetric`).
  The asked-for deduplication of the gauge terms' vertex and edge evaluations is not done:
  no point repeats within a kernel invocation, and sharing across invocations needs storage
  or restructured kernels (`CODE.md`, "Metric providers"; for Erik). `bin/metric_cost.jl`.
- **The cases** (`src/cases/kerr_schild.jl`): `wald_case` (Wald 1974 at `a = 0`, `Vacuum`) and
  `bondi_case` (Michel's flow in a radial monopole, `IdealConductor`) on a Schwarzschild hole
  in Kerr-Schild coordinates, each exact for matter and fields, the matter Michel's
  accretion flow (`MichelFlow`) in both. **Magnetized Bondi, not the Michel monopole**, and
  **`a = 0`** (both proposed, reasons in `CODE.md`; accepted by Erik 2026-11-03). On the
  **octant** `[0, 4M]³` with the hole at its corner and Dirichlet faces from the data (proposed;
  accepted by Erik 2026-11-03): the monopole's Dirac string
  leaves through the corner, and the octant is an eighth of the box. No 1D or 2D reduction
  exists in Cartesian Kerr-Schild.
- **The interior** (`src/interior.jl`, `HoleInterior`, **proposed**): inside `r < r_in` the
  reset pastes the case's solution — cell averages, point values — first, as stage and step
  limiter, position-only; `r_in = M`. Measured at `h = M/4` to `t = 50M`: outside the horizon
  every variant — both roles, the step limiter alone, the stage limiter alone, `r_in = M/2`,
  `3M/2`, no interior — drifts alike to 2%; the interior decides only the inside's health (the
  stage limiter alone or none leave the reset working there every step; `r_in = M/2` resets
  Bondi cells). Proposed: both limiters, `r_in = M`, for Erik.
- **Diagnostics** (now in `CODE.md`, "The interior"). `bin/curved_stationarity.jl` runs the
  study.
- **Tests** (`test/curved_tests.jl`, 72): Michel's flow against its definitions, `curl A =
  √γ B`, the right-hand side of the exact states second order outside `2M`, the drift after
  `t = M/2` at `h = M/4`, `M/8`, `∇·𝔅` and the charge, the interior after every step, and the
  curved-space bit identity of the step cache (one integration = two = a restart).

**Step 9.** Rung 3 was built and measured in step 9 (proposed in step 9
unless marked); the plan's choice of the magnetized Bondi flow over the
Michel monopole was made there. The spinning Wald case was first a
follow-up proposed for Erik: a spinning Wald case "could carry a passive
fluid at the floor and be measured on `𝔈` and `𝔅` alone (under `Vacuum`
nothing couples)".

Stationarity: PLAN.md predicted that the L1 drift after `t = 50M`
converges at `≥ 1.8` **(predicted)**; *measured in step 9: fails — Wald
saturates, the magnetized Bondi flow converges at first order; the cause is
located below, and the prediction holds without it at `h = M/4 → M/8`.* The
table of that study (the relative hook) is in `CODE.md`, "Validation
ladder" 3, "With the relative hook".

**Step 9, round 2.** "Where the error lives" was measured in step 9,
round 2. The absolute hook was then a process-local diagnostic
(`abshook`), "a diagnostic for these time-independent potentials". At
`M/16` (jobs 588223, 588224, amdq, 64 threads) the runs with it were at
`t = 10M` when the Symmetry tunnel dropped: Wald `D` 6.035e−4 → 1.328e−4
(**2.18**), `𝔈ˣ` 1.179e−4 → 2.937e−5 (2.01), Bondi `D` 1.650e−3 → 4.211e−4
(1.97), `𝔈ˣ` 1.068e−4 → 2.995e−5 (1.83), against `M/8` at `10M`; their
`t = 50M` rows were in `/mnt/beegfs/eschnetter/claude/
treegrrmhd-step9-5882{23,24}-part1.log`, unread.

**Step 9, round 3.** Re-measured with option 1 as built (jobs
588498–588503): at `M/4` and `M/8` the new default reproduces the round-2
diagnostic to every printed digit, the same arithmetic; at `M/16` (jobs
588502, 588503) the same, the round-2 rows, and so the rates of the table.

**2026-11-03, decided by Erik: option 1** — the case's own potential in the
ghosts where it does not depend on `t`. The process-local diagnostic of
round 2 (`abshook`) is gone. The `M/16` runs of round 2 with the
diagnostic hook (jobs 588223 on cn085, EPYC 7532, and 588224 on cn112, EPYC
8534P), outside `2M` at `t = 50M`: their values (Wald's flat from `15M` to
`50M`) and rates are those `CODE.md` gives under "Re-measured with
option 1 as built" ("Validation ladder" 3).

**2026-11-03, accepted by Erik.** Rung 3's magnetized Bondi flow rather
than the Michel monopole (the plan's choice, made in step 9), `a = 0`, and
the octant `[0, 4M]³`. *(Resolved 2026-11-03: Erik wants [the spinning Wald
case], as step 9's round 4.)*

**2026-11-03, decided by Erik.** The stationarity prediction is judged on
the finest pair, `M/8 → M/16`; the `M/4 → M/8` rates 1.69 and 1.71 stand as
measured.

**Step 9, round 4 (asked by Erik 2026-11-03).** The spinning Wald case
(`spinning_wald_case`, `SpinningWald`), with `gauge_damping` new on
`MHDCase`. Its verdict was measured in step 9, round 4: the prediction fails
on the finest pair at `t = 50M`, for both spins. "Not localised further;
for Erik (round 4 asked for the measurement, not a fix)." On the paste's
ball at `a = 0.9M`, "For Erik: the paste's ball in Kerr-Schild `r`, or one
Euclidean radius `ρ` chosen to contain `r₋` in the plane …; not decided
here."

**2026-11-03, step 9.** **Round 4: a spinning Wald case** *(asked by Erik 2026-11-03; acceptance written before the
code)*. Wald's uncharged field `𝒜 = (B₀/2)(ψ + 2a η)` (`ψ = ∂_φ`, `η = ∂_t`, lowered) on a Kerr
hole in Kerr-Schild coordinates, `Analytic(KerrSchild(M, a))`, `a = M/2` and `0.9M`, under
`Vacuum`; a passive fluid near the floor, which nothing couples to the field but the charge's
convection; the potential stationary, so `static_potential = true` (option 1), with `Φ̃ ≠ 0`; the
interior the default paste at `r_in = M` (decided by Erik 2026-11-03). Accept:
- **Pointwise:** the field is the curl of the potential (`√γ B`), and Maxwell's equations hold
  by finite differences of the case's own functions: Gauss (`∂ᵢ𝔈ⁱ = 0`), Ampère (the flux of `𝔈`
  divergence-free), the Lorenz gauge; the field is uncharged (the flux of `𝔈` through a sphere
  around the hole vanishes).
- **Stationarity:** the L1 drift of `𝔈` and `𝔅` outside the horizon after `t = 50M` converges at
  `≥ 1.8` **(predicted)**, judged on the finest pair. **(Measured in step 9, round 4: fails.**
  `M/8 → M/16` at `50M`: `a = M/2` `𝔈` 1.55, 1.04, `𝔅` 0.79–0.89; `a = 0.9M` (ball in
  Kerr-Schild `r`) `𝔈` 1.80, 1.80, `𝔅` 1.34, 1.93, 1.12. Second order at `10M` for both, and to
  `35M` at `a = M/2`; the coarse pair 1.81–2.46 throughout. `a = M/2` grows late in the outer
  region, `a = 0.9M` steps up between `10M` and `15M` near the ergoregion; `CODE.md`, "The
  spinning Wald case". Not localised further. *Accepted as measured by Erik 2026-11-05; its
  localisation is left for future black-hole work.*)*
- **∇·𝔅** at rounding. *(Measured: 1.05–1.47e−16 of `max |𝔅|`.)*
- **The interior:** `r_in = M` and the uncounted radius `(r_in + r₊)/2` inside the horizon,
  `r₊ = M + √(M² − a²)`, with the test for "inside" stated (Kerr-Schild `r` is not the Euclidean
  radius); the paste's ball in Euclidean against Kerr-Schild `r` measured, not decided.
  *(Measured: at `a = M/2` both are inside `r₊` and contain `r₋`; at `a = 0.9M` the Euclidean
  ball misses `r₋` in the plane and the drift grows — `𝔈ˣ` 8.1e−3 and 3.1e−2 at `M/4`, `M/8`
  after `50M`, against 7.8e−4 and 2.0e−4 in Kerr-Schild `r`. The default stays Euclidean.
  *Left for future black-hole work, Erik 2026-11-05.*)*
- **The fluid** must not dominate: resets beyond the uncounted radius reported, not special-cased.
  *(Measured: it does not dominate the field — `ρ = 1` moves `𝔈`, `𝔅` by 1–5% at `M/8` — but its
  resets fill the box, about 2.7·10⁹/1.0·10⁹ stage/step at `M/16`; none with `ρ = 1`.)*
- **Suite:** a short test within the current budget; the `50M` study in `bin/` on Symmetry.
  *(Measured at 0858776: 26442 tests, every run passing whole, 14m48s at one thread; the study
  is `bin/curved_localise.jl kwald`.)*

**2026-11-05.** The spinning Wald case was accepted as measured by Erik:
step 9 closes on it, and the runs that would separate the causes are left
for future black-hole work; the paste's ball at high spin is left for
future black-hole work too (Erik, 2026-11-05; "Known risks").

**2026-11-06, decided by Erik.** Rung 4 runs on `Analytic(TOVMetric)`, with
no TreeGH. Rung 5's "the frozen TreeGH metric, through its adapter,
reproducing rung 4" was added 2026-11-06.

**Step 10.** Rung 4 was measured in step 10. PLAN.md's predictions, each
marked **(predicted)** until then: the drift after `200M` converges at
`≥ 1.5` — measured: holds for both reconstructions; rest mass to
round-off, net of the outer boundary flux — measured: holds; F, H1 and H2
within 3% of Font et al. 2002 — measured: holds at `h = 0.375`, H2 fails
at `h = 0.5`.

**Step 10 — The TOV star in the Cowling approximation (rung 4).** Measured against the step's
acceptance list (`PLAN.md`, step 10):
- **Stationarity**, the central-density drift after 200 M predicted to converge at ≥ 1.5:
  *(Measured in step 10: holds — MC 2.52, 3.32 and 2.80 at `h = 0.75 → 0.5 → 0.375 → 0.25`,
  PPM 2.68 and 2.45 to 0.375; `CODE.md`, "Validation ladder" 4.)*
- **Conservation**, rest mass to round-off, net of the outer boundary flux: *(Measured in step
  10: holds — the change of the total `D` is the reset's injection to `≤ 7.7·10⁻¹⁵` of 1.506 in
  every run, to `2000M`; nothing leaves through the outer faces.)*
- **Modes**, the F, H1 and H2 frequencies predicted within 3% of Font et al. (2002)'s Cowling
  values: *(Measured in step 10: holds at `h = 0.375` — F −0.89%, H1 +0.00%, H2 +2.20% over
  886 M, PPM; at `h = 0.5` H2 fails, −7.97%; the modes damp within about 500–900 M, so the
  2000 M and 1000 M runs were stopped at 1918 M and 886 M; `CODE.md`, "Validation ladder" 4.)*
- **Floored cells** at a coarse-fine surface for width 1, width 3, and limited (AMR-4), which
  decide the prolongation (open): *(Measured in step 10: width 3 bounded stays, decided by Erik
  2026-11-08; the unbounded operator lets the reset remove 9.5% of the star by 200 M, width 1 is
  twice as diffusive; `CODE.md`, "Validation ladder" 4, "What the star decides".)*
- **Light-cone against split speeds** on the star, which decide the Riemann speeds (open):
  *(Measured in step 10: the light cone stays, decided by Erik 2026-11-08; the split speeds blow
  up after 105 M at `h = 0.75`; `CODE.md`, "Riemann solver".)*

**Step 10, round 2.** Measured against the round's acceptance list for the contract (`PLAN.md`,
step 10):
- Through the sampled ADM adapter and `Mv`, `g` and `∂g` predicted to converge at 4th order at
  every centering, `K` at 4th order, the vertices bit for bit: *(Measured 2026-11-08: holds on
  Kerr-Schild — 4.52–4.72, the vertices 5.87, the owned vertices bit for bit; on the star
  3.68–3.95 off the surface, but `∂_j g_ab` at **1.67 in the layer `|r − R̄| < 4`**, where the
  metric's third derivative jumps; no fallback.)*
- The Cowling star through `VertexMetric` predicted to reproduce its `Analytic(TOVMetric)` run
  to 200 M, the difference converging at 4th order, with no fallback: *(Measured over four
  steps: 1.21e−3 → 4.76e−5 of the steps' change at `h = 0.8 → 0.4`, rate 4.67, no fallback.)*

**2026-11-08.** GH-1 landed; rung 5 still needs GH-2 to GH-4.

**2026-11-09, step 10, round 2.** The Cowling star through `VertexMetric`: *(Measured to 200 M on
2026-11-09, PPM at `h = 0.5`, 0.375, 0.3 for both metrics (Symmetry jobs 593624–593629): no
fallback; the central density's difference at **3.94, 3.96**, the conserved variables' L1 inside
and in the surface layer at 2.8–4.4, about 3.7 on the whole; only the advected `√γ D s` just
outside the surface does not converge (its largest difference 1.2e−6 → 1.6e−6 at `r ≈ 9.1–9.2`,
the layer's L1 at 2.03 on the finest pair): its ratio `s★` leaves the window there (−410 …
1220), since the reset rewrites `D s` only in repaired cells, while the recovered `s` and `T`
agree. Holds; `CODE.md`, "As built in step 10, round 2". The vertex metric's step costs 2.0–2.5
times less than `Analytic(TOVMetric)`'s.)*

**2026-11-11, step 11: the studies to 1000 M.** Jobs 595407–595409
(`h = 0.6, 0.5, 0.375`, `γ0 = 1/(10M)`) reached 1000 M; on amdpreq the
`h = 0.375` run was pre-empted ten times and resumed from its checkpoints.
`CODE.md`, "Validation ladder" 5, has the results. Measured against
`PLAN.md`'s predictions:
- the constraints at ≥ 1.8 away from the surface: *(holds inside on the
  finer pair to 1000 M; outside it falls to 1.74 after about 500 M)*;
- F, H1 and H2 within 3% of Font et al. (2002), Table II: *(F holds,
  +0.67% at `h = 0.375`; H1 +8.38% and H2 −10.56% over the whole run.
  H2's window holds a spacetime line at 5.29 kHz, the strongest line of
  `ℋ`. Over `[0, 500]` M alone, H1 is +2.5–3.2% and H2 +1.3% at
  `h = 0.375`, a window chosen after seeing the spectra)*;
- rest mass to round-off: *(1e−14 to `t = 1` in the suite; over 1000 M,
  1.0e−9 to 2.6e−10 of 1.506 net of the reset, converging at about 3)*.

**2026-11-11, step 11: a velocity perturbation to excite the overtones.** Erik asked
for the initial star to be perturbed so that H1 and H2 rise above the spacetime's
lines. The first version of `tov_case(T; δv)` added the radial velocity
`Σ aₙ sin(nπ r/R̄)` inside the star; its `n`-th term has the `(n − 1)`-th overtone's
nodes. With `δv = (0, 10⁻³, 10⁻³)` it did not work. `ρ_c` minus the unperturbed run's
`ρ_c`, on the same mesh, was a transient of about 1% that lasted about 30 M, then
dropped tenfold. Its largest value in each 15 M window:

| run | 0–15 | 15–30 | 30–45 | 45–60 | 60–75 |
|---|---|---|---|---|---|
| Cowling, `h = 0.6` | 8.1e−3 | 6.9e−3 | 2.2e−3 | 3.4e−4 | 4.9e−4 |
| coupled, `h = 0.6` | 8.7e−3 | 7.7e−3 | 2.8e−3 | 2.9e−3 | 1.8e−3 |
| coupled, `h = 0.5` | 1.0e−2 | 8.8e−3 | 2.6e−3 | 2.8e−3 | 2.4e−3 |
| coupled, `h = 0.375` | 1.1e−2 | 9.9e−3 | 2.3e−3 | 2.9e−3 | 2.6e−3 |

The first guess, that TreeGH's constraint damping removed the response, was wrong: the
Cowling pair (jobs 596098, 596099) decayed in the same way, so neither the coupling nor
the violated momentum constraint (`K_ij = 0`) removed it. The finer meshes dropped it no
slower, so it was not the scheme's damping of a mode either: rung 4's truncation-excited
H1 rings for hundreds of M. What remained after 40 M was F. Over `[40, 150]` M the Cowling
`ρ_c` had the same overtone peaks with and without `δv` (6.6e−6 and 7.1e−6 near H2). The
coupled `h = 0.6` run to 1000 M (job 595986) gave the unperturbed run's modes and peaks:
F 1.453, H1 3.175, H2 5.268 kHz, peaks 3.29e−3, 2.22e−5, 4.69e−5, against 1.452, 3.171,
5.282 kHz and 3.27e−3, 2.27e−5, 4.43e−5. The presumed reason, not measured: the sine
profile projects only weakly onto H1 and H2, whose velocities do not vanish at the
surface as `sin(nπ r/R̄)` does, and the rest is a pulse lost within a sound-crossing
time. The `h = 0.5` and `0.375` runs to 1000 M (jobs 595987, 595988) agreed with the
unperturbed runs in the same way. In kHz, with the unperturbed values in parentheses:

| `h` | F | H1 | H2 |
|---|---|---|---|
| 0.5 | 1.453 (1.453) | 4.181 (4.225) | 5.268 (5.298) |
| 0.375 | 1.452 (1.452) | 4.222 (4.287) | 5.239 (5.292) |

**2026-11-12, step 11: the perturbation along the eigenfunctions.** Erik chose to
perturb along the radial modes' eigenfunctions instead. `src/tov_pulsation.jl` solves the
coupled and Cowling radial-pulsation equations on `tov_solve`'s nodes. The coupled
frequencies reproduce Font et al.'s Table II to its last digit (+0.036%, −0.024%,
−0.019%). `tov_case`'s `δv` became the
amplitudes of F, H1 and H2 in `ρ_c/ρ_c`, with `δv_modes` naming the version.
`CODE.md`, "Validation ladder" 5, has the design and the interim results.

With `δv = (0, 5·10⁻³, 5·10⁻³)`, the response lasts longer than the sine's. The largest
`|Δρ_c/ρ_c|` in each 25 M window:

| run | 0–25 | 25–50 | 50–75 | 75–100 | 100–125 | 125–150 |
|---|---|---|---|---|---|---|
| Cowling, `h = 0.6` | 8.8e−3 | 6.3e−3 | 2.1e−3 | 2.2e−3 | 1.0e−3 | 5.0e−4 |
| coupled, `h = 0.6` | 8.4e−3 | 4.3e−3 | 2.5e−3 | 2.7e−3 | 1.4e−3 | 1.1e−3 |
| coupled, `h = 0.5` | 8.6e−3 | 4.8e−3 | 2.8e−3 | 4.0e−3 | 1.8e−3 | 1.6e−3 |

Unlike the sine's, the difference rings at H1 and H2, and it decays more slowly on the
finer mesh. A windowed spectrum of `ρ_c` itself, as `bin/tov_modes.jl` takes it, does
not separate a mode that decays in about 100 M: over the first 404 M at `h = 0.6` it gave
H1 3.819 and H2 5.887 kHz with the perturbation, and 4.723 and 5.206 kHz without it. So
the overtones are fitted in the difference instead, by a matrix pencil.

The overtones still decay, with `τ` growing as `h` shrinks. A smaller amplitude
checked whether the damping is nonlinear: Cowling runs at `h = 0.6` with `δv = (0, a,
a)`, `a = 10⁻³` and `2.5 · 10⁻⁴` (jobs 596572, 596573), against the `5 · 10⁻³` run.
The largest `|Δρ_c/ρ_c| / a` in each 25 M window:

| `a` | 0–25 | 25–50 | 50–75 | 75–100 | 100–125 | 125–150 |
|---|---|---|---|---|---|---|
| 5e−3 | 1.76 | 1.27 | 0.42 | 0.43 | 0.21 | 0.10 |
| 1e−3 | 1.71 | 1.22 | 0.41 | 0.28 | 0.14 | 0.09 |
| 2.5e−4 | 1.70 | 1.22 | 0.38 | 0.23 | 0.12 | 0.09 |

H1's fitted `τ` is 50–62, 42–45 and 36–41 M. So the damping is linear, and the
smallest amplitude decays no slower than the largest. It is the scheme's
dissipation, which agrees with the colleagues' first comment ("Matter to the
vertices", 2026-11-12). The Cowling H2 fits came out at 7.3–7.4 kHz with `τ` of about
20 M, which is about two periods. That is too short to tell H2 from H3.

**2026-11-14, step 11: the rest-mass budget against the literature.** Erik asked
whether other codes see a similar rest-mass error. Several of them evolve the same
star, A0 (`K = 100`, `Γ = 2`, `M_b = 1.506`, `M = 1.4`). They report only the
total change, `|1 − M_b(t)/M_b(0)|`, and the atmosphere dominates it.

This package's runs (jobs 597892–597894, the fourth-order transfer) report the
change in two parts. Both are relative to 1.506, over 1000 M ≈ 4.9 ms, at
`ρ_min = 10⁻¹⁰` (7.8e−8 of `ρ_c`), in the box `[−24, 24]³` M:
- the reset's injection: −1.44e−6, −1.43e−6 and −1.35e−6 at `h = 0.6`, 0.5 and
  0.375;
- what the reset does not account for: 3.5e−10, 2.1e−10 and 8.8e−11, converging
  at about 3.

The second part is `PLAN.md`'s miss. It is a gain, not a loss: the box's rest mass
falls by less than the reset removes. `CODE.md` and `PLAN.md` had called it a
loss, taking mass out at the outer faces, from 2026-11-11 until this comparison
read the sign of `ΔM − injected` (`coupled/tov_coupled_study.jl`).
The 1000 M runs with the mean (595407–595409) also gained. The literature:

| paper | setup | rest-mass change | cause given |
|---|---|---|---|
| GR-Athena++: Cook et al. 2023, arXiv:2311.04989; Daszuta & Cook, arXiv:2406.05126 | A0, Z4c, box ±378 km ≈ ±256 M, `f_atm` 1e−13 to 1e−18 of `ρ_max` | ~1e−11 at every scheme and resolution | the atmosphere; fluid expanding out of the domain |
| BAM: Poudel et al. 2020, arXiv:2009.06617 | A0 to 1000 M, atmosphere threshold 1.28e−12 (~1e−9 of `ρ_c`) | atmosphere: a jump at the first step and no convergence; vacuum treatment: < 1e−8 at the finest resolution | the atmosphere; mass crossing refinement boundaries; low-density matter reaching the outer boundary (from about 600 M in the migrating star) |
| BAM: Dietrich et al. 2015, arXiv:1504.01266 | TOV tests on refinement levels, `ρ_atm = 10⁻⁹` and `10⁻¹¹` | refluxing improves it about 100-fold; a lower atmosphere, much more | the atmosphere treatment, then the refinement boundaries |
| WhiskyTHC: Radice et al. 2014, arXiv:1312.5004 | perturbed TOV, Cowling | up to about 1e−3 | surface oscillations pulling matter out of the atmosphere; a floor fed in at the outer boundary |
| Daszuta et al. 2026, arXiv:2605.30430 | binary neutron stars | round-off, with a local rescaling of the atmosphere | the atmosphere breaks conservation even in conservative schemes |
| Font et al. 2002, arXiv:gr-qc/0110047 | A0, coupled | not reported | — |

What the comparison shows:
- **The total is the atmosphere's.**
  - It is 1.35e−6 here, against GR-Athena++'s 1e−11 and BAM's vacuum treatment's
    1e−8.
  - Every paper attributes it to the atmosphere, and this package's atmosphere is
    the densest: 5–10 orders of magnitude above GR-Athena++'s and about 80 times
    above BAM's.
  - The remedies in the literature are a lower atmosphere, positivity-preserving
    limiters, a vacuum treatment and a conservative rescaling.
- **The part net of the reset is small by these standards.**
  - No paper separates it from the rest.
  - At `h = 0.375` it is the size of GR-Athena++'s whole budget.
  - It converges at about 3, where GR-Athena++'s is flat in resolution and BAM's
    atmosphere runs do not converge.
- **The outer boundary is a known channel, in both directions.**
  - GR-Athena++ and Poudel et al. name matter leaving the domain.
  - Radice et al. name the opposite, a floor fed in at the outer boundary and
    accreting, which is what a gain here would be. The box's Dirichlet faces hold
    the atmosphere at `ρ_min` at rest, while the atmosphere inside falls toward
    the star.
  - The box is about ten times smaller than GR-Athena++'s, so its faces are only
    three stellar radii out.
  - That fits the guess that the mass enters at the outer faces, but it is not
    localised.
- **Round-off conservation over 1000 M is not achieved with an atmosphere.** No
  published run achieves it except Daszuta et al.'s rescaling, which is built for
  that purpose. The suite's 1e−14 holds only to `t = 1`.

Erik left the flux diagnostic at the outer faces for later.

**2026-11-14, step 11: the atmosphere density scanned.** Erik asked whether the
atmosphere could be lower. `tov_case` takes `ρ_min` already and the gas's
`ρ_bounds` reach 1e−14, so only the scripts gained a `ρ_min` key, and the study's
series three columns: `ΔM` since `t = 0`, the reset's cell count and its `τ`.
Three runs to 300 M at `h = 0.5` (N = 12, the fourth-order transfer; jobs
598455–598457, 5065–6116 s each, cn104, cn112, cn095):

| `ρ_min` | reset's `D` | gain net of it | reset's `τ` | `ρ_c` drift | `‖ℋ‖` in, out at 300 M |
|---|---|---|---|---|---|
| 1e−10 | −6.06e−7 | 1.01e−10 | −3.84e−5 | −3.1037% | 1.809e−5, 2.09e−7 |
| 1e−12 | −4.85e−9 | 1.03e−12 | −4.83e−5 | −3.1030% | 1.812e−5, 2.31e−7 |
| 1e−14 | −3.58e−11 | 1.5e−14 | −4.99e−5 | −3.1029% | 1.811e−5, 2.25e−7 |

The gain is zero to round-off (≤ 1e−14) until 20 M at every `ρ_min`; from then on
its increments over each window stand 100 : 1 between neighbouring values (for
example 2.32e−11 and 2.31e−13 over 75–100 M). At 1e−14 it stays at round-off. The
laptop's smoke test (`h = 0.6`, `t = 2`) had already shown the reset's part
proportional to `ρ_min` and `ρ_c` identical. Before the scan, the gain's origin
was open; proportional to `ρ_min` on a mesh that conserves across coarse-fine
faces, it can only be atmosphere coming in at the outer faces. The reset's `τ`
agrees to three digits until 25 M and then grows by 26% at 1e−12 and 30% at 1e−14;
where those repairs are was not measured.

Erik accepted `ρ_min = 1e−12` for the coupled runs the same day, and it became the
coupled script's default. The three 1000 M studies were rerun at it (jobs
598575–598577). At `h = 0.6` (598575, cn106, 10,114 s) the rest mass gains
5.36e−12 net of the reset, against 5.33e−10 at 1e−10 (597892); the reset removes
1.83e−8, against 2.17e−6; `ρ_c` drifts −12.413% against −12.414%; and `ℋ` at
1000 M is 2.367e−5 inside and 3.83e−7 outside, against 2.361e−5 and 3.87e−7.
At `h = 0.5` (598576, cn109, 20,423 s) and `h = 0.375` (598577, cn112, 43,808 s)
the gains are 3.21e−12 and 1.33e−12, against 3.2e−10 and 1.3e−10, and the reset
removes 1.74e−8 and 1.57e−8. `CODE.md`'s tables of rung 5 were remeasured on these
runs. The central density's moved by at most 0.01 percentage points. The
constraints' rates at 1e−10 (597892–597894), which `CODE.md` showed until then, the
rates between `h = 0.6, 0.5` and `h = 0.5, 0.375`:

| `t` (M) | `ℋ` inside | `ℳ` inside | `ℋ` outside | `ℳ` outside |
|---|---|---|---|---|
| 0 | 3.93, 3.97 | — | 4.31, 4.10 | — |
| 20–30 | 2.07, 2.30 | 2.39, 2.42 | 1.58, 2.13 | 1.69, 2.11 |
| 95–105 | 2.26, 2.37 | 2.32, 2.44 | 1.91, 2.17 | 2.26, 2.00 |
| 240–260 | 2.20, 2.28 | 2.21, 2.39 | 2.11, 1.88 | 2.05, 2.00 |
| 490–510 | 2.02, 2.18 | 2.08, 2.31 | 2.29, 1.93 | 2.37, 1.96 |
| 740–760 | 1.91, 2.10 | 2.00, 2.26 | 2.37, 2.42 | 2.39, 2.37 |
| 900–1000 | 1.80, 2.03 | 1.88, 2.21 | 2.16, 2.40 | 2.06, 2.30 |

Inside, the two agree to 0.02. Outside, the finer pair's rate over 490–510 M fell
from 1.93 to 1.76, below `PLAN.md`'s 1.8; over 20 M windows from 470 to 540 M it is
2.24, 1.96, 1.75, 2.01, 2.20 and 2.11 at 1e−12, and 1.94, 2.03, 1.93, 1.95, 2.13
and 2.14 at 1e−10. Over 50 M windows from 300 M, the 1e−10 runs also fall to 1.76
(350–400 M); over the whole of 250–1000 M the rates are 2.14, 2.14 at 1e−10 and
2.03, 2.24 at 1e−12. The outside norm is the spacetime's error in a region holding
only atmosphere, and a 20 M window does not average its noise below about ±0.2.

**2026-11-15, step 12 (rung 6).** Built and measured on the laptop
(Apple M-series, Julia 1.13.4, four threads; Symmetry's CPU nodes were down).
The record is `CODE.md`, "Validation ladder" 6. The first outcome map read the
surface band's fallbacks as 10% of its stages; that was the last of two chunks
only (`evolve!` clears the tally per chunk). Over the whole run at `h = 1` the
band `R̄ ± 1` had 18560 of 90496 (20.5%), and by the cells' initial density all
fallbacks lie in cells whose centre is outside `R̄`, which is how the test now
states the map.

**2026-11-15, step 12, on Trillium: the exterior's drift at `cutoff = 2`.** The
studies on the default box (`[−24, 24]³`, four roots, one box level, PPM, to 50 M;
AMD EPYC 9655, 64 threads; jobs 2864696–2864698 at `h = 0.75, 0.5, 0.375`, 345 s,
1200 s, 2686 s), with the case as first built, σ cut at `2ρ_min`. The shell
`R̄ + 1 ≤ r̄ < 23`'s drift `Σ|B − B₀|/Σ|B₀|` and its rates:

| `t` (M) | shell | rates | inside | rates |
|---|---|---|---|---|
| 2 | 2.97e−3, 1.86e−3, 1.39e−3 | 1.15, 1.00 | 9.43e−3, 4.01e−3, 2.18e−3 | 2.11, 2.12 |
| 5 | 1.08e−2, 8.55e−3, 7.57e−3 | 0.58, 0.42 | 1.45e−2, 5.90e−3, 3.54e−3 | 2.21, 1.77 |
| 10 | 3.66e−2, 3.29e−2, 2.99e−2 | 0.27, 0.32 | 1.77e−2, 9.99e−3, 8.78e−3 | 1.42, 0.45 |
| 20 | 1.39e−1, 1.24e−1, 1.03e−1 | 0.27, 0.65 | 3.23e−2, 2.60e−2, 2.17e−2 | 0.54, 0.63 |
| 30 | 2.51e−1, 1.94e−1, 1.34e−1 | 0.64, 1.28 | 5.26e−2, 4.09e−2, 3.10e−2 | 0.62, 0.97 |

At `h = 0.75` the shell's drift reached 0.418 by 50 M and the field energy
outside `R̄` grew by 20%. A miss against `PLAN.md`'s "the drift converges",
not loosened. The outcome maps showed why: the band `R̄ … R̄ + 1.5` was `σ = 0` in
only 7200 of 6.0 million stages at `h = 0.75` and fell back in 51%, 59%, 55% of
its stages; beyond it, 6.2%, 1.7%, 0.2%. The gas the atmosphere piles up outside
a star on a fixed metric exceeded `2ρ_min` and conducted. Variants at `h = 0.75`
to 20 M (jobs 2864848, 2864889–2864892, 2864906, 2864907, 2864943), the shell's
drift at 20 M: the default 0.139; the same box uniform, without coarse-fine faces,
0.1386; `B_c = 10⁻⁶` 0.146; `σ₀ = 10³` 0.138; `ρ_min = 10⁻¹²` 0.142;
`μ_max = 0.001` 0.032; `cutoff = 100` (Dionysopoulou, Alic & Rezzolla 2015's
`D_rel`) 0.139; `10³` 0.084; `10⁴` 0.019. So it is the conducting exterior, not
the faces, the field's strength, σ₀ or the atmosphere's density. At `cutoff = 10⁴`
the three studies (jobs 2864940–2864942) converge, and `CODE.md`'s rung 6 is
theirs.

**2026-11-16, step 12, after review: the confined-field star.** Erik asked for
the literature's resistive star (Duez et al. 2006's field at GRaM-X's
`A_b = 1.58`, the squared profile at `D_atm`, σ₀ = 10⁶, 10³, 100) at three
resolutions, its central field's drift and rate against Dionysopoulou et al.'s
1.7, and the decay time against 1/σ₀. Run on Trillium (jobs 2870561–2870574,
96 threads; the record is `CODE.md`, "Validation ladder" 6). Before the long
run, the fitted rate over 50–200 M at σ₀ = 100 (4.3–4.8e−3 per M) read as
about twice the literature's two decades in 10 ms (≈ 2.3e−3 per M on
average); the 2000 M run showed why: the decay slows (1.3e−3 per M over
1500–2000 M) and reaches two decades at 1960 M, 9.65 ms, as the literature
does. Step 12 proposed that the confined-star runs stay a study, with the
initial field in the suite, since the cheapest run that separates σ₀ = 100
from 10⁶ takes 740 s on 96 threads.

**2026-11-16, step 12, after review: the magnetized star coupled.** After Erik's
decision that rung 6 runs coupled, the cutoff study was repeated in the evolved
spacetime (`coupled/magnetized_tov_study.jl`; Trillium, AMD EPYC 9655, 96
threads): the dipole star at `h = 0.5, 0.375, 0.25` to 50 M at three
thresholds — the literature's squared profile at `ρ_min = 10⁻¹⁰`, the linear one
at `100 ρ_min` and `10⁴ ρ_min` — jobs 2873324–2873332, and at `h = 0.5` with
`ρ_min = 10⁻¹²` at `10⁴` and `10⁶ ρ_min`, jobs 2873333–2873334. Wall times
713–1014 s at `h = 0.5`, 1585–2038 s at `0.375` and 6259–7883 s at `0.25`. Erik
had asked for `h = 0.25` to be submitted early and cancelled, on his decision,
if the coarser runs were conclusive first; they finished within 2.2 h, before
any question was due. The result, `CODE.md`'s rung 6: at `10⁻⁶` the drift
converges at 1.4–2.6; at `10⁻¹⁰` and `10⁻⁸` it does not over the first 10 M
(rates 0.33–0.74), as on the Cowling metric; the constraints do not depend on
the threshold. The Cowling star's own exterior drift, which had been rung 6's
record, became the cheaper check's. One thing the Cowling studies did not
show: the rest-mass budget, 7.7e−15 on the Cowling metric, is up to 2.2e−12 at
`ρ_min = 10⁻¹⁰` coupled and 2.1e−14 at `10⁻¹²`, the atmosphere entering at the
outer faces as in rung 5 (not measured further).

**2026-11-17, step 12, after review: the confined-field star coupled.** Asked
"What next for step 12?", Erik chose "Confined star coupled": the Cowling
confined-field study repeated through `coupled/`, with two runs to 2000 M at
`h = 0.5`, σ₀ = 100 against the Cowling run and the literature's two decades,
and σ₀ = 10⁶ to see whether the late artificial rise of the central field that
GRaM-X and Dionysopoulou et al. report at 7–9 ms appears. Run on Trillium (AMD
EPYC 9655, 96 threads; jobs 2878575–2878589, and 2880717 for the rest-mass
budget at `ρ_min = 10⁻¹²`; the record is `CODE.md`, "Validation ladder" 6).
The coupled runs use rung 5's box, `[−24, 24]³` with one box level, where the
Cowling runs had `[−12, 12]³` uniform: at `L = 12` TreeGH's outer boundary
would sit about 4 M beyond the surface. The star's level has the same `h` in
both. `h = 0.75` was dropped, since a coupled block needs `N ≥ 10`. The 2000 M
runs were estimated at about 8 h before submission and took 10.1 and 10.4 h.
On the way, the ssh connection to Trillium lapsed once, its new login needing
Erik's second factor; the runs were collected after he reopened it. The
result: the central field follows the Cowling star's to 0.4%, the difference
falling with `h`; σ₀ = 10⁶ shows no late rise to 9.85 ms; the rest-mass
budget, 6.8e−10 over 2000 M, was checked at `ρ_min = 10⁻¹²` (98 times
smaller), so it is the atmosphere at the outer faces, as for the dipole star;
and the 2000 M series gives F and H1 within 0.6% of Font et al.'s Table II,
where rung 5's unmagnetized 1000 M run at the same `h` missed H1 by 6.8%.

**2026-11-18, step 11, from step 12's review: why the unperturbed H1
missed.** Step 12's confined-field star at `h = 0.5` to 2000 M gave F −0.58%
and H1 −0.20%, where rung 5's table at the same `h` had F +0.78% and H1
+6.82%; they disagreed in F too, by 1.3%. Erik chose "Look into H1 first".
From the existing series on Symmetry (`/mnt/beegfs/eschnetter/claude/step11/`,
`v2`, `v4`, `v8`, `v9`), with no new run: `bin/tov_modes.jl` reproduces rung
5's table to the last digit from jobs 595407–595409, the first 1000 M
studies, which used the mean transfer at `ρ_min = 10⁻¹⁰`; the fourth-order
studies at `10⁻¹²` (598575–598577), which the coupled script's defaults had
become since, had not been put through it. One variable at a time:
- **the transfer** decides: the 1000 M runs at `h = 0.6, 0.5, 0.375` put F
  at +0.71%, +0.78%, +0.67% and H1 at −19.81%, +6.82%, +8.38% with the
  mean, and F at −0.74%, −0.69%, −0.02% and H1 at −1.43%, −0.83%, −0.64%
  with the fourth order; the `h = 0.25` pair to 300 M at one commit
  (596587, 596600), which differs only in the transfer, puts H1 at +6.10%
  and +0.76%;
- **`ρ_min`** does not: 10⁻¹⁰, 10⁻¹², 10⁻¹⁴ at `h = 0.5` to 300 M
  (598455–598457) move F and H1 by at most 0.08%;
- **the magnetized case** does not: the confined star (field, σ, `ρ_min =
  10⁻¹⁰`) matches the unmagnetized fourth-order run over 2–300 M to four
  digits in F, H1 and H2, and its `ρ_c` at 2 M to seven;
- **the excitation**: the mean's start (`ℋ` inside 100–260 times the
  fourth order's at `t = 0`) gives F 9–14 times the amplitude and the
  spacetime's lines (2.8, 5.3, 7.3 kHz) about ten times; H1's window then
  holds a line at 3.17, 4.23 or 4.29 kHz, by `h`, larger than anything near
  H1;
- **the window**: on a common grid (every 2 M, 2–1000 M) the three runs keep
  their values, so the analysis was not the cause.

Why the mean's F sits 0.7% high at every `h` is not separated. So "unperturbed,
H1 and H2 miss" held only for the mean; with the fourth order H1 holds the 3%
from `h = 0.6` and H2 still misses. `CODE.md`'s rung 5 had shown the mean's
table, now replaced, with this commentary: F's peak 100 times the others; the
5.29 kHz peak in H2's window, the strongest line of `ℋ` inside the star, its
amplitude in `ρ_c` converging at 1.9; H1's peak moving with the window and the
detrending (4.06–4.35 kHz at `h = 0.375`), and over `[0, 500]` M alone H1
+3.17% or +2.52% (detrending degree 1 or 3) and H2 +1.31% at `h = 0.375`, H1
+19.9% or +3.2% and H2 +2.0% at `h = 0.5`, both failing at `h = 0.6` — a
window picked after seeing the spectra, so recorded as a miss.

**Rung 9, a moving star (2026-11-30, decided by Erik).** While reviewing the
design of the binary's start from FUKA, Erik asked for a single moving TOV star
first, possibly preceded by a star at rest in other gauges. He also asked that
we set and experiment with TreeGH's gauge ourselves, in a branch of TreeGH. The
reason is that every coupled star had run TreeGH's frozen `−Γ_a[g_TOV]`, which
cannot follow a star that moves. He accepted the ladder 9a–9f, before the
binary's smoke test (`CODE.md`, "A moving star").

**Rung 9a on boxes (2026-11-30 to 2026-12-03).** Measured on TreeAMR 0.3.1 with TreeGH's branch
`claude/star-gauges` (7a587db) and this repository's `claude/bns-initial-data` (6aaba50); the text is the
branch's `CODE.md`, moved here on 2026-12-27.

**As built for 9a** (uncommitted, TreeGH branch `claude/star-gauges`):

- **X1:** `GHCase(…; gauge_source, momentum = :gauge)` for one background.
  - The initial data and the Dirichlet hook write `gauge_consistent_state`
    under the case's source at the fill's time.
  - The exactness check is skipped.
- **X2:** `BackgroundGaugeSource(T, bg)`. On the CPU kernel's SIMD lanes it
  evaluates `gauge_source_grad` once per lane.
- **Tests** (TreeGH's `test/star_gauge_tests.jl`), on shifted Minkowski:
  - X2's run equals the sampled source's (measured bit for bit on
    aarch64), and a roll-on before its `t_0` equals its `from`.
  - Under `H ≡ 0` the start's `C_a` converges at 3.76 (`q = 4`), against
    `Γ_a` of the background's own momentum, 63 times larger.
- **The faces under a non-stationary gauge (measured).**
  - Inside the region the faces have not reached, `C_a` stays at the
    start's truncation.
  - The frozen Dirichlet faces inject `C_a` of order `Γ_a` (0.16 at
    `t = 1/2`). Their data stay put while `H ≡ 0` moves the metric there.
  - On the star `Γ_a` at the faces is about `M/L²`, 2·10⁻³ at `L = 24`.
    That is not small enough at `L = 24` and is at `L = 96` (measured in
    9a, below). The blend, next, does not remedy it.
- **The blend** (`BlendedGaugeSource(inner, outer; r_0, r_1)`), the box's
  temporary remedy until the ball domain:
  - `H = (1 − w) H_inner + w H_outer`, with `w = 0` inside `r_0` and `1`
    beyond `r_1`, and a `C²` polynomial between.
  - `∂_i H` carries `∂_i w (H_outer − H_inner)`.
  - For the star it is `H ≡ 0` inside, and the star's own source
    (X2) beyond `r_1`, inside the faces and corners. There the frozen
    data are exact under the source.
  - The source is a fixed function of `x` and does not read the metric.
    So a stationary end state exists, the harmonic chart's linear ODE with
    a known source, unlike the damped gauge's.
  - **It does not absorb anything.** Gauge waves from the interior's
    transient still reflect off the frozen faces with `C_a`.
  - **Measured on shifted Minkowski** (TreeGH's `test/star_gauge_tests.jl`,
    `Γ_a ≈ 0.2`):
    - The source's gradient matches finite differences.
    - At `t = 1/2` the largest `C_a` is inside the blend, at its truncation:
      8.6·10⁻³ and 1.4·10⁻³ at `N = 16` and `32`, converging at 2.6. Without
      the blend the faces reach 0.16.
    - From `t = 1` to `8` the faces' `C_a` is 0.04–0.08, against 0.16–0.41
      without it: 3–5 times smaller, not at truncation.
  - A star's `Γ_a` in the blend is `M/r² ≈ 10⁻²` to `4·10⁻³`.
  - **On the star it is not enough** (9a's `H ≡ 0` with the blend, `r_0 =
    12`, `r_1 = 20`, `L = 24`, below). Outside, `‖ℋ‖₂` is the control's to
    `t ≈ 10` and then grows as unblended from `t ≈ 20`, when the interior's
    transient reaches the faces: at `t = 1000` it is 30 times the control's
    inside and 350 times outside, against the claim's 2 and 10.
  - So what the faces inject on the star is the reflection, not the
    mismatch with a stationary source. A box at `L = 24` under `H ≡ 0` needs
    a boundary that absorbs: a radiative or constraint-preserving
    condition, which needs a boundary hook that reads the interior (TreeGH's
    "Outer boundary"), or the ball domain.
  - **Cost:** `BackgroundGaugeSource` takes nested duals at every point. The
    coupled star at `L = 24`, `h = 0.6`, to `t = 20` ran 2.2 times as long
    as `H ≡ 0` (830 s against 370 s, four threads, aarch64).
  - Before production the outer end should be read only where `w > 0`, or
    sampled once for a static outer source **(open)**.
- **`coupled/`:**
  - `gauge = :harmonic_blend` with `r_0` and `r_1`.
  - `problems(…; gauge, σ_g, t_0, A_DH)` and the study take `gauge =
    :frozen` (the default, unchanged bit for bit), `:background`,
    `:harmonic`, `:damped` or `:harmonic_damped`.
  - The study's series gains the central lapse and the half-density
    coordinate radius along `+x`.
- **The study environment** resolves TreeGH's branch with TreeAMR 0.3.1,
  TreeIOHDF5 0.2.1 and TreeMultiPatch 0.1.1, the last by URL until its
  registration lands.

**Measured in 9a, first pass.**
- **Setup.**
  - `h = 0.6`, rung 5's coarsest: `N = 10` on 4 roots, `L = 24` with one
    level and `L = 96` with three.
  - Run to `t = 1000`.
  - The damped harmonic gauge uses `A_L1 = A_S = 1/M` everywhere
    (`σ_r = ∞`), rolled on over `σ_g = 20` from `t_0 = 0`.
  - SimLaunch studies `star-gauges-9a`, `star-gauges-9a-blend` (the blend)
    and `star-gauges-9a-L48` (`L = 48` with two levels).
- **Columns.** `F` comes from `bin/tov_modes.jl` (`ref=coupled degree=3
  t_skip=50`), rung 5's 1.442. The norms are `‖ℋ‖₂` inside (`r < 6`) and
  outside (`r ≥ 10`) at `t = 1000`. `r_½` is the coordinate radius where
  `ρ = ρ_c/2` along `+x`; it starts at 4.24 in every run, and `α_c` at
  0.670.

| gauge | `L` | `ρ_c(1000)/ρ_c(0) − 1` | `F` (kHz) | `‖ℋ‖₂` in | `‖ℋ‖₂` out | `α_c` | `r_½` |
|---|---|---|---|---|---|---|---|
| frozen `−Γ_a` | 24 | −12.46% | 1.434 | 2.4·10⁻⁵ | 2.1·10⁻⁷ | 0.685 | 4.48 |
| frozen `−Γ_a` | 48 | −12.44% | 1.438 | 2.4·10⁻⁵ | 1.6·10⁻⁷ | 0.685 | 4.48 |
| frozen `−Γ_a` | 96 | −12.46% | 1.431 | 2.4·10⁻⁵ | 5.9·10⁻⁸ | 0.685 | 4.48 |
| `H ≡ 0` | 24 | −11.56% | 1.433 | 7.9·10⁻⁴ | 7.4·10⁻⁵ | 0.669 | 4.53 |
| `H ≡ 0` | 48 | −12.09% | 1.424 | 7.8·10⁻⁵ | 9.6·10⁻⁶ | 0.683 | 4.51 |
| `H ≡ 0` | 96 | −12.09% | 1.427 | 2.3·10⁻⁵ | 1.7·10⁻⁶ | 0.684 | 4.52 |
| `H ≡ 0`, blended 12–20 | 24 | −11.46% | 1.435 | 7.1·10⁻⁴ | 7.2·10⁻⁵ | 0.669 | 4.52 |
| damped, from `−Γ_a` | 24 | −24.76% | 1.227 | 3.5·10⁻³ | 1.3·10⁻³ | 0.711 | 5.80 |
| damped, from `−Γ_a` | 96 | −40.94% | 1.373 | 7.5·10⁻⁵ | 2.8·10⁻⁵ | 0.734 | 6.32 |
| damped, from `H ≡ 0` | 24 | −24.30% | 1.228 | 3.5·10⁻³ | 1.3·10⁻³ | 0.714 | 5.78 |
| damped, from `H ≡ 0` | 96 | −40.81% | 1.373 | 7.6·10⁻⁵ | 2.8·10⁻⁵ | 0.734 | 6.32 |

What the table shows:

- **The control loses 12% of `ρ_c` in `1000 M` at this resolution.** The
  gauges are compared with it, not with rung 5.
- **`H ≡ 0` holds the static star when the faces are far.**
  - At `L = 96`, `ρ_c` is within 0.43% of the control at `t = 1000`.
    `F` is within 0.3%, and `‖ℋ‖₂` inside is the control's.
  - The coordinate radius ends 0.04 beyond the control's; the prediction
    was about 0.06.
  - So step 1's claim (rung 5's 1%) holds at this resolution.
- **At `L = 24` the faces' injection reaches the star under `H ≡ 0`.**
  - `‖ℋ‖₂` inside is 33 times the control's at `t = 1000`, and still
    growing.
  - The blend changes this by 10% (30 times), and the star's `ρ_c`, `F`,
    `α_c` and `r_½` not at all: the injection is the faces' reflection.
  - So the gauge needs an absorbing boundary or the ball **(open)**, or a
    box near `L = 96`.
- **Where `H ≡ 0`'s faces break: between `L = 48` and `L = 96`.** Over
  `t ≥ 100`, `‖ℋ‖₂` against the frozen control on the same box:

  | `L` | inside, median | inside, max | outside, median |
  |---|---|---|---|
  | 24 | 12× | 31× | 200× |
  | 48 | 1.3× | 5.4× | 70× |
  | 96 | 1.0× | 1.0× | 29× |

  - At `L = 48` the faces' reflection starts outside at `t ≈ 40` and
    settles near 1.2·10⁻⁵, a fifth of `L = 24`'s and six times `L = 96`'s:
    it falls about as `L^{−2.5}`.
  - Inside, it reaches the star in bursts (9.5·10⁻⁵ at `t = 500`,
    7.8·10⁻⁵ at `t = 1000`), between which the interior is at the control.
  - The star does not see it: `ρ_c` ends as at `L = 96` (−12.09% both),
    `F` within 0.2% of it, `α_c` and `r_½` within 0.01.
  - So `L = 48` holds the star but not the claim on the inside constraint
    (within 2× at `t = 1000`: 3.3×); `L = 96` holds both. Outside, even
    `L = 96` is 29 times its control.
  - `L = 96` is fallback 1 below already: its outer levels are coarse.
  - **The fallbacks if the faces stay troublesome** (Erik's), both
    **(open)**:
    - move the faces far away, with coarse levels out there, since nothing
      but the gauge's transient has to be resolved beyond the star;
    - a multi-patch domain (TreeGH's ball through TreeMultiPatch), the star
      confined to the central box for simplicity, so the matter never
      crosses a patch boundary.
- **The damped harmonic gauge, as configured, is not usable.**
  - The roll-on sends a gauge pulse through the star: `α_c` goes from 0.67
    to 0.93 at `t ≈ 20`.
  - It stretches the coordinates: `r_½` is 5.1 by `t = 40` and still grows
    at `t = 1000`.
  - The star loses density 3.3 times faster than the control, with `F` 4%
    low.
  - Rolled on from `−Γ_a` or from `H ≡ 0`, the two runs agree to 0.2% in
    `ρ_c` at `L = 96`. The target is the problem, not where it starts.
  - At `L = 24` the faces add to it: `‖ℋ‖₂` inside peaks at 10⁻² near
    `t = 60`.
- **Still owed by 9a:**
  - `H ≡ 0` at rung 5's finer `h` (0.3, 0.25), at `L = 96` (study
    `star-gauges-9a-fine`, on Fir). The frozen controls are done:

    | `h` | `ρ_c(1000)/ρ_c(0) − 1` | `F` (kHz) | `‖ℋ‖₂` in | `‖ℋ‖₂` out | wall (192 cores) |
    |---|---|---|---|---|---|
    | 0.6 | −12.46% | 1.431 | 2.4·10⁻⁵ | 5.9·10⁻⁸ | 1.9 h |
    | 0.3 | −1.47% | 1.441 | 5.9·10⁻⁶ | 1.4·10⁻⁸ | 9.8 h |
    | 0.25 | −0.82% | 1.442 | 4.0·10⁻⁶ | 9.7·10⁻⁹ | 15.8 h |

    Both `H ≡ 0` runs segfaulted in a kernel's read of the step cache
    (`read_entry`, at `t ≈ 28` and `t ≈ 2`), both on node `fc20128`, where
    neither control ran. The reruns with that node excluded never started:
    the study's environment on Fir had lost ApparentHorizonFinder's source.
    Whether the node or the code is at fault is still open **(open)**.
  - the `γ0` scan and `|∂_t h|`;
  - the damped gauge with a radial falloff (`σ_r` finite), a smaller
    amplitude and a slower roll-on **(open)**.
- **A chart in which the star is stationary under the damped gauge**
  **(open, not pursued for now).**
  - The coordinate change is `t = T + h(r)` with `X^i = ρ(r) n^i`.
  - `h′` solves a first-order ODE, `−(r² e^{Φ−Λ} h′)′ = r² e^{Φ+Λ} H^T`.
  - `ρ` solves the harmonic chart's ODE with the source on its right.
  - The source is evaluated on the new lapse, shift and `√γ`, so the two
    are coupled.
  - A shift alone cannot do it: on the static slice a radial shift moves
    `γ`.
  - It would show whether the density loss above comes from the
    coordinates moving or from the gauge itself.
  - Varma and Scheel (2018) did the same for Kerr (not checked).
  - First, a 1D solve to see whether a regular solution with a spacelike
    slice exists at `A = 1/M`.

*What binary codes use*, from the literature as recalled, not rechecked:

How BSSN, Z4c and GH codes handle a binary's gauge. This is from the
literature as recalled, not rechecked here:

- **BSSN and Z4c, the moving-puncture gauge**, for neutron stars as for
  holes:
  - 1+log slicing, `(∂_t − β^i∂_i)α = −2αK`;
  - the Gamma-driver, `∂_tβ^i = ¾B^i`, `∂_tB^i = ∂_tΓ̃^i − ηB^i`, or its
    integrated form `∂_tβ^i = ¾Γ̃^i − ηβ^i`;
  - GRaM-X's parameter file runs Z4c with `η = 0.3`.
- **The neutron-star codes start from the data's lapse.** GRaM-X zeroes
  the shift and `∂_tα`, `∂_tβ` (What GRaM-X does at the
  start).
- **The start's gauge dynamics.** FUKA's data are maximal (`K = 0`), so
  1+log starts with `∂_tα ≈ 0`.
  - With zero shift, `∂_tγ_ij = −2αK_ij ≠ 0`, since the orbit makes the
    trace-free `K_ij` nonzero.
  - The spatial metric moves until the Gamma-driver grows a shift, over a
    few `1/η`.
  - The data's junk radiation comes on top, and the two are not separated
    in the published runs.
- **The GH codes (SpEC)** run the damped harmonic gauge, rolled on from the
  initial source over tens of `M`. Their coordinates corotate, so the
  stars barely move on the grid.

**Harmonic slicing starts as quietly.** `(∂_t − β^i∂_i)α = −α²K` also
vanishes on maximal data with zero shift. What `H ≡ 0` moves first is the
spatial coordinates, toward harmonic ones.

**The binary on a ball (2026-12-27).** With the multi-patch plan done, Erik asked to go on towards the
binary on a large ball, the second of the two fallbacks above. The design of 2026-11-30 was for a box and was
revised (proposed, for Erik's review). What changed, and why:

- *The mesh.* `[−200, 200]³` in roots 40 wide with cubes to 60, 40 and 25. `tov_boxes!` refines whole
  parents, so it would have made cubes to 80, 40 and 30, 2.7·10⁷ cells where 2·10⁷ were written; the smoke
  test's box 2.2·10⁶ cells and 2.9·10⁶ vertices, not 1.3·10⁶.
- *The far field.* Schwarzschild of the two masses in isolation, without a shift. Its error was written as
  `ΔM/r = 1.5·10⁻⁴` and `4·10⁻⁵` for the quadrupole at 200; evaluating FUKA gives `3·10⁻⁴` in the diagonal
  components and `5.4·10⁻⁴` in the shift.
- *`Γ_a` at a box's faces* was written as `M/L²`, `2·10⁻³` at 24. Isotropic Schwarzschild is harmonic at
  first order; it is `M²/(2L³)`, `7·10⁻⁵`. The conclusion drawn from the blend, that the faces reflect the
  transient, is the stronger for it.
- *The cells from their corners.* The mean of the corners was chosen because energies convex in `ρ` never
  put it below the cold edge. The average's `Yₑ` is not the slice's, so the argument is incomplete, and the
  mean's `h²∇²ρ/12` is the error the fourth-order transfer to TreeGH had removed.
- *The steps.* 9a's damped rows are dropped (the star lost 24–41% of `ρ_c`), and with them TreeGH's blended
  source. 9d's control under the moving background's own source and 9f, a mesh that follows the star, are put
  off: 9c has an exact reference, and the finest cube holds the orbit.
- *The finer `H ≡ 0` rows on boxes* (`h = 0.3`, 0.25), whose first runs had crashed on one node of Fir and
  whose reruns never started, are replaced by the ball's.
- *The boosted star's metric* was written `boost(translate(m, offset), v)`. SpacetimeMetrics' boost moves its
  metric at `−v` and contracts a translation inside it: at `v = 0.13` from −6.5 the lapse's minimum was at
  −12.94 after 50 M, where 0 was meant. It is `translate(boost(m, −v), offset)`.
- *The harmonic radius* of the surface was estimated at 0.06 beyond the isotropic one, which is `b = 0`'s;
  it is 0.040. The boxes' `H ≡ 0` star had moved by 0.04.
- *The moving star's rest mass* was claimed to hold to round-off net of the reset. Coupled on a box of 12, it
  changes by 1.04·10⁻¹² of itself in 1 M, and by 10 and 100 times that at 10 and 100 times the atmosphere's
  density: the atmosphere crosses the faces, where the moving metric has a shift.
- *From the binary at `t = 0`* (FUKA's data on a laptop's mesh): `J` is 6.875, not 6.82, which a fit at
  `r = 1000` alone had given; FUKA costs 0.3 ms a point, not 1.5; the pressures agree to `4·10⁻³`, not `10⁻³`;
  the sphere holds the shift of the rotation alone, since the rest of the `1/r²` shift turns with the orbit;
  and the fourth-order averages, switched cell by cell to the corners' mean at the surface, had added 0.6% to
  the rest mass, so their correction is written on the faces.
- *The gauges* went into TreeGH as its pull request 61 (2026-12-30), stacked on 60, the orbiting holes. Every run
  here before that is on its branch's d1032bd.
- *GRaM-X's outer boundary* was read on Erik's suggestion (2026-12-27; Swapnil Shankar's run, whose exact commit
  is not known). It is radiative with the shift tending to zero, and its production runs have boxes of ±1024 and
  ±1408 with a floor of 10⁻¹⁵ where the file here has ±200 and 10⁻¹². The first design had cited 24c751e, which
  lacks three parameters the file sets.

**The first binary (2026-12-28).** FUKA's pair on `ThirteenPatchBall(60, 128, 400, (6, 2, 3))`, `h = ½`, from
the start of Symmetry job 654771 to 300 M on one H200 (654828, 1h32), after a trial of 5 M against a CPU node
(654800 and 654790). The moving star before it (rung 9c, study `bns-9c-ball-5bf85ec`, `h = 0.6` to 100 M): the
centre within 0.012 M of its path along `x` and on the diagonal, `ρ_c` within 0.7% of the star's at rest along
`x` and 1.4% on the diagonal, over 9c's 1% in 16 of 101 rows. At `h = 0.375` along `x` every claim holds: the
centre is off by 0.0044 M at 100 M (rate 2.1), `ρ_c` within 0.33% of the star's at rest, `ℋ` inside at most
1.44 times and `ℳ` 1.14 times its; between the two resolutions the spacetime's error converges at 2.6 in L2 and
3.1 in the maximum at 100 M, `ℋ` and `ℳ` inside at 2.1, `ℋ` outside at 1.5.

**The pair in the target's ball (2026-12-28).** The same stars in `ThirteenPatchBall(60, 128, 4500, (6, 2,
6))` with the atmosphere at `10⁻¹⁵` and the blend over `[400, 800]` (study `bns-wide-1`: start 655472, run
655478, 300 M in 1h42 on one H200) agree with the first run as `CODE.md`'s "Working decisions" 2 and 3 say. At
Erik's word the run went on from there (`jobs/bns-wide-long.toml`), through the merger to 4000 M: 52 jobs on
`h200preq` from 655532 to 658525, 51 of them pre-empted, 24 hours of an H200 in 33 hours. Every checkpoint from 3580 M on
is in the study's `merger-checkpoints` on Symmetry; the series, their plots and
the scripts are in the main checkout's `.claude/data/bns-wide`, and rung 9's stars in `rung9-stars` beside it.

**The pair's step, and the CFL factor at 0.8 (2026-12-30).** Erik asked where the pair's time had gone.
Of 26 GPU-hours 22 were steady steps, some 3 lost to the 51 pre-emptions. The profile (study `bns-speed-1`, job
659432) and the first 300 M at `cfl_mhd = 0.8` (nine jobs, 659435 to 659518) are in `CODE.md`, "The path to
the first binary" and "Working decisions" 9. The metric's fill was keyed on `t` until then, five fills a step where
the binary's hooks stand still: the item had counted one repeat at another `t`, and there are two.

**The merger at 0.8 (2026-12-31 to 2027-01-01).** At Erik's word the pair ran again from its start to 4000 M at
`cfl_mhd = 0.8` (`jobs/bns-cfl-long.toml`, study `bns-merger-cfl-1`): 39 jobs on `h200preq` from 660728 to 661640,
38 of them pre-empted, 13.9 hours of an H200 in 17, 12.1 of them in the series. TreeGH's `main` had gained a faster
right-hand side on the ball since the 300 M at 0.8, so that run is this one's to round-off and not to the bit, and the
8% a step gained (8.9 s an M for 9.7 over the same 43) is the fill's and TreeGH's together. The comparison is in `CODE.md`, "Working
decisions" 9; the series is `cfl08` beside the first in `.claude/data/bns-wide`. On that evidence Erik made 0.8 the
pair's default (2027-01-01), not the package's; the jobs of the runs at 0.4 now say so, and a checkpoint written
before the factor was recorded goes on at 0.4.

**The echo at `R = 400` (2026-12-28).** Rung 9a's star at `h = 0.6` (study `bns-9a-ball-0d950f8`) passed 900 M
on the ball to 400 with `ℋ` inside at the frozen gauge's to 1% and below it outside, where the first echo, due
by about 850 M, had raised it 3.4 times on the ball to 96. The row at `h = 0.375` (33 hours on 64 cores) shows
none either, to 1000 M. On the ball to 96 the echoes at 220, 437, 667 and 883 M raise `ℋ` inside to 3.4, 3.2, 2.6
and 2.4 times the frozen gauge's at `h = 0.6` and to 11.6, 10.9, 9.1 and 7.6 times at 0.375, the same height at
both. They also spoil H1 there (4.72 and 3.83 kHz, for 3.94 at `R = 400`).

Erik accepted the nine choices of `CODE.md`'s "Working decisions" on 2026-12-27, for the time being: one that
turns out not to work is revisited, and each is settled once there is evidence. He is least sure of the outer
boundary: anything stable and convergent will do, and proper boundary conditions are to be avoided unless that
fails.

## Open questions

**2026-09-25.** The question whether the atmosphere reset needs its
stage-limiter role read: "Run rung 4's TOV star, a star in a vacuum, twice:
with the reset as both limiters, and as the step limiter alone. TreeHydro
named this case as the one where a per-stage reset could matter, and no
code in IMEXRungeKutta's survey measured it" (amended 2026-09-25).

**Step 6.** *(Closed in step 6.)* SSP3(4,3,3) or ARS(4,4,3) as the default
tableau: SSP3(4,3,3), whose explicit part is SSP; ARS(4,4,3) undershoots
into a near vacuum, fires the reset on Balsara 3 and 4, and floods a
magnetized atmosphere (see "The partition").

**2026-10-15, closed by Erik.** *(Added in step 8.)* Primitives or the
conserved state in the matter's ghost fill: the primitives, with a bounded
Lagrange prolongation (AMR-10), the conserved state in the regrid (see
"Refinement").

**Step 7.** Added in step 7: the reconstruction the stars run with — MC,
the plan's and GRaM-X's choice, or PPM, which alone of the four resolved
Balsara 3's dense shell and held every Balsara plateau but test 2's `R5`
(2.8%) within 2% (see "Validation ladder" 1b); WENO-Z smeared the shell
worst, and MP5 costs twice the steps. Decided on the TOV star (rung 4).

**Step 8.** *(Closed in step 8.)* Conservative prolongation width for the
matter at stellar surfaces: width 3, bounded (TreeAMR's limited operator,
AMR-4); the TOV surface's check was step 10's. *(Closed in step 8.)*
PointValue width for `A` and `Φ̃`: 4; the gauge damping: `ξ = 16/L` on
every mesh, `L` the box's longest side (amended, decided by Erik
2026-10-15; see "Refinement").

**2026-10-23, decided by Erik.** *(Amended 2026-10-23:)* the primitives
with the bounded conservative prolongation centred on the parent; the three
working fills are recorded in "Refinement", to revisit when the physics
gets harder.

**Step 9.** Added in step 9: the interior's form — the hard paste in both
limiters at `r_in = M` (proposed), against TreeGH's smooth damping layer
inside the right-hand side ("The interior"); the analytic metric pointwise
(44% of a step on a 16³ blast) or cached per stage, or its repeated vertex
and edge evaluations deduplicated ("Metric providers"); a spinning Wald
case, with a passive fluid at the floor (Kerr has no closed-form accretion
flow; "Validation ladder" 3). *(Measured in step 9:)* `D s` on the
stationary Kerr-Schild flows drifts further from `D s_exact` than `D` does.

**Step 9, round 3.** Added in step 9, round 3: from Erik's decision on the
interior, the field-only interior for a hole that forms in a collapse; and
the potentials' outer boundary where no exact `A` exists (step 10's star,
dynamic cases).

**Step 9, round 4.** The spinning Wald case was built in step 9, round 4;
its `t = 50M` drift fails the prediction on the finest pair at both spins,
not localised further ("Validation ladder" 3, "The spinning Wald case").
For Erik then: whether step 9 closes on it, and the paste's ball at
`a = 0.9M`.

**2026-11-03, decided by Erik.** The interior's form: the paste, for the
analytic rung-3 cases. The analytic metric: pointwise, no cache, no
deduplication; caching is step 10's (and TreeGH's since 2026-11-06). The
potentials' outer boundary: in step 10 — the Cowling TOV star is static, so
an exterior field from an exact static potential takes
`static_potential = true` (option 1) as is; options 2 and 3 matter for
dynamic cases only.

**2026-11-05.** *(Resolved by Erik 2026-11-05:)* step 9 is accepted as is;
the late drift, the paste's ball at high spin and the floor fluid's resets
are left for future black-hole work ("Known risks").

**2026-11-06.** The metric's caching became TreeGH's.

**2026-11-08, step 10, decided by Erik.** Closed in step 10, each measured
in step 10 (the measurements are in `CODE.md`, "Validation ladder" 4, "What
the star decides"):
- Riemann wave speeds: light cone for all variables (the default), or
  split. The light cone; the split speeds fail on the Cowling star
  ("Riemann solver").
- The conservative prolongation width for the matter at stellar surfaces:
  width 3 bounded stays.
- Whether the atmosphere reset needs its stage-limiter role: both roles
  stay.
- The reconstruction the stars run with: PPM for stars.

The question "`(ρ, S_i, S_ij)` to vertices: 2nd order (default) or 4th"
was about `T_ab` until 2026-11-08.

**2026-11-09.** *(Measured 2026-11-09, reverted by Erik the same day:)*
the reset writing `√γ D s = (√γ D) s` from the recovered `s` in every cell
it did not repair, in both roles. The suite beside cf021db's in one job
(593879, cn088, one thread): 55 of 26538 fail, every one through `D s` —
its totals no longer conserved (3·10⁻⁷ of the scale a step on the EM wave,
0.1–14% of the boundary budget on the Balsara tubes, the entropy their
shocks make), the reset no longer a no-op where it repairs nothing, the
interior's bit identity, and the Cowling star's vertex-against-analytic
difference (3.1e−2, all of it `D s`; `D`, `S_i`, `τ`, `D Yₑ` at
0.3–2.1·10⁻⁴). `D`, `S_i`, `τ`, `D Yₑ`, `A_j` and `𝔈` moved in the 9th to
12th digit only (the recovery's seed), and the `D s` errors grew eightfold
(EM wave 4.1e−6 → 3.4e−5, Alfvén 1.4e−3 → 1.1e−2).

**2026-11-10, step 11.** TreeGH's CFL factor under the SSP3 explicit
tableau: `cfl_gh = 1/2` is proposed, half of the star's measured limit of
1.10 (see "Time integration").

**2026-11-29, step 22, closed by Erik.** Two neutrino questions of step 20, and the
Neutrinos section's four proposals:
- **What rung 8g claims of the cold DD2 star**: the mesh's floor. The matter scheme heats
  the star alone, mostly in its outer layers (falling at about order 1–1.4 in `h`, PPM a
  fifth as much as MC), and its neutrinos are that heating's; rung 8g claims the luminosity
  as measured and falling with `h`, and the suite's `Σ𝓔` at `h = 1`, and rung 8 is done.
  The alternatives were the claim at a stated reconstruction (PPM, after rerunning the
  studies), keeping 8g open for a scheme change (an entropy-limited flux, HLLC,
  well-balanced reconstruction), and leakage off while a star is cold. The heating is a
  known risk in `CODE.md`.
- **M0's mean energy stays unbounded**: the absorbed amounts are finite for every `κ`, and
  `E`'s noise where `N` and `𝓔` both vanish is a known risk, with the options (evolve `E`,
  floor `N` and `𝓔`, `E^β` below a floor) for when it matters.
- **Accepted as built**: the bremsstrahlung neutrinos' mean energy, half the pair's
  4.364 T (step 16); coherent scattering on heavy nuclei and α as BRT06's Freedman-limit
  transport cross section (step 16); the light clusters left out of the rates (step 16);
  one ghost layer for `Nτ` (step 17).

**Step 29.** *(Closed in step 29, proposed.)* Stored or evaluated geometry on a
forest of patches: evaluated where a kernel asks, from the mapped vertices; on the
seven-patch ball the queries are 18% of a right-hand side and about 8% of a step (see
"Multi-patch domains", step 29).

**2026-12-24, step 32, closed by Erik.** Width 4 for the cells' ghosts across a kinked glue: no, width
2 stays; and step 29's answer on the geometry is accepted (see "Multi-patch domains", step 32).

## Known risks

**Step 0.** "No MPI yet: single node, although TreeAMR now has its M7" was
amended in step 0.

**2026-10-14.** Decided 2026-10-14: the magnetization cutoff takes σ to
zero where the implicit stage converged poorly.

**Step 3.** The implicit stage's convergence where magnetization and `σΔt`
are both large was measured in step 3, pointwise.

**Step 6.** The diffusion of the light-cone fluxes (Balsara 2's contact,
Balsara 3's dense shell) was measured in step 6.

**Step 7.** MC's entropy floors behind the cylindrical explosion's front
and MP5's instability above `cfl = 1/5` were measured in step 7.

**Step 8.** The matter's operator has been bounded since step 8.

**2026-11-05, decided by Erik.** Spacetimes with black holes are not
expected to work out of the box (the same holds for
TreeGeneralizedHarmonic). Step 9 validated the scheme on analytic
Kerr-Schild backgrounds with the hard paste; what it also showed is left
for future work on black holes.

## The test suite

**2026-10-13, step 0.** Measured at the end of step 0 (2026-10-13), each
from a clean `git archive` in a depot that already had the packages, on this
shared machine at a load of about 6 on 12 cores: **219 tests**, at every
version and thread count — at 1.13, 24 s wall per `Pkg.test` at one thread
and at four, 39 s with `--check-bounds=yes`; at 1.11, 44 s, 29 s and 30 s
(the first of them paid for compiling the test environment). The suite's
own `Test Summary` time is 15–19 s throughout. In a fresh depot (nothing
installed, registry and every package fetched) the 1.11 instantiate took
77 s and the test 92 s; it resolved EntropyEOS and IMEXRungeKutta from their
GitHub URLs, as it must. The log named every upstream ID still probed as
landed or waiting; since 2026-10-14 a landed item guaranteed by `[compat]`
has no probe.

**2026-10-13, step 2.** At the end of step 2 (2026-10-13): **20513 tests**,
a `Test Summary` time of 37–39 s at 1.11 and 28 s at 1.13 at one thread,
four and `--check-bounds=yes`; `test/pointwise_tests.jl` takes about 12 s of
it.

**2026-10-14, step 5.** At the end of step 5 (2026-10-14): **24638 tests**,
a `Test Summary` time of 1m31s at 1.13 at one thread and at four, 1m35s
with `--check-bounds=yes`, and 1m45s and 1m52s at 1.11 at one and four
threads (24292 tests and 40 s at 1.13 before the step); the two step-5
files take about 75 s of it, more than half of that compiling the scheme's
kernels (`test/scheme_tests.jl` and `test/wave_tests.jl`, the convergence
studies, ~50 s, half of it compilation).

**2026-10-14, step 6.** At the end of step 6 (2026-10-14): **24882 tests**,
a `Test Summary` time of 2m42s at 1.13 and 3m25s at 1.11 at one thread
(2m55s and 3m03s at four, 2m57s with `--check-bounds=yes`); the three
step-6 files take about 95 s of it (`test/shocktube_tests.jl`,
`test/resistive_tests.jl`, `test/atmosphere_tests.jl`: ~45, 37 and 11 s);
24638 tests and 1m31s before the step. Every printed number agrees across
versions and thread counts.

**2026-10-15, step 7.** At the end of step 7 the suite is **25293 tests**: `Test Summary` 5m23s at 1.13 and 6m43s at 1.11 at one thread,
7m17s and 8m14s at four, 5m35s with `--check-bounds=yes` (1.13) — on a machine at a load of
8–17 on 12 cores, two suites running at once; 24882 tests and 2m42s (1.13, one thread)
before the step. The new files, alone at one thread: `multid_tests.jl` 67 s (35 s of it
compiling the 2D and 3D kernels), `multid_cases_tests.jl` 60 s, `reconstruction_tests.jl`
35 s; `shocktube_tests.jl` grew to 47 s. Every printed number is identical at one and four
threads; 1.11 and `--check-bounds=yes` agree with each other exactly and differ from 1.13
only in the last one or two digits of L1 errors and conservation drifts (Orszag–Tang's
0.056 ulp a step is 0.037 there).

**Inconsistent:** `CLAUDE.md` ("Commands") recorded the end of step 7 (2026-10-15) as "a `Test
Summary` time of about 5m20s at 1.13 and 6m40s at 1.11 at one thread (7m20s and 8m15s at four,
5m35s with `--check-bounds=yes`), on this machine at a load of about 10 with two suites running at
once"; `PLAN.md`'s record, the one above, has 5m23s, 6m43s, 7m17s and 8m14s, at a load of 8–17.

**2026-10-15.** 1.11 and 1.12 forced `--check-bounds=yes`, so their plain run was the
`--check-bounds=yes` one, and the 1.11-against-1.13 times recorded here
compare the two settings as well as the two versions (measured 2026-10-15).
With the floor at 1.13 (2026-10-15, at a load of about 5–9): **25293
tests**, a `Test Summary` time of 5m01s at one thread, 5m06s at four, 5m34s
with `--check-bounds=yes` and 5m08s for the clean-checkout check, about
150 s of the one-thread run compiling (161 s with bounds checks); every
printed number identical at one and four threads, and to the runs before
the floor changed.

**2026-10-15, step 8.** At the end of step 8 (2026-10-15, Julia 1.13, at a
load of 5–10 with other jobs running): **25369 tests**, a `Test Summary`
time of 6m36s at one thread, 7m13s at four, 7m13s with `--check-bounds=yes`
and 6m34s for the clean-checkout check, against 25293 and 5m08s before the
step; identical output at one and four threads and from the clean checkout,
last digits only with bounds checks (the tracked tube's drift 0.017 → 0.015
ulp, the rotor's 0.036 → 0.040). Every number printed before the step is
unchanged but the walls' (see the first commit). The two step-8 files take
73 s and 44 s alone, compilation included. Under the 10-minute budget, so
no split into a default and a long set. After the
reviewer's round (one `ξ` on every mesh, the complete boundary condition
after every fill, AMR-10 requested): **25373 tests**, 6m45s at one thread,
7m10s at four, 7m20s with `--check-bounds=yes`; identical output at one and
four threads, last digits only with bounds checks.

**2026-10-16, step 8, the finish.** At the end of step 8's finish on
TreeAMR 0.2.2 (2026-10-16, Julia 1.13.2, at a load of 4–6): **25405
tests**, a `Test Summary` time of 6m34s at one thread, 6m59s at four, 7m14s
with `--check-bounds=yes` and 6m37s for the clean-checkout check (wall
6m43s, 7m07s, 7m41s, 6m56s), against 25374 and 6m31s on 5f82040 with
TreeAMR 0.2.2; identical output at one and four threads and from the clean checkout, last
digits only with bounds checks (60 of 256 lines; the tracked tube's drift
0.015 → 0.014 ulp). Under the 10-minute budget, so no split into a default
and a long set. The same
afternoon 1.12 took 5m22s (6m00s with bounds checks, its `Pkg.test()`
default) and 1.11 6m05s with bounds checks — see `CODE.md`, "Julia
version".

**2026-10-24.** After the parent-centred fill became the only one
(2026-10-24, on Symmetry's `amddebugq`, TreeAMR 0.2.6 as resolved there):
**25950 tests** (d456a44 had 25876: +64 from the merged recovery test, +10
the new ghost testset), a `Test Summary` time of 10m18s at one thread, 8m38s
at four and 10m17s for the clean-checkout check on cn112 (EPYC 8534P), and
14m12s with `--check-bounds=yes` on cn084 (EPYC 7532); every printed line
identical at one and four threads, from the clean checkout and to d456a44's
on the same node (but one renamed `@info` label); another CPU moves last
digits. With bounds checks four allocation assertions fail, as they do at
d456a44 (since 2aae714): EntropyEOS 1.1's `con2prim_safe` allocates 544 B on
the floored input there under `--check-bounds=yes`.

**2026-10-24, EntropyEOS 2.0.** After EntropyEOS 2.0 (2026-10-24,
`claude/recovery-pipeline-2`, Symmetry `amddebugq`): **26196 tests** (+200
the Jacobian stencil's check, +40 the rewritten ρ_min-face testset, +9 the
2.0 names, −3 the units check), a `Test Summary` time of 11m50s at one
thread and 9m11s at four on cn112 (EPYC 8534P), the stage-1 baseline
(d94bcf5, 25950 tests) 10m17s in the same job there; 11m50s for the
clean-checkout check on cn112 and 14m14s on cn080 (EPYC 7532); 15m50s with
`--check-bounds=yes` on cn079 (EPYC 7532). One and four threads identical,
and the clean checkout identical to the one-thread run on the same node
(another CPU moves last digits). With bounds checks the four allocation
assertions of the ρ_min-face testset fail, 272 B and 144 B, in EntropyEOS's
nested fallback (EOS-10 in `PLAN.md`; waiting on it, decided by Erik
2026-10-24); every other run passes whole.

**2026-10-24, the step cache.** After the step cache (2026-10-24,
`claude/recovery-pipeline-3` at 1462923, Symmetry, AMD EPYC 7532
throughout): **26268 tests** (+72, `test/step_cache_tests.jl`), a
`Test Summary` time of 10m32s at one thread on cn079 against the stage-2
baseline's 14m00s in the same job (a9cd482, 26196 tests, every test
passing), 9m42s at four threads and 10m41s for the clean-checkout check on
cn080, 12m26s with `--check-bounds=yes` on cn084. One and four threads
identical, the clean checkout identical to the one-thread run. **Four
failures in every run**: the uniform flow's slow cases leave `≤ 10⁻¹¹`
(`1.1–8.4·10⁻¹¹`, warm seeds answering to EntropyEOS's tolerance); with
bounds checks also EOS-10's four. *(Both resolved 2026-10-30: the uniform
flow is asserted to the recovery's tolerance, `≤ 10³·tol`, with a 1000-step
run besides, decided by Erik; EOS-10 landed in EntropyEOS 2.2.1.)*

**2026-10-26.** On EntropyEOS 2.2.0 with `inside_window` (2026-10-26,
`claude/entropyeos-2.2`, Symmetry, AMD EPYC 7532 throughout): **26296
tests**, 26268 → 26296 (+18 the reconstruction's slack testset, the new
reconstruction testset, +8 the step-cache entry
read back, +2 names), a `Test Summary` time of 10m46s at one thread on
cn079 against stage 3's 10m44s in the same job (4929c94, 26268 tests),
9m50s at four threads and 10m49s for the clean-checkout check on cn080,
12m27s with `--check-bounds=yes` on cn081. One and four threads identical,
the clean checkout identical to the one-thread run; against stage 3 only
ARS(4,4,3) near the vacuum moves (three lines; [Primitive
recovery](#primitive-recovery), "EntropyEOS 2.1 and 2.2"). The same **four failures** (the uniform flow, stage 3's numbers
to every digit), and with bounds checks EOS-10's four.

**2026-10-30.** On EntropyEOS 2.2.1 with the uniform flow asserted to the
recovery's tolerance (2026-10-30, `claude/entropyeos-2.2` at 5e516c6,
Symmetry, AMD EPYC 7532 throughout): **26304 tests** (+8, the 1000-step
uniform flows), **every run passing whole**: a `Test Summary` time of
10m49s at one thread on cn085 against 16c48ed's 10m42s in the same job,
9m58s at four threads and 10m48s for the clean-checkout check on cn079,
12m58s with `--check-bounds=yes` on cn080. One and four threads identical,
the clean checkout identical to the one-thread run, and every printed line
identical to 16c48ed's (EntropyEOS 2.2.0) but the four new ones.

**2026-10-30, the two-phase recovery.** After the two-phase recovery
(2026-10-30, `claude/recovery-pipeline-4` at 0334aed, Symmetry, AMD EPYC
7532 throughout): **26353 tests** (+49, `test/two_phase_tests.jl`),
**every run passing whole**: a `Test Summary` time of 11m17s at one thread
on cn082 against fea242a's 11m05s in the same job, 10m21s at four threads
there, 11m19s for the clean-checkout check and 13m16s with
`--check-bounds=yes` on cn079. One and four threads identical, the clean
checkout identical to the one-thread run, every printed line identical to
fea242a's but the nine new ones, and bounds checks moving last digits only
(68 lines).

**2026-11-02.** With fused the default (2026-11-02, 03566f4, Symmetry):
**26353 tests**, every run passing whole: 11m04s at one thread on cn079
(EPYC 7532) against fea242a's 10m54s in the same job, 10m06s at four
threads and 11m13s for the clean-checkout check on cn080 (EPYC 7532), 9m46s
with `--check-bounds=yes` on cn093 (EPYC 7543). One and four threads
identical, the clean checkout identical to the one-thread run, every printed
line of the scheme identical to fea242a's but the nine new ones; six lines
of the pointwise metric tests moved at 10⁻¹⁵ because the registry resolved
ForwardDiff 1.4.7 (and TreeAMR 0.2.7) for the new tree, against 1.4.6 (and
0.2.6) for fea242a's of 2026-10-30.

**2026-11-02, step 9.** Step 9 (2026-11-02,
`claude/step-9-curved-backgrounds` at af0c482, Symmetry, AMD EPYC 7532):
**26425 tests** (+72, `test/curved_tests.jl`), one failure (the Michel `uʳ`
bound, 1.006e−14 against 1e−14 on the EPYC, fixed in cb41add), a
`Test Summary` time of 14m35s at one thread on cn082 (the curved file about
3.5 min of it, compilation included: about 3.5 min more than step 8's, the
curved file's 72 tests and its four evolutions; close to the 15-minute
line, where a split was proposed); the same one failure at four threads (cn080) and with bounds
checks (cn081). At cb41add (jobs 588117–588119): **26425 tests, every run
passing whole** — 14m21s at one thread on cn081 (EPYC 7532) against
9e686a2's 11m08s (26353 tests) in the same job, 11m38s at four threads and
14m28s for the clean-checkout check on cn092 (EPYC 7532), 12m38s with
`--check-bounds=yes` on cn093 (EPYC 7543). One and four threads identical,
the clean checkout identical to the one-thread run, every line of the
baseline present in the one-thread run (11 new lines); bounds checks, on the
other CPU, move 70 lines. The suite stays whole at about 14 minutes, the
curved file in it (decided by Erik 2026-11-03: no split; `test/curved_tests.jl`
stays in the main suite). `test/curved_tests.jl` took ~2 min with compilation.

**2026-11-03.** With option 1, the static potentials' absolute hook
(2026-11-03, 5bea724, Symmetry, AMD EPYC 7532 throughout): **26428 tests**
(+3, the boundary testset), every run passing whole — 14m20s at one thread
on cn079 against cb41add's 14m16s in the same job, 11m51s at four threads
and 14m35s for the clean-checkout check on cn082, 16m55s with
`--check-bounds=yes` on cn080. One and four threads identical, the clean
checkout identical to the one-thread run, every line of cb41add's present
but the six curved lines the absolute hook moves (seven new ones in their
place); bounds checks move 70 lines.

**2026-11-03, step 9, round 4.** With the spinning Wald case (round 4,
2026-11-03, 0858776, Symmetry): **26442 tests** (+14), every run passing
whole — 14m48s at one thread on cn082 (EPYC 7532) against 5bea724's 14m38s
in the same job, 9m00s at four threads and 11m01s for the clean-checkout
check on cn107 (EPYC 7543), 17m03s with `--check-bounds=yes` on cn083 (EPYC
7532); one and four threads identical, the clean checkout identical to the
one-thread run, every line of 5bea724's present (three new); bounds checks
move 70 lines.

**2026-11-06, step 10.** Step 10 (2026-11-06, the tree of 14e3b87,
Symmetry, amddebugq): **26516 tests** (+74, `test/tov_tests.jl`), every run
passing whole — 13m46.7s at one thread on cn110 (EPYC 7543) against main's
11m03.6s (26442 tests) in the same job, 14m03.1s at four threads and
18m31.3s for the clean-checkout check on cn087 (EPYC 7532), 20m57.7s with
`--check-bounds=yes` on cn086 (EPYC 7532); one and four threads identical,
the clean checkout identical to the one-thread run, every line of main's
present (seven new); bounds checks move 74 lines.

**2026-11-08.** The suite runs in tiers, the ones GitHub CI runs
(`test/tiers.jl`, 2026-11-08, after TreeGeneralizedHarmonic's of
2026-11-06); the runs several testsets read
moved from top-level constants to `computed_once`, and the helpers shared
between files moved to files of their own. Measured on Symmetry (2026-11-08,
jobs 593535–593537): the full tier prints every line the suite printed
before, at one thread and at four, 26442 tests passing.

**2026-11-08.** The full suite as a commit status (`ci/full-suite.sh`,
`ci/full-suite-symmetry.sh`) was added 2026-11-08, from TreeGH's scripts.
Step 10 rebased onto main's tiers (2026-11-08):
`test/tov_tests.jl`'s testsets run in every tier, unmarked (the file alone
2m25s on the laptop, compilation included). The full tier on Symmetry
(2026-11-08, jobs 593564–593566): **26516 tests**, every run passing whole
— 13m52.5s at one thread on cn103 (EPYC 7543) against main's (a19097d)
11m12.6s (26442 tests) in the same job, 14m20.0s at four threads and
18m54.7s for the clean-checkout check on cn087 (EPYC 7532), 16m06.1s with
`--check-bounds=yes` on cn103; one and four threads identical, the clean
checkout identical to the four-thread run, every line of main's present
(seven new), every line identical to the run before the rebase; bounds
checks move 72 lines.

**2026-11-08, step 10, round 2.** The suite at round 2 (2026-11-08,
Symmetry cn103, EPYC 7543, uncommitted tree): **26538 tests, every run
passing whole** — 16m19s at one thread, 11m41s at four, 20m44s with
`--check-bounds=yes`; one and four threads identical, bounds checks moving
70 lines.

**2026-11-10, step 11.** The suite at step 11's package side (ADMMatter,
`flags`; commit 23f8b36, Symmetry, jobs 595048–595053): **26552 tests,
every run passing whole**:
- 21m58.0s at one thread in a tree without a `Manifest.toml` (cn090, EPYC
  7532);
- 11m41.6s at four threads (cn104, EPYC 7543);
- 20m47.7s with `--check-bounds=yes` (cn107, EPYC 7543).

The coupled suite, `coupled/runtests.jl`, which is new: 20 tests, then 22
with the fill key's testset (c7e5eb2). At one thread, at four and with
bounds checks it took 4m35.2s, 3m31.0s and 4m42.9s at 23f8b36, and 3m37.5s,
2m47.2s and 3m31.1s at c7e5eb2.

**2026-11-15, step 12.** The suite with `test/magnetized_tov_tests.jl`
(dc8214b), on the laptop only (Apple M-series, aarch64, Julia 1.13.4), since
every CPU node of Symmetry was down: **26635 tests, every run passing
whole** — 13m01.6s at one thread, 11m05.3s at four, 15m36.4s with
`--check-bounds=yes`. The new file alone, full tier, at four threads:
39 tests in 1m38s, of which the `@full_tier` convergence run (`h = 1/2` to
`2M`) takes 39 s and the `h = 1` run 83 s, most of it compilation.

The clean-checkout check (no `Manifest.toml`, a `git archive` of 603c63b,
Julia 1.13.4, four threads, laptop): **26635/26635** in 13m04.0s.

**2026-11-15, step 12, on Trillium** (SciNet; AMD EPYC 9655, whole nodes;
Julia 1.13.4; the depot on scratch, the jobs offline). The suite at 01ff9cf, the
case at `cutoff = 10⁴`: **26635 tests, every run passing whole** — 13m33.6s at one
thread (tri0008, job 2865283), 10m42.2s at four (tri0021, 2865282), 16m33.3s with
`--check-bounds=yes` (tri0021, 2865284), and 10m07.3s at four threads in the clean
checkout (`git archive`, no `Manifest.toml`, resolved on the login node; tri0171,
2865285). The coupled suite: 25/25 at one thread (3m01.2s), at four (2m24.4s) and
at four with bounds checks (3m04.4s) (tri0369, 2865286). At 2cc2faa, before the
cutoff, the same runs had passed too (26635; 13m40.4s, 10m08.3s, 16m39.2s,
10m57.6s; coupled 25/25 ×3; jobs 2864691–2864695).

**2026-11-16, step 12, after review** (Trillium, AMD EPYC 9655). The suite at
a237712, with the squared profile and the confined field: **26658 tests, every
run passing whole** — 18m09.9s at one thread (tri0349, job 2870892), 11m02.5s at
four (tri0103, 2870891), 16m36.0s with `--check-bounds=yes` (tri0033, 2870893),
10m09.5s in the clean checkout at four threads (tri0103, 2870894). The coupled
suite: 25/25 at one thread (3m01.4s), four (2m33.2s) and four with bounds checks
(3m01.3s) (tri0370, 2870895).

**2026-11-16, step 12, rung 6 coupled** (Trillium, AMD EPYC 9655). The coupled
suite with the magnetized star's two testsets, on the tree of this change
before its commit: **32/32** at one thread (3m21.7s), four (2m36.8s) and four
with bounds checks (3m19.6s) (tri0143, job 2873387). Nothing under `src/` or
`test/` changed, so the package's suite was not rerun.

**2026-11-17, step 12, σ's threshold as a density** (Trillium, AMD EPYC 9655). The
suite at 4edf568, with the new testset (6 tests): **26664 tests, every run passing
whole** — 13m34.9s at one thread (tri0839, job 2878361), 10m07.2s at four (tri0846,
2878362), 16m24.0s with `--check-bounds=yes` (tri1121, 2878363), 11m00.9s in the
clean checkout at four threads (`git archive`, no `Manifest.toml`, resolved on the
login node; tri0466, 2878369). The coupled suite: 32/32 at one thread (3m19.7s),
four (2m45.1s) and four with bounds checks (3m22.3s) (tri0726, 2878364).

**2026-11-18, the suite through SimLaunch.** Erik asked for the launch
scripts to go through [SimLaunch](https://github.com/eschnett/SimLaunch.jl)
before step 14. The one committed launch script, `ci/full-suite-symmetry.sh`,
packed a `git archive` into one fixed tree on Symmetry, wrote its own batch
script for one four-thread run in `amddebugq` and wrote `result.txt` for its
`collect`. It is replaced by `jobs/full-suite.toml` and
`ci/full-suite-cluster.sh`. The spec runs the suite three ways side by side on
one node: one thread, four threads, bounds checks, each at the floor
(`julia = "1.13"`). Each commit is a study of its own, snapshotted from the
commit (`--rev`) and compiled once per site, in place of the fixed tree.
`ci/full-suite.sh` keeps the workstation's run and lost the options only the
Symmetry job used, and `ci/suite-summary.sh` is the one parser of Test's
summary for all three. The step-11 and step-12 study jobs were scratch
scripts, never committed; they move to specs when a run of them is next due.
The old fixed tree, `/home/eschnetter/claude/full-suite/TreeGRRMHD`, is left
on Symmetry.

SimLaunch lacked four things this needed, reported to Erik and added to
SimLaunch the same day: a snapshot of a commit rather than the working tree
(`snapshot --rev`), a Julia version per run (`julia`), `test/Project.toml`'s
`[compat]` in the test environment, and a single look with an exit code
(`wait --once`).

Measured (2026-11-18, Symmetry job 605543 on cn101, EPYC 7543, `amddebugq`;
the working tree at 891cdfa with the new files, uncommitted, study
`grrmhd-suite-check1`): **26664 tests, every run passing whole** — 20m10.3s
at one thread, 14m50.9s at four, 25m37.4s with `--check-bounds=yes`, the
job 25m40s; the three side by side are slower than each alone (step 12's
were 13m35s, 10m07s and 16m24s on Trillium), and still fit in the hour.

**2026-11-19, step 14.** The suite gained the thread digests
(`test/threading_tests.jl`) and the device tests with the CPU standing in
(`test/device_tests.jl`): **26745 tests, every run passing whole** (Symmetry
job 606356 on cn090, EPYC 7532, `amddebugq`; study `grrmhd-step14-2`, the
working tree at 4ba35d3 with step 14's changes, uncommitted) — 33m43s at one
thread, 25m08s at four, 40m20s with `--check-bounds=yes`, side by side. On
Zen 2 the bounds-checked run takes two thirds of the hour that `amddebugq`
allows. Alone, the device tests ran 304 of 304 on an H200 in 15m21s (job
606423) and 152 of 152 on an M3 Pro.

**2026-11-20, step 14 committed.** At 720a24d, with the two-phase default
and its testset: **26746 tests, every run passing whole** (Symmetry job
606811 on cn095, EPYC 7543, `amddebugq`; `ci/full-suite-cluster.sh`, study
`full-suite-720a24d6793e`) — 25m13s at one thread, 18m34s at four, 31m29s
with `--check-bounds=yes`, side by side, the job 31m34s. Zen 3 takes a
quarter less than step 14's first run on Zen 2. Alone, the device tests ran
154 of 154 on the M3 Pro.

**2026-11-20, step 13.** The tabulated star (`test/tabulated_tov_tests.jl`,
five testsets on DD2, gated on `ENTROPYEOS_TABLE_DIR` by `test/tables.jl`)
and the `Yₑ` advection (`test/ye_advection_tests.jl`, two `@serial_tier`
testsets): **26785 tests, every run passing whole** with the tables
(Symmetry job 607067 on cn091, EPYC 7532, `amddebugq`;
`ci/full-suite-cluster.sh`, study `full-suite-13a91ed69f4b`) — 39m46s at
one thread, 26m35s at four, 48m22s with `--check-bounds=yes`, side by side:
the bounds-checked run on Zen 2 now takes four fifths of `amddebugq`'s
hour. Without the variable (the clean checkout on the M3 Pro, 1.13, four
threads) the five gated testsets are each one broken test and named at the
end: 26772 passing, 5 broken, in 18m04s. A step on the table costs about
2.7 times the polytrope's per cell (the M3 Pro, four threads).

**2026-11-24, step 15.** At dae7097, after the review pass (comments, the module docstring
and one log string changed in the code): **26785 tests, every run passing whole** with the
tables (Symmetry job 610236 on cn101, EPYC 7543, `amddebugq`; `ci/full-suite-cluster.sh`,
study `full-suite-dae70977cb7d`, not posted) — 30m00s at one thread, 21m51s at four, 37m04s
with `--check-bounds=yes`, side by side, the job 37m11s.

**2026-11-25, running distributed.** The review fixes (7c0c5ca) and "Running distributed",
uncommitted, on the M3 Pro (1.13.4, the tables): `test/checkpoint_tests.jl` and
`test/mpi_tests.jl` (the MPI comparison, 202 tests) are new, and the prerequisite tests
check TreeIOHDF5's names and the public communicator verbs. **27019 tests at one thread**
(the MPI workload started beside the suite and beside the bounds-checked run: 1813 s,
against 140 s alone), 30m29s; **26818 with `--check-bounds=yes`** (34m06s) and **at four
threads** (15m38s), each with the MPI comparison skipped (`TREEGRRMHD_TEST_MPI=0`) as
one broken test. The first two runs failed 6 checks of a new prerequisite test, which
asked that the public verbs not be in `names(TreeAMR)` — they are, since 1.11 `names`
lists public names — and the four-thread run passed with the test fixed to
`Base.isexported`. The coupled suite, 96 of 96 in 8m18s (its device testset with the CPU
standing in, and its two-rank comparison, 52 tests). Not yet run on Symmetry.

**2026-11-25, step 16.** The neutrino rates (`test/neutrino_rates_tests.jl`, 11 305 tests,
pointwise, no tier; 10.4 s alone on the M3 Pro): **38090 tests, every run passing whole**
with the tables (Symmetry job 611295 on cn085, EPYC 7532, `amddebugq`; `jobs/full-suite.toml`
on SimLaunch's snapshot of the uncommitted working tree, study `step16-rates-suite`, not
posted) — 42m25s at one thread, 29m11s at four, 51m09s with `--check-bounds=yes`, side by
side. Against step 13 on the same CPU, 2.7 minutes more in each run; the bounds-checked run
on Zen 2 now takes 85% of `amddebugq`'s hour. The log still reports EOS-0 landed (EntropyEOS
in a reachable registry) beside EOS-3, EOS-12 and GH-2, GH-6, GH-7 waiting.

**2026-11-25, step 16 on EntropyEOS 2.4.0.** After EOS-12 landed, with EntropyEOS from
General by `[compat]` `"2.4"`, the EOS-0 and EOS-12 probes retired, the EOS-13 probe and the
composition's testset added: **38110 tests, every run passing whole** with the tables
(Symmetry job 611362 on cn106, EPYC 7543, `amddebugq`; study `step16-eos24-suite`, the
uncommitted working tree, not posted) — 32m22s at one thread, 24m02s at four, 39m04s with
`--check-bounds=yes`, side by side. Against step 15 on Zen 3, about two minutes more in
each run. The log reports EOS-3, EOS-13 and GH-2, GH-6, GH-7 waiting.

**2026-11-25, step 17.** The optical depth (`test/optical_depth_tests.jl`, 35 tests, 2D and 3D,
no tier; 43 s alone on the M3 Pro): **38145 tests, every run passing whole** with the tables
(Symmetry job 611409 on cn110, EPYC 7543, `amddebugq`; study `step17-depth-suite`, the
uncommitted working tree, not posted) — 32m57s at one thread, 23m04s at four, 40m06s with
`--check-bounds=yes`, side by side.

**2026-11-25, step 18 (first version).** M0 with face velocities from the cells' `uⁱ`
(`test/m0_tests.jl`, 23 tests): **38168 tests, every run passing whole** with the tables
(Symmetry job 611504 on cn103, EPYC 7543, `amddebugq`; study `step18-m0-suite`, the
uncommitted working tree, not posted) — 34m32s at one thread, 23m35s at four, 42m10s with
`--check-bounds=yes`, side by side. The version committed reconstructs `uⁱ`; its run is
below.

**2026-11-25, step 18.** As committed (a3a8d4e: `uⁱ` reconstructed, MC throughout,
`test/m0_tests.jl` 26 tests): **38171 tests, every run passing whole** with the tables
(Symmetry job 611576 on cn104, EPYC 7543, `amddebugq`; study `step18-mc-suite`, not posted) —
35m30s at one thread, 26m11s at four, 43m30s with `--check-bounds=yes`, side by side. Its
64³ study (job 611581, `bin/m0_ball.jl`): the uniform medium's L1 errors 4.9, 9.9, 13.1
`·10⁻⁴` on 16³, 1.23, 2.19, 2.74 `·10⁻⁴` on 32³, 2.75, 4.66, 5.76 `·10⁻⁵` on 64³, the
rates 1.99, 2.18, 2.25 and 2.16, 2.23, 2.25 (κ = 4, 1, 0).

**2026-11-25, step 19.** The neutrinos' feedback (`test/neutrino_coupling_tests.jl`, 16 tests,
2D and 3D): **38187 tests, every run passing whole** with the tables (Symmetry job 611859 on
cn104, EPYC 7543, `amddebugq`; study `step19-coupling-suite`, the uncommitted working tree,
not posted) — 36m59s at one thread, 24m36s at four, 45m35s with `--check-bounds=yes`, side by
side; the bounds-checked run now takes three quarters of `amddebugq`'s hour on Zen 3.

**2026-11-25, PR 18 merged with "Running distributed".** At b9579b8 (steps 16–19 with
`main`'s PR 16, and the test that `evolve!` refuses neutrinos with a checkpoint or a
restart): **38423 tests, every run passing whole** with the tables (Symmetry job 612323 on
cn101, EPYC 7543, `amddebugq`; study `pr18-merged-suite`, not posted) — 38m10s at one
thread, 27m13s at four, 46m42s with `--check-bounds=yes`, side by side.

**2026-11-26, EOS-13 withdrawn.** At 6c45220 (the scattering blocking from the free gas's
density, the EOS-13 probe removed, its new testset): **38428 tests, every run passing
whole** with the tables (Symmetry job 613620 on cn096, EPYC 7543, `amddebugq`; study
`full-suite-6c4522075c1f`, not posted) — 38m04s at one thread, 26m39s at four, 46m47s with
`--check-bounds=yes`, side by side.

**2026-11-26, step 20.** At 8697f7b (the composition in the kernels, neutrino checkpoints,
the hot star, the shell luminosity, the DD2 stars with neutrinos, the hot star in the device
tests): **38754 tests, every run passing whole** with the tables (Symmetry job 614143 on
cn103, EPYC 7543, `amddebugq`; study `full-suite-8697f7b07b08`, not posted) — 44m11s at one
thread, 29m26s at four, 55m29s with `--check-bounds=yes`, side by side: the bounds-checked
run is within five minutes of `amddebugq`'s hour on Zen 3. The step-20 testsets gave the
laptop's numbers on x86 (the stars' totals and central temperatures to every printed digit).

**2026-11-27, step 20, M0's absorbed amounts.** On 993e993 with the uncommitted fix of the
reset's NaN (M0's absorbed share, the opacity's underflow branch, their testset) and the
heating study's script keys: **38765 tests, every run passing whole** with the tables
(Symmetry job 615902 on cn095, EPYC 7543, `amddebugq`; study `step20-absorb-suite`, from
the working tree, not posted) — 38m16s at one thread, 26m31s at four, 48m31s with
`--check-bounds=yes`, side by side; 11 tests more than at 8697f7b, 8 of them the new
testset's.

**2026-11-27, the neutrinos on TreeAMR 0.3.** At 6f85377 (`main`'s closed blocks merged
into PR 18's branch, steps 16–20): **38764 tests, every run passing whole** with the tables
(Symmetry job 616217 on cn107, EPYC 7543, `amddebugq`; study `full-suite-6f8537709f5c`, not
posted) — 41m54s at one thread, 30m30s at four, 52m33s with `--check-bounds=yes`, side by
side; one test fewer than before the merge, the interior paste's that `main` dropped. The
coupled suite (`jobs/coupled-suite.toml`, job 616296, the same study): 96 of 96 at one
thread (10m25s), four (6m56s) and with bounds checks (14m24s), TreeGH from its `main` on
TreeAMR 0.3. The device tests on an H200 (`jobs/device-tests.toml`, job 616223 on cn111,
moved to `h200preq` from a full `h200q`): 470 of 470 in 32m54s, the hot DD2 star with
neutrinos included. The clean-checkout check at 1.13, quick tier, on the laptop: 38656 passing,
the 16 left-out testsets (7 for DD2, 9 for the tier) as broken; TreeAMR 0.3.0, TreeIOHDF5
0.2.0 and EntropyEOS 2.6.0 from General.

**2026-11-29, step 21.** At 9d8ba6f (step 21, the neutrino MPI cases in both suites):
**38892 tests, every run passing whole** with the tables (study `full-suite-9d8ba6fb3cc6`,
not posted) — 56m11s at one thread and 40m13s at four side by side (job 620034 on cn092,
EPYC 7532, `amddebugq`), whose bounds-checked run ran past the hour; rerun alone on `amdq`
(job 620135 on cn107, EPYC 7543), 52m23s. The coupled suite (job 620037, cn083): 156 of 156
at one thread (15m02s), four (10m07s) and with bounds checks (21m33s).

**2026-11-29, where the suite's time goes.** The suite's log had said "the MPI workload ran
for 3370 s", and that looked like the critical path; it was the time from the workload's
launch to its collection at the end of the suite, so the suite's own length. Measured
instead, with each file's wall time and the workload's own printed at the end (study
`suite-timing-step21`, from the working tree on 9d8ba6f, job 620197 on an EPYC 7532,
`amdq`): the workload took 304, 306 and 352 s beside the suite (and 6m40s–12m19s alone,
job 620173), and the files took 56m10s at one thread, 38m32s at four and 67m12s with bounds
checks, the longest `device_tests.jl` (686, 283 and 860 s), then `curved_tests.jl` (243 s at
one thread), `m0_tests.jl` (219 s), `threading_tests.jl` (189 s at every count),
`neutrino_star_tests.jl` (176 s), `multid_cases_tests.jl` (173 s) and
`vertex_metric_tests.jl` (171 s; 356 s with bounds checks). Two cuts that drop no check: on
the CPU stand-in the device tests' "device" run was the host run's very call, made twice, and
is now made once and compared with itself (locally 118 of 118 standalone); and the thread
test's subprocess, a second Julia that compiles three runs while the suite waited, starts at
the start of the suite where the machine has room for it (`test/thread_jobs.jl`), as the MPI
job does.

**2026-11-29, the suite shortened.** At 6823c5e (the device runs once on the stand-in, the
thread test's subprocess beside the suite): **38913 tests, every run passing whole** with the
tables (Symmetry job 620400 on cn103, EPYC 7543, `amddebugq`; study
`full-suite-6823c5ecf5b8`, not posted) — 36m48s at one thread, 26m31s at four, 45m49s with
`--check-bounds=yes`, side by side, against 44m11s, 29m26s and 55m29s at step 20 on the same
CPU type. `device_tests.jl` took 327, 167 and 410 s, `threading_tests.jl` 39, 11 and 51 s
(189 s at every count before, on an EPYC 7532), the MPI workload 229–270 s.

**2026-11-29, step 22.** At dde6526 (the review pass, rung 8 done, `PLAN.md` retired):
**38913 tests, every run passing whole** with the tables (Symmetry job 620707 on cn095, EPYC
7543, `amddebugq`; study `full-suite-dde652617fe5`, from the commit's clean snapshot, not
posted) — 36m43s at one thread, 28m04s at four, 45m28s with `--check-bounds=yes`, side by
side.

**2026-12-01, every state unified.** On dde6526's successor in the working tree (TreeAMR's
rule, TreeAMR 0.3.3 and TreeIOHDF5 0.2.2 from the registry): **38959 tests, every run passing
whole** with the tables (Symmetry job 622899 on cn103, EPYC 7543, `amddebugq`; study
`unified-rule-wt1`, a snapshot of the uncommitted tree, not posted) — 39m11s at one thread,
32m01s at four, 48m28s with `--check-bounds=yes`, side by side. The 46 tests more than
at step 22 are the checks added with the rule: `unified_tests.jl`'s 12 (48 s), the
prerequisite names, the split interior count and the MPI workload's `unified=` lines. The
MPI workload took 253–293 s. The measurements `unified_tests.jl` prints are the laptop's bit
for bit.

**2026-12-02, step 23.** At 83eff23 (the geometry provider, rung P0; tested as 5b30b7c, the
same tree under its first message): **39026 tests, every run passing whole** with the
tables, on Trillium (job 3006909 on tri0198, AMD EPYC 9655,
`debug`, Julia 1.13.4; Symmetry's AMD nodes were all taken that evening, and Erik asked for
another cluster) — 29m47s at one thread, 23m54s at four, 35m57s with `--check-bounds=yes`,
and the clean-checkout check 23m33s at four threads, side by side on one node. The 67 tests
more than on 2026-12-01 are `test/geometry_tests.jl`'s (99 s at one thread, 142 s with bounds
checks); its log names `waiting: AMR-20`. The MPI workload took 179 s. The first try (job
3006520) found one failure, `m0_tests.jl` calling `m0_state` with the signature of before the
step (fixed in 83eff23), and showed that on Trillium `Pkg.test` cannot run in a job, whose
depot is read-only (it takes a lock beside an installed package): the clean-checkout check is
there the commit's `git archive`, instantiated afresh without a `Manifest.toml` on a login
node (General and the `[sources]` URLs, TreeMultiPatch from GitHub), and its test
environment, `test/Project.toml` with the package, run by `test/runtests.jl` in the job.

**2026-12-03, step 24.** At 6d4d51b (the mapped cells, rung P1a): **43485 tests, every run
passing whole** with the tables, on Trillium (job 3007392 on tri0001, AMD EPYC 9655,
`debug`, Julia 1.13.4; Symmetry's AMD nodes were all taken, its four idle ones reserved,
and a precompile job of ours there pending, which was cancelled) — 37m38s at one thread,
29m08s at four, 45m34s with `--check-bounds=yes`, and the clean-checkout check 30m00s at
four threads (the commit's `git archive`, resolved afresh on a login node without a
`Manifest.toml`, its test environment run by `test/runtests.jl` in the job), side by side
on one node. The 4459 tests more than step 23's are `test/mapped_cells_tests.jl`'s (419 s
at one thread, 290 s at four, 515 s with bounds checks, the 3D waves in the full tier the
most of it), two allocation checks in `geometry_tests.jl` (102 s) and the AMR-21 probe.
The bounds-checked run now takes three quarters of `debug`'s hour. The log names
`waiting: AMR-20` and `waiting: AMR-21`. The first try (job 3007304, at 6ec3864) failed in
every run at `mapped_cells_tests.jl`'s `import EntropyEOS`, which the test environment
lacks: the laptop's runs had used an environment of their own (fixed in 6d4d51b, and the
laptop's checks since run in `test/Project.toml`'s environment). `bin/bitwise_compare.jl`
in the same job, against `main` (6c692ba): every `du` and state of the four cases equal to
the bit, and a right-hand side allocating the same bytes but the vertex metric's, 4362304
against 4361296 (57610304 at 6ec3864, the boxing closure).

**2026-12-03, step 24's tiering.** `test/mapped_cells_tests.jl` keeps 4437 tests in the
quick and threaded tiers and leaves four testsets to the full tier (the 2D and 3D waves,
the 3D brick through the mapped arithmetic and the 3D uniform flow): 74 s against 383 s
on the laptop at one thread. The quick tier of the whole suite, one thread,
`--check-bounds=yes`, on Trillium (job 3007792 on tri0001, AMD EPYC 9655, Julia 1.13.4):
43359 tests passing and 20 left out, 26m53s, the file 73 s of it. The full tier is as on
the step's run, 43485 tests.

**2026-12-03, step 25.** At 5d472c1 (the mapped fields, rung P1b; run as 5f3afc0, whose
tree differs only in `CODE.md` and `HISTORY.md`): **47980 tests, every run passing
whole** with the tables, on Trillium (job 3008060 on tri0288, AMD EPYC 9655, `compute`,
Julia 1.13.4; Symmetry's AMD nodes were allocated or reserved, and the job started after
hours behind a maintenance drain) — side by side on one node:

```
Test Summary: |  Pass  Total      Time
TreeGRRMHD.jl | 47980  47980  58m04.3s
TreeGRRMHD.jl | 47980  47980  38m34.9s
TreeGRRMHD.jl | 47980  47980  66m44.6s
TreeGRRMHD.jl | 47980  47980  38m28.5s
```

at one thread, at four, with `--check-bounds=yes`, and the clean-checkout check at four
threads (the commit's `git archive`, resolved afresh on a login node without a
`Manifest.toml`, its test environment run by `test/runtests.jl` in the job): 58m13s,
38m43s, 66m53s and 38m37s of wall time, against step 24's 37m38s, 29m08s, 45m34s and
30m00s on the same CPU type. The 4495 tests more are `test/mapped_fields_tests.jl`'s 4496
and one refusal fewer in `mapped_cells_tests.jl`. The time more is these two files:
`mapped_fields_tests.jl` took 812, 464 and 869 s (one thread, four, bounds checks), and
`mapped_cells_tests.jl` 850, 391 and 931 s against step 24's 419, 290 and 515 s, its
tests unchanged but for that refusal (not measured apart; presumably the fields' half,
which now runs through the mapped arithmetic on its non-affine blocks). The one-thread and bounds-checked runs now exceed
an hour, `debug`'s and `amddebugq`'s limit. The log names `waiting: AMR-20` and
`AMR-21 waiting`. The MPI workload took 177–202 s. `bin/bitwise_compare.jl` in the same
job, against `main` (6c692ba): every `du` and state of the four cases equal to the bit,
a right-hand side allocating step 24's bytes ("Multi-patch domains", step 25).

**2026-12-03, step 26.** At 4832179 (the annulus, rung P2): **103637 tests, every run
passing whole** with the tables, on Trillium (job 3008830 on tri0252, AMD EPYC 9655,
`compute`, Julia 1.13.4; Symmetry's `amdq` showed idle nodes behind 23 pending jobs and
`amddebugq` none, and Trillium keeps the comparison with steps 23–25 on one CPU type) —
side by side on one node:

```
Test Summary: |   Pass   Total      Time
TreeGRRMHD.jl | 103637  103637  50m32.9s
TreeGRRMHD.jl | 103637  103637  37m51.2s
TreeGRRMHD.jl | 103637  103637  59m38.4s
TreeGRRMHD.jl | 103637  103637  38m44.1s
```

at one thread, at four, with `--check-bounds=yes`, and the clean-checkout check at four
threads (the commit's `git archive`, resolved afresh on a login node without a
`Manifest.toml`, its test environment run by `test/runtests.jl` in the job): 50m41s,
37m59s, 59m47s and 38m52s of wall time, against step 25's 58m13s, 38m43s, 66m53s and
38m37s. Beside them the quick tier at one thread with bounds checks, GitHub's quick cell:
`103461 passed, 21 broken (left out), 35m17s`. The 55657 tests more than step 25's are
`test/annulus_tests.jl`'s 101 and, by difference, 55556 from 27652ae's per-cell checks
that `cell_geometry` and `face_row_areas` are the face-by-face numbers bit for bit, which
no suite had run before. `annulus_tests.jl` took 135, 110 and 150 s (one thread, four,
bounds checks) in the full tier and 70 s in the quick tier with bounds checks; the time
the suite saved is 27652ae's, `mapped_cells_tests.jl` and `mapped_fields_tests.jl` at one
thread 445 and 638 s against 850 and 812 s (job 3008672, the same tree but for the
annulus file's tiering commit, whose four runs took 50m51s, 38m41s, 60m12s and 37m55s).
The log names `waiting: AMR-20` and `AMR-21 waiting`. The MPI workload took 177–203 s.
`bin/bitwise_compare.jl` in the same job, against `main` (6c692ba): every `du` and state
of the four cases equal to the bit, and a right-hand side allocating 183200, 285696,
4362304 and 4989104 bytes, step 25's on Trillium.

**2026-12-03, out of the debug partitions (Erik).** With the multi-patch rungs the
full suite outgrew the hour that `amddebugq` and Trillium's `debug` give a job: at step 26
the bounds-checked run took 59m38s on Trillium's EPYC 9655, and Symmetry's Zen 2 and Zen
3 nodes are slower. Asked whether to trim the full-tier studies or leave the debug
partitions, Erik chose the second: the suite runs in `amdq` (on Trillium `compute`),
`jobs/full-suite.toml` asks for two hours (2ecb4af), every full-tier study stays, and the
tests are to be cleaned up later. Until then `CODE.md`'s rule that the suite fit
`amddebugq`'s hour is withdrawn.

**2026-12-03, step 27.** At ed8cadb (the cube is the brick, rung P3, with ba6a8b5's
real shift in the mapped tests and f539ef7 before it): **103660 tests, every run passing
whole**, on Trillium (job 3009950 on tri0327, AMD EPYC 9655, `compute`, Julia 1.13.4) —
side by side on one node:

```
Test Summary: |   Pass   Total      Time
TreeGRRMHD.jl | 103660  103660  51m39.4s
TreeGRRMHD.jl | 103660  103660  39m11.4s
TreeGRRMHD.jl | 103660  103660  60m42.8s
TreeGRRMHD.jl | 103660  103660  38m51.1s
```

at one thread, at four, with `--check-bounds=yes`, and the clean-checkout check at four
threads (the commit's `git archive`, resolved without a `Manifest.toml` on a login node,
its test environment run by `test/runtests.jl` in the job); the job took 1h01m. Beside
them the quick tier at one thread with bounds checks: `103480 passed, 22 broken (left
out), 36m00s`. `test/cube_brick_tests.jl` took 64, 49 and 73 s (one thread, four, bounds
checks) and 51 s in the quick tier; the multi-patch files at one thread:
`mapped_fields_tests.jl` 635 s, `mapped_cells_tests.jl` 440 s, `annulus_tests.jl` 135
s, `geometry_tests.jl` 108 s. The log names `waiting: AMR-16` (the new probe), AMR-20
and AMR-21. `bin/bitwise_compare.jl` in the same job, against `main` (6c692ba): every
`du` and state of the four cases equal to the bit, a right-hand side allocating 183200,
285696, 4362304 and 4989104 bytes, step 26's.

**2026-12-08, step 27a.** At ad25fdd (the sets as tensor components, under TreeAMR 0.3.6
beside TreeIOHDF5 0.2.6): **103770 tests, every run passing whole**, on Trillium (job
3049243 on tri0366, AMD EPYC 9655, `compute`, Julia 1.13.4), side by side on one node from
the commit's snapshot, resolved without a `Manifest.toml` (`ci/full-suite-cluster.sh`):

```
Test Summary: |   Pass   Total      Time
TreeGRRMHD.jl | 103770  103770  50m46.0s
TreeGRRMHD.jl | 103770  103770  38m24.8s
TreeGRRMHD.jl | 103770  103770  60m12.1s
```

at one thread, at four and with `--check-bounds=yes`; the job took 1h01m. The first run,
at b78435d (job 3045090), left out the 7 testsets that read DD2, `103707 passed, 7
broken`: `jobs/full-suite.toml` named the table directory on Symmetry only, and step 27's
run had been a job of its own; ad25fdd names Trillium's copy. `test/cube_brick_tests.jl`,
now the ball's refusal, took 6.1, 4.5 and 6.2 s (one thread, four, bounds checks), and
`test/tensor_components_tests.jl` 8.3, 8.1 and 8.5 s; `geometry_tests.jl` 106 s at one
thread. The log names `waiting:` AMR-14, AMR-16, AMR-20, AMR-21, EOS-3, EOS-16, GH-2,
GH-6 and GH-7, and no `landed:`.

**2026-12-08, TreeAMR's tiers.** The suite moved to the tiers and runs of TreeAMR's
`TESTING.md` (Erik's rules of 2026-12-02, after TreeAMR, TreeWave, TreeIOHDF5,
TreeMultiPatch, TreeWaveGR, TreeHydro, TreeGeneralizedHarmonic, TreeWaveOLDG and TreeBSSN).
Until then it was one process that included every file in order, `full` by default, with
tiers of its own defined by what they left out (`test/tiers.jl`, 2026-11-08: `quick`
without the `@full_tier` testsets, `threaded` without the `@serial_tier` 1D studies too,
`mpi` the MPI comparison alone), and the full suite was checked before a pull request by
`ci/full-suite.sh` on the laptop and `ci/full-suite-cluster.sh` through
`jobs/full-suite.toml` on a cluster, each posting a commit status `full-suite/<host>`; on
GitHub the old quick tier took 34 minutes of a fast runner's hour and 55 of a slow one's.
Both scripts are gone; the gate (`jobs/gate.toml`, `jobs/gate-gpu.toml`, `ci/gate.sh`,
posting the status `gate`) is the check before a merge, and `jobs/full.toml` the full run.

First every file was made to run on its own after the helper files, as a commit of its own:
what files took from each other went to `test/helpers/` (`EOS`, `IRK` and the `using`s to
`common.jl`; the mapped-patch cases to `mapped_cases.jl`; the TOV star to `tov_star.jl`,
built on first use; M0's ball to `m0_ball.jl`), and the existing helpers moved there. Each
file alone then passed at one thread in the old quick tier on the laptop — but for
`reconstruction_tests.jl`, which hung for four hours in Julia 1.13's type inference
(`append_edges!` under `typeinf`, in the testset's top-level thunk), alone and on Trillium
alike. Its 50-cell PPM study took 31 s when called directly, with or without the limiter
hidden from inference, and hung (killed at 7 minutes) when made through
`computed_once`'s `get!(f, COMPUTED_ONCE, key)` with a closure capturing the limiter;
moving the testset's body into a function did not help, and an explicit lookup did. So
`computed_once` calls its closure behind `Base.inferencebarrier`; in the one-process suite
the earlier files had inferred the study, which hid it. A read-only scan of every test file
found six more `computed_once` closures of the same shape (Balsara's runs, the magnetized
star's, M0's ball and jet, the coupled exchange), which the barrier covers, no non-`const`
globals, and no top-level `const` doing work that a tier skips.

Measured on the laptop (an Apple M3 Pro, load 6–12), each file alone in the quick tier,
three at a time: 5103 s of files, the magnetized star's run 687 s, M0's steady state 606 s,
the vertex metric's Cowling star 155 s, the two-phase recovery over every run 133 s; the
grouped local run of that tier took 749 s (groups of 510–569 s, the two spawning files 178
s). A file costs about as much in its group as alone — each case compiles its own kernels
— so the quick tier was cut by instances and by moving whole runs, in three rounds: 749 →
445 → 328 → 301 → 302 s (`Pkg.test()`, groups of 146–183 s and the spawning files 106
s, at a load of about 10; the device half on Metal 93 s besides). What it keeps and what moved is `CODE.md`, "Tests". The trial gate
(working tree, study `treegrrmhd-tiers-try1`): on Trillium (job 3055741) the MPI run passed
in 219 s, and the bounds-checked and threaded runs were killed at the 20-minute limit by
the reconstruction hang, their longest finished files m0 410 s, the device stand-in 401 s
and the magnetized star 344 s bounds-checked; on one H200 (Symmetry job 630555) the device
tests took 1070 s at `Float32` (the two-phase runs about 610 s, the fused 380 s) and did not
finish `Float64` in 20 minutes, so on a device the fused recovery and the cold DD2 star
moved to the full tier. The old `[after]` line of each gate run reported the last outcome
line in its log, which for a killed run was a group's; the suite's own last line is the
one that counts.

The gate on 7f06200 (study `treegrrmhd-gate-7f06200b95`): on a Trillium node (job 3057518)
the bounds-checked run passed in 334 s, the threaded one in 209 s and the MPI comparison in
220 s; on one H200 (Symmetry job 630789) the device tests took 1028 s at `Float32` — the
magnetized star 287 s and the hot DD2 star 316 s, against 145 s and 75 s in the trial run
beside the fused recovery — and `Float64` did not finish in 20 minutes. So on a device the
three 3D stars went to the full tier too, and the gate's GPU job runs the wave, the tube
and the rotor.

The gate on 68f0d75 (study `treegrrmhd-gate-68f0d75593`) passed and was posted as the
status `gate`: on a Trillium node (job 3058258) bounds-checked 337 s, four threads 202 s,
MPI 220 s; on one H200 (Symmetry job 630831) `Float64` 343 s and `Float32` 318 s. GitHub's
quick tier on pull request 33 (run 48214070110, AMD EPYC 9V74 runners): the plain files'
two shares 7m03 and 6m55 a job (the suite 294 and 270 s), the spawning files 6m34 (241 s);
before the tiers a pull request's cells took 34–55 minutes.

Step 29 (rung P5, the balls) on the laptop (Apple M3 Pro, Julia 1.13.5, TreeAMR 0.3.11
and TreeIOHDF5 0.2.11 as a fresh resolve gives them; the test environment's 0.3.10 and
0.2.10 for the files run alone): the local run's quick tier passed in 345 s (groups of 181,
186 and 229 s, the two spawning files 108 s; 449, 17987, 19707 and 51 passed), the new
`ball_tests.jl` 19 s of it; on Metal the device tests' quick tier passed in 444 s and their
gate tier, the ball's blast among its runs, in 360 s (78 passed). Alone, one thread:
`ball_tests.jl` 247 s in the gate tier (36 passed) and 832 s in the full tier (the dipole's
convergence at `N = 16` and the gauge pulse to `t = 12` the most of it); the MPI
comparison's gate part 265 s at three ranks of one thread (442 passed), the ball adding
54 s to its workload. The clean-checkout check found `geometry_tests.jl` still asserting
the refusal of a layout's checkpoint, which step 29 lifted; fixed, the clean checkout (64a959f) passed in 404 s, the same counts. The gate on
a20478a (study `treegrrmhd-gate-a20478a723`) passed: on Trillium (job 3103111)
bounds-checked 412 s, four threads 263 s, MPI 291 s; on one H200 (Symmetry job 636591)
`Float64` 550 s and `Float32` 518 s, against step 28's 339 s and 316 s: the ball's blast
among the device runs, within the gate's ten minutes with 50 s to spare at `Float64`. The
full tier on c9d948c (study `treegrrmhd-full-c9d948c`) passed on Symmetry at Julia 1.13,
each run on a node of `amddebugq`: bounds-checked at one thread 2849 s (job 636807; step
28's 1742 s, the ball's full tier most of the difference, 751 s inside the queue's hour),
four threads 1287 s (636808), MPI 745 s (636809); the device full tier on an H200 (job
636890) 556 of 556 in 44m22s, the ball's blast on CUDA at `Float32` and `Float64` with
both recoveries taking the host's 20 steps and resets, its densest cell the host's to
1 ulp at `Float64`. The device tests under MPI (`jobs/device-mpi.toml`, study
`treegrrmhd-devmpi-dc77151`, job 637465: two ranks of one H200 and four threads each) passed
550 of 551 in 50m09s, the one broken the cube against the brick, which is not run under
MPI; the ball's blast distributed over both devices has the single device's steps, resets,
densest cell and `∇·𝔅` to every digit the log prints. That spec named no Julia for
Symmetry, whose default is the 1.14 beta since 2026-12; it names the floor now (dc77151),
as the gate's and the device tests' have since step 28. The gate on the pull request's
head, 4edf74a (study `treegrrmhd-gate-4edf74a537`, posted as the status `gate`), passed:
on Trillium (job 3111858) bounds-checked 411 s, four threads 267 s, MPI 288 s; on one
H200 (Symmetry job 637544) `Float64` 634 s and `Float32` 598 s, the first past the gate's
ten minutes, with the code a20478a's 550 s had run. So the ball's blast moved to the
device tests' full tier on a device, as step 28 moved the cube against the brick; on the
CPU standing in it stays in the gate. The gate on 2bbc529 (study `treegrrmhd-gate-2bbc529cbc`, posted
as the status `gate`) passed: Trillium (job 3112194) bounds-checked 412 s, four threads
267 s, MPI 290 s; one H200 (Symmetry job 637608) `Float64` 370 s, `Float32` 340 s.

AMR-23's request was amended on 2026-12-13 after a review against TreeAMR's source on
`main` (0.3.11), which confirmed it small upstream (`adapt_members!`, the group's schedule
with an atlas and `regrid!`'s group element exist; `adapt_entries` takes no group). The
amendments: the bit-for-bit condition is "glues that exchange no axes", not "no kinked
glue", since across a turned glue that copies a member reads from the member the glue
carries it onto; the refusal is a kinked glue's; the criterion receives the `SetGroup` in
its slot, not the members spread; a member's `nothing` hook falls back to `boundary`, as in
AMR-22; one callback for every member or a tuple of one each, and `group => nothing`
resizes; the hooks act only in the cycle's own fills, since its `regrid!` has no transfer;
the acceptance flags alike in all three runs and tests the hooks with a negative control;
and optionally the same for a `RotationPair`.

Step 29a (AMR-23 adopted) on the laptop, with TreeAMR 0.3.12 and TreeIOHDF5 0.2.12 from
General: the local run's quick tier passed in 355 s (5626, 16751, 15764 and 51 passed; the
spawning files 5m53s), the clean checkout of a4f5ca6 in 497 s with the same counts, the
device tests on Metal (quick) in 435 s; in the gate tier `ball_tests.jl` 342 s (the
adaptive blast 94 s of it), `geometry_tests.jl` 122 s and `prerequisite_tests.jl` 8 s,
passed in 519 s (291 passed). `coupled/` resolves under `TreeAMR = "0.3.12"` beside
TreeGeneralizedHarmonic's `main`.

**2026-12-22, the quick job back in its budget.** From TreeAMR 0.4 on, GitHub's job `Quick -
plain 1 of 2` was cancelled at its 15 minutes whenever PoCL's cache was cold: on pull request
37's first attempt, on the push that merged it (run 50107971402), on pull requests 39 and
40 (runs 51097093104 and 51109810212) and on the pushes that merged them. The one run that passed (50099222479, second
attempt) took 13m21, 584 s of it `recovery_tests.jl`. Five causes:

- *One kernel.* The quick files run bounds-checked on a Symmetry node (AMD EPYC 7532, study
  `grrmhd-ci-time`, job 647159; TreeAMR 0.4.2, PoCL 7.2.3+10), the cache empty and then
  warm: `recovery_tests.jl` 1209 s and 49 s, no other file more than 37 s apart. Of the 1209 s,
  1180 s are PoCL compiling the kernel of "A table in g/cm³ runs the recovery inside a kernel
  through the adapter", which held the hydrodynamic and the ideal recovery around the
  synthetic table. Alone, the two take 240 s and 248 s; around an ideal gas 4.1 s and 4.3 s,
  and 5.1 s in one kernel. The file's weight, 4 s, was from before PoCL (2026-12-08).
- *A cancelled job never caches the kernel it was compiling*, so the next one began it
  again. That is the 584 s of the second attempt, whose other kernels were restored.
- *`main` had no quick caches.* The scheduled run saved a Julia cache of 0.4 GB for each of
  its cells, 8.7 GB of the repository's 10 GB on 2026-12-22, and GitHub dropped the quick
  jobs' caches, the packages' too: a new pull request also precompiled for 173–210 s.
- *A cache keyed by the commit.* The scheduled runs of 2026-12-18 and 2026-12-21 were of one
  commit; between them PoCL went from 7.2.3+9 to +10 and GPUCompiler from 2.31 to 2.32, the
  kernels were compiled again (`recovery_tests.jl` 596–1141 s), and the new cache could not
  be saved under the old one's key. On macOS, where no cache had stood in the way, the file
  went from 1303 s to 62 s the next day.
- *Two kinds of runner.* The push that merged pull request 39 (run 51131877797) saved kernels
  compiled on a Xeon 6975P-C and an EPYC 9V45, with AVX-512. The push after it (run
  51143241321) restored them on an EPYC 7763, which has none, and compiled every one again:
  the caches it saved were twice the size (16.6 MB after 8.7, and 10.8 after 5.6), the second
  share took 454 s and the first was cancelled.

What changed: the table's recovery went to the gate tier, as two kernels (the second reads
its warm start from the first's result, so the numbers are the ones of the single kernel);
in the quick tier the adapter's claim is one evaluation of the table in a kernel against the
host's (3.0·10⁻¹⁴ of a value on both machines, asserted at 10⁻¹²), and the recovery around a
table is `units_tests.jl`'s on the host. No assertion was loosened. The quick weights are the
bounds-checked times of that run, by which the six groups weigh 294–301 s; by the old ones
they took 243–354 s. In `CI.yml` one Julia cache serves every cell with the same options,
the kernel cache's key names the run, and PoCL compiles for one variant of CPU.

Measured after it on the same node (study `grrmhd-ci-time2`, three processes a share):

| | before, cold | before, warm | after, cold | after, warm |
|---|---|---|---|---|
| `--plain --shard=1/2` | 1475 s | 363 s | 389 s | 325 s |
| `--plain --shard=2/2` | 390 s | 345 s | 405 s | 339 s |
| `recovery_tests.jl`, quick | 1209 s | 49 s | 27 s | 20 s |
| `recovery_tests.jl`, gate | | | 497 s | 56 s |

A cache across CPUs and groupings (job 647347, an EPYC 8534P with AVX-512, on caches made
by the EPYC 7532, which has AVX2 only): with `POCL_KERNELLIB_NAME=avx2` both shares found
all of their kernels (1890 in the cache, none added), and so did `recovery_tests.jl` and
`scheme_tests.jl` on an Intel Xeon 4214R; without it `recovery_tests.jl` compiled its four
again. `POCL_LLVM_CPU_NAME`, tried first, changed nothing on x86-64, though it does on
macOS. On caches made under the old weights, whose groups were others, the two shares added
5 and 3 kernels, so new weights do not empty a cache. Not done, since a cold job fits its
timeout: a quick job could therefore also restore the scheduled cells' kernels, should
`main`'s own go missing.

On `main` as of 79f62a2, with pull requests 39 and 40 in it (study `grrmhd-ci-budget`, same
node type, jobs 647414 and 647427): the shares 440 and 402 s cold, 347 and 340 s warm.
Step 30's testset took `adm_matter_tests.jl` from 50 to 84 s cold and from 34 to 51 s warm,
which is its weight now. The gate tier passed bounds-checked in 930 s with only this
change's kernels missing from the cache (job 647417; `recovery_tests.jl` 498 s) and in 922 s
with none missing (job 647429; `recovery_tests.jl` 51 s, and `ball_tests.jl` 913 s, over the
gate's ten minutes on this node); the gate weights are the second run's.

The laptop's local run passed on 97fd6a1 in 423 s (groups of 204, 242 and 269 s, the spawning
files 149 s) and on 79f62a2 in 558 s (249, 269 and 388 s, and 164 s), each beside other
sessions' work, against 389 s on 2026-12-17: over its five minutes. The device half on
Metal was not run.

The first share's groups 1 and 2 took 322 and 414 s cold there, 318 and 396 s on GitHub's
EPYC 9V74 (run 51097093104) and 405 and 495 s on its Xeon 8370C (run 51109810212), from
which a cold job was estimated at 11 minutes, 13 on the slowest runner.

The first runs on GitHub, pull request 41 and the push that merged it (edbe070), found every
cache empty, since the keys had changed, and passed:

| Run | plain 1 of 2 | plain 2 of 2 | subprocesses |
|---|---|---|---|
| 51162316181 | 8m00, suite 290 s (EPYC 9V45) | 12m35, 491 s (EPYC 7763) | 6m42, 208 s (EPYC 9V45) |
| 51191505872 | 10m11, 379 s (Xeon 8573C) | 9m22, 355 s (Xeon 8573C) | 8m34, 269 s (Xeon 8573C) |

150–219 s of each job went into precompiling 103 packages. The first run to find both caches
on `main` was pull request 42's after `main` was merged into it (c96fd85, run 51195173005):
6m18 and 6m39 for the shares (the suite 332 and 350 s, both on an EPYC 9V74) and 4m03 for the
spawning files (200 s, a Xeon 6975P-C), on caches a Xeon 8573C had saved. Before that merge,
on the old workflow, it had restored `main`'s Julia cache and precompiled for
138–209 s all the same (run 51180862537): LLVM.jl had gone from 10.12 to 10.13, and with it
GPUCompiler, KernelAbstractions, TreeAMR and what loads them, 19 packages, were built again.
The gate on e8e67d1 passed and was posted as the status `gate`: on a Trillium node (job
3186771) bounds-checked 476 s, four threads 262 s, MPI 315 s; on one H200 (Symmetry job
647647) `Float64` 444 s and `Float32` 431 s.

**2026-12-24, the quick tier's host code at `-O0`.** The laptop's quick tier had been over its
five minutes in every run since pull request 41 (559, 492, 458, 462, 494 s), and GitHub's jobs
over their ten in several: on a04acec, the merge of pull request 44, with both caches restored
(run 51670705171), 12m20 on a Xeon 8370C, 9m00 on an EPYC 9V45 and 7m40 for the spawning files
on an EPYC 9V74 (the suite 469, 350 and 225 s; 150–221 s of each job precompiled 24 packages
after a TreeAMR release). Erik asked for a trim, tests moved to the gate as `TESTING.md` says.
None had to move.

*Where the time went.* The laptop's run on a04acec took 481 s: groups of 293, 331 and 331 s,
149 s for the spawning files. The heavy testsets' bodies, run a second time in the same
process, took 0 to 17 s of 20 to 60. Five short runs of `evolve!` in one process (three 1D cases,
one of them twice, and the 2D rotor) took 72.5 s at Julia's default level, 50.6 s at `-O1` and
24.6 s at `-O0`: most of the compilation was LLVM's optimization of host code. The kernels do not
depend on the level: a run at `-O0` after one at `-O2` added none to PoCL's cache (107 before and
after). Putting `evolve!`'s unused branches behind inference barriers changed nothing (28.4 and
27.8 s for the first run).

*What changed.* `test/runtests.jl` starts the quick suite again under `-O0`, and the quick
weights are this configuration's. No test moved, and no assertion changed; every one passes at
`-O0`, the allocation-free claims among them. The new groups showed one file whose time hung on
what ran before it: `resistive_tests.jl`'s current sheet took 123 s first in its process and
19 s after another 1D file, 41 s of the laptop's 60 being Julia inferring `evolve!` through a
comprehension's closure (`computed_once`'s fault). It is behind an inference barrier now: 28 s
alone on the laptop, from 59.

| | a04acec | `-O0` | and new weights | and the sheet's barrier |
|---|---|---|---|---|
| laptop, `Pkg.test()` | 481 s | 234 s | 240, 238 s | 233 s |
| `--plain --shard=1/2`, bounds-checked, warm | 446 s | 213 s | 294 s | 183 s |
| `--plain --shard=2/2` | 439 s | 248 s | 192 s | 149 s |
| `--subprocesses` | 309 s | 194 s | 197 s | 163 s |
| the three with PoCL's cache cold | 523, 524, 322 s | 268, 341, 208 s | 310, 237, 211 s | 209, 185, 172 s |

The shares ran on a Symmetry node each, an EPYC 7532 for the first three columns and an EPYC
7543 for the last, a fifth faster (studies `grrmhd-quick-trim-base`, `grrmhd-quick-o0`,
`grrmhd-quick-o0w` and `grrmhd-quick-last`). `resistive_tests.jl`'s gate tier passed there,
bounds-checked, in 135 s.

On GitHub, pull request 46 and the push that merged it (41fbbfe), both on caches restored from
`main`, kernels compiled before `-O0` among them:

| Run | plain 1 of 2 | plain 2 of 2 | subprocesses |
|---|---|---|---|
| 51817690578 | 3m54, suite 187 s (EPYC 9V45) | 3m55, 189 s (EPYC 9V74) | 3m25, 152 s (EPYC 9V74) |
| 51826710424 | 3m58, 192 s (Xeon 6975P-C) | 3m43, 175 s (Xeon 6973P-C) | 3m55, 185 s (EPYC 7763) |

No run has had its caches empty or a Xeon 8370C yet. The gate on 7830b03 passed and was posted as
the status `gate`: on a Trillium node (job 3216062) bounds-checked 514 s, four threads 311 s, MPI
372 s; on one H200 (Symmetry job 652154) `Float64` 386 s and `Float32` 374 s. The device tests on
Metal passed in 103 s, against 80 s on 2026-12-17 (TreeAMR 0.4.1).

*Tried and not kept.* Before the level was found, eight testsets had cheaper instances in the
quick tier and their dearer ones in the gate (the cube against the brick in 2D on the five-patch
disk, a 1D adaptive restart, the neutrinos' conservation across kinked glues left to the gate,
and others); the files of one dimension ran in one process, since a process's first run in a
dimension compiles most of what the later ones need; the gate's cases stood behind inference
barriers in the MPI, thread and device files; and the quick thread comparison ran its two
processes side by side. Together they took the laptop from 481 to about 350 s at Julia's default
level, still over. At `-O0` they are worth some 35 s in all, for a quick tier that claims less
or a runner with more in it.

**2026-12-25, step 32: the review's tree.** c1f8d47 with the step's edits, not yet a commit, TreeAMR
0.4.3, Julia 1.13. On a Trillium node (study `s32-full`, job 3216839) the full tier passed
bounds-checked at one thread in 2379 s, on four threads in 890 s, and the MPI comparison in 364 s.
On the laptop the clean checkout's quick tier passed in 279 s and the device tests on Metal at
`Float32` in 119 s. The step's tests cost the quick tier about 5 s. The steady state from a centre off
the origin was the dear one, 944 s at one thread on the laptop (the bounds-checked run waited for its file,
2373 s), so its finer run on the brick was
dropped after those runs, and GH-7 left the list of items still waiting; the two were run again on
the laptop and passed. The gate and the device tests on an H200 have not run on this tree.

**2026-12-26, step 32 as merged.** 434387f, pull request 49's head, with pull request 48 merged
into it; `main`'s 01c2595 has the same files. Trillium was not available, so everything ran on
Symmetry, on nodes of 64 cores where the gate's ten minutes are meant for 192:

| Run | Job | Time |
|---|---|---|
| gate, CPU | 653148, 653149, 653167 | bounds-checked 795 s, four threads 599 s, MPI 1094 s |
| gate, one H200 | 653170 | `Float64` 389 s, `Float32` 372 s |
| full tier | 653185, 653186 | four threads 1741 s, MPI 1096 s |
| full tier, bounds-checked at one thread | 653184 | stopped by `amddebugq`'s hour, 34 of 36 groups passed |
| device tests, full tier, one H200 | 653180, 653197 | `Float64` 2514 s, `Float32` 2215 s |
| clean checkout, quick tier | the laptop | 321 s, over the tier's five minutes |

The two groups the hour stopped, `neutrino_ball_tests.jl` and `device_tests.jl`, ran again
bounds-checked with a node to themselves (job 653213). The device tests passed at one thread in
3078 s and on four in 3017 s, 32 and 35 minutes of it in the hot DD2 star on the ball. The neutrinos
on the ball passed on four threads in 1644 s; at one thread the hour ended in the file's last testset, M0
from a centre off the origin, with no failure before it. So `jobs/full.toml` asks for two hours on
Symmetry now, on `amdq`, where the bounds-checked run passed on 01c2595 in 4511 s (job 653252), 4501 s
of it `neutrino_ball_tests.jl`. The coupled suite on 01c2595 (Symmetry job 653237), its first run since
pull request 48, passed all three ways, 186 tests each: one thread 36m22, four threads 28m24,
bounds-checked 44m33.
