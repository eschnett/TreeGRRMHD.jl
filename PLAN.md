# TreeGRRMHD implementation plan: every patch

For the sessions that implement the multi-patch domains, one step at a time.
The **design** is `CODE.md`, "Multi-patch domains" and "Multi-patch: every
patch": read both first, in full; they are authoritative. This file is only
the work breakdown: what each step changes and must not change, what it must
measure and record, and what it waits for upstream. `CLAUDE.md` has the
mechanics. When rung P7 is marked *(Done.)* in `CODE.md`, this file's steps
move to `HISTORY.md`, "The steps of the plan", and the file is deleted, as
the neutrinos' plan was in step 22.

The steps continue the earlier plans' numbering (steps 0–22 are in
`HISTORY.md`, "The steps of the plan") and follow the rungs of `CODE.md`'s
"Every patch: the ladder", P0 to P7. Each ends in a green suite and a
`CODE.md` update, and each is a brief that one agent with a fresh context
can carry.

**Contents**

- [Ground rules, every step](#ground-rules-every-step)
- [Running a step as an agent](#running-a-step-as-an-agent)
- [Upstream requirements](#upstream-requirements)
- [Step 23 — The geometry provider changes nothing (P0)](#step-23--the-geometry-provider-changes-nothing-p0)
- [Step 24 — The mapped cells (P1a)](#step-24--the-mapped-cells-p1a)
- [Step 25 — The mapped fields (P1b)](#step-25--the-mapped-fields-p1b)
- [Step 26 — The annulus (P2)](#step-26--the-annulus-p2)
- [Step 27 — The cube is the brick (P3)](#step-27--the-cube-is-the-brick-p3)
- [Step 27a — The sets as tensor components](#step-27a--the-sets-as-tensor-components)
- [Step 28 — A kinked glue in 2D (P4)](#step-28--a-kinked-glue-in-2d-p4)
- [Step 29 — The balls (P5)](#step-29--the-balls-p5)
- [Step 29a — An adaptive run on a ball (AMR-23)](#step-29a--an-adaptive-run-on-a-ball-amr-23)
- [Step 30 — The coupled star on a ball (P6)](#step-30--the-coupled-star-on-a-ball-p6)
- [Step 31 — The tabulated star with neutrinos on a ball (P7)](#step-31--the-tabulated-star-with-neutrinos-on-a-ball-p7)
- [Step 32 — Review pass](#step-32--review-pass)

## Ground rules, every step

- Read `CLAUDE.md`, then this file's ground rules and the step, then
  `CODE.md`'s "Sharp edges", "Multi-patch domains" and "Multi-patch: every
  patch", then the other `CODE.md` sections the step names.
- **Work on a branch** `claude/step-N-<slug>`, from the previous step's tip
  until that step is merged into `main`, then from `main`. Commit in
  TreeAMR's style: implement, then measure, then record, with the measured
  numbers in the commit body. **Do not merge and do not push**; report the
  branch and its commits.
- **Never edit a sibling checkout.** If an upstream item has not landed, do
  everything that does not depend on it and report the step as blocked on
  its ID. A need that is not listed goes in `CODE.md`'s "Requests still
  waiting", in its format, and in the report. No workaround that the
  request does not list.
- **`layout = nothing` is today's, bit for bit.** Every step keeps the brick
  the default and asserts that the existing suite's results do not change;
  a step that cannot keep this stops and reports.
- Generic in `T`, `D` (2 and 3; 1 where the brick is) and the backend from
  the first line; the geometry provider and every layout `isbits`; no float
  literals where `T` is in play; a kernel's arguments under 32 KiB.
- **Tests are small** (`CLAUDE.md`, "Conventions", "Tests"); each new
  testset goes in a tier, and a run several testsets read is made by
  `computed_once`. Layouts that exist only for tests live in
  `test/helpers/`, written against TreeAMR's atlas interface.
- **Tests run on Symmetry**, the AMD nodes (Trillium when they are down);
  the laptop runs smoke tests only. Before and after each step, the full
  suite three ways at the floor, and the clean-checkout check (`CLAUDE.md`,
  "Commands").
- **Spec-first.** Where the step shows `CODE.md` wrong or incomplete, fix
  it to describe the current state and record in `HISTORY.md` what changed,
  when and why. Decide each **(open)** the step owns. Never loosen an
  assertion to get green; report the failure.
- One step at a time; the next starts from a green suite.

## Running a step as an agent

One implementation agent per step, at most one at a time. The agent does not
ask questions mid-step: where it would have asked, it decides, marks the
decision **(proposed)** in `CODE.md`, records in `HISTORY.md` that step N
proposed it, and lists it in the report. The reviewer reads the diff and
the `CODE.md` diff, walks the acceptance list against the report and the
suite's logs, and sends a failed item back to the same agent.

**The brief** (replace `N`):

    You are implementing step N of PLAN.md in the Julia package at <path>.
    Read CLAUDE.md, then PLAN.md's "Ground rules", "Upstream requirements"
    and step N, then CODE.md's "Sharp edges", "Multi-patch domains",
    "Multi-patch: every patch" and the sections step N names. Work on the
    branch claude/step-N-<slug>; commit in TreeAMR's style with measured
    numbers in the commit body; do not merge, push, or touch TODO.md or any
    sibling checkout. Run the suites on Symmetry (load the symmetry-hpc
    skill; rsync the tree without .git and Manifest*.toml to
    /home/eschnetter/claude/<name>, one sbatch job on the AMD nodes, logs
    under /mnt/beegfs/eschnetter/claude/; stop and report if ssh symmetry
    fails). Do all of step N; if part of it is blocked, finish everything
    else and say exactly what is blocked, by which ID. Never loosen an
    assertion to get green. When you would ask a question, decide, mark it
    "(proposed)" in CODE.md, record in HISTORY.md that step N proposed it,
    and list it in the report. End with the report PLAN.md specifies.

**The report**, in this order: the branch and its commits, one line each;
the acceptance list, each item *done*, *measured* (with the number) or
*blocked* (with the ID); the suite's summary lines at one and four threads
and with bounds checks, verbatim; every `CODE.md` change, quoted, with its
`HISTORY.md` entry; the decisions taken, each (proposed); anything the next
step should know.

## Upstream requirements

Stated in full in `CODE.md`, "Requests still waiting":

| ID | what | needed by | state |
|---|---|---|---|
| — | TreeMultiPatch in General (its plan's M3) | nothing | landed (0.1.5, the first on TreeAMR 0.4, is the bound; `[sources]` dropped) |
| — | TreeAMR 0.3.6: a set's variables as tensor components (its M24) | step 27a | landed (registered 2026-12-06; TreeIOHDF5 0.2.5 the first to admit it) |
| AMR-16 | chart components across a group of sets and glues, on M24 | step 28 on, and P3's ball since TreeAMR 0.3.5 | landed, TreeAMR 0.3.9 (its M25, registered 2026-12-11; TreeIOHDF5 0.2.9 the first to save a chart set) |
| AMR-22 | a group's members' hooks in `regrid!` (found in step 28) | step 29 (P5), a ball refined | landed, TreeAMR 0.3.10 (registered 2026-12-12; TreeIOHDF5 0.2.10 the first to admit it); `regrid_pairs` hands `A`'s group |
| AMR-23 | a group of sets in the several-set initial adaptation (found in step 29) | step 29a, an adaptive `evolve!` on a layout | landed, TreeAMR 0.3.12 (TreeIOHDF5 0.2.12 the first to admit it); `adapt_case_layout!` hands `A`'s group |
| MP-1 | a kinked layout in 2D, `FivePatchDisk` | step 28 | wanted; workaround: the disk in `test/helpers/`, marked MP-1 |
| AMR-18 | bounded interpolation across a glue | step 28 measures without it | wanted |
| GH-11 | the coupling on a ball (with GH-7, the regrid verbs and a segment's norms) | step 30 | landed, TreeGH 0.1.4 (0f5abe8, tagged 2026-12-18, not registered; `[sources]` at `main`); `coupled/gh7.jl` goes when the script calls the verbs |
| AMR-17, AMR-19 | covector ghosts; a face kind per set | — | later |
| AMR-20 | a patch corner beyond three glued faces, filled or refused | step 23's test (found there) | wanted; workaround: the test leaves the corners out, marked AMR-20 |
| AMR-24 | a CPU launch in a workgroup the kernel can run (found moving to TreeAMR 0.4) | the tabulated star on the CPU | landed, TreeAMR 0.4.1 (registered 2026-12-17); the workaround came out |
| AMR-21 | the relative hook handed the ghost's patch | step 26 on, a case whose potential depends on `t` (found in step 24) | wanted; step 26 runs static potentials only, the annulus's field waves wait |

Steps 23–27 waited for nothing. What TreeAMR 0.3.3 builds was checked on
2026-12-02 (`HISTORY.md`, "Multi-patch domains"): every set of this package
on `PolarAnnulus` under `glue = :copy`, and on `SevenPatchBall` under
`glue = :interpolate` (`:copy` is refused at the patch corners), where the
staggered sets' numbers at a glue that exchanges two axes are wrong until
AMR-16. TreeAMR 0.3.5 to 0.3.8 refused those staggered sets on the ball
(checked on 2026-12-07 under 0.3.6: `cb_problems()` was refused at the first
edge set), so step 27's claims held under 0.3.3 and 0.3.4 and waited for
AMR-16; step 27a waited for nothing. AMR-16 landed in TreeAMR 0.3.9, and step
28 made step 27's claims again under it.

## Step 23 — The geometry provider changes nothing (P0)

`CODE.md`: "On a forest of patches", "The mapped patch", "Metric
providers", "Precision and devices". Waits: none.

Changes:
- **`Project.toml`, `test/Project.toml`:** TreeMultiPatch in `[deps]`, by
  URL in `[sources]` (`https://github.com/eschnett/TreeMultiPatch.jl`,
  `rev = "main"`), `[compat]` `"0.1.2"`; the comment above `[sources]` says
  why.
- **`src/geometry.jl`** (new): `GeometryProvider`; `Cartesian()`;
  `Mapped(layout, s₀)`, `isbits`; `geometry_on(backend, g)`; the queries a
  kernel asks at a point of a block — position, chord `ℓ_a`, vector area
  `𝐒_a`, volume `V`, `J`, `K`, `𝒥`, `s_p` — of which this step implements
  `Cartesian`'s, the folded constants, and on an affine patch the same
  through `affine_map`. The branch is per block, on the block's patch,
  inside one launch: a per-block `patches` vector uploaded beside `outer`,
  and `affine_patch` decides.
- **The `layout` keyword** on `mhd_fields`, both `MHDProblem` forms,
  `MHDCase`, `rebuild` and `VertexMetricSet`; `layout = nothing` is
  `Cartesian()` and today's code path, selected by type. On an affine
  patch the per-block `origins` and `spacings` are physical, `o + s·lo`
  with the block's integer corner kept and `s·h`.
- **Every kernel that reads `origins` or `spacings`** takes the provider:
  the face fluxes, the matter's right-hand side, the curl, the
  electromotive force, the potentials' and the gauge's right-hand sides,
  the charge, the light speed, the wall rates, the interior, the initial
  cell averages and potentials, `VertexMetric`'s gradient, the neutrinos'
  kernels. On `Cartesian` the arithmetic is today's, operation for
  operation.

Accept:
- The suite green, no assertion changed.
- **Bit for bit against `main`**: `du` after one `rhs!`, and the state after
  a few steps, for one case of each kind — the 1D shock tube, the 2D rotor,
  the 3D Cowling star with the vertex metric, the star with neutrinos —
  equal to the bit; how it was compared and the cases in the commit body.
- A brick under a one-patch affine atlas of the test's own
  (`test/helpers/`, `s` a power of two) has the brick's `du` bit for bit,
  in 2D and 3D, at one and four threads.
- The kernels allocate nothing; a kernel's arguments under 32 KiB.

## Step 24 — The mapped cells (P1a)

`CODE.md`: "The mapped patch", "The scheme on a mapped patch" (the cells,
the sources, the time step, positions), "Conservation at coarse-fine
faces". Waits: none.

Changes:
- **`Mapped`'s queries**, from the vertices' positions `chart_map(layout,
  ξ_v, p)` with `ζ = s₀ ξ`: the chord, the vector area as half the cross
  product of the face's diagonals (in the patch's orientation), the
  trilinear cell's volume; `J`, `K`, `𝒥` from `chart_jacobian`. Computed
  where a kernel needs them, stored nowhere.
- **The fluxes**: `physical_flux` and `light_cone` take the covector `n_a`
  (the `Val(d)` methods kept for `Cartesian`, so that P0 holds); the
  Riemann speeds over `V`, its dissipation on `V U`; `F_d` per logical
  area; `du` divided by `V`.
- **The sources**: `VertexMetric`'s gradient along the logical axes
  contracted with `K` at the cell; an analytic provider unchanged.
- **The time step**: the light cone along each logical axis.
- **Positions** through `chart_map` in the hooks, a case's `fields`, the
  interior and the neutrinos' centre; `U` initially by quadrature over the
  mapped cell.
- **The totals** `Σ V hᴰ U`: `conserved_totals`, `conserved_scales`,
  `l1_errors`, `ohm_tally`'s volume terms, the neutrino totals.
- **`test/helpers/`**: `WavyBox`, one patch, `isbits`, a smooth periodic
  displacement of the brick (the brick's forest, periodic as the wave
  tests' are).

Accept, with `B = 0`:
- A uniform flow stays uniform to rounding, in 2D and 3D; the negative
  control, the same with `patch_frame`'s areas and volumes at the centres,
  does not (its drift as a number).
- Sound and entropy waves converge at the brick's order against the
  brick's solution, in 2D and 3D, rates as numbers with tolerances.
- The totals to rounding.

## Step 25 — The mapped fields (P1b)

`CODE.md`: "The scheme on a mapped patch" (`𝔅`, the face-normal field, the
electromotive force, the gauge, the charge, positions, the background
`𝔅̄`), "Where the fields live". Waits: none.

Changes:
- The cell's field `B^i = J^i_a 𝔅̄^a / (𝒥 √γ)`; the face state's field
  moved along `J^i_a` until `𝐒_a,i B^i √γ` is the face's `𝔅^a`.
- `uct_hll_emf` in logical components: `E_d = ℓ_d^i γ_ij E^j`, `β^a =
  K^a_i β^i` at the edge, the light cones along the transverse logical
  axes.
- `ψ = αΦ − β^a A_a` at a vertex with `β^a = K^a_i β^i`; the `Φ̃` equation
  with `|𝒥|` at the edges and the vertex and `γ^{ab} = K^a_i K^b_j γ^{ij}`.
- The charge with each neighbour's own `n_a`.
- The initial `A_d`: the case's Cartesian `A` at the edge's midpoint
  contracted with the chord. The background `𝔅̄` adds `𝐒_a,i 𝔅̄^i` to a
  face.

Accept:
- A uniform state with a uniform field stays to rounding (and the negative
  control does not); `∇·𝔅` to rounding.
- The electromagnetic and Alfvén waves and the resistive tube converge at
  the brick's orders against the brick's solutions, in 2D and 3D.
- The totals to rounding. P1 marked *(Done.)* in `CODE.md`.

## Step 26 — The annulus (P2)

`CODE.md`: "Across a glue" (the smooth glue), "The outer boundary",
"Boundaries". Waits: none.

Changes:
- **`outer_faces` on a forest of patches** — a face is outer where it is not
  glued — and `kinked_faces` beside it (none on the annulus), replacing
  the brick-only `outer_faces` in `src/evolution.jl`; both uploaded as
  today. (Step 23 wrote the first, `outer_faces(fs, ::Mapped)` through
  `neighbor_keys`, and lifts nothing yet: `check_geometry` refuses an outer
  face on a layout, which this step lifts.) If this needs TreeAMR internals, say so and propose the query as
  a request in `CODE.md`'s format.
- Every set on `PolarAnnulus` with `glue = :copy`, `s₀ = 1`; the flux and
  electromotive-force sets unified across the glue as at a block face.
- The wall and the outer hook on a curved face, positions through the
  atlas.

Accept:
- A wave around the ring converges at the brick's order.
- The rotor off-centre runs, with a wall inside and the hook outside.
- The totals and the flux through every glued face to rounding; `∇·𝔅` to
  rounding; `isunified` holds for every state.

## Step 27 — The cube is the brick (P3)

`CODE.md`: "On a forest of patches" (the cube's coordinates), "Every patch:
the ladder", "Distributed tests". Waits: none.

Changes:
- Every set on `SevenPatchBall` under `glue = :interpolate`, with
  `affine_map(layout, 1)` giving the cube's physical origins and spacings
  and `s₀ = 2Lc/n`. The staggered sets' numbers at a glue that exchanges
  two axes are wrong until AMR-16; the test says so, marked AMR-16, and
  claims nothing at a glue. (Since TreeAMR 0.3.5 refuses those sets on the
  ball, step 27a asserts the refusal and step 28 makes the claims again.)

Accept:
- With an analytic metric, every block of the cube whose stencils reach no
  glue has the `du` of the brick `[−Lc, Lc]³` of `n³` roots with the same
  leaves, bit for bit (`Lc` and `n` powers of two), at one and four
  threads and on the device (the CPU stands in in the suite;
  `jobs/device-tests.toml` on an H200).

## Step 27a — The sets as tensor components

`CODE.md`: "Every patch: symmetric balls" (the declarations), "Points and
mesh elements", "Every patch: the ladder" (P3), the compat paragraph under
"Upstream prerequisites". Waits: none (TreeAMR 0.3.6).

Changes:
- `[compat]` `TreeAMR = "0.3.6"`, in the package and in `coupled/`; the
  compat paragraph says why (M24) and which TreeIOHDF5 admits it.
- Every Cartesian set declares its variables by `components`, in the
  Cartesian basis: `U`, `W`, `Φ̃`, `Mv`, `Nν`, `Nτ`, and every other set a
  schedule is built for (`D`, `τ`, the densities and `Φ̃` scalars; `S_i`,
  `𝔈^i`, `uⁱ`, `β^i` vectors; `γ_ij`, `K_ij` symmetric). The staggered
  sets declare nothing until AMR-16, whose chart basis they need: a
  Cartesian declaration of `A_d` would be false on a patch whose chart
  axes are not the Cartesian ones.
- The ball under TreeAMR 0.3.5 and later: `cube_brick_tests.jl` and the
  device test assert that `cb_problems()` is refused (an `ArgumentError`
  naming an edge set across a glue that exchanges its axes), marked AMR-16,
  in place of the claims, which step 28 makes again **(proposed)**, Erik's
  to confirm.
- The `quick` tier fits GitHub's 60 minutes at one thread with room: it
  ran 59m32s on step 26's pull request and was cut off on step 27's. The
  annulus's and the ball's slower testsets go to `@full_tier` or
  `@serial_tier` as `CLAUDE.md`'s rule places them.

Accept:
- `bin/bitwise_compare.jl` holds every case to `main` (6c692ba) bit for
  bit: the declarations change no number on a forest without mirrors or
  turns, which is every forest of this package today.
- Each set's derived action is what a keyword declaration would give,
  checked by building the set both ways in one test.
- The suite green at one and four threads, with bounds checks, and from a
  clean checkout, under TreeAMR 0.3.6; the `quick` tier at one thread under
  45 minutes on GitHub.

## Step 28 — A kinked glue in 2D (P4)

`CODE.md`: "Across a glue", "Conservation across a glue", "Known risks"
(the gauge at a patch corner). Waits: **AMR-16**; MP-1, or its workaround.

Changes: the staggered sets (`A_d`, `EMF_d`, `F_d`, `Fν_d`) declared as
chart components and filled and unified as AMR-16's groups; `W`'s six slots
and the pass after its fill that writes `B_d` and `A_d` beyond a kinked glue
and floors `W` there; `kinked_faces` filled. First, P3 again: the ball
builds, and step 27's claims, on the CPU and on a device, are made as step
27 made them, in place of step 27a's assertion of the refusal.

Accept: rung P3's claims again, under AMR-16; rung P4 as `CODE.md` states
it, and its three measurements recorded: the order through a kinked glue in
L1 and L∞, the mean of two Riemann fluxes against the lowest patch's, and
the gauge pulse through a corner.

*State (2026-12-11, branch `claude/step-28-kinked-glue`):* built. P3's
claims made again under TreeAMR 0.3.9; P4 on the five-patch disk
(`test/helpers/five_patch_disk.jl`, MP-1's workaround) measured as `CODE.md`'s
ladder records: the order, the budget, the gauge pulse, the charge, the rotor
and the explosion, and the vortex about a corner, once its entropy was kept
inside the gas's box. The mean of the two fluxes is the only rule TreeAMR's
stage A has, so the lowest patch's was not measured against it. AMR-22 landed
in TreeAMR 0.3.10 (2026-12-12): `regrid_pairs` hands `A`'s group with its
members' hooks, bit for bit the members' regrid on the brick, so step 29 finds
the regrid it needs. The local
run, Metal's device tests and the clean-checkout check pass; the gate passed
on 5ba5f85 (Trillium: bounds 391 s, threads 253 s, MPI 237 s; an H200: `Float64`
625 s, `Float32` 607 s, over their ten minutes, so the ball's device testset
moved to the full tier, after which the GPU half passed on 49be245 in 409 s and
380 s); with the vortex, the gate passed on eb07816 (bounds 340 s, threads 222 s,
MPI 236 s; `Float64` 339 s, `Float32` 316 s). The full tier passed on 2e6234b on
Symmetry at Julia 1.13, each run on a node of `amddebugq` (bounds-checked 1742 s, four
threads 1299 s, MPI 620 s), and the device full tier on an H200 (476 of 476, 46m27s).

## Step 29 — The balls (P5)

`CODE.md`: "Every patch: ranks, devices and checkpoints", "Refinement on a
ball". Waits: AMR-16.

Accept: rung P5 as `CODE.md` states it, over one, two and three ranks, from
a checkpoint, and on a device against the host. Stored against recomputed
geometry measured, which decides that **(open)**.

*State (2026-12-12, branch `claude/step-29-balls`):* built and measured on the laptop;
`CODE.md`'s ladder has the numbers, `HISTORY.md` ("Multi-patch domains") the record.
`evolve!` takes a static mesh, checkpoints and restarts on a layout; an adaptive run
there waited for AMR-23 (found here: TreeAMR's several-set initial adaptation took no
group), which step 29a adopts; a static mesh and a script's regrid refine a ball's cube.
The blast, the Cowling star and the magnetized star on the seven-patch ball are the
brick's where they should be; the magnetized star found the potentials' hook at a curved
outer face writing the Cartesian `A_d` (fixed, guarded on the annulus), and the device run
found the light speed's kernel refused by Metal (fixed). The ball runs over one, two and
three ranks and from a checkpoint bit for bit, and on Metal as on the host. The geometry
stays recomputed **(proposed)**: about 8% of a ball's step. The gate passed on a20478a
(Trillium: bounds 412 s, threads 263 s, MPI 291 s; an H200: `Float64` 550 s, `Float32`
518 s), and the full tier on c9d948c on Symmetry (bounds-checked 2849 s, of the
`amddebugq` hour; four threads 1287 s; MPI 745 s; the device full tier on an H200, 556 of
556 in 44m22s; under MPI on two H200s, 550 of 551 in 50m09s, the one broken the cube
against the brick, not run under MPI).

## Step 29a — An adaptive run on a ball (AMR-23)

`CODE.md`: "Refinement on a ball", "On a forest of patches". Waits: **AMR-23**.

Changes: `[compat]` `TreeAMR = "0.3.12"`, `TreeIOHDF5 = "0.2.12"` (the first to admit it),
and `TreeAMR = "0.3.12"` in `coupled/`; `adapt_case!` on a layout hands `A`'s chart group
with its members' hooks and initial data at the mapped positions; `evolve!` lifts its
refusal of `maxlevel > 0` on a layout; the probe retired, the request into `HISTORY.md`.

Accept: an adaptive run under a one-patch affine atlas the brick's bit for bit; an adaptive
blast on a ball whose cube refines and no shell does, every state unified; the suite green
as every step's, from a clean checkout once both releases are registered.

*State (2026-12-14, branch `claude/step-29a-amr-23`):* built and measured; with TreeAMR
0.3.12 and TreeIOHDF5 0.2.12 from General the local run (355 s), the device tests on
Metal and the clean-checkout check (497 s) pass, and the gate tier of the three files it
changes (519 s). Not run: the cluster gate and full tier.

## Step 30 — The coupled star on a ball (P6)

`CODE.md`: "The coupled script on a ball", "The metric and the matter on
every patch", "The coupling contract". GH-11 landed in TreeGH 0.1.4; the
script calls its verbs and GH-7's, and `coupled/gh7.jl` goes.

Accept: rung P6 as `CODE.md` states it, in `coupled/`.

## Step 31 — The tabulated star with neutrinos on a ball (P7)

`CODE.md`: "The outer boundary" (the neutrinos), "Neutrinos". GH-11 landed
(TreeGH 0.1.4).

Accept: rung P7 as `CODE.md` states it, distributed and on a device.

## Step 32 — Review pass

`CODE.md`: all of it. Waits: none.

Changes: the multi-patch sections reread against the code, each (proposed)
of steps 23–31 decided with Erik, `CODE.md`'s status paragraph updated,
this plan moved into `HISTORY.md` and deleted.

Accept: rung P7 marked *(Done.)*; the full suite three ways and the
clean-checkout check green.
