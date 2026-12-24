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
| AMR-18 | bounded interpolation across a glue | step 31, whose optical depth does not converge on a ball without it | landed, TreeAMR 0.4.3 (`glue_positive`, registered 2026-12-24); the matter does not take it |
| GH-11 | the coupling on a ball (with GH-7, the regrid verbs and a segment's norms) | step 30 | landed, TreeGH 0.1.4 (0f5abe8, tagged 2026-12-18, not registered; `[sources]` at `main`); the script calls the verbs, and `coupled/gh7.jl` is gone (step 30) |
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
every patch", "The coupling contract", "Two scripts", "Matter to the vertices",
"Validation ladder" 5 and 7, rung P6. Waits: none (GH-7 and GH-11 landed in
TreeGH 0.1.4). Branch `claude/step-30-coupled-ball`, from `main` once PR 38 (the
GH-11 documents) is merged.

**The star and the ball** **(proposed)**, so that the ball's cube is rung 5's
brick: rung 5's polytrope (`K = 100`, `Γ = 2`, `ρ_c = 1.28e−3`, PPM, the fourth-order
transfer, `ρ_min = 1e−12`, `γ0 = 1/(10M)`, `γ2 = 0`, TreeGH's frozen sampled gauge
source) on `ThirteenPatchBall(24, Rm, 96, (4, m, m′))` (measured: `(24, 64, 96, (4,
2, 1))`, below), the cube `[−24, 24]³` of
`4³` roots with one box level about the star, `h = 0.6, 0.5, 0.375` on the star at
`N = 10, 12, 16`, as rung 5's studies. The sphere is at 96, the half-width of the
brick it is compared with. `Rm` satisfies TreeAMR's condition at the largest `G`
of any set (`Mv`'s 4: `Rm > √3 · 24 · (1 + 8/(4N))`, so `Rm ≈ 52` at `N = 10`);
`m` makes the inner shells' radial spacing at the cube's faces about the cube's
root spacing, so the kept blocks leave the star's box free ("Refinement on a
ball"); `m′` and the outer shells' grading are set by the cost measured below.
This package has run only the seven-patch ball; nothing in the scheme is
specific to it.

**The reference** **(proposed)**: no polytrope has run on an `L = 96` brick (rung
5's studies are `L = 24`; rung 7's `L = 96` runs are the tabulated star). The step
runs it: rung 7's wide mesh (`L = 96`, four roots, three box levels, the same `h`
on `[−12, 12]³`) with rung 5's star, to 1000 M, through `tov_coupled_study.jl`
as it is.

Changes:
- **First, the baseline.** Instantiate `coupled/` against TreeGH's `main` (0.1.4)
  and run the coupled suite three ways (`jobs/coupled-suite.toml`), and the
  package's gate: green before anything changes. It has not run since TreeAMR 0.4.
- **GH-7's downstream check, then the workaround out.** The script's regrid,
  constraint norms and flags through `GH.flags`, `GH.regrid_pairs`, `GH.rebuild`
  and `GH.constraint_norms`; `GH.flags` returns the vector alone, and
  `GH.regrid_pairs` carries TreeGH's hook. The check (GH-7's, now in
  `HISTORY.md`): on the existing regrid testset, the run through the verbs is the
  workaround's bit for bit, measured once with both in the tree; then
  `coupled/gh7.jl` and its `include` are deleted and every `GH-7` marker goes.
  `step_count` reads `GH.dt_spacing(gh)` in place of `minimum_spacing`, the
  brick's same number.
- **The probes retired.** `[compat]` `TreeGeneralizedHarmonic = "0.1.4"` in
  `coupled/Project.toml` beside its `[sources]` line; by "Retiring a probe",
  the probes of what it guarantees (GH-1, GH-3, GH-4, GH-7, GH-11) are deleted
  and their names join the name lists. GH-2's report stays.
- **`Mv` across a glue.** On a layout its operators interpolate across a glue
  at width 6, as "The metric and the matter on every patch" states;
  `default_ops_M()` names no glue order today. The brick's operators unchanged.
- **`ADMMatter` on every patch**, as "The metric and the matter on every patch"
  states: the fourth order interpolates `V√γ` times the cells' values and
  divides by `V√γ` interpolated, `V` the cell's volume from the geometry
  provider. Today the stored form weighs by `√γ` alone, which is right only on
  an affine patch; the eight-cell mean is a convex mean and stays as it is. The
  cells beyond a glue are `P`'s ghosts, as `prepare!` filled them. On an affine
  patch, and on the brick, the adapter's numbers do not change, bit for bit.
- **The script on a layout.** `problems` takes `layout` (and the ball's
  parameters on the command line and in the study): `layout_forest`,
  `tov_boxes!(…; layout)`, `GH.ball_case` for TreeGH's case (the box the ball's
  bounding cube, the sphere under the hook), `GH.GHProblem(forest, ghcase; q,
  layout)`, `mhd_fields(…; layout, glue = :interpolate)`, `MHDProblem(…;
  layout)`, `VertexMetricSet(…; layout, boundary)`, and the star's case on the
  layout (`MHDCase(case; layout)`). `layout = nothing` is today's script, bit for
  bit. The study's masks (`r < 6`, `r ≥ 10`) are physical radii on every patch,
  and "outside" adds the band `10 ≤ r ≤ 96` that both domains share, so that the
  ball and the `L = 96` brick are compared over the same points.
- **Checkpoints on the ball**: the study's checkpoint holds TreeGH's set beside
  the matter's with the layout in its recipe, as step 29's do; a restart on
  another layout is refused.

Accept (the suite's, in `coupled/`; small: the ball at `N = 10`, roots `(2, 1,
1)`, a few steps):
- The script through TreeGH's verbs is the workaround's bit for bit (once, in
  the report), and the existing coupled suite unchanged.
- `Mv` on the ball, filled from TreeGH's `ADMMetric` of the star: at the cube's
  interior vertices the brick's `[−Lc, Lc]³` with the same leaves to rounding
  (two kernels; "The CPU is a device"); `α`, `β`, `γ` against the analytic
  star at every owned vertex to rounding, and `K`, and its interpolation to the
  cells, converging at order 4 on every patch from `N = 10` to `20`.
- `ADMMatter` on the ball against the analytic star's `(ρ, S_i, S_ij)`: at
  order 4 and 2 on every patch for the fourth-order and the mean transfer, the
  copies of a glued vertex agreeing to truncation, the cube the brick's to
  rounding.
- `ℋ − 16πρ` at `t = 0` inside the star is the brick's (rung 5's mesh) to
  rounding, and converges at order 4 on every patch.
- The coupled star on the ball runs a few steps: the rest mass the reset's
  injection to `1e−14` relative, no fallback, every state unified, `Δt` from
  `GH.dt_spacing`; a regrid of the cube moves every set and conserves rest mass;
  a restart from its checkpoint is the run bit for bit.
- The package's suite: the brick bit for bit (`bin/bitwise_compare.jl` against
  `main`), the ball's P5 claims unchanged, the new package-side testsets
  (`Mv`'s glue order and `ADMMatter` on a layout, which need no TreeGH) in
  their tiers.

Measure, then ask Erik before the studies (each is a cluster job beyond the
gate and the full tier, `CLAUDE.md`):
- **The cost**: a step of the ball against a step of the `L = 96` brick at
  `h = 0.6`, its `Δt` (TreeGH measured its ball's step 2.5 times smaller, set by
  the inner shells' logical spacing), and the wall clock to 1000 M each implies
  at the three `h`. With it, `m′` and the grading, and which `h` the studies run.
  Run over ranks, the split's loss without AMR-14's weights ("On a forest of
  patches").
- **The studies** (`jobs/`, SimLaunch specs, checkpointed): the ball and the
  `L = 96` brick at the agreed `h`, to 1000 M; `bin/tov_modes.jl ref=coupled` on
  each series.

Accept (rung P6, the studies), each tolerance **(proposed)**:
- **The constraints at `t = 0`** are the brick's at the same `h`, inside the star
  to rounding.
- **The modes**: F and H1 on the ball within 1% of the `L = 96` brick's at each
  `h`, and within rung 5's 3% of Font et al. (2002); H2 is not claimed, as rung 5
  does not.
- **The constraints to 1000 M**, inside and outside, against the `L = 96` brick:
  the rates on the finer pair at least 1.8, as rung 5's acceptance, and the norms
  outside over the shared band no larger than the brick's. TreeGH measured `ℋ`
  beside a star that straddles a glue pre-asymptotic on three inner shells; the
  star here is inside the cube, and a rate that falls short in the shells is
  reported, not loosened.
- **The central density's drift and the rest mass**, as rung 5 measures them,
  against both bricks.

Not changed: the brick's script and every coupled run on it, bit for bit; the
package's results on every layout P0–P5 measured.

Then: `CODE.md`'s rung P6 *(Done)* with the numbers, "The metric and the matter
on every patch" and "The coupled script on a ball" marked built, the studies in
`HISTORY.md`, and this step's state below.

*State (2026-12-21, branch `claude/step-30-coupled-ball`):* done; rung P6 is in `CODE.md`'s
ladder, the studies in `HISTORY.md`. All to 1000 M, on the ball and on the `L = 96` brick at
three `h`: F and H1 within 0.5% of the brick's, the constraints inside the star the brick's,
the rest mass to round-off. Two items of the acceptance miss, both `ℳ` outside the star: its
rate on the finer pair over 240–510 M, on the brick too, and its size, up to 1.3 times the
brick's at `h = 0.6` (`CODE.md`, "Known risks"). Not measured: the split's loss over ranks
without AMR-14's weights (the studies ran on threads), and the bands short of the sphere at
the finer `h`. The brick is `main`'s (97fd6a1) bit for bit (`bin/bitwise_compare.jl`). The
gate ran on 2c5f96f; since then only `coupled/tov_coupled_study.jl` and the documents changed.
As built: the coupled suite's baseline against TreeGH
0.1.4 passed on Symmetry (job 644147: 156 of 156 at one thread in 26m16, at four in
21m47, bounds-checked in 50m28 of the job's hour). Through TreeGH's verbs the script is the workaround's run bit for bit, state and
record, with a regrid and without, and `coupled/gh7.jl` is gone; `[compat]` requires
TreeGH 0.1.4 and its probes are a name list. `Mv` is interpolated across a kinked glue
at width 6 (refused on a ball before). `ADMMatter`'s fourth order on a curved patch
weighs the averages by the Gauss mean of `|𝒥|` and the point values by `|𝒥|` at the
centre: the trilinear volume `cell_volume` for both, as first written, left the shells
at order 2 (measured). The ball: `Rm = 64`, `m = 2`, `m′ = 1` **(proposed)**: at `Rm = 52`
the inner shells' radial cells over the cube's corners halve the matter's `Δt`; at 64
the cube binds it, as on the brick, and `m = 1` is refused (the shells' ghosts reach the
star's box). 408 blocks at `N = 10` against the `L = 96` brick's 232; on Symmetry (job
644206, cn092, EPYC 7532, 64 threads, to 20 M at `h = 0.6`) a coupled M takes 26.4 s on the
ball against 16.1 s on the brick, 1.64 times, both 11 steps an M; `ρ_c` after 20 M the
same to 11 digits. A regrid of the cube on a ball whose inner roots are
free was measured once and is not in the suite (448 blocks). The coupled suite with the
step's changes passed on Symmetry (job 644193: 181 of 181 at one thread in 31m08, at four in
25m23, bounds-checked in 37m27). The local run on 2c5f96f passed: the quick tier in 559 s (5630,
15764 and 16746 passed in the three groups; the files that spawn 51 and 6, in 118 s), the
device tests on Metal 1.13.0 in `Float32` in 84 s (18 passed). The gate on 2c5f96f passed,
not posted (the branch has no pull request): Trillium job 3165734, bounds-checked 1092 s,
four threads 380 s, MPI 318 s; Symmetry's H200 job 644517, `Float64` 328 s, `Float32` 320 s.
The bounds-checked run's 1092 s was a cold PoCL cache, the first gate since TreeAMR 0.4
(`neutrino_star_tests` 1086 s, `tabulated_tov_tests` 1043 s): run again with it warm (job
3165813) it passed in 460 s.

## Step 31 — The tabulated star with neutrinos on a ball (P7)

`CODE.md`: "Neutrinos" (all of it), "The outer boundary" (the neutrinos), "Across a
glue", "The scheme on a mapped patch", "Known risks" (M0's mean energy, the cold star's
heating), "Validation ladder" 7 and 8g, rung P7. Waits: none (GH-11 landed in TreeGH
0.1.4, and AMR-18, found by the step's own tests, in TreeAMR 0.4.3). Branch `claude/step-31-neutrino-ball`, from
`main`.

What is brick-only in the code is the neutrinos' part: `M0Leakage` refuses every layout,
`OpticalDepth` a non-affine patch. The matter, the checkpoints and the coupled script run
on a ball already, but only with a polytrope or an ideal gas: no table has been run on
one, so the step runs the star without neutrinos there first.

**The star and the ball** **(proposed)**: rung 8g's hot DD2 star (`s = 1`, `ρ_c =
9.4e−4`, MC, `ρ_min = 1e−10`, `r_core = 1`) on its Cowling metric, on rung P6's ball
`ThirteenPatchBall(24, 64, 96, (4, 2, 1))`, whose cube with one box level is 8g's brick
`[−24, 24]³`, at 8g's `h = 0.75, 0.5, 0.375` (`N = 8, 12, 16`; the ball takes the box at
each, 408 blocks, checked). The hot star, since the cold one's luminosity is the mesh's
heating.

**The references** **(proposed)**: 8g's brick, run again (its runs predate TreeAMR 0.4),
and the `L = 96` brick (four roots, three box levels), whose faces are what the rung
compares the sphere with.

**Measured while planning** (2026-12-22, a throwaway prototype of the changes below on
the laptop, not committed; `GrayRates`, flat space, seven-patch balls):
- **The optical depth needs a floor beyond a kinked glue.** With `Nτ` interpolated at
  width 2 and nothing else, a surface near a glue leaves negative `κ` in the ghosts that
  extrapolate (AMR-18), and the sweep's minimum carries them inward: none of three such
  cases had converged after 1500 sweeps, `τ` at −14 and −24 in two of them. A medium that
  fills the ball has no such ghost and converges. With the ghosts floored at zero every
  case converges, in 8 to 50 sweeps, `τ` within −0.79 … +0.38 `κh` of `κ (R − r)` (`h`
  the mesh's longest cell diagonal over `√3`), against the brick's −0.76 … +0.30.
- **M0 through the glues is as accurate as on the brick.** 8c's uniform medium on
  `SevenPatchBall(0.4, 1.2, (2, 2))` at `N = 8`, `t = 0.7`, inside `r ≤ 0.6`: L1 errors
  1.16, 2.02 and 2.47·10⁻⁴ for the three species against the brick's 1.18, 2.12 and
  2.67·10⁻⁴; `𝓔/N` the emitted energy to `4·10⁻¹⁵`, no negative `N`. One resolution
  only: the rate is this step's to measure.

Changes:
- **First, the baseline**: the gate and the coupled suite three ways
  (`jobs/coupled-suite.toml`) on `main`, green before anything changes.
- **The table on a ball, without neutrinos**: DD2's star on its Cowling metric, before the
  neutrinos' code is touched; what it finds is fixed first.
- **`Nν` and `Nτ` on a layout.** Both built with `mhd_fields`' glue (`:interpolate` where
  the layout has a kinked glue) and the matter's operators, whose glue order is 2 ("Across
  a glue"); `m0_state` hands the layout to `OpticalDepth`. The two refusals go, and
  `test/annulus_tests.jl`'s assertion of one turns into the claim. A forest periodic in any
  direction stays refused.
- **The floor beyond a kinked glue**, after `Nν`'s fill and after `Nτ`'s in each sweep:
  `N`, `𝓔`, `τ` and `κ` at least zero in the ghosts `kinked_faces` marks. For `Nτ` it is
  needed (above); for `Nν` it keeps the upwind flux positive where a front crosses a glue
  **(proposed**, not measured). It is AMR-18's workaround extended, so AMR-18's request
  lists it, with a downstream check that retires it, before the code has it.
- **M0's fluxes**: the closure's velocity contracted with the face's covector,
  `v^i n_a,i`, on each side; `Fν_d` per logical area, as `F_d`. `Fν`'s chart group is
  unified across a glue already (step 28).
- **M0's tendencies**: the flux difference over `V h`, as the matter's. The emission, the
  absorption and the matter's share are pointwise and do not change.
- **The sweep's distance**: between the two cells' mapped centres, a ghost's in the
  block's own continuation, with the two cells' mean metric. `OpticalDepth` carries the
  origins for it, through `rebuild` too.
- **`neutrino_luminosity`** weighs each cell by `V` (today by `hᴰ` alone, right only on an
  affine patch); `neutrino_totals` does already.
- **`neutrino_outflow(p)`** (new) **(proposed)**: per species the number and the energy
  leaving through the outer faces, the sum of `Fν_d` over them as the last right-hand side
  left it, by `mesh_mapreduce`, on a brick, on a layout and on a device: the sphere's
  luminosity on a ball, the faces' on a brick. The tests' own host sums become its check.
- **`bin/neutrino_star.jl`**: `ball=Lc,Rm,R1,n,m,m′` as the coupled study's, `backend`
  and `type` (`bin/backend.jl`), several shells (`r_L`, `width` lists), the outflow in the
  series; its profiles and central temperature take positions through the provider and copy
  from a device.
- Every kernel branches on `brick_block` and keeps the brick's arithmetic, so that the
  brick is `main`'s bit for bit.

Accept (the suite's; small, `GrayRates` but where DD2 is named; the quick tier takes 2D on
the five-patch disk, the gate the balls):
- **The brick bit for bit**: `bin/bitwise_compare.jl` against `main`, its star with
  neutrinos among the cases; and a one-patch affine atlas the brick's bit for bit.
- **DD2's star without neutrinos** on a small ball: `ρ_c` the brick's, as P5's polytrope,
  the rest mass and `D Yₑ` net of the reset to `1e−14`, the shells' atmosphere at rest
  (DD2-gated).
- **The optical depth**: 8b's uniform sphere with its surface in the shells, across a glue
  and in the cube: converged, no `τ` or `κ` negative, `τ` within `±κh` of `κ (R − r)`; the
  negative control without the floor recorded once, in the report.
- **M0's steady state** through the cube's faces and corners converges at 1.8 or better,
  and at each `h` is no worse than 1.1 times the brick's error.
- **Conservation**: in a right-hand side `Σ V hᴰ du` plus `neutrino_outflow` is zero to
  rounding for `N` and `𝓔`, and with feedback for the lepton number and, in flat space, the
  energy; each glued face's `Fν` one number after the unify; every state unified.
- **The front** (8c's, `r = t`) through a glue and a patch corner leaves no negative
  `N` or `𝓔` beyond rounding and no non-finite tally.
- **The luminosity** of the uniform emitter through a shell in the cube, one across the
  glues and one in the shells, and `neutrino_outflow` through the sphere, each the radial
  solution's at the brick's accuracy.
- **Distributed**: a ball with neutrinos, feedback and an optical depth over one, two and
  three ranks is the serial run bit for bit, and restarted from the three-rank checkpoint
  the uninterrupted run (`test/mpi_workload.jl`).
- **On a device**: the same ball in `test/device_tests.jl`, at `Float32` and `Float64` the
  host's to the tolerances its other runs hold; DD2's hot star with neutrinos on a ball in
  the device full tier.
- **The coupled script**: DD2's hot star with neutrinos on the suite's ball (`N = 10`, a
  few steps, before the neutrinos reach the sphere): rest mass and lepton number net of the
  reset to `1e−14`, no fallback, and the study's restart bit for bit. Without DD2 the
  polytrope with gray rates.

Measure, then ask Erik before the studies (each is a cluster job beyond the gate and the
full tier, `CLAUDE.md`):
- **The cost** of a step of the ball against both bricks at `h = 0.5`, on 64 threads. 8g's
  finest run took 40 min to 100 M on 120 blocks; the ball has 408 and the `L = 96` brick
  232, so at the same cost a block the finest ball to 300 M is about 7 h (an estimate).
- **The split over ranks**, which step 30 left: the ball at `h = 0.5` on one node as 64
  threads and as 4 and 8 ranks, the slowest rank's step against the mean's, for AMR-14's
  weights.
- **One H200** against the node, the same run.
- **The studies** (`jobs/`, SimLaunch specs): the hot star on the ball and
  the `L = 96` brick at the three `h` to 300 M, on 8g's brick to 100 M, shells at `r_L =
  16` (`width = 4`) and 80 (`width = 8`). To 300 M because the front reaches the sphere at
  about 100 M and the brick's corners, 166 away, at about 170 M.
- **The coupled star with neutrinos** at `h = 0.5` to 100 M on the ball, as 8g's.

Accept (rung P7, the studies), each tolerance **(proposed)**:
- **The luminosities at `r_L = 16`** on the ball are 8g's brick's to `10⁻³` at each `h`,
  the star and the shell lying in the cube and the neutrinos only leaving it.
- **Through the sphere**: `neutrino_outflow` on the ball is the inner shell's luminosity,
  lagged by the light's travel, to 4% (8g's own agreement of shell and budget).
- **Against the brick's faces**: averaged over 200–300 M, the sphere's number and energy
  luminosities and mean energies are the `L = 96` brick's faces' to 4%, each boundary
  against the inner shell delayed by the light's travel time to it (Erik, 2026-12-23), and
  the difference falls with `h`.
- **Lepton number** net of the reset is the outflow integrated in time, to 4%.
- **Distributed and on a device**: the `h = 0.5` ball run over ranks is the threaded one
  bit for bit, and on the H200 its luminosities are the host's to `sqrt(eps)`.
- **Coupled**: rest mass net of the reset to round-off, as P6, and lepton number too until
  the front reaches the sphere. The study records no luminosity; its `Σ𝓔` and `ρ_c` are
  recorded beside the Cowling ball's, with no tolerance (PPM against MC).
- A number that misses is reported, not loosened.

Erik's to choose, not part of the acceptance:
- **Rung 7's coupled study on the ball**, the cold DD2 star without neutrinos: whether the
  oscillation that the `L = 24` box feeds decays on the ball as it does at `L = 96`. It is
  the reason the balls were built ("Multi-patch domains"). At `h = 0.6` to 600 M first;
  the cost from the cost job.
- **The coupled run on a device**, never made ("Known risks"): `coupled/device_tests.jl`
  on an H200 would set its tolerances.

Not changed: the leakage rates, the closure, the time integrator's split, the brick's
results, and every layout's results without neutrinos.

Then: `CODE.md`'s rung P7 *(Done)* with the numbers, "Neutrinos" and "The outer boundary"
stating what runs on a layout and the floor, "Code layout" and "Tests"; the studies in
`HISTORY.md`; and this step's state here.

*State (2026-12-24, branch `claude/step-31-neutrino-ball`):* built, on TreeAMR 0.4.3, whose
`glue_positive` (AMR-18) the optical depth's sweeps need to converge on a ball;
the studies ran on 2026-12-22 and 23 and are in `CODE.md`'s ladder. They meet the acceptance,
the sphere compared with the brick's faces with the light's travel time (Erik, 2026-12-23;
2.0, 1.8 and 0.7%; at equal times 5–10% for ν_e, over the 4%). On an H200 the ball is the
host's run in the digits written. The baseline
coupled suite passed (181 of 181 three ways, job 647318), and the brick is `main`'s bit for
bit. The acceptance's items for the suite pass on Symmetry (job 647369), the 1.1 times the
brick's error on a ball whose shells are as fine as its cube. As built beyond the list: DD2's
star on a ball needed no change; the pulse and the affine atlas run in 3D only, a testset's
time being its kernels' compilation. `CODE.md` has the measurements, `HISTORY.md` the record.
The local run and the coupled suite three ways pass; on Metal at `Float32` a ball with
neutrinos is the host's run. Not done yet: the gate on it.

## Step 32 — Review pass

`CODE.md`: all of it. Waits: none.

Changes: the multi-patch sections reread against the code, each (proposed)
of steps 23–31 decided with Erik, `CODE.md`'s status paragraph updated,
this plan moved into `HISTORY.md` and deleted.

Accept: rung P7 marked *(Done.)*; the full suite three ways and the
clean-checkout check green.
