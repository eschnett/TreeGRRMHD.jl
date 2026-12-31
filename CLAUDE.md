# Working notes for Claude in TreeGRRMHD.jl

**Contents**

- [Read first, and where things go](#read-first-and-where-things-go)
- [What this package is](#what-this-package-is)
- [Commands](#commands)
- [Conventions](#conventions)
- [Repository facts](#repository-facts)

## Read first, and where things go

Read `CODE.md` first — it is the design document and states *why* things
are the way they are. This file is only about mechanics.

The package's documents, and what goes in each:

- **`README.md`**, for users: what the package does, installation, the
  status, and a pointer to the other documents.
- **`CLAUDE.md`**, these notes, for AI agents: what to read first and this
  map; a few lines on what the package is; the commands; conventions and
  sharp edges, each a short rule pointing at the `CODE.md` section that
  explains why; repository facts. No status narrative, file inventory,
  release history or detailed measurements.
- **`CODE.md`**, the current design and the reasons for it, in the present
  tense: purpose and requirements, the method, the code and its structure
  ("Code layout", "Tests", "Sharp edges"), the interfaces and their
  contracts, current measurements that support a current decision, known
  limitations, open questions, the upstream requests still waiting. No
  dates or step numbers on decisions and no amendment notes; only
  **(open)** and **(proposed)** mark what is not settled.
- **`HISTORY.md`**, how the package got here: who decided what and when,
  alternatives tried and rejected and why, measurements of code that no
  longer exists or that later measurements replaced, upstream bugs since
  fixed, the release history, the suite's sizes and timings over time,
  and the implementation plan the package was built by, step by step
  ("The steps of the plan").
- **`PLAN.md`**, only while a plan is under way (now the way to
  a neutron star binary, steps 33–42; the earlier plans, steps 0–32, are in
  `HISTORY.md`): the work breakdown,
  step by step, for the agents that implement it. When its last rung is done
  its steps move to `HISTORY.md` and the file is deleted.

Where new content goes: a design fact or its reason goes in `CODE.md` if
someone changing the code today would need it, and in `HISTORY.md`
otherwise; where a reason now lives in `HISTORY.md`, `CODE.md` links to it.
Every fact is in exactly one file; elsewhere, link to it.

**Amending the documents.** When the implementation shows `CODE.md` wrong
or incomplete, fix `CODE.md` to describe the current state, and record in
`HISTORY.md` what changed, when and why — never an "(amended …)" note in
`CODE.md`.

**Tables of contents.** `README.md`, `CLAUDE.md`, `CODE.md` and
`HISTORY.md` each have one near the top, as links: `##` and `###` headings
for `CODE.md` and `HISTORY.md`, `##` only for `README.md` and
`CLAUDE.md`. Keep them current whenever a heading is added, renamed, moved
or removed.

## What this package is

General-relativistic **resistive** magnetohydrodynamics on
[TreeAMR.jl](https://github.com/eschnett/TreeAMR.jl): the Valencia matter
equations plus the full Maxwell equations with an Ohm's law, on a
cell-centered finite-volume scheme with the vector potential on edges. The
equation of state and the primitive recovery come from EntropyEOS; the
spacetime it couples to is TreeGeneralizedHarmonic's (TreeGH). See
`CODE.md`, "Goals" and "Scope and non-goals"; the current status is
`CODE.md`'s status paragraph.

## Commands

The tests run in tiers, each within a budget, by the rules of TreeAMR's
[`TESTING.md`](https://github.com/eschnett/TreeAMR.jl/blob/main/TESTING.md),
which hold for every Tree* repository; `CODE.md`, "Tests", says what is in
which tier here and how long each run takes. The tier variable is
`TREEGRRMHD_TEST_TIER` (`quick` unless set; `gate`, `full`). A run sizes
itself by its core budget (`TREE_TEST_CORES`, three unless set), never by
the machine, and takes the machine-wide test lock
(`~/.julia/tree-tests.lock`), waiting while another run holds it. The
layout over processes, the tier markers (`@tier`, `@tier_each`) and the lock
are TreeAMR's shared test code, `test/shared/TreeTests.jl`, which
`test/runtests.jl` includes from the TreeAMR it tests against;
`test/test_groups.jl` lists the files, their tiers and weights.

**Before opening a pull request, run the local run**: the quick tier in
processes of one thread, then the two files that spawn (budget 5 min, 3
cores), and the device tests on Metal (below):

```bash
JULIA_NUM_PRECOMPILE_TASKS=3 julia --project=. -e 'using Pkg; Pkg.test()'
```

One file or several, after the helpers (`test/helpers/`), in one process
— what a session runs for the files it changed (`-O0` as the quick suite sets
for itself: a third of the compile time, the same kernels):

```bash
julia -O0 --project=test test/runtests.jl wave_tests multid_tests
```

`Pkg.test` does not inherit `-t`; pass `julia_args = ["--threads=4"]` for a
threaded run. Two files start subprocesses that count against the budget
(`SPAWNING_CORES = 4` in `test/test_groups.jl`): `threading_tests.jl`, a
second Julia at another thread count (four, or the budget if smaller), and
`mpi_tests.jl`, `test/mpi_workload.jl` under `MPI.mpiexec()` — two ranks of
one thread in the quick tier, three ranks in the gate (two threads each in
the gate's MPI run). `TREEGRRMHD_TEST_MPI=0` skips the MPI comparison, `1`
forces it. `--plain` and `--subprocesses` narrow a run to the files that
spawn nothing or to those two, `--shard=k/n` to a share of the former (how
CI splits it). `TREE_TEST_VERBOSE=1` prints every testset's time.

**Before a merge, the gate**: the gate tier on a cluster, on the pull
request's head commit — `jobs/gate.toml` on one Trillium node
(bounds-checked at one thread, on four threads, and the MPI comparison under
the site's MPI) and `jobs/gate-gpu.toml` on one H200 (the device tests on
CUDA in `Float64` and in `Float32`). `ci/gate.sh` finds TreeAMR's script in
the test environment, which must be instantiated
(`julia --project=test -e 'using Pkg; Pkg.instantiate()'`), and runs it on
this repository: it snapshots the commit, submits both specs and collects
them; with `--post` it sets the commit status `gate`, which a session may do
on the head commit of a pull request it opened and nowhere else, and asks
Erik first. `TESTING.md` is the standing answer for gate and full jobs; any
other cluster job still needs Erik's answer:

```bash
ci/gate.sh submit --site trillium --gpu-site symmetry
```

```bash
ci/gate.sh collect --site trillium --gpu-site symmetry --post <sha>
```

The full tier is `jobs/full.toml` (a Trillium node, two hours, or on Symmetry
a node of `amdq` a run, each submitted with `--run`; before a
milestone's pull request is merged, before a breaking release, and weekly),
and the device tests' full tier `jobs/device-tests.toml` (one H200) and
`jobs/device-mpi.toml` (two). Every cluster job is a
[SimLaunch](https://github.com/eschnett/SimLaunch.jl) spec in `jobs/`,
committed (`simlaunch`, installed with
`Pkg.Apps.develop(path = "~/src/jl/SimLaunch")`; its `CONVERTING.md` and
`SPEC.md`); a Julia script it names is run as it is, from its own job
directory, so it finds its files from `@__DIR__` and writes into the working
directory. Cancel a job with `simlaunch cancel`, never `scancel`.

**CI** (`.github/workflows/CI.yml`): a pull request and a push to `main`
run the quick tier on Linux, bounds checks forced, in three jobs (the plain
files in two shares by weight, and the two files that spawn), each within
ten minutes; the gate tier runs on a daily schedule when `main` changed and
every Monday (Linux at one and four threads, and coverage without forced
bounds checks) beside the coupled suite. Markdown-only
changes run nothing. So the local run is the only macOS run there is, and
the gate the only GPU and cluster MPI.

The device tests (`test/device_tests.jl`; in the suite the CPU stands in)
need a device package, which is never a test dependency: an environment of
its own, once, then reuse it (an environment made before TreeAMR 0.4 holds
Metal before 1.12.1, which needs KernelAbstractions 0.9: make it again). On the
laptop, Metal in `Float32`, the local run's second half:

```bash
julia --project=/tmp/grmhd-metal -e 'using Pkg; Pkg.develop(path="."); Pkg.add(["Metal", "Test", "TreeAMR", "KernelAbstractions", "StaticArrays", "ForwardDiff", "Random", "SpacetimeMetrics", "MPI", "MultiFloats", "HDF5", "TreeMultiPatch"])'
```

```bash
TREEGRRMHD_TEST_BACKEND=metal julia --project=/tmp/grmhd-metal test/runtests.jl device_tests
```

`TREEGRRMHD_TEST_T=Float32` or `Float64` chooses one type (CUDA runs both
unless set); `TREEGRRMHD_TEST_DEVICE_MPI=1` runs the file by itself under
`mpiexec`, every run distributed over the ranks (`jobs/device-mpi.toml`).

The testsets that read a real table (`test/helpers/tables.jl`) run only
where `ENTROPYEOS_TABLE_DIR` names a directory holding DD2: on the laptop
`~/src/EntropyEOS/tables`, on Symmetry `/mnt/beegfs/eschnetter/EOS`, on
Trillium `/scratch/eschnett/claude/EOS`, which the gate's and full specs
set. Without it they are skipped and named at the end, as on GitHub; the
same holds for the coupled suite:

```bash
ENTROPYEOS_TABLE_DIR=~/src/EntropyEOS/tables julia --project=test test/runtests.jl tabulated_tov_tests
```

The log names every upstream ID still probed as waiting; grep it for
`waiting:` (a landed item guaranteed by `[compat]` has no probe, so
`landed:` should not appear).

The clean-checkout check: a tree with no `Manifest.toml` resolves TreeAMR,
TreeMultiPatch, SpacetimeMetrics and EntropyEOS from the General registry and
IMEXRungeKutta from its remote through `[sources]` — never from a sibling
checkout. This is what CI does; run it under the floor
too:

```bash
d=$(mktemp -d) && git archive HEAD | tar -x -C "$d" && \
  JULIA_NUM_PRECOMPILE_TASKS=3 julia +1.13 --project="$d" -e 'using Pkg; Pkg.instantiate(); Pkg.test()'
```

The coupled suite (`CODE.md`, "The coupling contract") runs in
`coupled/`, an environment of its own that loads TreeGeneralizedHarmonic
beside this checkout, never in the package's suite. It has no tiers;
arguments name the files to run (`coupled/runtests.jl gauge_tests`), and the
thread count and bounds checks are passed to `julia` itself:

```bash
julia --project=coupled -e 'using Pkg; Pkg.instantiate()'
```

```bash
julia --project=coupled -t 4 --check-bounds=yes coupled/runtests.jl
```

On Symmetry `jobs/coupled-suite.toml` runs it three ways, its files side by side, in
about an hour (one after another they take over 90 minutes)
(`simlaunch prepare … --spec jobs/coupled-suite.toml`, then
`simlaunch submit`); its row in each log is `TreeGRRMHD coupled to
TreeGeneralizedHarmonic`, which `ci/suite-summary.sh` does not read.

The binary (`CODE.md`, "Binary neutron stars from FUKA") runs in `bns/`, an
environment of its own with FUKA; `bns/start.jl` makes a start from FUKA's
data, `bns/bns.jl` runs it, `bns/profile.jl` times its step, their keys in
their headers, their jobs `jobs/bns-*.toml`. Its tests need neither the data nor a table and run by hand
(13 minutes, 4 GB a rank); FUKA's data stay out of the repository:

```bash
julia --project=bns bns/runtests.jl
```

The scripts in `bin/` and `coupled/` take `mpi=true` under `mpiexec`, in an
environment that has MPI beside the package (`bin/mpi.jl`).

The per-phase table is `bin/benchmark.jl` (`key=value` arguments, its
header), on the package environment; `jobs/benchmark-cpu.toml` and
`jobs/benchmark-gpu.toml` run it on Symmetry:

```bash
julia --project=. -t 4 bin/benchmark.jl N=8
```

`case=dd2` is the tabulated star (it reads `ENTROPYEOS_TABLE_DIR`). Where the
time goes is `bin/profile.jl`, the same problem under the sampling profiler
(per-thread waiting, allocations, GC; on `backend=cuda` CUDA.jl's kernel
profile); `jobs/perf-*.toml` run both on Symmetry:

```bash
ENTROPYEOS_TABLE_DIR=~/src/EntropyEOS/tables julia --project=. -t 4 bin/profile.jl case=dd2 N=8 roots=2
```

A `Manifest.toml` resolved by one Julia version breaks loading under
another (1.13 refused a 1.11 manifest's `MbedTLS_jll`), so delete it, or
use a clean tree, when switching versions.

## Conventions

The design rules, each explained in the `CODE.md` section named:

- **No mesh machinery.** Trees, ghosts, inter-level operators, reductions
  and point interpolation belong upstream in TreeAMR. Interpolation
  *within a block* between centerings is application code and lives here,
  in both directions (`CODE.md`, "Scope and non-goals", "Metric at cells,
  faces and edges", "Matter to the vertices").
- **Neither package drives, and neither depends on the other.** A coupled
  run is a script that owns the loop and calls `TreeGH.prepare!`,
  `TreeGRRMHD.prepare!` and the rest; data passes through pointwise
  adapters that the producer supplies, called at TreeGH's owned vertices.
  Do not add a driver framework or a TreeGH dependency: the coupled script
  and its tests live in `coupled/`, an environment of its own (`CODE.md`,
  "The coupling contract").
- **Upstream changes are Erik's.** When this package needs something from
  TreeAMR, TreeGeneralizedHarmonic or EntropyEOS, it goes in as a precise
  request — the reason in `CODE.md`'s "Upstream prerequisites", the exact
  requirement in its "Requests still waiting", in that section's format;
  do not edit the sibling checkouts, and do not work around a missing
  upstream feature silently — say which item the work is waiting for. A
  workaround is allowed only where the request lists it, marked in the
  code with the item's ID.
- **Dependencies resolve from releases, never from sibling checkouts**:
  registered ones from General, the others by URL in `[sources]`, which CI,
  the clean-checkout check and a developer read alike.
- **Spec-first.** A change that shows `CODE.md` wrong or incomplete fixes
  `CODE.md` in the same commit ("Amending the documents" above). Never
  loosen an assertion to get green; report the failure instead.
- **One con2prim.** EntropyEOS's `con2prim_safe` is the only primitive
  recovery, called in hydrodynamic mode (EM energy and momentum
  subtracted, `B² = 0`) for every σ; its ideal-MHD mode is only the seed of
  the implicit stage solve. Do not add a second inversion (`CODE.md`,
  "Primitive recovery", "The implicit stage solve").
- **∇·B is structural.** `B` is always the discrete curl of the
  edge-centered `A` (plus the constant background `𝔅̄`). Never evolve,
  prolongate or store `B` as independent data (`CODE.md`, "Where the
  fields live").
- **`μ_max` has no default**: every case and driver states its own, and
  nothing wraps a model implicitly (`CODE.md`, "Ohm's law and the
  conductivity").
- The shock-tube references in `test/data/` are rerun
  (`bin/shocktube_reference.jl`) only if the scheme changes, and the
  commit says so (`CODE.md`, "Code layout").

The sharp edges, each explained in `CODE.md`, "Sharp edges":

- Five centerings, five offsets: points `G+1 … G+N`, `coordinates` takes
  stored indices, one `Val(G)` per set a kernel reads.
- `B` is never state: not in the state vector, `regrid!`'s transfer or a
  checkpoint.
- EntropyEOS's inputs are undensitized; its warm starts are positional;
  take `|v|` from the returned rapidity; call the two levels only through
  `two_levels`; test flag words with `& … != 0`; an EOS wrapper forwards
  every interface method, the optional ones too; a case's entropy stays
  inside `srange`, or the recovery clamps it.
- A table reaches a device through `eos_on`, a case's through `case_on`; a struct that
  carries it into a kernel needs an `Adapt` rule; a kernel's arguments stay under 32 KiB
  together and 4096 bytes each.
- A new recovery site computes `B`, `E` and the undensitized variables as
  `· inv(√γ)`, and a test that steps an integrator itself wraps the
  stepping in `with_step_cache` to use the step cache.
- Convert SpacetimeMetrics' derivative index order once, in
  `src/metric.jl`; TreeGH stores `h_ab` as an offset.
- Every fill applies the complete outer boundary condition; never fill a
  potential without its hook.
- A regridded run's initial totals are `evolve!`'s `totals0`.
- The stage solver returns the `U` it solved for, before any limiter,
  writing only `E`.
- The atmosphere reset is both the stage and the step limiter.
- The explicit and implicit abscissae differ; write `t`-dependent boundary
  data so that `t` drops out.
- The right-hand side never mutates `u`; a potential's wall is an own
  point (TreeAMR 0.3), overwritten by every fill from the hook (`wall =
  :prescribed`), so the scheme never reads `u` there unfilled; `rhs!` moves
  it at the hook's rate.
- Every state is unified (TreeAMR's rule): `rhs!` unifies `du`, every other
  writer calls `unify_state!` after it wrote, a regrid gathers through
  `gather_state!`, and nothing settles a state before reading it; a
  potential's hook must be a `DirichletBoundary`, whose rate is known.
- Masks branch, never multiply.
- A kernel takes `(geom, patches)` beside `origins` and `spacings` and asks
  `point_position`; a weight or rate over the mesh reads `geometry_spacing`.
- A mapped kernel branches on `brick_block` and keeps the brick's arithmetic where it
  holds; a volume integral over the cells goes through `cell_weighted` (`Σ V hᴰ`); a
  cell's field is `cell_field` of `cell_𝔅`; a corner the brick does not read is
  `nothing` on its launch.
- A layout's unglued face is an outer face under the case's hooks; until AMR-21 a
  case with one declares its potential static. A potential's hook there writes an
  edge's circulation from the spacings the problem hands it.
- An adapter is a snapshot of its producer's prepared state.
- A kernel's sum over directions is written out, not `sum(ntuple(… Val(j) …))`.
- A script picks the integrator's partition from the state's array type.
- With neutrinos `P` carries state between steps: prepare it at chunk boundaries
  (`resume_neutrinos!`), never refresh it in a monitor.
- A Cartesian set a schedule is built for declares `components =
  set_components(…)`, a staggered set `chart_components(…)`; nothing by hand.
- A chart group is filled and unified as one: a state through `state_sets(p)`,
  `state_schedules(p)`, never member by member; beyond a kinked glue the staggered
  ghosts are the pass's (`kinked_ghosts!`), read only after it.
- A collective call is gated by the replicated forest or an agreed value, never by the
  rank's own blocks; a host diagnostic combines its sums over the ranks before a ratio.
- The CPU is a device (TreeAMR 0.4's PoCL): everything a kernel calls is device code; a
  claim between kernels or against the host is to rounding, a solve's to its tolerance;
  a CPU workgroup stays at 64 work-items or fewer (TreeAMR 0.4.1), which the tabulated
  stage solve needs.

Style, matching TreeAMR's, TreeHydro's and TreeGeneralizedHarmonic's,
since the packages are read together:

- 4-space indent, wrap at about 80–90 columns; `return` on the last line of
  any non-trivial function.
- KernelAbstractions for every kernel; callbacks and parameter structs are
  `isbits`; `Val`s for `D`, each `G`, the direction, the limiter and the
  solver; `@inbounds` *inside* `ntuple` closures, not outside.
- No float literals in `T`-generic code: `T(1//2)`, `oftype(x, 2)`.
- `T` as a leading positional argument defaulting to `Float64`, `backend`
  a keyword defaulting to `CPU()`; keyword-heavy drivers with no default for
  anything the caller must think about (`CODE.md`, "Precision and
  devices").
- StaticArrays for 3- and 4-tensors, as TreeGH does; `NTuple`s for state
  vectors, as TreeHydro does.
- Unicode in mathematical contexts; `ArgumentError`s say *why*.
- Docstrings are prose-first and point at `CODE.md`.
- Operator orders in TreeAMR's convention: the order is the stencil width
  (PointValue even, Conservative odd), exact to degree width − 1. Write
  "width w" in prose to avoid ambiguity.
- **Julia 1.13 is the floor** (`julia = "1.13"` in `[compat]`); the floor
  goes up when the older version is more than about 20% slower, and
  changing it is Erik's call. Do not add `VERSION` checks or shims for
  anything older (`CODE.md`, "Julia version").

Tests (`CODE.md`, "Tests"):

- **Testset names are claims**, each opening with a comment naming the
  failure mode it guards. Rates, drifts and iteration counts are asserted
  as numbers with tolerances.
- **Tests are small**: 1D up to 400 cells, 2D up to 128², 3D with `N = 8`
  blocks on a few roots; under about a minute a file. Studies at
  production size are scripts in `bin/` or `coupled/`, run as SimLaunch
  specs in `jobs/`.
- **A new testset goes in a tier** (TreeAMR's `TESTING.md`, "Assigning a
  test to a tier"). Unmarked is `quick`; the quick tier keeps every claim at
  its cheapest instance (one dimension, one float type, one formulation),
  and the other instances are `@tier :gate` (`@tier_each` for the
  iterations of a `for` testset); a long evolution or a convergence study
  at high resolution is `@tier :full`. A testset that does not fit its tier
  moves in the pull request that adds it. A run that several testsets
  read is made by `computed_once` inside the first of them, never by a
  top-level `const`, which would run it at include whatever the tier left
  out.
- **Every test file runs on its own after the helper files**: a definition
  that a second test file uses lives in `test/helpers/` (`TEST_HELPERS` in
  `test/test_groups.jl`, included first by every test process), never in a
  test file, and a new test file is listed in `TEST_FILES` with its weight
  and tier (the suite fails on an unlisted one). Check a file with
  `julia --project=test test/runtests.jl <file>`.
- **Run the local run before opening a pull request, and the gate before
  it is merged** ("Commands"). A pull request's CI runs only the quick tier
  on Linux; coverage and the gate tier on GitHub are the daily schedule's,
  on Linux too, and Markdown-only changes run nothing. So the local run is
  the only macOS and Metal run there is.

## Repository facts

- The remote is `github.com/eschnett/TreeGRRMHD.jl`; work reaches `main`
  through pull requests. Work on a branch `claude/<slug>` off `main`, and
  do not commit, push or merge without being asked.
- Commits in TreeAMR's style: implement, then measure, then record, with
  the measured numbers in the commit body.
- `.gitignore` is TreeHydro's: `Manifest.toml` everywhere, `bin/output/`,
  `docs/build/`, editor leftovers, `TODO.md`. No `Manifest.toml` is
  tracked.
- If Erik adds a `TODO.md`, it is his personal list: **do not modify it.**
- Sibling checkouts: `~/src/jl/TreeAMR` (the mesh; its `CODE.md` for the
  API and its sharp edges), `~/src/jl/TreeHydro` (the scheme, driver and
  test patterns this package inherits), `~/src/jl/TreeGeneralizedHarmonic`
  (the spacetime; its `CODE.md` and `notes/` for the formulation),
  `~/src/jl/EntropyEOS` (EOS and con2prim), `~/src/jl/SpacetimeMetrics`
  (analytic backgrounds), `~/src/jl/TreeMultiPatch` (the layouts of a
  forest of patches, their maps and atlases; a dependency since step 23),
  `~/src/jl/IMEXRungeKutta` (the time integrator;
  its `CODE.md` is the IMEX design; built in its own repository as the
  plan's steps 4a–4c, and like the others not edited from here).
  `~/src/jl/Con2Prim` is an abandoned prototype; do not depend on it.
