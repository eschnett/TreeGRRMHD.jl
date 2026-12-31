# TreeGRRMHD implementation plan: a neutron star binary

For the sessions that implement the way to a binary neutron star inspiral, one
step at a time. The **design** is `CODE.md`, "A moving star" and "Binary neutron
stars from FUKA": read both first, in full; they are authoritative. The choices
listed at their end, "Working decisions", hold until a measurement speaks against
one; a step that produces such evidence stops and brings it to Erik, who settles it. This file is only the work
breakdown. `CLAUDE.md` has the mechanics. When the last step is done, the steps
move to `HISTORY.md`, "The steps of the plan", and this file is deleted.

The numbering continues the earlier plans' (steps 0–32, `HISTORY.md`).

**Contents**

- [Ground rules, every step](#ground-rules-every-step)
- [State](#state)
- [Order](#order)
- [Step 33 — `H ≡ 0` for a star on the ball](#step-33--h--0-for-a-star-on-the-ball)
- [Step 34 — The star at rest under `H ≡ 0` (9a)](#step-34--the-star-at-rest-under-h--0-9a)
- [Step 35 — The harmonic chart and the boosted star](#step-35--the-harmonic-chart-and-the-boosted-star)
- [Step 36 — The moving star (9b, 9c)](#step-36--the-moving-star-9b-9c)
- [Step 37 — The start from samples (9e, 9d)](#step-37--the-start-from-samples-9e-9d)
- [Step 38 — The coupled code on an H200](#step-38--the-coupled-code-on-an-h200)
- [Step 39 — The binary at `t = 0`](#step-39--the-binary-at-t--0)
- [Step 40 — The smoke test](#step-40--the-smoke-test)
- [Step 41 — The quarter ball](#step-41--the-quarter-ball)
- [Step 42 — What the target run needs](#step-42--what-the-target-run-needs)

## Ground rules, every step

- Read `CLAUDE.md`, this section and the step, then the `CODE.md` sections the
  step names and "Sharp edges".
- **Do not commit, push or merge without being asked.** Work on a branch
  `claude/<slug>`.
- **Never edit a sibling checkout.** The one exception is TreeGH's gauge, which
  is tried in a branch and worktree of TreeGH (Erik, 2026-11-30); what is kept
  goes to Erik as a request or a pull request.
- **Every existing run is unchanged**: the frozen gauge, the isotropic chart and
  the star at rest stay the defaults.
- **A cluster job that is not a gate or full-tier run needs Erik's answer**, with
  its cost, each time.
- Tests are small and go in a tier; studies are scripts with specs in `jobs/`.
- A claim missed is reported as missed.

## State

Steps 33–36 and 38–40 are done; of 37, 9e's start is built and tested but has not been
evolved against 9c, and 9d has not run; of 38, the coupled suite's device tests have not run
on CUDA (the binary has). 41 and 42 are next. The results are in `CODE.md`, "Working
decisions" and "The path to the first binary", and in `HISTORY.md`.

## Order

Steps 33 and 35 are independent. 34 needs 33; 36 needs 33 and 35; 37 needs 35;
38 needs 33. 39 needs 37, and its script's device part 38. 40 needs 34, 36, 38
and 39. 41 is independent of 33–40 and comes before the target. 42 is planned in
detail after 40.

## Step 33 — `H ≡ 0` for a star on the ball

`CODE.md`, "The gauge".

- **TreeGH** (eschnett/TreeGeneralizedHarmonic.jl#61): `GHCase(…; gauge_source,
  momentum = :gauge)` for a single background, on a brick and on a ball, with
  the outer hook's `Π` under the case's source.
- **`coupled/`**: `problems(…; gauge)` and the study's `gauge` option; the
  central lapse and the half-density radius in the series.

**Accept:** `C_a` at `t = 0` converges at TreeGH's order on a brick and on a
ball. `gauge = :frozen` gives the runs of before. With a TreeGH that lacks GH-12
the new gauge refuses, and says why.

## Step 34 — The star at rest under `H ≡ 0` (9a)

Four runs to 1000 M: `R = 96` and 400, `h = 0.6` and 0.375, against P6's frozen
runs. **Cluster:** about 65 node-hours on Symmetry's AMD nodes, or a few
GPU-hours after step 38.

**Accept:** 9a's claims. The outer boundary is stable and convergent at both
radii: `ℋ` and `ℳ` outside the star bounded to 1000 M, and falling from `h = 0.6`
to 0.375 in every window P6 used, at its frozen control's rates or better (which
P6 itself measured at 1.9–2.4 for `ℋ` and down to 1.3 for `ℳ`); which of the two radii does
better is recorded. With `cfl` doubled at `h = 0.6`, to 200 M, the same
star, or a record of what fails.

## Step 35 — The harmonic chart and the boosted star

`src/tov.jl`, `src/cases/tov.jl`, their device rules, a test file. No TreeGH.

**Accept:** `□x^a = 0` to the table's accuracy inside, across the surface and
outside, with the isotropic chart as the counterexample. Both charts have one
radius, mass and rest mass. On the exact moving metric the matter's right-hand
side converges to the exact rate, and the centre of rest mass follows
`offset + v t`.

## Step 36 — The moving star (9b, 9c)

The coupled script takes the chart, the velocity and the offset; the series
gains the centre of rest mass. 9b is a testset of the coupled suite.
**Cluster:** 9b's control and 9c at two resolutions, 100 M each, and the
diagonal at the coarser: about 21 node-hours.

**Accept:** 9b's and 9c's claims.

## Step 37 — The start from samples (9e, 9d)

`src/`'s start from vertex samples, without FUKA (`CODE.md`, "The matter from
the samples", "The sample"), and 9e and 9d through it. **Cluster:** 9e and 9d as
9c.

**Accept:** "Tests of the start", the package's part; 9e against 9c to the
sampling's order; 9d's record.

## Step 38 — The coupled code on an H200

A CUDA environment for `coupled/`, a spec, `coupled/device_tests.jl` on CUDA,
and `Mv`'s boundary by the provider's device form if passing it by value is
slow. **Cluster:** an hour of one H200.

**Accept:** the suite's device testsets pass at both types; 9a's star to 100 M
on an H200 agrees with the CPU's; its time a step and memory a cell replace the
estimates in "The path to the first binary".

## Step 39 — The binary at `t = 0`

`bns/`: the environment, `start.jl`, the far field and the blend, the two
stars' boxes.

**Accept:** "Tests of the start", the FUKA part; the constraints at `t = 0` at
`N = 10`, 12 and 16 by region, converging until FUKA's truncation.

## Step 40 — The smoke test

`bns/bns.jl` to 300 M at `R = 400`. **Cluster:** about 2 GPU-hours.

**Accept:** `CODE.md`, "The path to the first binary", 4.

## Step 41 — The quarter ball

`CODE.md`, "Every patch: symmetric balls": the scratch sets' components, the
mirrors and turns in this package's forests.

**Accept:** a reduced run is the full one's restriction to rounding, in the
suite; the smoke test's start on the quarter against the full ball.

## Step 42 — What the target run needs

First, whether the shells graded to `R = 4500` are stable and what they reflect: a
pulse of the inspiral's and one of the merger's wavelength through them, without
matter, at two resolutions. It can run any time after step 33.

To be planned after step 40: the falling atmosphere, the stars' tracks, the
neutrinos switched on in mid-run, `Ψ₄`, the gauge of the remnant, and the
run's checkpoints and chain of jobs.
