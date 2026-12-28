"""
    TreeGRRMHD

General-relativistic **resistive** magnetohydrodynamics on
[TreeAMR](https://github.com/eschnett/TreeAMR.jl): the Valencia matter
equations together with the full Maxwell equations and an Ohm's law, on a
cell-centered finite-volume scheme with the vector potential on edges, so
that `∇·B = 0` holds to round-off on every level and across every regrid.

TreeAMR supplies the mesh and contains no physics. The spacetime comes from
[TreeGeneralizedHarmonic](https://github.com/eschnett/TreeGeneralizedHarmonic.jl),
the equation of state and the one primitive recovery from
[EntropyEOS](https://github.com/eschnett/EntropyEOS.jl), the analytic
backgrounds from
[SpacetimeMetrics](https://github.com/eschnett/SpacetimeMetrics.jl), and the
time integrator, whose implicit stage this package solves itself, from
[IMEXRungeKutta](https://github.com/eschnett/IMEXRungeKutta.jl).
[TreeHydro](https://github.com/eschnett/TreeHydro.jl) is the Newtonian
rehearsal whose scheme, driver and conventions this package inherits.

Every driver takes the floating-point type it computes in as a leading
positional argument and the KernelAbstractions backend it runs on as a
keyword. Physics is validated in `Float64`; `Float32` is a device smoke
test.

*Status: built and validated through the seven rungs of `CODE.md`'s
validation ladder — the pointwise layers; the staggered scheme on the mesh
in 1D, 2D and 3D, on uniform and refined meshes; curved backgrounds; and
the TOV star, on the Cowling metric, coupled to TreeGeneralizedHarmonic,
magnetized and on a tabulated EOS.* Step 1: geometric units and the EOS adapter
([`GeometricEOS`](@ref)), the point metric ([`Metric3`](@ref)), the layouts
of the ten evolved cell variables and of the primitive set,
[`prim2con`](@ref) with the electromagnetic parts, and the 3+1 primitive
recovery around EntropyEOS's one `con2prim_safe` ([`con2prim_hydro`](@ref),
and [`con2prim_ideal`](@ref) as the stage solve's seed). Step 2: the metric
providers [`Flat`](@ref) and [`Analytic`](@ref), the stress-energy, Ohm's
law, the physical fluxes, the light-cone Riemann solvers, the UCT–HLL EMF
and the sources. Step 3: the implicit stage solve of Ohm's law,
[`solve_ohm_stage`](@ref), with its options and its result flags. Step 5:
the field sets ([`mhd_fields`](@ref)) — the matter at cells, `A` on edges,
`Φ̃` at vertices, `𝔅` on faces as the curl of `A` ([`curl_A!`](@ref)) —
the right-hand side ([`mhd_rhs!`](@ref)), the implicit stage over the mesh
([`ohm_solve!`](@ref)) and the reset ([`reset_atmosphere!`](@ref)) of
[`MHDProblem`](@ref), the chunked driver [`evolve!`](@ref) of an
[`MHDCase`](@ref), and the vacuum EM wave and the circularly polarized
Alfvén wave ([`em_wave_case`](@ref), [`alfven_wave_case`](@ref)). Step 6:
Dirichlet boundaries from a case's own solution ([`DirichletBoundary`](@ref)),
the reset's injection accounted as the step limiter ([`reset_step!`](@ref)),
and the discontinuous cases — Balsara's five shock tubes with Giacomazzo &
Rezzolla's exact plateaus ([`balsara_case`](@ref), [`BALSARA_EXACT`](@ref)),
the resistive tube ([`resistive_tube_case`](@ref)), Komissarov's current
sheet ([`current_sheet_case`](@ref)) and a blast into the atmosphere
([`atmosphere_tube_case`](@ref)). Step 7: the higher-order reconstructions PPM,
WENO-Z and MP5 beside PLM, the `∇·𝔅` monitor ([`max_div_B`](@ref)), cases
made from others by a change of geometry ([`extruded_case`](@ref),
[`turned_case`](@ref), [`oblique_case`](@ref)), and the multidimensional
cases — the cylindrical explosion, the magnetic rotor, the Orszag–Tang vortex
and the field loop ([`cylindrical_explosion_case`](@ref),
[`magnetic_rotor_case`](@ref), [`orszag_tang_case`](@ref),
[`field_loop_case`](@ref)). Step 8: both walls of a closed box prescribed
alike (TreeAMR's symmetric walls and relative hook), the refinement criterion ([`mhd_flags`](@ref)),
the regrid of every field set ([`regrid_state!`](@ref)), static and adaptive
meshes in [`evolve!`](@ref), and a pure gauge pulse
([`gauge_pulse_case`](@ref)).

See `CODE.md` in the package root for the design document — what each piece
is for and why it is that way — and `HISTORY.md` for how it was built.
"""
module TreeGRRMHD

using TreeAMR

using KernelAbstractions: Backend, CPU, allocate, get_backend, @kernel, @index, @Const
using StaticArrays: SArray, SMatrix, SVector

# Imported, not `using`d: EntropyEOS exports `prim2con`, `con2prim` and
# `evaluate`, and SpacetimeMetrics `metric`, all names this package's own
# 3+1 layer will use with other signatures (steps 1 and 2). Qualified
# access says which one is meant. `IRK.` follows TreeHydro, so that
# `init`/`solve!` read as the integrator's and not CommonSolve's.
import Adapt
import EntropyEOS
import HDF5 # loads TreeAMR's checkpoint extension; nothing here calls HDF5
import IMEXRungeKutta as IRK
import SpacetimeMetrics
import TreeMultiPatch

# Devices
export hostcopy
# Units and the EOS adapter
export EOSUnits, GeometricEOS, MSUN_DENSITY_CGS
# The point metric
export Metric3, flat_metric, ideal_E
# The variables
export NU, NP, NPRIM
# The conversions
export primitive_state, prim2con, con2prim_hydro, con2prim_ideal, guesses, cold_guesses,
       atmosphere_prim
# The geometry provider (step 23; "The mapped patch" in `CODE.md`)
export GeometryProvider, Cartesian, Mapped
public geometry_on, layout_scale, point_position, edge_chord, face_area, cell_volume,
       jacobian, inverse_jacobian, jacobian_det, handedness
# The metric providers
export MetricProvider, Flat, Analytic, MetricGradient, point_metric, metric_gradient
# The vertex metric of the coupling contract (step 10, round 2)
export VertexMetricSet, VertexMetric, SampledADM, metric_fallbacks
# The matter of the coupling contract (step 11)
export ADMMatter, adm_matter_set
# The start from data sampled at the vertices
export SamplePoints, sample_points, VertexSample, sample_case, cold_beta_state, sampled_case,
       sampled_state!, first_recovery, pressure_mismatch
# The pointwise physics
export stress_energy, T4_lower
export Conductivity, Vacuum, Constant, DensityProfile, IdealConductor, MagnetizationCutoff,
       conductivity, magnetization, ohm_current
export light_cone, physical_flux, riemann_flux, gauge_flux
export faraday_emf, uct_hll_emf, gauge_potential
export geometric_source, explicit_source, ampere_explicit_source, ampere_stiff_source,
       ampere_source, gauge_damping
# The implicit stage solve
export solve_ohm_stage, OhmStageOptions, OhmStageResult, ohm_E
export OHM_SIGMA_ZERO, OHM_IDEAL, OHM_FIXED_POINT, OHM_NEWTON, OHM_FALLBACK, OHM_IDEAL_SEED,
       OHM_BACKTRACKED, OHM_SWITCHED, OHM_REPAIRED
# The field sets and the scheme
export MHDFields, mhd_fields, evolved_sets, edge_centering, face_centering, curl_A!
export MHDProblem, mhd_rhs!, ohm_solve!, reset_atmosphere!, reset_step!, update_primitives!,
       update_fields!, boundary_at
export clear_tally!, ohm_tally, max_light_rate, conserved_totals, conserved_scales, max_div_B,
       with_step_cache
# The neutrinos (step 16): the Fermi integrals, the rates, the leakage
export fermi, NeutrinoRates, SpeciesRates, GrayRates, RJS96Rates, CompositionPoint, TabulatedRates,
       neutrino_rates, effective_rates, absorption_opacity
# The optical depth (step 17)
export OpticalDepth, OpacityEscape, opacities!, sweep!, converge!, depth_regrid_pairs,
       reset_depth!
# M0 (step 18)
export M0Leakage, NuEscape, initial_depth!, resume_neutrinos!, neutrino_totals, neutrino_tally,
       neutrino_luminosity, neutrino_outflow
# The driver and the cases
export MHDCase, recovery_options, exact_state, l1_errors, mhd_integrator, evolve!,
       DirichletBoundary, case_boundary, profile_1d
# Refinement
export mhd_flags, indicator_scales, regrid_state!
# Curved backgrounds (step 9)
export HoleInterior, InteriorTarget, paste_interior!, outside_l1, field_l1, charge_norms
export MichelFlow, michel_density, michel_state, wald_case, bondi_case, spinning_wald_case,
       kerr_schild_r
# The TOV star (step 10)
export Polytrope, TOVSolution, tov_solve, AbstractTOVMetric, TOVMetric, HarmonicTOVMetric,
       harmonic_chart, tov_density, TOVStar, tov_gas, tov_case,
       tov_boxes!, MovingStar, moving_metric, star_position, rest_mass_center, TOVModes,
       tov_radial_modes, tov_mode_velocity
export ColdBarotrope, cold_barotrope, hot_barotrope, barotrope_state, TOVComposition, composition_state,
       TabulatedTOVStar, tabulated_tov_case
# The magnetized TOV star (step 12)
export StellarDipole, stellar_dipole, exterior_dipole, dipole_potential, dipole_curl,
       ConfinedField, confined_field, MagnetizedTOVStar, magnetized_tov_case, cell_profile,
       field_diagnostics, field_drift,
       ohm_map, gather_profile
export em_wave_case, alfven_wave_case, alfven_period, alfven_speed
export YeWave, ye_advection_case
export shock_gas, shock_tube_case, balsara_case, BALSARA, BALSARA_EXACT, BALSARA_PLATEAUS,
       plateau_state,
       plateau_error, resistive_tube_case,
       current_sheet_case, atmosphere_tube_case
export turned_case, extruded_case, oblique_case, TurnedFields, TurnedPotential, ObliqueFields,
       ObliquePotential
export cylindrical_explosion_case, magnetic_rotor_case, orszag_tang_case, field_loop_case,
       explosion_gas, gauge_pulse_case

# Running over MPI ranks ("Running distributed" in `CODE.md`)
export rank_reduce, rank_sum!, agree_any, agree_refusal, isroot, gather_cells
# Checkpoints
export save_run, load_run, restore_run!, checkpoint_recipe, check_recipe

# The verbs a script that owns the time loop calls (step 10; "The coupling contract" in
# `CODE.md`): public, not exported, so that loading TreeGH beside this package, whose verbs
# have the same names, makes nothing ambiguous.
public prepare!, rhs!, stage_solve!, stage_limit!, step_limit!, max_rate, initial_state!,
       chunk_count, default_cfl, central_density, rebuild, vertex_metric!, regrid_pairs,
       flags, unify_state!, gather_state!, wall_rates!, state_sets, state_schedules,
       chart_components, chart_group, grouped

include("precision.jl")
include("device.jl")
include("units.jl")
include("metric3.jl")
include("variables.jl")
include("prim2con.jl")
include("con2prim.jl")
include("metric.jl")
include("geometry.jl")
include("tov.jl")
include("tov_harmonic.jl")
include("tov_table.jl")
include("tov_pulsation.jl")
include("stress_energy.jl")
include("ohm.jl")
include("flux.jl")
include("riemann.jl")
include("emf.jl")
include("sources.jl")
include("stage_solve.jl")
include("fieldsets.jl")
include("curl.jl")
include("reconstruction.jl")
include("evolution.jl")
include("kinked.jl")
include("distributed.jl")
include("driver.jl")
include("checkpoint.jl")
include("refinement.jl")
include("vertex_metric.jl")
include("adm_matter.jl")
include("interior.jl")
include("cases/em_wave.jl")
include("cases/ye_advection.jl")
include("cases/alfven_wave.jl")
include("cases/shocktubes.jl")
include("cases/geometry.jl")
include("cases/multid.jl")
include("cases/gauge.jl")
include("cases/kerr_schild.jl")
include("cases/moving_star.jl")
include("cases/tov.jl")
include("cases/magnetized_tov.jl")
include("cases/tabulated_tov.jl")
include("sampled_start.jl")
include("field_diagnostics.jl")
include("neutrinos/fermi.jl")
include("neutrinos/rates.jl")
include("neutrinos/leakage.jl")
include("neutrinos/optical_depth.jl")
include("neutrinos/m0.jl")

end # module TreeGRRMHD
