# Reproducing the scientific results

## Three distinct routes

1. **Regenerate the reported figures and tables from archived numerical results.** This is the fastest complete route for inspecting the paper. Run `python scripts/build_figures_tables.py` (a wrapper around `build_tables.py` and `build_figures.py`).
2. **Independently propagate an archived pulse.** Use `scripts/verify_pulse.py`. It preserves the archived results and writes fresh checks to `verification/`.
3. **Repeat the finite-budget optimizations and numerical studies.** Use the ordered recipe below in a separate working copy. This route is computationally expensive and may produce different finite-budget candidates on another numerical stack.

The exact controls for the main isolated, composable, robust, hyperfine, published-parameter and slow-gate studies are archived in `results/pulses/*.npz`. The original v5.3.0 tone-number and duration sweeps retained summaries but not coefficient arrays. Version 5.3.1 preserves that distinction and supplies separately named, independently recalculated controls for the three headline short-duration cases and one six-tone case. All future runs of those sweeps now save their fitted arrays and complete metadata. Their associated JSON records contain model parameters, objectives, seeds, iteration budgets, histories, stopping messages and, where relevant, warm-start names and training start times. A completed run is not a certificate of global optimality.

## Environment

Install the dependencies described in the root README. The historical numerical environments are recorded under `provenance/historical/`; the independent v5.2.1 audit environment is `provenance/audit_environment_v521.json`, and the environments of the later calculations are `provenance/environment_v530.json` and `provenance/environment_v531.json`. Compare physical outputs such as fidelity and integration-step convergence. Exact optimizer trajectories, timing measurements, PDF metadata and file bytes can vary across environments.

## Fresh study recipe

Use a new copy of the repository, and preserve the supplied numerical results before running studies that write to `results/`:

```bash
mv results results_archived
mkdir -p results/pulses
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
```

The commands below are ordered so that required warm starts and input results exist. Some drivers skip jobs whose result JSON already exists; a clean results directory matters for a fresh run.

```bash
python scripts/analytical_study.py
python scripts/source_uncertainty_scan.py
python scripts/run_control_study.py --group nominal --workers 2
python scripts/run_control_study.py --group robust --workers 2
python scripts/refine_robust.py
python scripts/validate_new_controls.py
python scripts/operator_convergence.py
python scripts/evaluate_robust.py
python scripts/open_system_study.py
python scripts/virtual_shift_study.py
python scripts/stark_aware_study.py
python scripts/stark_tracking_study.py
python scripts/tracked_robustness.py
python scripts/start_time_study.py
python scripts/composable_study.py --tmax 10 --ntrain 8 --ntest 24 --prefix window
python scripts/composable_study.py
```

### Preserve the first 1.03 T pass and perform the continuation

The final reported 1.03 T composable pulse used a second run of up to 600 iterations. Preserve the first-pass pulse, metadata and validation record under the archived naming convention, then use that pulse as the continuation start:

```bash
cp results/composable_N_B1.03_dual.json results/composable_N_B1.03_dual_pass1.json
cp results/pulses/composable_N_B1.03_dual.npz results/pulses/composable_N_B1.03_dual_pass1.npz
cp results/validation_composable_N_B1.03_dual.json results/validation_composable_N_B1.03_dual_pass1.json
python scripts/composable_study.py --cases N_B1.03_dual --warm composable_N_B1.03_dual_pass1 --maxiter 600
```

The archived final metadata records `warm_start = composable_N_B1.03_dual_pass1`. The first-pass result is retained to show the improvement and the finite-search character of the result.

### Perform the refined 1.6 T study

The supplemental comparison uses 24 training start times and a budget of 1200 iterations, starting from the 16-start-time composable pulse:

```bash
python scripts/composable_study.py --cases N_B1.6_dual --prefix refined --ntrain 24 --maxiter 1200 --warm composable_N_B1.6_dual
```

This produces `refined_N_B1.6_dual` and its validation file, used in the composable-pulse table. The archived run stopped after 642 iterations; the budget is not a promise that a fresh run will take the same number of iterations.

### Finish the numerical studies and generated artifacts

```bash
python scripts/wide_scan.py
python scripts/residual_order_check.py
python scripts/diagonal_frame_study.py
python scripts/dimension_study.py
python scripts/comb_spectrum.py
python scripts/export_waveform.py nominal_N_B1.6_dual --output results/example_waveform.csv --step-us 0.001
```

### Studies added in version 5.3.0

These study drivers are mutually independent after the earlier controls exist; some read archived pulses and others perform new optimizations. Approximate run times on one core are given in brackets.

```bash
python scripts/tip_field_study.py                 # sensitivities, tip-field scans, noise, other tip angles [25 min]
python scripts/relaxation_study.py                # electron-flip probabilities, rate model, relaxation channel [1 min]
python scripts/pulse_configuration_study.py --parts a,c,d,e   # tone subsets, single-tone factorization, hyperfine drive, published parameters [35 min]
python scripts/pulse_configuration_study.py --parts b   # gate duration [25 min]
python scripts/slow_tracked_study.py              # 60-us gate driven through the electron [15 min]
python scripts/calibration_scans.py --workers 1   # frozen-pulse scans at L2 with L4 check points [75 min]
python scripts/transfer_function_study.py --workers 1   # response of the RF line [40 min]
```

### Recalculate the selected revision checks

To recreate the separate v5.3.1 verification records after the original inputs exist:

```bash
python scripts/revision_validation_study.py --workers 2
python scripts/phase_sequence_check.py
python scripts/tabulated_gamma_study.py
```

The selected-study driver compares with the preserved scalar scans in `results_archived/` when that folder exists; otherwise it uses the supplied scans in `results/`. An explicit original comparison folder can be supplied with `--reference-results PATH`. This keeps a fresh whole-study run from treating its newly generated scans as the original scan values. The driver skips a case whose validation record already exists. To deliberately repeat it, remove only its `results/validation_revision_*.json` record in a separate working copy. The saved names contain `revision_`; none of these controls is represented as the missing original v5.3.0 scan waveform.

### Regenerate figures and tables, test and check

```bash
python scripts/build_figures_tables.py
python -m pytest -q
python scripts/check_release.py --content-only
```

The waveform-export command recreates the nominal 1.6 T example waveform and envelope files. These are Hamiltonian coefficients rather than calibrated control voltages.

This ordered recipe documents the study settings represented in the archive, including the continuation and refinement. It was checked against the source interfaces and archived metadata; the complete expensive optimization campaign was not repeated while preparing the public package. Historical audit timing and environment reports are evidence from their recorded runs and are not recreated by these commands.

## Validation labels

- **L1:** rotating-wave design mesh.
- **L2:** independent adaptive propagation of the real waveform in projected branches.
- **L3:** real-waveform propagation including the second-order term of drives that act on the electron.
- **L4:** full 16-level electron–nuclear propagation, with leakage counted as error.

Start-time scans use L1 to select candidate low-fidelity starts, then re-propagate selected points at the stated higher levels. Full-model sequence validation composes complete 16-level propagators before extracting the final return blocks. Finite start-time samples and the listed sequences do not establish a uniform guarantee over all possible timings or sequence lengths.

## Integrity after regeneration

The supplied `MANIFEST.sha256` belongs to the frozen release. Regeneration intentionally changes files, so a frozen-manifest check can fail even when physical values agree. Use the original copy to verify the archive, use `--content-only` on a regenerated working tree, and compare numerical outputs with their stated precision and convergence tests. Create a new manifest only for a deliberately new release (`python scripts/write_manifest.py`).
