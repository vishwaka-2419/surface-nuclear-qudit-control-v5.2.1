# Requirements for coherent control of a single-atom nuclear-spin qudit

**Version 5.3.1 — code and data of the revised manuscript (Scientific Reports, submission 514935a3-102f-4ba6-b185-28d3dd97c4b1)**

Research code, numerical data, optimized pulse coefficients, figures and reproducibility instructions for the computational study by **Aishwarya Vishwakarma**, Department of Quantum Matter Physics, University of Geneva.

The study models coherent control of the `I = 7/2` nucleus of a single 49Ti atom on the oxygen-top site of two-monolayer MgO/Ag(100), using the full 16-level electron–nuclear Hamiltonian with published parameters. The results are model calculations, not measurements of an operating device. The scientific assumptions and limitations are summarized in `docs/CLAIMS_AND_LIMITATIONS.md`.

Version 5.3.1 preserves the archived scientific results of versions 5.2.1 and 5.3.0 and adds documented independent recalculations and corrections to their interpretation. The 39 original v5.2.1 pulse archives and their validation records are retained. `RELEASE_NOTES.md` lists the additions. Manuscript prose and paper PDFs are not part of this repository.

## Start here

1. Install the Python dependencies below.
2. Run `python scripts/check_release.py` to verify the frozen archive before regenerating files.
3. Run `python -m pytest -q` for the assertion tests.
4. Regenerate the figures and tables from the supplied results, or independently propagate a saved pulse, using the commands below.

## What the paper shows

All fidelities are average gate fidelities for the rotation `G = exp(-i π/2 I_y)` of the eight nuclear levels. Levels of validation: L1 rotating-wave design grid, L2 real waveform in the eight levels of each electron state, L3 = L2 plus the second-order term of electron-mediated drives, L4 complete 16-level propagation with leakage counted as error. `results/key_results_summary.csv` and `manuscript/generated/table_fidelities.tex` hold the numbers quoted in the article.

1. **One multitone pulse rotates all eight levels.** For a direct nuclear drive and an electron that keeps its state, optimized 12-µs pulses reach 99.9993 % (7 tones, electron prepared) and 99.993–99.996 % (14 tones, electron state unknown) at 1.03, 1.35, 1.6 and 1.714 T (L4). For the chosen narrowband resonant implementation, all 127 nonempty tone subsets were tested. The best six-tone pulse reached 64.1 %. A disconnected-link approximation gives a 64.1 % bound when an outer transition is not driven; weak off-resonant couplings break that approximation, so this is not a general proof that fewer carriers cannot implement the gate. The gate can be shortened to 1.5 µs (7 tones) or 3 µs (14 tones) at 1.6 T with an error below 10⁻³ if the amplitude grows in proportion. The particular nearest-neighbour Givens factorization examined uses 28 rotations and 36.7 µs of ideal rectangular-pulse time at the stated amplitude bound; this is not a lower bound over all single-tone protocols.
2. **A reusable pulse must work at any start time.** A pulse replayed at another time keeps its resonant couplings but changes the phases of its off-resonant ones. Where the two combs nearly coincide (1.35 T) the pulse designed for one start time falls to 45 %. Pulses trained on sixteen start times drawn from 0–100 ms keep 99.96 % (14 tones) and 99.98 % (7 tones) at 1.6 T on 48 unseen start times, 99.79 % at 1.03 T and 99.87 % at 1.714 T, and 82 % at 1.35 T. These are finite samples, not guaranteed bounds.
3. **Driving the nucleus through the electron.** An RF field that acts on the electron tilts the electron spin; the transverse hyperfine field drives the nucleus at the rate `(A_t/2ν_e) Ω_e` and the reduced longitudinal field shifts every nuclear line by `Δf ≈ A_z⟨b_e²⟩/4ν_e²`, with `b_e(t)` the instantaneous electron transverse coefficient (9–24 kHz for the 12-µs gates). A pulse designed without the shift reaches 11–18 % in the complete model although the electron returns to its state. Moving the tones by the predicted shift and designing with the second-order model restores 99.87–99.997 % (L4). A 60-µs gate at a five times lower amplitude still needs tracking (93.6 % without, 99.99997 % with).
4. **Calibration and the tip field.** For a rectangular collective rotation, a small uniform detuning `δ` of the comb gives `1 − F ≈ (448/3)(δT)²`: 0.22 kHz for 10⁻³ at 12 µs. The tip field acts on the electron only; it tilts the electron spin by 0.61° and lowers all nuclear lines by `(A_z/2)(1 − cos θ₀) = 3.6 kHz`. A change of the tip field moves the lines by 0.10 kHz per mT at a tip-field angle of 5°, 23 times less than the external field, and by 14 kHz per mT at 80°. A 48-µs robust pulse keeps 99.3 % at the worst corner of ±0.1 mT, ±2 kHz, ±3 % and tolerates ±10 mT of tip field.
5. **Electron spin flips set the hardest requirement.** With the reported electron lifetime of 100 ns and thermal population at 0.4 K the fidelity is 12 %. A sufficient bound gives `p_e ≤ 8.5×10⁻⁵` for an error of 1 % (12 µs, τ_c = 0.1 µs), or τ_c ≳ 0.2 ms at thermal population.
6. **Tunnelling current, relaxation and dephasing.** The specified equal-weight electron-scattering model gives a nuclear-label-change probability of at most 4.9×10⁻⁶ per electron flip. An illustrative symmetric adjacent-level relaxation model normalized to the measured 5.3-s edge-state lifetime adds 6×10⁻⁶ to the gate error; one measured lifetime does not bound all relaxation channels or the full qudit rate matrix. Pure dephasing is stated as a requirement (coherence time above 11 ms for magnetic noise, 1.2 ms for noise of the electric-field gradient).

## Installation

Use Python 3.11 or later.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-tested.txt
python -m pip install -e .
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
```

On Windows, activate the virtual environment with the equivalent command for the selected shell. `requirements-tested.txt` specifies dependency ranges; `provenance/environment_v530.json` records the versions used for the calculations added in version 5.3.0, and `provenance/historical/` those of earlier versions.

## Verify the archive and tests

```bash
python scripts/check_release.py
python -m pytest -q
```

The release checker validates required files, completed pulse metadata, finite coefficient arrays, figure representations, JSON readability and the SHA-256 manifest. After intentionally regenerating files their byte hashes may change; use `python scripts/check_release.py --content-only` for a regenerated tree. `python scripts/write_manifest.py` writes a new manifest for a deliberately new release.

If using the split Supplementary Software 1 and Supplementary Data 1 bundles, extract Data 1 into the same repository root as Software 1 before plotting or running the full release checks.

## Regenerate figures, tables and numerical macros

The supplied `results/` files are sufficient; no pulse optimization is required.

```bash
python scripts/build_figures_tables.py          # everything
python scripts/build_tables.py                  # macros and tables only
python scripts/build_figures.py --only fig2,fig5
```

`build_tables.py` writes `manuscript/generated/numbers.tex` (137 inherited numerical macros, plus any explicitly added validation macros), `manuscript/generated/table_fidelities.tex`, the tables of the Supplementary Information in `supplement/generated/`, `results/key_results_summary.csv` and `results/error_budget.csv`. `build_figures.py` writes `figures/` (PDF, PNG, SVG; EPS for the six main figures) and the plotted data in `figure_data/`; `provenance/figure_manifest.csv` maps each figure to its source files. All figures share one style module, `scripts/figstyle.py`.

## Independently verify a saved pulse

```bash
python scripts/verify_pulse.py nominal_N_B1.6_dual
python scripts/verify_pulse.py composable_N_B1.6_dual --start-time-us 769.615835
python scripts/verify_pulse.py tracked_electron_B1.6_single --full-step-us 0.000025
```

These commands propagate archived waveforms without re-optimizing them and write reports to `verification/`.

## Repeat the numerical studies

`docs/REPRODUCING.md` gives the ordered recipe. The v5.3.0 studies are listed below. Some read archived controls; the pulse-configuration, other-tip-angle and slow-gate studies perform new optimizations:

| Script | Content | Main outputs in `results/` |
|---|---|---|
| `tip_field_study.py` | sensitivities of the fourteen lines, tilt formula, frozen-pulse scans against the tip field and its angle, tip-field noise, pulses optimized for other tip angles | `tip_field_sensitivity.json`, `tip_field_scans.csv`, `tip_field_noise.csv`, `tip_field_angle_check.csv` |
| `pulse_configuration_study.py` | all subsets of the tones, gate duration, single-tone factorization, hyperfine-modulation drive, published parameter values | `tone_number_study.json`, `gate_duration_study.csv`, `single_tone_decomposition.json`, `hyperfine_drive_study.json`, `published_parameters_check.json` |
| `slow_tracked_study.py` | 60-µs gate driven through the electron | `slow_gate_study_electron_T60.json` and the two pulse records |
| `calibration_scans.py` | frozen-pulse scans against amplitude, field, hyperfine and quadrupole errors on grids that resolve the minimum (L2, selected points at L4) | `calibration_scans_L2.csv`, `calibration_scan_summary.json` |
| `transfer_function_study.py` | random amplitude and phase errors per tone, delay, amplitude tilt | `transfer_function_study.csv`, `transfer_function_summary.json` |
| `relaxation_study.py` | probability that an electron flip changes the nuclear state, rate model, relaxation during the gate | `relaxation_study.json`, `relaxation_channel.csv` |

Fresh optimization takes hours, and floating-point or library differences can change the trajectory of a finite-budget optimizer. The archived coefficient arrays are the exact controls used for the reported results.

## Export coefficient waveforms

```bash
python scripts/export_waveform.py tracked_electron_B1.6_single --output exports/nuclear_gate.csv
```

The output CSV contains time in microseconds and the real Hamiltonian coefficient in MHz. These are not calibrated instrument voltages. `docs/EXPERIMENTAL_CALIBRATION.md` and `configs/experimental_interface.json` describe the quantities required for a physical implementation.

## Selected checks added in version 5.3.1

`python scripts/revision_validation_study.py --workers 2` repeats only the three headline short-duration cases and one six-tone case using the original finite budgets and seeds, saves both candidates and the selected controls, and validates the selected controls at L2 and two L4 step sizes. These are independent recalculations, not recovered originals. The original scan records are preserved.

`python scripts/phase_sequence_check.py` evaluates one specified two-pulse phase-error example. Static phase references cancel from basis-state population experiments under the stated conditions; this does not correct a general externally referenced coherent target. See `results/revision_phase_sequence_check.json`.

## Units and conventions

Energy divided by Planck's constant is in MHz; time is in microseconds; magnetic field is in tesla. Evolution is `exp(-2πi H t)`. The positive nuclear Zeeman coefficient is `gamma = -g_N μ_N/h`. The reference parameter set is `extended.nominal_parameters()`. The tip field acts on the electron only (`Parameters.tip_nuclear = 0`); a non-zero value lets a fraction of it act on the nucleus as a real field.

The waveform envelope `a_j` is a raw coefficient in nuclear-equivalent field units. For the electron-mediated operator, the resonant electron-tone Rabi amplitude is `Ω_j = (μ_B g_t/γ_N)|a_j|`, whereas the instantaneous transverse coefficient is `b_e(t) = (μ_B g_t/γ_N)u(t)`. For the retained nominal parameters the factor is 9744.246: raw bounds of 50 and 10 kHz imply electron-tone bounds of 487.2 and 97.44 MHz. The optimized pulses use much less. The effective nuclear collective-rotation coefficient is `(A_t/2ν_e)Ω_j`, and a specific pair's Rabi frequency is `2|D_mn a_j|`. Legacy result keys called `rms_electron_rabi_MHz` store the RMS of `b_e(t)`, not a resonant Rabi frequency of the multitone waveform; they are retained for data compatibility.

The historical studies retain `γ_N = 2.3987212125997144 MHz/T` as a nominal model parameter. It is not the value implied by Stone's tabulated 49Ti moment, `−1.10417(1) μ_N`, which gives `|γ_N| = 2.404753950713843 MHz/T` with the package's nuclear-magneton conversion. The separately archived `revision_tabulated_gamma_single` and `revision_tabulated_gamma_dual` controls use that documented value with recalibrated carriers and unchanged nominal 12-µs envelopes at 1.6 T. Their full-model fidelities are 0.99999273 and 0.99995005. This targeted sensitivity check does not replace the original parameter scans. See `results/revision_tabulated_gamma_check.json` and `scripts/tabulated_gamma_study.py`.

Tone frequencies define the frame of the shift-tracked targets. A pulse start time specifies when the envelope begins while the tones continue to run from laboratory time zero. The parameter set is a composite from different atoms; source uncertainty and residual calibration error are distinct.

## Directory map

| Path | Content |
|---|---|
| `src/qudit_control/` | Hamiltonian, spline controls, second-order model, independent propagators, noise channels and requirements; new in 5.3.0: `sensitivity.py`, `scenarios.py`, `relaxation.py`, `decompose.py` |
| `scripts/` | Study drivers, figure and table generation, pulse verification, waveform export and release checks |
| `results/` | Numerical results, scan records, optimizer metadata and `pulses/*.npz` coefficient arrays |
| `figure_data/` | Data plotted in each figure |
| `figures/` | Figures 1–6 of the article (`fig*`) and Supplementary Figures (`sfig_*`) |
| `manuscript/generated/` | Numerical macros and Table 1 of the article |
| `supplement/generated/` | Tables of the Supplementary Information |
| `tests/` | Algebra, signs, frames, gradients, fidelity, channel and propagation checks; `test_revision.py` covers the additions of 5.3.0 |
| `configs/` | Experimental calibration interface |
| `docs/` | Claims and limits, numerical findings, calibration and reproduction instructions |
| `provenance/` | Verification records, environment, figure manifest and historical records |

## Citation and licence

`CITATION.cff` supplies the author, title and version. The source code is licensed under MIT (`LICENSE`) and the numerical data and generated figures under CC BY 4.0 (`LICENSE_DATA.md`); `LICENSE_NOTICE.md` defines their scope. `release_metadata.json` records the publication status. No new DOI is claimed before the version 5.3.1 records are published; the previous version’s DOIs do not contain all revision calculations.

AI assistance is disclosed in the manuscript Methods and in `docs/AI_ASSISTANCE.md`. The author is responsible for the scientific claims, code and interpretation.
