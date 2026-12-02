# Version 5.3.1 — corrected revision release candidate

Publication status and identifiers are recorded in `release_metadata.json`. This
package does not claim that the new version has already been published on Zenodo.

## Scientific and numerical corrections

- Distinguish raw waveform envelopes `a_j`, projected nuclear rotation coefficients,
  electron single-tone Rabi amplitudes `Ω_j`, and instantaneous transverse coefficient
  `b_e(t)`. The raw 50/10-kHz envelope bounds correspond to 487.2/97.44-MHz electron-tone
  bounds. The optimized waveform amplitudes and archived fidelities are unchanged.
- Restrict the missing-tone bound to the disconnected-link approximation; restrict
  the detuning coefficient to the rectangular collective-rotation reference model;
  describe the 28-rotation construction as one factorization, not a universal minimum.
- Distinguish fixed-target gate fidelity from the branch-dependent tone-reference
  fidelity. The latter is not physical correction of an arbitrary coherent input.
- State that the 5.3-s edge lifetime only normalizes an illustrative ladder-rate model;
  it does not determine or bound the entire qudit relaxation generator.
- Identify the historical gamma as a retained nominal parameter rather than the
  value implied by Stone's tabulated 49Ti magnetic moment. The historical data key
  `bulk_coefficient` is retained for compatibility; figure/table labels say retained nominal.

## New, separately identified checks

- Repeat three headline short-duration cases and one six-tone case with the original
  two seeds and budgets; archive all eight candidates and four selected waveforms.
  Validate the selected controls at L2 and L4 with 100/50-ps steps. The original scan
  files remain unchanged. These are independent recalculations, not recovered originals.
- A specified two-pulse L2 example illustrates static-phase reference cancellation
  for basis-state populations and its failure when phases change between pulses.
- At the documented gamma, two separately archived 1.6-T nominal controls retain
  their raw envelope arrays and use recalibrated carriers, with no reoptimization.
  L2 and L4 agree; L4 fidelities are 0.99999273 (7 tones) and 0.99995005 (14 tones).
- All future tone-number and duration sweeps save their fitted coefficient arrays
  and complete model/optimizer metadata.

## Reproducibility and presentation

- Fix the fresh-study recipe to run parts c, d and e as well as a and b.
- Preserve the figure layout, palette and style. Correct the disconnected-link label
  in Fig. 2, the `b_e` notation in Fig. 4, and the separately evaluated comparisons in
  Fig. 6. Both tip-noise values now include the coherent baseline; pulse durations and
  phase-reference conventions are explicit.
- Correct Fig. 1's quadrupole-sensitivity label and Supplementary Fig. 1's retained
  nominal nuclear-coefficient label without changing their archived plotted data.
- Add the previously selected MIT code licence and CC BY 4.0 data licence notice.
- Use release metadata rather than old-version DOIs in generated availability macros.
  The old identifiers remain explicitly associated with version 5.2.1 only.
- Numerical outputs from versions 5.2.1 and 5.3.0 are preserved except regenerated
  presentation summaries and the corrected Fig. 6 source data. No full optimization
  campaign or experiment was repeated.

---

# Version 5.3.0

Code and data of the revised manuscript (Scientific Reports, submission 514935a3-102f-4ba6-b185-28d3dd97c4b1). Everything archived in version 5.2.1 is unchanged: the 39 pulses, their validation records and the numbers derived from them are bit-identical, and all 40 numerical macros of the first submission are reproduced exactly by the new table generator. The additions answer questions raised in peer review.

## New calculations

- **Tip field** (`src/qudit_control/sensitivity.py`, `scripts/tip_field_study.py`). Derivatives of the fourteen exact transition frequencies with respect to every parameter; closed formula for the shift of the nuclear lines caused by the tilt of the electron spin, `(A_z/2)(1 - cos θ0)`, confirmed by the 16-level model to about 1 %; scans of frozen pulses against changes of the tip field and of its angle (L2; L4 for the electron-mediated pulse); averages over quasi-static tip-field noise; pulses optimized for tip-field angles of 0°, 10°, 20° and 40° as a check of the angle dependence. `Parameters.tip_nuclear` (default 0, inert) lets a fraction of the tip field act on the nucleus.
- **Number of tones, gate duration, single-tone alternative** (`scripts/pulse_configuration_study.py`, `src/qudit_control/decompose.py`). All 127 subsets of the seven tones re-optimized; analytic limit for a missing tone; durations from 1.5 to 24 µs for 7 tones (1.6 T) and 14 tones (1.6 and 1.35 T); factorization of the gate into rotations of neighbouring levels.
- **Hyperfine-modulation drive and published parameters** (same script). Drive operator `2 S_z I_x`; pulses re-optimized with the published central values `A_zz = 132.4 MHz`, `Q_zz = -2.9 MHz` of the single-atom resonance experiment.
- **Slower electron-mediated gate** (`scripts/slow_tracked_study.py`). 60-µs gate at a five times lower amplitude: design without the shift, tones moved only, and full tracked design, each at L3 and L4.
- **Calibration scans** (`scripts/calibration_scans.py`, `src/qudit_control/scenarios.py`). Frozen pulses propagated with the real waveform (L2) on grids that are dense near zero error, with selected points in the complete model (L4). These replace the 25-point L1 scans of the earlier figure.
- **Response of the RF line** (`scripts/transfer_function_study.py`). Random static amplitude and phase errors per tone, a pure delay and an amplitude tilt; for phase errors the fidelity is given in a fixed phase reference and in the reference defined by the tones.
- **Electron scattering and relaxation** (`src/qudit_control/relaxation.py`, `scripts/relaxation_study.py`). Probability that a flip of the electron spin changes the nuclear state, from the 16 eigenstates; golden-rule rate model normalized to the electron lifetime; nuclear relaxation during the gate as a Lindblad channel.

## Figures and tables

- All figures were redrawn with one style module (`scripts/figstyle.py`): six main figures (`fig1_platform` … `fig6_electron_budget`, also as EPS) and seventeen Supplementary Figures (`sfig_*`). Transparency is not used, so that the vector formats agree.
- `scripts/build_figures_tables.py` is now a wrapper around `scripts/build_tables.py` (macros, Table 1, Supplementary Tables, summary CSV files) and `scripts/build_figures.py`; both read the archive through `scripts/paper_data.py`.
- New summary files: `results/error_budget.csv` (data of Fig. 6c) and an extended `results/key_results_summary.csv`.

## Tests

`tests/test_revision.py` adds thirteen tests: tip-field formula against exact derivatives, signs of the field and hyperfine sensitivities, the detuning-law coefficient, the hyperfine-modulation operator, tone subsets and their gradient, frozen-pulse scenarios, static tone phases as a change of frame, electron-flip probabilities and their leading order, normalization of the rate model, the relaxation channel, the block limit for missing tones and the factorization into two-level rotations.

## Corrections

- The summary of the slow-gate study is written to `results/slow_gate_study_electron_T60.json`. In the first run it was written under the name of the pulse record `slow_tracked_electron_T60.json`; the pulse record was restored from the summary (configuration, tone offsets and design log), and its coefficient array reproduces the archived fidelity.
- Six-tone pulses: the optimized pulses exceed the block limit slightly (by 2×10⁻⁴ for an outer missing tone and by up to 0.02 for an inner one) because neighbouring tones drive the missing transition weakly off resonance; the limit is exact only if this is neglected.

## Not changed

Hamiltonian conventions, the pulse parametrization, the optimizer, the validation chain and all results of version 5.2.1. The parameter set is the same; the published central values are used only in the stated check.

Two existing modules received optional arguments whose defaults reproduce version 5.2.1 exactly (covered by tests): `model.py` (`Parameters.tip_nuclear = 0`) and `extended.py` (`mechanism='hyperfine'`; `tones=None`, an optional subset of the tones). All other source files, tests, configuration files and result files of version 5.2.1 are byte-identical in this version, apart from the regenerated `results/key_results_summary.csv`.

---

# Version 5.2.1

Numerical package date: 20 October 2026. Public-release identifiers and reuse licensing must be finalized separately; this file does not assert that a repository or Zenodo record has already been published.

## Scientific corrections represented in this version

- Complete 16-level propagators are composed before extracting the final return blocks for full-model two-pulse sequences. The leakage-inclusive fidelity expression is used. All 18 archived full-model sequence entries were refreshed; the largest fidelity change was below 4e-11, leaving displayed results unchanged.
- Three-pulse idle labels describe consecutive gaps: 0.73 and 2.38 microseconds for the short sequence, and 87.3 and 1926.4 microseconds for the long sequence. Physical pulse starts and optimized coefficients were retained.
- L1 scan selection, L2 real-waveform validation and L4 full-model validation are distinguished in the paper and generated tables.
- Scientific wording is scoped to the sampled start times, tested sequences, drive operators and residual calibration domains.
- Figure equation labels, paper cross-references and the identified supplement build are corrected.

## Public-package preparation

- Scientific code, numerical results, coefficient arrays, figure data and figures are preserved from the verified author package.
- Public installation, verification and reproduction instructions replace author submission instructions.
- The fresh-study recipe includes the 1.03 T second pass and the refined 1.6 T experiment.
- Public release checks operate on the standalone code/data package. Paper prose, paper PDFs, submission documents and private correspondence are excluded.
- Scientific audit records are retained; historical environments and earlier test summaries are clearly labelled.

The final v5.2.1 audit recorded 39 loadable finite pulse files, 19 figure sets and 63 passing parameter-expanded assertion cases. It did not repeat the entire optimization campaign. Numerical agreement and convergence checks are the reproducibility criterion across environments.
