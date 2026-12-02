# Numerical data

Each optimized pulse consists of a JSON configuration and outcome plus a same-name `pulses/*.npz` coefficient vector. Status `completed` means the finite computation finished, not that the optimizer found a global optimum. Histories and termination messages are preserved.

`validation_*` records independent projected/adaptive and full-electron propagation; use the smallest `dt_us` for the finest saved full-system step. `robust_validation_*`, `corners_*` and `heldout_*` distinguish simultaneous-corner tests, independent interior samples and the physical-waveform check at the selected corner. These do not certify a continuous worst case. `axis_test_*` are one-axis RWA scans, not joint perturbations. Nuclear controls and alternative drive operators must not be compared as interchangeable voltage calibrations.

`prepared_telegraph.csv` uses an initially prepared ground electron; `p_exc` is the stationary occupation and `tau_c_us` is the inverse sum of transition rates. `sem` is trajectory sampling uncertainty. `operating_requirements.csv` and the analytic summary describe a sufficient, model-dependent error allocation. The source-uncertainty alternatives are not fitted confidence intervals.

Frequency coefficients are MHz, times are microseconds and fields are tesla unless a column explicitly says otherwise. Probabilities/fidelities are fractions in data files, not percentages. Plot source tables in `../figure_data/` record any presentation-unit conversion. `example_waveform*` are Hamiltonian coefficients and complex envelopes, not calibrated instrument commands.

## Version 5.3.1 additions and conventions

The `revision_*` and `validation_revision_*` files are independently repeated checks, not recovered originals. Their metadata records the original settings, random seeds, selection rule, L2/L4 validations and comparison with the unchanged v5.3.0 scan values. The original tone-number/duration scans did not archive fitted arrays. Their drivers now archive future runs; do not confuse new reruns with the original scan controls.

`error_budget.csv` holds separately labelled diagnostic comparisons, not additive contributions to one realized device fidelity. The tip-noise comparison uses total infidelity on both sides (12-µs nominal versus 48-µs robust pulse). The phase comparison changes the target reference. The relaxation entry is an added error in the stated ladder-rate model.

Legacy keys `rms_electron_rabi_MHz` denote the RMS of the instantaneous coefficient `b_e(t)`, while `peak_tone_electron_rabi_MHz` is the resonant Rabi amplitude `Ω_j` of a single electron tone. These historical field names are kept to preserve archived bytes; README defines their physical interpretation.
