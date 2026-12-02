# Provenance of the public scientific package

## Version 5.3.1

- `environment_v531.json`: the environment of the independent selected recalculations and corrected figures/tables.
- `revision_checks_v531.json`: actual tests, calculation scope, numerical checks, and changes made in this version.
- `revision_content_checks_v531.json`: successful loading and coefficient-size checks for all 59 pulse archives, and a comparison with the existing version 5.3.0 scientific files.
- `selected_recalculation_v531.log` and `pytest_v531.log`: execution logs for the selected new numerical runs and the 76-test suite.
- `../results/revision_selected_validation.json`: settings, both candidate initializations, selected controls, original-versus-repeated L2 values, and full 16-level propagation at 100-ps and 50-ps steps.
- `../results/revision_phase_sequence_check.json`: one specified two-pulse phase example, with the phases and definitions required to reproduce it.
- `../results/revision_tabulated_gamma_check.json`: two controls with the documented nuclear magnetic moment and recalibrated carriers; their raw envelope arrays are unchanged, and the original nominal gamma is retained in the historical results.

The selected optimizations are independent recalculations. They do not recover the
unarchived original scan coefficients or replace the original scalar scan results.
The prior 45 waveform archives and all existing numerical validation records remain
unchanged. The corrected error-comparison CSV is a derived presentation artifact.
Version 5.3.1 has not been deposited publicly; the metadata records the original
archive identifiers separately from the unassigned new identifiers.

## Version 5.3.0

- `environment_v530.json`: Python and library versions used for the calculations, figures and tables added in version 5.3.0.
- `revision_checks_v530.json`: results of the checks made when this version was assembled (test count, comparison with the files of version 5.2.1, reproduction of the numerical macros of the first submission).
- `figure_manifest.csv`: mapping of the redrawn figures to their source result files.

The records below belong to version 5.2.1 and earlier and are kept unchanged.

These records document distinct preparation and validation stages. Historical files retain their original versions and counts; they do not describe the current release totals.

## Version 5.2.1 scientific audit

- `numerical_audit_v521.json`: scientific fields from the 20 October 2026 final author audit. The earlier 61-case test run and the final 63-case run are separately recorded. Review-mode and pending-administration fields have been omitted in this public subset; numerical results are unchanged.
- `audit_environment_v521.json`: the Python 3.12 numerical environment used for selected independent checks and the final assertion harness. The complete optimization campaign was not rerun.
- `final_assertion_results.json`: 63 parameter-expanded assertion cases, all passing, executed directly because pytest was unavailable in that audit environment.
- `full_sequence_refresh.json` and `full_sequence_patch_validation.json`: the complete-propagator sequence correction and refreshed results.
- `continuous_two_pulse_full16.json`: a continuous full-model two-pulse propagation comparison.
- `figure_manifest.csv`: figure-to-result mapping.
- `input_hashes_v521.json`: scientific source/input hashes from that audit for files retained in this code/data package.

## Historical records

- `historical/environment_pre_v521.json`: environments reported for the original v4 numerical work and subsequent v5 tracked designs/figures.
- `historical/execution_manifest_v4.json`: historical v4 scientific execution summary, with its original 23-pulse/56-test/18-figure statistics. Administrative PDF counts are omitted. These are not the final v5.2.1 totals.
- `historical/assertion_results_pre_v521.json`: the earlier 61-case assertion check, before the two added full-propagator interface checks.
- `historical/fresh_pulse_check_supplied_v52.json`: a selected pulse check supplied with the earlier v5.2 material.

The earlier public package preparation preserved the numerical source, results,
figure data and figure bytes from the verified v5.2.1 source package. The v5.3.0 and
v5.3.1 changes are recorded above; historical provenance is retained. The top-level
`MANIFEST.sha256` identifies the current tree and must be regenerated whenever the
author deliberately creates a new release, including changes to release identifiers.
