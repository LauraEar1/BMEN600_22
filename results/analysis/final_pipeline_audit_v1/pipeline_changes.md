# Pipeline Changes Through Phase 3

## Recording-level aggregation

`summarize_windows()` now excludes NaN and infinite window observations before
calculating median and interquartile range. If no finite observations exist,
both summary values remain NaN.

`summarize_windows_with_audit()` additionally reports:

- `total_valid_window_count`
- `finite_window_count`
- `finite_window_fraction`

The audit metadata is attached to channel records during extraction. It is not
added to the physiological feature matrix used by classifiers.

## Cohort validation

Cohort checkpoint validation now compares saved subject-level values with
finite-only median and IQR aggregation in the saved window observations.

## Testing

Focused tests were added for mixed finite/NaN window values, entirely missing
window values, and valid-window audit fractions.

## Audit implementation for Phases 3-6

The versioned audit script is
`scripts/run_final_pipeline_audit_phases_3_to_6.py`.

It:

- Rebuilds the corrected subject matrix from the 84 saved eligible window
  checkpoints using finite-only median and IQR aggregation.
- Reproduces the three primary Random Forest fits using saved fold assignments,
  500 trees, balanced subsampling, seed 42, and fold-local median imputation.
- Constructs missingness-only matrices as zeros and ones from the original
  and corrected subject matrices.
- Reproduces acquisition-only classification with 300 and 500 trees.
- Reproduces train-fold feature availability sensitivity by excluding features
  entirely missing within each training fold.

No model files under `results/models/primary_physiology_84_v2/` are modified.
No EDF files are downloaded or reprocessed.

## Final integration

The repeated-CV script, fixed-partition statistical verification, and
supplementary-figure script are located in `scripts/`. They consume recovered
ignored artifacts and write only under
`results/analysis/final_pipeline_audit_v1/`.
