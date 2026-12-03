# Artifact Recovery Report

## Recovery location

The original ignored artifacts were found in a separate local recovery copy of
this repository. No absolute recovery-copy path is retained in this package.

They were restored read-only from that copy into the current workspace. No
raw EDF or temporary-download files were copied. Pipeline source files were not
modified during recovery.

## Recovered and verified

- Candidate feature matrix:
  `results/features/physiology_primary_84_v2_candidate.csv.gz`
- Matrix SHA-256: `d00d5b0d02f87e12964c241ea04ec07f5ba16846604fb186a499e91851476373`
- Matrix shape: 84 rows, 2947 columns (three identifier/truth columns plus 2944
  physiological candidate columns).
- Class counts: 12 control, 40 NFLE, 22 RBD, 10 PLM.
- Missing cells: 191,600 across the 2944 physiological predictor columns.
- Constant/zero-variance features: 770.
- No feature is entirely missing across the 84 recordings.
- Original model metrics:
  `results/models/primary_physiology_84_v2/metrics.json`
- Metrics SHA-256: `5e0108075f31d38899dc6d1c7cc16f5f00298f477d2389de8d841c38699ec2e8`
- Fold assignments and three model out-of-fold prediction/confusion-matrix sets:
  `results/models/primary_physiology_84_v2/`
- Post-hoc outputs:
  `results/analysis/posthoc_primary_84_v2/`
- QC/preflight:
  `results/qc/`
- Extraction checkpoint:
  `results/checkpoints/extraction_checkpoint.json`
- Per-record window checkpoints:
  `results/checkpoints/records/`
- Restored window-checkpoint count: 85; this includes n1-n12, n16, all NFLE,
  all RBD, and all PLM checkpoint sets. n13-n15 are excluded and absent from
  the eligible window matrix.

The candidate, metrics, preflight, and post-hoc report hashes match the hashes
recorded in the committed report manifest.

## ECG aggregation audit from restored windows

- ECG window observations: 94,305
- Heart-rate NaN observations: 9 across 3 recordings
- RR-SDNN NaN observations: 14 across 5 recordings
- Heart-rate affected recordings: nfle20, nfle25, rbd12
- RR-SDNN affected recordings: nfle12, nfle20, nfle25, nfle36, rbd12
- Finite heart-rate observations: 94,296
- Finite RR-SDNN observations: 94,291

## Git and ignore status

All generated datasets/checkpoints/results are excluded by
`.gitignore`. Raw recordings and
temporary raw-downloads are also excluded. This is why they were absent from
the normal working copy and Git history.

Git object and branch searches found no stored copy of the generated artifacts
as committed blobs or unreachable Git objects. A Download HTML snapshot directory
contained no repository artifact files.

## Minimum required files

### Missingness-only classifier

- `physiology_primary_84_v2_candidate.csv.gz`
- `fold_assignments.csv`
- `config/analysis_cohorts/primary_physiology_84_v2.json`

### Original primary model reproduction

- Candidate feature matrix
- Fold assignments
- Cohort configuration
- Pipeline/model configuration
- Metrics and out-of-fold predictions for output verification

### Standardized acquisition-only classifier

- Fold assignments
- `recording_metadata.csv`
- `channel_inventory.csv`
- Cohort configuration

### ECG aggregation investigation

- 84 eligible per-record `*_windows.csv.gz` files
- Cohort configuration
- Candidate/subject JSONs for corrected matrix comparison

### Corrected recording-level feature matrix

- 84 eligible per-record window checkpoints
- Cohort configuration
- ECG finite-only aggregation implementation

Raw EDF reprocessing is not required if the 84 eligible window checkpoints
and cohort subject JSON/checkpoints are retained.

## Missing or incomplete items

The following are absent in both the current workspace and the OneDrive recovery
copy:

- Full raw EDF recordings for the 88-record cohort.
- `results/features/physiology_window_features.csv.gz`, but 85 per-record
  window files are available and can support checkpoint aggregation.
- `results/features/physiology_features.csv.gz`, but candidate and per-record
  subject/window checkpoints provide the required subject-level evidence.
- n13-n15 raw EDF bodies; only temporary failed-download placeholders were
  present in the OneDrive copy and are not valid sources for these excluded
  unit-verification failures.

No complete recovery copy of raw EDF data was located locally.

## Storage and regeneration estimate

- Restored result artifacts: 247 files, approximately 268 MiB.
- 85 window-checkpoint files: approximately 268 MiB.
- Candidate feature matrix: approximately 479 KiB.
- All 88 remote EDF files: 36.541790764 GB total, approximately 34.03 GiB.
- Eligible 84 remote EDF files: 36.126902212 GB, approximately 33.65 GiB.
- Repository download processing setting requires at least 5.0 GiB free
  disk space plus the remote EDF size.
- Raw EDF reprocessing would require network transfer, sequential MNE loading,
  filtering, window extraction, checkpoint generation, candidate aggregation,
  and model retraining. The expected time cannot be measured from recovered
  intermediate artifacts, but should be treated as a substantial multi-hour
  sequential job rather than a short computation.
- Dependencies: Python 3.13, NumPy, pandas, SciPy, scikit-learn, MNE, and the
  existing requirements/environment.

## Recommended next step

No further recovery or raw-data computation is currently necessary. Phase 4
can proceed only after explicit approval using the restored candidate matrix,
fold assignments, and cohort configuration. Before that phase, the corrected
ECG recording-level matrix is not yet generated because the corrected
implementation was not run across the recovered checkpoints.
