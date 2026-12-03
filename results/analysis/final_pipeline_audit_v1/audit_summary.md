# Phases 1-3 Audit Summary

## Scope and state

- Branch: `audit/phases-1-3`
- Commit inspected: `ac44d85`
- Phases 3-6 have been executed on the recovered artifacts.
- Repeated cross-validation and fixed-partition verification have also been
  executed for this finalization.
- No later optional CAP or Phase 8 work was executed.
- Existing primary results and report figures were preserved.

## Phase 1: verified repository and pipeline

The approved analysis configuration contains 84 unique recordings: 12 controls,
40 NFLE, 22 RBD, and 10 PLM. It excludes n13-n16. n13-n15 have blank or
unverifiable physical units; n16 has no matched EMG, EOG, and ECG modalities.

The source pipeline uses:

- 30-second windows and 300-second processing chunks.
- Native EDF sampling rates.
- Modality-specific Butterworth band-pass filtering followed by forward-backward
  filtering.
- Median and interquartile-range recording-level aggregation of eligible
  channel/window features.
- Fold-local median imputation with `keep_empty_features=True`.
- `StratifiedGroupKFold`, five folds, random seed 42, subject IDs as groups.
- `RandomForestClassifier(n_estimators=500, class_weight="balanced_subsample",
  random_state=42, n_jobs=-1)`.
- No feature selection or hyperparameter tuning in the primary models.

The saved report tables verify the pooled out-of-fold primary metrics:

| Model | Balanced accuracy | Macro-F1 |
|---|---:|---:|
| EEG | 0.7034090909 | 0.7309884560 |
| EEG + EMG + EOG | 0.7034090909 | 0.7309884560 |
| EEG + EMG + EOG + ECG | 0.7742424242 | 0.7913865546 |

The EEG and EEG+EMG+EOG predictions are verified as identical in the report
manifest. Adding ECG changes 3 participants from incorrect to correct and no
participants from correct to incorrect. The exact McNemar p-value for Model 1
versus Model 3 and for Model 2 versus Model 3 is 0.25. The EEG versus ECG
balanced-accuracy and macro-F1 differences are both 0.070833 percentage-points
and 0.060398, respectively, in the saved paired subject-bootstrap table. These
are pooled out-of-fold estimates, not mean fold metrics.

The report tables also show that the exploratory sensitivity analysis is
misnamed in output prose as feature harmonization but actually removes features
entirely missing within each training fold. For EEG+EMG+EOG only, its
balanced accuracy changes from 0.703409 to 0.749242 and macro-F1 from
0.730988 to 0.771682. The existing acquisition-only diagnostic used 300 trees
instead of the primary 500.

## Phase 2: missingness audit

The only retained local feature artifact is under `results/report_figures`.
The following artifacts required to execute a complete 84-recording matrix
audit are absent from this workspace:

- `results/features/physiology_primary_84_v2_candidate.csv.gz`
- `results/models/primary_physiology_84_v2/`
- `results/analysis/posthoc_primary_84_v2/`
- `results/qc/primary_physiology_84_v2_preflight.json`
- `results/checkpoints/records/*_windows.csv.gz`

The report manifest references these files and their source hashes, but they
are not present locally. Therefore candidate-feature counts, modality
missingness counts, class missingness, all-missing features, training-fold
availability, and imputed-value counts could not be recalculated in this
audit. No numerical feature audit was fabricated.

Source inspection confirms that unavailable channels produce missing
subject-level feature columns, but structural missingness and undefined
calculation, QC, or processing missingness cannot be separated without the
saved matrix and window-level/checkpoint audit evidence.

## Phase 3: ECG aggregation

Confirmed in `src/capsleep/features.py`: ECG `heart_rate_bpm` and
`rr_sdnn_ms` may be NaN when no valid peak intervals or fewer than two valid
peak intervals exist. `summarize_windows()` previously used NumPy median and
percentile directly over those values, allowing one or more NaNs to propagate
to the recording-level median/IQR.

The affected feature types are ECG window features:

- `heart_rate_bpm`
- `rr_sdnn_ms`

The same issue is structurally possible for any window feature containing
NaN or infinity. No evidence was available here to quantify affected recordings
or window observations because the window-level saved checkpoints are absent.
Other modalities could also be affected only if their window-level feature
calculations emit NaN or infinity; they are not known to do so in the
current source implementation.

The finite-only aggregation correction is implemented in:

- `src/capsleep/features.py`
- `src/capsleep/analysis_cohort.py`
- `src/capsleep/edf.py`

Behavior:

- Median and IQR use finite observations only.
- Empty or entirely nonfinite arrays return NaN for median and IQR.
- No minimum valid-window count is imposed. A median/IQR is defined from the
  available finite values, including one finite observation. This avoids
  inventing a domain threshold not established in the repository.
- Per-feature valid-window count, finite-window count, and finite-window
  fraction are recorded in channel-level `aggregation_audit` metadata.
- Valid-window fractions are metadata/audit fields and are not predictor
  columns.

Unit tests cover partial NaN windows, entirely missing windows, and
valid-window auditing.

A corrected feature matrix and corrected-model rerun were executed after
recovering the 84 eligible per-record window checkpoints. No EDF reprocessing
was performed.

ECG heart-rate and RR-SDNN window NaNs were finite-only aggregated. Twelve
recording-level values changed across four recordings and two feature types:
nfle12, nfle25, nfle36, and rbd12. Every changed value was missing-to-finite;
no finite-to-missing value was found. ECG missing cells decreased from 17,568
to 17,556; no missingness changed in EEG, EMG, or EOG.

The corrected matrix is
`results/features/physiology_primary_84_v2_corrected_finite_v1.csv.gz`.
All three corrected original-configuration classifiers produced exactly the same
84 OOF predictions and metrics as the original matrix.

## Phase 4: missingness-only classification

The binary missingness matrices were built from the original and corrected
candidate matrices. Pooled OOF results were:

| Matrix / model | Balanced accuracy | Macro-F1 |
|---|---:|---:|
| Original / EEG missingness | 0.730492 | 0.723114 |
| Original / EEG + EMG + EOG missingness | 0.726326 | 0.732248 |
| Original / all-modality missingness | 0.726326 | 0.729471 |
| Corrected / EEG missingness | 0.730492 | 0.723114 |
| Corrected / EEG + EMG + EOG missingness | 0.726326 | 0.732248 |
| Corrected / all-modality missingness | 0.726326 | 0.732248 |

The majority-NFLE baseline has balanced accuracy 0.250000 and macro-F1
0.161290. Missingness-only performance therefore exceeds the majority baseline
and indicates that feature availability is diagnosis-predictive in this
fixed-cohort evaluation. It does not establish that measured physiological
classifiers rely on missingness.

Missingness by modality in the original matrix was 69.22% for EEG, 85.30%
for EMG, 90.67% for EOG, and 82.99% for ECG. No candidate feature was entirely
missing across all 84 recordings. Structural absence can be supported only
where saved channels are absent; undefined-calculation and QC-related causes
must remain separate where checkpoint evidence is insufficient.

## Phase 5: acquisition-only classification

Acquisition-only classification used channel counts, native-rate sets, and
channel-label strings with training-fold one-hot encoding and median numeric
imputation. Both 300 and 500 trees produced the same pooled metrics:

- Balanced accuracy: 0.703409
- Macro-F1: 0.726835
- Accuracy: 0.809524

The 300-tree and 500-tree OOF predictions were identical. Acquisition-only
performance is comparable to the EEG physiological baseline but remains an
acquisition diagnostic, not proof of physiological-classifier confounding.

## Phase 6: training-fold feature availability sensitivity

The reproduced original sensitivity analysis retained columns not entirely
missing within each training fold and never used test-fold status. The existing
saved post-hoc analysis reports:

- EEG: balanced accuracy 0.703409; macro-F1 0.730988
- EEG + EMG + EOG: 0.749242; 0.771682
- All modalities: 0.774242; 0.791387

An independent run under Python 3.13.2/scikit-learn 1.7.0 reproduced the EEG
and EEG+EMG+EOG sensitivity values, but the all-modality sensitivity differed
from the saved analysis by one prediction (n1, control to NFLE), giving
0.753409 balanced accuracy and 0.772121 macro-F1. The 84-prediction saved
all-modality sensitivity result remains preserved; this software-version
discrepancy is unresolved and is not attributed to a pipeline change.

Constant features are separate from all-training-missing features. Across the
original matrix there are 770 constant features: EEG 106, EMG 396, EOG 221,
and ECG 47. Only all-training-missing features were removed in this
sensitivity; constant features remained eligible. Removing all-missing columns
can change available feature sampling and is not evidence that removed features
contained harmful physiological information.

## Code and test state

Changed files:

- `src/capsleep/features.py`
- `src/capsleep/edf.py`
- `src/capsleep/analysis_cohort.py`
- `tests/test_features.py`

Validation: `51 passed in 19.75s`.

## Outputs preserved

Preserved report figures and tables remain in
`results/report_figures/`.

No existing primary metrics, predictions, figures, or report files were
overwritten.

## Independent reproduction and unresolved limitations

All 84 OOF predictions for each original three-model configuration matched the
recovered saved predictions exactly. The exact predictions and aggregate
metrics therefore agree; no metric-only reproduction claim is made.

The corrected matrix and all corrected model predictions match the original
predictions exactly. The correction is methodologically finite-only
aggregation, but it did not alter OOF classification under this partition.

Remaining limitations:

- Structural versus computational missingness cannot be fully separated without
  per-feature provenance beyond the saved channel/window QC evidence.
- The sensitivity discrepancy can reflect scikit-learn/version behavior and
  should be reconciled before publication if the saved post-hoc result is used.
- Raw EDFs are not needed for the completed checkpoint-based analyses.

## Repeated cross-validation and fixed-partition statistics

Five repetitions of five-fold subject-grouped `StratifiedGroupKFold` were
executed using seeds 42, 123, 2026, 314, and 2718 on the corrected matrix.
Within each repetition, physiological, missingness-only, and acquisition-only
models received identical partitions and the fixed Random Forest seed 42.

Across repetitions, mean pooled balanced accuracy was:

- EEG: 0.702992
- EEG + EMG + EOG: 0.725720
- EEG + EMG + EOG + ECG: 0.709886
- EEG missingness-only: 0.687652
- EEG + EMG + EOG missingness-only: 0.709318
- All-modality missingness-only: 0.717652
- Acquisition-only: 0.670152

Repeated-CV observations are descriptive partition sensitivity. The same
folds are reused across models and repeated predictions overlap, so no
independent-observation significance test was performed.

Fixed-partition 10,000-resample subject bootstrap intervals were independently
calculated for:

- EEG versus EEG + EMG + EOG
- EEG + EMG + EOG versus all modalities
- EEG versus all modalities

The all-modality comparisons preserve the fixed 0.070833 balanced-accuracy
and 0.060398 macro-F1 differences. Bootstrap intervals condition on saved
out-of-fold predictions and exclude retraining uncertainty.

The sensitivity discrepancy remains unresolved: the saved post-hoc analysis
used scikit-learn 1.9.1 and reported all-modality sensitivity of 0.774242
balanced accuracy, whereas the independently executed scikit-learn 1.7.0
environment produced 0.753409 with n1 changing from control to NFLE. Both
outputs are retained rather than silently reconciled.
