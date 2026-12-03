# Report Revision Evidence

## Dataset

The analysis cohort contains 84 unique recordings: 12 controls, 40 NFLE,
22 RBD, and 10 PLM. The original 88-record manifest was unchanged. n13-n15
were excluded because all physiological physical-unit fields were blank or
unverifiable. n16 was excluded because the recording had EEG but no matched
EMG, EOG, or ECG.

The unit is one independent subject/recording. Window observations are not
treated as independent subjects.

## Methods

- 30-second windows.
- 300-second processing chunks.
- Native sampling rates.
- Modality-specific filtering.
- Subject feature aggregation: median and IQR across non-flat, non-QC-excluded
  complete windows.
- Shared five-fold `StratifiedGroupKFold`, subject as group, seed 42.
- Random Forest: 500 trees, `balanced_subsample`, seed 42, `n_jobs=-1`.
- Median imputation fit within each training fold.
- No feature selection or tuning in the primary models.

The corrected aggregation replaces median/IQR propagation of NaN values with
finite-only aggregation. It returns NaN only when no finite window observation
exists. It records valid-window counts and fractions as audit metadata only.

## Reproduced original results

All recovered original OOF predictions matched independent refits exactly:

| Model | Balanced accuracy | Macro-F1 | Accuracy |
|---|---:|---:|---:|
| EEG | 0.703409 | 0.730988 | 0.809524 |
| EEG + EMG + EOG | 0.703409 | 0.730988 | 0.809524 |
| EEG + EMG + EOG + ECG | 0.774242 | 0.791387 | 0.845238 |

The EEG and EEG+EMG+EOG predictions were identical. ECG changed three
incorrect predictions to correct and no correct prediction to incorrect.
The exact EEG-versus-all-ECG McNemar p-value was 0.25.

These are pooled fixed-partition OOF estimates, not retraining-bootstrap
uncertainty.

## ECG correction

The 84-window-checkpoint audit found 94,305 ECG window observations.
Heart-rate was NaN in 9 observations across 3 recordings; RR-SDNN was NaN in
14 observations across 5 recordings.

The corrected subject matrix changed 12 values across four recordings and two
features:

- nfle12: two RR-SDNN values
- nfle25: four heart-rate/RR-SDNN values
- nfle36: two RR-SDNN values
- rbd12: four heart-rate/RR-SDNN values

All twelve changes were missing-to-finite. No feature changed in EEG, EMG, or
EOG. ECG missing cells decreased from 17,568 to 17,556. Corrected and original
all-modality OOF metrics and predictions were identical.

## Missingness-only results

| Feature set | Balanced accuracy | Macro-F1 | Accuracy |
|---|---:|---:|---:|
| EEG | 0.730492 | 0.723114 | 0.809524 |
| EEG + EMG + EOG | 0.726326 | 0.732248 | 0.809524 |
| EEG + EMG + EOG + ECG | 0.726326 | 0.729471 | 0.809524 |

The corrected-matrix all-modality missingness result was 0.726326 balanced
accuracy and 0.732248 macro-F1. The majority-NFLE baseline was 0.250000
balanced accuracy and 0.161290 macro-F1.

These results show that feature availability carries diagnosis-predictive
information in this cohort. They do not establish that measured physiological
models use that pattern.

## Acquisition-only results

The 300-tree and 500-tree acquisition-only models both obtained 0.703409
balanced accuracy, 0.726835 macro-F1, and 0.809524 accuracy. They used
training-fold one-hot encoding of channel labels and native-rate sets plus
channel counts.

Comparable performance should not be interpreted as evidence that the
physiological classifiers rely on acquisition shortcuts.

## Feature availability sensitivity

The existing saved sensitivity removes features entirely missing within each
training fold. It reports EEG 0.703409/0.730988, EEG+EMG+EOG
0.749242/0.771682, and all modalities 0.774242/0.791387 balanced
accuracy/macro-F1.

The independent environment reported the same EEG and EEG+EMG+EOG values and
an all-modality discrepancy for n1. This discrepancy is recorded unresolved
rather than reconciled by changing pipeline code.

There are 770 constant features in the original matrix: EEG 106, EMG 396,
EOG 221, ECG 47.

## Repeated cross-validation

Five repetition seeds were 42, 123, 2026, 314, and 2718. Each repetition used
five subject-grouped stratified folds and identical partitions across every
compared model. Mean pooled balanced accuracies were 0.702992 for EEG,
0.725720 for EEG+EMG+EOG, 0.709886 for all physiological modalities,
0.687652 for EEG missingness, 0.709318 for EEG+EMG+EOG missingness,
0.717652 for all-modality missingness, and 0.670152 for acquisition-only.

These repeated-CV averages are supplementary partition-sensitivity estimates.
They do not replace the fixed-partition primary results.

## Fixed-partition bootstrap and McNemar

Independent 10,000-resample paired subject bootstraps were generated from the
saved fixed-partition predictions. The EEG-versus-all difference was
+0.070833 balanced accuracy and +0.060398 macro-F1. The exact McNemar p-value
was 0.25. Three participants changed from incorrect to correct and none from
correct to incorrect.

These intervals condition on fixed out-of-fold predictions and do not include
model retraining uncertainty. They are exploratory, not confirmatory clinical
evidence.

## Interpretation

Supported conclusions:

- The original three-model OOF results are reproducible from the recovered
  matrix and exact saved partitions.
- ECG aggregation correction is methodologically supported but no-prediction
  changing under this partition.
- Missingness and acquisition structure are diagnosis-predictive in this
  fixed evaluation.

Plausible explanations:

- Structural modality availability or acquisition configuration may provide
  shortcuts.
- High missingness-only performance does not isolate a physiological mechanism.

Limitations:

- Fixed 84-record cohort and 84 fixed OOF predictions.
- No retraining-bootstrap uncertainty.
- Small diagnostic classes.
- Potential acquisition confounding.
- Limited generalizability.
- No CAP features included.
- Sensitivity software-version discrepancy unresolved.

## Exact preprocessing and feature extraction

The production processing configuration is:

- Epoch duration: 30 seconds.
- Processing chunk: 300 seconds.
- Filter edge: 10 seconds.
- Filter order: 4, applied as forward-backward second-order-section filtering.
- EEG: 0.3–35 Hz.
- EOG: 0.1–15 Hz.
- EMG: 10–100 Hz.
- ECG: 0.5–40 Hz.
- Flat-window threshold: population standard deviation <= 1e-9.
- Maximum nonfinite fraction: 0.01.
- Maximum flat-window fraction: 0.50.
- Maximum saturation fraction: 0.05.
- Saturation limits: EEG 500 uV, EOG 1000 uV, EMG 5000 uV, ECG 10 mV.

Window features include mean, population standard deviation, RMS, line length
per second, skewness, excess kurtosis, zero-crossing rate, Hjorth parameters,
spectral entropy, dominant frequency, modality power bands, relative power,
and ECG R-peak count, heart rate, and RR-SDNN where valid. Recording-level
aggregation uses per-channel median and IQR. The original median/IQR implementation
could propagate NaN; the corrected implementation excludes nonfinite values
and retains NaN only if no finite observation exists.

## Missing-value handling and sensitivity

Physiological missing values represent unavailable channels, QC-excluded
channels, undefined calculations, or aggregation behavior. Channel inventories
and window checkpoints permit only some of these causes to be distinguished.
The primary pipeline uses median imputation fitted independently in each
training fold. All-empty training features are retained by
`keep_empty_features=True` and impute to zero under the recovered scikit-learn
implementation.

The feature-availability sensitivity removes columns that are entirely missing
within a training fold. It does not remove constant features. Constant columns
are analytically distinct from entirely missing training columns.

## Software versions and execution

Finalization environment:

- Python 3.13.2.
- NumPy 2.3.1.
- pandas 2.3.1.
- SciPy 1.16.0.
- scikit-learn 1.7.0.
- MNE 1.11.0.
- Matplotlib 3.10.3.
- Seaborn 0.13.2.

Exact commands:

```powershell
py -3.13 -m pip install -r requirements.txt
py -3.13 -m pip install -e .
py -3.13 -m pytest
py -3.13 scripts/run_final_pipeline_audit_phases_3_to_6.py
py -3.13 scripts/run_repeated_cross_validation.py
py -3.13 scripts/verify_fixed_partition_statistics.py
py -3.13 scripts/generate_supplementary_figures.py
```

Full test suite: 51 passed in 22.44 seconds.

Audited script runtimes:

- Phases 3-6: 856.824 seconds.
- Repeated CV: 578.189 seconds.
- Fixed-partition bootstrap verification: approximately 7 minutes.

## Deviations from the original plan

- FINITE-ONLY ECG correction: implemented as a separate corrected matrix and
  was not substituted for the original primary matrix.
- Repeated-CV supplementary analysis: no result replaces the original fixed
  primary analysis.
- Missingness-only and acquisition-only analyses: kept exploratory.
- Three-to-six audit scripts: separate from the modular production pipeline
  and versioned under `scripts/`.
- One-prediction sensitivity discrepancy: preserved from two environments,
  with no retuning or forced reconciliation.
- CAP annotations: not reintroduced and remain excluded from primary predictors.

## Final figure set

Preserved original report figures remain under `results/report_figures/`.
Supplementary figures and exact source files are:

1. `supplementary_model_comparison.{png,pdf,svg}`
   - Source: `model_comparison.csv`
   - Caption: fixed-partition pooled comparison of majority baseline,
     physiological, missingness-only, and acquisition-only models.
2. `supplementary_feature_missingness.{png,pdf,svg}`
   - Source: `feature_missingness_by_class_modality.csv`
   - Caption: missing subject-level feature-cell fraction by diagnostic class
     and physiological modality.
3. `supplementary_repeated_cv.{png,pdf,svg}`
   - Source: `repeated_cv_metrics.csv` and `repeated_cv_summary.csv`
   - Caption: five repeated subject-grouped five-fold runs and pooled balanced
     accuracy across split seeds.
4. `supplementary_repeated_cv_paired_differences.{png,pdf,svg}`
   - Source: `repeated_cv_paired_differences.csv`
   - Caption: paired balanced-accuracy differences across repeated partitions;
     repeated observations are descriptive and not independent tests.

Full captions are retained in
`supplementary_figures/supplementary_figure_captions.md`.

## Final deliverable contents

- Original and corrected candidate matrices.
- Primary saved artifacts and independent reproduction outputs.
- ECG aggregation audit.
- Missingness-only, acquisition-only, and sensitivity outputs.
- Repeated-CV assignments, predictions, fold metrics, summaries, and paired
  differences.
- Fixed-partition bootstrap, McNemar, prediction-change, and class-recall
  outputs.
- Report revision evidence and audit summary.
- Supplementary figures in PNG, PDF, and SVG.

## Repeated cross-validation summary

| Model | Mean BA | SD BA | BA range | Mean macro-F1 | SD macro-F1 | Macro-F1 range |
|---|---:|---:|---|---:|---:|---|
| EEG | 0.702992 | 0.026162 | 0.674242–0.730492 | 0.729182 | 0.029954 | 0.694940–0.761670 |
| EEG + EMG + EOG | 0.725720 | 0.033325 | 0.678409–0.755492 | 0.752468 | 0.032959 | 0.707321–0.789448 |
| EEG + EMG + EOG + ECG | 0.709886 | 0.027335 | 0.674242–0.749242 | 0.736108 | 0.029070 | 0.694940–0.769021 |
| EEG missingness-only | 0.687652 | 0.031636 | 0.655492–0.726326 | 0.691833 | 0.034212 | 0.655015–0.735380 |
| EEG + EMG + EOG missingness-only | 0.709318 | 0.014413 | 0.701326–0.734659 | 0.717149 | 0.012787 | 0.705633–0.738415 |
| All-modality missingness-only | 0.717652 | 0.015380 | 0.701326–0.734659 | 0.727361 | 0.017553 | 0.705633–0.744460 |
| Acquisition-only | 0.670152 | 0.043174 | 0.603409–0.711742 | 0.683373 | 0.050376 | 0.603484–0.726307 |

Paired repeated-CV balanced-accuracy differences across seeds:

- EEG versus EEG+EMG+EOG: -0.027084, -0.007197, +0.018750, +0.029167,
  +0.063636 (mean +0.022727).
- EEG+EMG+EOG versus all modalities: -0.038636, -0.036364, -0.004167,
  0.000000, 0.000000 (mean -0.015833).
- EEG versus all modalities: -0.031250, -0.007197, +0.018750, +0.025000,
  and +0.029167 (mean +0.006894).

The repeated-CV values are descriptive because folds and repetitions overlap
and are not independent observations.

## Original report figure captions and sources

The original report-figure set is retained and should remain the visual central
evidence:

- `figure_1_primary_model_performance.{png,pdf,svg}`
  - Source: original `metrics.json`, `fold_assignments.csv`, and saved OOF
    predictions.
- `figure_2a_confusion_counts.{png,pdf,svg}`
- `figure_2b_confusion_row_normalized.{png,pdf,svg}`
  - Source: saved original confusion matrices.
- `figure_3_incremental_modality_benefit.{png,pdf,svg}`
  - Source: paired subject-bootstrap and McNemar/post-hoc outputs.
- `figure_4_feature_selection_sensitivity.{png,pdf,svg}`
  - Source: original and training-fold availability sensitivity results.
- `figure_5_acquisition_diagnostics.{png,pdf,svg}`
  - Source: original acquisition-only CV and metadata association outputs.
- `figure_6_missing_feature_patterns.{png,pdf,svg}`
  - Source: candidate feature matrix and saved missingness-by-class table.

Full original captions are in `results/report_figures/figure_captions.md`.
