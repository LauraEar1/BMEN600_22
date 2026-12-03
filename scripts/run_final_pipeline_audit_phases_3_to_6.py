from __future__ import annotations

import json
import hashlib
import platform
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import binom
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder


ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "results/features/physiology_primary_84_v2_candidate.csv.gz"
ASSIGNMENTS = ROOT / "results/models/primary_physiology_84_v2/fold_assignments.csv"
ORIGINAL_MODELS = ROOT / "results/models/primary_physiology_84_v2"
OUTPUT = ROOT / "results/analysis/final_pipeline_audit_v1"
CORRECTED_FEATURES = ROOT / "results/features/physiology_primary_84_v2_corrected_finite_v1.csv.gz"

MODEL_PREFIXES = {
    "eeg": ("eeg__",),
    "eeg_eog_emg": ("eeg__", "eog__", "emg__"),
    "eeg_eog_emg_ecg": ("eeg__", "eog__", "emg__", "ecg__"),
}
LABELS = ["control", "nfle", "rbd", "plm"]


def feature_columns(frame: pd.DataFrame, prefixes: tuple[str, ...]) -> list[str]:
    return [
        column for column in frame.columns
        if column.startswith(prefixes)
    ]


def prefix_for(modality: str, channel: str) -> str:
    normalized = re.sub(r"[^A-Za-z0-9]+", "_", channel).strip("_")
    return f"{modality}__{normalized}__"


def corrected_candidate_matrix(original: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    cohort = json.loads(
        (ROOT / "config/analysis_cohorts/primary_physiology_84_v2.json").read_text(
            encoding="utf-8"
        )
    )["included_record_ids"]
    corrected = original.copy(deep=True)
    audit_rows = []

    for record_id in cohort:
        windows = pd.read_csv(
            ROOT / f"results/checkpoints/records/{record_id}_windows.csv.gz"
        )
        usable = windows.loc[
            ~windows["qc_is_flat"].astype(str).str.strip().str.lower().isin(
                {"true", "1", "yes"}
            )
            & ~windows["qc_channel_excluded"].astype(str).str.strip().str.lower().isin(
                {"true", "1", "yes"}
            )
        ]
        row_index = corrected.index[corrected["record_id"].eq(record_id)][0]

        for (modality, channel), group in usable.groupby(
            ["modality", "channel"], sort=False
        ):
            prefix = prefix_for(str(modality), str(channel))
            feature_names = [
                column.removeprefix("feature__")
                for column in group.columns
                if column.startswith("feature__")
            ]
            for feature_name in feature_names:
                source_column = f"feature__{feature_name}"
                values = pd.to_numeric(
                    group[source_column], errors="coerce"
                ).to_numpy(dtype=float)
                finite = values[np.isfinite(values)]
                total = int(values.size)
                finite_count = int(finite.size)
                finite_fraction = finite_count / total if total else 0.0
                if finite_count:
                    median = float(np.median(finite))
                    iqr = float(np.percentile(finite, 75) - np.percentile(finite, 25))
                else:
                    median = np.nan
                    iqr = np.nan

                median_column = f"{prefix}{feature_name}_median"
                iqr_column = f"{prefix}{feature_name}_iqr"
                for column, value in (
                    (median_column, median),
                    (iqr_column, iqr),
                ):
                    if column not in corrected.columns:
                        continue
                    original_value = float(corrected.at[row_index, column]) if pd.notna(
                        corrected.at[row_index, column]
                    ) else np.nan
                    new_value = float(value)
                    changed = not (
                        np.isnan(original_value)
                        and np.isnan(new_value)
                    ) and not np.isclose(
                        original_value,
                        new_value,
                        rtol=1e-8,
                        atol=1e-10,
                        equal_nan=True,
                    )
                    if changed:
                        audit_rows.append({
                            "record_id": record_id,
                            "modality": modality,
                            "channel": channel,
                            "feature": feature_name,
                            "statistic": "median" if column.endswith("_median") else "iqr",
                            "column": column,
                            "original_value": original_value,
                            "corrected_value": new_value,
                            "total_window_observations": total,
                            "finite_window_count": finite_count,
                            "finite_window_fraction": finite_fraction,
                            "missing_to_finite": bool(np.isnan(original_value) and np.isfinite(new_value)),
                            "finite_to_missing": bool(np.isfinite(original_value) and np.isnan(new_value)),
                        })
                    corrected.at[row_index, column] = new_value

    audit = pd.DataFrame(audit_rows)
    return corrected, audit


def exact_assignments(frame: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    assignments = pd.read_csv(ASSIGNMENTS)
    if assignments["record_id"].tolist() != frame["record_id"].tolist():
        raise RuntimeError("Candidate matrix order differs from saved fold assignments")
    splits = []
    for fold in sorted(assignments["fold"].unique()):
        test = assignments.index[assignments["fold"].eq(fold)].to_numpy()
        train = assignments.index[~assignments["fold"].eq(fold)].to_numpy()
        splits.append((train, test))
    return splits


def train_models(
    frame: pd.DataFrame,
    splits: list[tuple[np.ndarray, np.ndarray]],
    output_name: str,
    binary_missingness: bool = False,
    feature_frame: pd.DataFrame | None = None,
) -> tuple[dict, pd.DataFrame, dict]:
    source = feature_frame if feature_frame is not None else frame
    pooled_predictions = {}
    pooled_results = {}
    fold_rows = []
    all_prediction_rows = []

    for model_name, prefixes in MODEL_PREFIXES.items():
        physiology_columns = feature_columns(source, prefixes)
        predictions = np.empty(len(source), dtype=object)
        probabilities = np.empty((len(source), len(LABELS)), dtype=float)
        model_folds = []

        for fold_index, (train, test) in enumerate(splits):
            X_train = source.iloc[train][physiology_columns]
            X_test = source.iloc[test][physiology_columns]
            if binary_missingness:
                X_train = X_train.isna().astype(int)
                X_test = X_test.isna().astype(int)
                estimator = RandomForestClassifier(
                    n_estimators=500,
                    class_weight="balanced_subsample",
                    random_state=42,
                    n_jobs=-1,
                )
            else:
                estimator = make_pipeline(
                    SimpleImputer(strategy="median", keep_empty_features=True),
                    RandomForestClassifier(
                        n_estimators=500,
                        class_weight="balanced_subsample",
                        random_state=42,
                        n_jobs=-1,
                    ),
                )

            estimator.fit(X_train, source.iloc[train]["label"])
            prediction = estimator.predict(X_test)
            prediction_probability = estimator.predict_proba(X_test)
            predictions[test] = prediction
            for test_position, probability in zip(test, prediction_probability):
                probabilities[test_position] = probability

            truth = source.iloc[test]["label"].to_numpy()
            matrix = confusion_matrix(truth, prediction, labels=LABELS)
            report = classification_report(
                truth, prediction, labels=LABELS, output_dict=True, zero_division=0
            )
            model_folds.append({
                "model": model_name,
                "fold": fold_index,
                "test_subject_count": len(test),
                "balanced_accuracy": balanced_accuracy_score(truth, prediction),
                "macro_f1": f1_score(truth, prediction, labels=LABELS, average="macro"),
                "accuracy": accuracy_score(truth, prediction),
                "training_missing_cells": int(
                    X_train.isna().sum().sum()
                ) if not binary_missingness else 0,
                "test_missing_cells": int(
                    X_test.isna().sum().sum()
                ) if not binary_missingness else 0,
                "training_all_missing_features": int(
                    source.iloc[train][physiology_columns].isna().all(axis=0).sum()
                ),
                "constant_training_features": int(
                    sum(
                        source.iloc[train][column].nunique(dropna=True) <= 1
                        for column in physiology_columns
                    )
                ),
                "per_class": {
                    label: report[label] for label in LABELS
                },
                "confusion_matrix": matrix.tolist(),
            })

        truth = source["label"].to_numpy()
        matrix = confusion_matrix(truth, predictions, labels=LABELS)
        report = classification_report(
            truth, predictions, labels=LABELS, output_dict=True, zero_division=0
        )
        result = {
            "feature_count": len(physiology_columns),
            "balanced_accuracy": balanced_accuracy_score(truth, predictions),
            "macro_f1": f1_score(truth, predictions, labels=LABELS, average="macro"),
            "accuracy": accuracy_score(truth, predictions),
            "per_class": {label: report[label] for label in LABELS},
            "confusion_matrix": matrix.tolist(),
            "confusion_matrix_labels": LABELS,
        }
        pooled_results[model_name] = result
        pooled_predictions[model_name] = predictions
        fold_rows.extend(model_folds)

        prediction_frame = pd.DataFrame({
            "record_id": source["record_id"],
            "subject_id": source["subject_id"],
            "label": truth,
            "prediction": predictions,
            "fold": pd.read_csv(ASSIGNMENTS)["fold"].to_numpy(),
        })
        for class_index, label in enumerate(LABELS):
            prediction_frame[f"probability_{label}"] = probabilities[:, class_index]
        prediction_frame.to_csv(
            OUTPUT / f"{output_name}_{model_name}_oof_predictions.csv",
            index=False,
        )

    pd.DataFrame(fold_rows).to_csv(
        OUTPUT / f"{output_name}_fold_metrics.csv", index=False
    )
    return pooled_results, pd.DataFrame(fold_rows), pooled_predictions


def model_metric_table(results: dict, matrix_name: str) -> pd.DataFrame:
    rows = []
    for model_name, result in results.items():
        row = {
            "model": model_name,
            "balanced_accuracy": result["balanced_accuracy"],
            "macro_f1": result["macro_f1"],
            "accuracy": result["accuracy"],
            "feature_count": result["feature_count"],
        }
        for label in LABELS:
            row[f"{label}_precision"] = result["per_class"][label]["precision"]
            row[f"{label}_recall"] = result["per_class"][label]["recall"]
            row[f"{label}_f1"] = result["per_class"][label]["f1-score"]
        np.savetxt(
            OUTPUT / f"{matrix_name}_{model_name}_confusion_matrix.csv",
            np.asarray(result["confusion_matrix"]),
            delimiter=",",
            fmt="%d",
        )
        rows.append(row)
    return pd.DataFrame(rows)


def exact_mcnemar(first: np.ndarray, second: np.ndarray, truth: np.ndarray) -> dict:
    first_correct = first == truth
    second_correct = second == truth
    b = int((~first_correct & second_correct).sum())
    c = int((first_correct & ~second_correct).sum())
    if b + c == 0:
        p_value = 1.0
    else:
        p_value = 2 * binom.cdf(min(b, c), b + c, 0.5)
        p_value = min(1.0, p_value)
    return {
        "first_to_second_correct": b,
        "first_to_second_incorrect": c,
        "exact_mcnemar_two_sided_p": p_value,
    }


def acquisition_features(record_ids: list[str]) -> pd.DataFrame:
    rows = []
    modalities = ("eeg", "emg", "eog", "ecg")
    for record_id in record_ids:
        payload = json.loads(
            (ROOT / f"results/checkpoints/records/{record_id}.json").read_text(
                encoding="utf-8"
            )
        )
        row = {"record_id": record_id}
        for modality in modalities:
            channels = [
                channel for channel in payload["channels"]
                if channel.get("modality") == modality
            ]
            row[f"{modality}_channel_count"] = len(channels)
            row[f"{modality}_native_rates_hz"] = ";".join(
                str(value) for value in sorted({
                    float(channel["native_sfreq_hz"]) for channel in channels
                })
            )
            row[f"{modality}_channel_labels"] = ";".join(sorted(
                channel.get("feature_channel", channel["channel"])
                for channel in channels
            ))
        rows.append(row)
    return pd.DataFrame(rows)


def train_acquisition(
    frame: pd.DataFrame,
    splits: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[pd.DataFrame, dict]:
    assignments = pd.read_csv(ASSIGNMENTS)
    acquisition = acquisition_features(assignments["record_id"].tolist())
    acquisition = assignments.merge(acquisition, on="record_id", validate="one_to_one")
    numeric = [column for column in acquisition if column.endswith("_channel_count")]
    categorical = [
        column for column in acquisition
        if column.endswith("_native_rates_hz") or column.endswith("_channel_labels")
    ]
    output_rows = []
    predictions = {}

    for tree_count in (300, 500):
        pooled = np.empty(len(acquisition), dtype=object)
        fold_rows = []
        for fold_index, (train, test) in enumerate(splits):
            preprocessing = ColumnTransformer([
                ("numeric", SimpleImputer(strategy="median", keep_empty_features=True), numeric),
                ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
            ])
            estimator = make_pipeline(
                preprocessing,
                RandomForestClassifier(
                    n_estimators=tree_count,
                    class_weight="balanced_subsample",
                    random_state=42,
                    n_jobs=-1,
                ),
            )
            estimator.fit(
                acquisition.iloc[train][numeric + categorical],
                acquisition.iloc[train]["label"],
            )
            prediction = estimator.predict(
                acquisition.iloc[test][numeric + categorical]
            )
            pooled[test] = prediction
            truth = acquisition.iloc[test]["label"].to_numpy()
            fold_rows.append({
                "tree_count": tree_count,
                "fold": fold_index,
                "test_subject_count": len(test),
                "balanced_accuracy": balanced_accuracy_score(truth, prediction),
                "macro_f1": f1_score(truth, prediction, labels=LABELS, average="macro"),
                "accuracy": accuracy_score(truth, prediction),
            })
            output_rows.append(fold_rows[-1])

        truth = acquisition["label"].to_numpy()
        matrix = confusion_matrix(truth, pooled, labels=LABELS)
        report = classification_report(
            truth, pooled, labels=LABELS, output_dict=True, zero_division=0
        )
        predictions[str(tree_count)] = pooled
        pd.DataFrame({
            "record_id": acquisition["record_id"],
            "subject_id": acquisition["subject_id"],
            "label": truth,
            "prediction": pooled,
            "fold": acquisition["fold"],
        }).to_csv(
            OUTPUT / f"acquisition_only_{tree_count}_oof_predictions.csv",
            index=False,
        )

        pooled_result = {
            "tree_count": tree_count,
            "balanced_accuracy": balanced_accuracy_score(truth, pooled),
            "macro_f1": f1_score(truth, pooled, labels=LABELS, average="macro"),
            "accuracy": accuracy_score(truth, pooled),
            "per_class": {label: report[label] for label in LABELS},
            "confusion_matrix": matrix.tolist(),
        }
        np.savetxt(
            OUTPUT / f"acquisition_only_{tree_count}_confusion_matrix.csv",
            matrix,
            delimiter=",",
            fmt="%d",
        )
    fold_table = pd.DataFrame(output_rows)
    fold_table.to_csv(OUTPUT / "acquisition_only_fold_metrics.csv", index=False)
    return fold_table, predictions


def train_sensitivity(
    frame: pd.DataFrame,
    splits: list[tuple[np.ndarray, np.ndarray]],
    output_name: str,
) -> tuple[dict, pd.DataFrame]:
    rows = []
    predictions = {}
    metrics = {}

    for model_name, prefixes in MODEL_PREFIXES.items():
        columns = feature_columns(frame, prefixes)
        pooled = np.empty(len(frame), dtype=object)
        for fold_index, (train, test) in enumerate(splits):
            training = frame.iloc[train][columns]
            selected = [
                column for column in columns
                if not training[column].isna().all()
            ]
            constant = [
                column for column in selected
                if training[column].nunique(dropna=True) <= 1
            ]
            removed_all_missing = [
                column for column in columns
                if training[column].isna().all()
            ]
            usable = selected
            training_missing = int(frame.iloc[train][usable].isna().sum().sum())
            test_missing = int(frame.iloc[test][usable].isna().sum().sum())
            estimator = make_pipeline(
                SimpleImputer(strategy="median", keep_empty_features=True),
                RandomForestClassifier(
                    n_estimators=500,
                    class_weight="balanced_subsample",
                    random_state=42,
                    n_jobs=-1,
                ),
            )
            estimator.fit(frame.iloc[train][usable], frame.iloc[train]["label"])
            prediction = estimator.predict(frame.iloc[test][usable])
            pooled[test] = prediction
            truth = frame.iloc[test]["label"].to_numpy()
            rows.append({
                "matrix": output_name,
                "model": model_name,
                "fold": fold_index,
                "candidate_features": len(columns),
                "constant_training_features_removed": len(constant),
                "all_training_missing_features_removed": len(removed_all_missing),
                "selected_features": len(usable),
                "training_missing_cells_imputed": training_missing,
                "test_missing_cells_imputed": test_missing,
                "balanced_accuracy": balanced_accuracy_score(truth, prediction),
                "macro_f1": f1_score(truth, prediction, labels=LABELS, average="macro"),
            })
        truth = frame["label"].to_numpy()
        predictions[model_name] = pooled
        metrics[model_name] = {
            "balanced_accuracy": balanced_accuracy_score(truth, pooled),
            "macro_f1": f1_score(truth, pooled, labels=LABELS, average="macro"),
        }
        pd.DataFrame({
            "record_id": frame["record_id"],
            "subject_id": frame["subject_id"],
            "label": truth,
            "prediction": pooled,
            "fold": pd.read_csv(ASSIGNMENTS)["fold"].to_numpy(),
        }).to_csv(
            OUTPUT / f"{output_name}_sensitivity_{model_name}_oof_predictions.csv",
            index=False,
        )
    return metrics, pd.DataFrame(rows)


def main() -> None:
    started = time.time()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    original = pd.read_csv(FEATURES)
    assignments = pd.read_csv(ASSIGNMENTS)
    if len(original) != 84 or assignments["fold"].nunique() != 5:
        raise RuntimeError("Recovered data do not define the required 84-record/5-fold audit")
    splits = exact_assignments(original)

    original_results, original_folds, original_predictions = train_models(
        original, splits, "original_reproduction"
    )
    original_metrics = model_metric_table(
        original_results, "original_reproduction"
    )
    original_metrics.to_csv(
        OUTPUT / "primary_metrics_verified.csv", index=False
    )

    saved_predictions = {}
    prediction_agreement_rows = []
    for model_name in MODEL_PREFIXES:
        saved = pd.read_csv(
            ORIGINAL_MODELS / (
                "eeg_oof_predictions.csv"
                if model_name == "eeg"
                else "eeg_eog_emg_oof_predictions.csv"
                if model_name == "eeg_eog_emg"
                else "eeg_eog_emg_ecg_oof_predictions.csv"
            )
        )
        regenerated = original_predictions[model_name]
        agreement = int(np.sum(saved["prediction"].to_numpy() == regenerated))
        saved_predictions[model_name] = saved["prediction"].to_numpy()
        prediction_agreement_rows.append({
            "model": model_name,
            "prediction_count": len(regenerated),
            "matching_predictions": agreement,
            "disagreeing_predictions": len(regenerated) - agreement,
            "prediction_agreement_fraction": agreement / len(regenerated),
        })
    pd.DataFrame(prediction_agreement_rows).to_csv(
        OUTPUT / "original_prediction_agreement.csv", index=False
    )

    corrected, aggregation_audit = corrected_candidate_matrix(original)
    corrected.to_csv(CORRECTED_FEATURES, index=False, compression="gzip")
    aggregation_audit.to_csv(OUTPUT / "aggregation_audit.csv", index=False)

    corrected_results, corrected_folds, corrected_predictions = train_models(
        corrected, splits, "corrected_finite"
    )
    corrected_metrics = model_metric_table(
        corrected_results, "corrected_finite"
    )
    corrected_metrics.to_csv(
        OUTPUT / "corrected_model_metrics.csv", index=False
    )

    missing_original, missing_original_folds, missing_original_predictions = train_models(
        original, splits, "missingness_original", binary_missingness=True
    )
    missing_original_metrics = model_metric_table(
        missing_original, "missingness_original"
    )
    missing_original_metrics.to_csv(
        OUTPUT / "missingness_only_metrics.csv", index=False
    )

    missing_corrected, missing_corrected_folds, missing_corrected_predictions = train_models(
        corrected, splits, "missingness_corrected", binary_missingness=True
    )
    missing_corrected_metrics = model_metric_table(
        missing_corrected, "missingness_corrected"
    )
    missing_corrected_metrics.to_csv(
        OUTPUT / "missingness_corrected_only_metrics.csv", index=False
    )

    acquisition_folds, acquisition_predictions = train_acquisition(original, splits)
    acquisition_rows = []
    truth = original["label"].to_numpy()
    for tree_count in (300, 500):
        prediction = acquisition_predictions[str(tree_count)]
        matrix = confusion_matrix(truth, prediction, labels=LABELS)
        report = classification_report(
            truth, prediction, labels=LABELS, output_dict=True, zero_division=0
        )
        row = {
            "tree_count": tree_count,
            "balanced_accuracy": balanced_accuracy_score(truth, prediction),
            "macro_f1": f1_score(truth, prediction, labels=LABELS, average="macro"),
            "accuracy": accuracy_score(truth, prediction),
        }
        for label in LABELS:
            row[f"{label}_precision"] = report[label]["precision"]
            row[f"{label}_recall"] = report[label]["recall"]
            row[f"{label}_f1"] = report[label]["f1-score"]
        row["confusion_matrix"] = json.dumps(matrix.tolist())
        acquisition_rows.append(row)
    pd.DataFrame(acquisition_rows).to_csv(
        OUTPUT / "acquisition_only_metrics.csv", index=False
    )

    sensitivity_original, sensitivity_original_fold = train_sensitivity(
        original, splits, "original"
    )
    sensitivity_corrected, sensitivity_corrected_fold = train_sensitivity(
        corrected, splits, "corrected"
    )
    sensitivity_all = pd.concat(
        [sensitivity_original_fold, sensitivity_corrected_fold],
        ignore_index=True,
    )
    sensitivity_all.to_csv(
        OUTPUT / "fold_feature_availability.csv", index=False
    )

    availability_rows = []
    constant_rows = []
    for matrix_name, frame in (
        ("original", original),
        ("corrected", corrected),
    ):
        physiology = feature_columns(frame, ("eeg__", "emg__", "eog__", "ecg__"))
        for modality in ("eeg", "emg", "eog", "ecg"):
            columns = [column for column in physiology if column.startswith(f"{modality}__")]
            availability_rows.append({
                "matrix": matrix_name,
                "modality": modality,
                "feature_count": len(columns),
                "missing_cells": int(frame[columns].isna().sum().sum()),
                "total_cells": int(frame[columns].size),
                "missing_fraction": float(frame[columns].isna().sum().sum() / frame[columns].size),
                "all_missing_features": int(frame[columns].isna().all(axis=0).sum()),
                "constant_features": int(sum(
                    frame[column].nunique(dropna=True) <= 1 for column in columns
                )),
            })
            for column in columns:
                constant_rows.append({
                    "matrix": matrix_name,
                    "modality": modality,
                    "feature": column,
                    "missing_count": int(frame[column].isna().sum()),
                    "missing_fraction": float(frame[column].isna().mean()),
                    "constant": bool(frame[column].nunique(dropna=True) <= 1),
                    "unique_nonmissing_count": int(frame[column].nunique(dropna=True)),
                })
    pd.DataFrame(availability_rows).to_csv(
        OUTPUT / "feature_availability.csv", index=False
    )
    pd.DataFrame(constant_rows).to_csv(
        OUTPUT / "feature_missingness_by_class.csv", index=False
    )

    class_missing_rows = []
    for matrix_name, frame in (("original", original), ("corrected", corrected)):
        physiology = feature_columns(frame, ("eeg__", "emg__", "eog__", "ecg__"))
        for label in LABELS:
            group = frame.loc[frame["label"].eq(label)]
            for modality in ("eeg", "emg", "eog", "ecg"):
                columns = [column for column in physiology if column.startswith(f"{modality}__")]
                missing = int(group[columns].isna().sum().sum())
                total = int(group[columns].size)
                class_missing_rows.append({
                    "matrix": matrix_name,
                    "diagnostic_class": label,
                    "modality": modality,
                    "missing_cells": missing,
                    "total_cells": total,
                    "missing_fraction": missing / total,
                })
    pd.DataFrame(class_missing_rows).to_csv(
        OUTPUT / "feature_missingness_by_class_modality.csv", index=False
    )

    majority_prediction = np.repeat("nfle", len(original))
    majority_matrix = confusion_matrix(truth, majority_prediction, labels=LABELS)
    majority_report = classification_report(
        truth, majority_prediction, labels=LABELS, output_dict=True, zero_division=0
    )
    majority_result = {
        "model": "majority_nfle",
        "balanced_accuracy": balanced_accuracy_score(truth, majority_prediction),
        "macro_f1": f1_score(truth, majority_prediction, labels=LABELS, average="macro"),
        "accuracy": accuracy_score(truth, majority_prediction),
        "feature_count": 0,
    }
    for label in LABELS:
        majority_result[f"{label}_precision"] = majority_report[label]["precision"]
        majority_result[f"{label}_recall"] = majority_report[label]["recall"]
        majority_result[f"{label}_f1"] = majority_report[label]["f1-score"]

    comparison_frames = [majority_result]
    for name, metrics in (
        ("original", original_results),
        ("corrected", corrected_results),
        ("missingness_original", missing_original),
        ("missingness_corrected", missing_corrected),
    ):
        for model_name, result in metrics.items():
            row = {
                "model": f"{name}_{model_name}",
                "balanced_accuracy": result["balanced_accuracy"],
                "macro_f1": result["macro_f1"],
                "accuracy": result["accuracy"],
                "feature_count": result["feature_count"],
            }
            for label in LABELS:
                row[f"{label}_precision"] = result["per_class"][label]["precision"]
                row[f"{label}_recall"] = result["per_class"][label]["recall"]
                row[f"{label}_f1"] = result["per_class"][label]["f1-score"]
            comparison_frames.append(row)
    for tree_count in (300, 500):
        prediction = acquisition_predictions[str(tree_count)]
        report = classification_report(
            truth, prediction, labels=LABELS, output_dict=True, zero_division=0
        )
        row = {
            "model": f"acquisition_only_{tree_count}",
            "balanced_accuracy": balanced_accuracy_score(truth, prediction),
            "macro_f1": f1_score(truth, prediction, labels=LABELS, average="macro"),
            "accuracy": accuracy_score(truth, prediction),
            "feature_count": len(acquisition_features(assignments["record_id"].tolist()).columns) - 1,
        }
        for label in LABELS:
            row[f"{label}_precision"] = report[label]["precision"]
            row[f"{label}_recall"] = report[label]["recall"]
            row[f"{label}_f1"] = report[label]["f1-score"]
        comparison_frames.append(row)
    pd.DataFrame(comparison_frames).to_csv(
        OUTPUT / "model_comparison.csv", index=False
    )

    paired_rows = []
    changes_rows = []
    comparison_pairs = [
        ("original_eeg", "original_eeg_eog_emg"),
        ("original_eeg_eog_emg", "original_eeg_eog_emg_ecg"),
        ("original_eeg", "original_eeg_eog_emg_ecg"),
        ("original_eeg_eog_emg_ecg", "corrected_eeg_eog_emg_ecg"),
    ]
    prediction_maps = {
        "original_eeg": original_predictions["eeg"],
        "original_eeg_eog_emg": original_predictions["eeg_eog_emg"],
        "original_eeg_eog_emg_ecg": original_predictions["eeg_eog_emg_ecg"],
        "corrected_eeg_eog_emg_ecg": corrected_predictions["eeg_eog_emg_ecg"],
    }
    for first_name, second_name in comparison_pairs:
        first = prediction_maps[first_name]
        second = prediction_maps[second_name]
        ba_difference = (
            balanced_accuracy_score(truth, second)
            - balanced_accuracy_score(truth, first)
        )
        f1_difference = (
            f1_score(truth, second, labels=LABELS, average="macro")
            - f1_score(truth, first, labels=LABELS, average="macro")
        )
        mcnemar = exact_mcnemar(first, second, truth)
        paired_rows.append({
            "comparison": f"{first_name} vs {second_name}",
            "balanced_accuracy_difference_second_minus_first": ba_difference,
            "macro_f1_difference_second_minus_first": f1_difference,
            **mcnemar,
        })
        for index, record_id in enumerate(original["record_id"]):
            first_correct = first[index] == truth[index]
            second_correct = second[index] == truth[index]
            changes_rows.append({
                "record_id": record_id,
                "comparison": f"{first_name} vs {second_name}",
                "true_label": truth[index],
                "first_prediction": first[index],
                "second_prediction": second[index],
                "first_correct": first_correct,
                "second_correct": second_correct,
                "corrected": bool(not first_correct and second_correct),
                "regressed": bool(first_correct and not second_correct),
            })
    pd.DataFrame(paired_rows).to_csv(
        OUTPUT / "statistical_comparisons.csv", index=False
    )
    pd.DataFrame(changes_rows).to_csv(
        OUTPUT / "paired_prediction_changes.csv", index=False
    )

    report = {
        "analysis": "final_pipeline_audit_v1",
        "scope": "Phases 3-6",
        "branch": "audit/phases-1-3",
        "runtime_seconds": time.time() - started,
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "original_feature_dataset_sha256": hashlib.sha256(FEATURES.read_bytes()).hexdigest(),
        "corrected_feature_dataset_sha256": hashlib.sha256(CORRECTED_FEATURES.read_bytes()).hexdigest(),
        "participant_count": len(original),
        "corrected_feature_dataset": str(CORRECTED_FEATURES),
        "original_model_prediction_agreement": prediction_agreement_rows,
        "ecg_aggregation_changed_value_count": len(aggregation_audit),
        "ecg_aggregation_changed_feature_count": int(
            aggregation_audit["feature"].nunique()
        ) if not aggregation_audit.empty else 0,
        "ecg_aggregation_affected_record_count": int(
            aggregation_audit["record_id"].nunique()
        ) if not aggregation_audit.empty else 0,
        "ecg_aggregation_missing_to_finite_count": int(
            aggregation_audit["missing_to_finite"].sum()
        ) if not aggregation_audit.empty else 0,
        "ecg_aggregation_finite_to_missing_count": int(
            aggregation_audit["finite_to_missing"].sum()
        ) if not aggregation_audit.empty else 0,
    }
    (OUTPUT / "execution_report.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
