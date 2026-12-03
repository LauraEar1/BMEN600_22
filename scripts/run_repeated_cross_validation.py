from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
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
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder


ROOT = Path(__file__).resolve().parents[1]
CORRECTED_FEATURES = (
    ROOT / "results/features/physiology_primary_84_v2_corrected_finite_v1.csv.gz"
)
OUTPUT = ROOT / "results/analysis/final_pipeline_audit_v1"
SEEDS = [42, 123, 2026, 314, 2718]
LABELS = ["control", "nfle", "rbd", "plm"]
MODEL_PREFIXES = {
    "eeg": ("eeg__",),
    "eeg_eog_emg": ("eeg__", "eog__", "emg__"),
    "eeg_eog_emg_ecg": ("eeg__", "eog__", "emg__", "ecg__"),
}


def make_splits(frame: pd.DataFrame, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    splits = list(
        splitter.split(
            frame,
            frame["label"].to_numpy(),
            groups=frame["subject_id"].to_numpy(),
        )
    )
    assigned = np.concatenate([test for _, test in splits])
    if sorted(assigned.tolist()) != list(range(len(frame))):
        raise RuntimeError(f"Seed {seed} does not partition all 84 rows exactly once")
    for train, test in splits:
        train_ids = set(frame.iloc[train]["subject_id"])
        test_ids = set(frame.iloc[test]["subject_id"])
        if train_ids & test_ids:
            raise RuntimeError(f"Seed {seed} leaks subject groups")
        if set(frame.iloc[test]["label"]) != set(LABELS):
            raise RuntimeError(f"Seed {seed} has a fold missing a diagnostic class")
    return splits


def feature_columns(frame: pd.DataFrame, prefixes: tuple[str, ...]) -> list[str]:
    return [column for column in frame.columns if column.startswith(prefixes)]


def train_fixed_forest(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_test: pd.DataFrame,
):
    estimator = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        RandomForestClassifier(
            n_estimators=500,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        ),
    )
    estimator.fit(x_train, y_train)
    return estimator.predict(x_test)


def acquisition_frame(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for record_id in frame["record_id"]:
        payload = json.loads(
            (ROOT / f"results/checkpoints/records/{record_id}.json").read_text(
                encoding="utf-8"
            )
        )
        row = {"record_id": record_id}
        for modality in ("eeg", "emg", "eog", "ecg"):
            channels = [
                channel
                for channel in payload["channels"]
                if channel.get("modality") == modality
            ]
            row[f"{modality}_channel_count"] = len(channels)
            row[f"{modality}_native_rates_hz"] = ";".join(
                str(value)
                for value in sorted({
                    float(channel["native_sfreq_hz"]) for channel in channels
                })
            )
            row[f"{modality}_channel_labels"] = ";".join(
                sorted(
                    channel.get("feature_channel", channel["channel"])
                    for channel in channels
                )
            )
        rows.append(row)
    return pd.DataFrame(rows)


def metric_row(
    repetition: int,
    seed: int,
    model_name: str,
    truth: np.ndarray,
    prediction: np.ndarray,
) -> dict:
    report = classification_report(
        truth, prediction, labels=LABELS, output_dict=True, zero_division=0
    )
    return {
        "repetition": repetition,
        "seed": seed,
        "model": model_name,
        "balanced_accuracy": balanced_accuracy_score(truth, prediction),
        "macro_f1": f1_score(truth, prediction, labels=LABELS, average="macro"),
        "accuracy": accuracy_score(truth, prediction),
        **{
            f"{label}_recall": report[label]["recall"]
            for label in LABELS
        },
    }


def main() -> None:
    started = time.time()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(CORRECTED_FEATURES)
    if len(frame) != 84 or frame["record_id"].nunique() != 84:
        raise RuntimeError("Corrected matrix must contain 84 unique recordings")

    assignment_rows = []
    pooled_rows = []
    fold_rows = []
    prediction_rows = []
    paired_rows = []

    acquisition = acquisition_frame(frame)
    acquisition = frame[["record_id", "subject_id", "label"]].merge(
        acquisition, on="record_id", validate="one_to_one"
    )
    numeric = [
        column for column in acquisition.columns
        if column.endswith("_channel_count")
    ]
    categorical = [
        column for column in acquisition.columns
        if column.endswith("_native_rates_hz")
        or column.endswith("_channel_labels")
    ]

    for repetition, seed in enumerate(SEEDS, start=1):
        splits = make_splits(frame, seed)
        fold_assignment = np.full(len(frame), -1, dtype=int)
        for fold, (_, test) in enumerate(splits):
            fold_assignment[test] = fold
            assignment_rows.extend(
                {
                    "repetition": repetition,
                    "seed": seed,
                    "fold": fold,
                    "record_id": frame.iloc[index]["record_id"],
                    "subject_id": frame.iloc[index]["subject_id"],
                    "label": frame.iloc[index]["label"],
                    "partition": "test",
                }
                for index in test
            )

        predictions: dict[str, np.ndarray] = {}
        for model_name, prefixes in MODEL_PREFIXES.items():
            columns = feature_columns(frame, prefixes)
            pooled = np.empty(len(frame), dtype=object)
            for fold, (train, test) in enumerate(splits):
                prediction = train_fixed_forest(
                    frame.iloc[train][columns],
                    frame.iloc[train]["label"],
                    frame.iloc[test][columns],
                )
                pooled[test] = prediction
                truth = frame.iloc[test]["label"].to_numpy()
                report = classification_report(
                    truth, prediction, labels=LABELS,
                    output_dict=True, zero_division=0,
                )
                fold_rows.append({
                    "repetition": repetition,
                    "seed": seed,
                    "fold": fold,
                    "model": model_name,
                    "test_subject_count": len(test),
                    "balanced_accuracy": balanced_accuracy_score(truth, prediction),
                    "macro_f1": f1_score(
                        truth, prediction, labels=LABELS, average="macro"
                    ),
                    "accuracy": accuracy_score(truth, prediction),
                    **{
                        f"{label}_recall": report[label]["recall"]
                        for label in LABELS
                    },
                })
            predictions[model_name] = pooled
            truth = frame["label"].to_numpy()
            pooled_rows.append(
                metric_row(repetition, seed, model_name, truth, pooled)
            )
            for index, record_id in enumerate(frame["record_id"]):
                prediction_rows.append({
                    "repetition": repetition,
                    "seed": seed,
                    "fold": int(fold_assignment[index]),
                    "model": model_name,
                    "record_id": record_id,
                    "subject_id": frame.iloc[index]["subject_id"],
                    "label": frame.iloc[index]["label"],
                    "prediction": pooled[index],
                })

        missing_predictions: dict[str, np.ndarray] = {}
        for model_name, prefixes in MODEL_PREFIXES.items():
            columns = feature_columns(frame, prefixes)
            pooled = np.empty(len(frame), dtype=object)
            missing_name = f"missingness_{model_name}"
            for fold, (train, test) in enumerate(splits):
                X_train = frame.iloc[train][columns].isna().astype(int)
                X_test = frame.iloc[test][columns].isna().astype(int)
                estimator = RandomForestClassifier(
                    n_estimators=500,
                    class_weight="balanced_subsample",
                    random_state=42,
                    n_jobs=-1,
                )
                estimator.fit(X_train, frame.iloc[train]["label"])
                prediction = estimator.predict(X_test)
                pooled[test] = prediction
                truth = frame.iloc[test]["label"].to_numpy()
                report = classification_report(
                    truth, prediction, labels=LABELS,
                    output_dict=True, zero_division=0,
                )
                fold_rows.append({
                    "repetition": repetition,
                    "seed": seed,
                    "fold": fold,
                    "model": missing_name,
                    "test_subject_count": len(test),
                    "balanced_accuracy": balanced_accuracy_score(truth, prediction),
                    "macro_f1": f1_score(
                        truth, prediction, labels=LABELS, average="macro"
                    ),
                    "accuracy": accuracy_score(truth, prediction),
                    **{
                        f"{label}_recall": report[label]["recall"]
                        for label in LABELS
                    },
                })
            missing_predictions[missing_name] = pooled
            truth = frame["label"].to_numpy()
            pooled_rows.append(
                metric_row(repetition, seed, missing_name, truth, pooled)
            )
            for index, record_id in enumerate(frame["record_id"]):
                prediction_rows.append({
                    "repetition": repetition,
                    "seed": seed,
                    "fold": int(fold_assignment[index]),
                    "model": missing_name,
                    "record_id": record_id,
                    "subject_id": frame.iloc[index]["subject_id"],
                    "label": frame.iloc[index]["label"],
                    "prediction": pooled[index],
                })

        acquisition_predictions = np.empty(len(frame), dtype=object)
        for fold, (train, test) in enumerate(splits):
            preprocessing = ColumnTransformer([
                (
                    "numeric",
                    SimpleImputer(strategy="median", keep_empty_features=True),
                    numeric,
                ),
                (
                    "categorical",
                    OneHotEncoder(handle_unknown="ignore"),
                    categorical,
                ),
            ])
            estimator = make_pipeline(
                preprocessing,
                RandomForestClassifier(
                    n_estimators=500,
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
            acquisition_predictions[test] = prediction
            truth = frame.iloc[test]["label"].to_numpy()
            report = classification_report(
                truth, prediction, labels=LABELS,
                output_dict=True, zero_division=0,
            )
            fold_rows.append({
                "repetition": repetition,
                "seed": seed,
                "fold": fold,
                "model": "acquisition_only",
                "test_subject_count": len(test),
                "balanced_accuracy": balanced_accuracy_score(truth, prediction),
                "macro_f1": f1_score(
                    truth, prediction, labels=LABELS, average="macro"
                ),
                "accuracy": accuracy_score(truth, prediction),
                **{
                    f"{label}_recall": report[label]["recall"]
                    for label in LABELS
                },
            })
        truth = frame["label"].to_numpy()
        pooled_rows.append(
            metric_row(
                repetition,
                seed,
                "acquisition_only",
                truth,
                acquisition_predictions,
            )
        )
        for index, record_id in enumerate(frame["record_id"]):
            prediction_rows.append({
                "repetition": repetition,
                "seed": seed,
                "fold": int(fold_assignment[index]),
                "model": "acquisition_only",
                "record_id": record_id,
                "subject_id": frame.iloc[index]["subject_id"],
                "label": frame.iloc[index]["label"],
                "prediction": acquisition_predictions[index],
            })

        paired_pairs = [
            ("eeg", "eeg_eog_emg"),
            ("eeg_eog_emg", "eeg_eog_emg_ecg"),
            ("eeg", "eeg_eog_emg_ecg"),
            ("missingness_eeg", "missingness_eeg_eog_emg"),
            (
                "missingness_eeg_eog_emg",
                "missingness_eeg_eog_emg_ecg",
            ),
        ]
        all_predictions = {**predictions, **missing_predictions}
        all_predictions["acquisition_only"] = acquisition_predictions
        for first_name, second_name in paired_pairs:
            first = all_predictions[first_name]
            second = all_predictions[second_name]
            paired_rows.append({
                "repetition": repetition,
                "seed": seed,
                "comparison": f"{first_name} vs {second_name}",
                "balanced_accuracy_difference": (
                    balanced_accuracy_score(truth, second)
                    - balanced_accuracy_score(truth, first)
                ),
                "macro_f1_difference": (
                    f1_score(truth, second, labels=LABELS, average="macro")
                    - f1_score(truth, first, labels=LABELS, average="macro")
                ),
                "accuracy_difference": (
                    accuracy_score(truth, second)
                    - accuracy_score(truth, first)
                ),
            })

    assignment_table = pd.DataFrame(assignment_rows)
    assignment_table.to_csv(
        OUTPUT / "repeated_cv_fold_assignments.csv", index=False
    )
    pooled_table = pd.DataFrame(pooled_rows)
    pooled_table.to_csv(
        OUTPUT / "repeated_cv_metrics.csv", index=False
    )
    fold_table = pd.DataFrame(fold_rows)
    fold_table.to_csv(
        OUTPUT / "repeated_cv_fold_metrics.csv", index=False
    )
    pd.DataFrame(prediction_rows).to_csv(
        OUTPUT / "repeated_cv_oof_predictions.csv", index=False
    )
    pd.DataFrame(paired_rows).to_csv(
        OUTPUT / "repeated_cv_paired_differences.csv", index=False
    )

    summary_rows = []
    metric_names = [
        "balanced_accuracy",
        "macro_f1",
        "accuracy",
        "control_recall",
        "nfle_recall",
        "rbd_recall",
        "plm_recall",
    ]
    for model_name in pooled_table["model"].unique():
        subset = pooled_table.loc[pooled_table["model"].eq(model_name)]
        for metric_name in metric_names:
            values = subset[metric_name]
            summary_rows.append({
                "model": model_name,
                "metric": metric_name,
                "mean": values.mean(),
                "standard_deviation": values.std(ddof=1),
                "minimum": values.min(),
                "maximum": values.max(),
                "repetition_count": len(values),
            })
    pd.DataFrame(summary_rows).to_csv(
        OUTPUT / "repeated_cv_summary.csv", index=False
    )

    report = {
        "analysis": "repeated_cross_validation",
        "participant_count": len(frame),
        "seeds": SEEDS,
        "folds": 5,
        "random_forest_seed": 42,
        "n_estimators": 500,
        "class_weight": "balanced_subsample",
        "feature_matrix": str(CORRECTED_FEATURES),
        "runtime_seconds": time.time() - started,
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
    }
    (OUTPUT / "repeated_cv_execution_report.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
