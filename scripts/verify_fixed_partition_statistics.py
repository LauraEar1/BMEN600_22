from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    f1_score,
)


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/analysis/final_pipeline_audit_v1"
MODEL_DIR = ROOT / "results/models/primary_physiology_84_v2"
LABELS = ["control", "nfle", "rbd", "plm"]
FILES = {
    "eeg": "eeg_oof_predictions.csv",
    "eeg_eog_emg": "eeg_eog_emg_oof_predictions.csv",
    "eeg_eog_emg_ecg": "eeg_eog_emg_ecg_oof_predictions.csv",
}


def bootstrap_comparison(
    truth: np.ndarray,
    first: np.ndarray,
    second: np.ndarray,
    seed: int,
    repetitions: int = 10000,
) -> dict:
    rng = np.random.default_rng(seed)
    ba_differences = []
    f1_differences = []
    for _ in range(repetitions):
        indices = []
        for label in LABELS:
            label_indices = np.flatnonzero(truth == label)
            indices.extend(
                rng.choice(label_indices, size=len(label_indices), replace=True)
            )
        resampled = np.asarray(indices, dtype=int)
        ba_differences.append(
            balanced_accuracy_score(truth[resampled], second[resampled])
            - balanced_accuracy_score(truth[resampled], first[resampled])
        )
        f1_differences.append(
            f1_score(
                truth[resampled],
                second[resampled],
                labels=LABELS,
                average="macro",
            )
            - f1_score(
                truth[resampled],
                first[resampled],
                labels=LABELS,
                average="macro",
            )
        )
    return {
        "ba_ci_low": float(np.percentile(ba_differences, 2.5)),
        "ba_ci_high": float(np.percentile(ba_differences, 97.5)),
        "f1_ci_low": float(np.percentile(f1_differences, 2.5)),
        "f1_ci_high": float(np.percentile(f1_differences, 97.5)),
    }


def exact_mcnemar(truth: np.ndarray, first: np.ndarray, second: np.ndarray) -> dict:
    first_correct = first == truth
    second_correct = second == truth
    first_correct_second_incorrect = int(
        (first_correct & ~second_correct).sum()
    )
    first_incorrect_second_correct = int(
        (~first_correct & second_correct).sum()
    )
    discordant = (
        first_correct_second_incorrect + first_incorrect_second_correct
    )
    if discordant:
        p_value = float(
            2
            * binom.cdf(
                min(
                    first_correct_second_incorrect,
                    first_incorrect_second_correct,
                ),
                discordant,
                0.5,
            )
        )
        p_value = min(1.0, p_value)
    else:
        p_value = 1.0
    return {
        "first_correct_second_incorrect": first_correct_second_incorrect,
        "first_incorrect_second_correct": first_incorrect_second_correct,
        "exact_mcnemar_two_sided_p": p_value,
    }


def main() -> None:
    predictions = {
        name: pd.read_csv(MODEL_DIR / filename)
        for name, filename in FILES.items()
    }
    truth = predictions["eeg"]["label"].to_numpy()
    assignments = pd.read_csv(MODEL_DIR / "fold_assignments.csv")
    bootstrap_rows = []
    mcnemar_rows = []
    change_rows = []
    recall_rows = []

    for pair_index, (first_name, second_name) in enumerate([
        ("eeg", "eeg_eog_emg"),
        ("eeg_eog_emg", "eeg_eog_emg_ecg"),
        ("eeg", "eeg_eog_emg_ecg"),
    ], start=1):
        first = predictions[first_name]["prediction"].to_numpy()
        second = predictions[second_name]["prediction"].to_numpy()
        first_report = classification_report(
            truth, first, labels=LABELS, output_dict=True, zero_division=0
        )
        second_report = classification_report(
            truth, second, labels=LABELS, output_dict=True, zero_division=0
        )
        bootstrap = bootstrap_comparison(
            truth, first, second, seed=41 + pair_index
        )
        ba_difference = (
            balanced_accuracy_score(truth, second)
            - balanced_accuracy_score(truth, first)
        )
        f1_difference = (
            f1_score(truth, second, labels=LABELS, average="macro")
            - f1_score(truth, first, labels=LABELS, average="macro")
        )
        bootstrap_rows.append({
            "comparison": f"{first_name} vs {second_name}",
            "balanced_accuracy_difference": ba_difference,
            "macro_f1_difference": f1_difference,
            **bootstrap,
            "bootstrap_repetitions": 10000,
            "bootstrap_seed": 41 + pair_index,
            "method": "paired subject bootstrap stratified within true diagnostic class",
            "limitation": "fixed out-of-fold predictions; retraining uncertainty excluded",
        })
        mcnemar = exact_mcnemar(truth, first, second)
        mcnemar_rows.append({
            "comparison": f"{first_name} vs {second_name}",
            "first_model": first_name,
            "second_model": second_name,
            "n_subjects": len(truth),
            **mcnemar,
        })
        for index, record_id in enumerate(predictions[first_name]["record_id"]):
            first_correct = first[index] == truth[index]
            second_correct = second[index] == truth[index]
            change_rows.append({
                "comparison": f"{first_name} vs {second_name}",
                "record_id": record_id,
                "true_label": truth[index],
                "first_prediction": first[index],
                "second_prediction": second[index],
                "first_correct": first_correct,
                "second_correct": second_correct,
                "change": (
                    "incorrect_to_correct"
                    if not first_correct and second_correct
                    else "correct_to_incorrect"
                    if first_correct and not second_correct
                    else "both_correct"
                    if first_correct and second_correct
                    else "both_incorrect"
                ),
            })
        for label in LABELS:
            recall_rows.append({
                "comparison": f"{first_name} vs {second_name}",
                "diagnostic_class": label,
                "first_recall": first_report[label]["recall"],
                "second_recall": second_report[label]["recall"],
                "difference_second_minus_first": (
                    second_report[label]["recall"]
                    - first_report[label]["recall"]
                ),
            })

    pd.DataFrame(bootstrap_rows).to_csv(
        OUTPUT / "fixed_partition_bootstrap_comparisons.csv", index=False
    )
    pd.DataFrame(mcnemar_rows).to_csv(
        OUTPUT / "fixed_partition_mcnemar_tests.csv", index=False
    )
    pd.DataFrame(change_rows).to_csv(
        OUTPUT / "fixed_partition_prediction_changes.csv", index=False
    )
    pd.DataFrame(recall_rows).to_csv(
        OUTPUT / "fixed_partition_class_recall_differences.csv", index=False
    )
    print(
        json.dumps(
            {
                "participant_count": len(truth),
                "bootstrap_repetitions": 10000,
                "paired_comparisons": len(bootstrap_rows),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
