from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/analysis/final_pipeline_audit_v1/supplementary_figures"
DATA = ROOT / "results/analysis/final_pipeline_audit_v1"
COLOURS = {
    "physiological": "#0072B2",
    "missingness": "#E69F00",
    "acquisition": "#009E73",
    "baseline": "#CC79A7",
}


def save(fig: plt.Figure, name: str) -> None:
    fig.tight_layout()
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(OUTPUT / f"{name}.{suffix}", dpi=300)
    plt.close(fig)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    comparison = pd.read_csv(DATA / "model_comparison.csv")
    selected = pd.DataFrame([
        {
            "label": "Majority",
            "group": "baseline",
            "balanced_accuracy": comparison.loc[
                comparison["model"].eq("majority_nfle"),
                "balanced_accuracy",
            ].iloc[0],
            "macro_f1": comparison.loc[
                comparison["model"].eq("majority_nfle"),
                "macro_f1",
            ].iloc[0],
        },
        *[
            {
                "label": label.replace("_", " ").upper(),
                "group": "physiological",
                "balanced_accuracy": comparison.loc[
                    comparison["model"].eq(model),
                    "balanced_accuracy",
                ].iloc[0],
                "macro_f1": comparison.loc[
                    comparison["model"].eq(model),
                    "macro_f1",
                ].iloc[0],
            }
            for model, label in [
                ("original_eeg", "EEG"),
                ("original_eeg_eog_emg", "EEG + EMG + EOG"),
                ("original_eeg_eog_emg_ecg", "EEG + EMG + EOG + ECG"),
            ]
        ],
        *[
            {
                "label": label,
                "group": "missingness",
                "balanced_accuracy": comparison.loc[
                    comparison["model"].eq(model),
                    "balanced_accuracy",
                ].iloc[0],
                "macro_f1": comparison.loc[
                    comparison["model"].eq(model),
                    "macro_f1",
                ].iloc[0],
            }
            for model, label in [
                ("missingness_original_eeg", "Missing EEG"),
                (
                    "missingness_original_eeg_eog_emg",
                    "Missing EEG + EMG + EOG",
                ),
                (
                    "missingness_original_eeg_eog_emg_ecg",
                    "Missing all modalities",
                ),
            ]
        ],
        {
            "label": "Acquisition 500",
            "group": "acquisition",
            "balanced_accuracy": comparison.loc[
                comparison["model"].eq("acquisition_only_500"),
                "balanced_accuracy",
            ].iloc[0],
            "macro_f1": comparison.loc[
                comparison["model"].eq("acquisition_only_500"),
                "macro_f1",
            ].iloc[0],
        },
    ])

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for axis, metric, title in [
        (axes[0], "balanced_accuracy", "Balanced accuracy"),
        (axes[1], "macro_f1", "Macro-F1"),
    ]:
        bars = axis.bar(
            range(len(selected)),
            selected[metric],
            color=[
                COLOURS["baseline"]
                if group == "baseline"
                else COLOURS["physiological"]
                if group == "physiological"
                else COLOURS["missingness"]
                if group == "missingness"
                else COLOURS["acquisition"]
                for group in selected["group"]
            ],
        )
        axis.set_xticks(range(len(selected)), selected["label"], rotation=35, ha="right")
        axis.set_ylim(0, 1)
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.25)
        for bar, value in zip(bars, selected[metric]):
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.015,
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    fig.suptitle("Supplementary fixed-partition model comparison")
    save(fig, "supplementary_model_comparison")

    missingness = pd.read_csv(DATA / "feature_missingness_by_class_modality.csv")
    matrix = missingness.loc[
        missingness["matrix"].eq("original")
    ].pivot(
        index="diagnostic_class",
        columns="modality",
        values="missing_fraction",
    ).reindex(
        index=["control", "nfle", "rbd", "plm"],
        columns=["eeg", "emg", "eog", "ecg"],
    )
    fig, axis = plt.subplots(figsize=(7, 4.5))
    image = axis.imshow(matrix.to_numpy(), vmin=0, vmax=1, cmap="cividis", aspect="auto")
    axis.set_xticks(range(len(matrix.columns)), ["EEG", "EMG", "EOG", "ECG"])
    axis.set_yticks(
        range(len(matrix.index)),
        ["Control", "NFLE", "RBD", "PLM"],
    )
    axis.set_title("Physiological feature missingness by diagnostic class")
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(
                column,
                row,
                f"{matrix.iloc[row, column]:.1%}",
                ha="center",
                va="center",
                color="white" if matrix.iloc[row, column] > 0.75 else "black",
                fontsize=9,
            )
    fig.colorbar(image, ax=axis, label="Fraction missing")
    save(fig, "supplementary_feature_missingness")

    repeated = pd.read_csv(DATA / "repeated_cv_metrics.csv")
    repeated_names = [
        "eeg",
        "eeg_eog_emg",
        "eeg_eog_emg_ecg",
        "missingness_eeg",
        "missingness_eeg_eog_emg",
        "missingness_eeg_eog_emg_ecg",
        "acquisition_only",
    ]
    fig, axis = plt.subplots(figsize=(11, 5))
    positions = range(len(repeated_names))
    for model_index, model_name in enumerate(repeated_names):
        values = repeated.loc[
            repeated["model"].eq(model_name),
            "balanced_accuracy",
        ]
        axis.scatter(
            [model_index] * len(values),
            values,
            s=42,
            color=(
                COLOURS["missingness"]
                if model_name.startswith("missingness")
                else COLOURS["acquisition"]
                if model_name == "acquisition_only"
                else COLOURS["physiological"]
            ),
            alpha=0.85,
        )
        axis.hlines(
            values.mean(),
            model_index - 0.25,
            model_index + 0.25,
            color="black",
            linewidth=2,
        )
    axis.set_xticks(
        list(positions),
        [
            "EEG",
            "EEG+EMG+EOG",
            "All physiological",
            "Missing EEG",
            "Missing EEG+EMG+EOG",
            "Missing all",
            "Acquisition",
        ],
        rotation=30,
        ha="right",
    )
    axis.set_ylim(0, 1)
    axis.set_ylabel("Pooled balanced accuracy")
    axis.set_title("Repeated cross-validation across five split seeds")
    axis.grid(axis="y", alpha=0.25)
    save(fig, "supplementary_repeated_cv")

    paired = pd.read_csv(DATA / "repeated_cv_paired_differences.csv")
    paired = paired.loc[
        paired["comparison"].isin([
            "eeg vs eeg_eog_emg",
            "eeg_eog_emg vs eeg_eog_emg_ecg",
            "eeg vs eeg_eog_emg_ecg",
        ])
    ]
    fig, axis = plt.subplots(figsize=(8, 4.5))
    axis.axhline(0, color="black", linewidth=0.8)
    axis.boxplot(
        [
            paired.loc[
                paired["comparison"].eq(comparison),
                "balanced_accuracy_difference",
            ].to_numpy()
            for comparison in paired["comparison"].unique()
        ],
        tick_labels=[
            "EEG vs EEG+EMG+EOG",
            "EEG+EMG+EOG vs all",
            "EEG vs all",
        ],
    )
    axis.set_ylabel("Balanced accuracy difference")
    axis.set_title("Paired repeated-CV differences")
    axis.grid(axis="y", alpha=0.25)
    save(fig, "supplementary_repeated_cv_paired_differences")

    captions = """# Supplementary figure captions

## Supplementary model comparison
Pooled fixed-partition and majority-baseline performance from the recovered 84-record cohort. Physiological, missingness-only, and acquisition-only models use the corrected matrix or the corresponding eligibility-preserving control representation.

## Supplementary feature missingness
Percentage of missing subject-level feature cells in the original candidate matrix by diagnostic class and modality.

## Supplementary repeated cross-validation
Pooled balanced accuracy for five seeds (42, 123, 2026, 314, 2718) of five-fold subject-grouped cross-validation. Diamonds/lines are repetition means; points are repetition-level pooled estimates.

## Supplementary paired repeated-CV differences
Distribution across the five repetitions of paired balanced-accuracy differences. Repeated overlapping observations are descriptive and are not treated as independent samples for significance testing.
"""
    (OUTPUT / "supplementary_figure_captions.md").write_text(
        captions,
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
