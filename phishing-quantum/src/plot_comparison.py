from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from comparison_data import SAMPLE_SIZE


METRICS = ["precision", "recall", "f1", "roc_auc"]
MODELS = {
    "Classical RBF-SVM": f"classical_{SAMPLE_SIZE}_fold_results.csv",
    "Simulated quantum-kernel SVM": f"quantum_{SAMPLE_SIZE}_fold_results.csv",
}


def main():
    project_folder = Path(__file__).resolve().parents[1]
    output_folder = project_folder / "outputs"

    results = {
        model_name: pd.read_csv(output_folder / filename)
        for model_name, filename in MODELS.items()
    }

    classical_folds = results["Classical RBF-SVM"]["fold"].tolist()
    quantum_folds = results["Simulated quantum-kernel SVM"]["fold"].tolist()
    if classical_folds != quantum_folds:
        raise ValueError("The two result files do not contain matching folds.")

    figure, axis = plt.subplots(figsize=(9, 5.5))
    metric_positions = range(len(METRICS))
    model_offsets = [-0.12, 0.12]
    model_colors = ["#2878B5", "#E07A24"]

    for (model_name, frame), offset, color in zip(
        results.items(),
        model_offsets,
        model_colors,
    ):
        means = [frame[metric].mean() for metric in METRICS]
        fold_std = [frame[metric].std() for metric in METRICS]
        axis.errorbar(
            [position + offset for position in metric_positions],
            means,
            yerr=fold_std,
            marker="o",
            linestyle="none",
            capsize=5,
            markersize=7,
            color=color,
            label=model_name,
        )

    axis.set_xticks(list(metric_positions), [metric.replace("_", " ").title() for metric in METRICS])
    axis.set_ylim(0.65, 1.0)
    axis.set_ylabel("Mean score across five folds")
    axis.set_title(
        f"Model Comparison on {SAMPLE_SIZE} Websites "
        "(Error Bars: +/- 1 Fold Standard Deviation)"
    )
    axis.grid(True, axis="y", alpha=0.3)
    axis.legend(loc="lower left")
    figure.tight_layout()
    metric_plot = output_folder / f"comparison_{SAMPLE_SIZE}_metrics.png"
    figure.savefig(metric_plot, dpi=180, bbox_inches="tight")
    plt.close(figure)

    model_names = list(results)
    mean_runtime = [results[name]["runtime_seconds"].mean() for name in model_names]
    std_runtime = [results[name]["runtime_seconds"].std() for name in model_names]

    figure, axis = plt.subplots(figsize=(7, 5))
    axis.bar(
        model_names,
        mean_runtime,
        yerr=std_runtime,
        capsize=6,
        color=["#2878B5", "#E07A24"],
    )
    axis.set_yscale("log")
    axis.set_ylabel("Mean runtime per fold (seconds, log scale)")
    axis.set_title(f"Runtime Comparison on {SAMPLE_SIZE} Websites")
    axis.tick_params(axis="x", rotation=10)
    axis.grid(True, axis="y", which="both", alpha=0.3)
    figure.tight_layout()
    runtime_plot = output_folder / f"comparison_{SAMPLE_SIZE}_runtime.png"
    figure.savefig(runtime_plot, dpi=180, bbox_inches="tight")
    plt.close(figure)

    print("Saved:")
    print(metric_plot)
    print(runtime_plot)


if __name__ == "__main__":
    main()
