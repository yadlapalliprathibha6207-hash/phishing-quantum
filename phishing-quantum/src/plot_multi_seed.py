from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


METRICS = ["precision", "recall", "f1", "roc_auc"]


def load_summary(output_folder, model_name):
    path = output_folder / f"{model_name}_1000_multi_seed_summary.csv"
    return pd.read_csv(path, index_col=0)


def main():
    project_folder = Path(__file__).resolve().parents[1]
    output_folder = project_folder / "outputs"

    classical = load_summary(output_folder, "classical")
    quantum = load_summary(output_folder, "quantum")

    figure, axis = plt.subplots(figsize=(9, 5.5))
    positions = range(len(METRICS))

    for model_name, frame, offset, color in (
        ("Classical RBF-SVM", classical, -0.12, "#2878B5"),
        ("Simulated quantum-kernel SVM", quantum, 0.12, "#E07A24"),
    ):
        means = [frame.loc[metric, "mean"] for metric in METRICS]
        standard_deviations = [frame.loc[metric, "std"] for metric in METRICS]
        axis.errorbar(
            [position + offset for position in positions],
            means,
            yerr=standard_deviations,
            marker="o",
            linestyle="none",
            capsize=5,
            markersize=7,
            color=color,
            label=model_name,
        )

    axis.set_xticks(list(positions), [metric.upper() for metric in METRICS])
    axis.set_ylim(0.65, 1.0)
    axis.set_ylabel("Mean across 3 seeds x 5 folds")
    axis.set_title("Multi-Seed Model Comparison (Error Bars: +/- 1 Standard Deviation)")
    axis.grid(True, axis="y", alpha=0.3)
    axis.legend(loc="lower left")
    figure.tight_layout()

    metric_plot = output_folder / "multi_seed_1000_metrics.png"
    figure.savefig(metric_plot, dpi=180, bbox_inches="tight")
    plt.close(figure)

    model_names = ["Classical RBF-SVM", "Quantum-kernel SVM"]
    mean_runtime = [
        classical.loc["runtime_seconds", "mean"],
        quantum.loc["runtime_seconds", "mean"],
    ]
    std_runtime = [
        classical.loc["runtime_seconds", "std"],
        quantum.loc["runtime_seconds", "std"],
    ]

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
    axis.set_title("Multi-Seed Runtime Comparison")
    axis.grid(True, axis="y", which="both", alpha=0.3)
    figure.tight_layout()

    runtime_plot = output_folder / "multi_seed_1000_runtime.png"
    figure.savefig(runtime_plot, dpi=180, bbox_inches="tight")
    plt.close(figure)

    print(metric_plot)
    print(runtime_plot)


if __name__ == "__main__":
    main()
