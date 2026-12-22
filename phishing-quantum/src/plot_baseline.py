from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


project_folder = Path(__file__).resolve().parents[1]
results_file = project_folder / "outputs" / "classical_fold_results.csv"
results = pd.read_csv(results_file)

metrics = ["precision", "recall", "f1", "roc_auc"]

figure, axis = plt.subplots(figsize=(8, 5))
for metric in metrics:
    axis.plot(results["fold"], results[metric], marker="o", label=metric)

axis.set(
    title="Classical SVM Metrics Across Cross-Validation Folds",
    xlabel="Fold",
    ylabel="Score",
    xticks=results["fold"],
    ylim=(0, 1),
)
axis.grid(True, alpha=0.3)
axis.legend()
figure.tight_layout()
figure.savefig(project_folder / "outputs" / "classical_metrics.png", dpi=150)
plt.close(figure)

figure, axis = plt.subplots(figsize=(8, 5))
axis.plot(
    results["fold"],
    results["runtime_seconds"],
    marker="o",
    color="darkorange",
)
axis.axhline(
    results["runtime_seconds"].mean(),
    color="black",
    linestyle="--",
    label="Mean runtime",
)
axis.set(
    title="Classical SVM Runtime Across Folds",
    xlabel="Fold",
    ylabel="Runtime (seconds)",
    xticks=results["fold"],
)
axis.grid(True, alpha=0.3)
axis.legend()
figure.tight_layout()
figure.savefig(project_folder / "outputs" / "classical_runtime.png", dpi=150)
plt.close(figure)

print("Saved graphs in:", project_folder / "outputs")