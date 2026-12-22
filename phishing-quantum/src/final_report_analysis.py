from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from qiskit.circuit.library import zz_feature_map
from qiskit.quantum_info import Statevector
from scipy.stats import wilcoxon
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC

from comparison_data import SAMPLE_SIZE, load_comparison_data


SEED = 42
N_SPLITS = 5


def encode_states(feature_map, parameters, values):
    states = []
    for row in values:
        circuit = feature_map.assign_parameters(dict(zip(parameters, row)))
        states.append(Statevector.from_instruction(circuit).data)
    return np.asarray(states)


def plot_confusion_matrix(matrix, title, output_path):
    figure, axis = plt.subplots(figsize=(5.5, 5))
    normalized = matrix / matrix.sum(axis=1, keepdims=True)

    axis.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
    axis.set_xticks([0, 1], ["Legitimate", "Phishing"])
    axis.set_yticks([0, 1], ["Legitimate", "Phishing"])
    axis.set_xlabel("Predicted label")
    axis.set_ylabel("True label")
    axis.set_title(title)

    for row in range(2):
        for column in range(2):
            count = matrix[row, column]
            rate = normalized[row, column]
            axis.text(
                column,
                row,
                f"{count}\n({rate:.1%})",
                ha="center",
                va="center",
                color="white" if rate > 0.5 else "black",
            )

    figure.tight_layout()
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def run_classical(features, target):
    cross_validation = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=SEED,
    )
    y_true_all = []
    y_pred_all = []

    for train_indices, test_indices in cross_validation.split(features, target):
        model = make_pipeline(
            MinMaxScaler(feature_range=(0, np.pi)),
            SVC(kernel="rbf", C=1.0, gamma="scale"),
        )
        model.fit(features.iloc[train_indices], target.iloc[train_indices])
        predictions = model.predict(features.iloc[test_indices])
        y_true_all.extend(target.iloc[test_indices].tolist())
        y_pred_all.extend(predictions.tolist())

    return confusion_matrix(y_true_all, y_pred_all, labels=[0, 1])


def run_quantum(features, target):
    cross_validation = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=SEED,
    )
    feature_map = zz_feature_map(feature_dimension=features.shape[1], reps=1)
    parameters = tuple(feature_map.parameters)
    y_true_all = []
    y_pred_all = []

    for train_indices, test_indices in cross_validation.split(features, target):
        X_train = features.iloc[train_indices]
        X_test = features.iloc[test_indices]
        y_train = target.iloc[train_indices]
        y_test = target.iloc[test_indices]

        scaler = MinMaxScaler(feature_range=(0, np.pi))
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        train_states = encode_states(feature_map, parameters, X_train_scaled)
        test_states = encode_states(feature_map, parameters, X_test_scaled)
        train_kernel = np.abs(train_states.conj() @ train_states.T) ** 2
        test_kernel = np.abs(test_states.conj() @ train_states.T) ** 2

        model = SVC(kernel="precomputed", C=1.0)
        model.fit(train_kernel, y_train)
        predictions = model.predict(test_kernel)
        y_true_all.extend(y_test.tolist())
        y_pred_all.extend(predictions.tolist())

    return confusion_matrix(y_true_all, y_pred_all, labels=[0, 1])


def main():
    project_folder = Path(__file__).resolve().parents[1]
    output_folder = project_folder / "outputs"
    paired_path = output_folder / f"paired_{SAMPLE_SIZE}_multi_seed_folds.csv"

    paired = pd.read_csv(paired_path)
    test_results = []

    for metric in ["precision", "recall", "f1", "roc_auc"]:
        differences = paired[f"{metric}_difference"]
        statistic, p_value = wilcoxon(differentials := differences)
        test_results.append(
            {
                "metric": metric,
                "mean_quantum_minus_classical": float(differentials.mean()),
                "wilcoxon_statistic": float(statistic),
                "p_value": float(p_value),
            }
        )

    tests = pd.DataFrame(test_results)
    tests.to_csv(output_folder / f"paired_wilcoxon_{SAMPLE_SIZE}.csv", index=False)

    features, target = load_comparison_data()
    classical_matrix = run_classical(features, target)
    quantum_matrix = run_quantum(features, target)

    pd.DataFrame(
        classical_matrix,
        index=["true_legitimate", "true_phishing"],
        columns=["pred_legitimate", "pred_phishing"],
    ).to_csv(output_folder / f"classical_{SAMPLE_SIZE}_seed42_confusion.csv")

    pd.DataFrame(
        quantum_matrix,
        index=["true_legitimate", "true_phishing"],
        columns=["pred_legitimate", "pred_phishing"],
    ).to_csv(output_folder / f"quantum_{SAMPLE_SIZE}_seed42_confusion.csv")

    plot_confusion_matrix(
        classical_matrix,
        "Classical RBF-SVM Confusion Matrix (Seed 42)",
        output_folder / f"classical_{SAMPLE_SIZE}_seed42_confusion.png",
    )
    plot_confusion_matrix(
        quantum_matrix,
        "Quantum-kernel SVM Confusion Matrix (Seed 42)",
        output_folder / f"quantum_{SAMPLE_SIZE}_seed42_confusion.png",
    )

    print(tests.to_string(index=False))
    print("\nClassical confusion matrix:")
    print(classical_matrix)
    print("\nQuantum confusion matrix:")
    print(quantum_matrix)


if __name__ == "__main__":
    main()
