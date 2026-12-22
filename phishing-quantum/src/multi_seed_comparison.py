from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from qiskit.circuit.library import zz_feature_map
from qiskit.quantum_info import Statevector
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC

from comparison_data import SAMPLE_SIZE, load_comparison_data


N_SPLITS = 5
SEEDS = [42, 43, 44]
FEATURE_MAP_REPS = 1
METRIC_NAMES = ["precision", "recall", "f1", "roc_auc", "runtime_seconds"]


def encode_states(feature_map, parameters, values):
    states = []
    for row in values:
        circuit = feature_map.assign_parameters(dict(zip(parameters, row)))
        states.append(Statevector.from_instruction(circuit).data)
    return np.asarray(states)


def metrics_for_predictions(y_test, predictions, decision_scores, runtime_seconds):
    return {
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_test, decision_scores),
        "runtime_seconds": runtime_seconds,
    }


def evaluate_classical(features, target, seed):
    cross_validation = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=seed,
    )
    results = []

    for fold, (train_indices, test_indices) in enumerate(
        cross_validation.split(features, target),
        start=1,
    ):
        X_train = features.iloc[train_indices]
        X_test = features.iloc[test_indices]
        y_train = target.iloc[train_indices]
        y_test = target.iloc[test_indices]

        model = make_pipeline(
            MinMaxScaler(feature_range=(0, np.pi)),
            SVC(kernel="rbf", C=1.0, gamma="scale"),
        )

        start_time = perf_counter()
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        decision_scores = model.decision_function(X_test)
        runtime_seconds = perf_counter() - start_time

        result = {"seed": seed, "fold": fold}
        result.update(
            metrics_for_predictions(
                y_test,
                predictions,
                decision_scores,
                runtime_seconds,
            )
        )
        results.append(result)

    return results


def evaluate_quantum(features, target, seed):
    cross_validation = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=seed,
    )

    feature_map = zz_feature_map(
        feature_dimension=features.shape[1],
        reps=1,
    )
    parameters = tuple(feature_map.parameters)
    results = []

    for fold, (train_indices, test_indices) in enumerate(
        cross_validation.split(features, target),
        start=1,
    ):
        X_train = features.iloc[train_indices]
        X_test = features.iloc[test_indices]
        y_train = target.iloc[train_indices]
        y_test = target.iloc[test_indices]

        start_time = perf_counter()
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
        decision_scores = model.decision_function(test_kernel)
        runtime_seconds = perf_counter() - start_time

        result = {"seed": seed, "fold": fold}
        result.update(
            metrics_for_predictions(
                y_test,
                predictions,
                decision_scores,
                runtime_seconds,
            )
        )
        results.append(result)

    return results


def summarize(frame):
    summary = frame[METRIC_NAMES].agg(["mean", "std"]).T
    summary.columns = ["mean", "std"]
    return summary


def main():
    features, target = load_comparison_data()

    print(
        f"Running {len(SEEDS)} seeds x {N_SPLITS} folds "
        f"on {len(features)} websites.",
        flush=True,
    )

    classical_rows = []
    quantum_rows = []

    for seed in SEEDS:
        print(f"Seed {seed}: classical model", flush=True)
        classical_rows.extend(evaluate_classical(features, target, seed))

        print(f"Seed {seed}: quantum model", flush=True)
        quantum_rows.extend(evaluate_quantum(features, target, seed))

    classical = pd.DataFrame(classical_rows)
    quantum = pd.DataFrame(quantum_rows)

    merge_columns = ["seed", "fold"]
    paired = classical.merge(
        quantum,
        on=merge_columns,
        suffixes=("_classical", "_quantum"),
        validate="one_to_one",
    )

    for metric in METRIC_NAMES:
        if metric != "runtime_seconds":
            paired[f"{metric}_difference"] = (
                paired[f"{metric}_quantum"] - paired[f"{metric}_classical"]
            )

    classical_summary = summarize(classical)
    quantum_summary = summarize(quantum)

    output_folder = Path(__file__).resolve().parents[1] / "outputs"
    output_folder.mkdir(exist_ok=True)

    classical.to_csv(output_folder / f"classical_{SAMPLE_SIZE}_multi_seed_folds.csv", index=False)
    quantum.to_csv(output_folder / f"quantum_{SAMPLE_SIZE}_multi_seed_folds.csv", index=False)
    paired.to_csv(output_folder / f"paired_{SAMPLE_SIZE}_multi_seed_folds.csv", index=False)
    classical_summary.to_csv(output_folder / f"classical_{SAMPLE_SIZE}_multi_seed_summary.csv")
    quantum_summary.to_csv(output_folder / f"quantum_{SAMPLE_SIZE}_multi_seed_summary.csv")

    print("\nClassical summary (all seed/fold runs):")
    print(classical_summary.round(6))
    print("\nQuantum summary (all seed/fold runs):")
    print(quantum_summary.round(6))

    print("\nMean quantum - classical differences:")
    for metric in ["precision", "recall", "f1", "roc_auc"]:
        differences = paired[f"{metric}_difference"]
        print(
            f"{metric}: mean={differences.mean():.6f}, "
            f"std={differences.std():.6f}"
        )

    print("\nResults saved in:", output_folder)


if __name__ == "__main__":
    main()
