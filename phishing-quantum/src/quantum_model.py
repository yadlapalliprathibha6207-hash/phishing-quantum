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
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC

from comparison_data import RANDOM_STATE, SAMPLE_SIZE, load_comparison_data


N_SPLITS = 5
FEATURE_MAP_REPS = 1


def evaluate():
	features, target = load_comparison_data()
	cross_validation = StratifiedKFold(
		n_splits=N_SPLITS,
		shuffle=True,
		random_state=RANDOM_STATE,
	)

	feature_map = zz_feature_map(
		feature_dimension=features.shape[1],
		reps=FEATURE_MAP_REPS,
	)
	parameters = tuple(feature_map.parameters)
	fold_results = []

	print(f"Quantum-kernel comparison on {len(features)} websites.", flush=True)
	print(f"Features: {list(features.columns)}", flush=True)

	for fold, (train_indices, test_indices) in enumerate(
		cross_validation.split(features, target),
		start=1,
	):
		print(f"Starting fold {fold}/{N_SPLITS}...", flush=True)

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

		fold_results.append(
			{
				"fold": fold,
				"precision": precision_score(y_test, predictions, zero_division=0),
				"recall": recall_score(y_test, predictions, zero_division=0),
				"f1": f1_score(y_test, predictions, zero_division=0),
				"roc_auc": roc_auc_score(y_test, decision_scores),
				"runtime_seconds": runtime_seconds,
			}
		)

		print(
			f"Fold {fold}: "
			f"F1={fold_results[-1]['f1']:.4f}, "
			f"Precision={fold_results[-1]['precision']:.4f}, "
			f"Recall={fold_results[-1]['recall']:.4f}, "
			f"ROC-AUC={fold_results[-1]['roc_auc']:.4f}, "
			f"Runtime={runtime_seconds:.4f}s",
			flush=True,
		)

	results = pd.DataFrame(fold_results)
	summary = results.drop(columns="fold").agg(["mean", "std"]).T
	summary.columns = ["mean", "std"]

	print("\nQuantum pilot summary across folds:")
	print(summary.round(4))

	project_folder = Path(__file__).resolve().parents[1]
	output_folder = project_folder / "outputs"
	output_folder.mkdir(exist_ok=True)

	results.to_csv(output_folder / f"quantum_{SAMPLE_SIZE}_fold_results.csv", index=False)
	summary.to_csv(output_folder / f"quantum_{SAMPLE_SIZE}_summary.csv")
	print("\nResults saved in:", output_folder)


def encode_states(feature_map, parameters, values):
	states = []
	for row in values:
		circuit = feature_map.assign_parameters(dict(zip(parameters, row)))
		states.append(Statevector.from_instruction(circuit).data)
	return np.asarray(states)


if __name__ == "__main__":
	evaluate()
