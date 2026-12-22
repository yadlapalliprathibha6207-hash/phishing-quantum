from pathlib import Path
from time import perf_counter

import pandas as pd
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


RANDOM_STATE = 42
N_SPLITS = 5


def evaluate():
    X, y = load_comparison_data()

    print("Comparison sample rows:", len(X))
    print("Selected features:", list(X.columns))
    print("Class counts (0=legitimate, 1=phishing):")
    print(y.value_counts().sort_index())

    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    fold_results = []

    for fold, (train_indices, test_indices) in enumerate(cv.split(X, y), start=1):
        X_train = X.iloc[train_indices]
        X_test = X.iloc[test_indices]
        y_train = y.iloc[train_indices]
        y_test = y.iloc[test_indices]

        model = make_pipeline(
            MinMaxScaler(feature_range=(0, 3.141592653589793)),
            SVC(kernel="rbf", C=1.0, gamma="scale"),
        )

        start_time = perf_counter()
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        decision_scores = model.decision_function(X_test)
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
            f"Runtime={runtime_seconds:.4f}s"
        )

    results = pd.DataFrame(fold_results)

    summary = results.drop(columns="fold").agg(["mean", "std"]).T
    summary.columns = ["mean", "std"]

    print("\nSummary across folds:")
    print(summary.round(4))

    project_folder = Path(__file__).resolve().parents[1]
    output_folder = project_folder / "outputs"
    output_folder.mkdir(exist_ok=True)

    results.to_csv(output_folder / f"classical_{SAMPLE_SIZE}_fold_results.csv", index=False)
    summary.to_csv(output_folder / f"classical_{SAMPLE_SIZE}_summary.csv")

    print("\nResults saved in:", output_folder)


if __name__ == "__main__":
    evaluate()
