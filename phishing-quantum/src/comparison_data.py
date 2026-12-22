from pathlib import Path

import pandas as pd
from scipy.io import arff
from sklearn.model_selection import train_test_split
from ucimlrepo import fetch_ucirepo


RANDOM_STATE = 42
SAMPLE_SIZE = 1000
SELECTED_FEATURES = [
    "url_length",
    "having_at_symbol",
    "prefix_suffix",
    "sslfinal_state",
]


def load_comparison_data():
    arff_path = (
        Path(__file__).resolve().parents[1]
        / "data"
        / "uci"
        / "Training Dataset.arff"
    )

    if arff_path.exists():
        arff_data, _ = arff.loadarff(arff_path)
        dataset_frame = pd.DataFrame(arff_data)
        dataset_frame.columns = [str(column).strip() for column in dataset_frame.columns]
        dataset_frame.columns = [
            str(column).lower().replace(" ", "_")
            for column in dataset_frame.columns
        ]

        arff_name_map = {
            "having_ip_address": "having_ip_address",
            "url_length": "url_length",
            "shortining_service": "shortining_service",
            "having_at_symbol": "having_at_symbol",
            "prefix_suffix": "prefix_suffix",
            "sslfinal_state": "sslfinal_state",
            "result": "result",
        }
        dataset_frame = dataset_frame.rename(columns=arff_name_map)

        features = dataset_frame[SELECTED_FEATURES].copy()
        original_target = pd.Series(dataset_frame["result"]).astype(int)
    else:
        dataset = fetch_ucirepo(id=327)
        features = dataset.data.features[SELECTED_FEATURES].copy()
        original_target = dataset.data.targets.iloc[:, 0]

    # Use 1 for phishing and 0 for legitimate websites.
    target = (original_target == -1).astype(int)

    sampled_features, _, sampled_target, _ = train_test_split(
        features,
        target,
        train_size=SAMPLE_SIZE,
        stratify=target,
        random_state=RANDOM_STATE,
    )

    return sampled_features.reset_index(drop=True), sampled_target.reset_index(drop=True)


if __name__ == "__main__":
    features, target = load_comparison_data()

    print("Comparison sample rows:", len(features))
    print("Selected features:", SELECTED_FEATURES)
    print("Class counts (0=legitimate, 1=phishing):")
    print(target.value_counts().sort_index())
    print("\nFirst five sampled rows:")
    print(features.head())
