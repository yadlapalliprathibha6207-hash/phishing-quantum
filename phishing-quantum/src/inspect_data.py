from ucimlrepo import fetch_ucirepo

dataset = fetch_ucirepo(id=327)

features = dataset.data.features
targets = dataset.data.targets

print("Feature shape:", features.shape)
print("Target shape:", targets.shape)
print("\nFeature names:")
print(list(features.columns))

print("\nTarget columns:")
print(list(targets.columns))

print("\nTarget values and counts:")
print(targets.iloc[:, 0].value_counts(dropna=False))

print("\nMissing values in features:", features.isna().sum().sum())
print("Missing values in target:", targets.isna().sum().sum())

print("\nFirst five rows of features:")
print(features.head())