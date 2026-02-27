import pandas as pd

# Load features
features_path = "data/features/features.csv"
df = pd.read_csv(features_path)

print("Total samples:", len(df))
print("\nClass distribution:")
print(df["Label"].value_counts())

# Group by class and compute mean of each feature
grouped = df.groupby("Label").mean(numeric_only=True)

print("\nMean feature values by class:")
print(grouped)

# Compute difference (Anemic - Non-anemic)
difference = grouped.loc[1] - grouped.loc[0]

print("\nDifference (Anemic - Non-anemic):")
print(difference)