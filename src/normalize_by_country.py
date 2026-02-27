import pandas as pd

# Load features
df = pd.read_csv("data/features/features.csv")

# Compute country means
country_means = df.groupby("Country").mean(numeric_only=True)

# Normalize selected features
features_to_normalize = ["Mean_L", "Mean_A", "Mean_EI", "Mean_R"]

for feature in features_to_normalize:
    df[feature + "_norm"] = df.apply(
        lambda row: row[feature] - country_means.loc[row["Country"], feature],
        axis=1
    )

# Save updated dataset
df.to_csv("data/features/features_normalized.csv", index=False)

print("Country normalization complete.")
print("New columns added:")
print([f + "_norm" for f in features_to_normalize])