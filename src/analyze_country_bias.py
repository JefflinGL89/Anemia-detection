import pandas as pd

df = pd.read_csv("data/features/features.csv")

print("\nMean by country:")
print(df.groupby("Country").mean(numeric_only=True)[
    ["Mean_L", "Mean_A", "Mean_EI", "Mean_R"]
])