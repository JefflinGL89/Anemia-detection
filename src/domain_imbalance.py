import pandas as pd

df = pd.read_csv("data/processed/labels.csv")

print("\nOverall class distribution:")
print(df["Label"].value_counts())

print("\nClass distribution by country:")
print(pd.crosstab(df["Country"], df["Label"]))