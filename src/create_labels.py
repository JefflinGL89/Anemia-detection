import pandas as pd
import os

# Paths
italy_path = "data/metadata/Italy.xlsx"
india_path = "data/metadata/India.xlsx"

# Load Excel files
italy_df = pd.read_excel(italy_path)
india_df = pd.read_excel(india_path)

# Add country column
italy_df["Country"] = "Italy"
india_df["Country"] = "India"

# Combine datasets
df = pd.concat([italy_df, india_df], ignore_index=True)

df["Hgb"] = pd.to_numeric(df["Hgb"], errors="coerce")

# Remove rows where Hgb is missing
df = df.dropna(subset=["Hgb"])

# Create binary label column
def create_label(row):
    if row["Gender"] == "M" and row["Hgb"] < 13:
        return 1
    elif row["Gender"] == "F" and row["Hgb"] < 12:
        return 1
    else:
        return 0

df["Label"] = df.apply(create_label, axis=1)

# Keep only important columns
df = df[["Number", "Country", "Hgb", "Gender", "Age", "Label"]]

# Save to processed folder
output_path = "data/processed/labels.csv"
df.to_csv(output_path, index=False)

print("labels.csv created successfully.")
print("Total samples:", len(df))
print("Anemic cases:", df["Label"].sum())