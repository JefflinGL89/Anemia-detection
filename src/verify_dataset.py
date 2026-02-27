import os
import pandas as pd

labels_path = "data/processed/labels.csv"
raw_base_path = "data/raw"

df = pd.read_csv(labels_path)

missing_folders = []

for _, row in df.iterrows():
    country = row["Country"]
    number = str(int(row["Number"]))  # ensure no decimals
    folder_path = os.path.join(raw_base_path, country, number)

    if not os.path.exists(folder_path):
        missing_folders.append(folder_path)

if len(missing_folders) == 0:
    print("All patient folders correctly mapped.")
else:
    print("Missing folders:")
    for path in missing_folders:
        print(path)

print("Total checked:", len(df))