from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

# Metadata file
metadata_file = Path(
    r"C:\Users\HP\Downloads\glaucoma_project\processed_data\classification_metadata.csv"
)

# Read metadata
df = pd.read_csv(metadata_file)

# Separate train and test
train_df = df[df["split"] == "train"].copy()
test_df = df[df["split"] == "test"].copy()

print("Original training images:", len(train_df))
print("Test images:", len(test_df))

# Create stratified train-validation split
train_part, val_part = train_test_split(
    train_df,
    test_size=0.20,
    random_state=42,
    stratify=train_df["label"]
)

# Set split names
train_part["split"] = "train"
val_part["split"] = "val"
test_df["split"] = "test"

# Combine everything
final_df = pd.concat(
    [train_part, val_part, test_df],
    ignore_index=True
)

# Shuffle rows
final_df = final_df.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

# Save
output_file = Path(
    r"C:\Users\HP\Downloads\glaucoma_project\processed_data\classification_metadata_split.csv"
)

final_df.to_csv(output_file, index=False)

# Display results
print("\nFinal split counts:")
print(final_df["split"].value_counts())

print("\nSplit + Label:")
print(pd.crosstab(final_df["split"], final_df["label"]))

print("\nDataset + Split:")
print(pd.crosstab(final_df["dataset"], final_df["split"]))

print("\nSaved to:")
print(output_file)