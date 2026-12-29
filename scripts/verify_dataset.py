
import pandas as pd
from pathlib import Path

# Load metadata
metadata_file = Path(
    r"C:\Users\HP\Downloads\glaucoma_project\processed_data\classification_metadata_split.csv"
)

df = pd.read_csv(metadata_file)

print("Total images:", len(df))

# Check split counts
print("\nSplit counts:")
print(df["split"].value_counts())

# Check label distribution
print("\nSplit and label distribution:")
print(pd.crosstab(df["split"], df["label"]))

# Check dataset distribution
print("\nDataset and split distribution:")
print(pd.crosstab(df["dataset"], df["split"]))

# Check missing values
print("\nMissing values:")
print(df.isnull().sum())

# Check duplicate image paths
image_column = next(
    (c for c in ["image_path", "filepath", "file_path", "image"]
     if c in df.columns),
    None
)

if image_column:
    print("\nDuplicate image paths:")
    print(df[image_column].duplicated().sum())

    # Check whether image files exist
    existing = df[image_column].apply(
        lambda p: Path(str(p)).is_file()
    )

    print("\nExisting image files:", existing.sum())
    print("Missing image files:", (~existing).sum())

print("\nDataset verification completed!")
