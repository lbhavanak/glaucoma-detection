
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

# ==========================================
# 1. Define file paths
# ==========================================

metadata_file = Path(
    r"C:\Users\HP\Downloads\glaucoma_project\processed_data\classification_metadata.csv"
)

output_file = Path(
    r"C:\Users\HP\Downloads\glaucoma_project\processed_data\classification_metadata_split.csv"
)

# ==========================================
# 2. Read metadata
# ==========================================

df = pd.read_csv(metadata_file)

print("Total images:", len(df))
print("\nOriginal split distribution:")
print(df["split"].value_counts())

# ==========================================
# 3. Check required columns
# ==========================================

required_columns = ["split", "label", "dataset"]

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    raise ValueError(f"Missing columns: {missing_columns}")

# ==========================================
# 4. Check missing values
# ==========================================

print("\nMissing values:")
print(df.isnull().sum())

if df["label"].isnull().any():
    raise ValueError("Missing labels found!")

# ==========================================
# 5. Check duplicate image paths
# ==========================================

# Detect a suitable image identifier column
image_column = next(
    (col for col in ["image_path", "filepath", "file_path", "image"]
     if col in df.columns),
    None
)

if image_column:
    print(
        "\nDuplicate image paths:",
        df[image_column].duplicated().sum()
    )

    if df[image_column].duplicated().any():
        raise ValueError("Duplicate image paths found!")

# ==========================================
# 6. Separate original training and test data
# ==========================================

train_df = df[df["split"] == "train"].copy()
test_df = df[df["split"] == "test"].copy()

if train_df.empty or test_df.empty:
    raise ValueError("Training or testing dataset is empty!")

print("\nOriginal training images:", len(train_df))
print("Test images:", len(test_df))

# ==========================================
# 7. Create stratified train-validation split
# ==========================================

train_part, val_part = train_test_split(
    train_df,
    test_size=0.20,
    random_state=42,
    stratify=train_df["label"]
)

# ==========================================
# 8. Assign split names
# ==========================================

train_part["split"] = "train"
val_part["split"] = "val"
test_df["split"] = "test"

# ==========================================
# 9. Combine all datasets
# ==========================================

final_df = pd.concat(
    [train_part, val_part, test_df],
    ignore_index=True
)

# Shuffle rows
final_df = final_df.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

# ==========================================
# 10. Display final split counts
# ==========================================

print("\nFinal split counts:")
print(final_df["split"].value_counts())

# ==========================================
# 11. Display split and label distribution
# ==========================================

print("\nSplit + Label counts:")
print(
    pd.crosstab(
        final_df["split"],
        final_df["label"]
    )
)

# Display percentages
print("\nSplit + Label percentages:")
print(
    pd.crosstab(
        final_df["split"],
        final_df["label"],
        normalize="index"
    ).round(3) * 100
)

# ==========================================
# 12. Display dataset distribution
# ==========================================

print("\nDataset + Split:")
print(
    pd.crosstab(
        final_df["dataset"],
        final_df["split"]
    )
)

# ==========================================
# 13. Verify total image count
# ==========================================

print("\nOriginal image count:", len(df))
print("Final image count:", len(final_df))

assert len(df) == len(final_df), "Image count mismatch!"

# ==========================================
# 14. Save final metadata
# ==========================================

final_df.to_csv(
    output_file,
    index=False
)

print("\nFinal metadata saved successfully!")
print("Saved to:", output_file)
