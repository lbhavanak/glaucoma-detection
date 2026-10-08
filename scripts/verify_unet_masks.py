from pathlib import Path
from PIL import Image
import numpy as np

BASE = Path(r"C:\Users\HP\Downloads\glaucoma_project\processed_data\segmentation\REFUGE2")

splits = ["train", "val", "test"]

for split in splits:

    folder = BASE / split / "unet_masks"

    total = 0
    invalid = 0

    print("\n" + "=" * 40)
    print(split.upper())
    print("=" * 40)

    for mask_path in folder.glob("*.png"):

        mask = np.array(Image.open(mask_path))

        total += 1

        unique_values = set(np.unique(mask))

        if not unique_values.issubset({0, 1, 2}):
            invalid += 1
            print("Invalid:", mask_path.name, unique_values)

    print("Total masks:", total)
    print("Invalid masks:", invalid)

print("\nU-Net mask verification completed!")