from pathlib import Path
from PIL import Image
import numpy as np

BASE = Path(r"C:\Users\HP\Downloads\glaucoma_project\processed_data\segmentation\REFUGE2")

splits = ["train", "val", "test"]

for split in splits:

    mask_folder = BASE / split / "masks"
    output_folder = BASE / split / "unet_masks"

    output_folder.mkdir(parents=True, exist_ok=True)

    count = 0

    for mask_path in mask_folder.glob("*.png"):

        mask = np.array(Image.open(mask_path))

        # Convert pixel values to class labels
        new_mask = np.zeros_like(mask, dtype=np.uint8)

        new_mask[mask == 128] = 1
        new_mask[mask == 255] = 2

        output_path = output_folder / mask_path.name

        Image.fromarray(new_mask).save(output_path)

        count += 1

    print(split, "masks prepared:", count)

print("\nU-Net mask preparation completed!")