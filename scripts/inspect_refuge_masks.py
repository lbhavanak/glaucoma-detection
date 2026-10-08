from pathlib import Path
from PIL import Image
import numpy as np


REFUGE_PATH = Path(
    r"C:\Users\HP\Downloads\archive (2)\refuge\REFUGE2"
)


splits = ["train", "val", "test"]


print("=" * 70)
print("REFUGE2 MASK INSPECTION")
print("=" * 70)


for split in splits:

    image_folder = REFUGE_PATH / split / "images"
    mask_folder = REFUGE_PATH / split / "mask"

    images = sorted(image_folder.glob("*"))
    masks = sorted(mask_folder.glob("*"))

    print("\n" + "=" * 70)
    print("SPLIT:", split)
    print("=" * 70)

    print("Images:", len(images))
    print("Masks :", len(masks))

    # --------------------------------------------------------
    # Check filename matching
    # --------------------------------------------------------

    image_names = {
        image.stem.lower()
        for image in images
    }

    mask_names = {
        mask.stem.lower()
        for mask in masks
    }

    print("\nMatching filenames:")

    print("Images without masks:", len(image_names - mask_names))
    print("Masks without images:", len(mask_names - image_names))

    # --------------------------------------------------------
    # Inspect first 5 masks
    # --------------------------------------------------------

    print("\nFirst 5 masks:")

    for mask_path in masks[:5]:

        with Image.open(mask_path) as mask:

            mask_array = np.array(mask)

            unique_values = np.unique(mask_array)

            print(
                "\nMask:",
                mask_path.name
            )

            print(
                "Size:",
                mask.size
            )

            print(
                "Mode:",
                mask.mode
            )

            print(
                "Array shape:",
                mask_array.shape
            )

            print(
                "Unique pixel values:",
                unique_values[:50]
            )

            print(
                "Number of unique values:",
                len(unique_values)
            )


print("\n")
print("=" * 70)
print("REFUGE2 MASK INSPECTION COMPLETED")
print("=" * 70)