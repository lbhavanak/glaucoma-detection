from pathlib import Path
from PIL import Image
import numpy as np

REFUGE_PATH = Path(
    r"C:\Users\HP\Downloads\archive (2)\refuge\REFUGE2"
)

INPUT_IMAGES = REFUGE_PATH / "test" / "images"
INPUT_MASKS = REFUGE_PATH / "test" / "mask"

OUTPUT_IMAGES = Path(
    r"C:\Users\HP\Downloads\glaucoma_project"
) / "processed_data" / "segmentation" / "REFUGE2" / "test" / "images"

OUTPUT_MASKS = Path(
    r"C:\Users\HP\Downloads\glaucoma_project"
) / "processed_data" / "segmentation" / "REFUGE2" / "test" / "masks"

OUTPUT_IMAGES.mkdir(parents=True, exist_ok=True)
OUTPUT_MASKS.mkdir(parents=True, exist_ok=True)

image_files = sorted([
    p for p in INPUT_IMAGES.iterdir()
    if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]
])

print("Total test images found:", len(image_files))

processed = 0

for image_path in image_files:

    mask_path = INPUT_MASKS / image_path.with_suffix(".bmp").name

    if not mask_path.exists():
        mask_path = INPUT_MASKS / image_path.with_suffix(".png").name

    if not mask_path.exists():
        print("Mask not found:", image_path.name)
        continue

    # Process test image
    image = Image.open(image_path).convert("RGB")
    image = image.resize((256, 256), Image.Resampling.LANCZOS)

    output_image = OUTPUT_IMAGES / image_path.name
    image.save(output_image, quality=95)

    # Process test mask
    mask = Image.open(mask_path).convert("L")
    mask = mask.resize((256, 256), Image.Resampling.NEAREST)

    mask_array = np.array(mask)

    valid_values = {0, 128, 255}
    actual_values = set(np.unique(mask_array))

    if not actual_values.issubset(valid_values):
        print(
            "Warning: unexpected mask values in",
            mask_path.name,
            actual_values
        )

    output_mask = OUTPUT_MASKS / (image_path.stem + ".png")
    mask.save(output_mask)

    processed += 1

print("\nProcessing completed.")
print("Test images processed:", processed)

print("Output image folder:")
print(OUTPUT_IMAGES)

print("Output mask folder:")
print(OUTPUT_MASKS)