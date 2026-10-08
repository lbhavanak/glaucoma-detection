from pathlib import Path
from PIL import Image

DATASETS = {
    "DRISHTI-GS": Path(r"C:\Users\HP\Downloads\archive (2)\DRISHTI-GS\DRISHTI-GS"),
    "ACRIMA": Path(r"C:\Users\HP\Downloads\archive (2)\ACRIMA\ACRIMA\PARTITIONED"),
    "RIM-ONE": Path(r"C:\Users\HP\Downloads\archive (2)\RIM-ONE\RIM-ONE\PARTITIONED")
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

for dataset_name, dataset_path in DATASETS.items():

    print("\n" + "=" * 60)
    print(dataset_name)
    print("=" * 60)

    total = 0
    glaucoma = 0
    normal = 0
    corrupted = 0
    formats = {}

    for image_path in dataset_path.rglob("*"):

        if not image_path.is_file():
            continue

        if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        total += 1

        extension = image_path.suffix.lower()
        formats[extension] = formats.get(extension, 0) + 1

        # Label from folder name
        if image_path.parent.name.lower() == "glaucoma":
            glaucoma += 1
        elif image_path.parent.name.lower() == "normal":
            normal += 1

        # Check image
        try:
            with Image.open(image_path) as img:
                img.verify()
        except Exception:
            corrupted += 1

    print("Total images:", total)
    print("Glaucoma:", glaucoma)
    print("Normal:", normal)
    print("Corrupted:", corrupted)
    print("Formats:", formats)

print("\n" + "=" * 60)
print("ORIGINAL DATASET VERIFICATION COMPLETED")
print("=" * 60)
