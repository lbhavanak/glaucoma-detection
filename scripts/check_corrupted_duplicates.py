from pathlib import Path
from PIL import Image
import hashlib

DATASETS = {
    "REFUGE2": Path(
        r"C:\Users\HP\Downloads\archive (2)\refuge\REFUGE2"
    ),
    "DRISHTI-GS": Path(
        r"C:\Users\HP\Downloads\archive (2)\DRISHTI-GS\DRISHTI-GS"
    ),
    "ACRIMA": Path(
        r"C:\Users\HP\Downloads\archive (2)\ACRIMA\ACRIMA"
    ),
    "RIM-ONE": Path(
        r"C:\Users\HP\Downloads\archive (2)\RIM-ONE\RIM-ONE"
    )
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def get_hash(path):
    hasher = hashlib.md5()

    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hasher.update(chunk)

    return hasher.hexdigest()


for dataset_name, dataset_path in DATASETS.items():

    print("\n" + "=" * 60)
    print(dataset_name)
    print("=" * 60)

    image_files = [
        p for p in dataset_path.rglob("*")
        if p.is_file()
        and p.suffix.lower() in IMAGE_EXTENSIONS
    ]

    corrupted = []
    duplicates = []
    hashes = {}

    for image_path in image_files:

        try:
            # Check whether the image can be opened
            with Image.open(image_path) as img:
                img.verify()

            # Calculate file hash
            file_hash = get_hash(image_path)

            if file_hash in hashes:
                duplicates.append(
                    (image_path, hashes[file_hash])
                )
            else:
                hashes[file_hash] = image_path

        except Exception as e:
            corrupted.append(
                (image_path, str(e))
            )

    print("Total images checked:", len(image_files))
    print("Corrupted images:", len(corrupted))
    print("Duplicate images:", len(duplicates))

    if corrupted:
        print("\nCorrupted files:")

        for path, error in corrupted:
            print(path)
            print("Reason:", error)

    if duplicates:
        print("\nDuplicate files:")

        for duplicate, original in duplicates:
            print("Duplicate:", duplicate)
            print("Same as :", original)