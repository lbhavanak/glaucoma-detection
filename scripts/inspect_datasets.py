from pathlib import Path
from PIL import Image
from collections import Counter


# ============================================================
# ENTER YOUR DATASET FOLDER PATHS HERE
# ============================================================

DATASETS = {
    "REFUGE2": r"C:\Users\HP\Downloads\archive (2)\refuge\REFUGE2",

    "DRISHTI-GS": r"C:\Users\HP\Downloads\archive (2)\DRISHTI-GS\DRISHTI-GS",

    "ACRIMA": r"C:\Users\HP\Downloads\archive (2)\ACRIMA\ACRIMA",

    "RIM-ONE": r"C:\Users\HP\Downloads\archive (2)\RIM-ONE\RIM-ONE"
}


# ============================================================
# SUPPORTED IMAGE TYPES
# ============================================================

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff"
}


# ============================================================
# FUNCTION TO GET ALL IMAGES
# ============================================================

def get_images(folder):
    images = []

    for path in folder.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            images.append(path)

    return images


# ============================================================
# INSPECT ONE DATASET
# ============================================================

def inspect_dataset(name, folder):

    print("\n")
    print("=" * 70)
    print("DATASET:", name)
    print("=" * 70)

    if not folder.exists():
        print("ERROR: Folder does not exist:")
        print(folder)
        return

    print("Dataset path:")
    print(folder)

    images = get_images(folder)

    print("\nTotal image files found:", len(images))

    # --------------------------------------------------------
    # Count image extensions
    # --------------------------------------------------------

    extensions = Counter(
        image.suffix.lower()
        for image in images
    )

    print("\nImage formats:")

    for ext, count in extensions.items():
        print(" ", ext, ":", count)

    # --------------------------------------------------------
    # Show folder structure
    # --------------------------------------------------------

    print("\nTop-level folders:")

    for item in folder.iterdir():

        if item.is_dir():
            print(" ", item.name)

    # --------------------------------------------------------
    # Count images inside each top-level folder
    # --------------------------------------------------------

    print("\nImages by top-level folder:")

    for item in folder.iterdir():

        if item.is_dir():

            count = len(get_images(item))

            print(" ", item.name, ":", count)

    # --------------------------------------------------------
    # Show sample images and their sizes
    # --------------------------------------------------------

    print("\nFirst 10 images:")

    for image_path in images[:10]:

        try:

            with Image.open(image_path) as img:

                print(
                    " ",
                    image_path.relative_to(folder),
                    "| size:",
                    img.size,
                    "| mode:",
                    img.mode
                )

        except Exception as e:

            print(
                " ",
                image_path.relative_to(folder),
                "| ERROR:",
                e
            )

    # --------------------------------------------------------
    # Detect folders that look like masks
    # --------------------------------------------------------

    print("\nPossible mask folders:")

    mask_folders = []

    for path in folder.rglob("*"):

        if path.is_dir():

            name_lower = path.name.lower()

            if (
                "mask" in name_lower
                or "masks" in name_lower
                or "seg" in name_lower
                or "annotation" in name_lower
                or "annot" in name_lower
            ):

                mask_folders.append(path)

    if mask_folders:

        for mask_folder in mask_folders:

            count = len(get_images(mask_folder))

            print(
                " ",
                mask_folder.relative_to(folder),
                ":", count
            )

    else:

        print("  No obvious mask folder found.")

    # --------------------------------------------------------
    # Show possible class folders
    # --------------------------------------------------------

    print("\nPossible class folders:")

    possible_classes = [
        "glaucoma",
        "normal",
        "g",
        "n"
    ]

    found_class_folder = False

    for path in folder.rglob("*"):

        if path.is_dir():

            name_lower = path.name.lower()

            if name_lower in possible_classes:

                count = len(get_images(path))

                print(
                    " ",
                    path.relative_to(folder),
                    ":",
                    count
                )

                found_class_folder = True

    if not found_class_folder:

        print("  No obvious class folders found.")


# ============================================================
# MAIN PROGRAM
# ============================================================

print("\n")
print("GLAUCOMA PROJECT - DATASET INSPECTION")
print("=" * 70)

for name, path_string in DATASETS.items():

    folder = Path(path_string)

    inspect_dataset(name, folder)

print("\n")
print("=" * 70)
print("INSPECTION COMPLETED")
print("=" * 70)