
import os
import numpy as np
from PIL import Image
import csv

BASE = r"C:\Users\HP\Downloads\glaucoma_project"

GROUND_TRUTH_MASKS = os.path.join(
    BASE,
    "processed_data",
    "segmentation",
    "REFUGE2",
    "test",
    "unet_masks"
)

OUTPUT_FILE = os.path.join(
    BASE,
    "processed_data",
    "segmentation",
    "REFUGE2",
    "test",
    "ground_truth_cdr.csv"
)


def calculate_vertical_diameter(region):
    rows = np.where(region)[0]

    if len(rows) == 0:
        return 0

    return rows.max() - rows.min() + 1


results = []

files = sorted([
    f for f in os.listdir(GROUND_TRUTH_MASKS)
    if f.lower().endswith(".png")
])

print("Number of ground-truth masks:", len(files))
print()
print("Calculating ground-truth CDR...")

for index, filename in enumerate(files, start=1):

    mask_path = os.path.join(GROUND_TRUTH_MASKS, filename)
    mask = np.array(Image.open(mask_path))

    # Class 0 = optic cup
    # Classes 0 + 1 = complete optic disc

    cup_region = (mask == 0)
    disc_region = np.isin(mask, [0, 1])

    cup_diameter = calculate_vertical_diameter(cup_region)
    disc_diameter = calculate_vertical_diameter(disc_region)

    if disc_diameter > 0:
        cdr = cup_diameter / disc_diameter
    else:
        cdr = 0

    results.append([
        os.path.splitext(filename)[0],
        cup_diameter,
        disc_diameter,
        round(cdr, 4)
    ])

    print(
        f"[{index}/{len(files)}] "
        f"{filename} -> Ground-truth CDR: {cdr:.4f}"
    )


with open(OUTPUT_FILE, "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow([
        "image_id",
        "cup_vertical_diameter",
        "disc_vertical_diameter",
        "cdr"
    ])

    writer.writerows(results)


print()
print("===================================")
print("GROUND-TRUTH CDR COMPLETED")
print("===================================")
print("Results saved at:")
print(OUTPUT_FILE)
