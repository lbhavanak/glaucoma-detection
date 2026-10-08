import os
import numpy as np
from PIL import Image


# ---------------- PATHS ----------------

BASE = r"C:\Users\HP\Downloads\glaucoma_project"

GROUND_TRUTH = os.path.join(
    BASE,
    "processed_data",
    "segmentation",
    "REFUGE2",
    "test",
    "unet_masks"
)

PREDICTED = os.path.join(
    BASE,
    "processed_data",
    "segmentation",
    "REFUGE2",
    "test",
    "predicted_masks"
)


# ---------------- DICE FUNCTION ----------------

def dice_score(y_true, y_pred):

    y_true = y_true.astype(bool)
    y_pred = y_pred.astype(bool)

    intersection = np.logical_and(
        y_true,
        y_pred
    ).sum()

    denominator = y_true.sum() + y_pred.sum()

    if denominator == 0:
        return 1.0

    return (2.0 * intersection) / denominator


# ---------------- GET FILES ----------------

files = sorted([
    f for f in os.listdir(PREDICTED)
    if f.lower().endswith(".png")
])

print("Number of predicted masks:", len(files))


# ---------------- CALCULATE DICE ----------------

cup_scores = []
disc_scores = []

for filename in files:

    pred_path = os.path.join(
        PREDICTED,
        filename
    )

    true_path = os.path.join(
        GROUND_TRUTH,
        filename
    )

    if not os.path.exists(true_path):
        print("Missing ground-truth mask:", filename)
        continue

    # Load masks
    predicted = np.array(
        Image.open(pred_path)
    )

    ground_truth = np.array(
        Image.open(true_path)
    )

    # Class 0 = optic cup
    true_cup = ground_truth == 0
    pred_cup = predicted == 0

    # Class 1 = optic disc
    true_disc = ground_truth == 1
    pred_disc = predicted == 1

    # Dice
    cup_dice = dice_score(
        true_cup,
        pred_cup
    )

    disc_dice = dice_score(
        true_disc,
        pred_disc
    )

    cup_scores.append(cup_dice)
    disc_scores.append(disc_dice)


# ---------------- RESULTS ----------------

mean_cup = np.mean(cup_scores)
mean_disc = np.mean(disc_scores)
mean_dice = (mean_cup + mean_disc) / 2


print()
print("===================================")
print("U-NET SEGMENTATION RESULTS")
print("===================================")

print(f"Optic Cup Dice : {mean_cup:.4f}")
print(f"Optic Disc Dice: {mean_disc:.4f}")
print(f"Mean Dice      : {mean_dice:.4f}")

print("===================================")