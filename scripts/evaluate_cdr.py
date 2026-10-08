import csv
import math

BASE = r"C:\Users\HP\Downloads\glaucoma_project"

PREDICTED_FILE = (
    BASE
    + r"\processed_data\segmentation\REFUGE2\test\cdr_results.csv"
)

GROUND_TRUTH_FILE = (
    BASE
    + r"\processed_data\segmentation\REFUGE2\test\ground_truth_cdr.csv"
)

predicted = {}

with open(PREDICTED_FILE, newline="") as file:
    reader = csv.DictReader(file)

    for row in reader:
        predicted[row["image_id"]] = float(row["cdr"])


ground_truth = {}

with open(GROUND_TRUTH_FILE, newline="") as file:
    reader = csv.DictReader(file)

    for row in reader:
        ground_truth[row["image_id"]] = float(row["cdr"])


common_ids = sorted(set(predicted) & set(ground_truth))

errors = []

for image_id in common_ids:
    pred = predicted[image_id]
    true = ground_truth[image_id]

    errors.append((pred - true) ** 2)


mae = sum(
    abs(predicted[i] - ground_truth[i])
    for i in common_ids
) / len(common_ids)

mse = sum(errors) / len(errors)

rmse = math.sqrt(mse)


print()
print("===================================")
print("CDR EVALUATION RESULTS")
print("===================================")
print("Images compared:", len(common_ids))
print("CDR MAE         :", round(mae, 4))
print("CDR RMSE        :", round(rmse, 4))
print("===================================")